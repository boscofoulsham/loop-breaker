"""OpenAI Agents SDK adapter: run hooks.

    from agents import Runner
    from loop_breaker import Breaker, find_trip
    from loop_breaker.openai_agents import LoopBreakerHooks

    breaker = Breaker(max_steps=40, max_cost_usd=2.0, price_per_mtok=(1.25, 10.0))
    try:
        await Runner.run(agent, "...", hooks=LoopBreakerHooks(breaker))
    except Exception as exc:
        trip = find_trip(exc)   # the SDK wraps hook errors in UserError
        if trip is None:
            raise
        print(trip.report)

API this relies on (checked against openai-agents 0.26.1):
- RunHooks.on_tool_start(context, agent, tool), on_tool_end(context, agent, tool, result),
  on_llm_start(context, agent, system_prompt, input_items), on_llm_end(context, agent, response)
  https://openai.github.io/openai-agents-python/ref/lifecycle/
- For function tools ``context`` is a ToolContext with ``tool_name``,
  ``tool_call_id`` and ``tool_arguments`` (the raw JSON string). Other tool
  families pass a plain RunContextWrapper; then the tool's ``name`` is used
  and the arguments are unknown.
- ``response.usage.input_tokens`` / ``output_tokens`` on ModelResponse.

An exception raised in ``on_tool_start`` reaches the caller as
``agents.exceptions.UserError("Error running tool ...")`` with our exception
as ``__cause__``; ``find_trip`` digs it out.
"""

from __future__ import annotations

import threading
import weakref
from typing import Any

try:
    from agents import RunHooks
except ImportError as e:  # pragma: no cover - depends on what's installed
    raise ImportError(
        "loop_breaker.openai_agents needs openai-agents>=0.26. Install it with: pip install 'loop-breaker[openai-agents]'"
    ) from e

from .core import Breaker, Step

__all__ = ["LoopBreakerHooks"]


class LoopBreakerHooks(RunHooks):  # type: ignore[misc]
    """Pass as ``Runner.run(..., hooks=LoopBreakerHooks(breaker))``.

    The breaker is reset when a new run starts (a new run context reaches
    ``on_llm_start``), so reusing one hooks object for runs one after another
    is fine. Runs going at the same time need a hooks object and a breaker
    each (``breaker.fresh()``). Pass ``reset_each_run=False`` to keep one
    budget across several runs.
    """

    def __init__(self, breaker: Breaker, *, reset_each_run: bool = True) -> None:
        super().__init__()
        self.breaker = breaker
        self.reset_each_run = reset_each_run
        self._steps: dict[str, Step] = {}
        self._lock = threading.Lock()
        self._run_ref: Any = None

    def _maybe_new_run(self, context: Any) -> None:
        if not self.reset_each_run:
            return
        with self._lock:
            current = self._run_ref() if self._run_ref is not None else None
            if current is context:
                return
            try:
                self._run_ref = weakref.ref(context)
            except TypeError:  # pragma: no cover - contexts are plain dataclasses
                self._run_ref = lambda: context
            self._steps.clear()
        self.breaker.new_run()

    async def on_llm_start(self, context: Any, agent: Any, system_prompt: Any, input_items: Any) -> None:
        self._maybe_new_run(context)
        self.breaker.check()

    async def on_llm_end(self, context: Any, agent: Any, response: Any) -> None:
        usage = getattr(response, "usage", None)
        if usage is None:
            self.breaker.check()
            return
        self.breaker.record_usage(
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
        )

    async def on_tool_start(self, context: Any, agent: Any, tool: Any) -> None:
        name = getattr(context, "tool_name", None) or getattr(tool, "name", None) or type(tool).__name__
        args = getattr(context, "tool_arguments", None)
        step = self.breaker.step(name, args)
        call_id = getattr(context, "tool_call_id", None)
        if call_id:
            with self._lock:
                self._steps[call_id] = step

    async def on_tool_end(self, context: Any, agent: Any, tool: Any, result: Any) -> None:
        call_id = getattr(context, "tool_call_id", None)
        with self._lock:
            step = self._steps.pop(call_id, None) if call_id else None
        if step is not None:
            self.breaker.record_result(result, step)
