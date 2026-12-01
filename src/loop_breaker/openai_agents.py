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
from typing import Any

try:
    from agents import RunHooks
except ImportError as e:  # pragma: no cover - depends on what's installed
    raise ImportError(
        "loop_breaker.openai_agents needs openai-agents>=0.26. Install it with: pip install 'loop-breaker[openai-agents]'"
    ) from e

from ._runs import PerRun
from .core import Breaker, Step

__all__ = ["LoopBreakerHooks"]


class LoopBreakerHooks(RunHooks):  # type: ignore[misc]
    """Pass as ``Runner.run(..., hooks=LoopBreakerHooks(breaker))``.

    The breaker you pass is a template: each run gets its own copy, so one
    hooks object can serve runs one after another or at the same time. A
    run is recognised by its usage object, which the SDK shares between the
    run context and every ToolContext of that run. ``last_breaker`` is the
    copy used by the most recent run. ``per_run=False`` shares the breaker
    itself (one budget) across runs.
    """

    def __init__(self, breaker: Breaker, *, per_run: bool = True) -> None:
        super().__init__()
        self.breaker = breaker
        self._runs = PerRun(breaker, per_run)
        self._steps: dict[tuple[int, str], tuple[Breaker, Step]] = {}
        self._lock = threading.Lock()

    @property
    def last_breaker(self) -> Breaker | None:
        return self._runs.last

    def _breaker(self, context: Any) -> Breaker:
        usage = getattr(context, "usage", None)
        return self._runs.for_object(usage if usage is not None else context)

    async def on_llm_start(self, context: Any, agent: Any, system_prompt: Any, input_items: Any) -> None:
        self._breaker(context).check()

    async def on_llm_end(self, context: Any, agent: Any, response: Any) -> None:
        breaker = self._breaker(context)
        usage = getattr(response, "usage", None)
        if usage is None:
            breaker.check()
            return
        breaker.record_usage(
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
        )

    async def on_tool_start(self, context: Any, agent: Any, tool: Any) -> None:
        breaker = self._breaker(context)
        name = getattr(context, "tool_name", None) or getattr(tool, "name", None) or type(tool).__name__
        args = getattr(context, "tool_arguments", None)
        step = breaker.step(name, args)
        call_id = getattr(context, "tool_call_id", None)
        if call_id:
            with self._lock:
                self._steps[(id(breaker), call_id)] = (breaker, step)

    async def on_tool_end(self, context: Any, agent: Any, tool: Any, result: Any) -> None:
        breaker = self._breaker(context)
        call_id = getattr(context, "tool_call_id", None)
        with self._lock:
            entry = self._steps.pop((id(breaker), call_id), None) if call_id else None
        if entry is not None:
            entry[0].record_result(result, entry[1])
