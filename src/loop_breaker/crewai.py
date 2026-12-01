"""CrewAI adapter: execution hooks.

    from loop_breaker import Breaker, find_trip
    from loop_breaker.crewai import guard

    breaker = Breaker(max_steps=30, max_seconds=600)
    with guard(breaker):
        try:
            crew.kickoff()
        except Exception as exc:
            trip = find_trip(exc) or breaker.tripped
            ...

API this relies on (checked against crewai 1.15.47):
- crewai.hooks.register_before_tool_call_hook / register_after_tool_call_hook /
  register_before_llm_call_hook / register_after_llm_call_hook and the
  matching unregister_* functions (global hooks).
  https://docs.crewai.com/en/learn/execution-hooks
- Hooks are fail-open: any exception other than ``HookAborted`` is swallowed.
  ``HookAborted`` in a before-tool hook blocks that tool call; in a
  before-LLM hook it propagates and ends the kickoff. So a tripped breaker
  first blocks the tool, then aborts the run at the next model call.
- Token counts: ``ctx.llm.get_token_usage_summary()`` is cumulative per LLM
  instance, so we record the difference since the last call.

The hooks are global to the process while the ``with`` block is open. Two
crews running at once in one process would share them.

CrewAI also has its own repeat limit (crewai/utilities/agent_utils.py,
``MAX_REPEATED_TOOL_CALLS = 5``): it warns the agent after 4 identical calls
in a row with the same result and stops its tool calls at 5, letting the
agent answer with what it has.
"""

from __future__ import annotations

import threading
from typing import Any

try:
    from crewai.hooks import (
        HookAborted,
        register_after_llm_call_hook,
        register_after_tool_call_hook,
        register_before_llm_call_hook,
        register_before_tool_call_hook,
        unregister_after_llm_call_hook,
        unregister_after_tool_call_hook,
        unregister_before_llm_call_hook,
        unregister_before_tool_call_hook,
    )
except ImportError as e:  # pragma: no cover - depends on what's installed
    raise ImportError(
        "loop_breaker.crewai needs crewai>=1.15. Install it with: pip install 'loop-breaker[crewai]'"
    ) from e

from .core import Breaker, BreakerTripped, Step
from .similarity import canonical

__all__ = ["LoopBreakerHooks", "guard"]

# CrewAI's ReAct path answers a call identical to the one just before it with
# this text instead of running the tool (crewai/translations/en.json,
# "task_repeated_usage"). The tool didn't run, so there's no result to record.
_CREWAI_REFUSAL = "I tried reusing the same input"


def _abort(trip: BreakerTripped) -> HookAborted:
    exc = HookAborted(f"loop-breaker: {trip.report.message}", source="loop-breaker")
    exc.__cause__ = trip
    return exc


class LoopBreakerHooks:
    """Registers CrewAI hooks that feed a Breaker. Use ``guard(breaker)``."""

    def __init__(self, breaker: Breaker, *, reset: bool = True) -> None:
        self.breaker = breaker
        self.reset = reset
        self._last_usage: dict[int, tuple[int, int, int]] = {}
        # Before- and after-tool hooks get different context objects but the
        # same tool_input dict (crewai/agents/agent_executor.py and
        # utilities/agent_utils.py), so match on that; fall back to name+args.
        self._by_input: dict[int, Step] = {}
        self._by_call: dict[tuple[str, str], list[Step]] = {}
        self._lock = threading.Lock()
        self._registered = False

    # hooks -----------------------------------------------------------------

    @staticmethod
    def _call_key(ctx: Any) -> tuple[str, str]:
        return (str(ctx.tool_name), canonical(ctx.tool_input or {}))

    def before_tool(self, ctx: Any) -> None:
        try:
            step = self.breaker.step(ctx.tool_name, dict(ctx.tool_input or {}))
        except BreakerTripped as trip:
            raise _abort(trip) from trip
        with self._lock:
            self._by_input[id(ctx.tool_input)] = step
            self._by_call.setdefault(self._call_key(ctx), []).append(step)
        return None

    def after_tool(self, ctx: Any) -> None:
        key = self._call_key(ctx)
        with self._lock:
            step = self._by_input.pop(id(ctx.tool_input), None)
            queue = self._by_call.get(key) or []
            if step is None and queue:
                step = queue.pop(0)
            elif step is not None and step in queue:
                queue.remove(step)
            if not queue:
                self._by_call.pop(key, None)
        result = getattr(ctx, "tool_result", None)
        if step is None or (isinstance(result, str) and result.startswith(_CREWAI_REFUSAL)):
            return None
        self.breaker.record_result(result, step)
        return None  # keep the original result

    def before_llm(self, ctx: Any) -> None:
        try:
            self.breaker.check()
        except BreakerTripped as trip:
            raise _abort(trip) from trip
        # The LLM's counters are lifetime totals: remember where they stood
        # the first time we see this LLM so earlier runs aren't counted.
        llm = getattr(ctx, "llm", None)
        now = self._usage_totals(llm)
        if now is not None:
            with self._lock:
                self._last_usage.setdefault(id(llm), now)
        return None

    @staticmethod
    def _usage_totals(llm: Any) -> tuple[int, int, int] | None:
        summary = getattr(llm, "get_token_usage_summary", None)
        if not callable(summary):
            return None
        try:
            m = summary()
            return (int(m.prompt_tokens), int(m.completion_tokens), int(m.total_tokens))
        except Exception:
            return None

    def after_llm(self, ctx: Any) -> None:
        llm = getattr(ctx, "llm", None)
        now = self._usage_totals(llm)
        if now is None:
            return None
        with self._lock:
            prev = self._last_usage.get(id(llm), (0, 0, 0))
            self._last_usage[id(llm)] = now
        d_in, d_out, d_total = (max(0, a - b) for a, b in zip(now, prev))
        if d_in or d_out or d_total:
            try:
                self.breaker.record_usage(
                    input_tokens=d_in,
                    output_tokens=d_out,
                    tokens=d_total if d_total > d_in + d_out else None,
                )
            except BreakerTripped as trip:
                # HookAborted propagates from after-LLM hooks too, so a budget
                # crossed on a final answer still ends the kickoff.
                raise _abort(trip) from trip
        return None

    # registration ----------------------------------------------------------

    def register(self) -> "LoopBreakerHooks":
        if not self._registered:
            register_before_tool_call_hook(self.before_tool)
            register_after_tool_call_hook(self.after_tool)
            register_before_llm_call_hook(self.before_llm)
            register_after_llm_call_hook(self.after_llm)
            self._registered = True
        return self

    def unregister(self) -> None:
        if self._registered:
            unregister_before_tool_call_hook(self.before_tool)
            unregister_after_tool_call_hook(self.after_tool)
            unregister_before_llm_call_hook(self.before_llm)
            unregister_after_llm_call_hook(self.after_llm)
            self._registered = False

    def __enter__(self) -> "LoopBreakerHooks":
        # One `with guard(...)` block is one run: reset a used breaker.
        if self.reset:
            self.breaker.new_run()
        with self._lock:
            self._last_usage.clear()
            self._by_input.clear()
            self._by_call.clear()
        self.breaker.start()
        return self.register()

    def __exit__(self, *exc: Any) -> None:
        self.unregister()


def guard(breaker: Breaker, *, reset: bool = True) -> LoopBreakerHooks:
    """Context manager: CrewAI hooks feed ``breaker`` while the block is open.

    Entering the block resets a used breaker (``reset=False`` keeps one
    budget across several blocks). Use one block per kickoff.
    """
    return LoopBreakerHooks(breaker, reset=reset)
