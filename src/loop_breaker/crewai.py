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

from .core import Breaker, BreakerTripped

__all__ = ["LoopBreakerHooks", "guard"]


def _abort(trip: BreakerTripped) -> HookAborted:
    exc = HookAborted(f"loop-breaker: {trip.report.message}", source="loop-breaker")
    exc.__cause__ = trip
    return exc


class LoopBreakerHooks:
    """Registers CrewAI hooks that feed a Breaker. Use ``guard(breaker)``."""

    def __init__(self, breaker: Breaker) -> None:
        self.breaker = breaker
        self._last_usage: dict[int, tuple[int, int, int]] = {}
        self._lock = threading.Lock()
        self._registered = False

    # hooks -----------------------------------------------------------------

    def before_tool(self, ctx: Any) -> None:
        try:
            self.breaker.step(ctx.tool_name, dict(ctx.tool_input or {}))
        except BreakerTripped as trip:
            raise _abort(trip) from trip
        return None

    def after_tool(self, ctx: Any) -> None:
        self.breaker.record_result(getattr(ctx, "tool_result", None))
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
            # CrewAI swallows this if it raises; the breaker stays tripped and
            # the next before_tool / before_llm hook aborts the run.
            self.breaker.record_usage(
                input_tokens=d_in,
                output_tokens=d_out,
                tokens=d_total if d_total > d_in + d_out else None,
            )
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
        self.breaker.start()
        return self.register()

    def __exit__(self, *exc: Any) -> None:
        self.unregister()


def guard(breaker: Breaker) -> LoopBreakerHooks:
    """Context manager: CrewAI hooks feed ``breaker`` while the block is open."""
    return LoopBreakerHooks(breaker)
