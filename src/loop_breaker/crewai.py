"""CrewAI adapter: execution hooks.

    from loop_breaker import Breaker, find_trip
    from loop_breaker.crewai import guard

    breaker = Breaker(max_steps=30, max_seconds=600)
    with guard(breaker) as hooks:
        try:
            crew.kickoff()
        except Exception as exc:
            trip = find_trip(exc)  # or hooks.last_breaker.tripped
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
- Results: after-tool hooks get ``tool_result`` (the text the agent sees) and
  ``raw_tool_result`` (what the tool returned; crewai/hooks/tool_hooks.py).
  On the ReAct path CrewAI appends its tool list and format instructions to
  every 3rd ``tool_result`` (crewai/tools/tool_usage.py, ``_remember_format``),
  which would make every 3rd answer look new and hide cycles, so we record
  ``raw_tool_result``, as CrewAI's own repeat check does.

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

from ._runs import PerRun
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


def _abort_with(error: BaseException) -> HookAborted:
    exc = HookAborted(f"loop-breaker: on_warning raised {type(error).__name__}: {error}", source="loop-breaker")
    exc.__cause__ = error
    return exc


class LoopBreakerHooks:
    """Registers CrewAI hooks that feed a Breaker. Use ``guard(breaker)``.

    The breaker you pass is a template: each crew run gets its own copy,
    keyed by the Crew object the hooks see. ``kickoff_for_each`` and
    ``akickoff_for_each`` copy the crew for every input, so each input gets
    its own breaker; separate crews kicked off at the same time do too.
    Kicking off the *same* Crew object twice inside one ``guard()`` block
    shares one breaker. ``last_breaker`` is the most recent copy;
    ``per_run=False`` shares the breaker itself (one budget).
    """

    def __init__(self, breaker: Breaker, *, per_run: bool = True) -> None:
        self.breaker = breaker
        self._runs = PerRun(breaker, per_run)
        self._last_usage: dict[tuple[int, int], tuple[int, int, int]] = {}
        # Before- and after-tool hooks get different context objects but the
        # same tool_input dict (crewai/agents/agent_executor.py and
        # utilities/agent_utils.py), so match on that; fall back to name+args.
        self._by_input: dict[int, tuple[Breaker, Step]] = {}
        self._by_call: dict[tuple[str, str], list[tuple[Breaker, Step]]] = {}
        # An exception raised from on_warning, per breaker, to end the run at
        # the next model call (CrewAI swallows it in a tool hook).
        self._raised: dict[int, BaseException] = {}
        self._lock = threading.Lock()
        self._registered = False

    @property
    def last_breaker(self) -> Breaker | None:
        return self._runs.last

    def _breaker(self, ctx: Any) -> Breaker:
        # The crew (a copy per input in kickoff_for_each) identifies the run;
        # an agent kicked off on its own has no crew.
        for attr in ("crew", "agent", "executor"):
            owner = getattr(ctx, attr, None)
            if owner is not None:
                return self._runs.for_object(owner)
        return self._runs.for_key("no-owner")

    # hooks -----------------------------------------------------------------

    @staticmethod
    def _call_key(ctx: Any) -> tuple[str, str]:
        return (str(ctx.tool_name), canonical(ctx.tool_input or {}))

    def before_tool(self, ctx: Any) -> None:
        breaker = self._breaker(ctx)
        try:
            step = breaker.step(ctx.tool_name, dict(ctx.tool_input or {}))
        except BreakerTripped as trip:
            raise _abort(trip) from trip
        except Exception as exc:
            # Raised from on_warning. CrewAI would swallow it, so block this
            # tool call and end the run at the next model call.
            with self._lock:
                self._raised.setdefault(id(breaker), exc)
            raise _abort_with(exc) from exc
        entry = (breaker, step)
        with self._lock:
            self._by_input[id(ctx.tool_input)] = entry
            self._by_call.setdefault(self._call_key(ctx), []).append(entry)
        return None

    def after_tool(self, ctx: Any) -> None:
        key = self._call_key(ctx)
        with self._lock:
            entry = self._by_input.pop(id(ctx.tool_input), None)
            queue = self._by_call.get(key) or []
            if entry is None and queue:
                entry = queue.pop(0)
            elif entry is not None and entry in queue:
                queue.remove(entry)
            if not queue:
                self._by_call.pop(key, None)
        result = getattr(ctx, "raw_tool_result", None)
        if result is None:
            result = getattr(ctx, "tool_result", None)
        if entry is None or (isinstance(result, str) and result.startswith(_CREWAI_REFUSAL)):
            return None
        entry[0].record_result(result, entry[1])
        return None  # keep the original result

    def before_llm(self, ctx: Any) -> None:
        breaker = self._breaker(ctx)
        with self._lock:
            raised = self._raised.get(id(breaker))
        if raised is not None:
            raise _abort_with(raised) from raised
        try:
            breaker.check()
        except BreakerTripped as trip:
            raise _abort(trip) from trip
        # The LLM's counters are lifetime totals: remember where they stood
        # the first time this run sees this LLM so earlier runs aren't counted.
        llm = getattr(ctx, "llm", None)
        now = self._usage_totals(llm)
        if now is not None:
            with self._lock:
                self._last_usage.setdefault((id(breaker), id(llm)), now)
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
        breaker = self._breaker(ctx)
        llm = getattr(ctx, "llm", None)
        now = self._usage_totals(llm)
        if now is None:
            return None
        with self._lock:
            prev = self._last_usage.get((id(breaker), id(llm)), (0, 0, 0))
            self._last_usage[(id(breaker), id(llm))] = now
        d_in, d_out, d_total = (max(0, a - b) for a, b in zip(now, prev))
        if d_in or d_out or d_total:
            try:
                breaker.record_usage(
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
        self._runs.clear()
        with self._lock:
            self._last_usage.clear()
            self._by_input.clear()
            self._by_call.clear()
            self._raised.clear()
        return self.register()

    def __exit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> None:
        self.unregister()
        # A run ended by an exception from on_warning comes out of kickoff as
        # CrewAI's HookAborted; give the caller their own exception back.
        if exc is not None:
            with self._lock:
                raised = list(self._raised.values())
            cause = exc.__cause__
            if isinstance(exc, HookAborted) and cause is not None and any(cause is r for r in raised):
                raise cause from exc


def guard(breaker: Breaker, *, per_run: bool = True) -> LoopBreakerHooks:
    """Context manager: CrewAI hooks feed a copy of ``breaker`` per crew run
    while the block is open (``per_run=False``: the breaker itself)."""
    return LoopBreakerHooks(breaker, per_run=per_run)
