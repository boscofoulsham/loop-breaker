"""The framework-independent breaker.

Call ``breaker.step(tool_name, args)`` before every tool call,
``breaker.record_result(result, step)`` after it, and
``breaker.record_usage(...)`` after every model call. The breaker raises
``BudgetExceeded`` or ``LoopDetected`` as soon as a limit is crossed, and
stays tripped: every later call to ``step``, ``record_usage`` or ``check``
raises the same exception again, so a framework that swallows the first one
still gets stopped at its next model or tool call.

One Breaker tracks one run. ``with breaker:``, ``breaker.new_run()`` and the
framework adapters reset it when a new run starts.
"""

from __future__ import annotations

import functools
import inspect
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, TypeVar

from .report import Report, StepView
from .similarity import (
    dumps,
    fingerprint,
    jaccard,
    loose,
    no_word_swapped,
    normalise,
    numbers,
    preview,
    shingles,
    words,
)

__all__ = [
    "Breaker",
    "BreakerTripped",
    "BudgetExceeded",
    "LoopDetected",
    "Step",
    "find_trip",
]

F = TypeVar("F", bound=Callable[..., Any])

_UNSET: Any = object()
_SEEN_CAP = 100_000  # distinct call/result fingerprints remembered per run
_RECENT_IN_REPORT = 10
_TOP_REPEATS = 3
_COST_EPSILON = 1e-9  # so 0.1 + 0.2 "exactly at" a 0.3 limit doesn't trip

# Tools that only pass time. A call to one of them between two identical
# calls makes the second one a poll rather than a repeat, and they are never
# a loop themselves (only the exact-repeat cap applies to them).
DEFAULT_WAIT_TOOLS = frozenset(
    {"sleep", "wait", "wait_for", "wait_seconds", "delay", "pause", "time_sleep", "asyncio_sleep"}
)


class BreakerTripped(Exception):
    """Base class for everything loop-breaker raises when it stops a run.

    ``report`` holds the full summary; ``str(exc)`` renders it.
    """

    def __init__(self, report: Report) -> None:
        super().__init__(report.message)
        self.report = report
        self.reason = report.reason

    def __str__(self) -> str:
        return str(self.report)


class BudgetExceeded(BreakerTripped):
    """A step, time, token or cost budget ran out. ``reason`` says which."""


class LoopDetected(BreakerTripped):
    """The agent repeated itself (``reason == "repeat"``) or stopped making
    progress (``reason == "no_progress"``)."""


def find_trip(exc: BaseException | None) -> BreakerTripped | None:
    """Return the ``BreakerTripped`` inside ``exc``, if any.

    Some frameworks wrap exceptions raised from hooks (the OpenAI Agents SDK
    raises ``UserError`` from ours, CrewAI needs ``HookAborted``). This walks
    ``__cause__``, ``__context__`` and exception groups to find the original.
    Because it follows ``__context__``, an error raised while handling an
    earlier trip is also traced back to that trip.
    """
    seen: set[int] = set()
    stack = [exc]
    while stack:
        e = stack.pop()
        if e is None or id(e) in seen:
            continue
        seen.add(id(e))
        if isinstance(e, BreakerTripped):
            return e
        stack.append(e.__context__)
        stack.append(e.__cause__)  # popped first: the explicit cause wins
        stack.extend(getattr(e, "exceptions", ()) or ())
    return None


@dataclass(eq=False)
class Step:
    """One tool call the breaker has seen. Returned by ``Breaker.step``."""

    index: int
    tool: str
    args: Any
    at_seconds: float
    _loose: str = field(repr=False)
    _fp: str = field(repr=False)
    _lfp: str = field(repr=False, default="")
    _numbers: str = field(repr=False, default="[]")
    _words: Counter = field(repr=False, default_factory=Counter)
    _novel_call: bool = field(repr=False, default=True)
    _excluded: bool = field(repr=False, default=False)
    _wait: bool = field(repr=False, default=False)
    _shingles: frozenset[str] | None = field(repr=False, default=None)
    result: Any = field(repr=False, default=_UNSET)
    _result_fp: str | None = field(repr=False, default=None)
    _result_novel: bool | None = field(repr=False, default=None)
    _finalized: bool = field(repr=False, default=False)
    blocked: bool = False

    def made_progress(self) -> bool:
        """A wait, a call not seen before, or a result not seen before."""
        return self._wait or self._novel_call or self._result_novel is True

    def shingle_set(self) -> frozenset[str]:
        if self._shingles is None:
            self._shingles = shingles(self._loose)
        return self._shingles

    def view(self) -> StepView:
        return StepView(
            index=self.index,
            tool=self.tool,
            args=preview(self.args, 70),
            result=None if self.result is _UNSET else preview(self.result, 40),
            at_seconds=round(self.at_seconds, 3),
            blocked=self.blocked,
        )


def _positive(name: str, value: Any, *, integer: bool = False) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number or None, got {value!r}")
    if integer and int(value) != value:
        raise ValueError(f"{name} must be a whole number, got {value!r}")
    if value <= 0:
        raise ValueError(f"{name} must be greater than 0, got {value!r}")


class Breaker:
    """Stops a runaway agent.

    Every limit is optional. With no arguments the breaker only does repeat
    detection: the 6th near-identical call to the same tool is blocked when
    nothing new happened in between (no new call or new result from another
    step, no wait) and the earlier calls all got the same result. Separately,
    the 10th call with exactly the same tool and arguments within 20 steps is
    always blocked, whatever came back.

    Args:
        max_steps: tool calls allowed. The next one raises ``BudgetExceeded``.
        max_seconds: wall time allowed for the run, counted from its first
            event (or from ``start()`` / entering ``with breaker:``). Checked
            at every event, so a single call that hangs is not interrupted.
        max_cost_usd: spend allowed, from costs you report or ``price_per_mtok``.
        max_tokens: input + output tokens allowed.
        loop_window: how many recent tool calls are compared.
        loop_threshold: near-identical calls to one tool, within the window,
            that count as a loop. The call that reaches it is blocked.
            ``None`` turns this check off. An earlier call only counts if no
            other step made progress since it (a call or result not seen
            before, or a wait tool), and the counted calls must all have
            returned the same result (when results are recorded).
        max_exact_repeats: calls with exactly the same tool and arguments
            allowed within the window, whatever the results or progress (a
            reply with a fresh message id doesn't make a duplicate email
            fine). The call that reaches it is blocked. ``None`` turns it off.
        similarity: 0-1. How alike two calls' arguments must be to count as
            the same call (character-trigram Jaccard on loosened args). Calls
            whose numbers differ (page=2 vs page=3, also inside strings) or
            where a word was swapped for another never match. ``1.0`` means
            exact matches only.
        no_progress_steps: stop after this many steps in a row that made no
            progress. A step makes progress if its result has not been seen
            before in this run (or, when no results are recorded, if its call
            has not been seen before). ``breaker.progress()`` resets the count.
        exclude_tools: tool names that are never treated as loops. They
            still count towards ``max_steps``.
        wait_tools: tools that only pass time (default: ``sleep``, ``wait``,
            ``delay``, ``pause`` and a few variants). A wait between two
            identical calls makes them a poll, not a repeat; wait tools are
            only subject to ``max_exact_repeats``.
        ignore_arg_keys: argument keys to drop before comparing calls, at
            any depth (request ids, timestamps).
        price_per_mtok: ``(input_usd, output_usd)`` per million tokens, used
            to work out cost when usage arrives without one.
        name: label shown in reports.
        clock: function returning seconds, for tests and replays.
    """

    def __init__(
        self,
        max_steps: int | None = None,
        max_seconds: float | None = None,
        max_cost_usd: float | None = None,
        max_tokens: int | None = None,
        loop_window: int = 20,
        loop_threshold: int | None = 6,
        similarity: float = 0.85,
        *,
        max_exact_repeats: int | None = 10,
        no_progress_steps: int | None = None,
        exclude_tools: Iterable[str] = (),
        wait_tools: Iterable[str] = DEFAULT_WAIT_TOOLS,
        ignore_arg_keys: Iterable[str] = (),
        price_per_mtok: tuple[float, float] | None = None,
        name: str = "agent",
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        _positive("max_steps", max_steps, integer=True)
        _positive("max_seconds", max_seconds)
        _positive("max_cost_usd", max_cost_usd)
        _positive("max_tokens", max_tokens, integer=True)
        _positive("loop_window", loop_window, integer=True)
        _positive("no_progress_steps", no_progress_steps, integer=True)
        if max_exact_repeats is not None:
            _positive("max_exact_repeats", max_exact_repeats, integer=True)
            if max_exact_repeats < 2:
                raise ValueError("max_exact_repeats must be at least 2 (or None to turn it off)")
        if loop_threshold is not None:
            _positive("loop_threshold", loop_threshold, integer=True)
            if loop_threshold < 2:
                raise ValueError("loop_threshold must be at least 2 (or None to turn it off)")
            if loop_threshold > loop_window:
                raise ValueError(
                    f"loop_threshold ({loop_threshold}) can't be larger than loop_window ({loop_window})"
                )
        if isinstance(similarity, bool) or not isinstance(similarity, (int, float)):
            raise TypeError("similarity must be a number between 0 and 1")
        if not 0 < similarity <= 1:
            raise ValueError("similarity must be greater than 0 and at most 1")
        if price_per_mtok is not None:
            if len(price_per_mtok) != 2 or any(
                isinstance(p, bool) or not isinstance(p, (int, float)) or p < 0 for p in price_per_mtok
            ):
                raise ValueError("price_per_mtok must be (input_usd, output_usd), both >= 0")
        if any(isinstance(x, str) for x in (exclude_tools, ignore_arg_keys, wait_tools)):
            raise TypeError("exclude_tools, wait_tools and ignore_arg_keys take a list of names, not a string")

        self.max_steps = max_steps
        self.max_seconds = max_seconds
        self.max_cost_usd = max_cost_usd
        self.max_tokens = max_tokens
        self.loop_window = int(loop_window)
        self.loop_threshold = loop_threshold
        self.similarity = float(similarity)
        self.no_progress_steps = no_progress_steps
        self.max_exact_repeats = max_exact_repeats
        self.exclude_tools = frozenset(exclude_tools)
        self.wait_tools = frozenset(wait_tools)
        self.ignore_arg_keys = frozenset(ignore_arg_keys)
        self.price_per_mtok = tuple(price_per_mtok) if price_per_mtok else None
        self.name = name
        self._clock = clock
        self._lock = threading.RLock()
        self._depth = 0
        self.reset()

    def fresh(self) -> "Breaker":
        """A new, untouched Breaker with the same limits (and clock)."""
        return Breaker(
            max_steps=self.max_steps,
            max_seconds=self.max_seconds,
            max_cost_usd=self.max_cost_usd,
            max_tokens=self.max_tokens,
            loop_window=self.loop_window,
            loop_threshold=self.loop_threshold,
            similarity=self.similarity,
            max_exact_repeats=self.max_exact_repeats,
            no_progress_steps=self.no_progress_steps,
            exclude_tools=self.exclude_tools,
            wait_tools=self.wait_tools,
            ignore_arg_keys=self.ignore_arg_keys,
            price_per_mtok=self.price_per_mtok,
            name=self.name,
            clock=self._clock,
        )

    # ------------------------------------------------------------------ state

    def reset(self) -> None:
        """Forget everything and un-trip. Limits stay the same."""
        with self._lock:
            self.started_at: float | None = None
            self.steps = 0
            self.input_tokens = 0
            self.output_tokens = 0
            self.tokens = 0
            self.cost_usd = 0.0
            self.cost_known = False
            self.tripped: BreakerTripped | None = None
            self._history: deque[Step] = deque(maxlen=max(self.loop_window, _RECENT_IN_REPORT))
            self._blocked: Step | None = None
            self._seen_calls: set[str] = set()
            self._seen_results: set[str] = set()
            self._counts: dict[str, list[Any]] = {}  # fp -> [count, first Step]
            self._stale = 0

    @property
    def used(self) -> bool:
        """True once anything has happened since the last reset."""
        return self.started_at is not None

    def new_run(self) -> "Breaker":
        """Start a new run: reset counters, history and the clock if the
        breaker has been used. Adapters call this when a run starts."""
        with self._lock:
            if self.used:
                self.reset()
        return self

    def start(self) -> "Breaker":
        """Start the wall clock now (otherwise it starts at the first event)."""
        with self._lock:
            if self.started_at is None:
                self.started_at = self._clock()
        return self

    @property
    def elapsed(self) -> float:
        if self.started_at is None:
            return 0.0
        return max(0.0, self._clock() - self.started_at)

    def __enter__(self) -> "Breaker":
        """``with breaker:`` is one run: entering it resets a used breaker."""
        with self._lock:
            if self._depth == 0:
                self.new_run()
            self._depth += 1
            return self.start()

    def __exit__(self, *exc: Any) -> None:
        with self._lock:
            self._depth = max(0, self._depth - 1)
        return None

    def limits(self) -> dict[str, Any]:
        return {
            "max_steps": self.max_steps,
            "max_seconds": self.max_seconds,
            "max_tokens": self.max_tokens,
            "max_cost_usd": self.max_cost_usd,
            "loop_threshold": self.loop_threshold,
            "loop_window": self.loop_window if self.loop_threshold else None,
            "similarity": self.similarity if self.loop_threshold else None,
            "max_exact_repeats": self.max_exact_repeats,
            "no_progress_steps": self.no_progress_steps,
        }

    # ------------------------------------------------------------- reporting

    def report(self) -> Report:
        """The current summary. If the breaker tripped, the frozen trip report."""
        with self._lock:
            if self.tripped is not None:
                return self.tripped.report
            return self._build_report(None, "", None, None)

    def _build_report(self, reason: str | None, message: str, limit: Any, value: Any) -> Report:
        recent = list(self._history)[-_RECENT_IN_REPORT:]
        top = sorted(self._counts.values(), key=lambda r: -r[0])[:_TOP_REPEATS]
        return Report(
            name=self.name,
            reason=reason,
            message=message,
            limit=limit,
            value=value,
            steps=self.steps,
            elapsed_seconds=round(self.elapsed, 3),
            tokens=self.tokens,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            cost_usd=round(self.cost_usd, 6) if self.cost_known else None,
            blocked=self._blocked.view() if self._blocked is not None else None,
            recent=[s.view() for s in recent],
            top_repeats=[(int(c), s.tool, preview(s.args, 70)) for c, s in top],
            limits=self.limits(),
        )

    def _trip(self, cls: type[BreakerTripped], reason: str, message: str, limit: Any, value: Any) -> BreakerTripped:
        exc = cls(self._build_report(reason, message, limit, value))
        self.tripped = exc
        return exc

    # ---------------------------------------------------------------- checks

    def _ensure_started(self) -> None:
        if self.started_at is None:
            self.started_at = self._clock()

    def _time_violation(self) -> tuple[str, str, Any, Any] | None:
        if self.max_seconds is not None:
            elapsed = self.elapsed
            if elapsed > self.max_seconds:
                return (
                    "time",
                    f"ran for {elapsed:.1f}s, over max_seconds={self.max_seconds:g}",
                    self.max_seconds,
                    round(elapsed, 3),
                )
        return None

    def _usage_violation(self) -> tuple[str, str, Any, Any] | None:
        if self.max_tokens is not None and self.tokens > self.max_tokens:
            return (
                "tokens",
                f"used {self.tokens:,} tokens, over max_tokens={self.max_tokens:,}",
                self.max_tokens,
                self.tokens,
            )
        if (
            self.max_cost_usd is not None
            and self.cost_known
            and self.cost_usd > self.max_cost_usd + _COST_EPSILON
        ):
            return (
                "cost",
                f"spent ${self.cost_usd:.4f}, over max_cost_usd=${self.max_cost_usd:g}",
                self.max_cost_usd,
                round(self.cost_usd, 6),
            )
        return None

    def _check_time(self) -> None:
        v = self._time_violation()
        if v is not None:
            raise self._trip(BudgetExceeded, *v)

    def _check_usage(self) -> None:
        v = self._usage_violation()
        if v is not None:
            raise self._trip(BudgetExceeded, *v)

    def check(self) -> None:
        """Raise if the breaker has tripped or the time budget has run out.

        Adapters call this before every model call.
        """
        with self._lock:
            if self.tripped is not None:
                raise self.tripped
            self._ensure_started()
            self._check_time()

    # ----------------------------------------------------------------- usage

    def record_usage(
        self,
        *,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        tokens: int | None = None,
        cost: float | None = None,
    ) -> None:
        """Add the usage of one model call. Raises if a budget is now exceeded.

        Pass ``tokens`` when you only know the total. ``cost`` is in USD; when
        it's missing and ``price_per_mtok`` is set, cost is worked out from
        ``input_tokens`` and ``output_tokens``.
        """
        with self._lock:
            self._ensure_started()
            self._add_usage(input_tokens, output_tokens, tokens, cost)
            if self.tripped is not None:
                raise self.tripped
            self._check_usage()
            self._check_time()

    def _add_usage(
        self,
        input_tokens: int | None,
        output_tokens: int | None,
        tokens: int | None,
        cost: float | None,
    ) -> None:
        i = max(0, int(input_tokens or 0))
        o = max(0, int(output_tokens or 0))
        self.input_tokens += i
        self.output_tokens += o
        self.tokens += max(0, int(tokens)) if tokens is not None else i + o
        if cost is not None:
            self.cost_usd += max(0.0, float(cost))
            self.cost_known = True
        elif self.price_per_mtok is not None and (input_tokens is not None or output_tokens is not None):
            p_in, p_out = self.price_per_mtok
            self.cost_usd += (i * p_in + o * p_out) / 1_000_000
            self.cost_known = True

    # ----------------------------------------------------------------- steps

    def step(
        self,
        tool_name: str,
        args: Any = None,
        *,
        tokens: int | None = None,
        cost: float | None = None,
    ) -> Step:
        """Record a tool call that is about to run.

        Raises ``BudgetExceeded`` or ``LoopDetected`` instead of returning if
        the call should not run. ``tokens`` / ``cost`` are a shortcut for
        ``record_usage`` when you track usage per step. Pass the returned
        Step to ``record_result`` once the tool has answered.
        """
        tool = str(tool_name)
        # Normalising can be slow for big arguments; do it outside the lock.
        norm = normalise(args, self.ignore_arg_keys)
        canon = dumps(norm)
        loose_text = loose(norm)
        nums = numbers(norm)
        wds = words(loose_text)
        fp = fingerprint(tool, canon)
        with self._lock:
            if self.tripped is not None:
                raise self.tripped
            self._ensure_started()
            self._finalize_last()

            current = Step(
                index=self.steps + 1,
                tool=tool,
                args=args,
                at_seconds=self.elapsed,
                _loose=loose_text,
                _fp=fp,
                _lfp=fingerprint(tool, loose_text),
                _numbers=nums,
                _words=wds,
                _novel_call=fp not in self._seen_calls,
                _excluded=tool in self.exclude_tools,
                _wait=tool in self.wait_tools or tool.lower() in self.wait_tools,
            )

            if tokens is not None or cost is not None:
                self._add_usage(None, None, tokens, cost)

            self._check_step(current)  # raises if the call must not run
            self.steps += 1
            self._history.append(current)
            self._count(current)
            if len(self._seen_calls) < _SEEN_CAP:
                self._seen_calls.add(fp)
            return current

    def _block(self, step: Step) -> None:
        step.blocked = True
        self._blocked = step
        self._count(step)

    def _count(self, step: Step) -> None:
        # grouped by loose text, so case/spacing variants of prose add up
        entry = self._counts.get(step._lfp)
        if entry is None:
            if len(self._counts) < _SEEN_CAP:
                self._counts[step._lfp] = [1, step]
        else:
            entry[0] += 1

    def _check_step(self, current: Step) -> None:
        if self.max_steps is not None and self.steps >= self.max_steps:
            self._block(current)
            raise self._trip(
                BudgetExceeded,
                "steps",
                f"hit max_steps={self.max_steps}; step {current.index} "
                f"({current.tool} {preview(current.args, 60)}) was not run",
                self.max_steps,
                self.steps,
            )
        budget = self._time_violation() or self._usage_violation()
        if budget is not None:
            self._block(current)
            raise self._trip(BudgetExceeded, *budget)

        if not current._excluded:
            self._check_repeats(current)

        if self.no_progress_steps is not None and self._stale >= self.no_progress_steps:
            self._block(current)
            raise self._trip(
                LoopDetected,
                "no_progress",
                f"{self._stale} steps in a row made no progress (nothing new came back)",
                self.no_progress_steps,
                self._stale,
            )

    def _near_identical(self, a: Step, b: Step) -> bool:
        if a._fp == b._fp:
            return True
        if self.similarity >= 1.0 or a._numbers != b._numbers:
            return False
        if a._loose != b._loose and jaccard(a.shingle_set(), b.shingle_set()) < self.similarity:
            return False
        return no_word_swapped(a._words, b._words)

    def _check_repeats(self, current: Step) -> None:
        window = list(self._history)[-(self.loop_window - 1) :] if self.loop_window > 1 else []

        # 1. Hard cap on exact repeats: results and progress don't matter.
        if self.max_exact_repeats is not None:
            same = [s for s in window if s._fp == current._fp and not s._excluded]
            if len(same) + 1 >= self.max_exact_repeats:
                span = current.index - same[0].index + 1
                self._block(current)
                raise self._trip(
                    LoopDetected,
                    "repeat",
                    f"{current.tool} was called {len(same) + 1} times with exactly the same arguments "
                    f"in the last {span} steps",
                    self.max_exact_repeats,
                    len(same) + 1,
                )

        # 2. Near-identical repeats with nothing new in between.
        if self.loop_threshold is None or current._wait:
            return
        counted: list[Step] = []
        for s in reversed(window):
            if s.tool == current.tool and not s._excluded and self._near_identical(s, current):
                counted.append(s)
            elif s.made_progress():
                break  # something new happened: earlier calls don't count
        counted.reverse()
        results = {m._result_fp for m in counted if m._result_fp is not None}
        # A result that changed between the counted calls means the tool is
        # still telling the agent something new (a job's status, say).
        if len(results) <= 1 and len(counted) + 1 >= self.loop_threshold:
            span = current.index - counted[0].index + 1
            self._block(current)
            kind = "the same" if all(m._fp == current._fp for m in counted) else "near-identical"
            got = " and got the same result each time" if results else ""
            raise self._trip(
                LoopDetected,
                "repeat",
                f"{current.tool} was called {len(counted) + 1} times with {kind} arguments "
                f"in the last {span} steps{got}, with nothing new in between",
                self.loop_threshold,
                len(counted) + 1,
            )

    # -------------------------------------------------------------- progress

    def record_result(self, result: Any, step: Step | None = None) -> None:
        """Attach a tool's result to its step (default: the latest step).

        Results make repeat detection smarter (calls whose results keep
        changing are not a loop), drive ``no_progress_steps`` and show up in
        the report. Never raises.
        """
        try:
            rfp = fingerprint("\x00result", dumps(normalise(result)))
        except Exception:  # pragma: no cover - normalise is defensive already
            rfp = None
        with self._lock:
            target = step if step is not None else (self._history[-1] if self._history else None)
            if target is None or target.blocked or target.result is not _UNSET:
                return
            target.result = result
            target._result_fp = rfp
            target._result_novel = rfp is None or rfp not in self._seen_results
            if rfp is not None and len(self._seen_results) < _SEEN_CAP:
                self._seen_results.add(rfp)

    def progress(self) -> None:
        """Tell the breaker the agent made real progress (resets ``no_progress_steps``)."""
        with self._lock:
            self._stale = 0
            for s in self._history:
                s._finalized = True

    def _finalize_last(self) -> None:
        for s in self._history:
            if s._finalized:
                continue
            s._finalized = True
            if s._excluded:
                continue
            made_progress = s._result_novel if s.result is not _UNSET else s._novel_call
            self._stale = 0 if made_progress else self._stale + 1

    # ------------------------------------------------------------- wrapping

    def guard(self, fn: F | None = None, *, name: str | None = None) -> Any:
        """Decorator for plain tool functions (sync or async).

        Each call goes through ``step()`` first and its return value is
        recorded with ``record_result()``::

            @breaker.guard
            def search(query: str) -> str: ...
        """

        def decorate(f: F) -> F:
            tool = name or getattr(f, "__name__", None) or type(f).__name__
            try:
                sig: inspect.Signature | None = inspect.signature(f)
            except (TypeError, ValueError):
                sig = None

            def call_args(a: tuple[Any, ...], kw: dict[str, Any]) -> Any:
                if sig is not None:
                    try:
                        bound = sig.bind(*a, **kw)
                        bound.apply_defaults()
                        return dict(bound.arguments)
                    except TypeError:
                        pass
                return {"args": list(a), "kwargs": kw}

            is_async = inspect.iscoroutinefunction(f) or inspect.iscoroutinefunction(
                getattr(f, "__call__", None)
            )
            if is_async:

                @functools.wraps(f)
                async def async_wrapper(*a: Any, **kw: Any) -> Any:
                    s = self.step(tool, call_args(a, kw))
                    result = await f(*a, **kw)
                    self.record_result(result, s)
                    return result

                return async_wrapper  # type: ignore[return-value]

            @functools.wraps(f)
            def wrapper(*a: Any, **kw: Any) -> Any:
                s = self.step(tool, call_args(a, kw))
                result = f(*a, **kw)
                if inspect.isawaitable(result):
                    # an async callable we couldn't spot up front
                    async def finish() -> Any:
                        value = await result
                        self.record_result(value, s)
                        return value

                    return finish()
                self.record_result(result, s)
                return result

            return wrapper  # type: ignore[return-value]

        if fn is not None:
            return decorate(fn)
        return decorate

    def __repr__(self) -> str:
        state = f"tripped={self.tripped.reason!r}" if self.tripped else "ok"
        return f"<Breaker {self.name!r} steps={self.steps} tokens={self.tokens} {state}>"
