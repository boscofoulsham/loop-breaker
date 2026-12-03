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
import itertools
import logging
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, TypeVar

from .report import Report, StepView
from .similarity import (
    dumps,
    fingerprint,
    has_shell_sleep,
    jaccard,
    loose,
    mask_digits,
    mask_wide,
    mask_times,
    mask_volatile,
    no_word_swapped,
    normalise,
    normalise_result,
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
    "LoopWarning",
    "Step",
    "find_trip",
]

log = logging.getLogger("loop_breaker")
_HISTORY_CAP = 2000  # steps kept for loop detection when loop_window is None

F = TypeVar("F", bound=Callable[..., Any])

_UNSET: Any = object()
_SEEN_CAP = 100_000  # distinct call/result fingerprints remembered per run
_PAIR_CACHE_CAP = 50_000  # near-identical verdicts remembered per run
_RECENT_IN_REPORT = 10
_TOP_REPEATS = 3
_COST_EPSILON = 1e-9  # so 0.1 + 0.2 "exactly at" a 0.3 limit doesn't trip
# Warnings for one loop in one run (the first, and re-warnings after it was
# broken and came back). A long-poll worker whose queue empties and refills
# would otherwise warn after every idle gap for as long as it runs.
_MAX_WARNINGS_PER_LOOP = 3
_MASK_ARGS_LIMIT = 65_536  # longer (times-masked) arguments keep their ids for the cycle rule
_MAX_WIDE_IN_RESULT = 16  # an answer with more wider-shape ids than this is never "only a fresh id changed"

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
    """Only raised with ``on_loop="stop"``. The agent repeated a call
    (``reason == "repeat"``), went round a short cycle of calls
    (``"cycle"``) or stopped making progress (``"no_progress"``)."""


@dataclass(frozen=True)
class LoopWarning:
    """A loop signal. With ``on_loop="warn"`` (the default) the run goes on;
    the warning is logged, passed to ``on_warning`` and kept in
    ``breaker.warnings`` and the report."""

    kind: str  # "repeat" | "cycle" | "no_progress"
    message: str
    step: StepView
    breaker: str

    def __str__(self) -> str:
        return f"loop-breaker warning [{self.breaker}] at step {self.step.index}: {self.message}"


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
    _mfp: str = field(repr=False, default="")  # tool + args with times masked (the cycle rule)
    _vfp: str = field(repr=False, default="")  # tool + args with times, dates and ids masked (see vfp())
    _tm: str | None = field(repr=False, default=None)  # times-masked args, until vfp() needs them
    _ids: frozenset[str] = field(repr=False, default=frozenset())  # ids and dates vfp() masked
    _wide: frozenset[str] = field(repr=False, default=frozenset())  # wider-shape ids vfp() masked
    _shingles: frozenset[str] | None = field(repr=False, default=None)
    result: Any = field(repr=False, default=_UNSET)
    _result_fp: str | None = field(repr=False, default=None)
    _mresult: str | None = field(repr=False, default=None)
    _wresult: str | None = field(repr=False, default=None)  # result with wider-shape ids masked too
    _rwide: frozenset[str] = field(repr=False, default=frozenset())  # those ids
    _result_novel: bool | None = field(repr=False, default=None)
    _dresult: str | None = field(repr=False, default=None)  # result with digits masked too
    _digit_only: bool = field(repr=False, default=False)  # only numbers changed since the same call
    _finalized: bool = field(repr=False, default=False)
    blocked: bool = False

    def made_progress(self) -> bool:
        """A call not seen before, or a result not seen before (timestamps,
        durations and ids masked)."""
        return self._novel_call or self._result_novel is True

    def vfp(self) -> str:
        """Fingerprint with ids and dates in the arguments masked too. Only
        the cycle rule needs it, and only for an anchored round, so it is
        worked out on demand: masking costs more than the rest of a step."""
        if not self._vfp:
            if self._tm is None:
                self._vfp = self._mfp
            else:
                ids: set[str] = set()
                wide: set[str] = set()
                self._vfp = fingerprint(self.tool, mask_wide(mask_volatile(self._tm, ids), wide))
                self._ids, self._wide = frozenset(ids), frozenset(wide)
            self._tm = None
        return self._vfp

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


def _rotation(calls: tuple[str, ...]) -> tuple[str, ...]:
    """The same cycle read from any starting point: A->B and B->A are one loop."""
    return min(calls[i:] + calls[:i] for i in range(len(calls)))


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

    Hard limits (``max_steps``, ``max_seconds``, ``max_tokens``,
    ``max_cost_usd``) always stop the run: they are exact. Loop detection is
    a heuristic, so by default it only warns (``on_loop="warn"``): the
    warning is logged, passed to ``on_warning`` and kept in the report, and
    the run goes on. ``on_loop="stop"`` makes loop signals raise
    ``LoopDetected`` instead.

    Loop signals, all counted over the whole run since the last time
    something new happened (a call not seen before, or a result not seen
    before with timestamps, durations and ids masked):

    - repeat: the ``loop_threshold``-th near-identical call to one tool
      with nothing new in between. Waits (``wait_tools``, or a shell command
      that sleeps) between them make them a poll, not a repeat.
    - exact repeat: the ``max_exact_repeats``-th call with exactly the same
      tool and arguments since anything new happened, even with waits in
      between. A new answer from that call resets the count, except when the
      call came straight back (no wait) and only numbers or ids changed:
      "issue #41" then "issue #42" is a duplicate side effect.
    - cycle: the last ``cycle_repeats`` rounds of a 2-4 call pattern were
      the same calls with the same (masked) results. Times in the arguments
      are masked; ids and dates too, as long as one call of the round is the
      same every round (a fresh draft or idempotency key each try).
    - no progress (off by default): ``no_progress_steps`` steps in a row
      with nothing new.

    Args:
        max_steps: tool calls allowed. The next one raises ``BudgetExceeded``.
        max_seconds: wall time allowed for the run, counted from its first
            event (or from ``start()`` / entering ``with breaker:``). Checked
            at every event, so a single call that hangs is not interrupted.
        max_cost_usd: spend allowed, from costs you report or ``price_per_mtok``.
        max_tokens: input + output tokens allowed.
        loop_window: how many earlier steps the repeat rules may look back
            over. ``None`` (default) means the whole run (the last 2,000 steps).
            The cycle rule always looks at the last ``k * cycle_repeats``
            calls (up to 12 at the default), whatever the window.
        loop_threshold: near-identical calls that count as a repeat
            (``None`` turns it off).
        similarity: 0-1. How alike two calls' arguments must be to count as
            the same call (character-trigram Jaccard on loosened args). Calls
            whose numbers differ (page=2 vs page=3, also inside strings) or
            where a word was swapped for another never match. ``1.0`` means
            exact matches only.
        on_loop: ``"warn"`` (default) or ``"stop"``.
        on_warning: called with a ``LoopWarning`` once per stall (after a
            warning, nothing more is reported until something new happens,
            and the same loop is reported again only once it has been broken:
            the repeated call got a different answer, or the cycle stopped
            going round; at most 3 warnings per loop in a run). Raising from
            it stops the run with your exception.
        max_exact_repeats: see above (``None`` turns it off).
        cycle_repeats: rounds of a 2-4 call cycle that count as a loop
            (``None`` turns it off).
        no_progress_steps: steps in a row with nothing new that count as a
            loop (default ``None``, off; waits and excluded tools don't count
            either way). A step is new if its result (masked) wasn't seen
            before, or, with no result recorded, if its call wasn't. Off by
            default because a batch of different writes that each answer
            "ok" has nothing new either. ``breaker.progress()`` resets it.
        exclude_tools: tool names never treated as loops. They still count
            towards ``max_steps``.
        wait_tools: tools that only pass time, matched in any case. Passing
            it replaces the default list (``sleep``, ``wait``, ``wait_for``,
            ``wait_seconds``, ``delay``, ``pause``, ``time_sleep``,
            ``asyncio_sleep``).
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
        loop_window: int | None = None,
        loop_threshold: int | None = 6,
        similarity: float = 0.85,
        *,
        on_loop: str = "warn",
        on_warning: Callable[[LoopWarning], Any] | None = None,
        max_exact_repeats: int | None = 10,
        cycle_repeats: int | None = 3,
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
        if on_loop not in ("warn", "stop"):
            raise ValueError(f'on_loop must be "warn" or "stop", got {on_loop!r}')
        if on_warning is not None and not callable(on_warning):
            raise TypeError("on_warning must be callable")
        for label, value in (
            ("loop_threshold", loop_threshold),
            ("max_exact_repeats", max_exact_repeats),
            ("cycle_repeats", cycle_repeats),
        ):
            if value is None:
                continue
            _positive(label, value, integer=True)
            if value < 2:
                raise ValueError(f"{label} must be at least 2 (or None to turn it off)")
            if loop_window is not None and value > loop_window:
                raise ValueError(
                    f"{label} ({value}) can't be larger than loop_window ({loop_window}): "
                    f"lower {label} too, set it to None, or leave loop_window unset (the whole run)"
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
        self.loop_window = int(loop_window) if loop_window is not None else None
        self.on_loop = on_loop
        self.on_warning = on_warning
        self.cycle_repeats = cycle_repeats
        self.loop_threshold = loop_threshold
        self.similarity = float(similarity)
        self.no_progress_steps = no_progress_steps
        self.max_exact_repeats = max_exact_repeats
        self.exclude_tools = frozenset(exclude_tools)
        self.wait_tools = frozenset(str(t).lower() for t in wait_tools)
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
            on_loop=self.on_loop,
            on_warning=self.on_warning,
            max_exact_repeats=self.max_exact_repeats,
            cycle_repeats=self.cycle_repeats,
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
            # The cycle rule always needs the last 4 * cycle_repeats calls, so
            # keep at least that many whatever loop_window says.
            keep = max(self.loop_window or _HISTORY_CAP, _RECENT_IN_REPORT, 4 * (self.cycle_repeats or 0))
            self._history: deque[Step] = deque(maxlen=keep)
            self.warnings: list[LoopWarning] = []
            self._warned: set[Any] = set()
            self._warn_counts: dict[Any, int] = {}  # loop signature -> warnings given for it
            self._warned_since_progress = False
            self._blocked: Step | None = None
            self._seen_calls: set[str] = set()
            self._seen_results: set[str] = set()
            self._counts: dict[str, list[Any]] = {}  # fp -> [count, first Step]
            self._stale = 0
            self._pairs: dict[tuple[str, str], bool] = {}  # near-identical verdicts by fingerprint
            self._last_by_call: dict[str, Step] = {}  # fp -> latest step with that call and a result
            self._answer_ids: dict[str, int] = {}  # id or date -> first step whose answer showed it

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
            "on_loop": self.on_loop,
            "loop_threshold": self.loop_threshold,
            "loop_window": self.loop_window,
            "similarity": self.similarity if self.loop_threshold else None,
            "max_exact_repeats": self.max_exact_repeats,
            "cycle_repeats": self.cycle_repeats,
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
            warnings=[str(w) for w in self.warnings],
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
        times_masked = mask_times(canon)
        mfp = fingerprint(tool, times_masked)
        is_wait = tool.lower() in self.wait_tools or has_shell_sleep(norm)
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
                _wait=is_wait,
                _mfp=mfp,
                # Ids are only masked in arguments up to 64 KB: a fresh-id
                # loop's calls are small, and masking costs ~0.5 ms per KB.
                _tm=times_masked if len(times_masked) <= _MASK_ARGS_LIMIT else None,
            )

            if tokens is not None or cost is not None:
                self._add_usage(None, None, tokens, cost)

            warnings = self._check_step(current)  # raises if the call must not run
            self.steps += 1
            self._history.append(current)
            if self.cycle_repeats is not None and len(self._history) > 4 * self.cycle_repeats:
                # out of the cycle rule's reach: it will never need vfp()
                self._history[-4 * self.cycle_repeats - 1]._tm = None
            self._count(current)
            if len(self._seen_calls) < _SEEN_CAP:
                self._seen_calls.add(fp)
        for w in warnings:  # outside the lock: the callback may do anything
            log.warning("%s", w)
            if self.on_warning is not None:
                self.on_warning(w)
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

    def _check_step(self, current: Step) -> list[LoopWarning]:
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

        signals: list[tuple[str, str, Any, Any, Any]] = []
        if not current._excluded:
            signals.extend(self._loop_signals(current))
        if self.no_progress_steps is not None and self._stale >= self.no_progress_steps:
            signals.append(
                (
                    "no_progress",
                    f"{self._stale} steps in a row made no progress (nothing new came back)",
                    self.no_progress_steps,
                    self._stale,
                    ("no_progress",),
                )
            )
        if not current._excluded and not current._wait:
            # A cycle that didn't go round at this step has been broken: if
            # it comes back later, that's a new stall and is warned again. A
            # steady cycle fires at every step, so it stays warned once.
            fired = {sig for *_, sig in signals}
            self._warned = {w for w in self._warned if w[0] != "cycle" or w in fired}
        if not signals:
            return []
        if self.on_loop == "stop":
            kind, message, limit, value, _ = signals[0]
            self._block(current)
            raise self._trip(LoopDetected, kind, message, limit, value)
        out = []
        for kind, message, limit, value, signature in signals:
            if signature in self._warned:
                continue  # once per loop, until the loop is broken
            if self._warned_since_progress:
                continue  # this stall has already been reported; wait for something new
            given = self._warn_counts.get(signature, 0)
            if given >= _MAX_WARNINGS_PER_LOOP:
                continue  # it keeps coming back; said so in the last warning
            self._warned.add(signature)
            if len(self._warn_counts) < _SEEN_CAP or signature in self._warn_counts:
                self._warn_counts[signature] = given + 1
            if given + 1 == _MAX_WARNINGS_PER_LOOP:
                message += (
                    f" (warning {_MAX_WARNINGS_PER_LOOP} for this loop: it won't be reported again in this run;"
                    " if it is expected, put the tool in exclude_tools)"
                )
            w = LoopWarning(kind=kind, message=message, step=current.view(), breaker=self.name)
            self.warnings.append(w)
            out.append(w)
            self._warned_since_progress = True
        return out

    def _near_identical(self, a: Step, b: Step) -> bool:
        if a._fp == b._fp:
            return True
        # A stuck run compares the same few calls again and again: remember
        # the verdict so each step stays cheap however long the run gets.
        key = (a._fp, b._fp) if a._fp < b._fp else (b._fp, a._fp)
        verdict = self._pairs.get(key)
        if verdict is None:
            verdict = self._compare(a, b)
            if len(self._pairs) >= _PAIR_CACHE_CAP:
                self._pairs.clear()
            self._pairs[key] = verdict
        return verdict

    def _compare(self, a: Step, b: Step) -> bool:
        if self.similarity >= 1.0 or a._numbers != b._numbers:
            return False
        if a._loose != b._loose and jaccard(a.shingle_set(), b.shingle_set()) < self.similarity:
            return False
        return no_word_swapped(a._words, b._words)

    def _lookback(self) -> Iterable[Step]:
        """Earlier steps the repeat rules may look at, newest first."""
        if self.loop_window is None:
            return reversed(self._history)
        return itertools.islice(reversed(self._history), self.loop_window)

    def _loop_signals(self, current: Step) -> list[tuple[str, str, Any, Any, Any]]:
        out: list[tuple[str, str, Any, Any, Any]] = []

        # 1. Exact repeats since anything new happened, run-wide. Waits don't
        #    reset it; a new result from the same call does.
        if self.max_exact_repeats is not None:
            count, first, numbers_only = 1, current.index, False
            for s in self._lookback():
                if count >= self.max_exact_repeats:
                    break  # enough to flag it; no need to look further back
                if s._wait and s._fp != current._fp:
                    continue
                if s._fp == current._fp:
                    if s._result_novel and not s._novel_call and not s._digit_only:
                        break  # this call got a new answer: count from after it
                    numbers_only = numbers_only or s._digit_only
                    count += 1
                    first = s.index
                    if s._novel_call:
                        break  # the original call
                elif s.made_progress():
                    break
            if count >= self.max_exact_repeats:
                out.append(
                    (
                        "repeat",
                        f"{current.tool} was called {count} times with exactly the same arguments "
                        f"in the last {current.index - first + 1} steps, with nothing new in between"
                        + (" (only numbers or ids in its results changed)" if numbers_only else ""),
                        self.max_exact_repeats,
                        count,
                        ("repeat", current.tool, current._lfp),  # same loop as rule 2: warn once
                    )
                )

        # 2. Near-identical repeats with nothing new and no wait in between.
        if self.loop_threshold is not None and not current._wait:
            counted: list[Step] = []
            for s in self._lookback():
                if len(counted) + 1 >= self.loop_threshold:
                    break  # enough to flag it
                if s.tool == current.tool and not s._excluded and self._near_identical(s, current):
                    if s._result_novel and not s._novel_call and counted:
                        break  # the answer changed here (a poll that's moving)
                    counted.append(s)
                    if s._result_novel and not s._novel_call:
                        break
                elif s._wait or s.made_progress():
                    break
            if len(counted) + 1 >= self.loop_threshold:
                first = counted[-1].index
                kind = "the same" if all(m._fp == current._fp for m in counted) else "near-identical"
                out.append(
                    (
                        "repeat",
                        f"{current.tool} was called {len(counted) + 1} times with {kind} arguments "
                        f"in the last {current.index - first + 1} steps, with nothing new in between",
                        self.loop_threshold,
                        len(counted) + 1,
                        ("repeat", current.tool, current._lfp),
                    )
                )

        # 3. Short cycles: the same 2-4 calls, with the same (masked) results,
        #    round after round. Calls match with times, dates and ids in
        #    their arguments masked, so a timestamped note, a new draft id or
        #    a fresh idempotency key each round doesn't hide the loop. But at
        #    least one call of the round must be the same every round (times
        #    masked): the create or re-read that sits next to the fresh id.
        #    In a batch every call names its own item (label then archive
        #    each email), so a batch is not a cycle. And an id-masked match
        #    must look like a fresh id (see _fresh_ids): not an item that an
        #    answer listed before the loop.
        if self.cycle_repeats is not None:
            rounds = self.cycle_repeats
            longest = 4 * rounds
            seq = list(itertools.islice(reversed(self._history), longest - 1))[::-1] + [current]
            for k in (2, 3, 4):
                need = k * rounds
                if len(seq) < need:
                    break
                tail = seq[-need:]
                if any(s._wait or s._excluded for s in tail):
                    continue
                if len({s._mfp for s in tail[:k]}) < 2:
                    continue  # one call repeated: that's a repeat, not a cycle
                if not all(tail[j]._mresult is not None for j in range(need - 1)):
                    continue
                if not any(all(tail[p + r * k]._mfp == tail[p]._mfp for r in range(1, rounds)) for p in range(k)):
                    continue  # no call is the same every round: a batch, not a cycle
                same = all(
                    (
                        tail[j]._mfp == tail[j - k]._mfp
                        or (tail[j].vfp() == tail[j - k].vfp() and self._fresh_ids(tail[j], tail[j - k]))
                    )
                    and (
                        tail[j]._mresult is None
                        or tail[j - k]._mresult is None
                        or tail[j]._mresult == tail[j - k]._mresult
                        or self._only_fresh_id_changed(tail[j], tail[j - k], tail)
                    )
                    for j in range(k, need)
                )
                if same:
                    names = " -> ".join(s.tool for s in tail[:k])
                    out.append(
                        (
                            "cycle",
                            f"the same {k} calls ({names}) went round {rounds} times "
                            f"with the same results"
                            + (
                                ""
                                if all(tail[j]._mfp == tail[j - k]._mfp for j in range(k, need))
                                else " (only ids or dates in the arguments changed)"
                            ),
                            rounds,
                            rounds,
                            # ids masked: a fresh id each round is still the same loop
                            ("cycle", _rotation(tuple(s.vfp() for s in tail[-k:]))),
                        )
                    )
                    break
        return out

    def _fresh_ids(self, a: Step, b: Step) -> bool:
        """``a`` (the later call) and ``b`` (the same call a round earlier)
        match only with ids masked. Is the id that changed a fresh one made
        each round, rather than the next item of a batch?

        - An id of the wider shapes (``sbx_...``, compact tokens) counts only
          if a tool's answer showed it before the call: a tool made it.
        - If an id that only the later call names was shown by an answer
          before the earlier call ran, it is an item of a list the agent is
          working through: a batch, not a loop. In a fresh-id loop the later
          call's id is made after the earlier call ran (by the create call's
          answer in between), or never shown (an idempotency key). This
          doesn't depend on where the window starts, so a batch that re-reads
          the same list before each item is a batch too.
        """
        shown = self._answer_ids
        only_a = (a._ids | a._wide) - (b._ids | b._wide)
        only_b = (b._ids | b._wide) - (a._ids | a._wide)
        for s, changed in ((a, only_a), (b, only_b)):
            for t in changed & s._wide:
                first = shown.get(t)
                if first is None or first >= s.index:
                    return False
        return not any(shown.get(t, b.index) < b.index for t in only_a)

    @staticmethod
    def _only_fresh_id_changed(a: Step, b: Step, tail: list[Step]) -> bool:
        """The answers of ``a`` and ``b`` differ only in ids of the wider
        shapes (``sbx_...``, compact tokens), and the loop uses every one of
        those ids in its arguments: the create call of a fresh-id loop whose
        ids aren't masked in answers. The newest answer's own ids are let
        off: the loop can't have used them yet (a failed answer that names
        the id to retry with), so a steady loop matches on every call."""
        if a._wresult is None or a._wresult != b._wresult or a._wresult == a._mresult:
            return False
        changed = a._rwide ^ b._rwide
        newest = next((s for s in reversed(tail) if s._mresult is not None), None)
        if newest is not None:
            changed -= newest._rwide
        used: set[str] = set()
        for s in tail:
            s.vfp()
            used |= s._wide
        return changed <= used

    # -------------------------------------------------------------- progress

    def record_result(self, result: Any, step: Step | None = None) -> None:
        """Attach a tool's result to its step (default: the latest step).

        Results make repeat detection smarter (calls whose results keep
        changing are not a loop), drive ``no_progress_steps`` and show up in
        the report. Never raises.
        """
        ids: set[str] = set()
        wide: set[str] = set()
        try:
            masked = mask_volatile(dumps(normalise_result(result, ids)), ids)
            rfp = fingerprint("\x00result", masked)
            dfp = fingerprint("\x00result", mask_digits(masked))
            wmasked = mask_wide(masked, wide)
            wfp = fingerprint("\x00result", wmasked) if wide and len(wide) <= _MAX_WIDE_IN_RESULT else rfp
        except Exception:  # pragma: no cover - normalise is defensive already
            rfp = dfp = wfp = None
        with self._lock:
            target = step if step is not None else (self._history[-1] if self._history else None)
            if target is None or target.blocked or target.result is not _UNSET:
                return
            target.result = result
            target._result_fp = rfp
            target._mresult = rfp
            target._wresult = wfp
            if wfp != rfp:
                target._rwide = frozenset(wide)
            target._result_novel = rfp is None or rfp not in self._seen_results
            target._dresult = dfp
            # The same call again straight after itself (nothing in between,
            # not even a wait) and only the numbers in its answer changed:
            # "sent, id 41" then "sent, id 42" is a duplicate side effect, not
            # news. Only the exact-repeat cap uses this; for every other rule a
            # changed number is progress.
            prev = self._last_by_call.get(target._fp)
            if prev is None or prev.index < target.index:
                if (
                    prev is not None
                    and prev.index == target.index - 1  # straight after it: nothing in between
                    and dfp is not None
                    and prev._dresult == dfp
                    and not target._wait
                ):
                    target._digit_only = True
                if prev is not None or len(self._last_by_call) < _SEEN_CAP:
                    self._last_by_call[target._fp] = target
            if rfp is not None and len(self._seen_results) < _SEEN_CAP:
                self._seen_results.add(rfp)
            # Ids an answer showed: the cycle rule tells a batch over listed
            # items from a loop that makes a fresh id each round.
            shown = self._answer_ids
            for t in ids | wide:
                first = shown.get(t)
                if first is None:
                    if len(shown) < _SEEN_CAP:
                        shown[t] = target.index
                elif target.index < first:
                    shown[t] = target.index

    def progress(self) -> None:
        """Tell the breaker the agent made real progress (resets ``no_progress_steps``)."""
        with self._lock:
            self._unstale()
            for s in self._history:
                s._finalized = True

    def _finalize_last(self) -> None:
        # Steps are finalised in order, so only the newest few can be pending.
        pending = list(itertools.takewhile(lambda s: not s._finalized, reversed(self._history)))
        for s in reversed(pending):
            s._finalized = True
            if s._excluded or s._wait:
                continue  # neutral: neither progress nor a wasted step
            made_progress = s._result_novel if s.result is not _UNSET else s._novel_call
            if made_progress:
                self._unstale()
            else:
                self._stale += 1
            if s.result is not _UNSET and s._result_novel and not s._digit_only:
                # This call got a new answer (not just a new number straight
                # after itself): its repeat loop is broken, so a later stall
                # of the same call is a new loop and is warned again.
                self._warned.discard(("repeat", s.tool, s._lfp))

    def _unstale(self) -> None:
        self._stale = 0
        self._warned_since_progress = False
        self._warned.discard(("no_progress",))  # a later stall is a new loop: warn again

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
