"""Replay a recorded agent run through a Breaker.

Two input formats, one JSON object per line:

1. Claude Code / Claude Agent SDK ``stream-json`` output
   (``claude -p ... --output-format stream-json --verbose``). Message shapes
   from https://code.claude.com/docs/en/agent-sdk/typescript (SDKAssistantMessage,
   SDKUserMessage, SDKResultMessage):
   - ``{"type": "assistant", "message": {"id", "content": [{"type": "tool_use",
     "id", "name", "input"}], "usage": {"input_tokens", "output_tokens"}}}``
   - ``{"type": "user", "message": {"content": [{"type": "tool_result",
     "tool_use_id", "content"}]}}``
   - ``{"type": "result", "total_cost_usd": ...}``
   Several assistant lines from one model call share ``message.id`` and the
   same usage, so usage is counted once per id, as the cost-tracking guide says:
   https://code.claude.com/docs/en/agent-sdk/cost-tracking

2. A generic trace you can write from any framework:
   ``{"tool": "search", "args": {...}, "result": "...", "input_tokens": 120,
   "output_tokens": 30, "cost": 0.001, "t": 12.5}`` - every key but ``tool``
   is optional; a line with no ``tool`` but with tokens/cost is a model call.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterable, Iterator

from .core import Breaker, BreakerTripped, Step

__all__ = ["Event", "ReplayClock", "ReplayResult", "TraceError", "read_events", "replay"]


class TraceError(ValueError):
    """The trace can't be replayed (bad numbers, nothing recognisable...)."""

    warnings: list[str] = []


def _num(obj: dict[str, Any], key: str, where: str) -> float | None:
    """A finite number from ``obj[key]``, None if missing; TraceError otherwise."""
    if key not in obj or obj[key] is None:
        return None
    v = obj[key]
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or v in (float("inf"), float("-inf")):
        raise TraceError(f"{where}: {key} must be a number, got {json.dumps(v, default=str)[:40]}")
    return v


@dataclass
class Event:
    kind: str  # "tool" | "result" | "usage" | "cost_total"
    t: float | None = None
    tool: str = ""
    args: Any = None
    call_id: str | None = None
    result: Any = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    tokens: int | None = None
    cost: float | None = None


class ReplayClock:
    """A clock that reads the timestamps in the file."""

    def __init__(self) -> None:
        self.now = 0.0
        self._first: float | None = None
        self.seen_time = False

    def set(self, t: float | None) -> None:
        if t is None:
            return
        if self._first is None:
            self._first = t
        self.seen_time = True
        self.now = max(self.now, t - self._first)

    def __call__(self) -> float:
        return self.now


def _ts(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str) and value:
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
    return None


def _text(content: Any) -> Any:
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            else:
                parts.append(json.dumps(block, sort_keys=True, default=str))
        return "\n".join(parts)
    return content


def _claude_events(obj: dict[str, Any], seen_ids: set[str], where: str) -> Iterator[Event]:
    typ = obj.get("type")
    t = _ts(obj.get("timestamp"))
    msg = obj.get("message") if isinstance(obj.get("message"), dict) else {}
    if typ == "assistant":
        mid = msg.get("id")
        usage = msg.get("usage")
        if isinstance(usage, dict) and (mid is None or mid not in seen_ids):
            if mid is not None:
                seen_ids.add(mid)
            yield Event(
                "usage",
                t=t,
                input_tokens=int(_num(usage, "input_tokens", where) or 0),
                output_tokens=int(_num(usage, "output_tokens", where) or 0),
            )
        content = msg.get("content")
        for block in content if isinstance(content, list) else []:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                yield Event("tool", t=t, tool=str(block.get("name", "tool")), args=block.get("input"), call_id=block.get("id"))
    elif typ == "user":
        content = msg.get("content")
        for block in content if isinstance(content, list) else []:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                yield Event("result", t=t, call_id=block.get("tool_use_id"), result=_text(block.get("content")))
    elif typ == "result":
        cost = obj.get("total_cost_usd")
        if isinstance(cost, (int, float)) and not isinstance(cost, bool):
            yield Event("cost_total", t=t, cost=float(cost))


def _generic_events(obj: dict[str, Any], where: str) -> Iterator[Event]:
    t = _ts(obj.get("t", obj.get("timestamp")))
    has_usage = any(k in obj for k in ("input_tokens", "output_tokens", "tokens", "cost"))
    if has_usage:
        i, o, tok = (_num(obj, k, where) for k in ("input_tokens", "output_tokens", "tokens"))
        yield Event(
            "usage",
            t=t,
            input_tokens=None if i is None else int(i),
            output_tokens=None if o is None else int(o),
            tokens=None if tok is None else int(tok),
            cost=_num(obj, "cost", where),
        )
    if "tool" in obj:
        if not isinstance(obj["tool"], str) or not obj["tool"]:
            raise TraceError(f"{where}: tool must be a non-empty string, got {json.dumps(obj['tool'], default=str)[:40]}")
        yield Event("tool", t=t, tool=obj["tool"], args=obj.get("args"), call_id=obj.get("id"))
        if "result" in obj:
            yield Event("result", t=t, call_id=obj.get("id"), result=obj["result"])


def detect_format(objs: list[dict[str, Any]]) -> str:
    for obj in objs:
        if "tool" in obj:
            return "generic"
        if obj.get("type") in ("assistant", "user", "result", "system", "stream_event") and (
            "message" in obj or "session_id" in obj
        ):
            return "claude"
    return "generic"


def read_events(lines: Iterable[str], fmt: str = "auto") -> tuple[list[Event], str, list[str]]:
    """Parse JSONL lines into events. Returns (events, format used, warnings).

    Raises ``TraceError`` for a bad number or a file with nothing in it that
    could be replayed, so a broken trace is never reported as a clean run.
    """
    if fmt not in ("auto", "claude", "generic"):
        raise TraceError(f"unknown format {fmt!r} (use auto, claude or generic)")
    objs: list[tuple[int, dict[str, Any]]] = []
    warnings: list[str] = []
    lines = list(lines)
    last = max((n for n, line in enumerate(lines, 1) if line.strip()), default=0)
    for n, line in enumerate(lines, 1):
        line = line.strip().lstrip("\ufeff")
        if not line:
            continue
        try:
            obj = json.loads(line)
        except (ValueError, RecursionError):
            if n == last and objs:
                # A cut-off last line usually means a trace that's still being
                # written or got truncated: don't call a partial run clean.
                err = TraceError(f"line {n}: the last line isn't valid JSON (truncated trace?)")
                err.warnings = warnings
                raise err
            warnings.append(f"line {n}: not JSON, skipped")
            continue
        if not isinstance(obj, dict):
            warnings.append(f"line {n}: a JSON {type(obj).__name__}, not an object, skipped")
            continue
        objs.append((n, obj))
    if fmt == "auto":
        fmt = detect_format([o for _, o in objs])
    events: list[Event] = []
    seen_ids: set[str] = set()
    for n, obj in objs:
        where = f"line {n}"
        events.extend(_claude_events(obj, seen_ids, where) if fmt == "claude" else _generic_events(obj, where))
    if not events:
        err = TraceError(
            f"found no tool calls or usage to replay (read it as {fmt} JSONL: one JSON object per line)"
        )
        err.warnings = warnings
        raise err
    return events, fmt, warnings


@dataclass
class ReplayResult:
    trip: BreakerTripped | None
    tool_calls_in_file: int
    timed: bool


def replay(events: list[Event], breaker: Breaker, clock: ReplayClock | None = None) -> ReplayResult:
    """Feed events to ``breaker`` until it trips or the events run out."""
    total = sum(1 for e in events if e.kind == "tool")
    steps: dict[str, Step] = {}
    trip: BreakerTripped | None = None
    try:
        for e in events:
            if clock is not None:
                clock.set(e.t)
            if e.kind == "usage":
                breaker.record_usage(
                    input_tokens=e.input_tokens, output_tokens=e.output_tokens, tokens=e.tokens, cost=e.cost
                )
            elif e.kind == "tool":
                s = breaker.step(e.tool, e.args)
                if e.call_id:
                    steps[str(e.call_id)] = s
            elif e.kind == "result":
                breaker.record_result(e.result, steps.get(str(e.call_id)) if e.call_id else None)
            elif e.kind == "cost_total" and e.cost is not None:
                extra = e.cost - (breaker.cost_usd if breaker.cost_known else 0.0)
                breaker.record_usage(cost=max(0.0, extra))
    except BreakerTripped as exc:
        trip = exc
    return ReplayResult(trip, total, bool(clock and clock.seen_time))
