"""The summary loop-breaker prints when it stops a run."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class StepView:
    """One tool call as it appears in a report."""

    index: int
    tool: str
    args: str
    result: str | None
    at_seconds: float
    blocked: bool = False

    def line(self) -> str:
        text = f"#{self.index:<3} {self.tool} {self.args}"
        if self.blocked:
            text += "   <- blocked"
        elif self.result is not None:
            text += f"   -> {self.result}"
        return text


@dataclass(frozen=True)
class Report:
    """What happened in a run, frozen at the moment the breaker tripped.

    ``reason`` is one of ``"steps"``, ``"time"``, ``"tokens"``, ``"cost"``,
    ``"repeat"``, ``"cycle"``, ``"no_progress"``, or ``None`` when nothing
    tripped. ``warnings`` lists the loop warnings given in warn mode.
    """

    name: str
    reason: str | None
    message: str
    limit: Any
    value: Any
    steps: int
    elapsed_seconds: float
    tokens: int
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    blocked: StepView | None
    recent: list[StepView] = field(default_factory=list)
    top_repeats: list[tuple[int, str, str]] = field(default_factory=list)
    limits: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def tripped(self) -> bool:
        return self.reason is not None

    def to_dict(self) -> dict[str, Any]:
        """Plain dict, safe to pass to ``json.dumps``."""
        d = asdict(self)
        d["top_repeats"] = [
            {"count": c, "tool": t, "args": a} for c, t, a in self.top_repeats
        ]
        return d

    def usage_line(self) -> str:
        parts = [
            f"{self.steps} step{'s' if self.steps != 1 else ''} run",
            f"{self.elapsed_seconds:.1f}s",
            f"{self.tokens:,} tokens",
        ]
        parts.append("cost unknown" if self.cost_usd is None else f"${self.cost_usd:.4f}")
        return " | ".join(parts)

    def __str__(self) -> str:
        if self.reason is None:
            head = f"loop-breaker [{self.name}]: no limit hit"
        else:
            head = f"loop-breaker stopped [{self.name}]: {self.message}"
        lines = [head, f"  usage    {self.usage_line()}"]
        set_limits = ", ".join(
            f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}"
            for k, v in self.limits.items()
            if v is not None
        )
        if set_limits:
            lines.append(f"  limits   {set_limits}")
        if self.blocked is not None:
            lines.append(f"  blocked  {self.blocked.tool} {self.blocked.args}")
        if self.recent:
            lines.append("  last steps")
            lines.extend(f"    {s.line()}" for s in self.recent)
        if self.warnings:
            lines.append(f"  loop warnings ({len(self.warnings)})")
            lines.extend(f"    {w}" for w in self.warnings[:10])
        repeats = [r for r in self.top_repeats if r[0] > 1]
        if repeats:
            lines.append("  most repeated calls")
            lines.extend(f"    {c}x  {t} {a}" for c, t, a in repeats)
        return "\n".join(lines)
