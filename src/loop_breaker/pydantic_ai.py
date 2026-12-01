"""Pydantic AI adapter: a capability.

    from pydantic_ai import Agent
    from loop_breaker import Breaker
    from loop_breaker.pydantic_ai import LoopBreakerCapability

    breaker = Breaker(max_seconds=120, loop_threshold=3)
    agent = Agent("openai:gpt-5.2", capabilities=[LoopBreakerCapability(breaker)])

API this relies on (checked against pydantic-ai-slim 2.77.0):
- Subclass ``AbstractCapability`` and override hooks, pass with ``capabilities=[...]``
  https://pydantic.dev/docs/ai/capabilities/custom/
- Hooks used: before_model_request(ctx, request_context),
  after_model_request(ctx, *, request_context, response),
  before_tool_execute(ctx, *, call, tool_def, args),
  after_tool_execute(ctx, *, call, tool_def, args, result)
  https://pydantic.dev/docs/ai/core-concepts/hooks/
- Usage per response: ``response.usage.input_tokens``, ``output_tokens`` and
  ``cost`` (a best-effort USD Decimal, or None when it can't be priced).

Exceptions raised in these hooks propagate out of ``agent.run()`` unchanged.
Pydantic AI already has ``UsageLimits`` (requests, tool calls, tokens, cost);
use them. This capability adds repeat/no-progress detection, a wall-clock
limit and the shared report.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

try:
    from pydantic_ai.capabilities import AbstractCapability
except ImportError as e:  # pragma: no cover - depends on what's installed
    raise ImportError(
        "loop_breaker.pydantic_ai needs pydantic-ai-slim>=2.77. Install it with: pip install 'loop-breaker[pydantic-ai]'"
    ) from e

from .core import Breaker, Step

__all__ = ["LoopBreakerCapability"]


@dataclass
class LoopBreakerCapability(AbstractCapability[Any]):
    """Pass as ``Agent(..., capabilities=[LoopBreakerCapability(breaker)])``."""

    breaker: Breaker
    _steps: dict[str, Step] = field(default_factory=dict, init=False, repr=False, compare=False)
    _lock: Any = field(default_factory=threading.Lock, init=False, repr=False, compare=False)

    async def before_model_request(self, ctx: Any, request_context: Any) -> Any:
        self.breaker.check()
        return request_context

    async def after_model_request(self, ctx: Any, *, request_context: Any, response: Any) -> Any:
        usage = getattr(response, "usage", None)
        if usage is not None:
            cost = getattr(usage, "cost", None)
            self.breaker.record_usage(
                input_tokens=getattr(usage, "input_tokens", 0) or 0,
                output_tokens=getattr(usage, "output_tokens", 0) or 0,
                cost=float(cost) if cost is not None else None,
            )
        else:
            self.breaker.check()
        return response

    async def before_tool_execute(self, ctx: Any, *, call: Any, tool_def: Any, args: Any) -> Any:
        step = self.breaker.step(call.tool_name, args)
        call_id = getattr(call, "tool_call_id", None)
        if call_id:
            with self._lock:
                self._steps[call_id] = step
        return args

    async def after_tool_execute(self, ctx: Any, *, call: Any, tool_def: Any, args: Any, result: Any) -> Any:
        call_id = getattr(call, "tool_call_id", None)
        with self._lock:
            step = self._steps.pop(call_id, None) if call_id else None
        if step is not None:
            self.breaker.record_result(result, step)
        return result
