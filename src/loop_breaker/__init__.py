"""loop-breaker: a circuit breaker for AI agents.

    from loop_breaker import Breaker, LoopDetected, BudgetExceeded

    breaker = Breaker(max_steps=50, max_seconds=300, max_tokens=200_000)
    breaker.step("search", {"query": "..."})   # before each tool call
    breaker.record_usage(input_tokens=..., output_tokens=...)  # after each model call

Framework adapters live in ``loop_breaker.langgraph``,
``loop_breaker.openai_agents``, ``loop_breaker.pydantic_ai`` and
``loop_breaker.crewai``.
"""

from .core import Breaker, BreakerTripped, BudgetExceeded, LoopDetected, LoopWarning, Step, find_trip
from .report import Report, StepView

__version__ = "0.1.0"

__all__ = [
    "Breaker",
    "BreakerTripped",
    "BudgetExceeded",
    "LoopDetected",
    "LoopWarning",
    "Report",
    "Step",
    "StepView",
    "find_trip",
    "__version__",
]
