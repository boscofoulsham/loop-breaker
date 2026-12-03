"""Pydantic AI adapter against the real pydantic-ai-slim package.

The model is pydantic_ai.models.function.FunctionModel; no API calls.
"""

from decimal import Decimal

import pytest

pytest.importorskip("pydantic_ai")

import os  # noqa: E402

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

from pydantic_ai import Agent  # noqa: E402
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart  # noqa: E402
from pydantic_ai.models.function import AgentInfo, FunctionModel  # noqa: E402
from pydantic_ai.usage import RequestUsage, UsageLimits  # noqa: E402

from loop_breaker import Breaker, BudgetExceeded, LoopDetected  # noqa: E402
from loop_breaker.pydantic_ai import LoopBreakerCapability  # noqa: E402

TOOL_RUNS = []
NO_LIMITS = UsageLimits(request_limit=None)


def make_agent(script, breaker, cost=None, per_run=False):
    calls = {"n": 0}

    def model_fn(messages, info: AgentInfo):
        calls["n"] += 1
        q = script(calls["n"])
        usage = RequestUsage(input_tokens=100, output_tokens=10)
        if cost is not None:
            usage.cost = Decimal(str(cost))
        if q is None:
            return ModelResponse(parts=[TextPart("done")], usage=usage)
        return ModelResponse(parts=[ToolCallPart("search", {"query": q})], usage=usage)

    # per_run=False: these tests share one breaker so they can read its state
    agent = Agent(FunctionModel(model_fn), capabilities=[LoopBreakerCapability(breaker, per_run=per_run)])

    @agent.tool_plain
    def search(query: str) -> str:
        """Search the web."""
        TOOL_RUNS.append(query)
        return "no results"

    return agent


@pytest.fixture(autouse=True)
def _clear():
    TOOL_RUNS.clear()


def test_looping_agent_is_stopped_with_our_exception():
    breaker = Breaker(on_loop="stop")
    agent = make_agent(lambda n: "weather in Paris", breaker)
    with pytest.raises(LoopDetected) as ei:
        agent.run_sync("weather?", usage_limits=NO_LIMITS)
    r = ei.value.report
    assert TOOL_RUNS == ["weather in Paris"] * 5
    assert r.steps == 5 and r.blocked.tool == "search"
    assert r.input_tokens == 600 and r.output_tokens == 60
    assert r.recent[0].result == "no results"


def test_wall_clock_limit():
    t = {"now": 0.0}

    def clock():
        t["now"] += 1.0
        return t["now"]

    breaker = Breaker(max_seconds=5, loop_threshold=None, clock=clock)
    agent = make_agent(lambda n: f"q{n}", breaker)
    with pytest.raises(BudgetExceeded) as ei:
        agent.run_sync("weather?", usage_limits=NO_LIMITS)
    assert ei.value.reason == "time"


def test_cost_from_response_usage():
    breaker = Breaker(max_cost_usd=0.05, loop_threshold=None)
    agent = make_agent(lambda n: f"q{n}", breaker, cost=0.02)
    with pytest.raises(BudgetExceeded) as ei:
        agent.run_sync("weather?", usage_limits=NO_LIMITS)
    assert ei.value.reason == "cost"
    assert ei.value.report.cost_usd == pytest.approx(0.06)
    assert TOOL_RUNS == ["q1", "q2"]


def test_finishing_agent_is_untouched():
    breaker = Breaker(max_steps=10)
    agent = make_agent(lambda n: {1: "weather in Paris", 2: "weather in Lyon"}.get(n), breaker)
    result = agent.run_sync("weather?")
    assert result.output == "done"
    assert breaker.tripped is None and breaker.steps == 2


def test_framework_usage_limits_still_apply_first_when_tighter():
    from pydantic_ai.exceptions import UsageLimitExceeded

    breaker = Breaker(max_steps=100, loop_threshold=None)
    agent = make_agent(lambda n: f"q{n}", breaker)
    with pytest.raises(UsageLimitExceeded):
        agent.run_sync("weather?", usage_limits=UsageLimits(request_limit=3))
    assert breaker.tripped is None


def test_default_gives_each_run_its_own_copy_and_exposes_the_last_one():
    template = Breaker(max_steps=3)
    cap = LoopBreakerCapability(template)
    calls = {"n": 0}

    def model_fn(messages, info):
        calls["n"] += 1
        n = sum(1 for m in messages if isinstance(m, ModelResponse)) + 1
        if n <= 2:
            return ModelResponse(parts=[ToolCallPart("search", {"query": f"q{n}"})])
        return ModelResponse(parts=[TextPart("done")])

    agent = Agent(FunctionModel(model_fn), capabilities=[cap])

    @agent.tool_plain
    def search(query: str) -> str:
        """Search."""
        return "r"

    for _ in range(3):  # 6 searches in total, 2 per run: fine with max_steps=3
        assert agent.run_sync("hi").output == "done"
    assert template.steps == 0 and template.tripped is None
    assert cap.last_breaker is not template and cap.last_breaker.steps == 2


def test_default_warns_once_and_the_step_limit_stops_the_loop():
    seen = []
    breaker = Breaker(max_steps=12, on_warning=seen.append)
    agent = make_agent(lambda n: "weather in Paris", breaker)
    with pytest.raises(BudgetExceeded) as ei:
        agent.run_sync("weather?", usage_limits=NO_LIMITS)
    assert ei.value.reason == "steps"
    assert TOOL_RUNS == ["weather in Paris"] * 12
    assert [(w.kind, w.step.index) for w in seen] == [("repeat", 6)]
    assert breaker.warnings == seen
