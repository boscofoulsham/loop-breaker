"""Independent review: Pydantic AI adapter, adversarial cases (real pydantic-ai-slim, FunctionModel)."""

import asyncio
import os

import pytest

pytest.importorskip("pydantic_ai")
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

from pydantic_ai import Agent  # noqa: E402
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart  # noqa: E402
from pydantic_ai.models.function import AgentInfo, FunctionModel  # noqa: E402
from pydantic_ai.usage import RequestUsage, UsageLimits  # noqa: E402

from loop_breaker import Breaker, BudgetExceeded, LoopDetected  # noqa: E402
from loop_breaker.pydantic_ai import LoopBreakerCapability  # noqa: E402

RUNS = []
NO_LIMITS = UsageLimits(request_limit=None)


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


def model_from(script):
    def fn(messages, info: AgentInfo):
        n = sum(1 for m in messages if isinstance(m, ModelResponse)) + 1
        parts = script(n)
        return ModelResponse(parts=parts, usage=RequestUsage(input_tokens=10, output_tokens=1))

    return FunctionModel(fn)


def two_searches_then_answer(n):
    if n <= 2:
        return [ToolCallPart("search", {"query": f"q{n}"})]
    return [TextPart("done")]


def make_agent(script, cap):
    agent = Agent(model_from(script), capabilities=[cap])

    @agent.tool_plain
    def search(query: str) -> str:
        RUNS.append(query)
        return "no results"

    @agent.tool_plain
    def job_status(job_id: str) -> str:
        RUNS.append(job_id)
        return ["queued", "running", "running", "running", "done"][min(len(RUNS) - 1, 4)]

    return agent


@pytest.fixture(autouse=True)
def _clear():
    RUNS.clear()


def test_bug_module_level_agent_trips_on_a_later_run_because_of_time():
    # README: Agent(model, capabilities=[LoopBreakerCapability(Breaker(max_seconds=120))])
    # An Agent is normally built once and run many times.
    clock = Clock()
    agent = make_agent(two_searches_then_answer, LoopBreakerCapability(Breaker(max_seconds=120, clock=clock)))
    assert agent.run_sync("first").output == "done"
    clock.t = 3600  # the next request, an hour later
    assert agent.run_sync("second").output == "done"


def test_bug_module_level_agent_inherits_repeat_history_across_runs():
    # Two ordinary runs that each search "q1" and "q2" once.
    agent = make_agent(two_searches_then_answer, LoopBreakerCapability(Breaker(max_steps=5)))
    for _ in range(4):
        assert agent.run_sync("hi").output == "done"


def test_bug_concurrent_runs_of_one_agent_share_one_breaker():
    agent = make_agent(lambda n: [ToolCallPart("search", {"query": "same"})] if n <= 2 else [TextPart("done")], LoopBreakerCapability(Breaker()))

    async def go():
        return await asyncio.gather(*[agent.run("x", usage_limits=NO_LIMITS) for _ in range(3)])

    # Each run calls search("same") twice: fine per run, but 6 calls on the shared breaker.
    outs = asyncio.run(go())
    assert [o.output for o in outs] == ["done"] * 3


def test_parallel_identical_tool_calls_in_one_response():
    breaker = Breaker(on_loop="stop", loop_threshold=4)  # builder: default is now 5
    agent = make_agent(lambda n: [ToolCallPart("search", {"query": "x"}, tool_call_id=f"c{n}_{k}") for k in range(6)], LoopBreakerCapability(breaker))
    with pytest.raises(LoopDetected):
        agent.run_sync("x", usage_limits=NO_LIMITS)
    assert len(RUNS) <= 3


def test_fp_polling_tool_with_changing_results():
    breaker = Breaker()
    agent = make_agent(lambda n: [ToolCallPart("job_status", {"job_id": "j1"})] if n <= 5 else [TextPart("done")], LoopBreakerCapability(breaker))
    assert agent.run_sync("x", usage_limits=NO_LIMITS).output == "done"


def test_iter_api_is_stopped():
    breaker = Breaker(max_steps=2, loop_threshold=None)
    agent = make_agent(lambda n: [ToolCallPart("search", {"query": f"q{n}"})], LoopBreakerCapability(breaker))

    async def go():
        async with agent.iter("x", usage_limits=NO_LIMITS) as run:
            async for _ in run:
                pass

    with pytest.raises(BudgetExceeded):
        asyncio.run(go())
    assert RUNS == ["q1", "q2"]


def test_real_response_usage_has_no_cost_without_pricing():
    # FunctionModel responses carry no cost; max_cost_usd can't fire without one.
    breaker = Breaker(max_cost_usd=0.000001, loop_threshold=None, max_steps=5)
    agent = make_agent(lambda n: [ToolCallPart("search", {"query": f"q{n}"})], LoopBreakerCapability(breaker))
    with pytest.raises(BudgetExceeded) as ei:
        agent.run_sync("x", usage_limits=NO_LIMITS)
    assert ei.value.reason == "steps" and ei.value.report.cost_usd is None
