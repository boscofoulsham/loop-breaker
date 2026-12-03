"""Independent review: OpenAI Agents SDK adapter, adversarial cases (real SDK, stub model)."""

import asyncio
import os

import pytest

pytest.importorskip("agents")
os.environ.setdefault("OPENAI_API_KEY", "sk-test-not-used")
os.environ["OPENAI_AGENTS_DISABLE_TRACING"] = "1"

from agents import Agent, ModelSettings, Runner, Usage, function_tool, set_tracing_disabled  # noqa: E402
from agents.items import ModelResponse  # noqa: E402
from agents.models.interface import Model  # noqa: E402
from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText  # noqa: E402

from loop_breaker import Breaker, BudgetExceeded, LoopDetected, find_trip  # noqa: E402
from loop_breaker.openai_agents import LoopBreakerHooks  # noqa: E402

set_tracing_disabled(True)
RUNS = []


@function_tool
def search(query: str) -> str:
    """Search."""
    RUNS.append(query)
    return "no results"


@function_tool
async def job_status(job_id: str) -> str:
    """Check a job."""
    RUNS.append(job_id)
    return ["queued", "running", "running", "running", "done"][min(len(RUNS) - 1, 4)]


def call(i, name, args):
    return ResponseFunctionToolCall(type="function_call", call_id=f"call_{i}", name=name, arguments=args, id=f"fc_{i}", status="completed")


def text(t):
    return ResponseOutputMessage(id="m", type="message", role="assistant", status="completed", content=[ResponseOutputText(type="output_text", text=t, annotations=[])])


class Scripted(Model):
    def __init__(self, script):
        self.script = script
        self.n = 0

    async def get_response(self, *a, **kw):
        self.n += 1
        out = self.script(self.n)
        return ModelResponse(output=out, usage=Usage(requests=1, input_tokens=10, output_tokens=1, total_tokens=11), response_id=None)

    def stream_response(self, *a, **kw):  # pragma: no cover
        raise NotImplementedError


@pytest.fixture(autouse=True)
def _clear():
    RUNS.clear()


def test_parallel_identical_calls_in_one_response():
    breaker = Breaker(on_loop="stop", loop_threshold=4)  # builder: default is now 5
    model = Scripted(lambda n: [call(f"{n}_{k}", "search", '{"query": "x"}') for k in range(6)])
    agent = Agent(name="a", instructions="x", model=model, tools=[search], model_settings=ModelSettings(parallel_tool_calls=True))
    with pytest.raises(Exception) as ei:
        asyncio.run(Runner.run(agent, "q", hooks=LoopBreakerHooks(breaker), max_turns=20))
    trip = find_trip(ei.value)
    assert isinstance(trip, LoopDetected)
    assert trip.report.steps == 3 and trip.report.blocked.index == 4
    # Builder (round 3): when the 4th call raises, the SDK cancels the rest of
    # the batch; under load that can include an allowed call that hadn't
    # started yet, so 2 or 3 ran. Never more than the breaker allowed.
    assert 1 <= len(RUNS) <= 3


def test_fp_polling_tool_with_changing_results():
    breaker = Breaker()
    model = Scripted(lambda n: [call(n, "job_status", '{"job_id": "j1"}')] if n <= 5 else [text("done")])
    agent = Agent(name="a", instructions="x", model=model, tools=[job_status])
    result = asyncio.run(Runner.run(agent, "q", hooks=LoopBreakerHooks(breaker), max_turns=20))
    assert result.final_output == "done"


def test_reused_hooks_and_breaker_reset_between_runs():
    # Builder fix for M1: a new run (new run context) resets the breaker.
    # (This test pinned the old no-reset behaviour in the review commit.)
    breaker = Breaker(max_steps=3, loop_threshold=None)
    hooks = LoopBreakerHooks(breaker)
    for _ in range(3):
        model = Scripted(lambda n: [call(n, "search", '{"query": "q%d"}' % n)] if n <= 2 else [text("ok")])
        agent = Agent(name="a", instructions="x", model=model, tools=[search])
        assert asyncio.run(Runner.run(agent, "q", hooks=hooks, max_turns=20)).final_output == "ok"
        assert hooks.last_breaker.steps == 2  # builder round 2: per-run copies
    # opting out keeps one budget across runs
    shared = Breaker(max_steps=3, loop_threshold=None)
    hooks = LoopBreakerHooks(shared, per_run=False)
    with pytest.raises(Exception) as ei:
        for _ in range(2):
            model = Scripted(lambda n: [call(n, "search", '{"query": "q%d"}' % n)] if n <= 2 else [text("ok")])
            agent = Agent(name="a", instructions="x", model=model, tools=[search])
            asyncio.run(Runner.run(agent, "q", hooks=hooks, max_turns=20))
    assert find_trip(ei.value).reason == "steps"


def test_streamed_run_is_stopped():
    breaker = Breaker(max_steps=2, loop_threshold=None)

    class StreamScripted(Scripted):
        async def stream_response(self, *a, **kw):
            from openai.types.responses import Response, ResponseCompletedEvent
            from openai.types.responses.response_usage import InputTokensDetails, OutputTokensDetails, ResponseUsage

            self.n += 1
            resp = Response(
                id=f"r{self.n}", created_at=0, model="m", object="response", output=[call(self.n, "search", '{"query": "q%d"}' % self.n)],
                tool_choice="auto", tools=[], parallel_tool_calls=False,
                usage=ResponseUsage(input_tokens=10, output_tokens=1, total_tokens=11, input_tokens_details=InputTokensDetails(cached_tokens=0, cache_write_tokens=0), output_tokens_details=OutputTokensDetails(reasoning_tokens=0)),
            )
            yield ResponseCompletedEvent(type="response.completed", response=resp, sequence_number=0)

    agent = Agent(name="a", instructions="x", model=StreamScripted(None), tools=[search])

    async def go():
        r = Runner.run_streamed(agent, "q", hooks=LoopBreakerHooks(breaker), max_turns=20)
        async for _ in r.stream_events():
            pass

    with pytest.raises(Exception) as ei:
        asyncio.run(go())
    assert isinstance(find_trip(ei.value) or breaker.tripped, BudgetExceeded)
    assert RUNS == ["q1", "q2"]
