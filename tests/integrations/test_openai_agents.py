"""OpenAI Agents SDK adapter against the real openai-agents package.

The model is a stub implementing agents.models.interface.Model; no API calls.
"""

import asyncio
import os

import pytest

pytest.importorskip("agents")

os.environ.setdefault("OPENAI_API_KEY", "sk-test-not-used")
os.environ["OPENAI_AGENTS_DISABLE_TRACING"] = "1"

from agents import Agent, Runner, Usage, function_tool, set_tracing_disabled  # noqa: E402
from agents.items import ModelResponse  # noqa: E402
from agents.models.interface import Model  # noqa: E402
from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText  # noqa: E402

from loop_breaker import Breaker, BudgetExceeded, LoopDetected, find_trip  # noqa: E402
from loop_breaker.openai_agents import LoopBreakerHooks  # noqa: E402

set_tracing_disabled(True)

TOOL_RUNS = []


@function_tool
def search(query: str) -> str:
    """Search the web."""
    TOOL_RUNS.append(query)
    return "no results"


def _call(i, query):
    return ResponseFunctionToolCall(
        type="function_call",
        call_id=f"call_{i}",
        name="search",
        arguments='{"query": "%s"}' % query,
        id=f"fc_{i}",
        status="completed",
    )


def _text(text):
    return ResponseOutputMessage(
        id="msg_1",
        type="message",
        role="assistant",
        status="completed",
        content=[ResponseOutputText(type="output_text", text=text, annotations=[])],
    )


class ScriptedModel(Model):
    """Returns tool calls from a script; ends with a text answer if the script ends."""

    def __init__(self, queries):
        self.queries = queries
        self.calls = 0

    async def get_response(self, system_instructions, input, model_settings, tools, output_schema, handoffs, tracing, **kw):
        self.calls += 1
        usage = Usage(requests=1, input_tokens=100, output_tokens=10, total_tokens=110)
        q = self.queries(self.calls)
        output = [_call(self.calls, q)] if q is not None else [_text("done")]
        return ModelResponse(output=output, usage=usage, response_id=None)

    def stream_response(self, *a, **kw):  # pragma: no cover - not used
        raise NotImplementedError


def run(agent, breaker, max_turns=50):
    # per_run=False so tests can read the breaker they passed in
    return asyncio.run(Runner.run(agent, "weather?", hooks=LoopBreakerHooks(breaker, per_run=False), max_turns=max_turns))


@pytest.fixture(autouse=True)
def _clear():
    TOOL_RUNS.clear()


def test_looping_agent_is_stopped():
    breaker = Breaker(on_loop="stop")
    agent = Agent(name="a", instructions="x", model=ScriptedModel(lambda n: "weather in Paris"), tools=[search])
    with pytest.raises(Exception) as ei:
        run(agent, breaker)
    trip = find_trip(ei.value)
    assert isinstance(trip, LoopDetected), repr(ei.value)
    assert trip.report.steps == 5
    assert TOOL_RUNS == ["weather in Paris"] * 5
    r = trip.report
    assert r.steps == 5 and r.blocked.tool == "search"
    assert r.input_tokens == 600 and r.output_tokens == 60
    assert r.recent[0].result == "no results"


def test_arguments_come_from_tool_context():
    breaker = Breaker(on_loop="stop", loop_threshold=2)
    agent = Agent(name="a", instructions="x", model=ScriptedModel(lambda n: "Weather in  PARIS"), tools=[search])
    with pytest.raises(Exception) as ei:
        run(agent, breaker)
    assert find_trip(ei.value).report.blocked.args == '{"query": "Weather in PARIS"}'


def test_step_budget_and_model_call_check():
    breaker = Breaker(max_steps=2, loop_threshold=None)
    agent = Agent(name="a", instructions="x", model=ScriptedModel(lambda n: f"q{n}"), tools=[search])
    with pytest.raises(Exception) as ei:
        run(agent, breaker)
    trip = find_trip(ei.value)
    assert isinstance(trip, BudgetExceeded) and trip.reason == "steps"
    assert TOOL_RUNS == ["q1", "q2"]


def test_token_budget_trips_in_on_llm_end():
    breaker = Breaker(max_tokens=250, loop_threshold=None)
    agent = Agent(name="a", instructions="x", model=ScriptedModel(lambda n: f"q{n}"), tools=[search])
    with pytest.raises(Exception) as ei:
        run(agent, breaker)
    trip = find_trip(ei.value)
    assert trip.reason == "tokens" and trip.report.tokens == 330
    assert TOOL_RUNS == ["q1", "q2"]


def test_finishing_agent_is_untouched():
    breaker = Breaker(max_steps=10)
    model = ScriptedModel(lambda n: {1: "weather in Paris", 2: "weather in Lyon"}.get(n))
    agent = Agent(name="a", instructions="x", model=model, tools=[search])
    result = run(agent, breaker)
    assert result.final_output == "done"
    assert breaker.tripped is None and breaker.steps == 2


def test_one_hooks_object_serves_concurrent_runs_separately():
    hooks = LoopBreakerHooks(Breaker(max_steps=3))

    def agent_for(tag):
        model = ScriptedModel(lambda n: {1: f"{tag} paris", 2: f"{tag} lyon"}.get(n))
        return Agent(name=tag, instructions="x", model=model, tools=[search])

    async def go():
        return await asyncio.gather(*[Runner.run(agent_for(t), "q", hooks=hooks, max_turns=20) for t in "abcd"])

    outs = asyncio.run(go())  # 8 tool calls in total, 2 per run
    assert [o.final_output for o in outs] == ["done"] * 4
    assert hooks.last_breaker.steps == 2 and hooks.breaker.steps == 0


def test_default_warns_once_and_the_step_limit_stops_the_loop():
    seen = []
    hooks = LoopBreakerHooks(Breaker(max_steps=12, on_warning=seen.append))
    agent = Agent(name="a", instructions="x", model=ScriptedModel(lambda n: "weather in Paris"), tools=[search])
    with pytest.raises(Exception) as ei:
        asyncio.run(Runner.run(agent, "weather?", hooks=hooks, max_turns=50))
    trip = find_trip(ei.value)
    assert isinstance(trip, BudgetExceeded) and trip.reason == "steps", repr(ei.value)
    assert TOOL_RUNS == ["weather in Paris"] * 12
    assert [(w.kind, w.step.index) for w in seen] == [("repeat", 6)]
    assert hooks.last_breaker.warnings == seen
