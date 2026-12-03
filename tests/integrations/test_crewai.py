"""CrewAI adapter against the real crewai package.

The LLM is a stub subclass of crewai.llms.base_llm.BaseLLM that answers in
CrewAI's ReAct text format; no API calls.
"""

import os

import pytest

os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
os.environ["CREWAI_DISABLE_TRACKING"] = "true"
os.environ["OTEL_SDK_DISABLED"] = "true"
os.environ["CREWAI_TRACING_ENABLED"] = "false"

pytest.importorskip("crewai")

from crewai import Agent, Crew, Task  # noqa: E402
from crewai.hooks import get_before_llm_call_hooks, get_before_tool_call_hooks  # noqa: E402
from crewai.llms.base_llm import BaseLLM  # noqa: E402
from crewai.tools import tool  # noqa: E402

from loop_breaker import Breaker, BudgetExceeded, LoopDetected, find_trip  # noqa: E402
from loop_breaker.crewai import guard  # noqa: E402

TOOL_RUNS = []


@tool("search")
def search(query: str) -> str:
    """Search the web."""
    TOOL_RUNS.append(query)
    return "no results"


class ScriptedLLM(BaseLLM):
    """Asks for the search tool with the query script(n), or answers when it returns None."""

    script: object = None
    calls: int = 0

    def call(self, messages, tools=None, callbacks=None, available_functions=None, from_task=None, from_agent=None, response_model=None, **kw):
        self.calls += 1
        # report usage the way CrewAI's own provider classes do
        self._track_token_usage_internal({"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110})
        q = self.script(self.calls)
        if q is None:
            return "Thought: I know the answer.\nFinal Answer: Sunny."
        return f'Thought: I should search.\nAction: search\nAction Input: {{"query": "{q}"}}'

    def supports_function_calling(self):
        return False


def kickoff(script):
    # cache=False so every call reaches the tool (CrewAI caches identical calls by default)
    llm = ScriptedLLM(model="scripted", script=script)
    agent = Agent(role="researcher", goal="find the weather", backstory="b", llm=llm, tools=[search], max_iter=60, verbose=False, cache=False)
    task = Task(description="What's the weather in Paris?", expected_output="the weather", agent=agent)
    return Crew(agents=[agent], tasks=[task]).kickoff()


@pytest.fixture(autouse=True)
def _clear():
    TOOL_RUNS.clear()


def test_looping_crew_is_stopped():
    breaker = Breaker(on_loop="stop")
    with guard(breaker):
        with pytest.raises(Exception) as ei:
            kickoff(lambda n: "weather in Paris")
    trip = find_trip(ei.value)
    assert isinstance(trip, LoopDetected), repr(ei.value)
    # CrewAI itself refuses to re-run a tool with the same input as the call
    # just before it, but it keeps asking the model; the tool ran once.
    assert TOOL_RUNS == ["weather in Paris"]
    r = trip.report
    assert r.steps == 5 and r.blocked.tool == "search"
    assert r.recent[0].result is not None and "no results" in r.recent[0].result
    assert r.input_tokens == 600 and r.output_tokens == 60


def test_hooks_are_removed_after_the_block():
    before_tool = len(get_before_tool_call_hooks())
    before_llm = len(get_before_llm_call_hooks())
    with guard(Breaker()):
        assert len(get_before_tool_call_hooks()) == before_tool + 1
        assert len(get_before_llm_call_hooks()) == before_llm + 1
    assert len(get_before_tool_call_hooks()) == before_tool
    assert len(get_before_llm_call_hooks()) == before_llm


def test_step_budget():
    breaker = Breaker(max_steps=2, loop_threshold=None)
    with guard(breaker):
        with pytest.raises(Exception) as ei:
            kickoff(lambda n: f"q{n}")
    trip = find_trip(ei.value)
    assert isinstance(trip, BudgetExceeded) and trip.reason == "steps"
    assert TOOL_RUNS == ["q1", "q2"]


def test_token_budget():
    breaker = Breaker(max_tokens=250, loop_threshold=None)
    with guard(breaker):
        with pytest.raises(Exception) as ei:
            kickoff(lambda n: f"q{n}")
    trip = find_trip(ei.value)
    assert trip.reason == "tokens"
    assert len(TOOL_RUNS) <= 2


def test_finishing_crew_is_untouched():
    breaker = Breaker(max_steps=10)
    with guard(breaker) as hooks:
        out = kickoff(lambda n: {1: "weather in Paris", 2: "weather in Lyon"}.get(n))
    assert "Sunny" in str(out)
    assert hooks.last_breaker.tripped is None and hooks.last_breaker.steps == 2
    assert breaker.steps == 0  # the breaker you pass is a template


def test_reusing_a_breaker_for_a_second_guard_block_starts_fresh():
    breaker = Breaker(max_steps=3)
    for _ in range(2):
        with guard(breaker) as hooks:
            out = kickoff(lambda n: {1: "weather in Paris", 2: "weather in Lyon"}.get(n))
        assert "Sunny" in str(out) and hooks.last_breaker.steps == 2


def test_token_budget_crossed_on_the_final_answer_still_raises():
    breaker = Breaker(max_tokens=150, loop_threshold=None)
    with guard(breaker):
        with pytest.raises(Exception) as ei:
            kickoff(lambda n: "weather in Paris" if n == 1 else None)
    assert find_trip(ei.value).reason == "tokens"


def test_default_warns_once_and_the_step_limit_stops_the_loop():
    # CrewAI 1.15 ends a run by itself after 6 identical calls in a row, so
    # this loop alternates two spellings of one query: CrewAI sees different
    # inputs, loop-breaker sees the same call.
    seen = []
    with guard(Breaker(max_steps=12, on_warning=seen.append)) as hooks:
        with pytest.raises(Exception) as ei:
            kickoff(lambda n: "weather in Paris" if n % 2 else "Weather in Paris?")
    trip = find_trip(ei.value)
    assert isinstance(trip, BudgetExceeded) and trip.reason == "steps", repr(ei.value)
    assert trip.report.steps == 12
    # CrewAI appends its tool list to every 3rd observation; the adapter
    # records the raw result instead (review4 M3), so the 6th call warns, as
    # in the other adapters.
    assert [(w.kind, w.step.index) for w in seen] == [("repeat", 6)]
    assert hooks.last_breaker.warnings == seen


def test_raising_from_on_warning_ends_the_run_with_that_exception():
    # review4 Low 4: CrewAI swallows hook errors, so the adapter blocks the
    # tool call, ends the run at the next model call with HookAborted, and
    # hands back the caller's own exception when the guard() block exits.
    class Stop(Exception):
        pass

    def on_warning(w):
        raise Stop(w.message)

    inside = []
    with pytest.raises(Stop) as ei:
        with guard(Breaker(max_steps=40, on_warning=on_warning)) as hooks:
            try:
                kickoff(lambda n: "weather in Paris" if n % 2 else "Weather in Paris?")
            except Exception as exc:
                inside.append(exc)
                raise
    assert "6 times" in str(ei.value)
    assert type(inside[0]).__name__ == "HookAborted" and inside[0].__cause__ is ei.value
    assert hooks.last_breaker.steps == 6 and len(TOOL_RUNS) == 5  # the 6th call was blocked; no more ran
