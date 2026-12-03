"""Independent review: CrewAI adapter, adversarial cases (real crewai, stub LLM).

Covers the native function-calling path (the default for tool-capable models),
which the builder's tests don't exercise: they use the ReAct text path only.
"""

import os

import pytest

os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
os.environ["CREWAI_DISABLE_TRACKING"] = "true"
os.environ["OTEL_SDK_DISABLED"] = "true"
os.environ["CREWAI_TRACING_ENABLED"] = "false"

pytest.importorskip("crewai")

from crewai import Agent, Crew, Task  # noqa: E402
from crewai.llms.base_llm import BaseLLM  # noqa: E402
from crewai.tools import tool  # noqa: E402

from loop_breaker import Breaker, BudgetExceeded, LoopDetected, find_trip  # noqa: E402
from loop_breaker.crewai import guard  # noqa: E402

RUNS = []
STATUS = ["queued", "running", "running", "running", "done"]


@tool("search")
def search(query: str) -> str:
    """Search the web."""
    RUNS.append(query)
    return f"result for {query}"


@tool("job_status")
def job_status(job_id: str) -> str:
    """Check a job."""
    RUNS.append(job_id)
    return STATUS[min(len(RUNS) - 1, 4)]


class NativeLLM(BaseLLM):
    """Answers with OpenAI-style native tool calls from script(n) (a list of (name, args)), or text."""

    script: object = None
    calls: int = 0

    def call(self, messages, tools=None, callbacks=None, available_functions=None, from_task=None, from_agent=None, response_model=None, **kw):
        self.calls += 1
        self._track_token_usage_internal({"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11})
        todo = self.script(self.calls)
        if not todo:
            return "Sunny."
        import json

        return [
            {"id": f"call_{self.calls}_{k}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
            for k, (n, a) in enumerate(todo)
        ]

    def supports_function_calling(self):
        return True


def kickoff(script, tools=(search,)):
    llm = NativeLLM(model="scripted", script=script)
    agent = Agent(role="r", goal="g", backstory="b", llm=llm, tools=list(tools), max_iter=60, verbose=False, cache=False)
    task = Task(description="d", expected_output="e", agent=agent)
    return Crew(agents=[agent], tasks=[task]).kickoff()


@pytest.fixture(autouse=True)
def _clear():
    RUNS.clear()


def test_native_function_calling_loop_is_stopped():
    breaker = Breaker(on_loop="stop", loop_threshold=4)  # builder: default is now 5
    with guard(breaker):
        with pytest.raises(Exception) as ei:
            kickoff(lambda n: [("search", {"query": "paris"})])
    assert isinstance(find_trip(ei.value), LoopDetected), repr(ei.value)
    assert len(RUNS) == 3


def test_native_step_budget():
    breaker = Breaker(max_steps=2, loop_threshold=None)
    with guard(breaker):
        with pytest.raises(Exception) as ei:
            kickoff(lambda n: [("search", {"query": f"q{n}"})])
    assert isinstance(find_trip(ei.value), BudgetExceeded)
    assert RUNS == ["q1", "q2"]


def test_fp_polling_job_status_native():
    breaker = Breaker()
    with guard(breaker):
        out = kickoff(lambda n: [("job_status", {"job_id": "j1"})] if n <= 5 else None, tools=(job_status,))
    assert "Sunny" in str(out)


def test_bug_parallel_native_calls_results_go_to_the_wrong_step():
    # after_tool records ctx.tool_result onto "the latest step", not the step for that call.
    breaker = Breaker(max_steps=50)
    with guard(breaker) as hooks:
        kickoff(lambda n: [("search", {"query": "a"}), ("search", {"query": "b"})] if n == 1 else None)
    recent = {s.args: s.result for s in hooks.last_breaker.report().recent}  # builder round 2: per-run copies
    assert recent == {'{"query": "a"}': "result for a", '{"query": "b"}': "result for b"}, recent


def test_guard_is_reentrant_safe_and_unregisters_on_error():
    from crewai.hooks import get_before_tool_call_hooks

    before = len(get_before_tool_call_hooks())
    with pytest.raises(RuntimeError):
        with guard(Breaker()):
            raise RuntimeError("boom")
    assert len(get_before_tool_call_hooks()) == before
