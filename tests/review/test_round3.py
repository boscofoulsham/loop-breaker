"""Independent review, round 3 (commit fe14e26).

New normal traces (N11-N20) and loops (L6-L10) that are not in
tests/realistic_traces.py, timestamp/request-id gaming of the progress rule,
concurrency in the three adapters that got per-run breakers in round 2, and
README claims. Tests marked ``xfail(strict=True)`` are open findings in
loop-breaker.review3.md: when one is fixed its xfail turns into an XPASS
failure, so drop the marker then.

Core tests run in any venv; framework tests skip unless that framework is
installed, so run this file in each framework's venv too.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import subprocess
import sys

import pytest

from loop_breaker import Breaker, BudgetExceeded, LoopDetected, find_trip


def _has(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


needs_langgraph = pytest.mark.skipif(not (_has("langgraph") and _has("langchain_core")), reason="langgraph not installed")
needs_agents = pytest.mark.skipif(not _has("agents"), reason="openai-agents not installed")
needs_crewai = pytest.mark.skipif(not _has("crewai"), reason="crewai not installed")


def run_trace(trace, **limits):
    """1-based index of the blocked call, or None if the breaker never trips.
    Builder (round 3): loop detection warns by default; traces measure stop mode."""
    b = Breaker(**{"on_loop": "stop", **limits})
    for i, (tool, args, result) in enumerate(trace, 1):
        try:
            s = b.step(tool, args)
        except LoopDetected:
            return i
        if result is not None:
            b.record_result(result, s)
    return None


from realistic_traces import REVIEW3_LOOPS, REVIEW3_NORMAL, _l7, _l9, pytest_out  # noqa: E402,F401

NORMAL3 = REVIEW3_NORMAL

# Builder (round 3 fixes). H1/H2: exact repeats are counted since the last
# call not seen before or the last new (masked) answer, over the whole run, and
# loop detection warns by default. The traces below measure stop mode.
N17 = "N17 poll a fine-tuning job whose status includes elapsed time, 14 polls"
OK3 = [n for n in NORMAL3 if n != N17]


@pytest.mark.parametrize("name", OK3, ids=lambda n: n.split()[0])
def test_new_normal_trace_is_not_stopped(name):
    # N11, N13, N18, N19 (H1) and N16 (M1) used to be stopped.
    assert run_trace(NORMAL3[name]) is None


def test_n17_is_the_documented_trade_off():
    # 14 polls straight after each other with no wait, where only a number
    # changes, look exactly like a duplicate side effect with a new id each
    # time ("issue #41", "issue #42"). The cap flags the 10th (README Limits).
    assert run_trace(NORMAL3[N17]) == 10
    assert "only numbers or ids" in _message(NORMAL3[N17])
    # The README's fix: wait between polls (a wait tool or a sleep in the command).
    waited = [s for t in NORMAL3[N17] for s in [("wait", {"seconds": 30}, "waited"), t]]
    assert run_trace(waited) is None


def _message(trace, **limits):
    b = Breaker(**{"on_loop": "stop", **limits})
    for tool, args, result in trace:
        try:
            s = b.step(tool, args)
        except LoopDetected as e:
            return e.report.message
        if result is not None:
            b.record_result(result, s)
    return None


def test_readme_advice_for_long_polls_works():
    # A wait tool between polls AND a result that changes, as README Limits suggests.
    poll = [
        s
        for k in range(14)
        for s in [("wait", {"seconds": 30}, "waited 30s"), ("get_checks", {"pr": 4812}, {"state": "in_progress", "completed": k, "total": 20})]
    ]
    assert run_trace(poll) is None


# --------------------------------------------------------------------------
# 5 new loops. All should be caught.
# --------------------------------------------------------------------------


LOOPS3 = REVIEW3_LOOPS
CAUGHT3 = {  # call index where stop mode blocks it
    "L6 alternates two calls with the same answers": 6,
    "L7 Read/Edit/pytest cycle that never lands; pytest prints a new duration": 9,
    "L8 alternates two calls, both results timestamped": 6,
    "L9 rephrased search (case/punctuation); results carry a request id": 6,
    "L10 timestamped note each turn, then the same failing fetch and parse": 9,
}


@pytest.mark.parametrize("name", list(CAUGHT3), ids=lambda n: n.split()[0])
def test_new_loop_is_caught(name):
    assert run_trace(LOOPS3[name]) == CAUGHT3[name]


def test_h2_each_rule_catches_l7_and_l9_on_its_own():
    # H2 was "never caught, even at 300 calls". Now the cycle rule catches them
    # (durations and request ids are masked), and so does each other rule alone.
    only = {"loop_threshold": None, "cycle_repeats": None, "no_progress_steps": None, "max_exact_repeats": None}
    for tr in (_l7(100), _l9(100)):
        assert run_trace(tr) is not None
        assert run_trace(tr, **{**only, "cycle_repeats": 3}) is not None
        assert run_trace(tr, **{**only, "loop_threshold": 6}) is not None
        assert run_trace(tr, **{**only, "no_progress_steps": 10}) is not None
    # The exact-repeat cap alone: run-wide, no 20-step window (the reviewer's fix).
    assert run_trace(_l7(100), **{**only, "max_exact_repeats": 10}) == 30


def test_h2_the_timestamp_no_longer_hides_the_loop():
    no_time = [(t, a, "1 failed, 11 passed" if t == "Bash" else r) for t, a, r in _l7()]
    assert run_trace(no_time) == run_trace(_l7()) == 9


def test_cycle_whose_answers_really_change_is_not_a_loop():
    # Each call in the cycle gets an answer it never got before: progress.
    cycle = [s for i in range(200) for s in [("a", {}, f"a{i}"), ("b", {}, f"b{i}"), ("c", {}, f"c{i}")]]
    assert run_trace(cycle) is None
    # The same answers every round: caught as a cycle.
    same = [s for _ in range(200) for s in [("a", {}, "x"), ("b", {}, "y"), ("c", {}, "z")]]
    assert run_trace(same) == 9


# --------------------------------------------------------------------------
# Settings and CLI vs README
# --------------------------------------------------------------------------


def test_cap_larger_than_window_is_rejected():  # review3 L1, fixed
    with pytest.raises(ValueError, match="max_exact_repeats \\(10\\) can't be larger than loop_window \\(8\\)"):
        Breaker(loop_window=8, loop_threshold=4)
    email = [("send_email", {"to": "ops@example.com", "body": "x"}, f"sent <{i}@mail>") for i in range(60)]
    assert run_trace(email, loop_window=8, loop_threshold=None, max_exact_repeats=8) == 8


def test_replay_has_flags_for_every_setting():  # review3 M2, fixed
    r = subprocess.run([sys.executable, "-m", "loop_breaker", "replay", "--help"], capture_output=True, text=True, timeout=60)
    for flag in ("--max-exact-repeats", "--wait-tool", "--on-loop", "--cycle-repeats", "--no-progress-steps", "--loop-window"):
        assert flag in r.stdout, flag


def test_custom_wait_tool_name_matches_any_case():  # review3 L2, fixed
    poll = [s for _ in range(8) for s in [("sleep", {"seconds": 5}, "ok"), ("get_status", {"id": "j"}, "pending")]]
    assert run_trace(poll, wait_tools=["Sleep"]) is None


def test_wait_tool_name_is_case_insensitive_and_not_a_loop_itself():
    poll = [s for _ in range(8) for s in [("Sleep", {"seconds": 5}, "ok"), ("get_status", {"id": "j"}, "pending")]]
    assert run_trace(poll) is None


# --------------------------------------------------------------------------
# Concurrency: per-run breakers (each repeated 3 times)
# --------------------------------------------------------------------------

LG_RUNS: list[str] = []


def _lg_app():
    from langchain_core.messages import AIMessage
    from langchain_core.tools import tool
    from langgraph.graph import START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode, tools_condition

    @tool
    def search(query: str) -> str:
        """Search."""
        LG_RUNS.append(query)
        return "no results"

    def msg(i, query):
        return AIMessage(
            content="",
            tool_calls=[{"name": "search", "args": {"query": query}, "id": f"c{i}"}],
            usage_metadata={"input_tokens": 10, "output_tokens": 1, "total_tokens": 11},
        )

    def agent(state):
        n = sum(1 for m in state["messages"] if isinstance(m, AIMessage))
        prompt = state["messages"][0].content
        if prompt == "loop":
            return {"messages": [msg(n, "stuck")]}
        # 5 searches, 4 of them the same query every run uses
        if n < 5:
            return {"messages": [msg(n, "shared query" if n else prompt)]}
        return {"messages": [AIMessage(content=f"done {prompt}")]}

    g = StateGraph(MessagesState)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode([search]))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)
    g.add_edge("tools", "agent")
    return g.compile()


@needs_langgraph
@pytest.mark.parametrize("rep", range(3))
def test_langgraph_batch_one_callback_isolates_runs(rep):
    from loop_breaker.langgraph import LoopBreakerCallback

    LG_RUNS.clear()
    # 5 normal runs x 5 steps = 25 > max_steps=12 if steps were shared, and
    # 20 "shared query" calls > the exact-repeat cap if history were shared.
    cb = LoopBreakerCallback(Breaker(on_loop="stop", max_steps=12))
    prompts = ["a", "b", "loop", "c", "d", "e"]
    outs = _lg_app().batch(
        [{"messages": [("user", p)]} for p in prompts],
        config={"callbacks": [cb], "recursion_limit": 80, "max_concurrency": 6},
        return_exceptions=True,
    )
    assert isinstance(outs[2], LoopDetected), outs[2]
    assert all(s.args == '{"query": "stuck"}' for s in outs[2].report.recent)
    assert [o["messages"][-1].content for i, o in enumerate(outs) if i != 2] == [f"done {p}" for p in "abcde"]
    assert LG_RUNS.count("stuck") == 5
    assert cb._runs.active() == 0  # no per-run state left behind


@needs_langgraph
@pytest.mark.parametrize("rep", range(3))
def test_langgraph_abatch_one_callback_isolates_runs(rep):
    from loop_breaker.langgraph import LoopBreakerCallback

    cb = LoopBreakerCallback(Breaker(on_loop="stop", max_steps=12))
    prompts = ["loop", "a", "b", "c"]
    outs = asyncio.run(
        _lg_app().abatch([{"messages": [("user", p)]} for p in prompts], config={"callbacks": [cb], "recursion_limit": 80}, return_exceptions=True)
    )
    assert isinstance(outs[0], LoopDetected)
    assert [o["messages"][-1].content for o in outs[1:]] == ["done a", "done b", "done c"]


OAI_RUNS: list[str] = []


def _oai_agents():
    os.environ.setdefault("OPENAI_API_KEY", "sk-test-not-used")
    from agents import Agent, Usage, function_tool, set_tracing_disabled
    from agents.items import ModelResponse
    from agents.models.interface import Model
    from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText

    set_tracing_disabled(True)

    @function_tool
    async def search(query: str) -> str:
        """Search."""
        OAI_RUNS.append(query)
        await asyncio.sleep(0)
        return "no results"

    def call(i, args):
        return ResponseFunctionToolCall(type="function_call", call_id=f"call_{i}", name="search", arguments=args, id=f"fc_{i}", status="completed")

    def text(t):
        return ResponseOutputMessage(
            id="m", type="message", role="assistant", status="completed", content=[ResponseOutputText(type="output_text", text=t, annotations=[])]
        )

    class Scripted(Model):
        def __init__(self, script):
            self.script, self.n = script, 0

        async def get_response(self, *a, **kw):
            self.n += 1
            await asyncio.sleep(0)
            return ModelResponse(output=self.script(self.n), usage=Usage(requests=1, input_tokens=10, output_tokens=1, total_tokens=11), response_id=None)

        def stream_response(self, *a, **kw):  # pragma: no cover
            raise NotImplementedError

    def looping(tag):
        return Agent(name="l", instructions="x", model=Scripted(lambda n: [call(f"{tag}L{n}", '{"query": "stuck"}')]), tools=[search])

    def normal(tag):
        # 5 searches, 4 of them a query every run uses
        def script(n):
            if n <= 5:
                return [call(f"{tag}O{n}", '{"query": "shared"}' if n > 1 else '{"query": "%s"}' % tag)]
            return [text(f"ok {tag}")]

        return Agent(name="o", instructions="x", model=Scripted(script), tools=[search])

    return looping, normal


@needs_agents
@pytest.mark.parametrize("rep", range(3))
def test_openai_agents_shared_hooks_concurrent_runs(rep):
    from agents import Runner

    from loop_breaker.openai_agents import LoopBreakerHooks

    looping, normal = _oai_agents()
    OAI_RUNS.clear()
    hooks = LoopBreakerHooks(Breaker(on_loop="stop", max_steps=12))
    tags = ["a", "b", "c", "d", "e"]

    async def go():
        runs = [Runner.run(normal(t), "q", hooks=hooks, max_turns=40) for t in tags]
        runs.insert(2, Runner.run(looping("x"), "q", hooks=hooks, max_turns=40))
        return await asyncio.gather(*runs, return_exceptions=True)

    results = asyncio.run(go())
    trip = find_trip(results[2]) if isinstance(results[2], BaseException) else None
    assert isinstance(trip, LoopDetected), results[2]
    assert all(s.args == '{"query": "stuck"}' for s in trip.report.recent)
    assert OAI_RUNS.count("stuck") == 5
    others = [r for i, r in enumerate(results) if i != 2]
    assert [getattr(r, "final_output", r) for r in others] == [f"ok {t}" for t in tags]


CREW_RUNS: list[str] = []


def _crew():
    for k in ("CREWAI_DISABLE_TELEMETRY", "CREWAI_DISABLE_TRACKING", "OTEL_SDK_DISABLED"):
        os.environ[k] = "true"
    os.environ["CREWAI_TRACING_ENABLED"] = "false"
    from crewai import Agent, Crew, Task
    from crewai.llms.base_llm import BaseLLM
    from crewai.tools import tool

    @tool("lookup")
    def lookup(key: str) -> str:
        """Lookup."""
        CREW_RUNS.append(key)
        return "no match"

    class LLM(BaseLLM):
        def call(self, messages, tools=None, callbacks=None, available_functions=None, from_task=None, from_agent=None, response_model=None, **kw):
            self._track_token_usage_internal({"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11})
            text = json.dumps(messages) if not isinstance(messages, str) else messages
            tag = text.split("TASK=", 1)[1][:6].split("\\")[0].split(" ")[0].strip('".')
            n = text.count("Observation")
            if tag == "loop":
                # alternate two keys so CrewAI's own back-to-back repeat check doesn't step in first
                key = "stuck-a" if n % 2 == 0 else "stuck-b"
            elif n < 5:
                # CrewAI refuses a call identical to the one just before it, so alternate
                key = "shared" if n % 2 else tag
            else:
                return "Thought: done.\nFinal Answer: ok"
            return f'Thought: look it up.\nAction: lookup\nAction Input: {{"key": "{key}"}}'

        def supports_function_calling(self):
            return False

    llm = LLM(model="scripted")
    a = Agent(role="r", goal="g", backstory="b", llm=llm, tools=[lookup], max_iter=60, verbose=False, cache=False)
    return Crew(agents=[a], tasks=[Task(description="Do TASK={x} now", expected_output="e", agent=a)])


@needs_crewai
@pytest.mark.parametrize("rep", range(3))
def test_crewai_kickoff_for_each_gives_each_input_its_own_breaker(rep):
    from loop_breaker.crewai import guard

    CREW_RUNS.clear()
    # 4 inputs x 5 lookups = 20 > max_steps=12 if shared; then a looping input.
    # (Sequential: kickoff_for_each runs one input after another.)
    with guard(Breaker(on_loop="stop", max_steps=12)) as hooks:
        with pytest.raises(Exception) as ei:
            _crew().kickoff_for_each(inputs=[{"x": t} for t in ["a1", "b1", "c1", "d1", "loop"]])
    assert isinstance(find_trip(ei.value), LoopDetected), ei.value
    assert CREW_RUNS.count("shared") == 8  # every normal input ran in full (2 each)
    assert hooks.last_breaker.tripped is not None
    assert {json.loads(s.args)["key"] for s in hooks.last_breaker.report().recent} <= {"stuck-a", "stuck-b"}


@needs_crewai
@pytest.mark.parametrize("rep", range(3))
def test_crewai_akickoff_for_each_concurrent_inputs(rep):
    from loop_breaker.crewai import guard

    CREW_RUNS.clear()
    with guard(Breaker(max_steps=12)):
        res = asyncio.run(_crew().akickoff_for_each(inputs=[{"x": t} for t in ["a2", "b2", "c2", "d2"]]))
    assert len(res) == 4
    assert CREW_RUNS.count("shared") == 8


@needs_crewai
@pytest.mark.parametrize("rep", range(3))
def test_crewai_akickoff_for_each_loop_among_concurrent_inputs(rep):
    from loop_breaker.crewai import guard

    CREW_RUNS.clear()
    with guard(Breaker(on_loop="stop", max_steps=12)):
        with pytest.raises(Exception) as ei:
            asyncio.run(_crew().akickoff_for_each(inputs=[{"x": t} for t in ["a3", "loop", "b3", "c3"]]))
    assert isinstance(find_trip(ei.value), LoopDetected)
    assert CREW_RUNS.count("shared") == 6  # the 3 normal inputs ran in full
