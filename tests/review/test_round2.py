"""Independent review, round 2 (commit 8b65143).

Tests named ``test_fp_*`` and ``test_bug_*`` fail on purpose: each one is a
finding in loop-breaker.review2.md. Everything else passes and pins down a
round-1 fix that held up against a new variant.

Core tests run in any venv. Framework tests skip unless that framework is
installed, so run this file in each framework's venv too:

    pytest tests/review/test_round2.py
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import subprocess
import sys

import pytest

from loop_breaker import Breaker, LoopDetected, find_trip


def _has(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


needs_langgraph = pytest.mark.skipif(not (_has("langgraph") and _has("langchain_core")), reason="langgraph not installed")
needs_agents = pytest.mark.skipif(not _has("agents"), reason="openai-agents not installed")
needs_pydantic_ai = pytest.mark.skipif(not _has("pydantic_ai"), reason="pydantic-ai not installed")
needs_crewai = pytest.mark.skipif(not _has("crewai"), reason="crewai not installed")


# --------------------------------------------------------------------------
# The reviewer's traces (N1-N10, L1-L5) now live in tests/realistic_traces.py
# as REVIEW_NORMAL / REVIEW_LOOPS. Builder's round-2 fixes: progress between
# repeats, the exact-repeat cap, wait tools, default loop_threshold 6.
# These were test_fp_* / test_bug_* findings; they now must pass.
# --------------------------------------------------------------------------

from realistic_traces import LOOPS, NORMAL, REVIEW_LOOPS, REVIEW_NORMAL  # noqa: E402

NEW_NORMAL = REVIEW_NORMAL
NEW_LOOPS = REVIEW_LOOPS
DOCUMENTED_MISS = {"L2 search that only adds filler words, always empty"}  # README Limits: cheap string matching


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


@pytest.mark.parametrize("name", list(NEW_NORMAL), ids=lambda n: n.split()[0])
def test_new_normal_trace_is_not_stopped(name):
    blocked = run_trace(NEW_NORMAL[name])
    assert blocked is None, f"{name}: blocked at call {blocked} of {len(NEW_NORMAL[name])}"


@pytest.mark.parametrize("name", [n for n in NEW_LOOPS if n not in DOCUMENTED_MISS], ids=lambda n: n.split()[0])
def test_new_loop_is_caught(name):
    blocked = run_trace(NEW_LOOPS[name])
    # was <= 12 in the review; L5 (edit flip-flop) stops at 13 with threshold 6
    assert blocked is not None and blocked <= 13, blocked


@pytest.mark.parametrize(
    "name",
    ["L3 same failing call, error carries a fresh request id", "L4 duplicate side effect: the same email sent again and again"],
    ids=["L3", "L4"],
)
def test_exact_repeat_loop_with_changing_result_is_caught(name):
    # Same tool, same arguments, 20 times; each result carries a fresh id.
    # Builder (round 3): ids are masked before results are compared, so the
    # answers are the same and the 6th call is a plain repeat. The exact-repeat
    # cap still catches it on its own at the 10th.
    assert run_trace(NEW_LOOPS[name]) == 6
    assert run_trace(NEW_LOOPS[name], no_progress_steps=6) is not None
    assert run_trace(NEW_LOOPS[name], loop_threshold=None) == 10


@pytest.mark.xfail(strict=True, reason="documented limit: similarity is cheap string matching")
def test_filler_word_search_loop_is_caught():
    assert run_trace(NEW_LOOPS["L2 search that only adds filler words, always empty"]) is not None


def test_filler_word_search_loop_is_caught_with_no_progress_steps():
    # Builder (round 3): the calls never match each other, but nothing new
    # comes back, so the opt-in no_progress_steps catches it.
    assert run_trace(NEW_LOOPS["L2 search that only adds filler words, always empty"], no_progress_steps=10) == 12


def test_default_threshold_on_the_combined_trace_set():
    # Replaces test_threshold_4_vs_5_on_independent_traces: the default is
    # chosen on the builder's and the reviewer's traces together.
    normal = {**NORMAL, **NEW_NORMAL}
    loops = {**LOOPS, **NEW_LOOPS}

    def fps(t):
        return {n for n, tr in normal.items() if run_trace(tr, loop_threshold=t)}

    def caught(t):
        return {n for n, tr in loops.items() if run_trace(tr, loop_threshold=t)}

    assert Breaker().loop_threshold == 6
    assert fps(6) == set() and len(caught(6)) == len(loops) - 1  # all but L2
    assert fps(5) == {"N6 poll an export: same answer 4 times, then ready"}  # why not 5


def test_wait_tool_between_polls_makes_it_a_poll_and_the_cap_still_applies():
    poll = [s for _ in range(12) for s in [("wait", {"seconds": 30}, "waited"), ("get_status", {"id": 1}, "running")]]
    assert run_trace(poll[:16]) is None  # 8 polls with waits: fine
    blocked = run_trace(poll)
    assert blocked is not None and blocked <= 20  # 10th identical call hits the cap


# --------------------------------------------------------------------------
# Round-1 H2 (numbers in strings, word swaps): new variants that hold.
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "calls",
    [
        pytest.param([{"language": lang, "since": "weekly"} for lang in ["cpp", "csharp", "css", "clojure", "c"]], id="prefix-words"),
        pytest.param(
            [{"query": f"SELECT sku FROM products WHERE category = '{c}' ORDER BY stock"} for c in ["shirts", "skirts", "shorts", "shirt", "skirt"]],
            id="one-letter-words",
        ),
        pytest.param([{"command": f"git show --stat {s}"} for s in ["a3f9c2e", "b71d0fa", "c0ffee1", "d4e5f6a", "e9b8c7d"]], id="git-shas"),
        pytest.param(
            [{"text": "Your order has shipped and will arrive within three business days.", "target": t} for t in ["fr", "de", "es", "it", "pt"]],
            id="translate-targets",
        ),
    ],
)
def test_parallel_batches_with_close_values_are_not_a_loop(calls):
    b = Breaker()
    for args in calls:  # no results: all fired in one model message
        b.step("tool", args)


# --------------------------------------------------------------------------
# Replay variants (round-1 M5 / low #8)
# --------------------------------------------------------------------------


def _replay(tmp_path, name, data: bytes):
    p = tmp_path / name
    p.write_bytes(data)
    return subprocess.run(
        [sys.executable, "-m", "loop_breaker", "replay", str(p)], capture_output=True, text=True, timeout=60
    )


def test_replay_crlf_file_is_read(tmp_path):
    line = b'{"tool":"search","args":{"q":"x"},"result":"none"}\r\n'
    r = _replay(tmp_path, "crlf.jsonl", line * 6)
    assert r.returncode == 3, r.stdout + r.stderr  # round 3: 3 = loop warning (warn is the default)


def test_replay_pretty_printed_json_is_an_error(tmp_path):
    r = _replay(tmp_path, "pretty.json", b'{\n  "tool": "search",\n  "args": {"q": "x"}\n}\n')
    assert r.returncode == 1


def test_replay_utf8_bom_keeps_the_first_event(tmp_path):
    # Windows PowerShell 5.1 `Out-File -Encoding utf8` writes a BOM. Fixed:
    # the file is read as utf-8-sig. (6 calls: the default threshold is now 6.)
    line = b'{"tool":"search","args":{"q":"x"},"result":"none"}\n'
    r = _replay(tmp_path, "bom.jsonl", b"\xef\xbb\xbf" + line * 6)
    assert r.returncode == 3, r.stdout + r.stderr  # round 3: 3 = loop warning
    assert "6 tool calls in file" in r.stdout


# --------------------------------------------------------------------------
# LangGraph (round-1 M1: reused graphs and callbacks)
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
        # Stateless script keyed on the user's prompt, so one compiled graph
        # serves many runs (the reuse case).
        n = sum(1 for m in state["messages"] if isinstance(m, AIMessage))
        prompt = state["messages"][0].content
        if prompt == "loop":
            return {"messages": [msg(n, "stuck")]}
        if prompt.startswith("same"):
            return {"messages": [msg(n, "company overview acme") if n < 2 else AIMessage(content="done")]}
        turns = 25 if prompt.startswith("long") else 3
        return {"messages": [msg(n, f"{prompt}-{n}") if n < turns else AIMessage(content="done")]}

    g = StateGraph(MessagesState)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode([search]))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)
    g.add_edge("tools", "agent")
    return g.compile()


class _Clock:
    t = 0.0

    def __call__(self):
        return self.t


@needs_langgraph
def test_langgraph_abandoned_stream_does_not_block_the_next_reset():
    from loop_breaker.langgraph import LoopBreakerCallback

    clock = _Clock()
    cb = LoopBreakerCallback(Breaker(max_seconds=60, clock=clock))
    app = _lg_app()
    for _ in app.stream({"messages": [("user", "a")]}, config={"callbacks": [cb]}):
        break  # caller stops reading early
    clock.t = 3600
    out = app.invoke({"messages": [("user", "b")]}, config={"callbacks": [cb]})
    assert out["messages"][-1].content == "done"


@needs_langgraph
def test_langgraph_same_callback_after_a_trip_serves_a_normal_run():
    from loop_breaker.langgraph import LoopBreakerCallback

    cb = LoopBreakerCallback(Breaker(on_loop="stop"))
    app = _lg_app()
    with pytest.raises(LoopDetected):
        app.invoke({"messages": [("user", "loop")]}, config={"callbacks": [cb], "recursion_limit": 100})
    out = app.invoke({"messages": [("user", "same")]}, config={"callbacks": [cb]})
    assert out["messages"][-1].content == "done"


@needs_langgraph
def test_bug_langgraph_batch_with_one_callback_trips_normal_runs():
    # graph.batch(inputs, config=...) is LangChain's standard way to run a
    # graph over several inputs; it runs them at the same time. Each run
    # searches the same thing twice (normal), but they share one breaker, so
    # the 5th search across runs trips. See review2 M2.
    from loop_breaker.langgraph import LoopBreakerCallback

    cb = LoopBreakerCallback(Breaker())
    outs = _lg_app().batch([{"messages": [("user", f"same{i}")]} for i in range(3)], config={"callbacks": [cb]})
    assert all(o["messages"][-1].content == "done" for o in outs)


@needs_langgraph
def test_bug_langgraph_readme_pattern_one_looping_request_kills_a_concurrent_normal_one():
    # README: a module-level Breaker, LoopBreakerCallback(breaker) per invoke.
    # In a server, two requests overlap: one loops, one is normal.
    from loop_breaker.langgraph import LoopBreakerCallback

    breaker = Breaker(on_loop="stop")
    app = _lg_app()

    async def go():
        return await asyncio.gather(
            app.ainvoke({"messages": [("user", "loop")]}, config={"callbacks": [LoopBreakerCallback(breaker)], "recursion_limit": 60}),
            app.ainvoke({"messages": [("user", "long")]}, config={"callbacks": [LoopBreakerCallback(breaker)], "recursion_limit": 60}),
            return_exceptions=True,
        )

    looping, normal = asyncio.run(go())
    assert isinstance(looping, LoopDetected)
    assert isinstance(normal, dict), f"the normal request was stopped too: {normal!r}"


# --------------------------------------------------------------------------
# Pydantic AI (round-1 H3: concurrent runs of one agent)
# --------------------------------------------------------------------------


def _pai_agent(cap):
    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
    from pydantic_ai import Agent
    from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, ToolCallPart, UserPromptPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel
    from pydantic_ai.usage import RequestUsage

    def prompt_of(messages):
        for m in messages:
            if isinstance(m, ModelRequest):
                for p in m.parts:
                    if isinstance(p, UserPromptPart):
                        return p.content

    async def fn(messages, info: AgentInfo):
        await asyncio.sleep(0)  # let concurrent runs interleave
        n = sum(1 for m in messages if isinstance(m, ModelResponse)) + 1
        p = prompt_of(messages)
        if p == "loop":
            parts = [ToolCallPart("search", {"query": "stuck"})]
        elif n <= 3:
            parts = [ToolCallPart("search", {"query": "shared query"})]  # same args in every run
        else:
            parts = [TextPart(f"done {p}")]
        return ModelResponse(parts=parts, usage=RequestUsage(input_tokens=10, output_tokens=1))

    agent = Agent(FunctionModel(fn), capabilities=[cap])

    @agent.tool_plain
    async def search(query: str) -> str:
        await asyncio.sleep(0)
        return "no results"

    return agent


@needs_pydantic_ai
def test_pydantic_ai_concurrent_runs_are_isolated_and_only_the_loop_is_stopped():
    from pydantic_ai.usage import UsageLimits

    from loop_breaker.pydantic_ai import LoopBreakerCapability

    # 5 normal runs x 3 identical searches = 15 identical calls in flight, plus
    # one run that loops. max_steps=8 would trip if steps were shared.
    agent = _pai_agent(LoopBreakerCapability(Breaker(on_loop="stop", max_steps=8)))

    async def go():
        prompts = ["a", "b", "loop", "c", "d", "e"]
        return await asyncio.gather(
            *[agent.run(p, usage_limits=UsageLimits(request_limit=None)) for p in prompts], return_exceptions=True
        )

    results = asyncio.run(go())
    assert isinstance(results[2], LoopDetected)
    assert [r.output for i, r in enumerate(results) if i != 2] == ["done a", "done b", "done c", "done d", "done e"]
    # the loop's report only has its own calls
    assert all(s.args == '{"query": "stuck"}' for s in results[2].report.recent)


@needs_pydantic_ai
def test_pydantic_ai_concurrent_iter_runs_are_isolated():
    from pydantic_ai.usage import UsageLimits

    from loop_breaker.pydantic_ai import LoopBreakerCapability

    agent = _pai_agent(LoopBreakerCapability(Breaker()))

    async def via_iter(p):
        async with agent.iter(p, usage_limits=UsageLimits(request_limit=None)) as run:
            async for _ in run:
                pass
        return run.result.output

    async def go():
        return await asyncio.gather(*[via_iter(p) for p in "wxyz"])

    assert asyncio.run(go()) == ["done w", "done x", "done y", "done z"]


# --------------------------------------------------------------------------
# OpenAI Agents SDK (round-1 M1: reuse; overlapping runs)
# --------------------------------------------------------------------------

OAI_RUNS: list[str] = []


def _oai():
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

    def normal(tag, turns=25):
        return Agent(
            name="o",
            instructions="x",
            model=Scripted(lambda n: [call(f"{tag}O{n}", '{"query": "q%d"}' % n)] if n <= turns else [text("ok")]),
            tools=[search],
        )

    return looping, normal, search, Scripted, call, text


@needs_agents
def test_bug_openai_agents_shared_hooks_let_a_concurrent_loop_run_forever():
    # Two overlapping runs with one hooks object: every model call from the
    # other run "starts a new run" and wipes the breaker, so the looping run's
    # 30 identical calls all execute and only max_turns ends it. See review2 M2.
    from agents import Runner

    from loop_breaker.openai_agents import LoopBreakerHooks

    looping, normal, *_ = _oai()
    OAI_RUNS.clear()
    hooks = LoopBreakerHooks(Breaker(on_loop="stop"))

    async def go():
        return await asyncio.gather(
            Runner.run(looping("a"), "q", hooks=hooks, max_turns=30),
            Runner.run(normal("a"), "q", hooks=hooks, max_turns=30),
            return_exceptions=True,
        )

    loop_result, _ = asyncio.run(go())
    assert isinstance(find_trip(loop_result), LoopDetected), f"{OAI_RUNS.count('stuck')} identical calls ran: {loop_result!r}"


@needs_agents
def test_bug_openai_agents_readme_pattern_one_looping_request_kills_a_concurrent_normal_one():
    # README: a module-level Breaker, hooks=LoopBreakerHooks(breaker) per run.
    from agents import Runner

    from loop_breaker.openai_agents import LoopBreakerHooks

    looping, normal, *_ = _oai()
    breaker = Breaker(on_loop="stop")

    async def go():
        return await asyncio.gather(
            Runner.run(looping("b"), "q", hooks=LoopBreakerHooks(breaker), max_turns=30),
            Runner.run(normal("b"), "q", hooks=LoopBreakerHooks(breaker), max_turns=30),
            return_exceptions=True,
        )

    loop_result, normal_result = asyncio.run(go())
    assert isinstance(find_trip(loop_result), LoopDetected)
    assert getattr(normal_result, "final_output", None) == "ok", f"the normal run was stopped too: {normal_result!r}"


@needs_agents
def test_openai_agents_handoff_does_not_reset_the_breaker():
    from agents import Agent, Runner

    from loop_breaker.openai_agents import LoopBreakerHooks

    _, _, search, Scripted, call, _ = _oai()
    OAI_RUNS.clear()
    second = Agent(name="second", instructions="x", model=Scripted(lambda n: [call(f"S{n}", '{"query": "stuck"}')]), tools=[search])
    from openai.types.responses import ResponseFunctionToolCall

    def first_script(n):
        if n <= 3:
            return [call(f"F{n}", '{"query": "stuck"}')]
        return [ResponseFunctionToolCall(type="function_call", call_id=f"h{n}", name="transfer_to_second", arguments="{}", id=f"fh{n}", status="completed")]

    first = Agent(name="first", instructions="x", model=Scripted(first_script), tools=[search], handoffs=[second])
    with pytest.raises(Exception) as ei:
        asyncio.run(Runner.run(first, "q", hooks=LoopBreakerHooks(Breaker(on_loop="stop")), max_turns=30))
    assert isinstance(find_trip(ei.value), LoopDetected)
    assert OAI_RUNS.count("stuck") == 5  # builder: default threshold is now 6


# --------------------------------------------------------------------------
# CrewAI (round-1 M4 result mapping; M1 reuse)
# --------------------------------------------------------------------------


def _crew(script, counter):
    for k in ("CREWAI_DISABLE_TELEMETRY", "CREWAI_DISABLE_TRACKING", "OTEL_SDK_DISABLED"):
        os.environ[k] = "true"
    os.environ["CREWAI_TRACING_ENABLED"] = "false"
    from crewai import Agent, Crew, Task
    from crewai.llms.base_llm import BaseLLM
    from crewai.tools import tool

    @tool("lookup")
    def lookup(key: str) -> str:
        """Lookup."""
        counter.append(key)
        return f"value #{len(counter)} for {key}"

    class NativeLLM(BaseLLM):
        script: object = None
        calls: int = 0

        def call(self, messages, tools=None, callbacks=None, available_functions=None, from_task=None, from_agent=None, response_model=None, **kw):
            self.calls += 1
            self._track_token_usage_internal({"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11})
            todo = self.script(self.calls)
            if not todo:
                return "Final."
            return [
                {"id": f"call_{self.calls}_{k}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
                for k, (n, a) in enumerate(todo)
            ]

        def supports_function_calling(self):
            return True

    llm = NativeLLM(model="scripted", script=script)
    a = Agent(role="r", goal="g", backstory="b", llm=llm, tools=[lookup], max_iter=60, verbose=False, cache=False)
    return Crew(agents=[a], tasks=[Task(description="d {x}", expected_output="e", agent=a)])


@needs_crewai
def test_crewai_parallel_identical_calls_get_their_own_results():
    from loop_breaker.crewai import guard

    b = Breaker(max_steps=50)
    with guard(b) as hooks:
        _crew(lambda n: [("lookup", {"key": "a"}), ("lookup", {"key": "a"}), ("lookup", {"key": "b"})] if n == 1 else None, []).kickoff(
            inputs={"x": 1}
        )
    pairs = [(json.loads(s.args)["key"], s.result) for s in hooks.last_breaker.report().recent]  # builder: per-run copies
    assert len(pairs) == 3
    assert all(r is not None and r.endswith(f"for {k}") for k, r in pairs), pairs
    assert len({r for _, r in pairs}) == 3  # no result recorded twice


@needs_crewai
def test_bug_crewai_kickoff_for_each_shares_one_budget():
    # kickoff_for_each is CrewAI's API for running a crew over several inputs.
    # Inside one guard() the 4 runs share one breaker: 4 x 3 steps > max_steps=10.
    from loop_breaker.crewai import guard

    b = Breaker(max_steps=10)
    with guard(b):
        _crew(lambda n: [("lookup", {"key": f"k{n}"})] if n <= 3 else None, []).kickoff_for_each(inputs=[{"x": i} for i in range(4)])
