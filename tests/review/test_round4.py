"""Independent review, round 4 (commit ccd83bc).

New normal traces (N21-N30) and loops (L11-L16) that are not in
tests/realistic_traces.py, checks of the round-3 redesign (warn by default,
the numbers-only rule, no_progress off, one warning per stall), and the same
traces run through every framework adapter with stub models.

Tests marked ``xfail(strict=True)`` are open findings in
loop-breaker.review4.md: when one is fixed its xfail turns into an XPASS
failure, so drop the marker then (or, where the finding is closed by
documenting it instead, turn the test into one that pins the documented
behaviour). Tests named ``*_where_it_is_today`` pin a low finding's current
behaviour so a change shows up.

Core tests run in any venv; framework tests skip unless that framework is
installed, so run this file in each framework's venv too.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import random
import uuid

import pytest

from loop_breaker import Breaker, BudgetExceeded, LoopDetected, find_trip


def _has(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


needs_langgraph = pytest.mark.skipif(not (_has("langgraph") and _has("langchain_core")), reason="langgraph not installed")
needs_agents = pytest.mark.skipif(not _has("agents"), reason="openai-agents not installed")
needs_pydantic_ai = pytest.mark.skipif(not _has("pydantic_ai"), reason="pydantic-ai not installed")
needs_crewai = pytest.mark.skipif(not _has("crewai"), reason="crewai not installed")


def stop_at(trace, **limits):
    """Stop mode: 1-based index of the blocked call, or None."""
    b = Breaker(**{"on_loop": "stop", **limits})
    for i, (tool, args, result) in enumerate(trace, 1):
        try:
            s = b.step(tool, args)
        except LoopDetected:
            return i
        if result is not None:
            b.record_result(result, s)
    return None


def warned_at(trace, **limits):
    """Default (warn) mode: the step index of every warning."""
    b = Breaker(**limits)
    for tool, args, result in trace:
        s = b.step(tool, args)
        if result is not None:
            b.record_result(result, s)
    return [w.step.index for w in b.warnings]


# --------------------------------------------------------------------------
# Traces
# --------------------------------------------------------------------------


def pytest_out(failed, passed, secs, head=""):
    body = f"{failed} failed, {passed} passed" if failed else f"{passed} passed"
    return f"{head}FAILED tests/test_cart.py::test_total - AssertionError\n==== {body} in {secs:.2f}s ===="


_rng = random.Random(4)
GMAIL_IDS = ["%016x" % _rng.getrandbits(64) for _ in range(12)]
TICKETS = [str(uuid.UUID(int=_rng.getrandbits(128))) for _ in range(10)]
ADDRS = ["0x7f%010x" % _rng.getrandbits(40) for _ in range(40)]
SEEDS = [_rng.randint(2_000_000_000, 4_000_000_000) for _ in range(40)]
FEED = ["post by @ana: launch day", "post by @raj: hiring", "post by @mei: benchmarks", "post by @tom: release notes"]


def _cart_cycle(out, rounds=15):
    return [
        s
        for i in range(rounds)
        for s in [
            ("Read", {"file_path": "/work/app/src/cart.py"}, "def total(items):\n    return sum(i.price for i in items)\n"),
            (
                "Edit",
                {"file_path": "/work/app/src/cart.py", "old_string": "return sum(i.price)", "new_string": "return sum(i.price * i.qty)"},
                "<tool_use_error>String to replace not found in file.</tool_use_error>",
            ),
            ("Bash", {"command": "pytest -q tests/test_cart.py", "description": "Run cart tests"}, out(i)),
        ]
    ]


N21 = "N21 inbox cleanup: label + archive 12 newsletters (Gmail message ids)"
N22 = "N22 helpdesk triage: assign + tag 10 tickets keyed by UUID"
N23 = "N23 backfill 14 daily partitions: run, then check"
N25 = "N25 browser agent scrolls a long feed 8 times (scroll answers the same; the page goes to the model), then extracts"
N26 = "N26 game agent walks north 12 squares; only the position changes"

NORMAL4 = {
    N21: [
        s
        for g in GMAIL_IDS
        for s in [
            ("gmail_add_label", {"message_id": g, "label": "Newsletters"}, {"ok": True}),
            ("gmail_archive", {"message_id": g}, {"ok": True}),
        ]
    ],
    N22: [
        s
        for t in TICKETS
        for s in [
            ("assign_ticket", {"ticket_id": t, "team": "billing"}, "assigned"),
            ("add_tag", {"ticket_id": t, "tag": "refund-request"}, "tagged"),
        ]
    ],
    N23: [
        s
        for d in range(1, 15)
        for s in [
            ("run_backfill", {"table": "events", "date": f"2026-11-{d:02d}"}, "backfill finished"),
            ("check_partition", {"table": "events", "date": f"2026-11-{d:02d}"}, "partition OK"),
        ]
    ],
    "N24 Claude Code: TodoWrite, Read, Edit, pytest; one failure fixed per round": [
        s
        for i in range(8)
        for s in [
            (
                "TodoWrite",
                {"todos": [{"content": f"fix test {j}", "status": "completed" if j < i else "pending"} for j in range(8)]},
                "Todos have been modified successfully.",
            ),
            ("Read", {"file_path": f"/work/app/src/mod{i}.py"}, f"<mod{i} source>"),
            ("Edit", {"file_path": f"/work/app/src/mod{i}.py", "old_string": "return None", "new_string": f"return value_{i}"}, "The file has been updated."),
            ("Bash", {"command": "pytest -q", "description": "Run tests"}, pytest_out(7 - i, 30 + i, 1.2 + 0.05 * i)),
        ]
    ],
    N25: (
        [("scroll_down", {"amount": 1}, "Scrolled down the page by one page") for _ in range(8)]
        + [("extract_content", {"goal": "list the posts"}, "\n".join(FEED * 8))]
    ),
    N26: [("move", {"direction": "north"}, {"position": [3, 4 + k], "hp": 20}) for k in range(12)],
    "N27 support agent: look up 5 orders, refund 2": (
        [("lookup_order", {"order_id": f"A-10{k:02d}"}, {"status": "delivered" if k % 2 else "late", "total": 20 + k}) for k in range(5)]
        + [("refund_order", {"order_id": "A-1000", "amount": 20}, "refunded"), ("refund_order", {"order_id": "A-1002", "amount": 22}, "refunded")]
    ),
    "N28 SWE-agent scrolls through a 600-line file": (
        [("open", {"path": "/repo/src/parser.py"}, "[File: /repo/src/parser.py (600 lines total)]\n1: import re\n...")]
        + [
            ("scroll_down", {}, f"[File: /repo/src/parser.py (600 lines total)]\n({100 * k} more lines above)\n{100 * k + 1}: def rule_{k}(tok):\n...")
            for k in range(1, 6)
        ]
    ),
    "N29 watch an error counter: `sleep 60 && curl metrics`, 12 times, count rising": [
        ("Bash", {"command": "sleep 60 && curl -s localhost:9090/metrics | grep http_errors_total"}, f'http_errors_total{{code="500"}} {17 + 3 * k}')
        for k in range(12)
    ],
    "N30 SQL agent: 3 queries, a timeout retried once, then success": [
        ("run_sql", {"sql": "SELECT COUNT(*) FROM orders"}, "1204"),
        ("run_sql", {"sql": "SELECT status, COUNT(*) FROM orders GROUP BY status"}, "delivered 1100, late 104"),
        ("run_sql", {"sql": "SELECT * FROM orders o JOIN payments p USING (order_id) WHERE o.status = 'late'"}, "error: statement timeout"),
        ("run_sql", {"sql": "SELECT * FROM orders o JOIN payments p USING (order_id) WHERE o.status = 'late'"}, "104 rows"),
        ("run_sql", {"sql": "SELECT AVG(p.amount) FROM payments p"}, "41.07"),
    ],
}

L11 = "L11 Read/Edit/pytest cycle; the failure shows an object address (0x...)"
L12 = "L12 Read/Edit/pytest cycle; pytest-randomly prints a new seed each run"
L13 = "L13 same failing test run 8 times, a real fix, then stuck again for 40 runs"
L14 = "L14 browser agent clicks Submit, the form shows the same error"

LOOPS4 = {
    L11: _cart_cycle(lambda i: pytest_out(1, 11, 0.4 + 0.01 * i).replace("AssertionError", f"assert <app.cart.Cart object at {ADDRS[i]}> == 30")),
    L12: _cart_cycle(lambda i: pytest_out(1, 11, 0.4 + 0.01 * i, head=f"Using --randomly-seed={SEEDS[i]}\n")),
    L13: (
        [("Bash", {"command": "npm test -- cart"}, "FAIL cart total: expected 30, got 20")] * 8
        + [("Edit", {"file_path": "src/cart.js", "old_string": "a", "new_string": f"b{i}"}, "The file has been updated.") for i in range(3)]
        + [("Bash", {"command": "npm test -- cart"}, "FAIL cart discount: expected 5, got 0")] * 40
    ),
    L14: [
        s
        for _ in range(8)
        for s in [
            ("click_element_by_index", {"index": 17}, "Clicked button with index 17: Submit"),
            ("extract_content", {"goal": "what does the form say"}, "Error: Phone number is required"),
        ]
    ],
    "L15 five-call round that never lands (TodoWrite, Read, Grep, Edit fails, test fails)": [
        s
        for _ in range(15)
        for s in [
            ("TodoWrite", {"todos": [{"content": "fix cart total", "status": "in_progress"}]}, "Todos have been modified successfully."),
            ("Read", {"file_path": "/work/app/src/cart.py"}, "<cart.py>"),
            ("Grep", {"pattern": "qty", "path": "/work/app/src"}, "No matches found"),
            (
                "Edit",
                {"file_path": "/work/app/src/cart.py", "old_string": "price)", "new_string": "price * qty)"},
                "<tool_use_error>String to replace not found in file.</tool_use_error>",
            ),
            ("Bash", {"command": "npm test -- cart"}, "FAIL cart total: expected 30, got 20"),
        ]
    ],
    "L16 posts the same Slack message again and again; each answer has a new ts": [
        ("slack_post_message", {"channel": "C024BE91L", "text": "Deploy finished"}, {"ok": True, "ts": f"1733220{k:03d}.00{k:04d}"}) for k in range(15)
    ],
}

CYCLE_FP = [N21, N22, N23]  # M1
OK4 = [n for n in NORMAL4 if n not in CYCLE_FP + [N25, N26]]
CAUGHT4 = {  # stop mode / first warning
    L13: 6,
    L14: 6,
    "L15 five-call round that never lands (TodoWrite, Read, Grep, Edit fails, test fails)": 30,
    "L16 posts the same Slack message again and again; each answer has a new ts": 10,
}


# --------------------------------------------------------------------------
# Core: traces at the defaults
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", OK4, ids=lambda n: n.split()[0])
def test_normal_trace_gets_no_warning(name):
    assert warned_at(NORMAL4[name]) == []
    assert stop_at(NORMAL4[name]) is None


@pytest.mark.xfail(strict=True, reason="review4 M1: the cycle rule masks ids and dates in arguments, so a 2-call batch per item is a 'cycle'")
@pytest.mark.parametrize("name", CYCLE_FP, ids=lambda n: n.split()[0])
def test_m1_per_item_batch_is_not_a_cycle(name):
    assert warned_at(NORMAL4[name]) == []


@pytest.mark.parametrize("name", CYCLE_FP, ids=lambda n: n.split()[0])
def test_m1_per_item_batch_is_flagged_where_it_is_today(name):
    b = Breaker(on_loop="stop")
    with pytest.raises(LoopDetected) as ei:
        for tool, args, result in NORMAL4[name]:
            b.record_result(result, b.step(tool, args))
    assert ei.value.reason == "cycle" and ei.value.report.blocked.index == 6
    # every call in the "cycle" was a different call
    recent = ei.value.report.recent
    assert len({(s.tool, s.args) for s in recent}) == len(recent)


def test_low_back_to_back_stateful_tools_are_flagged_where_it_is_today():
    # Low 2: a constant answer is flagged at the 6th call, a numbers-only
    # change at the 10th. README Limits only talks about polls.
    assert warned_at(NORMAL4[N25]) == [6]
    assert warned_at(NORMAL4[N26]) == [10]
    assert warned_at(NORMAL4[N26], exclude_tools=["move"]) == []


@pytest.mark.parametrize("name", list(CAUGHT4), ids=lambda n: n.split()[0])
def test_loop_is_flagged(name):
    assert stop_at(LOOPS4[name]) == CAUGHT4[name]
    assert warned_at(LOOPS4[name])[:1] == [CAUGHT4[name]]


@pytest.mark.xfail(strict=True, reason="review4 Low 1: 0x... addresses in test output aren't masked, so the cycle is never caught")
def test_low_cycle_with_object_address_is_caught():
    out = lambda i: pytest_out(1, 11, 0.4).replace("AssertionError", f"assert <Cart object at 0x7f{0x3a2b1c4d50 + 4096 * i:010x}> == 30")  # noqa: E731
    assert stop_at(_cart_cycle(out, 100)) is not None  # 300 calls


def test_low_cycle_with_random_seed_is_never_caught_today():
    # Low 1: documented class ("a random token"), but README says the
    # exact-repeat cap catches it; for a cycle it doesn't.
    out = lambda i: pytest_out(1, 11, 0.4, head=f"Using --randomly-seed={2_000_000_000 + 7919 * i}\n")  # noqa: E731
    assert stop_at(_cart_cycle(out, 100)) is None  # 300 calls


@pytest.mark.xfail(strict=True, reason="review4 M2: a later stall of the same call after real progress gets no warning")
def test_m2_second_stall_of_the_same_call_warns_again():
    assert len(warned_at(LOOPS4[L13])) == 2


def test_m2_second_stall_alone_would_warn():
    # the 40-run stall on its own is warned at its 6th call; after an earlier
    # warning for the same call it is silent
    assert warned_at(LOOPS4[L13][11:]) == [6]
    assert warned_at(LOOPS4[L13]) == [6]


@pytest.mark.xfail(strict=True, reason="review4 Low 3: loop_window=10 silently turns off 4-call cycles (they need 12 steps)")
def test_low_loop_window_too_small_for_a_cycle_is_rejected_or_works():
    trace = [s for _ in range(30) for s in [("read", {}, "x"), ("grep", {}, "none"), ("ls", {}, "a b"), ("cat", {}, "y")]]
    try:
        hits = warned_at(trace, loop_window=10, loop_threshold=None, max_exact_repeats=None)
    except ValueError:
        return
    assert hits


def test_no_progress_is_off_by_default_and_on_in_replay_only_when_asked():
    assert Breaker().no_progress_steps is None
    from loop_breaker.cli import build_parser

    assert build_parser().parse_args(["replay", "x"]).no_progress_steps == 0  # 0 = off


def test_warn_mode_first_warning_is_where_stop_mode_stops_on_review4_traces():
    for tr in list(NORMAL4.values()) + list(LOOPS4.values()):
        w = warned_at(tr)
        assert (w[0] if w else None) == stop_at(tr)


def test_one_warning_per_stall_in_a_long_stuck_run():
    for tr in (LOOPS4[L14] * 50, LOOPS4[L11] * 5, LOOPS4["L16 posts the same Slack message again and again; each answer has a new ts"] * 20):
        assert len(warned_at(tr, max_steps=len(tr) + 1)) <= 2


# --------------------------------------------------------------------------
# The same traces through every adapter (stub models, warn mode)
# --------------------------------------------------------------------------

FW_TRACES = [N21, "N24 Claude Code: TodoWrite, Read, Edit, pytest; one failure fixed per round", L14, "L16 posts the same Slack message again and again; each answer has a new ts", L13]
ALL4 = {**NORMAL4, **LOOPS4}


def _text(r):
    return r if isinstance(r, str) else json.dumps(r)


def _core_first(tr):
    w = warned_at([(t, a, _text(r)) for t, a, r in tr])
    return w[:1]


def _lg(tr):
    from langchain_core.messages import AIMessage
    from langchain_core.tools import StructuredTool
    from langgraph.graph import START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode, tools_condition
    from pydantic import BaseModel, ConfigDict

    from loop_breaker.langgraph import LoopBreakerCallback

    class AnyArgs(BaseModel):
        model_config = ConfigDict(extra="allow")

    pos = {"n": 0}

    def make(name):
        def f(**kw):
            r = tr[pos["n"]][2]
            pos["n"] += 1
            return _text(r)

        return StructuredTool.from_function(func=f, name=name, description="t", args_schema=AnyArgs)

    def agent(state):
        n = sum(1 for m in state["messages"] if isinstance(m, AIMessage))
        if n < len(tr):
            t, a, _ = tr[n]
            return {"messages": [AIMessage(content="", tool_calls=[{"name": t, "args": a, "id": f"c{n}"}])]}
        return {"messages": [AIMessage(content="done")]}

    g = StateGraph(MessagesState)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode([make(n) for n in sorted({t for t, _, _ in tr})]))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)
    g.add_edge("tools", "agent")
    cb = LoopBreakerCallback(Breaker(max_steps=len(tr) + 10))
    g.compile().invoke({"messages": [("user", "go")]}, config={"callbacks": [cb], "recursion_limit": 3 * len(tr) + 20})
    return [w.step.index for w in cb.last_breaker.warnings][:1]


def _oai(tr):
    os.environ.setdefault("OPENAI_API_KEY", "sk-test-not-used")
    from agents import Agent, FunctionTool, Runner, Usage, set_tracing_disabled
    from agents.items import ModelResponse
    from agents.models.interface import Model
    from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText

    from loop_breaker.openai_agents import LoopBreakerHooks

    set_tracing_disabled(True)
    pos = {"n": 0}

    async def invoke(ctx, args):
        r = tr[pos["n"]][2]
        pos["n"] += 1
        return _text(r)

    tools = [
        FunctionTool(
            name=n,
            description="t",
            params_json_schema={"type": "object", "properties": {}, "additionalProperties": True},
            on_invoke_tool=invoke,
            strict_json_schema=False,
        )
        for n in sorted({t for t, _, _ in tr})
    ]

    class Scripted(Model):
        def __init__(self):
            self.n = 0

        async def get_response(self, *a, **kw):
            self.n += 1
            if self.n <= len(tr):
                t, args, _ = tr[self.n - 1]
                out = [ResponseFunctionToolCall(type="function_call", call_id=f"call_{self.n}", name=t, arguments=json.dumps(args), id=f"fc_{self.n}", status="completed")]
            else:
                out = [
                    ResponseOutputMessage(
                        id="m", type="message", role="assistant", status="completed", content=[ResponseOutputText(type="output_text", text="done", annotations=[])]
                    )
                ]
            return ModelResponse(output=out, usage=Usage(requests=1, input_tokens=10, output_tokens=1, total_tokens=11), response_id=None)

        def stream_response(self, *a, **kw):  # pragma: no cover
            raise NotImplementedError

    hooks = LoopBreakerHooks(Breaker(max_steps=len(tr) + 10))
    asyncio.run(Runner.run(Agent(name="a", instructions="x", model=Scripted(), tools=tools), "go", hooks=hooks, max_turns=len(tr) + 5))
    return [w.step.index for w in hooks.last_breaker.warnings][:1]


def _pai(tr):
    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
    from pydantic_ai import Agent, Tool
    from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import FunctionModel
    from pydantic_ai.usage import RequestUsage, UsageLimits

    from loop_breaker.pydantic_ai import LoopBreakerCapability

    pos = {"n": 0}
    calls = {"n": 0}

    def model_fn(messages, info):
        calls["n"] += 1
        u = RequestUsage(input_tokens=10, output_tokens=1)
        if calls["n"] <= len(tr):
            t, a, _ = tr[calls["n"] - 1]
            return ModelResponse(parts=[ToolCallPart(t, a, tool_call_id=f"c{calls['n']}")], usage=u)
        return ModelResponse(parts=[TextPart("done")], usage=u)

    def f(**kw):
        r = tr[pos["n"]][2]
        pos["n"] += 1
        return _text(r)

    tools = [
        Tool.from_schema(f, name=n, description="t", json_schema={"type": "object", "properties": {}, "additionalProperties": True})
        for n in sorted({t for t, _, _ in tr})
    ]
    cap = LoopBreakerCapability(Breaker(max_steps=len(tr) + 10))
    Agent(FunctionModel(model_fn), tools=tools, capabilities=[cap]).run_sync("go", usage_limits=UsageLimits(request_limit=None, tool_calls_limit=None))
    return [w.step.index for w in cap.last_breaker.warnings][:1]


def _crew_env():
    for k in ("CREWAI_DISABLE_TELEMETRY", "CREWAI_DISABLE_TRACKING", "OTEL_SDK_DISABLED"):
        os.environ[k] = "true"
    os.environ["CREWAI_TRACING_ENABLED"] = "false"


def _crew(tr, on_warning=None):
    _crew_env()
    from crewai import Agent, Crew, Task
    from crewai.llms.base_llm import BaseLLM
    from crewai.tools import BaseTool
    from pydantic import BaseModel, ConfigDict

    from loop_breaker.crewai import guard

    class AnyArgs(BaseModel):
        model_config = ConfigDict(extra="allow")

    pos = {"n": 0}

    def make(name):
        class T(BaseTool):
            args_schema: type = AnyArgs

            def _run(self, **kw):
                r = tr[pos["n"]][2]
                pos["n"] += 1
                return _text(r)

        return T(name=name, description="t")

    class LLM(BaseLLM):
        n: int = 0

        def call(self, messages, tools=None, callbacks=None, available_functions=None, from_task=None, from_agent=None, response_model=None, **kw):
            self._track_token_usage_internal({"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11})
            self.n += 1
            if self.n <= len(tr):
                t, a, _ = tr[self.n - 1]
                return f"Thought: next.\nAction: {t}\nAction Input: {json.dumps(a)}"
            return "Thought: done.\nFinal Answer: ok"

        def supports_function_calling(self):
            return False

    ag = Agent(role="r", goal="g", backstory="b", llm=LLM(model="scripted"), tools=[make(n) for n in sorted({t for t, _, _ in tr})], max_iter=len(tr) + 5, verbose=False, cache=False)
    with guard(Breaker(max_steps=len(tr) + 10, on_warning=on_warning)) as hooks:
        out = Crew(agents=[ag], tasks=[Task(description="go", expected_output="e", agent=ag)]).kickoff()
    return [w.step.index for w in hooks.last_breaker.warnings][:1], pos["n"], out


@needs_langgraph
@pytest.mark.parametrize("name", FW_TRACES, ids=lambda n: n.split()[0])
def test_langgraph_matches_core(name):
    assert _lg(ALL4[name]) == _core_first(ALL4[name])


@needs_agents
@pytest.mark.parametrize("name", FW_TRACES, ids=lambda n: n.split()[0])
def test_openai_agents_matches_core(name):
    assert _oai(ALL4[name]) == _core_first(ALL4[name])


@needs_pydantic_ai
@pytest.mark.parametrize("name", FW_TRACES, ids=lambda n: n.split()[0])
def test_pydantic_ai_matches_core(name):
    assert _pai(ALL4[name]) == _core_first(ALL4[name])


@needs_crewai
def test_crewai_a_trace_without_cycles_matches_core():
    name = "N24 Claude Code: TodoWrite, Read, Edit, pytest; one failure fixed per round"
    assert _crew(ALL4[name])[0] == _core_first(ALL4[name]) == []


@needs_crewai
@pytest.mark.xfail(strict=True, reason="review4 M3: CrewAI's format reminder on every 3rd result hides 2-call cycles from the adapter")
def test_m3_crewai_sees_a_two_call_cycle():
    assert _crew(LOOPS4[L14])[0] == [6]


@needs_crewai
def test_m3_crewai_two_call_cycle_where_it_is_today():
    # the reminder makes every 3rd answer "new": never caught in 16 calls
    assert _crew(LOOPS4[L14])[0] == []


@needs_crewai
@pytest.mark.xfail(strict=True, reason="review4 Low 4: CrewAI swallows an exception raised from on_warning")
def test_low_raising_from_on_warning_stops_a_crewai_run():
    class Stop(Exception):
        pass

    def on_warning(w):
        raise Stop(w.message)

    tr = [("search", {"query": "weather in Paris" if k % 2 else "Weather in Paris?"}, "no results") for k in range(20)]
    with pytest.raises(Stop):
        _crew(tr, on_warning=on_warning)
