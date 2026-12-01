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
    """1-based index of the blocked call, or None if the breaker never trips."""
    b = Breaker(**limits)
    for i, (tool, args, result) in enumerate(trace, 1):
        try:
            s = b.step(tool, args)
        except LoopDetected:
            return i
        if result is not None:
            b.record_result(result, s)
    return None


def pytest_out(failed: int, passed: int, secs: float) -> str:
    # pytest always ends with a duration, so its output changes on every run
    head = f"{failed} failed, {passed} passed" if failed else f"{passed} passed"
    return f"FAILED tests/test_parser.py::test_edge - AssertionError\n==== {head} in {secs:.2f}s ===="


# --------------------------------------------------------------------------
# 10 new normal traces. None should be stopped.
# --------------------------------------------------------------------------

JOBS = ["Data Eng", "SRE", "PM", "ML Eng", "Designer", "Analyst", "QA", "DevRel", "CTO", "Sales", "Support"]
SEARCHES = [
    "EU AI Act general purpose model obligations", "EU AI Act GPAI code of practice", "EU AI Act 2024 timeline",
    "EU AI Act 2025 timeline", "EU AI Act 2026 timeline", "EU AI Act fines turnover", "EU AI Act high-risk annex III",
    "EU AI Act transparency article 50", "UK AI regulation white paper", "UK AI bill 2025", "US AI executive order 2023",
    "US AI executive order 2025", "California SB 1047 veto", "California SB 53", "Colorado AI Act delay",
    "China generative AI measures", "Japan AI promotion act", "Korea AI basic act", "Canada AIDA status",
    "Brazil AI bill PL 2338", "OECD AI principles update", "G7 Hiroshima process code", "ISO 42001 certification",
    "NIST AI RMF generative profile",
]

NORMAL3 = {
    # SWE-agent: run reproduce.py after every edit; the traceback moves as the bug is narrowed down.
    "N11 SWE-agent: edit, then `python reproduce.py`, 11 rounds": [
        s
        for i in range(11)
        for s in [
            (
                "str_replace_editor",
                {"command": "str_replace", "path": "/repo/src/parser.py", "old_str": f"tok{i}", "new_str": f"tok{i + 1}"},
                f"The file /repo/src/parser.py has been edited (line {40 + i})",
            ),
            ("bash", {"command": "python reproduce.py"}, f"IndexError at parser.py:{40 + i}" if i < 10 else "OK: parsed 3 records"),
        ]
    ],
    # Claude Code: Read, Edit, pytest; one failure fixed per round.
    "N12 Claude Code: Read/Edit/pytest, fixing failures one by one": [
        s
        for i in range(8)
        for s in [
            ("Read", {"file_path": f"/work/app/src/mod{i}.py"}, f"<mod{i} source>"),
            ("Edit", {"file_path": f"/work/app/src/mod{i}.py", "old_string": "return None", "new_string": f"return value_{i}"}, "The file has been updated."),
            ("Bash", {"command": "pytest -q", "description": "Run tests"}, pytest_out(7 - i, 30 + i, 1.1 + i * 0.07)),
        ]
    ],
    # Computer use: an action, then a screenshot to see what happened; every screenshot differs.
    "N13 computer use: act, then screenshot, 12 times": [
        s
        for i in range(12)
        for s in [
            ("computer", {"action": "left_click", "coordinate": [200 + 37 * i, 310 + 11 * i]}, "clicked"),
            ("computer", {"action": "screenshot"}, f"<png {i:04d} {'abcdefghijkl'[i]}...>"),
        ]
    ],
    # Data pipeline: profile tables, submit a query, poll it while progress climbs.
    "N14 data pipeline: profile 6 tables, then poll a query with progress": (
        [
            s
            for t in ["orders", "customers", "line_items", "payments", "refunds", "shipments"]
            for s in [
                ("describe_table", {"table": f"analytics.{t}"}, f"{t}: 12 columns"),
                ("run_sql", {"sql": f"SELECT COUNT(*) FROM analytics.{t}"}, f"{len(t) * 1000} rows"),
            ]
        ]
        + [("submit_query", {"sql": "SELECT * FROM analytics.orders JOIN analytics.payments USING (order_id)"}, {"query_id": "q_81"})]
        + [("get_query_status", {"query_id": "q_81"}, {"state": "RUNNING", "progress": p}) for p in (5, 18, 33, 52, 71, 90)]
        + [("get_query_status", {"query_id": "q_81"}, {"state": "DONE", "progress": 100})]
    ),
    # Long research run: 24 searches (some differ only by a year) and 12 page fetches.
    "N15 research run: 24 searches + 12 fetches": [
        s
        for i, q in enumerate(SEARCHES)
        for s in [
            ("web_search", {"query": q, "num_results": 10}, f"10 results for {q!r}: ..."),
            *([("fetch_url", {"url": f"https://example.org/source/{i}"}, f"<article {i} text ...>")] if i % 2 == 0 else []),
        ]
    ],
    # Polling CI from a shell without a wait tool (Claude Code has none; the sleep is in the command).
    "N16 poll CI from the shell: `sleep 30 && gh run view`, in_progress x6, then success": [
        (
            "Bash",
            {"command": "sleep 30 && gh run view 9921 --json status,conclusion", "description": "Check CI"},
            '{"conclusion":"","status":"in_progress"}' if k < 6 else '{"conclusion":"success","status":"completed"}',
        )
        for k in range(7)
    ],
    # A long job whose status includes elapsed time (what README Limits advises), polled 14 times.
    "N17 poll a fine-tuning job whose status includes elapsed time, 14 polls": [
        ("get_job", {"job_id": "ft-abc123"}, {"status": "running" if k < 13 else "succeeded", "elapsed_s": 6 * k}) for k in range(14)
    ],
    # Data pipeline reading a queue through a stateful, argument-less tool.
    "N18 data pipeline: fetch_next_batch() 12 times, every batch different": [
        ("fetch_next_batch", {}, [{"id": f"evt_{k}_{j}", "type": ["click", "view", "buy"][(k + j) % 3]} for j in range(3)])
        for k in range(12)
    ],
    # browser-use style scraping: extract the page, click the Next button (same index), 11 pages.
    "N19 browser agent scrapes 11 result pages": [
        s
        for p in range(1, 12)
        for s in [
            ("extract_content", {"goal": "list job titles and companies"}, f"page {p}: 25 jobs, first: {JOBS[p - 1]} at ..."),
            ("click_element_by_index", {"index": 42}, "Clicked button with index 42: Next"),
        ]
    ],
    # Support agent working through 6 customers.
    "N20 support agent: customer, orders, email for 6 customers": [
        s
        for c in ["cus_Aa", "cus_Bb", "cus_Cc", "cus_Dd", "cus_Ee", "cus_Ff"]
        for s in [
            ("lookup_customer", {"email": f"{c[4:].lower()}@example.com"}, {"id": c}),
            ("list_orders", {"customer_id": c, "status": "delivered"}, f"3 orders for {c}"),
            ("send_email", {"to": f"{c[4:].lower()}@example.com", "template": "refund_update"}, f"sent <{c}@mail>"),
        ]
    ],
}

# Findings (see review3): stopped at the defaults.
CAP_FALSE_POSITIVES = {  # H1: max_exact_repeats ignores results and progress
    "N11 SWE-agent: edit, then `python reproduce.py`, 11 rounds": 20,
    "N13 computer use: act, then screenshot, 12 times": 20,
    "N17 poll a fine-tuning job whose status includes elapsed time, 14 polls": 10,
    "N18 data pipeline: fetch_next_batch() 12 times, every batch different": 10,
    "N19 browser agent scrapes 11 result pages": 19,
}
POLL_FALSE_POSITIVES = {  # M1: documented, but the workaround doesn't fit a shell poll
    "N16 poll CI from the shell: `sleep 30 && gh run view`, in_progress x6, then success": 6,
}
OK3 = [n for n in NORMAL3 if n not in CAP_FALSE_POSITIVES and n not in POLL_FALSE_POSITIVES]


@pytest.mark.parametrize("name", OK3, ids=lambda n: n.split()[0])
def test_new_normal_trace_is_not_stopped(name):
    assert run_trace(NORMAL3[name]) is None


@pytest.mark.parametrize("name", list(CAP_FALSE_POSITIVES), ids=lambda n: n.split()[0])
def test_exact_repeat_cap_stops_normal_run_where_it_is_today(name):
    # Pins down where H1 fires today, so a fix shows up as a change here too.
    assert run_trace(NORMAL3[name]) == CAP_FALSE_POSITIVES[name]
    assert run_trace(NORMAL3[name], max_exact_repeats=None) is None  # the cap alone does it


@pytest.mark.xfail(strict=True, reason="review3 H1: max_exact_repeats stops runs whose results keep changing")
@pytest.mark.parametrize("name", list(CAP_FALSE_POSITIVES), ids=lambda n: n.split()[0])
def test_fp_exact_repeat_cap_stops_a_normal_run(name):
    assert run_trace(NORMAL3[name]) is None


@pytest.mark.xfail(strict=True, reason="review3 M1: a shell poll (sleep inside Bash) with the same answer 6 times is stopped")
@pytest.mark.parametrize("name", list(POLL_FALSE_POSITIVES), ids=lambda n: n.split()[0])
def test_fp_shell_poll_is_stopped(name):
    assert run_trace(NORMAL3[name]) is None


@pytest.mark.xfail(strict=True, reason="review3 H1: README says 'return something that changes, such as elapsed time'; the cap still stops it")
def test_fp_readme_advice_for_long_polls_does_not_work():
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


def _l7(rounds=15):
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
            ("Bash", {"command": "pytest -q tests/test_cart.py", "description": "Run cart tests"}, pytest_out(1, 11, 0.41 + 0.013 * i)),
        ]
    ]


def _l9(rounds=8):
    qs = ["redis connection refused docker", "Redis connection refused Docker", "redis connection refused docker?"]
    return [("search", {"query": q}, {"results": [], "request_id": f"req_{i:06d}"}) for i, q in enumerate(qs * rounds)]


LOOPS3 = {
    "L6 alternates two calls with the same answers": [
        s
        for _ in range(12)
        for s in [
            ("read_file", {"path": "deploy/values.yaml"}, "image: api:1.4.2\nreplicas: 2"),
            ("grep", {"pattern": "REDIS_URL", "path": "deploy"}, "no matches"),
        ]
    ],
    "L7 Read/Edit/pytest cycle that never lands; pytest prints a new duration": _l7(),
    "L8 alternates two calls, both results timestamped": [
        s
        for i in range(12)
        for s in [
            ("get_logs", {"service": "api", "lines": 20}, f"[2026-12-01T10:{i:02d}:07Z] ERROR redis: connection refused"),
            ("restart_service", {"service": "api"}, f"api restarted at 2026-12-01T10:{i:02d}:31Z"),
        ]
    ],
    "L9 rephrased search (case/punctuation); results carry a request id": _l9(),
    "L10 timestamped note each turn, then the same failing fetch and parse": [
        s
        for i in range(15)
        for s in [
            ("write_note", {"text": f"[10:{i:02d}] retrying export download"}, "saved"),
            ("http_get", {"url": "https://api.example.com/v1/export/latest"}, "403 Forbidden"),
            ("parse_csv", {"path": "/tmp/export.csv"}, "error: file is empty"),
        ]
    ],
}
CAUGHT3 = {"L6 alternates two calls with the same answers": 12, "L8 alternates two calls, both results timestamped": 19}


@pytest.mark.parametrize("name", list(CAUGHT3), ids=lambda n: n.split()[0])
def test_new_loop_is_caught(name):
    assert run_trace(LOOPS3[name]) == CAUGHT3[name]


@pytest.mark.xfail(strict=True, reason="review3 H2: a 3-call loop with a timestamped/request-id result is never caught")
@pytest.mark.parametrize("name", ["L7 Read/Edit/pytest cycle that never lands; pytest prints a new duration", "L9 rephrased search (case/punctuation); results carry a request id"], ids=["L7", "L9"])
def test_bug_loop_with_changing_results_is_never_caught(name):
    assert run_trace(LOOPS3[name]) is not None


@pytest.mark.xfail(strict=True, reason="README Limits: a fresh call each turn (timestamped note) hides a loop")
def test_documented_loop_with_a_fresh_call_each_turn_is_caught():
    assert run_trace(LOOPS3["L10 timestamped note each turn, then the same failing fetch and parse"]) is not None


def test_h2_is_really_never_and_not_just_late():
    # 300 calls: still not caught, at the defaults, with no_progress_steps, or
    # with a lower threshold. Only a tiny exact-repeat cap catches it.
    for tr in (_l7(100), _l9(100)):
        assert run_trace(tr) is None
        assert run_trace(tr, no_progress_steps=6) is None
        assert run_trace(tr, loop_threshold=3) is None
        assert run_trace(tr, max_exact_repeats=7) is not None  # ceil(19/3) + 1 = 7 fits in a 20-step window
        assert run_trace(tr, max_exact_repeats=8) is None


def test_h2_the_timestamp_is_what_hides_the_loop():
    # Same L7 cycle, pytest output without the duration: caught at call 18.
    no_time = [(t, a, "1 failed, 11 passed" if t == "Bash" else r) for t, a, r in _l7()]
    assert run_trace(no_time) == 18


def test_h2_exact_repeat_cap_cannot_fire_for_a_cycle_of_three():
    # The cap counts exact repeats inside a 20-step window: a 3-call cycle
    # never has more than 7 copies of one call in it.
    cycle = [s for i in range(200) for s in [("a", {}, f"t{i}"), ("b", {}, f"t{i}"), ("c", {}, f"t{i}")]]
    assert run_trace(cycle) is None
    two = [s for i in range(200) for s in [("a", {}, f"t{i}"), ("b", {}, f"t{i}")]]
    assert run_trace(two) == 19


# --------------------------------------------------------------------------
# Settings and CLI vs README
# --------------------------------------------------------------------------


@pytest.mark.xfail(strict=True, reason="review3 L1: max_exact_repeats > loop_window turns the cap off silently")
def test_bug_cap_larger_than_window_is_rejected_or_works():
    try:
        b = Breaker(loop_window=8, loop_threshold=4)
    except ValueError:
        return
    email = [("send_email", {"to": "ops@example.com", "body": "x"}, f"sent <{i}@mail>") for i in range(60)]
    assert run_trace(email, loop_window=8, loop_threshold=4) is not None, b


@pytest.mark.xfail(strict=True, reason="review3 M2: README says every limit is a replay flag; --max-exact-repeats / --wait-tool are missing")
def test_bug_replay_has_flags_for_every_setting():
    r = subprocess.run([sys.executable, "-m", "loop_breaker", "replay", "--help"], capture_output=True, text=True, timeout=60)
    assert "--max-exact-repeats" in r.stdout and "--wait-tool" in r.stdout


@pytest.mark.xfail(strict=True, reason="review3 L2: wait_tools names are matched case-sensitively; only the tool name is lowercased")
def test_bug_custom_wait_tool_name_matches_any_case():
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
    cb = LoopBreakerCallback(Breaker(max_steps=12))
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

    cb = LoopBreakerCallback(Breaker(max_steps=12))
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
    hooks = LoopBreakerHooks(Breaker(max_steps=12))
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
    with guard(Breaker(max_steps=12)) as hooks:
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
    with guard(Breaker(max_steps=12)):
        with pytest.raises(Exception) as ei:
            asyncio.run(_crew().akickoff_for_each(inputs=[{"x": t} for t in ["a3", "loop", "b3", "c3"]]))
    assert isinstance(find_trip(ei.value), LoopDetected)
    assert CREW_RUNS.count("shared") == 6  # the 3 normal inputs ran in full
