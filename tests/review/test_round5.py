"""Independent review, round 5 (commit 5a9503d).

New traces (N31-N35 normal, L17-L22 loops) that are not in earlier rounds,
checks of the round-4 fixes (cycle rule masks only times in arguments, a
broken loop can warn again, CrewAI records the raw tool result, cycles at any
loop_window), and the same traces run through every framework adapter with
stub models.

Tests marked xfail(strict=True) are open findings in
loop-breaker.review5.md: when one is fixed its xfail turns into an XPASS
failure, so drop the marker then (or, where a finding is closed by documenting
it, turn the test into one that pins the documented behaviour). Tests named
*_where_it_is_today pin a finding's current behaviour so a change shows up.

Core tests run in any venv; framework tests skip unless that framework is
installed, so run this file in each framework's venv too.
"""

from __future__ import annotations

import json
import random
import uuid

import pytest

from loop_breaker import Breaker
from test_round4 import (  # same directory; the round-4 stub-model harness
    _core_first,
    _crew,
    _lg,
    _oai,
    _pai,
    _text,
    needs_agents,
    needs_crewai,
    needs_langgraph,
    needs_pydantic_ai,
    stop_at,
    warned_at,
)

# --------------------------------------------------------------------------
# Traces: (tool, args, result) in call order
# --------------------------------------------------------------------------


def _isbn10(stem9):
    s = sum((10 - i) * int(d) for i, d in enumerate(stem9)) % 11
    c = (11 - s) % 11
    return stem9 + ("X" if c == 10 else str(c))


_rng = random.Random(55)

# ---------------- normal ----------------
def n31_calendar():
    # Recruiting coordinator agent books 5 interview slots on one day for the same loop.
    out = []
    for h in (9, 10, 11, 14, 15):
        start = f"2026-12-08T{h:02d}:00:00-05:00"; end = f"2026-12-08T{h:02d}:45:00-05:00"
        out.append(("calendar_freebusy", {"calendar": "interviews@acme.io", "timeMin": start, "timeMax": end}, {"busy": []}))
        out.append(("calendar_create_event", {"calendar": "interviews@acme.io", "summary": "Onsite: Platform Eng (panel)", "start": start, "end": end,
                                              "attendees": ["panel-platform@acme.io"]},
                    {"status": "confirmed", "id": "".join(_rng.choice("abcdefghijklmnopqrstuv0123456789") for _ in range(26)), "htmlLink": "https://www.google.com/calendar/event?eid=..."}))
    return out

def n32_slack():
    # Support triage bot: acknowledge 8 bug reports in #help with a reaction and a thread reply.
    out = []
    base = 1764755000
    for i in range(8):
        ts = f"{base + 731 * i}.{_rng.randint(100000, 999999)}"
        out.append(("slack_add_reaction", {"channel": "C04HELP9K2", "timestamp": ts, "name": "eyes"}, {"ok": True}))
        out.append(("slack_reply", {"channel": "C04HELP9K2", "thread_ts": ts, "text": "Thanks, we've logged this and someone from the platform team will pick it up today."}, {"ok": True}))
    return out

def n33_books():
    # Reading-list agent: add 9 tech books (ISBN-10 / Amazon book ASINs) to a shelf, then tag each.
    stems = ["149195035", "144937332", "161729585", "149204034", "148424208", "178712142", "149207800", "161729223", "109810823"]
    out = []
    for st in stems:
        isbn = _isbn10(st)
        out.append(("shelf_add", {"shelf": "to-read", "isbn": isbn}, "added"))
        out.append(("shelf_tag", {"isbn": isbn, "tags": ["engineering", "q1-2027"]}, "ok"))
    return out

def n34_sqs():
    # Queue worker: SQS long-poll (WaitTimeSeconds=20) for 120 polls; messages arrive in bursts.
    out = []
    q = "https://sqs.eu-west-2.amazonaws.com/123456789012/invoice-events"
    arrivals = {3, 4, 15, 31, 32, 33, 47, 60, 74, 75, 88, 101, 112}
    k = 0
    for i in range(1, 121):
        args = {"QueueUrl": q, "WaitTimeSeconds": 20, "MaxNumberOfMessages": 10}
        if i in arrivals:
            k += 1
            mid = str(uuid.UUID(int=_rng.getrandbits(128)))
            body = {"type": "invoice.paid", "invoice": f"INV-{20410 + k}", "amount": 120 + 7 * k}
            out.append(("sqs_receive_message", args, {"Messages": [{"MessageId": mid, "ReceiptHandle": f"AQEB{_rng.getrandbits(64):x}", "Body": json.dumps(body)}]}))
            out.append(("post_ledger_entry", {"invoice": body["invoice"], "amount": body["amount"]}, {"ok": True, "entry": 9000 + k}))
            out.append(("sqs_delete_message", {"QueueUrl": q, "ReceiptHandle": "AQEB..."}, {"ok": True}))
        else:
            out.append(("sqs_receive_message", args, {"Messages": []}))
    return out

def n35_airflow():
    # Backfill a daily DAG for 10 days through the Airflow REST API (logical dates are datetimes).
    out = []
    for d in range(1, 11):
        ld = f"2026-11-{d:02d}T00:00:00+00:00"
        rid = f"backfill__{ld}"
        out.append(("airflow_trigger_dag_run", {"dag_id": "orders_daily", "dag_run_id": rid, "logical_date": ld}, {"state": "queued", "dag_run_id": rid}))
        out.append(("airflow_get_dag_run", {"dag_id": "orders_daily", "dag_run_id": rid}, {"state": "success", "dag_run_id": rid}))
    return out

# ---------------- loops ----------------
def l17_gmail_drafts(rounds=12):
    # Makes a new draft each try and sends it; the To header is wrong every time.
    out = []
    for i in range(rounds):
        did = "r-" + str(_rng.randint(10**18, 10**19 - 1))
        out.append(("gmail_create_draft", {"to": "Priya Shah <priya.shah@northwind>", "subject": "Q4 invoice", "body": "Hi Priya, invoice attached."},
                    {"id": did, "message": {"id": "%016x" % _rng.getrandbits(64), "threadId": "%016x" % _rng.getrandbits(64)}}))
        out.append(("gmail_send_draft", {"id": did}, "Error 400: Invalid To header"))
    return out

def l18_sandbox(rounds=12):
    # Code-interpreter agent: thinks the sandbox is broken, so it makes a new one each try.
    out = []
    code = "import pandas as pd\ndf = pd.read_csv('sales.csv')\nprint(df.groupby('region').revenue.sum())"
    for i in range(rounds):
        sid = str(uuid.UUID(int=_rng.getrandbits(128)))
        out.append(("create_sandbox", {"template": "python-3.12"}, f"Sandbox {sid} is ready"))
        out.append(("run_code", {"sandbox_id": sid, "code": code},
                    "Traceback (most recent call last):\n  File \"<stdin>\", line 1, in <module>\nModuleNotFoundError: No module named 'pandas'"))
    return out

def l19_stripe(rounds=12):
    # Retries a declined charge with a fresh idempotency key each time (as Stripe advises), then re-reads the customer.
    out = []
    for i in range(rounds):
        out.append(("stripe_create_payment_intent", {"amount": 4999, "currency": "gbp", "customer": "cus_QxR4fT2pLm9", "payment_method": "pm_1QaZ8bLkd9",
                                                     "confirm": True, "idempotency_key": str(uuid.UUID(int=_rng.getrandbits(128)))},
                    f"card_declined: insufficient_funds (request req_{_rng.getrandbits(48):012x})"))
        out.append(("stripe_retrieve_customer", {"customer": "cus_QxR4fT2pLm9"}, {"id": "cus_QxR4fT2pLm9", "email": "ops@brightline.example", "default_payment_method": "pm_1QaZ8bLkd9"}))
    return out

def _big_pytest(secs, seed=None):
    lines = [f"tests/test_mod{n:03d}.py::test_case_{m} PASSED" for n in range(80) for m in range(4)]
    tb = "\n".join([
        "_________________________ test_total_with_discount _________________________",
        "    def test_total_with_discount():",
        "        cart = Cart([Item('book', 20.0), Item('pen', 5.0)])",
        "        cart.apply('SAVE10')",
        ">       assert cart.total() == 22.5",
        "E       assert 25.0 == 22.5",
        "tests/test_cart.py:41: AssertionError",
    ])
    return ("============================= test session starts ==============================\n"
            "platform linux -- Python 3.12.7, pytest-8.3.4, pluggy-1.5.0\nrootdir: /work/shop\ncollected 161 items\n\n"
            + "\n".join(lines) + "\ntests/test_cart.py::test_total_with_discount FAILED\n\n=================================== FAILURES ===================================\n"
            + tb + "\n=========================== short test summary info ============================\n"
            "FAILED tests/test_cart.py::test_total_with_discount - assert 25.0 == 22.5\n"
            f"======================== 1 failed, 160 passed in {secs:.2f}s ========================")

def l20_long_pytest(rounds=12):
    # Claude Code: Read / Edit (doesn't apply) / pytest -v, full output (~9 KB) with a new duration each run.
    out = []
    for i in range(rounds):
        out.append(("Read", {"file_path": "/work/shop/src/cart.py"}, "     1\tclass Cart:\n     2\t    def total(self):\n     3\t        return sum(i.price for i in self.items)\n"))
        out.append(("Edit", {"file_path": "/work/shop/src/cart.py", "old_string": "return sum(i.price for i in self.items) * self.discount", "new_string": "return sum(i.price for i in self.items) * (1 - self.discount)"},
                    "<tool_use_error>String to replace not found in file.</tool_use_error>"))
        out.append(("Bash", {"command": "pytest -v", "description": "Run the test suite"}, _big_pytest(3.1 + 0.07 * ((i * 7) % 11))))
    return out

def l21_same_cycle_twice():
    # Edit fails / npm test fails, 4 rounds; agent resets the file and makes one real change; then the exact same cycle again for 8 rounds.
    edit = ("Edit", {"file_path": "/work/api/src/rate.ts", "old_string": "const limit = 100", "new_string": "const limit = 1000"}, "<tool_use_error>String to replace not found in file.</tool_use_error>")
    test = ("Bash", {"command": "npm test -- rate"}, "FAIL src/rate.test.ts\n  ● limiter › allows burst of 500\n    Expected: 500\n    Received: 100\nTests: 1 failed, 11 passed")
    reset = [("Bash", {"command": "git checkout -- src/rate.ts"}, ""),
             ("Read", {"file_path": "/work/api/src/rate.ts"}, "1\texport const LIMIT = 100;\n2\texport function allow(n: number) { return Math.min(n, LIMIT); }"),
             ("Edit", {"file_path": "/work/api/src/rate.ts", "old_string": "export const LIMIT = 100;", "new_string": "export const LIMIT = 500;"}, "The file /work/api/src/rate.ts has been updated."),
             ("Bash", {"command": "npm test -- rate"}, "FAIL src/rate.test.ts\n  ● limiter › rejects above 1000\n    Expected: 1000\n    Received: 500\nTests: 1 failed, 11 passed"),
             ("Bash", {"command": "git checkout -- src/rate.ts"}, "")]
    return [edit, test] * 4 + reset + [edit, test] * 8

def l22_airflow_retrigger(rounds=8):
    # Re-triggers the same failed DAG run again and again; run ids carry the trigger time.
    out = []
    for i in range(rounds):
        t = f"2026-12-03T10:{12 + 3 * i:02d}:{(17 * i) % 60:02d}.{_rng.randint(100000, 999999)}+00:00"
        rid = f"manual__{t}"
        out.append(("airflow_trigger_dag_run", {"dag_id": "orders_daily", "dag_run_id": rid}, {"state": "queued", "dag_run_id": rid}))
        out.append(("airflow_get_dag_run", {"dag_id": "orders_daily", "dag_run_id": rid}, {"state": "failed", "dag_run_id": rid}))
        out.append(("airflow_get_task_logs", {"dag_id": "orders_daily", "dag_run_id": rid, "task_id": "load_orders", "try_number": 1},
                    f"[{t[:19]}] ERROR - psycopg2.OperationalError: connection to server at \"warehouse\" (10.0.4.12), port 5432 failed: FATAL: password authentication failed for user \"etl\""))
    return out

NORMAL5 = {
    "N31 recruiting agent books 5 panel slots on one day (free/busy, then create)": n31_calendar(),
    "N32 Slack triage bot: react + thread reply to 8 reports keyed by message ts": n32_slack(),
    "N33 reading list: add + tag 9 books by ISBN-10": n33_books(),
    "N34 SQS worker: 120 long polls (WaitTimeSeconds=20), messages in bursts": n34_sqs(),
    "N35 backfill a daily Airflow DAG for 10 days via the REST API": n35_airflow(),
}
LOOPS5 = {
    "L17 new Gmail draft + send each try; To header always invalid": l17_gmail_drafts(),
    "L18 new code sandbox each try; pandas missing every time": l18_sandbox(),
    "L19 declined charge retried with a fresh idempotency key; customer re-read": l19_stripe(),
    "L20 Read/Edit/pytest -v cycle with ~9 KB output and a new duration": l20_long_pytest(),
    "L21 the same Edit/npm test cycle, a reset and real change, then the same cycle again": l21_same_cycle_twice(),
    "L22 re-triggers a failing Airflow DAG; run ids carry the trigger time": l22_airflow_retrigger(),
}


def k8s_job_poll():
    # Claude Code polls an indexed Kubernetes Job from the shell. The YAML embeds a ~7 KB script in
    # the spec; status.succeeded (one digit) is near the end and moves every 2nd poll.
    script = "\n".join(f"        psql \"$DSN\" -c \"INSERT INTO daily_rollup SELECT * FROM rollup_src WHERE shard = {i} AND day = '$DAY';\"" for i in range(80))
    def yaml(done):
        return (
            "apiVersion: batch/v1\nkind: Job\nmetadata:\n  name: backfill-rollup\n  namespace: data\nspec:\n  completionMode: Indexed\n"
            "  completions: 8\n  parallelism: 2\n  template:\n    spec:\n      containers:\n      - name: worker\n        image: ghcr.io/acme/etl:2026.12.1\n"
            "        command: [\"/bin/sh\", \"-c\"]\n        args:\n        - |\n" + script + "\n      restartPolicy: Never\n"
            f"status:\n  active: 2\n  ready: 2\n  startTime: \"2026-12-03T09:58:11Z\"\n  succeeded: {done}\n  terminating: 0\n  uncountedTerminatedPods: {{}}\n")
    return [("Bash", {"command": "sleep 30 && kubectl get job backfill-rollup -n data -o yaml", "description": "Check the backfill job"}, yaml(i // 2)) for i in range(14)]


ALL5 = {**NORMAL5, **LOOPS5}
N31, N32, N33, N34, N35 = NORMAL5
L17, L18, L19, L20, L21, L22 = LOOPS5
FRESH_ID_LOOPS = [L17, L18, L19]  # M1


# --------------------------------------------------------------------------
# Core: traces at the defaults
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", [N31, N32], ids=lambda n: n.split()[0])
def test_normal_trace_gets_no_warning(name):
    assert warned_at(NORMAL5[name]) == []
    assert stop_at(NORMAL5[name]) is None


@pytest.mark.parametrize(
    "name, expected",
    [(L20, [9]), (L21, [6, 19]), (L22, [9])],
    ids=["L20", "L21", "L22"],
)
def test_loop_is_flagged(name, expected):
    # L20: ~14 KB pytest output; L21: the same cycle again after a real change
    # warns again (review4 M2); L22: times in run ids are masked (review4 M1)
    assert warned_at(LOOPS5[name]) == expected
    assert stop_at(LOOPS5[name]) == expected[0]


@pytest.mark.xfail(strict=True, reason="review5 M1: a loop whose arguments carry a fresh id each round (new draft, sandbox, idempotency key) is never caught since the cycle rule stopped masking ids")
@pytest.mark.parametrize("name", FRESH_ID_LOOPS, ids=lambda n: n.split()[0])
def test_m1_loop_with_a_fresh_id_in_its_args_is_caught(name):
    assert stop_at(LOOPS5[name]) is not None


@pytest.mark.parametrize("name", FRESH_ID_LOOPS, ids=lambda n: n.split()[0])
def test_m1_loop_with_a_fresh_id_in_its_args_where_it_is_today(name):
    # round 4 (ccd83bc) caught all three at call 6 (cycle). Now nothing fires,
    # even over 300 calls: the call carrying the new id is "new" every round,
    # which also resets the exact-repeat cap on the identical call next to it.
    long_run = {L17: l17_gmail_drafts, L18: l18_sandbox, L19: l19_stripe}[name](rounds=150)
    assert warned_at(LOOPS5[name]) == []
    assert warned_at(long_run) == []


@pytest.mark.xfail(strict=True, reason="review5 Low 1: _UNIX in mask_times treats 10-digit ids starting with 1 (ISBN-10s, book ASINs) as times, so a per-item batch is a 'cycle'")
def test_low_batch_keyed_by_10_digit_ids_is_not_a_cycle():
    assert warned_at(NORMAL5[N33]) == []


def test_low_batch_keyed_by_10_digit_ids_where_it_is_today():
    assert warned_at(NORMAL5[N33]) == [12]


def test_documented_daily_airflow_backfill_is_flagged():
    # Limits: "a batch keyed only by a time ... is flagged at the 6th call".
    # Airflow's daily logical dates are midnight datetimes, so this is that case.
    assert warned_at(NORMAL5[N35]) == [6]


def test_low_long_poll_consumer_warns_once_per_idle_gap_today():
    # Low 2: the first warning is the documented poll-without-a-wait case
    # (SQS long polling waits server-side). Since review4 M2 the same call
    # warns again after every burst of messages: 9 warnings in 146 calls.
    assert warned_at(NORMAL5[N34]) == [14, 27, 51, 67, 82, 101, 116, 131, 144]


@pytest.mark.xfail(strict=True, reason="review5 Low 3: an answer over 8,192 chars is compared by its first 4,096 chars and length only (the hash in the capped string is masked as a hex id)")
def test_low_long_answer_that_moves_is_news():
    assert warned_at(k8s_job_poll()) == []


def test_low_long_answer_that_moves_where_it_is_today():
    tr = k8s_job_poll()
    assert len(tr[0][2]) > 8192
    assert warned_at(tr) == [10]
    # the same polls with only the status block as the answer: no warning
    assert warned_at([(t, a, r.split("status:")[1]) for t, a, r in tr]) == []


def test_low_unix_timestamp_in_cycle_args_is_masked():
    # README: times in the arguments, "unix timestamps" included, are masked
    # for the cycle rule. No builder test covers the unix case (mutation #9).
    tr = []
    for i in range(6):
        tr += [
            ("log_attempt", {"job": "export", "at": 1764755000 + 47 * i}, "logged"),
            ("run_export", {"job": "export"}, "error: quota exceeded"),
        ]
    assert warned_at(tr) == [6]


def test_warnings_never_outnumber_the_new_things_that_happened():
    # Property check for review4 M2's re-arming: every warning after the
    # first needs something new (a call or an answer not seen before) since
    # the previous one, at any loop_window, with waits and exclusions mixed in.
    rng = random.Random(505)
    for _ in range(300):
        kw = {}
        if rng.random() < 0.3:
            kw["loop_window"] = rng.randint(10, 40)
        if rng.random() < 0.2:
            kw["exclude_tools"] = ["x"]
        nt, na, nr = rng.randint(1, 5), rng.randint(1, 3), rng.randint(1, 4)
        warn, stop = Breaker(**kw), Breaker(on_loop="stop", **kw)
        stopped_at = None
        n = rng.randint(20, 200)
        for i in range(n):
            tool = "sleep" if rng.random() < 0.1 else rng.choice("abcdx"[:nt])
            args = {"q": rng.randint(0, na)}
            res = None if rng.random() < 0.05 else f"r{rng.randint(0, nr)}"
            s = warn.step(tool, args)
            if res is not None:
                warn.record_result(res, s)
            if stopped_at is None:
                try:
                    s2 = stop.step(tool, args)
                    if res is not None:
                        stop.record_result(res, s2)
                except Exception:
                    stopped_at = i + 1
        warn.step("end", {})  # finalise the last step
        news = sum(1 for s in warn._history if s.made_progress() and not s._wait and not s._excluded)
        idx = [w.step.index for w in warn.warnings]
        assert len(idx) <= 1 + news
        assert (idx[:1] or [None])[0] in (stopped_at, n + 1)


@pytest.mark.parametrize("window", [3, 4, 8, 9, 12, 13, 50, 5000])
def test_cycles_work_at_any_loop_window(window):
    # with the repeat rules off, the smallest allowed window is cycle_repeats
    kw = dict(loop_window=window, loop_threshold=None, max_exact_repeats=None)
    for name, first in ((L20, 9), (L21, 6), (L22, 9)):
        assert warned_at(LOOPS5[name], **kw)[:1] == [first], (name, window)


# --------------------------------------------------------------------------
# Every adapter, stub models (tested pins), warn mode
# --------------------------------------------------------------------------

FW5 = [N31, N33, N35, L17, L19, L20, L21, L22]


@needs_langgraph
@pytest.mark.parametrize("name", FW5, ids=lambda n: n.split()[0])
def test_langgraph_matches_core(name):
    assert _lg(ALL5[name]) == _core_first(ALL5[name])


@needs_agents
@pytest.mark.parametrize("name", FW5, ids=lambda n: n.split()[0])
def test_openai_agents_matches_core(name):
    assert _oai(ALL5[name]) == _core_first(ALL5[name])


@needs_pydantic_ai
@pytest.mark.parametrize("name", FW5, ids=lambda n: n.split()[0])
def test_pydantic_ai_matches_core(name):
    assert _pai(ALL5[name]) == _core_first(ALL5[name])


@needs_crewai
@pytest.mark.parametrize("name", FW5, ids=lambda n: n.split()[0])
def test_crewai_react_matches_core(name):
    # raw_tool_result (review4 M3): 3-call cycles and ~14 KB outputs line up too
    assert _crew(ALL5[name])[0] == _core_first(ALL5[name])


@needs_crewai
def test_crewai_react_second_stall_of_the_same_cycle_warns_again():
    seen = []
    _crew(LOOPS5[L21], on_warning=lambda w: seen.append(w.step.index))
    assert seen == [6, 19]


@needs_crewai
@pytest.mark.parametrize("name", [N33, N35, L19, L20, L21, L22], ids=lambda n: n.split()[0])
def test_crewai_native_matches_core(name):
    import os

    for k in ("CREWAI_DISABLE_TELEMETRY", "CREWAI_DISABLE_TRACKING", "OTEL_SDK_DISABLED"):
        os.environ[k] = "true"
    os.environ["CREWAI_TRACING_ENABLED"] = "false"
    from crewai import Agent, Crew, Task
    from crewai.llms.base_llm import BaseLLM
    from crewai.tools import BaseTool
    from pydantic import BaseModel, ConfigDict

    from loop_breaker.crewai import guard

    tr = ALL5[name]

    class AnyArgs(BaseModel):
        model_config = ConfigDict(extra="allow")

    pos = {"n": 0}

    def make(tool_name):
        class T(BaseTool):
            args_schema: type = AnyArgs

            def _run(self, **kw):
                r = tr[pos["n"]][2]
                pos["n"] += 1
                return _text(r)

        return T(name=tool_name, description="t")

    class NativeLLM(BaseLLM):
        n: int = 0

        def call(self, messages, tools=None, callbacks=None, available_functions=None, from_task=None, from_agent=None, response_model=None, **kw):
            self._track_token_usage_internal({"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11})
            self.n += 1
            if self.n <= len(tr) and tools:
                t, a, _ = tr[self.n - 1]
                return [{"id": f"call_{self.n}", "type": "function", "function": {"name": t, "arguments": json.dumps(a)}}]
            return "done"

        def supports_function_calling(self):
            return True

    seen = []
    ag = Agent(role="r", goal="g", backstory="b", llm=NativeLLM(model="scripted"), tools=[make(n) for n in sorted({t for t, _, _ in tr})], max_iter=len(tr) + 5, verbose=False, cache=False)
    with guard(Breaker(max_steps=len(tr) + 10, on_warning=lambda w: seen.append(w.step.index))):
        Crew(agents=[ag], tasks=[Task(description="go", expected_output="e", agent=ag)]).kickoff()
    assert pos["n"] == len(tr)
    assert seen == warned_at([(t, a, _text(r)) for t, a, r in tr])
