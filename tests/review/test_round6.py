"""Independent review, round 6 (commit b08bf4a).

Ten new traces (N41-N45 normal, L41-L45 loops) that are not in earlier
rounds, with per-item batches and fresh-id retries; checks of the round-5
fixes (anchored id-masked cycles, unix times only in a time-like context,
3 warnings per loop, long answers hashed in full); a matrix of per-item batch
shapes for the documented "same call before each item" limit; and the new
traces through every framework adapter with stub models.

Tests marked xfail(strict=True) are open findings in loop-breaker.review6.md:
when one is fixed its xfail turns into an XPASS failure, so drop the marker
then (or, where a finding is closed by documenting it, turn the test into one
that pins the documented behaviour). Tests named *_where_it_is_today pin a
finding's current behaviour so a change shows up.

Core tests run in any venv; framework tests skip unless that framework is
installed, so run this file in each framework's venv too.
"""

from __future__ import annotations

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

_rng = random.Random(606)


def _uuid():
    return str(uuid.UUID(int=_rng.getrandbits(128), version=4))


def _hex16():
    return "18c%013x" % _rng.getrandbits(52)


# --------------------------------------------------------------------------
# Normal traces
# --------------------------------------------------------------------------


def n41_linear_triage(n=8):
    # Triage agent closes 8 stale issues. Before each move it re-reads the
    # team's workflow states to find the "Canceled" state id (a habit of
    # per-item tool procedures), then moves the issue. Linear ids are UUIDs and
    # the MCP tool answers {"success": true}. This is the README's documented
    # limit: the same call before each item, items differ only by an id.
    ids = [_uuid() for _ in range(n)]
    canceled = _uuid()
    out = [("linear_search_issues", {"teamKey": "PLAT", "query": "stale", "state": "Backlog"},
            {"issues": [{"id": i, "identifier": f"PLAT-{400 + k}", "title": f"Old idea {k}"} for k, i in enumerate(ids)]})]
    states = {"states": [{"id": _uuid(), "name": "Backlog"}, {"id": _uuid(), "name": "Todo"}, {"id": canceled, "name": "Canceled"}]}
    for i in ids:
        out.append(("linear_list_workflow_states", {"teamKey": "PLAT"}, states))
        out.append(("linear_update_issue", {"issueId": i, "stateId": canceled}, {"success": True}))
    return out


def n42_notion_notes(n=7):
    # Meeting-notes agent: re-reads the database schema before each page it
    # creates, but every page has its own title and date.
    db = _uuid()
    schema = {"id": db, "properties": {"Name": {"type": "title"}, "Date": {"type": "date"}, "Attendees": {"type": "people"}}}
    topics = ["Pricing review", "Hiring sync", "Q1 roadmap", "Incident 2311 retro", "Design crit", "Board prep", "Vendor renewal"]
    out = []
    for k in range(n):
        out.append(("notion_retrieve_database", {"database_id": db}, schema))
        out.append(("notion_create_page", {"parent": {"database_id": db}, "properties": {"Name": topics[k], "Date": f"2026-11-{10 + k:02d}"}},
                    {"object": "page", "id": _uuid(), "url": f"https://www.notion.so/{topics[k].replace(' ', '-')}-{_rng.getrandbits(64):016x}"}))
    return out


def n43_ruff_fix():
    # Claude Code fixes lint file by file: the same `ruff check` before each
    # Edit, but its output shrinks each round.
    files = ["api/routes.py", "api/models.py", "api/auth.py", "core/cache.py", "core/db.py", "cli/main.py"]
    out = []
    for k in range(len(files)):
        left = files[k:]
        report = "\n".join(f"src/{f}:{3 + j}:1: F401 [*] `os` imported but unused" for j, f in enumerate(left))
        out.append(("Bash", {"command": "ruff check src/", "description": "Lint"}, f"{report}\nFound {len(left)} errors.\n[*] {len(left)} fixable with the `--fix` option."))
        out.append(("Edit", {"file_path": f"/work/svc/src/{files[k]}", "old_string": "import os\n", "new_string": ""}, f"The file /work/svc/src/{files[k]} has been updated."))
    out.append(("Bash", {"command": "ruff check src/", "description": "Lint"}, "All checks passed!"))
    return out


def n44_github_labels(n=9):
    # Release bot: looks up the label, then adds it to each merged PR. The
    # labels API answers the PR's full label list (the same each time); PRs
    # are keyed by number, which is not masked.
    out = []
    label = {"id": 6312977015, "name": "release:1.8", "color": "0e8a16"}
    for k in range(n):
        out.append(("github_get_label", {"owner": "acme", "repo": "web", "name": "release:1.8"}, label))
        out.append(("github_add_labels", {"owner": "acme", "repo": "web", "issue_number": 2201 + 3 * k, "labels": ["release:1.8"]}, [label]))
    return out


def n45_receipts(n=12):
    # Billing agent re-reads the receipt template, then sends it to each
    # customer (Resend-style answer: a UUID).
    out = []
    for k in range(n):
        out.append(("resend_get_template", {"template": "receipt-v3"}, {"subject": "Your receipt from Brightline", "html": "<p>Hi {{name}}, thanks for your order {{order}}.</p>"}))
        out.append(("resend_send_email", {"to": f"customer{k}@example.org", "template": "receipt-v3", "data": {"name": f"Customer {k}", "order": f"BL-{7310 + k}"}},
                    {"id": _uuid()}))
    return out


# --------------------------------------------------------------------------
# Loops
# --------------------------------------------------------------------------


def l41_browserbase(rounds=12):
    # Browser agent: the page won't load, so it starts a new browser session
    # each try (Browserbase session ids are UUIDs) and navigates again.
    out = []
    for _ in range(rounds):
        sid = _uuid()
        out.append(("browserbase_create_session", {"projectId": "proj_acme", "browserSettings": {"viewport": {"width": 1280, "height": 800}}},
                    {"id": sid, "status": "RUNNING", "region": "us-west-2"}))
        out.append(("browserbase_navigate", {"sessionId": sid, "url": "https://portal.vendor.example/invoices"},
                    "Error: net::ERR_CERT_DATE_INVALID at https://portal.vendor.example/invoices"))
    return out


def l42_lone_fresh_key(rounds=30):
    # The same declined charge retried with only a fresh idempotency key each
    # time, nothing in between (no re-read, no create).
    return [
        ("stripe_create_payment_intent",
         {"amount": 12900, "currency": "usd", "customer": "cus_R2pLm9QxT4", "payment_method": "pm_1QbY7cKkd2", "confirm": True, "idempotency_key": _uuid()},
         {"error": {"type": "card_error", "code": "card_declined", "decline_code": "do_not_honor", "message": "Your card was declined."}})
        for _ in range(rounds)
    ]


def l43_draft_attach_send(rounds=10):
    # 3-call fresh-id round: new Gmail draft, attach the invoice, send; the
    # attachment is over the size limit every time.
    out = []
    for _ in range(rounds):
        did = "r-" + str(_rng.randint(10**18, 9 * 10**18))
        out.append(("gmail_create_draft", {"to": "ap@northwind.example", "subject": "Invoice INV-2291", "body": "Hi, invoice attached."},
                    {"id": did, "message": {"id": _hex16(), "threadId": _hex16()}}))
        out.append(("gmail_add_attachment", {"draft_id": did, "path": "/data/out/INV-2291.pdf"}, {"ok": True, "size": 31457280}))
        out.append(("gmail_send_draft", {"draft_id": did}, "Error 413: Message exceeds maximum size (25 MB)"))
    return out


def l44_same_item_stuck(rounds=10):
    # Looks like N41 but it's stuck on one issue: the move is rejected
    # (archived issue), so it re-reads the states and tries again.
    iid = _uuid()
    canceled = _uuid()
    states = {"states": [{"id": canceled, "name": "Canceled"}]}
    out = []
    for _ in range(rounds):
        out.append(("linear_list_workflow_states", {"teamKey": "PLAT"}, states))
        out.append(("linear_update_issue", {"issueId": iid, "stateId": canceled}, {"success": False, "error": "Issue is archived"}))
    return out


def l45_gh_rerun(rounds=8):
    # Re-dispatches a failing deploy workflow; each run has a new 11-digit
    # run id (a plain number, so not masked). Documented: "an answer that
    # carries some other changing value is new every time".
    out = []
    for k in range(rounds):
        rid = 12093847561 + 1733 * k
        out.append(("Bash", {"command": "gh workflow run deploy.yml --ref main"}, "Created workflow_dispatch event for deploy.yml at main"))
        out.append(("Bash", {"command": "gh run list --workflow deploy.yml --limit 1 --json databaseId"}, f'[{{"databaseId":{rid}}}]'))
        out.append(("Bash", {"command": f"gh run watch {rid} --exit-status"}, "X main deploy · %d\nTriggered via workflow_dispatch\n\nX deploy in 41s\n  X Push image: denied: requested access to the resource is denied\n\nProcess completed with exit code 1." % rid))
    return out


N41, N42, N43, N44, N45 = (
    "N41 Linear: re-read workflow states, then move each issue (UUIDs, answers success)",
    "N42 Notion: re-read the schema, then create a page per meeting (own title and date)",
    "N43 Claude Code: ruff check then fix one file per round (output shrinks)",
    "N44 GitHub: look up a label, then add it to each PR by number",
    "N45 Resend: re-read the receipt template, then send one per customer",
)
L41, L42, L43, L44, L45 = (
    "L41 Browserbase: new session each try, page never loads",
    "L42 Stripe: declined charge retried with only a fresh idempotency key",
    "L43 Gmail: new draft, attach, send (3 calls), too large every time",
    "L44 Linear: stuck moving one archived issue (re-reads states each try)",
    "L45 gh: re-dispatch a failing deploy; new 11-digit run id each time",
)

NORMAL6 = {N41: n41_linear_triage(), N42: n42_notion_notes(), N43: n43_ruff_fix(), N44: n44_github_labels(), N45: n45_receipts()}
LOOPS6 = {L41: l41_browserbase(), L42: l42_lone_fresh_key(), L43: l43_draft_attach_send(), L44: l44_same_item_stuck(), L45: l45_gh_rerun()}
ALL6 = {**NORMAL6, **LOOPS6}

# first warning at the defaults (None = never)
# N41 was 7 at review time; the builder's "listed ids are batch items" rule
# (review6 section 2) clears it.
EXPECTED6 = {N41: None, N42: None, N43: None, N44: None, N45: None, L41: 6, L42: None, L43: 9, L44: 6, L45: None}


@pytest.mark.parametrize("name", list(ALL6), ids=lambda n: n.split()[0])
def test_trace_first_warning_and_stop_agree(name):
    w = warned_at(ALL6[name])
    assert (w[:1] or [None])[0] == EXPECTED6[name]
    assert stop_at(ALL6[name]) == EXPECTED6[name]


def test_documented_limit_anchored_batch_is_one_warning():
    # N41's issue ids were listed by the search that started it, so it is a
    # batch, not a fresh-id loop (no warning). Without that search (ids
    # typed into the prompt) it is still the README's documented limit:
    # flagged once (call 6), not again for the rest of the batch.
    assert warned_at(NORMAL6[N41]) == []
    unlisted = NORMAL6[N41][1:]
    assert warned_at(unlisted) == [6]
    b = Breaker()
    for t, a, r in unlisted:
        b.record_result(r, b.step(t, a))
    assert "only ids or dates in the arguments changed" in b.warnings[0].message
    assert warned_at(unlisted, cycle_repeats=None) == []
    assert warned_at(unlisted, exclude_tools=["linear_list_workflow_states"]) == []


def _fresh_id_loop(kind, rounds=10):
    rng = random.Random(kind)
    make = {
        "uuid": lambda: str(uuid.UUID(int=rng.getrandbits(128), version=4)),
        "hex16": lambda: "%016x" % rng.getrandbits(64),
        "listed prefix (run_)": lambda: "run_" + "".join(rng.choice("abcdefghijkmnopqrstuvwxyzABCDEFGH0123456789") for _ in range(16)),
        "r-digits": lambda: "r-" + str(rng.randint(10**18, 9 * 10**18)),
        "r+digits": lambda: "r" + str(rng.randint(10**18, 9 * 10**18)),
        "unlisted prefix (sbx_)": lambda: "sbx_" + "".join(rng.choice("abcdefghijkmnopqrstuvwxyzABCDEFGH0123456789") for _ in range(16)),
        "21-char token": lambda: "".join(rng.choice("abcdefghijklmnopqrstuvwxyz0123456789") for _ in range(21)),
    }[kind]
    out = []
    for _ in range(rounds):
        i = make()
        out.append(("create_sandbox", {"template": "python-3.12"}, {"sandbox_id": i, "status": "ready"}))
        out.append(("run_code", {"sandbox_id": i, "code": "import polars"}, "ModuleNotFoundError: No module named 'polars'"))
    return out


@pytest.mark.parametrize(
    "kind,first",
    [("uuid", 6), ("hex16", 6), ("listed prefix (run_)", 6), ("r-digits", 6), ("r+digits", 6), ("unlisted prefix (sbx_)", 6), ("21-char token", 6)],
)
def test_low_fresh_id_loops_are_caught_for_every_id_shape(kind, first):
    # review6 Low 2 (fixed): r+digits, sbx_ and 21-char tokens were missed;
    # the cycle rule now takes wider id shapes when a tool's answer made them.
    w = warned_at(_fresh_id_loop(kind))
    assert (w[:1] or [None])[0] == first


def test_low_lone_fresh_key_retry_is_documented():
    # review6 Low 1 (closed by documenting it in Limits, with the way out).
    assert warned_at(LOOPS6[L42]) == []
    # the documented setting is the way out
    assert warned_at(LOOPS6[L42], ignore_arg_keys=["idempotency_key"]) == [6]


# --------------------------------------------------------------------------
# The documented limit, by batch shape
# --------------------------------------------------------------------------


def _batch(id_kind, anchored, answer, n=10):
    rng = random.Random(hash((id_kind, anchored, answer)) & 0xFFFF)
    make = {
        "uuid": lambda k: str(uuid.UUID(int=rng.getrandbits(128), version=4)),
        "hex16": lambda k: "18c%013x" % rng.getrandbits(52),
        "prefixed": lambda k: "evt_" + "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz0123456789") for _ in range(14)),
        "date": lambda k: f"2026-11-{k + 1:02d}",
        "int": lambda k: 48213 + 7 * k,
        "slug": lambda k: f"acme/web#{2201 + k}",
        "stripe_cus": lambda k: "cus_" + "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz0123456789") for _ in range(14)),
    }[id_kind]
    out = []
    for k in range(n):
        item = make(k)
        if anchored:
            out.append(("get_config", {"name": "default"}, {"label": "L7", "state": "S3"}))
        ans = {"ok": True} if answer == "constant" else {"ok": True, "title": f"Item number {k} title"}
        out.append(("apply", {"item": item, "label": "L7"}, ans))
        if not anchored:
            out.append(("archive", {"item": item}, {"ok": True}))
    return out


BATCH_SHAPES = [
    (kind, anchored, answer)
    for kind in ("uuid", "hex16", "prefixed", "date", "int", "slug", "stripe_cus")
    for anchored in (True, False)
    for answer in ("constant", "echoes item")
]
# Only an anchored batch whose items are keyed by a masked id (UUID, long hex,
# a listed prefix such as evt_, or a date) AND whose per-item answers are the
# same after masking is flagged.
FLAGGED_SHAPES = {("uuid", True, "constant"), ("hex16", True, "constant"), ("prefixed", True, "constant"), ("date", True, "constant")}


@pytest.mark.parametrize("shape", BATCH_SHAPES, ids=lambda s: "-".join(str(x) for x in s))
def test_which_batch_shapes_hit_the_documented_limit(shape):
    flagged = bool(warned_at(_batch(*shape)))
    assert flagged == (shape in FLAGGED_SHAPES)


# --------------------------------------------------------------------------
# 3-warning cap
# --------------------------------------------------------------------------


def test_cap_one_loop_that_comes_back_five_times_warns_3_times():
    edit = ("Edit", {"file_path": "/w/a.py", "old_string": "x = 1", "new_string": "x = 2"}, "<tool_use_error>String to replace not found in file.</tool_use_error>")
    test = ("Bash", {"command": "pytest -q"}, "1 failed, 40 passed in 0.52s")
    tr = []
    for k in range(5):
        tr += [edit, test] * 4
        tr += [("Read", {"file_path": f"/w/notes{k}.md"}, f"note {k}")]  # something new
        tr += [("Bash", {"command": "pytest -q"}, f"{k + 2} failed, 39 passed in 0.50s")]  # a different answer from the test call
    b = Breaker()
    for t, a, r in tr:
        b.record_result(r, b.step(t, a))
    assert len(b.warnings) == 3
    assert "won't be reported again" in b.warnings[2].message and "exclude_tools" in b.warnings[2].message
    assert "won't be reported again" not in b.warnings[1].message


def _two_stuck_calls(times=5):
    # Each stall is broken by the stuck call itself getting a new answer, so
    # each one comes back as the same loop.
    tr = []
    for k in range(times):
        tr += [("search", {"q": "acme refund policy"}, "no results")] * 6 + [("search", {"q": "acme refund policy"}, f"1 result: doc{k}")]
        tr += [("fetch", {"url": "https://x.example/a"}, "503")] * 6 + [("fetch", {"url": "https://x.example/a"}, f"200 v{k}")]
    return tr


def test_cap_is_per_loop_not_per_run():
    b = Breaker()
    for t, a, r in _two_stuck_calls():
        b.record_result(r, b.step(t, a))
    assert [(w.step.index, w.step.tool) for w in b.warnings] == [
        (6, "search"), (13, "fetch"), (20, "search"), (27, "fetch"), (34, "search"), (41, "fetch")]


def test_cap_resets_with_a_new_run():
    b = Breaker()
    for _ in range(2):
        b.new_run()
        for t, a, r in _two_stuck_calls():
            b.record_result(r, b.step(t, a))
        assert len(b.warnings) == 6
    f = b.fresh()
    for t, a, r in _two_stuck_calls():
        f.record_result(r, f.step(t, a))
    assert len(f.warnings) == 6


# --------------------------------------------------------------------------
# Long answers
# --------------------------------------------------------------------------


def _log(mid, tail_secs, n_lines=400):
    lines = [f"tests/test_m{i:03d}.py::test_{i} PASSED" for i in range(n_lines)]
    lines[n_lines // 2] = f"tests/test_m{n_lines // 2:03d}.py::test_{n_lines // 2} {mid}"
    return "\n".join(lines) + f"\n=== 1 failed, {n_lines - 1} passed in {tail_secs:.2f}s ==="


def test_long_answer_change_in_the_middle_is_news():
    a, b_ = _log("FAILED", 3.1), _log("PASSED", 3.2)
    assert len(a) > 8192 and a[:4096] == b_[:4096]
    # a long poll whose status line (mid-answer) changes once: no warning
    tr = [("Bash", {"command": "sleep 20 && kubectl logs job/e2e"}, a if k < 5 else b_) for k in range(9)]
    assert warned_at(tr) == []
    br = Breaker()
    s1 = br.step("Bash", {"command": "pytest -v"})
    br.record_result(a, s1)
    s2 = br.step("Bash", {"command": "pytest -v"})
    br.record_result(b_, s2)
    assert s1._result_fp != s2._result_fp


def test_long_answer_only_duration_changes_is_the_same():
    br = Breaker()
    s1 = br.step("Bash", {"command": "pytest -v"})
    br.record_result(_log("FAILED", 3.1), s1)
    s2 = br.step("Bash", {"command": "pytest -v"})
    br.record_result(_log("FAILED", 4.7), s2)
    assert s1._result_fp == s2._result_fp


def test_long_answer_hash_survives_masking_inside_nested_json():
    # a long string inside a dict answer (MCP content blocks)
    a = {"content": [{"type": "text", "text": _log("FAILED", 3.1)}], "isError": False}
    b_ = {"content": [{"type": "text", "text": _log("PASSED", 3.1)}], "isError": False}
    br = Breaker()
    s1 = br.step("t", {})
    br.record_result(a, s1)
    s2 = br.step("t", {})
    br.record_result(b_, s2)
    assert s1._result_fp != s2._result_fp


def test_very_long_answer_change_in_the_middle_is_not_seen_as_documented():
    big = "x" * 140_000
    a = big + "MIDDLE-A" + big
    b_ = big + "MIDDLE-B" + big
    br = Breaker()
    s1 = br.step("t", {})
    br.record_result(a, s1)
    s2 = br.step("t", {})
    br.record_result(b_, s2)
    assert s1._result_fp == s2._result_fp  # README: past 256 KB only the first and last 128 KB count


# --------------------------------------------------------------------------
# Every adapter, stub models (tested pins), warn mode
# --------------------------------------------------------------------------

FW6 = list(ALL6)


@needs_langgraph
@pytest.mark.parametrize("name", FW6, ids=lambda n: n.split()[0])
def test_langgraph_matches_core(name):
    assert _lg(ALL6[name]) == _core_first(ALL6[name])


@needs_agents
@pytest.mark.parametrize("name", FW6, ids=lambda n: n.split()[0])
def test_openai_agents_matches_core(name):
    assert _oai(ALL6[name]) == _core_first(ALL6[name])


@needs_pydantic_ai
@pytest.mark.parametrize("name", FW6, ids=lambda n: n.split()[0])
def test_pydantic_ai_matches_core(name):
    assert _pai(ALL6[name]) == _core_first(ALL6[name])


@needs_crewai
@pytest.mark.parametrize("name", FW6, ids=lambda n: n.split()[0])
def test_crewai_react_matches_core(name):
    assert _crew(ALL6[name])[0] == _core_first(ALL6[name])
