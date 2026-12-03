"""Independent review, round 7 (commit 78026bf).

Focused on the four changes since round 6 (0071a58..78026bf):
- the cycle rule's "an id an earlier answer showed is a batch item" check;
- the wider fresh-id shapes (sbx_..., sess-..., compact tokens);
- the LangGraph logging filter for LangChain's "Error in ... callback" line;
- the manual PyPI publish workflow (read, not run here).

Six new traces (N51-N53 normal, L51-L53 loops) aimed at those rules, checks
of the listed-id rule and the wider shapes, and the new traces through every
framework adapter with stub models.

Tests marked xfail(strict=True) are open findings in loop-breaker.review7.md:
when one is fixed its xfail turns into an XPASS failure, so drop the marker
then. Tests named *_where_it_is_today pin a finding's current behaviour so a
change shows up.

Core tests run in any venv; framework tests skip unless that framework is
installed, so run this file in each framework's venv too.
"""

from __future__ import annotations

import asyncio
import logging
import random
import uuid

import pytest

from loop_breaker import Breaker
from loop_breaker.core import BudgetExceeded, LoopDetected
from test_round4 import (  # same directory; the round-4 stub-model harness
    _core_first,
    _crew,
    _lg,
    _oai,
    _pai,
    needs_agents,
    needs_crewai,
    needs_langgraph,
    needs_pydantic_ai,
    stop_at,
    warned_at,
)

_ALNUM = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"


def _tok(rng, n, alphabet="abcdefghijklmnopqrstuvwxyz0123456789"):
    while True:
        s = "".join(rng.choice(alphabet) for _ in range(n))
        if any(c.isdigit() for c in s) and any(c.isalpha() for c in s):
            return s


def _uuid(rng):
    return str(uuid.UUID(int=rng.getrandbits(128), version=4))


# --------------------------------------------------------------------------
# Normal traces
# --------------------------------------------------------------------------


def n51_github_project_status(n=10):
    # Move every item of a GitHub Project to "Done". One GraphQL query lists
    # the items (PVTI_ node ids, a wider shape); before each move the agent
    # re-reads the Status field's options (same answer every time); the
    # mutation's answer echoes the item id.
    rng = random.Random(51)
    items = ["PVTI_lADOB" + _tok(rng, 14, _ALNUM) for _ in range(n)]
    listing = {"data": {"organization": {"projectV2": {"items": {"nodes": [
        {"id": it, "content": {"title": f"Bug {k}: crash on save", "number": 800 + k}} for k, it in enumerate(items)]}}}}}
    out = [("github_graphql", {"query": 'query{organization(login:"acme"){projectV2(number:7){items(first:50){nodes{id content{... on Issue{title number}}}}}}}'}, listing)]
    field = {"data": {"node": {"field": {"id": "PVTSSF_lADOBk3n9M4Aq7xQzgV2b1c", "options": [
        {"id": "f75ad846", "name": "Todo"}, {"id": "47fc9ee4", "name": "In Progress"}, {"id": "98236657", "name": "Done"}]}}}}
    for it in items:
        out.append(("github_graphql", {"query": 'query{node(id:"PVT_kwDOBk3n9M4Aq7xQ"){... on ProjectV2{field(name:"Status"){... on ProjectV2SingleSelectField{id options{id name}}}}}}'}, field))
        out.append((
            "github_graphql",
            {"query": 'mutation{updateProjectV2ItemFieldValue(input:{projectId:"PVT_kwDOBk3n9M4Aq7xQ" itemId:"%s" fieldId:"PVTSSF_lADOBk3n9M4Aq7xQzgV2b1c" value:{singleSelectOptionId:"98236657"}}){projectV2Item{id}}}' % it},
            {"data": {"updateProjectV2ItemFieldValue": {"projectV2Item": {"id": it}}}},
        ))
    return out


def n52_lease_queue_worker(n=10):
    # Worker agent: lease the next task (the answer is only the new task id,
    # made inside the loop), read it, do it, complete it.
    rng = random.Random(52)
    out = []
    for k in range(n):
        tid = "tsk_" + _tok(rng, 16, _ALNUM)
        img = f"IMG_{4100 + 7 * k}.HEIC"
        out.append(("lease_task", {"queue": "thumbnails", "lease_seconds": 300}, {"task_id": tid}))
        out.append(("get_task", {"task_id": tid}, {"task_id": tid, "input": f"s3://uploads/2026/12/{img}", "size": "512x512"}))
        out.append(("make_thumbnail", {"src": f"s3://uploads/2026/12/{img}", "size": "512x512"}, {"ok": True, "dst": f"s3://thumbs/{img}.jpg"}))
        out.append(("complete_task", {"task_id": tid}, {"ok": True}))
    return out


def n53_identical_sandboxes(n=4):
    # A test agent sets up 4 identical sandboxes for a sharded test run
    # (create, install the same deps quietly), then runs one shard in each.
    # Compact 20-character sandbox ids (a wider shape).
    rng = random.Random(53)
    ids = [_tok(rng, 20) for _ in range(n)]
    out = []
    for s in ids:
        out.append(("sandbox_create", {"template": "python-3.12", "timeout": 600}, {"sandboxId": s, "templateId": "python-3.12", "state": "running"}))
        out.append(("sandbox_exec", {"sandboxId": s, "cmd": "pip install -q -r requirements.txt"}, {"exit_code": 0, "stdout": "", "stderr": ""}))
    for k, s in enumerate(ids):
        out.append(("sandbox_exec", {"sandboxId": s, "cmd": f"pytest -q --shard-id={k} --num-shards={n}"}, {"exit_code": 0, "stdout": f"{51 + 3 * k} passed in {4.1 + k:.2f}s", "stderr": ""}))
    return out


# --------------------------------------------------------------------------
# Loops
# --------------------------------------------------------------------------


def l51_volumes_round_robin(passes=6):
    # The agent can't attach a volume. It lists the project's 4 volumes once,
    # then tries each in turn (re-reading the server before each try); all
    # are "in use", and it goes round the list again and again.
    rng = random.Random(511)
    vols = [_uuid(rng) for _ in range(4)]
    out = [("list_volumes", {"project": "web"}, {"volumes": [{"id": v, "name": f"data-{i}", "status": "in-use"} for i, v in enumerate(vols)]})]
    server = {"id": "srv-web-01", "status": "running", "volumes": []}
    for _ in range(passes):
        for v in vols:
            out.append(("get_server", {"name": "srv-web-01"}, server))
            out.append(("attach_volume", {"server": "srv-web-01", "volume_id": v}, {"error": "volume is attached to another server"}))
    return out


def l52_upload_retry_session(rounds=12):
    # Resumable upload: each failed chunk's answer carries the session id to
    # retry with. The agent re-reads the file info, then retries with that
    # id: it reads an id from an answer and retries with it.
    rng = random.Random(521)
    sess = ["us_" + _tok(rng, 22, _ALNUM) for _ in range(rounds + 1)]
    out = [("start_upload", {"path": "/data/export.parquet"}, {"upload_session": sess[0]})]
    for k in range(rounds):
        out.append(("file_info", {"path": "/data/export.parquet"}, {"size": 73400320, "sha256": "9f2c3b4a" * 8}))
        out.append(("upload_chunk", {"upload_session": sess[k], "offset": 0, "length": 8388608}, {"error": "checksum mismatch", "retry_with": sess[k + 1]}))
    return out


def l53_sandbox_with_extra_task_id(rounds=12):
    # A new sandbox each try; the create answer also carries a new task id
    # that the loop never uses. The import fails every time.
    rng = random.Random(531)
    out = []
    for _ in range(rounds):
        sb = "sb-" + _tok(rng, 22, _ALNUM)
        ta = "ta-" + _tok(rng, 22, _ALNUM)
        out.append(("sandbox_create", {"image": "python:3.12-slim", "timeout": 300}, {"sandbox_id": sb, "task_id": ta}))
        out.append(("sandbox_exec", {"sandbox_id": sb, "cmd": ["python", "-c", "import torch"]}, {"returncode": 1, "stderr": "ModuleNotFoundError: No module named 'torch'"}))
    return out


N51 = "N51 GitHub Project: listed PVTI_ items, re-read Status field, move each (answer echoes the id)"
N52 = "N52 queue worker: lease (answer is a new tsk_ id), get, thumbnail, complete"
N53 = "N53 4 identical sandboxes (compact ids), same quiet install in each, then one shard each"
L51 = "L51 tries each of 4 listed volumes in turn, all in use, round and round"
L52 = "L52 upload retried with the session id the failed answer gives"
L53 = "L53 new sandbox each try; the create answer also has a new task id it never uses"

NORMAL7 = {N51: n51_github_project_status(), N52: n52_lease_queue_worker(), N53: n53_identical_sandboxes()}
LOOPS7 = {L51: l51_volumes_round_robin(), L52: l52_upload_retry_session(), L53: l53_sandbox_with_extra_task_id()}
ALL7 = {**NORMAL7, **LOOPS7}

# first warning at the defaults (None = never); see review7 for each
EXPECTED7 = {N51: None, N52: None, N53: 6, L51: 20, L52: 7, L53: None}


@pytest.mark.parametrize("name", list(ALL7), ids=lambda n: n.split()[0])
def test_trace_first_warning_and_stop_agree(name):
    w = warned_at(ALL7[name])
    assert (w[:1] or [None])[0] == EXPECTED7[name]
    assert stop_at(ALL7[name]) == EXPECTED7[name]


# --------------------------------------------------------------------------
# The listed-id rule: does it hide loops?
# --------------------------------------------------------------------------


def test_low_round_robin_over_listed_ids_is_caught_late_where_it_is_today():
    # review7 Low 1. Round-6 code flagged L51 at call 7 (cycle); now the
    # listed volume ids make it a batch for the cycle rule, and only the
    # exact-repeat rule (get_server, same answer, nothing new) catches it.
    assert warned_at(LOOPS7[L51]) == [20]


def _rotating_cards(n_cards, tries=30, *, shape="uuid", anchor=True):
    rng = random.Random(n_cards * 7 + (shape == "uuid"))
    card = (lambda: _uuid(rng)) if shape == "uuid" else (lambda: "pm_1Q" + _tok(rng, 22, _ALNUM))
    cards = [card() for _ in range(n_cards)]
    out = [("list_payment_methods", {"customer": "cus_9s6XKzkNRiz8i3"}, {"data": [{"id": c, "card": {"last4": f"42{i}2"}} for i, c in enumerate(cards)]})]
    for r in range(tries):
        if anchor:
            out.append(("get_customer", {"id": "cus_9s6XKzkNRiz8i3"}, {"id": "cus_9s6XKzkNRiz8i3", "delinquent": False}))
        out.append((
            "create_payment_intent",
            {"customer": "cus_9s6XKzkNRiz8i3", "amount": 4900, "payment_method": cards[r % n_cards], "confirm": True, "idempotency_key": _uuid(rng)},
            {"error": {"code": "card_declined", "decline_code": "insufficient_funds"}},
        ))
    return out


def test_low_rotating_listed_cards_with_a_fresh_key_where_it_is_today():
    # review7 Low 1. A declined charge retried round-robin over the
    # customer's saved cards (listed by an earlier answer), with a fresh
    # idempotency key each try. With 3 cards nothing ever fires; round-6 code
    # caught the UUID-card version at 7. With 2 cards the 4-call round is
    # exact apart from the key, so it is caught at its 12th call (13 with
    # the listing).
    assert warned_at(_rotating_cards(3)) == []
    assert warned_at(_rotating_cards(3, shape="pm_")) == []  # also missed by round-6 code
    assert warned_at(_rotating_cards(2))[:1] == [13]
    # the documented way out for fresh keys works here too
    assert warned_at(_rotating_cards(3), ignore_arg_keys=["idempotency_key"])[:1] == [18]


def _fresh_id_loop(make, k_calls, rounds, rng):
    # create -> fresh id in the answer, then 1-3 calls that use it and fail
    out = []
    for _ in range(rounds):
        i = make()
        out.append(("create_session", {"template": "base"}, {"session": i, "status": "ready"}))
        for c in range(k_calls - 1):
            out.append((f"use_{c}", {"session": i, "step": c}, {"error": f"step {c} failed: browser crashed"}))
    return out


_MAKERS = {
    "uuid": lambda rng: _uuid(rng),
    "hex16": lambda rng: "%016x" % rng.getrandbits(64),
    "listed prefix": lambda rng: "run_" + _tok(rng, 16, _ALNUM),
    "sbx_": lambda rng: "sbx_" + _tok(rng, 12, _ALNUM),
    "compact": lambda rng: _tok(rng, 21),
}


@pytest.mark.parametrize("seed", range(40))
def test_fresh_id_loops_are_not_hidden_by_earlier_listings(seed):
    # Property: a fresh-id loop preceded by any amount of earlier work that
    # lists other ids (of every shape) is caught at the same call, relative
    # to its start, as the loop on its own. A listing can't show a fresh id
    # in advance, so the listed-id rule must never fire for one.
    rng = random.Random(seed)
    shape = rng.choice(list(_MAKERS))
    k = rng.choice([2, 3, 4])
    loop = _fresh_id_loop(lambda: _MAKERS[shape](rng), k, 10, rng)
    alone = warned_at(loop)[:1]
    assert alone == [3 * k], (shape, k)
    pre = []
    for j in range(rng.randint(1, 6)):
        ids = [_MAKERS[rng.choice(list(_MAKERS))](rng) for _ in range(rng.randint(1, 30))]
        pre.append((f"list_{j}", {"page": j}, {"items": [{"id": i, "name": f"thing {n}"} for n, i in enumerate(ids)]}))
    assert warned_at(pre + loop)[:1] == [alone[0] + len(pre)], (shape, k)


@pytest.mark.parametrize("seed", range(40))
def test_anchored_batches_over_listed_ids_are_never_flagged(seed):
    # Property: an anchored batch (same re-read before each item, the same
    # answer per item) over ids that a listing showed first is never flagged,
    # whatever the id shape and round length, also when the answer echoes
    # the id.
    rng = random.Random(1000 + seed)
    shape = rng.choice(list(_MAKERS))
    ids = list(dict.fromkeys(_MAKERS[shape](rng) for _ in range(rng.randint(6, 25))))
    echo = rng.random() < 0.5
    tail = rng.choice([[], ["archive"], ["archive", "notify"]])
    tr = [("search", {"q": "is:open label:stale"}, {"results": [{"id": i, "title": f"Issue {n}"} for n, i in enumerate(ids)]})]
    for i in ids:
        tr.append(("get_states", {"team": "ENG"}, {"states": ["Todo", "Done", "Canceled"]}))
        tr.append(("move", {"id": i, "state": "Canceled"}, {"id": i, "ok": True} if echo else {"ok": True}))
        for t in tail:
            tr.append((t, {"id": i}, {"ok": True}))
    assert warned_at(tr) == [], (shape, echo, tail)


# --------------------------------------------------------------------------
# Wider shapes: false positives
# --------------------------------------------------------------------------


def test_low_identical_items_made_inside_the_batch_are_flagged_where_it_is_today():
    # review7 Low 2. N53: the ids are first shown inside the batch (by the
    # create call), so by the README's own rule they look fresh. Round-6 code
    # flagged the UUID version too; the wider shapes add compact ids.
    assert warned_at(NORMAL7[N53]) == [6]
    rng = random.Random(9)
    tr = []
    for _ in range(4):
        s = _uuid(rng)
        tr += [("sandbox_create", {"template": "python-3.12"}, {"sandboxId": s, "state": "running"}),
               ("sandbox_exec", {"sandboxId": s, "cmd": "pip install -r requirements.txt"}, {"exit_code": 0})]
    assert warned_at(tr) == [6]


@pytest.mark.parametrize(
    "name,first",
    [("IMG_20261201", 6), ("release-20260101", 6), ("part-00001", None), ("report.pdf", None)],
)
def test_low_next_item_tools_with_word_digit_names_where_it_is_today(name, first):
    # review7 Low 2. A "next item" tool whose answer is only the item's name,
    # then the same action on it with the same answer. Names of a wider shape
    # (a word, _ or -, then 8+ letters/digits with a digit) are made by an
    # answer inside the loop, so they look like fresh ids.
    stem = name.split("0")[0] if "0" in name else name
    tr = []
    for k in range(10):
        item = f"{stem}{int(name[len(stem):]) + k:0{len(name) - len(stem)}d}" if "0" in name else f"{k}-{name}"
        tr += [("next_item", {"dir": "/inbox"}, {"name": item}), ("process", {"name": item}, {"ok": True})]
    assert (warned_at(tr)[:1] or [None])[0] == first


def test_readme_example_shapes_behave_as_listed():
    # How it works: the wider shapes the README names are fresh ids when an
    # answer made them; a 12-digit run is an id, an 11-digit one isn't.
    from loop_breaker.similarity import mask_volatile, mask_wide

    for s in ("sbx_4kQ93nTz", "sess-8Hn2kd91", "r1800042377190366891"):
        w: set[str] = set()
        assert mask_wide(mask_volatile(s), w) == "<id>" and w == {s}
    for s in ("cus_NffrFeUfNV", "release-notes", "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c7d8e9f0a1b2c3"):  # no digit / too long
        w = set()
        mask_wide(mask_volatile(s), w)
        assert s not in w
    assert mask_volatile("run 123456789012") == "run <id>"
    assert mask_volatile("run 12345678901") == "run 12345678901"
    # compact tokens: 16-64 letters and digits, with both in them
    for s, wide in (("a1b2c3d4e5f6g7h", False), ("a1b2c3d4e5f6g7h8", True), ("g1" * 32, True), ("g1" * 32 + "h", False),
                    ("internationalization", False), ("ABCDEFGHIJKLMNOPQRST", False)):
        w = set()
        mask_wide(mask_volatile(s), w)
        assert (s in w) == wide, s


def test_ids_listed_in_a_long_answer_are_batch_items():
    # A listing longer than 8 KB is hashed, not kept; the ids found while
    # masking it still count as listed (normalise_result(ids=...)).
    rng = random.Random(8)
    ids = [_uuid(rng) for _ in range(12)]
    listing = "\n".join(f"{i}  Stale issue number {n}: " + "lorem ipsum " * 60 for n, i in enumerate(ids))
    assert len(listing) > 8192
    tr = [("search", {"q": "is:open label:stale"}, {"content": [{"type": "text", "text": listing}]})]
    for i in ids:
        tr.append(("get_states", {"team": "ENG"}, {"states": ["Todo", "Done", "Canceled"]}))
        tr.append(("move", {"id": i, "state": "Canceled"}, {"ok": True}))
    assert warned_at(tr) == []


def test_a_wide_key_echoed_by_its_own_answer_is_not_tool_made_where_it_is_today():
    # An idempotency key of a wider shape that the failing answer echoes was
    # made by the client, not by a tool: _fresh_ids wants a tool's answer to
    # show it before the call that uses it (first < index). Not caught, as
    # Limits says for unlisted prefixes no answer showed.
    rng = random.Random(3)
    tr = []
    for _ in range(12):
        k = "idem_" + _tok(rng, 16, _ALNUM)
        tr.append(("get_customer", {"id": "c1"}, {"ok": 1}))
        tr.append(("charge", {"customer": "c1", "idempotency_key": k}, {"error": "card_declined", "idempotency_key": k}))
    assert warned_at(tr) == []


def _relist_batch():
    # The agent re-reads the same list before each item (same answer each
    # time), then labels the next item from it.
    rng = random.Random(5)
    ids = [_uuid(rng) for _ in range(8)]
    listing = {"issues": [{"id": i, "title": f"Stale issue {n}"} for n, i in enumerate(ids)]}
    tr = []
    for i in ids:
        tr.append(("list_issues", {"team": "ENG", "state": "open"}, listing))
        tr.append(("add_label", {"issue_id": i, "label": "stale"}, {"success": True}))
    return tr


def test_low_relist_before_each_item_where_it_is_today():
    # review7 Low 4. The listing that showed every id is the cycle's own first
    # call, not "before the cycle began", so the first window counts the ids
    # as fresh: flagged at 6 (round-6 code too). One listing before the batch
    # clears it.
    assert warned_at(_relist_batch()) == [6]
    assert warned_at(_relist_batch()[:1] + _relist_batch()) == []


@pytest.mark.xfail(strict=True, reason="review7 Low 4: re-reading the list before each item is flagged at 6 though an earlier answer listed every id")
def test_low_relist_before_each_item_is_not_flagged():
    assert warned_at(_relist_batch()) == []


def test_low_upload_retry_warns_three_times_in_five_calls_where_it_is_today():
    # review7 Low 3. L52 is one steady loop, but the cycle doesn't match on
    # every other call (the newest answer's retry id isn't in the arguments
    # yet), so warn mode counts it as broken and resumed: 3 warnings in 5
    # calls, the 3rd saying it won't warn again. Stop mode stops at 7.
    assert warned_at(LOOPS7[L52]) == [7, 9, 11]


@pytest.mark.xfail(strict=True, reason="review7 Low 3: a steady loop whose failed answer names the next id gets 3 warnings in 5 calls")
def test_low_upload_retry_gets_one_warning():
    assert warned_at(LOOPS7[L52]) == [7]


def test_too_many_wide_ids_in_an_answer_is_news():
    # _MAX_WIDE_IN_RESULT: a create answer with more than 16 wider-shape ids
    # changing is never "only a fresh id changed".
    rng = random.Random(77)

    def loop(n_extra):
        out = []
        for _ in range(10):
            s = "sbx_" + _tok(rng, 12, _ALNUM)
            extra = {f"k{j}": "sbx_" + _tok(rng, 12, _ALNUM) for j in range(n_extra)}
            out.append(("create", {"t": "x"}, {"id": s, **extra}))
            # every extra id is used, so only the count decides
            out.append(("use", {"id": s, **extra}, "boom"))
        return out

    assert warned_at(loop(15))[:1] == [6]  # 16 wide ids per answer
    assert warned_at(loop(16)) == []  # 17


# --------------------------------------------------------------------------
# LangGraph logging filter
# --------------------------------------------------------------------------


@needs_langgraph
def test_filter_drops_only_our_handlers_trips():
    from loop_breaker.langgraph import LoopBreakerCallback, _DropOurTrips  # noqa: F401

    log = logging.getLogger("langchain_core.callbacks.manager")
    flt = [f for f in log.filters if type(f).__name__ == "_DropOurTrips"]
    assert len(flt) == 1  # added once, at import

    def rec(handler, exc):
        return logging.LogRecord(log.name, logging.WARNING, __file__, 1, "Error in %s.%s callback: %s", (handler, "on_tool_start", repr(exc)), None)

    f = flt[0]
    LoopBreakerCallback(Breaker())  # names are registered when a handler is made
    # our handler, our own trips: dropped
    b = Breaker(max_steps=1)
    b.step("t", {})
    with pytest.raises(BudgetExceeded) as ei:
        b.step("t", {})
    assert not f.filter(rec("LoopBreakerCallback", ei.value))
    b = Breaker(on_loop="stop", loop_threshold=2)
    b.record_result("x", b.step("t", {}))
    with pytest.raises(LoopDetected) as ei2:
        b.step("t", {})
    assert not f.filter(rec("LoopBreakerCallback", ei2.value))
    # our handler, someone else's exception: kept
    assert f.filter(rec("LoopBreakerCallback", RuntimeError("boom")))
    # someone else's handler raising an exception named like ours: kept
    assert f.filter(rec("OtherHandler", type("LoopDetected", (Exception,), {})("x")))
    # a different message on the same logger: kept
    other = logging.LogRecord(log.name, logging.WARNING, __file__, 1, "NotImplementedError in %s.%s callback: %s", ("LoopBreakerCallback", "on_x", "NotImplementedError()"), None)
    assert f.filter(other)

    # A subclass's name is added when it is made, so its trips are dropped too.
    class MyCallback(LoopBreakerCallback):
        pass

    MyCallback(Breaker())
    assert not f.filter(rec("MyCallback", type("LoopDetected", (Exception,), {})("x")))


@needs_langgraph
def test_filter_with_a_real_graph_stream_and_batch(caplog):
    # The builder tested invoke and ainvoke; stream and batch go through the
    # same callback manager. Our trips are not logged; the exception arrives.
    from langchain_core.messages import AIMessage
    from langchain_core.tools import tool
    from langgraph.graph import START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode, tools_condition

    from loop_breaker.langgraph import LoopBreakerCallback

    @tool
    def search(q: str) -> str:
        """search"""
        return "no results"

    def agent(state):
        n = sum(1 for m in state["messages"] if isinstance(m, AIMessage))
        return {"messages": [AIMessage(content="", tool_calls=[{"name": "search", "args": {"q": "x"}, "id": f"c{n}"}])]}

    g = StateGraph(MessagesState)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode([search]))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)
    g.add_edge("tools", "agent")
    app = g.compile()
    cfg = {"callbacks": [LoopBreakerCallback(Breaker(on_loop="stop"))], "recursion_limit": 200}

    caplog.clear()
    with caplog.at_level("WARNING", logger="langchain_core.callbacks.manager"), pytest.raises(LoopDetected):
        for _ in app.stream({"messages": [("user", "go")]}, config=cfg):
            pass
    assert [r for r in caplog.records if r.name == "langchain_core.callbacks.manager"] == []

    caplog.clear()
    with caplog.at_level("WARNING", logger="langchain_core.callbacks.manager"), pytest.raises(LoopDetected):
        app.batch([{"messages": [("user", "go")]}] * 2, config=cfg)
    assert [r for r in caplog.records if r.name == "langchain_core.callbacks.manager"] == []

    # async stream
    async def astream():
        async for _ in app.astream({"messages": [("user", "go")]}, config=cfg):
            pass

    caplog.clear()
    with caplog.at_level("WARNING", logger="langchain_core.callbacks.manager"), pytest.raises(LoopDetected):
        asyncio.run(astream())
    assert [r for r in caplog.records if r.name == "langchain_core.callbacks.manager"] == []


# --------------------------------------------------------------------------
# Every adapter, stub models (tested pins), warn mode
# --------------------------------------------------------------------------

FW7 = list(ALL7)


@needs_langgraph
@pytest.mark.parametrize("name", FW7, ids=lambda n: n.split()[0])
def test_langgraph_matches_core(name):
    assert _lg(ALL7[name]) == _core_first(ALL7[name])


@needs_agents
@pytest.mark.parametrize("name", FW7, ids=lambda n: n.split()[0])
def test_openai_agents_matches_core(name):
    assert _oai(ALL7[name]) == _core_first(ALL7[name])


@needs_pydantic_ai
@pytest.mark.parametrize("name", FW7, ids=lambda n: n.split()[0])
def test_pydantic_ai_matches_core(name):
    assert _pai(ALL7[name]) == _core_first(ALL7[name])


@needs_crewai
@pytest.mark.parametrize("name", FW7, ids=lambda n: n.split()[0])
def test_crewai_react_matches_core(name):
    assert _crew(ALL7[name])[0] == _core_first(ALL7[name])


def test_text_answers_give_the_same_first_warning():
    # Adapters pass answers as text (JSON in a string). Same first warning.
    for name, tr in ALL7.items():
        assert _core_first(tr) == (warned_at(tr)[:1]), name
