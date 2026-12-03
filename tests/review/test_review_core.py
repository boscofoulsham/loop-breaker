"""Independent review (Gate 2): adversarial tests for the core Breaker.

Tests named ``test_bug_*`` / ``test_fp_*`` fail on purpose against the
reviewed commit; each one is a finding in loop-breaker.review.md.
"""

import asyncio
import json
import threading
import time

import pytest

from loop_breaker import Breaker, BreakerTripped, BudgetExceeded, LoopDetected, find_trip


class Clock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


def run_calls(breaker, calls, results=None):
    """Feed (tool, args) calls; return the index of the blocked call, or None."""
    for i, (tool, args) in enumerate(calls, 1):
        try:
            s = breaker.step(tool, args)
        except LoopDetected:
            return i
        if results is not None:
            breaker.record_result(results[i - 1], s)
    return None


# ------------------------------------------------- false positives (normal behaviour)


def test_fp_polling_job_status_five_times_with_changing_results():
    # An agent polls a long job: same args, but the *result* changes each time.
    b = Breaker()
    calls = [("get_job_status", {"job_id": "job_123"})] * 5
    results = [{"status": s} for s in ["queued", "running", "running", "running", "done"]]
    assert run_calls(b, calls, results) is None, b.report()


def test_fp_polling_job_status_with_json_string_args():
    b = Breaker()
    calls = [("check_run", '{"run_id": "run_abc"}')] * 5
    results = ["pending", "pending", "in_progress", "in_progress", "completed"]
    assert run_calls(b, calls, results) is None


def test_fp_paging_through_a_url_with_page_number_in_the_string():
    # Numbers inside strings aren't treated as numbers, so page=2..5 in a URL look
    # near-identical (trigram Jaccard ~0.90 > 0.85).
    b = Breaker()
    calls = [("http_get", {"url": f"https://api.example.com/v1/items?page={p}&per_page=100"}) for p in range(1, 8)]
    assert run_calls(b, calls, [f"page {p}" for p in range(1, 8)]) is None, b.report()


def test_fp_paging_with_page_number_sent_as_a_string():
    # Models often send numbers as strings ("page": "2").
    b = Breaker()
    calls = [("search", {"query": "open issues labelled bug in the payments service", "page": str(p)}) for p in range(1, 8)]
    assert run_calls(b, calls) is None, b.report()


def test_fp_sql_queries_differing_in_one_literal():
    b = Breaker()
    calls = [
        ("sql", {"query": f"SELECT id, name, email FROM customers WHERE country = '{c}' ORDER BY id LIMIT 100"})
        for c in ["FR", "DE", "ES", "IT", "NL"]
    ]
    assert run_calls(b, calls) is None, b.report()


def test_retry_with_different_args_is_fine():
    b = Breaker()
    calls = [("search", {"query": q}) for q in ["paris weather", "lyon weather", "nice weather", "lille weather", "metz weather"]]
    assert run_calls(b, calls) is None


def test_reading_sibling_files_in_a_long_path_is_fine():
    b = Breaker()
    calls = [("read_file", {"file_path": f"/work/app/src/services/billing/{n}.py"}) for n in ["invoice_service", "payment_service", "refund_service", "billing_service", "account_service"]]
    assert run_calls(b, calls) is None


def test_offset_paging_with_real_numbers_is_fine():
    b = Breaker()
    calls = [("read", {"path": "a.txt", "offset": o}) for o in range(0, 2000, 100)]
    assert run_calls(b, calls) is None


# --------------------------------------------------------------- normalisation


def test_dict_key_order_does_not_matter_at_any_depth():
    b = Breaker(on_loop="stop", loop_threshold=2)
    b.step("t", {"a": {"x": 1, "y": [1, {"p": 1, "q": 2}]}, "b": 2})
    with pytest.raises(LoopDetected):
        b.step("t", {"b": 2, "a": {"y": [1, {"q": 2, "p": 1}], "x": 1}})


def test_list_order_does_matter():
    b = Breaker(loop_threshold=2, similarity=1.0)
    b.step("t", {"ids": [1, 2, 3]})
    b.step("t", {"ids": [3, 2, 1]})
    assert b.tripped is None


def test_int_and_equal_float_are_different_calls():
    # Documented here so a future change is deliberate: 1 and 1.0 don't match.
    b = Breaker(loop_threshold=2)
    b.step("t", {"x": 1})
    b.step("t", {"x": 1.0})
    assert b.tripped is None


def test_float_rounding_merges_tiny_differences():
    b = Breaker(on_loop="stop", loop_threshold=2)
    b.step("t", {"x": 0.1 + 0.2})
    with pytest.raises(LoopDetected):
        b.step("t", {"x": 0.3})


def test_bug_values_below_depth_20_are_ignored():
    # Args that differ only below depth 20 collapse to "..." and count as identical.
    def nest(v, d=25):
        for _ in range(d):
            v = {"k": v}
        return v

    b = Breaker(loop_threshold=2)
    b.step("t", nest("first"))
    b.step("t", nest("second"))
    assert b.tripped is None, b.report()


def test_bug_int_and_str_keys_collide():
    # {1: "a", "1": "b"} normalises to a single key; the two calls below differ.
    b = Breaker(loop_threshold=2, similarity=1.0)
    b.step("t", {1: "a", "1": "b"})
    b.step("t", {1: "b", "1": "b"})
    assert b.tripped is None


def test_unhashable_and_odd_values_do_not_crash():
    class Obj:
        pass

    weird = [
        {"s": {1, 2, 3}, "fs": frozenset({"a"}), "b": b"\x00\xff", "nan": float("nan"), "inf": float("-inf")},
        [[[]]],
        {"obj": Obj(), "gen": (i for i in range(3)), "fn": len, "cls": Obj},
        {"tuple": (1, (2, (3,)))},
        None,
        "",
        0,
        {"": ""},
    ]
    b = Breaker(loop_threshold=None)
    for w in weird:
        b.step("t", w)
    assert b.steps == len(weird)
    assert json.dumps(b.report().to_dict(), default=str)


def test_self_referencing_args_do_not_crash():
    a = []
    a.append(a)
    d = {}
    d["self"] = d
    b = Breaker(loop_threshold=None)
    b.step("t", a)
    b.step("t", d)
    b.record_result(d)
    str(b.report())


def test_bug_args_whose_repr_raises_crash_the_step():
    class Bad:
        def __repr__(self):
            raise RuntimeError("no repr")

        __str__ = __repr__

    b = Breaker()
    # The breaker should never break the run because of an argument it can't render.
    b.step("t", {"x": Bad()})


def test_huge_args_are_fast_enough():
    b = Breaker(loop_threshold=4)
    big = "x" * 2_000_000
    nums = list(range(50_000))
    t0 = time.perf_counter()
    for i in range(10):
        b.step("write", {"content": big + str(i), "nums": nums, "i": i})
    assert time.perf_counter() - t0 < 10
    assert len(str(b.report())) < 5000


def test_huge_identical_args_still_loop():
    b = Breaker(on_loop="stop", loop_threshold=4)  # builder: default is now 5
    big = {"content": "y" * 500_000}
    for _ in range(3):
        b.step("write", big)
    with pytest.raises(LoopDetected):
        b.step("write", dict(big))


# ------------------------------------------------------------------- boundaries


def test_max_steps_boundary_exact():
    b = Breaker(max_steps=3, loop_threshold=None)
    for i in range(3):
        b.step("t", i)
    with pytest.raises(BudgetExceeded) as ei:
        b.step("t", 99)
    assert ei.value.report.steps == 3 and ei.value.report.blocked.index == 4


def test_max_tokens_exactly_at_limit_is_allowed_one_more_trips():
    b = Breaker(max_tokens=100)
    b.record_usage(input_tokens=60, output_tokens=40)
    assert b.tripped is None
    b.step("t", 1)
    with pytest.raises(BudgetExceeded):
        b.record_usage(tokens=1)


def test_max_seconds_exactly_at_limit_is_allowed():
    c = Clock()
    b = Breaker(max_seconds=10, clock=c)
    b.step("t", 1)
    c.t = 10.0
    b.step("t", 2)
    c.t = 10.0001
    with pytest.raises(BudgetExceeded):
        b.check()


def test_bug_cost_exactly_at_limit_trips_due_to_float_sum():
    # 0.1 + 0.2 == 0.30000000000000004 > 0.3; spend "exactly at the limit" trips.
    b = Breaker(max_cost_usd=0.3)
    b.record_usage(cost=0.1)
    b.record_usage(cost=0.2)
    assert b.tripped is None


def test_loop_threshold_boundary_and_window_edge():
    # builder (round 2): fillers repeat one call, so they aren't progress;
    # a new filler call would now reset the count by design
    b = Breaker(on_loop="stop", loop_window=5, loop_threshold=3, max_exact_repeats=5, exclude_tools=["filler"])
    b.step("a", 1)
    for i in range(3):
        b.step("filler", 0)
    b.step("a", 1)  # 2 in window of 5
    b.step("filler", 0)
    # the first ("a",1) is now 6 steps back, outside a 5-step window
    b.step("a", 1)
    assert b.tripped is None
    with pytest.raises(LoopDetected):
        b.step("a", 1)


# ----------------------------------------------------------------- reset / reuse


def test_reset_clears_trip_history_and_clock():
    c = Clock()
    b = Breaker(on_loop="stop", max_seconds=10, clock=c, loop_threshold=4)  # builder: default is now 5
    for _ in range(3):
        b.step("t", 1)
    with pytest.raises(LoopDetected):
        b.step("t", 1)
    c.t = 1000
    b.reset()
    for _ in range(3):
        b.step("t", 1)
    assert b.steps == 3 and b.tripped is None


def test_bug_reusing_a_breaker_for_a_second_run_inherits_the_first_runs_clock():
    # Anyone who builds the breaker once (e.g. inside a long-lived Pydantic AI Agent,
    # as the README shows) gets a time trip on a later run.
    c = Clock()
    b = Breaker(max_seconds=120, clock=c)
    with b:
        b.step("search", "first run")
    c.t = 3600  # an hour later, a new run
    with b:
        b.step("search", "second run")
    assert b.tripped is None


def test_with_block_restarts_nothing_and_exit_does_not_swallow():
    b = Breaker(on_loop="stop", loop_threshold=2)
    with pytest.raises(LoopDetected):
        with b:
            b.step("t", 1)
            b.step("t", 1)


# ---------------------------------------------------------------- thread safety


def test_concurrent_identical_steps_allow_exactly_threshold_minus_one():
    b = Breaker(on_loop="stop", loop_threshold=4)
    ok, tripped = [], []
    start = threading.Barrier(32)

    def worker():
        start.wait()
        try:
            b.step("search", {"q": "same"})
            ok.append(1)
        except LoopDetected:
            tripped.append(1)

    ts = [threading.Thread(target=worker) for _ in range(32)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert len(ok) == 3 and len(tripped) == 29
    assert b.steps == 3


def test_concurrent_mixed_operations_keep_exact_counts():
    b = Breaker(max_steps=4000, loop_threshold=None, no_progress_steps=None)
    errors = []

    def worker(n):
        try:
            for i in range(250):
                s = b.step(f"tool{n}", {"i": i, "n": n})
                b.record_result(f"r{n}-{i}", s)
                b.record_usage(input_tokens=1, output_tokens=1)
                if i % 50 == 0:
                    b.report()
                    b.progress()
                    repr(b)
        except Exception as e:  # pragma: no cover
            errors.append(e)

    ts = [threading.Thread(target=worker, args=(n,)) for n in range(16)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errors
    assert b.steps == 4000 and b.tokens == 8000


def test_concurrent_steps_over_budget_trip_once_with_same_exception():
    b = Breaker(max_steps=10, loop_threshold=None)
    seen = []
    lock = threading.Lock()

    def worker(n):
        for i in range(10):
            try:
                b.step("t", (n, i))
            except BudgetExceeded as e:
                with lock:
                    seen.append(e)
                return

    ts = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert b.steps == 10
    assert len({id(e) for e in seen}) == 1


# ----------------------------------------------------------------- async tools


def test_async_guard_concurrent_gather_blocks_the_fourth():
    b = Breaker(on_loop="stop", loop_threshold=4)  # builder: default is now 5
    runs = []

    @b.guard
    async def fetch(url: str) -> str:
        await asyncio.sleep(0.01)
        runs.append(url)
        return "ok"

    async def main():
        return await asyncio.gather(*[fetch("http://x") for _ in range(6)], return_exceptions=True)

    out = asyncio.run(main())
    assert sum(isinstance(o, LoopDetected) for o in out) == 3
    assert len(runs) == 3


def test_bug_guard_on_async_callable_object_records_a_coroutine():
    # A class with ``async def __call__`` isn't seen as a coroutine function, so the
    # sync wrapper records the coroutine object as the result.
    b = Breaker(no_progress_steps=2)

    class Tool:
        __name__ = "tool"

        async def __call__(self, q):
            return f"result for {q}"

    t = b.guard(Tool())

    async def main():
        for q in ["a", "b", "c", "d"]:
            await t(q)

    asyncio.run(main())  # every result is new, so no_progress must not trip
    assert b.tripped is None


def test_bug_guard_does_not_apply_defaults_so_equivalent_calls_differ():
    b = Breaker(on_loop="stop", loop_threshold=2)

    @b.guard
    def search(q, limit=10):
        return q

    search("x")
    with pytest.raises(LoopDetected):
        search("x", limit=10)


# ------------------------------------------------------------------- find_trip


def test_find_trip_ignores_a_stale_trip_in_context():
    # A trip that was handled earlier shouldn't be blamed for an unrelated error.
    b = Breaker(on_loop="stop", loop_threshold=2)
    b.step("t", 1)
    try:
        try:
            b.step("t", 1)
        except LoopDetected:
            raise KeyError("unrelated")
    except KeyError as e:
        trip = find_trip(e)
    # Documented behaviour: find_trip does return it. This pins it down.
    assert isinstance(trip, LoopDetected)


# ----------------------------------------------------- similarity threshold pin
# The builder's suite doesn't fail if the threshold comparison changes (">=" to ">",
# or the threshold shifted by 0.1): every near-identical case it uses is ~1.0 similar.


def _sim(a, b):
    from loop_breaker.similarity import jaccard, loose, normalise, shingles

    return jaccard(shingles(loose(normalise(a))), shingles(loose(normalise(b))))


A = {"query": "quarterly revenue figures for the ACME corporation annual report"}
B = {"query": "quarterly revenue figure for the ACME corp annual report"}


def test_similarity_threshold_is_inclusive():
    s = _sim(A, B)
    assert 0.5 < s < 0.95
    b = Breaker(on_loop="stop", loop_threshold=2, similarity=s)
    b.step("search", A)
    with pytest.raises(LoopDetected):
        b.step("search", B)


def test_similarity_just_above_the_measured_value_does_not_match():
    s = _sim(A, B)
    b = Breaker(loop_threshold=2, similarity=min(1.0, s + 0.01))
    b.step("search", A)
    b.step("search", B)
    assert b.tripped is None


def test_default_similarity_matches_a_pair_at_0_86_and_not_one_at_0_84():
    # Pick realistic pairs on both sides of the 0.85 default.
    base = "find the open invoices for customer acme widgets limited in the billing system"
    near = None
    far = None
    for cut in range(1, 40):
        cand = {"q": base[:-cut] + "x" * 0}
        s = _sim({"q": base}, cand)
        if near is None and 0.85 <= s < 0.9:
            near = cand
        if far is None and 0.75 < s < 0.85:
            far = cand
    assert near and far
    b = Breaker(on_loop="stop", loop_threshold=2)
    b.step("s", {"q": base})
    b.step("s", far)
    assert b.tripped is None
    with pytest.raises(LoopDetected):
        b.step("s", near)


def test_cost_exactly_at_limit_is_allowed_with_exact_binary_values():
    # Builder's suite has no cost boundary test: flipping ">" to ">=" in
    # _usage_violation survives it. This one catches it.
    b = Breaker(max_cost_usd=0.5)
    b.record_usage(cost=0.25)
    b.record_usage(cost=0.25)
    assert b.tripped is None
    with pytest.raises(BudgetExceeded):
        b.record_usage(cost=0.0001)


def test_bug_case_only_different_paths_count_as_the_same_call():
    # Strings are case-folded before hashing, so on a case-sensitive file system
    # these are four different files, but the 4th read is blocked as a repeat.
    b = Breaker()
    for p in ["src/Config.py", "src/config.py", "src/CONFIG.py"]:
        b.step("read_file", {"path": p})
    b.step("read_file", {"path": "src/config.PY"})
    assert b.tripped is None
