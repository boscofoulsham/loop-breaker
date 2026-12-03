import asyncio
import json
import sys
import threading

import pytest

from loop_breaker import Breaker, BreakerTripped, BudgetExceeded, LoopDetected, find_trip


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


# ----------------------------------------------------------------- repeats


def test_sixth_identical_call_only_warns_by_default():
    seen = []
    b = Breaker(on_warning=seen.append)
    for _ in range(12):
        b.step("search", {"query": "weather in Paris"})
    assert b.tripped is None and b.steps == 12
    assert [(w.kind, w.step.index) for w in b.warnings] == [("repeat", 6)]  # one warning per stall
    assert seen == b.warnings
    assert "search was called 6 times with the same arguments" in b.warnings[0].message
    assert "loop warnings (1)" in str(b.report())


def test_sixth_identical_call_is_blocked_in_stop_mode():
    b = Breaker(on_loop="stop")
    for _ in range(5):
        b.step("search", {"query": "weather in Paris"})
    with pytest.raises(LoopDetected) as ei:
        b.step("search", {"query": "weather in Paris"})
    trip = ei.value
    assert trip.reason == "repeat"
    assert trip.report.steps == 5
    assert trip.report.blocked.tool == "search"
    assert "search was called 6 times with the same arguments" in str(trip)
    assert b.steps == 5


def test_five_identical_calls_are_fine():
    b = Breaker()
    for _ in range(5):
        b.step("search", {"query": "x"})
    assert b.tripped is None


def test_normalisation_treats_case_spacing_key_order_and_json_strings_as_same():
    b = Breaker(on_loop="stop", loop_threshold=4)
    b.step("search", {"query": "Weather in Paris", "n": 5})
    b.step("search", {"n": 5, "query": "weather   in paris"})
    b.step("search", '{"query": "WEATHER IN PARIS", "n": 5}')
    with pytest.raises(LoopDetected):
        b.step("search", {"query": " weather in Paris ", "n": 5})


def test_near_identical_args_count_as_a_loop():
    b = Breaker(on_loop="stop", similarity=0.85, loop_threshold=4)
    long = "find the quarterly revenue figures for ACME corporation in the 2025 annual report"
    b.step("search", {"query": long})
    b.step("search", {"query": long + "!"})
    b.step("search", {"query": long.replace("figures", "figure")})
    with pytest.raises(LoopDetected) as ei:
        b.step("search", {"query": long + "?"})
    assert "near-identical" in ei.value.report.message


def test_different_queries_are_not_a_loop():
    b = Breaker()
    for q in ["weather in Paris", "flights to Lyon", "hotels near Louvre", "museum hours", "metro map", "Paris restaurants"]:
        b.step("search", {"query": q})
    assert b.tripped is None


def test_pagination_with_long_shared_args_is_not_a_loop():
    b = Breaker(similarity=0.5)
    path = "src/application/services/billing/invoices/very_long_module_name_for_testing.py"
    for page in range(30):
        b.step("read_file", {"path": path, "offset": page * 200, "limit": 200})
    assert b.tripped is None
    assert b.steps == 30


def test_similarity_one_means_exact_only():
    b = Breaker(on_loop="stop", similarity=1.0, loop_threshold=4)
    for suffix in ["", "!", "?", ".", ";", ","]:
        b.step("search", {"query": "weather in paris" + suffix})
    assert b.tripped is None  # exact only: these are 6 different calls
    b.reset()
    for _ in range(3):
        b.step("search", {"query": "weather in paris"})
    with pytest.raises(LoopDetected):
        b.step("search", {"query": "weather in paris"})


def test_loop_threshold_none_and_no_exact_cap_turn_repeat_detection_off():
    b = Breaker(on_loop="stop", loop_threshold=None, max_exact_repeats=None, no_progress_steps=None)
    for _ in range(50):
        b.step("poll", {})
    assert b.steps == 50
    b = Breaker(on_loop="stop", loop_threshold=None)  # the exact-repeat cap still applies
    with pytest.raises(LoopDetected) as ei:
        for _ in range(50):
            b.step("poll", {})
    assert ei.value.report.steps == 9 and "exactly the same arguments" in ei.value.report.message


def test_repeats_outside_the_window_do_not_count():
    b = Breaker(on_loop="stop", loop_window=5, loop_threshold=3, max_exact_repeats=5)
    for i in range(30):
        b.step("search", {"query": "same"}) if i % 4 == 0 else b.step("other", {"i": i})
    assert b.tripped is None


def test_same_args_on_different_tools_do_not_add_up():
    b = Breaker(loop_threshold=3)
    b.step("a", {"x": 1})
    b.step("b", {"x": 1})
    b.step("c", {"x": 1})
    b.step("a", {"x": 1})
    assert b.tripped is None


def test_alternating_cycle_is_caught():
    b = Breaker(on_loop="stop", loop_threshold=3)
    with pytest.raises(LoopDetected) as ei:
        for _ in range(10):
            b.step("read", {"path": "a.py"})
            b.step("write", {"path": "a.py", "text": "x = 1"})
    # the first read/write pair is new; after that nothing new happens, so
    # write #3 is the third write with nothing new in between
    assert ei.value.report.blocked.tool == "write"
    assert b.steps == 5


def test_exclude_tools_never_loops_but_counts_steps():
    b = Breaker(exclude_tools=["wait"], max_steps=10)
    for _ in range(10):
        b.step("wait", {"seconds": 5})
    with pytest.raises(BudgetExceeded):
        b.step("wait", {"seconds": 5})


def test_ignore_arg_keys_drops_noise_at_any_depth():
    b = Breaker(on_loop="stop", ignore_arg_keys=["request_id"], loop_threshold=4)
    b.step("fetch", {"url": "https://x", "request_id": "a1", "meta": {"request_id": "q"}})
    b.step("fetch", {"url": "https://x", "request_id": "b2", "meta": {"request_id": "r"}})
    b.step("fetch", {"url": "https://x", "request_id": "c3", "meta": {"request_id": "s"}})
    with pytest.raises(LoopDetected):
        b.step("fetch", {"url": "https://x", "request_id": "d4", "meta": {"request_id": "t"}})


def test_without_ignore_keys_changing_ids_hide_the_loop():
    b = Breaker(similarity=1.0)
    for i in range(6):
        b.step("fetch", {"url": "https://x", "request_id": f"id-{i}"})
    assert b.tripped is None


# ------------------------------------------------------------------ budgets


def test_max_steps_allows_exactly_n():
    b = Breaker(max_steps=3)
    for i in range(3):
        b.step("t", {"i": i})
    with pytest.raises(BudgetExceeded) as ei:
        b.step("t", {"i": 3})
    r = ei.value.report
    assert ei.value.reason == "steps"
    assert r.steps == 3 and r.limit == 3
    assert r.blocked.index == 4
    assert "max_steps=3" in str(ei.value)


def test_max_seconds_uses_clock_and_trips_on_next_event():
    clock = FakeClock()
    b = Breaker(max_seconds=30, clock=clock)
    b.step("t", {"i": 1})
    clock.t += 29.9
    b.check()
    b.step("t", {"i": 2})
    clock.t += 0.2
    with pytest.raises(BudgetExceeded) as ei:
        b.check()
    assert ei.value.reason == "time"
    assert ei.value.report.value == pytest.approx(30.1)


def test_max_seconds_blocks_a_step():
    clock = FakeClock()
    b = Breaker(max_seconds=1, clock=clock)
    b.start()
    clock.t += 5
    with pytest.raises(BudgetExceeded) as ei:
        b.step("t", {})
    assert ei.value.report.blocked.tool == "t"
    assert ei.value.report.steps == 0


def test_clock_starts_at_first_event_not_construction():
    clock = FakeClock()
    b = Breaker(max_seconds=10, clock=clock)
    clock.t += 1000
    b.step("t", {})
    clock.t += 5
    b.check()
    assert b.elapsed == pytest.approx(5)


def test_with_block_starts_the_clock():
    clock = FakeClock()
    b = Breaker(max_seconds=10, clock=clock)
    with b:
        clock.t += 11
        with pytest.raises(BudgetExceeded):
            b.step("t", {})


def test_max_tokens():
    b = Breaker(max_tokens=1000)
    b.record_usage(input_tokens=600, output_tokens=400)  # exactly at the limit
    assert b.tokens == 1000
    with pytest.raises(BudgetExceeded) as ei:
        b.record_usage(input_tokens=1, output_tokens=0)
    assert ei.value.reason == "tokens"
    assert ei.value.report.tokens == 1001
    assert ei.value.report.input_tokens == 601


def test_total_tokens_only():
    b = Breaker(max_tokens=100)
    b.record_usage(tokens=60)
    with pytest.raises(BudgetExceeded):
        b.record_usage(tokens=60)


def test_cost_from_explicit_values():
    b = Breaker(max_cost_usd=1.0)
    b.record_usage(cost=0.6)
    with pytest.raises(BudgetExceeded) as ei:
        b.record_usage(cost=0.5)
    assert ei.value.reason == "cost"
    assert ei.value.report.cost_usd == pytest.approx(1.1)


def test_cost_from_price_per_mtok():
    b = Breaker(max_cost_usd=0.01, price_per_mtok=(3.0, 15.0))
    b.record_usage(input_tokens=1000, output_tokens=100)  # 0.003 + 0.0015
    assert b.cost_usd == pytest.approx(0.0045)
    with pytest.raises(BudgetExceeded):
        b.record_usage(input_tokens=1000, output_tokens=200)  # +0.006


def test_cost_unknown_never_trips_and_report_says_so():
    b = Breaker(max_cost_usd=0.01)
    b.record_usage(input_tokens=10**7, output_tokens=10**6)
    assert b.tripped is None
    assert b.report().cost_usd is None
    assert "cost unknown" in str(b.report())


def test_step_can_carry_usage():
    b = Breaker(max_tokens=100)
    b.step("t", {"i": 1}, tokens=60)
    with pytest.raises(BudgetExceeded) as ei:
        b.step("t", {"i": 2}, tokens=60)
    assert ei.value.report.blocked.index == 2


# ------------------------------------------------------------ sticky trips


def test_trip_is_sticky_until_reset():
    b = Breaker(max_steps=1)
    b.step("t", {})
    with pytest.raises(BudgetExceeded) as first:
        b.step("t", {"x": 1})
    for call in (lambda: b.step("other", {}), b.check, lambda: b.record_usage(tokens=1)):
        with pytest.raises(BudgetExceeded) as again:
            call()
        assert again.value is first.value
    assert b.report() is first.value.report
    b.reset()
    assert b.tripped is None and b.steps == 0
    b.step("t", {})


def test_report_is_frozen_at_trip_time():
    b = Breaker(max_steps=1)
    b.step("t", {})
    with pytest.raises(BudgetExceeded) as ei:
        b.step("t", {"x": 1})
    with pytest.raises(BudgetExceeded):
        b.record_usage(tokens=500)
    assert ei.value.report.tokens == 0


# ------------------------------------------------------------- no progress


def test_no_progress_trips_when_results_stop_changing():
    b = Breaker(on_loop="stop", no_progress_steps=3, loop_threshold=None)
    s = b.step("search", {"q": "a"})
    b.record_result("nothing found", s)  # new result: progress
    for q in ["b", "c", "d"]:
        b.record_result("nothing found", b.step("search", {"q": q}))
    with pytest.raises(LoopDetected) as ei:
        b.step("search", {"q": "e"})
    assert ei.value.reason == "no_progress"
    assert "3 steps in a row made no progress" in str(ei.value)


def test_new_results_count_as_progress():
    b = Breaker(no_progress_steps=2, loop_threshold=None)
    for i in range(20):
        b.record_result(f"page {i} content", b.step("read", {"page": i}))
    assert b.tripped is None


def test_without_results_new_calls_count_as_progress():
    b = Breaker(on_loop="stop", no_progress_steps=2, loop_threshold=None)
    for i in range(20):
        b.step("t", {"i": i})
    assert b.tripped is None
    b.step("t", {"i": 1})
    b.step("t", {"i": 2})
    with pytest.raises(LoopDetected):
        b.step("t", {"i": 3})


def test_progress_call_resets_the_count():
    b = Breaker(no_progress_steps=2, loop_threshold=None)
    b.record_result("same", b.step("t", {"i": 0}))
    for i in range(1, 10):
        b.record_result("same", b.step("t", {"i": i}))
        b.progress()
    assert b.tripped is None


def test_record_result_never_raises():
    b = Breaker(max_steps=1)
    b.record_result("before any step")
    b.step("t", {})
    with pytest.raises(BudgetExceeded):
        b.step("t", {"x": 1})
    b.record_result("after the trip")
    b.record_result(object())


# -------------------------------------------------------------------- guard


def test_guard_decorator_records_named_args_and_results():
    b = Breaker(on_loop="stop", loop_threshold=2)

    @b.guard
    def search(query, limit=10):
        return f"results for {query}"

    assert search("cats") == "results for cats"
    with pytest.raises(LoopDetected):
        search(query="cats")
    assert b.report().recent[0].result == "results for cats"


def test_guard_decorator_async_and_custom_name():
    b = Breaker(max_steps=2)

    @b.guard(name="fetch_page")
    async def fetch(url):
        return "ok"

    async def run():
        await fetch("a")
        await fetch("b")
        await fetch("c")

    with pytest.raises(BudgetExceeded) as ei:
        asyncio.run(run())
    assert ei.value.report.blocked.tool == "fetch_page"


def test_guard_does_not_run_the_blocked_function():
    b = Breaker(max_steps=1)
    calls = []

    @b.guard
    def tool(x):
        calls.append(x)

    tool(1)
    with pytest.raises(BudgetExceeded):
        tool(2)
    assert calls == [1]


# ------------------------------------------------------------------ helpers


def test_find_trip_walks_cause_context_and_groups():
    b = Breaker(max_steps=1)
    b.step("t", {})
    try:
        b.step("t", {"x": 1})
    except BudgetExceeded as e:
        trip = e
    wrapped = RuntimeError("Error running tool")
    wrapped.__cause__ = trip
    assert find_trip(wrapped) is trip
    ctx = ValueError("x")
    ctx.__context__ = wrapped
    assert find_trip(ctx) is trip
    if sys.version_info >= (3, 11):
        group = ExceptionGroup("g", [ValueError("a"), wrapped])  # noqa: F821
        assert find_trip(group) is trip
    assert find_trip(ValueError("plain")) is None
    assert find_trip(None) is None


def test_report_to_dict_is_json_and_str_is_readable():
    b = Breaker(on_loop="stop", name="my-agent", price_per_mtok=(1, 1), loop_threshold=4)
    b.record_usage(input_tokens=100, output_tokens=50)
    for _ in range(3):
        b.record_result("r", b.step("search", {"q": "x"}))
    with pytest.raises(LoopDetected) as ei:
        b.step("search", {"q": "x"})
    d = ei.value.report.to_dict()
    json.dumps(d)
    assert d["reason"] == "repeat"
    assert d["top_repeats"][0] == {"count": 4, "tool": "search", "args": '{"q": "x"}'}
    text = str(ei.value)
    assert text.startswith("loop-breaker stopped [my-agent]: search was called 4 times")
    assert "3 steps run" in text and "150 tokens" in text and "$0.0001" in text
    assert "4x  search" in text


def test_report_when_not_tripped():
    b = Breaker()
    b.step("t", {})
    r = b.report()
    assert not r.tripped and r.reason is None
    assert "no limit hit" in str(r)


def test_repr():
    assert "steps=0" in repr(Breaker())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_steps": 0},
        {"max_steps": -1},
        {"max_steps": 1.5},
        {"max_seconds": 0},
        {"max_tokens": -5},
        {"loop_threshold": 1},
        {"loop_threshold": 30, "loop_window": 10},
        {"similarity": 0},
        {"similarity": 1.5},
        {"price_per_mtok": (1,)},
        {"price_per_mtok": (-1, 2)},
    ],
)
def test_bad_settings_raise_value_error(kwargs):
    with pytest.raises(ValueError):
        Breaker(**kwargs)


@pytest.mark.parametrize("kwargs", [{"max_steps": "10"}, {"max_steps": True}, {"similarity": "high"}, {"exclude_tools": "wait"}])
def test_bad_types_raise_type_error(kwargs):
    with pytest.raises(TypeError):
        Breaker(**kwargs)


def test_odd_argument_types_do_not_crash():
    class Thing:
        pass

    b = Breaker(on_loop="stop", loop_threshold=2)
    b.step("t", {"obj": Thing(), "set": {3, 1, 2}, "bytes": b"\x00\x01", "nan": float("nan"), "tuple": (1, 2)})
    with pytest.raises(LoopDetected):
        # a new Thing has a different memory address; it's stripped from repr
        b.step("t", {"obj": Thing(), "set": {1, 2, 3}, "bytes": b"\x00\x01", "nan": float("nan"), "tuple": [1, 2]})


def test_deeply_nested_args_do_not_crash():
    deep = current = {}
    for _ in range(200):
        current["x"] = {}
        current = current["x"]
    b = Breaker()
    b.step("t", deep)
    b.step("t", None)
    b.step("t", "")
    b.step("t", [])


def test_unicode_tool_names_and_args():
    b = Breaker(on_loop="stop", loop_threshold=2)
    b.step("recherche", {"requête": "météo à Paris ☔"})
    with pytest.raises(LoopDetected):
        b.step("recherche", {"requête": "MÉTÉO À PARIS ☔"})


def test_parallel_steps_are_counted_exactly():
    b = Breaker(max_steps=1000, loop_threshold=None)
    errors = []

    def worker(n):
        for i in range(100):
            try:
                b.step("t", {"n": n, "i": i})
            except BreakerTripped as e:  # pragma: no cover - should not happen
                errors.append(e)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert b.steps == 800


def test_parallel_steps_over_budget_stop_at_the_limit():
    b = Breaker(max_steps=50, loop_threshold=None)
    tripped = []

    def worker(n):
        for i in range(100):
            try:
                b.step("t", {"n": n, "i": i})
            except BudgetExceeded as e:
                tripped.append(e)
                return

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert b.steps == 50
    assert len(tripped) == 4
    assert all(t is tripped[0] for t in tripped)


# ------------------------------------------------- results-aware repeats


def test_polling_with_changing_results_is_not_a_loop():
    b = Breaker()
    for status in ["queued", "running", "running", "running", "done"]:
        b.record_result({"status": status}, b.step("get_job_status", {"job_id": "j1"}))
    assert b.tripped is None


def test_same_call_with_the_same_result_is_a_loop():
    b = Breaker(on_loop="stop")
    with pytest.raises(LoopDetected) as ei:
        for _ in range(10):
            b.record_result({"status": "pending"}, b.step("get_job_status", {"job_id": "j1"}))
    assert ei.value.report.steps == 5
    assert "nothing new in between" in ei.value.report.message


def test_without_results_repeats_are_judged_on_arguments_alone():
    b = Breaker(on_loop="stop")
    for _ in range(5):
        b.step("get_job_status", {"job_id": "j1"})
    with pytest.raises(LoopDetected) as ei:
        b.step("get_job_status", {"job_id": "j1"})
    assert "got the same result" not in ei.value.report.message


# ------------------------------------------------ numbers and word swaps


@pytest.mark.parametrize(
    "calls",
    [
        [{"url": f"https://api.example.com/v1/items?page={p}&per_page=100"} for p in range(1, 9)],
        [{"query": "open issues labelled bug in the payments service", "page": str(p)} for p in range(1, 9)],
        [{"query": f"SELECT id, name FROM customers WHERE country = '{c}' ORDER BY id"} for c in ["FR", "DE", "ES", "IT", "NL", "BE"]],
        [{"path": p} for p in ["src/Config.py", "src/config.py", "src/CONFIG.py", "src/config.PY", "src/Config.PY"]],
    ],
    ids=["url-page", "string-page", "sql-literal", "case-only-paths"],
)
def test_paging_literals_and_case_sensitive_paths_are_not_loops(calls):
    b = Breaker(loop_threshold=3)
    for args in calls:
        b.step("tool", args)
    assert b.tripped is None


# ------------------------------------------- threshold pins (mutation guards)


def _sim(a, c):
    from loop_breaker.similarity import jaccard, loose, normalise, shingles

    return jaccard(shingles(loose(normalise(a))), shingles(loose(normalise(c))))


A = {"query": "quarterly revenue figures for the ACME corporation annual report"}
B = {"query": "quarterly revenue figure for the ACME corp annual report"}


def test_similarity_threshold_is_inclusive_and_exact():
    s = _sim(A, B)
    assert 0.5 < s < 0.95
    b = Breaker(on_loop="stop", loop_threshold=2, similarity=s)
    b.step("search", A)
    with pytest.raises(LoopDetected):
        b.step("search", B)
    b = Breaker(on_loop="stop", loop_threshold=2, similarity=min(1.0, s + 0.01))
    b.step("search", A)
    b.step("search", B)
    assert b.tripped is None


def test_cost_exactly_at_the_limit_is_allowed():
    b = Breaker(max_cost_usd=0.5)
    b.record_usage(cost=0.25)
    b.record_usage(cost=0.25)
    assert b.tripped is None
    with pytest.raises(BudgetExceeded):
        b.record_usage(cost=0.0001)
    b = Breaker(max_cost_usd=0.3)
    b.record_usage(cost=0.1)
    b.record_usage(cost=0.2)  # 0.30000000000000004 in floats
    assert b.tripped is None


# --------------------------------------------------------------- reuse


def test_with_block_starts_a_new_run_and_fresh_copies_limits():
    clock = FakeClock()
    b = Breaker(max_seconds=60, max_steps=2, clock=clock)
    with b:
        b.step("t", 1)
        b.step("t", 2)
    clock.t += 3600
    with b:
        b.step("t", 3)
        assert b.steps == 1 and b.elapsed == 0
    f = b.fresh()
    assert f is not b and f.max_steps == 2 and f.steps == 0 and f.limits() == b.limits()


def test_new_run_only_resets_a_used_breaker():
    b = Breaker()
    b.new_run()
    assert not b.used
    b.step("t", 1)
    b.new_run()
    assert b.steps == 0


# ---------------------------------------------------------------- guard


def test_guard_applies_defaults_and_handles_async_callables():
    b = Breaker(on_loop="stop", loop_threshold=2)

    @b.guard
    def search(q, limit=10):
        return q

    search("x")
    with pytest.raises(LoopDetected):
        search("x", limit=10)

    b2 = Breaker(on_loop="stop", no_progress_steps=2)

    class Tool:
        __name__ = "tool"

        async def __call__(self, q):
            return f"result for {q}"

    t = b2.guard(Tool())

    async def main():
        return [await t(q) for q in "abcd"]

    assert asyncio.run(main())[0] == "result for a"
    assert b2.report().recent[0].result == "result for a"


# ------------------------------------------ round 2: progress, cap, waits


def test_a_new_call_in_between_resets_the_repeat_count():
    # the same test fails 4 times while 4 different fixes are tried
    b = Breaker(loop_threshold=3)
    for fix in ["a", "b", "c", "d", "e"]:
        b.record_result("edited", b.step("edit_file", {"new": fix}))
        b.record_result("1 failed", b.step("run_tests", {"cmd": "pytest"}))
    assert b.tripped is None


def test_a_new_result_in_between_resets_the_repeat_count():
    # clicking "Next" through pages: the click is identical, the page isn't
    b = Breaker(loop_threshold=3)
    for p in range(8):
        b.record_result(f"page {p}", b.step("extract", {"goal": "prices"}))
        b.record_result("clicked", b.step("click", {"selector": "a.next"}))
    assert b.tripped is None


def test_repeating_the_same_pair_is_not_progress():
    b = Breaker(on_loop="stop", loop_threshold=3)
    with pytest.raises(LoopDetected) as ei:
        for _ in range(10):
            b.record_result("same", b.step("read", {"p": 1}))
            b.record_result("no match", b.step("grep", {"q": "x"}))
    assert "nothing new in between" in ei.value.report.message


def test_exact_repeat_cap_ignores_changing_results():
    b = Breaker(on_loop="stop")
    with pytest.raises(LoopDetected) as ei:
        for i in range(20):
            b.record_result(f"sent, id {i}", b.step("send_email", {"to": "ops@example.com", "body": "done"}))
    assert ei.value.report.steps == 9 and ei.value.report.blocked.index == 10
    assert "exactly the same arguments" in ei.value.report.message
    b = Breaker(on_loop="stop", max_exact_repeats=None)
    for i in range(20):
        b.record_result(f"sent, id {i}", b.step("send_email", {"to": "ops@example.com", "body": "done"}))
    assert b.tripped is None


def test_exact_repeat_cap_boundary():
    b = Breaker(on_loop="stop", max_exact_repeats=3, loop_threshold=None)
    b.step("t", 1)
    b.step("t", 1)
    with pytest.raises(LoopDetected):
        b.step("t", 1)


def test_wait_tool_turns_identical_calls_into_polls():
    b = Breaker(on_loop="stop", loop_threshold=3)
    for _ in range(4):
        b.record_result("waited", b.step("sleep", {"seconds": 30}))
        b.record_result("running", b.step("get_status", {"id": 7}))
    assert b.tripped is None
    b = Breaker(on_loop="stop", loop_threshold=3, wait_tools=[])  # not a wait tool any more
    with pytest.raises(LoopDetected):
        for _ in range(4):
            b.record_result("waited", b.step("sleep", {"seconds": 30}))
            b.record_result("running", b.step("get_status", {"id": 7}))


def test_bad_max_exact_repeats():
    with pytest.raises(ValueError):
        Breaker(max_exact_repeats=1)
    with pytest.raises(TypeError):
        Breaker(wait_tools="sleep")


# ------------------------------------------ round 3: warn mode and the redesign


def test_warn_mode_logs_calls_back_once_per_stall_and_keeps_going(caplog):
    seen = []
    b = Breaker(on_warning=seen.append, name="w")
    with caplog.at_level("WARNING", logger="loop_breaker"):
        for _ in range(30):
            b.record_result("no results", b.step("search", {"q": "x"}))
    assert b.tripped is None and b.steps == 30
    assert len(seen) == 1 and seen == b.warnings
    w = seen[0]
    assert (w.kind, w.step.index, w.breaker) == ("repeat", 6, "w")
    assert [r.getMessage() for r in caplog.records] == [str(w)]
    assert str(w).startswith("loop-breaker warning [w] at step 6: search was called 6 times")


def test_raising_from_on_warning_stops_the_run_with_your_exception():
    class Stop(Exception):
        pass

    def on_warning(w):
        raise Stop(w.message)

    b = Breaker(on_warning=on_warning)
    with pytest.raises(Stop):
        for _ in range(10):
            b.step("search", {"q": "x"})
    assert b.steps == 6  # the call that triggered the warning was recorded first


def test_a_later_stall_after_progress_warns_again():
    b = Breaker(no_progress_steps=3, loop_threshold=None, max_exact_repeats=None, cycle_repeats=None)
    for i in range(5):
        b.record_result("same", b.step("t", {"i": i}))
    assert [w.kind for w in b.warnings] == ["no_progress"]
    b.record_result("something new", b.step("t", {"i": 99}))
    for i in range(5, 10):
        b.record_result("same", b.step("t", {"i": i}))
    assert [w.kind for w in b.warnings] == ["no_progress", "no_progress"]


def test_short_cycle_is_one_warning_and_a_stop_in_stop_mode():
    def go(b):
        for _ in range(10):
            b.record_result("image: api:1.4.2", b.step("read_file", {"path": "values.yaml"}))
            b.record_result("no matches", b.step("grep", {"pattern": "REDIS_URL"}))

    b = Breaker(loop_threshold=None, max_exact_repeats=None)
    go(b)
    assert [(w.kind, w.step.index) for w in b.warnings] == [("cycle", 6)]  # B->A is the same loop, not a 2nd
    with pytest.raises(LoopDetected) as ei:
        go(Breaker(on_loop="stop", loop_threshold=None, max_exact_repeats=None))
    assert ei.value.reason == "cycle" and ei.value.report.blocked.index == 6
    assert "the same 2 calls (read_file -> grep) went round 3 times" in ei.value.report.message


def test_a_cycle_whose_answers_change_is_not_a_loop():
    b = Breaker(on_loop="stop")
    for i in range(40):
        b.record_result(f"page {i}: 25 rows", b.step("extract", {"goal": "rows"}))
        b.record_result("clicked Next", b.step("click", {"index": 42}))
    assert b.tripped is None


def test_timestamps_and_durations_in_results_do_not_hide_a_cycle():
    b = Breaker(on_loop="stop", loop_threshold=None, max_exact_repeats=None)
    with pytest.raises(LoopDetected) as ei:
        for i in range(10):
            b.record_result("old string not found", b.step("Edit", {"old": "a", "new": "b"}))
            b.record_result(f"1 failed in 0.{40 + i}s at 2026-12-01T10:{i:02d}:00Z", b.step("Bash", {"command": "pytest -q"}))
    assert ei.value.reason == "cycle"


def test_duplicate_side_effect_with_a_new_number_each_time_is_capped():
    def issues(b, wait=False):
        for i in range(20):
            if wait:
                b.step("sleep", {"seconds": 5})
            b.record_result({"number": 812 + i}, b.step("create_issue", {"title": "Login fails"}))

    b = Breaker(on_loop="stop")
    with pytest.raises(LoopDetected) as ei:
        issues(b)
    assert ei.value.report.blocked.index == 10
    assert "only numbers or ids in its results changed" in ei.value.report.message
    # a wait in between makes it a poll whose answer moves: not counted
    b = Breaker(on_loop="stop")
    issues(b, wait=True)
    assert b.tripped is None


def test_a_progress_poll_without_a_wait_is_flagged_at_the_cap_documented():
    # README Limits: back to back, a moving number looks like a new id.
    b = Breaker(on_loop="stop")
    with pytest.raises(LoopDetected) as ei:
        for k in range(30):
            b.record_result({"state": "running", "done": k}, b.step("get_job", {"id": "j"}))
    assert ei.value.report.blocked.index == 10
    b = Breaker(on_loop="stop")
    for k in range(30):
        b.step("wait", {"seconds": 10})
        b.record_result({"state": "running", "done": k}, b.step("get_job", {"id": "j"}))
    assert b.tripped is None


def test_a_poll_with_the_same_answer_is_flagged_at_the_cap_even_with_waits():
    b = Breaker(on_loop="stop")
    with pytest.raises(LoopDetected) as ei:
        for _ in range(30):
            b.step("wait", {"seconds": 30})
            b.record_result("in_progress", b.step("get_checks", {"pr": 1}))
    assert ei.value.report.blocked.tool == "get_checks"
    assert ei.value.report.steps == 19  # 10 waits + 9 polls ran; the 10th poll is the one blocked


def test_shell_sleep_makes_a_poll_and_writing_sleepy_code_does_not():
    b = Breaker(on_loop="stop")
    for _ in range(9):
        b.record_result('{"status":"in_progress"}', b.step("Bash", {"command": "sleep 30 && gh run view 1"}))
    assert b.tripped is None
    b = Breaker(on_loop="stop")
    with pytest.raises(LoopDetected):
        for _ in range(9):
            b.record_result("ok", b.step("Write", {"file_path": "w.py", "content": "time.sleep(1)"}))


def test_wait_tools_replace_the_default_list_and_match_any_case():
    b = Breaker(on_loop="stop", wait_tools=["Nap"])
    for _ in range(5):
        b.step("nap", {"s": 1})
        b.record_result("pending", b.step("status", {}))
    assert b.tripped is None
    b = Breaker(on_loop="stop", wait_tools=["Nap"])  # "sleep" is no longer a wait tool
    with pytest.raises(LoopDetected):
        for _ in range(5):
            b.record_result("ok", b.step("sleep", {"s": 1}))
            b.record_result("pending", b.step("status", {}))


def test_a_long_stuck_run_in_warn_mode_stays_cheap_per_step():
    # Root cause of the slow warn-mode runs: every step re-scanned the whole
    # history (up to 2,000 steps), so a stuck run got slower each step.
    import time

    from loop_breaker.demo import QUERIES

    b = Breaker()
    times = []
    for i in range(4000):
        t = time.perf_counter()
        b.record_result("no results", b.step("search", {"query": QUERIES[i % len(QUERIES)] + " " * 40}))
        times.append(time.perf_counter() - t)
    early, late = sum(times[200:700]), sum(times[3500:4000])
    assert late < 5 * early + 0.05, (early, late)
    assert sum(times) < 20


def test_report_reason_covers_cycle():
    from loop_breaker.report import Report

    assert '"cycle"' in Report.__doc__


def test_a_cycle_that_was_broken_and_comes_back_warns_again():
    # review4 M2: once a loop has been broken, a later stall is a new one.
    b = Breaker(loop_threshold=None, max_exact_repeats=None)

    def rounds(first, second, n):
        for _ in range(n):
            b.record_result(f"{first} answer", b.step(first, {}))
            b.record_result(f"{second} answer", b.step(second, {}))

    rounds("read", "grep", 4)
    b.record_result("something new", b.step("ls", {}))
    rounds("grep", "read", 4)  # B -> A this time: the same loop, back again
    assert [(w.kind, w.step.index) for w in b.warnings] == [("cycle", 6), ("cycle", 15)]


def test_a_steady_cycle_with_something_new_each_round_warns_once():
    # L10: a timestamped note each round is new every time (so it resets the
    # one-warning-per-stall gate), but the cycle goes round at every step, so
    # it is never "broken" and is reported once.
    from realistic_traces import REVIEW3_LOOPS

    trace = REVIEW3_LOOPS["L10 timestamped note each turn, then the same failing fetch and parse"] * 3
    b = Breaker(max_steps=len(trace) + 1)
    for tool, args, result in trace:
        b.record_result(result, b.step(tool, args))
    assert [w.kind for w in b.warnings] == ["cycle"]


def test_a_repeat_warns_again_only_after_the_same_call_gets_a_new_answer():
    # review4 M2: a detour (something new from another call) doesn't break
    # the loop; a different answer from the repeated call does.
    b = Breaker()
    for _ in range(8):
        b.record_result("FAIL total", b.step("Bash", {"command": "npm test"}))
    b.record_result("src/ tests/", b.step("Bash", {"command": "ls"}))
    for _ in range(8):
        b.record_result("FAIL total", b.step("Bash", {"command": "npm test"}))
    assert [w.step.index for w in b.warnings] == [6]
    b.record_result("The file has been updated.", b.step("Edit", {"file_path": "cart.js"}))
    for _ in range(8):
        b.record_result("FAIL discount", b.step("Bash", {"command": "npm test"}))
    assert [w.step.index for w in b.warnings] == [6, 25]  # 19 is the new answer; 20-25 the new stall


@pytest.mark.parametrize("k", [2, 3, 4])
def test_cycles_are_caught_whatever_the_loop_window(k):
    # review4 Low 3: a k-call cycle needs k * cycle_repeats calls, more than a
    # small loop_window; the cycle rule keeps that many calls anyway.
    calls = [("read", "grep", "ls", "cat")[i] for i in range(k)]
    b = Breaker(on_loop="stop", loop_window=6, loop_threshold=None, max_exact_repeats=None)
    with pytest.raises(LoopDetected) as ei:
        for _ in range(10):
            for c in calls:
                b.record_result(f"{c} answer", b.step(c, {}))
    assert ei.value.reason == "cycle" and ei.value.report.blocked.index == 3 * k


def test_repeat_rules_look_back_exactly_loop_window_steps():
    def run(window):
        b = Breaker(on_loop="stop", loop_window=window, loop_threshold=3, max_exact_repeats=None, exclude_tools=["filler"])
        b.record_result("f", b.step("filler", {"n": 1}))
        b.record_result("x", b.step("a", {}))
        for i in range(5):  # an excluded tool repeating one call: not progress
            b.record_result("f", b.step("filler", {"n": 1}))
        b.record_result("x", b.step("a", {}))
        try:
            b.step("a", {})
        except LoopDetected:
            return True
        return False

    # the first "a" is 7 steps back from the third: inside a window of 7, not 6
    assert run(7) is True
    assert run(6) is False


def test_documented_limits_of_the_cycle_rule():
    # README Limits: a changing port in the test output hides a cycle (only the
    # hard limits catch it); a batch keyed only by a time looks like a cycle.
    b = Breaker(on_loop="stop")
    for i in range(100):
        b.record_result("def total(): ...", b.step("Read", {"file_path": "cart.py"}))
        b.record_result("String to replace not found", b.step("Edit", {"file_path": "cart.py", "old_string": "a", "new_string": "b"}))
        b.record_result(f"server on 127.0.0.1:{40000 + 7 * i}\nFAILED test_total", b.step("Bash", {"command": "pytest"}))
    assert b.tripped is None
    b = Breaker(on_loop="stop")
    with pytest.raises(LoopDetected) as ei:
        for h in range(14):
            for tool, answer in (("run_backfill", "finished"), ("check_partition", "OK")):
                b.record_result(answer, b.step(tool, {"table": "events", "hour": f"2026-11-01T{h:02d}:00:00Z"}))
    assert ei.value.reason == "cycle" and ei.value.report.blocked.index == 6
    b = Breaker(on_loop="stop")  # the same batch by plain date is fine
    for d in range(1, 15):
        for tool, answer in (("run_backfill", "finished"), ("check_partition", "OK")):
            b.record_result(answer, b.step(tool, {"table": "events", "date": f"2026-11-{d:02d}"}))
    assert b.tripped is None
    # A batch that makes one identical call before each item (re-reads the
    # same thing, then acts on an item by its id) has the same shape as a
    # loop that makes a fresh id each round, so it is flagged at the 6th call.
    b = Breaker(on_loop="stop")
    with pytest.raises(LoopDetected) as ei:
        for i in range(10):
            b.record_result({"id": "Label_7"}, b.step("get_label", {"name": "Newsletters"}))
            b.record_result("ok", b.step("add_label", {"message_id": f"18c{i:013x}", "label": "Label_7"}))
    assert ei.value.reason == "cycle" and ei.value.report.blocked.index == 6


# ------------------------------------------------ review 5: fresh ids, unix ids


def _fresh_id_rounds(b, rounds, *, anchored=True, first=0):
    import uuid

    for i in range(first, first + rounds):
        sid = str(uuid.UUID(int=7919 * i + 1))
        create = {"template": "python-3.12"} if anchored else {"template": "python-3.12", "seq": sid}
        b.record_result(f"Sandbox {sid} is ready", b.step("create_sandbox", create))
        b.record_result("ModuleNotFoundError: No module named 'pandas'", b.step("run_code", {"sandbox_id": sid, "code": "import pandas"}))


def test_a_loop_with_a_fresh_id_in_its_args_is_caught():
    # review5 M1: a new sandbox (draft, session, idempotency key) each try.
    # The create call is the same every round; the id in the next call is
    # new every round, so with ids masked the rounds are the same.
    b = Breaker(on_loop="stop")
    with pytest.raises(LoopDetected) as ei:
        _fresh_id_rounds(b, 12)
    assert ei.value.reason == "cycle" and ei.value.report.blocked.index == 6
    assert "only ids or dates in the arguments changed" in ei.value.report.message
    b = Breaker()  # warn mode: one warning over 200 calls, not one per fresh id
    _fresh_id_rounds(b, 100)
    assert [(w.kind, w.step.index) for w in b.warnings] == [("cycle", 6)]


def test_a_fresh_id_loop_that_keeps_coming_back_is_one_loop():
    # Its signature masks the ids: broken by something new and resumed with
    # new ids, it is the same loop, so it counts towards the 3-warning cap.
    # Each stint makes new ids: a fresh id is never one an earlier answer
    # showed (that would make it a batch item, see the tests below).
    b = Breaker()
    for k in range(6):
        _fresh_id_rounds(b, 4, first=4 * k)
        b.record_result(f"pip says: attempt {k}", b.step("pip_install", {"package": "pandas", "try": k}))
    assert [w.kind for w in b.warnings] == ["cycle"] * 3


def test_a_batch_where_every_call_names_its_item_is_not_a_cycle():
    # The anchor matters: with no call the same every round, rounds that
    # match only with ids masked are a batch (review4 M1 stays fixed).
    b = Breaker(on_loop="stop")
    _fresh_id_rounds(b, 12, anchored=False)
    assert b.tripped is None
    b = Breaker(on_loop="stop")
    for i in range(12):
        tid = f"6f1c2a4e-0b7d-4c1e-9a3f-{i:012x}"
        b.record_result("assigned", b.step("assign_ticket", {"ticket_id": tid, "team": "billing"}))
        b.record_result("tagged", b.step("add_tag", {"ticket_id": tid, "tag": "refund"}))
    assert b.tripped is None


def _listed_batch(b, ids, *, listed=True, echo=False):
    # Re-read the same label before each email, then add it. With
    # ``listed``, a search first showed every message id.
    if listed:
        b.record_result({"messages": [{"id": m, "subject": f"Newsletter {k}"} for k, m in enumerate(ids)]},
                        b.step("search_messages", {"q": "category:promotions"}))
    for m in ids:
        b.record_result({"id": "Label_7"}, b.step("get_label", {"name": "Newsletters"}))
        answer = {"id": m, "labelIds": ["Label_7"]} if echo else "ok"  # Gmail's modify answers the message
        b.record_result(answer, b.step("add_label", {"message_id": m, "label": "Label_7"}))


def test_a_batch_over_ids_an_earlier_answer_listed_is_not_a_cycle():
    # review6: in a batch the item ids were shown before the batch started
    # (the search or list that started it); in a fresh-id loop the id is
    # first shown inside the loop, or never. So listed ids are batch items.
    ids = [f"18c{i:013x}" for i in range(12)]
    for echo in (False, True):  # an answer that shows the id again doesn't make it new
        b = Breaker(on_loop="stop")
        _listed_batch(b, ids, echo=echo)
        assert b.tripped is None and b.warnings == []
    # The same batch whose ids were never in an answer (typed into the
    # prompt) is still flagged, as Limits says.
    b = Breaker(on_loop="stop")
    with pytest.raises(LoopDetected) as ei:
        _listed_batch(b, ids, listed=False)
    assert ei.value.reason == "cycle"


@pytest.mark.parametrize(
    "make",
    [
        lambda i: f"sbx_{i:04d}Qm7kTz9w",  # an unlisted prefix with a digit in its tail
        lambda i: f"i{i:04d}x7k2m9q4w8e1r5t",  # a compact 21-character token (E2B-style)
        lambda i: f"r{1800042377190366891 + 7919 * i}",  # r plus digits, no separator (Gmail drafts)
        lambda i: f"sess-{i:03d}a8Hn2kd91",
    ],
    ids=["sbx_", "compact", "r+digits", "sess-"],
)
def test_a_fresh_id_of_a_wider_shape_is_caught_when_a_tool_made_it(make):
    # review6 Low 2: ids of these shapes aren't masked in answers, so the
    # create call's answer is new every round. The cycle rule masks them when
    # the loop's own arguments use every id that changed in the answer.
    def rounds(b, n, first=0):
        for i in range(first, first + n):
            sid = make(i)
            b.record_result({"sandbox_id": sid, "status": "ready"}, b.step("create_sandbox", {"template": "python-3.12"}))
            b.record_result("ModuleNotFoundError: No module named 'polars'", b.step("run_code", {"sandbox_id": sid, "code": "import polars"}))

    b = Breaker(on_loop="stop")
    with pytest.raises(LoopDetected) as ei:
        rounds(b, 10)
    assert ei.value.reason == "cycle" and ei.value.report.blocked.index == 6
    b = Breaker()  # one warning over the whole loop, not one per round
    rounds(b, 100)
    assert [(w.kind, w.step.index) for w in b.warnings] == [("cycle", 6)]


def test_wider_id_shapes_are_not_ids_unless_a_tool_made_them():
    # A batch over customers (cus_...) whose ids were never in an answer:
    # with the same call before each item and the same answers, it is not
    # flagged, because nothing showed those ids (they aren't fresh).
    b = Breaker(on_loop="stop")
    for i in range(12):
        b.record_result({"label": "L7"}, b.step("get_config", {"name": "default"}))
        b.record_result({"ok": True}, b.step("apply", {"customer": f"cus_{i:04d}R2pLm9QxT4", "label": "L7"}))
    assert b.tripped is None
    # An answer whose new token the loop never uses is news, as before.
    b = Breaker(on_loop="stop")
    for i in range(12):
        b.record_result({"build": f"bld_{i:04d}k2m9q4w8"}, b.step("start_build", {"target": "web"}))
        b.record_result("failed: missing env", b.step("get_build_log", {"target": "web"}))
    assert b.tripped is None


def test_unix_timestamp_in_cycle_args_is_masked():
    # review5 Low 4: README says unix timestamps in arguments are masked for
    # the cycle rule. Under a time-like key, or after a time word in a string.
    for args in (lambda i: {"job": "export", "at": 1764755000 + 47 * i},
                 lambda i: {"job": "export", "createdAt": 1764755000123 + 47_000 * i},
                 lambda i: {"note": f"retry since={1764755000 + 47 * i}"}):
        b = Breaker(on_loop="stop")
        with pytest.raises(LoopDetected) as ei:
            for i in range(6):
                b.record_result("logged", b.step("log_attempt", args(i)))
                b.record_result("error: quota exceeded", b.step("run_export", {"job": "export"}))
        assert ei.value.reason == "cycle" and ei.value.report.blocked.index == 6


def test_ten_digit_ids_in_args_are_not_times():
    # review5 Low 1: ISBN-10s / book ASINs and Date.now()-style ids start
    # with 1 and have 10 or 13 digits, like unix times. Without a time-like
    # key they stay ids, so a batch keyed by them is not a cycle.
    for key, ids in (("isbn", ["1491950358", "1449373321", "1617295857", "1492040347", "1484242084", "1787121429"]),
                     ("id", [str(1764755000123 + 1000 * i) for i in range(6)])):
        b = Breaker(on_loop="stop")
        for x in ids:
            b.record_result("added", b.step("shelf_add", {"shelf": "to-read", key: x}))
            b.record_result("ok", b.step("shelf_tag", {key: x, "tags": ["engineering"]}))
        assert b.tripped is None, key


# ------------------------------------------------ review 5: warn-again cap


def test_re_warnings_for_one_loop_are_capped_at_3_per_run():
    # review5 Low 2: a long-poll worker whose queue empties and refills warns
    # again after every idle gap. Capped: 3 warnings for one loop, the last
    # one says so. Another loop still gets its own warning.
    b = Breaker()
    for burst in range(6):
        for _ in range(8):
            b.record_result({"Messages": []}, b.step("receive", {"queue": "jobs"}))
        b.record_result({"Messages": [{"Body": f"job {burst}"}]}, b.step("receive", {"queue": "jobs"}))
    assert [w.step.index for w in b.warnings] == [6, 15, 24]
    assert "won't be reported again in this run" in b.warnings[-1].message
    assert "exclude_tools" in b.warnings[-1].message
    for _ in range(6):
        b.record_result("FAIL", b.step("Bash", {"command": "npm test"}))
    assert [w.step.index for w in b.warnings][-1] == 6 * 9 + 6
    b = Breaker(exclude_tools=["receive"])  # the way out Limits points to
    for burst in range(6):
        for _ in range(8):
            b.record_result({"Messages": []}, b.step("receive", {"queue": "jobs"}))
    assert b.warnings == []


def test_stop_mode_is_unaffected_by_the_warn_again_cap():
    b = Breaker(on_loop="stop")
    with pytest.raises(LoopDetected) as ei:
        for _ in range(8):
            b.record_result({"Messages": []}, b.step("receive", {"queue": "jobs"}))
    assert ei.value.report.blocked.index == 6


# ------------------------------------------------ review 5: long answers


def _job_yaml(done, pad=9000, took="3.1s"):
    script = "x" * pad
    return f"spec:\n  script: |\n    {script}\nstatus:\n  succeeded: {done}\n  took: {took}\n"


def test_a_long_answer_that_changes_past_its_head_is_news():
    # review5 Low 3: answers over 8 KB used to be compared by their first
    # 4 KB and length (the hash of the rest was masked as a hex id).
    b = Breaker(on_loop="stop")
    for i in range(14):
        b.record_result(_job_yaml(i // 2), b.step("Bash", {"command": "sleep 30 && kubectl get job x -o yaml"}))
    assert b.tripped is None
    b = Breaker(on_loop="stop")  # nothing moves: still a loop
    with pytest.raises(LoopDetected):
        for i in range(14):
            b.record_result(_job_yaml(0), b.step("Bash", {"command": "sleep 30 && kubectl get job x -o yaml"}))


def test_a_long_answer_whose_only_change_is_a_duration_or_id_is_not_news():
    # The full-content hash is taken after masking, so a new duration at the
    # end of a 14 KB test log doesn't hide a cycle.
    b = Breaker(on_loop="stop")
    with pytest.raises(LoopDetected) as ei:
        for i in range(10):
            b.record_result("def total(): ...", b.step("Read", {"file_path": "cart.py"}))
            b.record_result("not found", b.step("Edit", {"file_path": "cart.py", "old_string": "a", "new_string": "b"}))
            log = _job_yaml(0, took=f"{3 + i / 10:.2f}s") + f"run req_{i:08x}aa\n"
            b.record_result(log, b.step("Bash", {"command": "pytest -v"}))
    assert ei.value.reason == "cycle" and ei.value.report.blocked.index == 9


def test_a_long_duplicate_side_effect_whose_number_goes_up_is_still_capped():
    # The exact-repeat cap's "only numbers changed" check uses a digit-blind
    # hash of the whole long answer.
    b = Breaker(on_loop="stop", loop_threshold=None)
    with pytest.raises(LoopDetected) as ei:
        for i in range(12):
            b.record_result(_job_yaml(800 + i), b.step("create_issue", {"title": "Login fails"}))
    assert ei.value.report.blocked.index == 10
    b = Breaker(on_loop="stop", loop_threshold=None)  # a word changes past the head: news
    for i in range(12):
        word = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima".split()[i]
        b.record_result(_job_yaml(0) + word, b.step("create_issue", {"title": "Login fails"}))
    assert b.tripped is None


def test_very_long_answers_are_compared_by_their_first_and_last_128_kb():
    head, tail = "a" * 200_000, "z" * 200_000
    b = Breaker(on_loop="stop")
    for i in range(12):  # a change at the end of a 400 KB answer is news
        b.record_result(head + tail + str(i), b.step("Bash", {"command": "sleep 5 && cat out.log"}))
    assert b.tripped is None
    b = Breaker(on_loop="stop")  # one in the middle is not looked at (Limits)
    with pytest.raises(LoopDetected):
        for i in range(12):
            b.record_result(head + str(i) + tail, b.step("Bash", {"command": "sleep 5 && cat out.log"}))


# ------------------------------------------- review 7: listed ids and id shapes


def _first_warning(trace, **kw):
    b = Breaker(**kw)
    for tool, args, result in trace:
        s = b.step(tool, args)
        if result is not None:
            b.record_result(result, s)
    return b.warnings[0].step.index if b.warnings else None


def _uuid_n(i):
    return f"6f1c2a4e-0b7d-4c1e-9a3f-{7919 * i + 1:012x}"


def test_a_list_re_read_before_each_item_is_a_batch():
    # review7 Low 4: listed ids are judged against the earlier call of the
    # pair, not the window's first call, so a batch whose own first call is
    # the listing (re-read before each item, same answer) is not flagged.
    ids = [_uuid_n(i) for i in range(8)]
    listing = {"issues": [{"id": i, "title": f"Stale issue {n}"} for n, i in enumerate(ids)]}
    tr = []
    for i in ids:
        tr += [("list_issues", {"team": "ENG", "state": "open"}, listing),
               ("add_label", {"issue_id": i, "label": "stale"}, {"success": True})]
    assert _first_warning(tr) is None
    assert _first_warning(tr, on_loop="stop") is None
    # A fresh-id loop right after a listing of other ids is still caught at
    # the same point relative to its start.
    loop = []
    for i in range(20, 30):
        loop += [("create_session", {"template": "base"}, {"session": _uuid_n(i)}),
                 ("use", {"session": _uuid_n(i)}, {"error": "browser crashed"})]
    assert _first_warning(loop) == 6
    assert _first_warning(tr[:1] + loop) == 7


def test_a_failed_answer_naming_the_retry_id_is_one_steady_loop():
    # review7 Low 3: each failed answer names the session id to retry with.
    # The newest answer's id can't be in any arguments yet; it is let off,
    # so the cycle matches on every call: one warning, not 3 in 5 calls.
    sess = [f"us_{i:04d}Hn2kd91Xq7mZp4Lw8" for i in range(13)]
    tr = [("start_upload", {"path": "/data/export.parquet"}, {"upload_session": sess[0]})]
    for k in range(12):
        tr += [("file_info", {"path": "/data/export.parquet"}, {"size": 73400320}),
               ("upload_chunk", {"upload_session": sess[k], "offset": 0}, {"error": "checksum mismatch", "retry_with": sess[k + 1]})]
    b = Breaker()
    for tool, args, result in tr:
        b.record_result(result, b.step(tool, args))
    assert [(w.kind, w.step.index) for w in b.warnings] == [("cycle", 7)]
    b = Breaker(on_loop="stop")
    with pytest.raises(LoopDetected) as ei:
        for tool, args, result in tr:
            b.record_result(result, b.step(tool, args))
    assert ei.value.report.blocked.index == 7


def test_wider_id_shape_bounds():
    # How it works: a short prefix with a digit in the rest, or a token of
    # 16-64 letters and digits with both in it.
    from loop_breaker.similarity import mask_volatile, mask_wide

    def wide(s):
        w: set[str] = set()
        mask_wide(mask_volatile(s), w)
        return s in w

    for s in ("sbx_4kQ93nTz", "sess-8Hn2kd91", "r1800042377190366891", "a1b2c3d4e5f6g7h8", "g1" * 32):
        assert wide(s), s
    for s in (
        "cus_NffrFeUfNV",  # prefix, no digit in the rest
        "release-notesabcdef",
        "a1b2c3d4e5f6g7h",  # 15 characters
        "a1b2c3d4e5f6",  # 12
        "g1" * 32 + "h",  # 65
        "internationalization",  # letters only
        "ABCDEFGHIJKLMNOPQRST",
    ):
        assert not wide(s), s
    # plain digit runs: 12 or more are ids, 11 are not
    assert mask_volatile("run 123456789012") == "run <id>"
    assert mask_volatile("run 12345678901") == "run 12345678901"


def test_ids_listed_in_a_long_answer_are_still_batch_items():
    # An answer over 8 KB is hashed, not kept, but the ids in it count as
    # listed, so a batch over them is not flagged.
    ids = [_uuid_n(i) for i in range(12)]
    listing = "\n".join(f"{i}  Stale issue number {n}: " + "lorem ipsum " * 60 for n, i in enumerate(ids))
    assert len(listing) > 8192
    tr = [("search", {"q": "is:open label:stale"}, {"content": [{"type": "text", "text": listing}]})]
    for i in ids:
        tr += [("get_states", {"team": "ENG"}, {"states": ["Todo", "Done"]}),
               ("move", {"id": i, "state": "Done"}, {"ok": True})]
    assert _first_warning(tr) is None


def test_a_wide_key_echoed_only_by_its_own_answer_is_not_tool_made():
    # A wider-shape id counts as fresh only if an answer showed it before the
    # call that uses it. An idempotency key the failing answer echoes was made
    # by the client: not recognised (Limits: an unlisted prefix no answer
    # showed).
    tr = []
    for i in range(12):
        k = f"idem_{i:04d}Hn2kd91Xq7mZ"
        tr += [("get_customer", {"id": "c1"}, {"ok": 1}),
               ("charge", {"customer": "c1", "idempotency_key": k}, {"error": "card_declined", "idempotency_key": k})]
    assert _first_warning(tr) is None


@pytest.mark.parametrize("n_ids,first", [(16, 6), (17, None)])
def test_an_answer_with_more_than_16_changing_wide_ids_is_news(n_ids, first):
    def sid(i, j):
        return f"sbx_{i:03d}{j:02d}Qm7kTz"

    tr = []
    for i in range(10):
        ids = {f"k{j}": sid(i, j) for j in range(n_ids)}
        tr += [("create", {"t": "x"}, ids), ("use", ids, "boom")]  # every id is used
    assert _first_warning(tr) == first


def test_going_round_a_listed_set_is_caught_only_by_the_repeat_rules():
    # Limits: each listed volume tried in turn, then the list again. Only
    # the exact-repeat cap on the re-read catches it (call 20). With a fresh
    # idempotency key on each try, 3 saved cards in turn are never caught;
    # ignore_arg_keys brings the catch back (call 18).
    vols = [_uuid_n(i) for i in range(4)]
    tr = [("list_volumes", {"project": "web"}, {"volumes": [{"id": v, "status": "in-use"} for v in vols]})]
    for _ in range(6):
        for v in vols:
            tr += [("get_server", {"name": "srv-web-01"}, {"status": "running"}),
                   ("attach_volume", {"server": "srv-web-01", "volume_id": v}, {"error": "volume is attached"})]
    assert _first_warning(tr) == 20
    cards = [_uuid_n(100 + i) for i in range(3)]
    tr = [("list_payment_methods", {"customer": "cus_9s6XKzkNRiz8i3"}, {"data": [{"id": c} for c in cards]})]
    for r in range(30):
        tr += [("get_customer", {"id": "cus_9s6XKzkNRiz8i3"}, {"delinquent": False}),
               ("create_payment_intent", {"payment_method": cards[r % 3], "amount": 4900, "idempotency_key": _uuid_n(500 + r)},
                {"error": {"code": "card_declined"}})]
    assert _first_warning(tr) is None
    assert _first_warning(tr, ignore_arg_keys=["idempotency_key"]) == 18


def test_ten_digit_run_ids_starting_with_1_are_ids_and_eleven_digit_ones_are_not():
    # Limits: a fresh plain-number id of up to 11 digits isn't recognised,
    # except a 10-digit one starting with 1 (read as a unix time).
    def loop(make):
        tr = []
        for k in range(10):
            tr += [("dispatch", {"wf": "deploy"}, {"run_id": make(k)}), ("get_run", {"run_id": make(k)}, {"status": "failure"})]
        return tr

    assert _first_warning(loop(lambda k: 1764000000 + 7919 * k)) == 6
    assert _first_warning(loop(lambda k: 2764000000 + 7919 * k)) is None
    assert _first_warning(loop(lambda k: 19764000000 + 7919 * k)) is None
    for p in ("request_", "message_", "event_"):  # listed prefixes the README names
        assert _first_warning(loop(lambda k: f"{p}a1b2c{k}{k}{k}")) == 6, p
