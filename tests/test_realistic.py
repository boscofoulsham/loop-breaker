"""Default settings against realistic traces from the builder and five
independent reviews: no normal trace warned about, every loop caught, except
the cases documented in README Limits."""

import importlib.util
import sys
from pathlib import Path

import pytest

from realistic_traces import SETS, run, run_warn, table, threshold_table

NORMAL = {f"{label}: {name}": tr for label, normal, _ in SETS for name, tr in normal.items()}
LOOPS = {f"{label}: {name}": tr for label, _, loops in SETS for name, tr in loops.items()}

# Documented in README Limits: 14 polls straight after each other, no wait in
# between, and only a number (elapsed seconds) in the answer changes. That is
# exactly how a duplicate side effect with a new id each time looks
# ("issue #41", "issue #42"), so the exact-repeat cap flags the 10th call.
# A wait between polls clears it (tests/test_core.py).
DOCUMENTED = {
    "review 3: N17 poll a fine-tuning job whose status includes elapsed time, 14 polls": 10,
    # Documented in README Limits: tools whose answer doesn't show the change,
    # called back to back (a scroll that always answers the same, a move whose
    # answer changes only in a number), look like a poll and are flagged.
    "review 4: N25 browser agent scrolls a long feed 8 times (scroll answers the same; the page goes to the model), then extracts": 6,
    "review 4: N26 game agent walks north 12 squares; only the position changes": 10,
    # Documented in README Limits (polls): SQS long polling waits on the
    # server, so loop-breaker sees polls with no wait and the same empty
    # answer: the 6th empty poll in a row is flagged. The worker warns again
    # after later idle gaps, at most 3 warnings for one loop in a run.
    "review 5: N34 SQS worker: 120 long polls (WaitTimeSeconds=20), messages in bursts": 14,
    # Documented in README Limits: a batch keyed only by a time (Airflow's
    # daily logical dates are midnight datetimes) looks like a cycle.
    "review 5: N35 backfill a daily Airflow DAG for 10 days via the REST API": 6,
}
# Warnings over the whole run for the documented false positives (1 unless listed).
DOCUMENTED_WARNINGS = {"review 5: N34 SQS worker: 120 long polls (WaitTimeSeconds=20), messages in bursts": 3}

# A 5-call round (beyond the cycle rule's 2-4) is only caught by the
# exact-repeat cap, at its 6th round.
LONG_ROUNDS = {"review 4: L15 five-call round that never lands (TodoWrite, Read, Grep, Edit fails, test fails)": 30}

# Stuck, broken by a real fix, then stuck again on the same call: two stalls,
# two warnings (review4 M2).
TWO_STALLS = {
    "review 4: L13 same failing test run 8 times, a real fix, then stuck again for 40 runs",
    "review 5: L21 the same Edit/npm test cycle, a reset and real change, then the same cycle again",
}

# Documented in README Limits: a search that only adds filler words never
# matches itself and the answer never changes. Only no_progress_steps (off by
# default, because batches of different writes that answer "ok" look the
# same) catches it.
MISSED = {"review 2: L2 search that only adds filler words, always empty": 12}

# Also documented in README Limits, each with its way out (None: only the
# hard limits catch it). A call retried on its own with only a fresh
# idempotency key is new every time; ignore_arg_keys catches it. A re-run
# whose new id is a plain number is new every time.
MISSED_WITH = {
    "review 6: L42 Stripe: declined charge retried with only a fresh idempotency key": ({"ignore_arg_keys": ["idempotency_key"]}, 6),
    "review 6: L45 gh: re-dispatch a failing deploy; new 11-digit run id each time": ({}, None),
}


@pytest.mark.parametrize("name", list(NORMAL))
def test_normal_behaviour_is_never_stopped_by_default(name):
    stopped, _ = run_warn(NORMAL[name])
    assert stopped is None


@pytest.mark.parametrize("name", [n for n in NORMAL if n not in DOCUMENTED])
def test_normal_behaviour_gets_no_warning_and_is_not_stopped_in_stop_mode(name):
    assert run_warn(NORMAL[name]) == (None, 0)
    assert run(NORMAL[name]) is None


@pytest.mark.parametrize("name", list(DOCUMENTED))
def test_documented_false_positive_is_where_the_readme_says(name):
    assert run(NORMAL[name]) == DOCUMENTED[name]
    assert run_warn(NORMAL[name]) == (None, DOCUMENTED_WARNINGS.get(name, 1))


@pytest.mark.parametrize("name", list(MISSED))
def test_documented_miss_is_caught_only_with_no_progress_steps(name):
    assert run(LOOPS[name]) is None
    assert run(LOOPS[name], no_progress_steps=10) == MISSED[name]


@pytest.mark.parametrize("name", list(MISSED_WITH))
def test_documented_miss_and_its_way_out(name):
    assert run(LOOPS[name]) is None
    limits, caught = MISSED_WITH[name]
    assert run(LOOPS[name], **limits) == caught


@pytest.mark.parametrize("name", [n for n in LOOPS if n not in MISSED and n not in MISSED_WITH])
def test_loops_are_warned_about_by_default_and_stopped_in_stop_mode(name):
    blocked = run(LOOPS[name])
    assert blocked is not None
    if name in LONG_ROUNDS:
        assert blocked == LONG_ROUNDS[name]
    else:
        assert blocked <= 13  # cycles take 2-4 calls per round
    stopped, warned = run_warn(LOOPS[name])
    assert stopped is None and warned == (2 if name in TWO_STALLS else 1)  # one warning per stall


def test_table_matches_the_individual_runs():
    rows = {line.split("|")[1].strip(): [c.strip() for c in line.split("|")[2:-1]] for line in table().splitlines()[2:]}
    assert rows["**all**"][:4] == [str(len(NORMAL)), str(len(DOCUMENTED)), str(len(LOOPS)), str(len(LOOPS) - len(MISSED) - len(MISSED_WITH))]


def test_readme_tables_are_the_generated_ones():
    # The README's numbers come from running the traces; this keeps them in step.
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    assert table() in readme
    assert threshold_table() in readme


@pytest.mark.parametrize("name", list(NORMAL) + list(LOOPS))
def test_first_warning_is_exactly_where_stop_mode_stops(name):
    # What lets the README table use one column for both modes.
    from loop_breaker import Breaker

    trace = {**NORMAL, **LOOPS}[name]
    b = Breaker()
    for tool, args, result in trace:
        s = b.step(tool, args)
        if result is not None:
            b.record_result(result, s)
    first = b.warnings[0].step.index if b.warnings else None
    assert first == run(trace)


def test_review4_traces_are_an_exact_copy_of_the_review_file():
    path = Path(__file__).parent / "review" / "test_round4.py"
    if not path.exists():  # the sdist leaves tests/review out
        pytest.skip("tests/review not present")
    spec = importlib.util.spec_from_file_location("review_round4_copy_check", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from realistic_traces import REVIEW4_LOOPS, REVIEW4_NORMAL

    assert REVIEW4_NORMAL == mod.NORMAL4
    assert REVIEW4_LOOPS == mod.LOOPS4


def test_review5_traces_are_an_exact_copy_of_the_review_file():
    path = Path(__file__).parent / "review" / "test_round5.py"
    if not path.exists():  # the sdist leaves tests/review out
        pytest.skip("tests/review not present")
    sys.path.insert(0, str(path.parent))  # it imports its round-4 harness
    try:
        spec = importlib.util.spec_from_file_location("review_round5_copy_check", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(path.parent))
    from realistic_traces import REVIEW5_LOOPS, REVIEW5_NORMAL

    assert REVIEW5_NORMAL == mod.NORMAL5
    assert REVIEW5_LOOPS == mod.LOOPS5


def test_review6_traces_are_an_exact_copy_of_the_review_file():
    path = Path(__file__).parent / "review" / "test_round6.py"
    if not path.exists():  # the sdist leaves tests/review out
        pytest.skip("tests/review not present")
    sys.path.insert(0, str(path.parent))  # it imports its round-4 harness
    try:
        spec = importlib.util.spec_from_file_location("review_round6_copy_check", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(path.parent))
    from realistic_traces import REVIEW6_LOOPS, REVIEW6_NORMAL

    assert REVIEW6_NORMAL == mod.NORMAL6
    assert REVIEW6_LOOPS == mod.LOOPS6
