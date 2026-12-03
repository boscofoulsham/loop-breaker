"""Default settings against realistic traces from the builder and two
independent reviews: no normal trace warned about, every loop caught."""

import pytest

from realistic_traces import SETS, run, run_warn, table

NORMAL = {f"{label}: {name}": tr for label, normal, _ in SETS for name, tr in normal.items()}
LOOPS = {f"{label}: {name}": tr for label, _, loops in SETS for name, tr in loops.items()}

# Documented in README Limits: 14 polls straight after each other, no wait in
# between, and only a number (elapsed seconds) in the answer changes. That is
# exactly how a duplicate side effect with a new id each time looks
# ("issue #41", "issue #42"), so the exact-repeat cap flags the 10th call.
# A wait between polls clears it (tests/test_core.py).
DOCUMENTED = {"review 3: N17 poll a fine-tuning job whose status includes elapsed time, 14 polls": 10}

# Documented in README Limits: a search that only adds filler words never
# matches itself and the answer never changes. Only no_progress_steps (off by
# default, because batches of different writes that answer "ok" look the
# same) catches it.
MISSED = {"review 2: L2 search that only adds filler words, always empty": 12}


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
    assert run_warn(NORMAL[name]) == (None, 1)


@pytest.mark.parametrize("name", list(MISSED))
def test_documented_miss_is_caught_only_with_no_progress_steps(name):
    assert run(LOOPS[name]) is None
    assert run(LOOPS[name], no_progress_steps=10) == MISSED[name]


@pytest.mark.parametrize("name", [n for n in LOOPS if n not in MISSED])
def test_loops_are_warned_about_by_default_and_stopped_in_stop_mode(name):
    blocked = run(LOOPS[name])
    assert blocked is not None
    assert blocked <= 13  # alternating cycles take two calls per counted repeat
    stopped, warned = run_warn(LOOPS[name])
    assert stopped is None and warned == 1  # one warning per stuck loop


def test_table_matches_the_individual_runs():
    rows = {line.split("|")[1].strip(): [c.strip() for c in line.split("|")[2:-1]] for line in table().splitlines()[2:]}
    assert rows["**all**"][:4] == [str(len(NORMAL)), str(len(DOCUMENTED)), str(len(LOOPS)), str(len(LOOPS) - len(MISSED))]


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
