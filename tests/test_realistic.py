"""Default settings against realistic traces: no normal trace stopped, every loop caught."""

import pytest

from realistic_traces import LOOPS, NORMAL, run, table


@pytest.mark.parametrize("name", list(NORMAL))
def test_normal_behaviour_is_not_stopped_by_default(name):
    assert run(NORMAL[name]) is None


@pytest.mark.parametrize("name", list(LOOPS))
def test_loops_are_stopped_by_default(name):
    blocked = run(LOOPS[name])
    assert blocked is not None
    assert blocked <= 13  # alternating cycles take two calls per counted repeat


def test_default_threshold_is_the_lowest_with_no_false_positives_on_both_sets():
    rows = {line.split("|")[1].strip(): [c.strip() for c in line.split("|")[2:-1]] for line in table().splitlines()[2:]}
    assert rows["6 (default)"][:3] == ["0", "0", "0"] and rows["6 (default)"][3] == "10"
    assert rows["5"][2] != "0"
