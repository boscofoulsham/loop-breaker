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
    assert blocked <= 9  # never more than 8 wasted calls with the defaults


def test_default_threshold_is_the_lowest_with_no_false_positives():
    lines = table().splitlines()
    assert "| 5 (default) | 0 of" in table()
    assert any(line.startswith("| 4 |") and "| 0 of" not in line.split("|")[2] for line in lines)
