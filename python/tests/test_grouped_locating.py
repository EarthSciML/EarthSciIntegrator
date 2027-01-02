"""Which regime switches a group locates (spec/methods.md §18.6), planned and run.

The regime of cell 2 turns on at t = 0.125, and every cell starts at its own number and grows by 1
while the regime that it reads is on. The counts are those of the Rust runtime's tests.
"""

from itertools import pairwise

import numpy as np
import pytest

import grouped_cases as cases
from earthsci_integrator.host.tape import LeafRecord
from grouped_cases import at, finished, groups_of, loaded, next_cell, op
from planner import needs_compiler, needs_planner

pytestmark = [needs_compiler, needs_planner]

ARM = op("ifelse", op("<", "t", 10.0), at("on"), at("on", 2))
READS = {
    "the next cell's": (cases.regime_of(at("on", next_cell(4))), [1], 1),
    "the next but one's": (cases.regime_of(at("on", next_cell(4, 2))), [], 0),
    "its own, held at the next cell": (cases.regime_of(at("on"), next_cell(4)), [2], 1),
    "that of cell 2": (cases.regime_of(at("on", 2)), [1, 2, 3, 4], 4),
    "its own": (cases.regime_of(at("on")), [2], 1),
    # Both arms of an `ifelse` count as read.
    "that of cell 2 in an arm not taken": (cases.regime_of(ARM), [2], 4),
    # A regime that no leaf holds: a group compares it at its own cell and where the regimes are
    # that the leaf reads.
    "its own, through another": (cases.regime_through("i", 0.5), [2], 1),
    "the next cell's, through another": (cases.regime_through(next_cell(4), 0.5), [1], 2),
    "its own, which changes nothing": (cases.regime_through("i", 5.0), [], 1),
    "the next cell's, which changes nothing": (cases.regime_through(next_cell(4), 5.0), [], 2),
}


@pytest.mark.parametrize("reads", READS)
def test_the_switches_that_a_group_locates(tmp_path, reads):
    case, growing, switches = READS[reads]
    result = finished(loaded(tmp_path, case))
    expected = np.arange(1.0, 5.0)
    expected[np.array(growing, int) - 1] += 1.875
    # A switch is located to a share 1e-4 of a trial, which is at most 0.25 long.
    np.testing.assert_allclose(result.final_state, expected, rtol=0, atol=2e-4)
    assert result.locations.switches == switches


def test_a_switch_ends_no_substep_of_another_group(tmp_path):
    """The groups that cross nothing take the steps that the limit gives them."""
    case, *_ = READS["its own"]
    result = finished(loaded(tmp_path, case))
    counts = groups_of(result)
    steps = [r.steps[0][1] for r in result.tape.records if isinstance(r, LeafRecord)]
    first = steps[: sum(counts[0])]
    places = np.cumsum([0, *counts[0]])
    each = [first[a:b] for a, b in pairwise(places)]
    assert each[0] == each[2] == each[3]
    assert each[1] != each[0]
