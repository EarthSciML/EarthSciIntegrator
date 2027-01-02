"""The rule by which runs of different compiled programs agree (spec/device.md §15)."""

from dataclasses import replace

import numpy as np
import pytest

from earthsci_integrator import Failure, replay, run
from earthsci_integrator.conformance.agreement import (
    default_rtol,
    invariance_agreement,
    replay_agreement,
    scaled_difference,
)
from earthsci_integrator.host.tape import LeafRecord, Tape
from recorded_runs import recorded_spec


@pytest.fixture(scope="module")
def runs():
    """A run that keeps its accepted states, and its replay. Both have states of size 1."""
    spec = recorded_spec("rosenbrock, constant jacobian", accepted_states=True)
    recorded = run(spec)
    assert recorded.succeeded and recorded.rejected > 0
    return recorded, replay(spec, recorded.tape)


def scaled(made, size=1.0):
    """Return a run whose every state component has a largest absolute value of `size`."""
    states = [made.accepted_states, made.states, *(c.u[None] for c in made.checkpoints)]
    largest = np.max(np.abs(np.concatenate(states)), axis=0) / size
    return replace(
        made,
        states=made.states / largest,
        final_state=made.final_state / largest,
        accepted_states=made.accepted_states / largest,
        checkpoints=tuple(replace(c, u=c.u / largest) for c in made.checkpoints),
    )


def moved(made, field, by, row=-1):
    """Return a run with the first component of one of its states moved."""
    states = getattr(made, field).copy()
    states[row, 0] += by
    return replace(made, **{field: states})


def with_step(made, *, rejected=0, longer=False, retcode=None):
    """Return a run in which a leaf's first step differs, or its count or its code."""
    records = list(made.tape.records)
    k = next(k for k, r in enumerate(records) if isinstance(r, LeafRecord))
    record = records[k]
    (t, h), *rest = record.steps
    steps = ((t, float(np.nextafter(h, 1.0)) if longer else h), *rest)
    records[k] = replace(
        record,
        steps=steps,
        rejected=record.rejected + rejected,
        retcode=retcode or record.retcode,
    )
    return replace(made, tape=Tape(tuple(records)), rejected=made.rejected + rejected)


def test_a_replay_agrees_with_its_run(runs):
    recorded, again = runs
    found = replay_agreement(recorded, again)
    assert found.passed, found.problems
    assert found.rtol == 1e-9 and found.largest < 1e-12
    assert recorded.accepted_states.shape[0] == recorded.accepted
    assert again.rejected == recorded.rejected


@pytest.mark.parametrize("field", ["accepted_states", "states"])
def test_a_replay_that_differs_by_1e_8_fails(runs, field):
    """In binary64, where a component's largest absolute value is 1."""
    recorded = scaled(runs[0])
    assert replay_agreement(recorded, recorded).largest == 0.0
    for row in (0, 1, -1):
        for difference, passes in ((1e-8, False), (1e-10, True)):
            again = moved(recorded, field, difference, row)
            assert replay_agreement(recorded, again).passed == passes
            assert replay_agreement(again, recorded).passed == passes


def test_a_replay_follows_the_tape(runs):
    recorded = runs[0]
    for other in (with_step(recorded, rejected=1), with_step(recorded, longer=True)):
        assert not replay_agreement(recorded, other).passed
    assert not replay_agreement(recorded, replace(recorded, rejected=0)).passed


def test_programs_that_take_the_same_steps(runs):
    first = scaled(runs[0])
    assert invariance_agreement(first, first).passed
    assert not invariance_agreement(first, moved(first, "states", 1e-8)).passed
    assert invariance_agreement(first, moved(first, "states", 1e-10)).passed


def test_a_difference_passes_with_another_rejection(runs):
    """An attempt more, after which the leaf took another step, explains 1e-8 but not 1e-3."""
    first = scaled(runs[0])
    second = with_step(moved(first, "states", 1e-8), rejected=1, longer=True)
    found = invariance_agreement(first, second)
    assert found.passed and found.rtol == 1e-4
    (counts,) = found.counts
    assert f"{first.tape.records[0].rejected}" in counts and "rejected" in counts
    assert not invariance_agreement(first, second, rtol_steps_differ=1e-9).passed
    assert not invariance_agreement(first, moved(second, "states", 1e-3)).passed


def test_another_code_fails_all_the_same(runs):
    first = scaled(runs[0])
    second = with_step(moved(first, "states", 1e-8), rejected=1, longer=True)
    assert not invariance_agreement(first, replace(second, retcode="MaxIters")).passed
    of_a_leaf = with_step(second, retcode="MaxIters")
    assert "return codes" in invariance_agreement(first, of_a_leaf).problems[0]


def test_another_count_alone_explains_nothing(runs):
    """A count that differs while every step is the same is an error of the count."""
    first = scaled(runs[0])
    second = with_step(moved(first, "states", 1e-8), rejected=1)
    found = invariance_agreement(first, second)
    assert found.rtol == 1e-9 and len(found.problems) == 2
    assert not invariance_agreement(first, with_step(first, rejected=1)).passed


def test_what_failed_and_the_times_are_compared_exactly(runs):
    first = runs[0]
    failure = Failure(
        code="Failure", node="a", macro_step=1, time=0.1, message="", document="d", check=1, unit=2
    )
    failed = replace(first, retcode="Failure", failure=failure)
    later = replace(failed, failure=replace(failure, time=0.1 + 1e-12))
    assert invariance_agreement(failed, later).passed
    for change in ({"node": "b"}, {"unit": 3}, {"check": 2}, {"document": "e"}):
        other = replace(failed, failure=replace(failure, **change))
        assert not invariance_agreement(failed, other).passed
        assert not replay_agreement(failed, other).passed
    times = first.times.copy()
    times[-1] = np.nextafter(times[-1], 0.0)
    assert not invariance_agreement(first, replace(first, times=times)).passed


def test_the_scale_of_a_component():
    x = np.array([[1.0, 0.0, 1e-3], [100.0, 0.0, 1e-3]])
    for change, passes in (
        ([[5e-8, 0.0, 0.0]], True),  # 100 is the scale at both times
        ([[2e-7, 0.0, 0.0]], False),
        ([[0.0, 0.0, 1e-11]], False),  # each component has its own
        ([[0.0, 5e-324, 0.0]], False),  # zero throughout must be zero
        ([[np.nan, 0.0, 0.0]], False),
    ):
        y = x + np.vstack([change, np.zeros((1, 3))])
        assert scaled_difference(x, y, 1e-9)[0] == scaled_difference(y, x, 1e-9)[0] == passes
    assert not scaled_difference(np.full((1, 1), np.inf), np.full((1, 1), np.inf), 1e-9)[0]
    assert not scaled_difference(x, x[:1], 1e-9)[0]
    assert (default_rtol(np.float64), default_rtol(np.float32)) == (1e-9, 1e-5)


def test_a_run_that_kept_too_little_is_not_compared(runs):
    recorded = runs[0]
    with pytest.raises(ValueError, match="accepted states"):
        replay_agreement(replace(recorded, accepted_states=None), recorded)
    with pytest.raises(ValueError, match="no history"):
        invariance_agreement(recorded, replace(recorded, tape=None))
