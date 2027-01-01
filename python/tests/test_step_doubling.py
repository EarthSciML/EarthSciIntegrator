"""Subcycles that choose their substeps from a tolerance, against a plain-Python walk.

A size comes from an error estimate, the difference of two nearly equal states, and from its
root. So the states agree to 1e-9 relative and the times to 1e-6. All counts, the evaluations of
rejected trials among them, are equal.
"""

from dataclasses import replace

import numpy as np
import pytest

from earthsci_integrator import ConfigError, UnsupportedError, replay, run
from earthsci_integrator.host.tape import MacroRecord, SubcycleRecord
from earthsci_integrator.problem import Capacities
from earthsci_integrator.schedule import (
    Control,
    FrozenOperator,
    ImexPartition,
    MapNode,
    SequenceNode,
    StrangNode,
    SubcycleNode,
    SubcycleTolerance,
)
from earthsci_integrator.tableau import tableau_names
from hand_built import Formula, with_operators
from interval_problem import CHOSEN, leaf_of, problem
from plain_run import spec_of
from plain_schedule import HeldTerm, PlainFailure
from test_chosen_intervals import COURANT, GROWTH, LIMITED, RELAX, compared, plain_of, sequence

BALANCE = MapNode(id="balance", operator="balance")
CLOSE = {"state_rtol": 1e-9, "time_rtol": 1e-6}


def doubled(child, *, node_id="parts", reltol=1e-3, abstol=1e-5, limits=(), **options):
    names = {"after", "resolution"}
    own = {name: options.pop(name) for name in names & options.keys()}
    tolerance = SubcycleTolerance(reltol=reltol, abstol=abstol, **options)
    return SubcycleNode(id=node_id, child=child, tolerance=tolerance, limits=limits, **own)


def spec_with(node, step=None, outputs=(0.5, 1.0), **options):
    given = {"step": step} if step else {}
    dt = None if step else 0.5
    return spec_of(
        problem(), node, (0.0, 1.0), dt, list(outputs), **given, **{"history": True, **options}
    )


def substeps_of(result):
    return [r.substeps for r in result.tape.records if isinstance(r, SubcycleRecord)]


def test_first_step_resets_each_invocation():
    child = leaf_of("own", "RK4", dt="step")
    parts = doubled(child, first_step=0.03125)
    result = compared(spec_with(sequence(parts)), **CLOSE)
    assert [steps[0][1] for steps in substeps_of(result)] == [0.015625, 0.015625]


@pytest.mark.parametrize("alg", tableau_names())
def test_a_leaf_of_one_step(alg):
    options = {"imex": ImexPartition(("main",), ("plain",))} if alg == "IMEXEuler" else {}
    # The first-order methods take many more substeps at the same tolerance.
    child = leaf_of("own", alg, dt="step", **options)
    result = compared(spec_with(sequence(doubled(child, reltol=1e-2, abstol=1e-3), RELAX)), **CLOSE)
    assert all(reason == "tolerance" for each in substeps_of(result) for _, _, reason in each)


@pytest.mark.parametrize(("alg", "dt"), [("Heun", 0.1), ("ROS2", None), ("TRBDF2", None)])
def test_rejected_trials_leave_nothing_but_their_work(alg, dt):
    """The rate turns on within an interval, where no trial before could see it."""
    late = HeldTerm(
        "late", np.array([0]), lambda xp, u, p, t, o: -u[:1] * xp.exp(-((t * 9 - 5) ** 4))
    )
    # At tighter tolerances the rounding of the first step sizes grows from step to step.
    loose = {"dt": dt, "control": Control(reltol=1e-3, abstol=1e-4)}
    child = leaf_of(
        "own", alg, "late", "feed", "pulse", frozen=(FrozenOperator("plain", 0.2),), **loose
    )
    spec = spec_with(sequence(doubled(child, reltol=1e-4, abstol=1e-6), RELAX))
    spec = replace(spec, problem=with_operators(spec.problem, late))
    result = compared(spec, **CLOSE)
    assert result.rhs_calls > 3 * result.accepted


@pytest.mark.parametrize("hold", [(), ("mix",)])
@pytest.mark.parametrize("dt", ["step", None, 0.03])
def test_values_held_over_a_trial(hold, dt):
    options = CHOSEN if dt is None else {"dt": dt}
    child = leaf_of("own", "ROS2", freeze=("mix",), **options)
    compared(spec_with(sequence(doubled(child, hold=hold))), **CLOSE)


def test_leading_children_limits_and_several_leaves():
    child = sequence(
        BALANCE,
        StrangNode(
            id="split",
            children=(leaf_of("one", "Heun", "feed", dt=0.02), leaf_of("two", "ROS2", dt="step")),
        ),
        MapNode(id="mixing", operator="mixing"),
        node_id="child",
    )
    parts = doubled(child, limits=(COURANT, GROWTH), resolution=0.005, after="balance")
    compared(spec_with(sequence(parts, leaf_of("slow", "Heun", "pulse"))), **CLOSE)


def test_macro_steps_that_limits_choose():
    inner = SubcycleNode(id="inner", n=2, child=leaf_of("own", "RK4", "pulse"))
    child = sequence(inner, leaf_of("two", "BackwardEuler"), node_id="child")
    node = StrangNode(id="root", children=(doubled(child, reltol=1e-2, abstol=1e-3), RELAX))
    compared(spec_with(node, LIMITED), **CLOSE)


def test_a_state_left_out_of_the_error():
    child = leaf_of("own", "Heun", "main", "feed", dt="step")
    with_all = compared(spec_with(sequence(doubled(child))), **CLOSE)
    without = compared(spec_with(sequence(doubled(child, uncontrolled=("y",)))), **CLOSE)
    assert substeps_of(with_all) != substeps_of(without)


def test_tolerances_by_state():
    child = leaf_of("own", "Heun", "main", "feed", dt="step")
    same = {"x": 1e-5, "y": 1e-5}
    by_state = run(spec_with(sequence(doubled(child, abstol=same))))
    assert substeps_of(by_state) == substeps_of(run(spec_with(sequence(doubled(child)))))


def test_an_error_that_does_not_vanish_ends_the_run():
    """A map that changes the state at each run gives halves another state however short."""
    child = sequence(leaf_of("own", "Heun"), RELAX, node_id="child")
    spec = spec_with(sequence(doubled(child)))
    result = run(spec)
    assert (result.retcode, result.failure.node) == ("DtLessThanMin", "parts")
    np.testing.assert_array_equal(result.final_state, spec.problem.u0)
    with pytest.raises(PlainFailure, match="DtLessThanMin"):
        plain_of(spec).run(0.0, 1.0)


def _overflows(xp, u, p, t, o):
    """Balances at 0.5, and is not finite a little above it."""
    return 1.0 - xp.exp(3000.0 * (u[:1] - 0.5))


@pytest.mark.parametrize("alg", ["Heun", "ROS2"])
def test_a_state_that_is_not_finite_rejects_the_trial(alg):
    """The leaf cannot shorten its step (spec/methods.md §18.3)."""
    overflows = HeldTerm("overflows", np.array([0]), _overflows)
    first, last = leaf_of("first", alg, "overflows"), leaf_of("last", "Heun", "feed")
    spec = spec_with(sequence(doubled(sequence(first, last, node_id="child"), abstol=1.0)))
    start = np.where(np.arange(spec.problem.u0.size) == 0, 0.0, spec.problem.u0)
    problem = replace(with_operators(spec.problem, overflows), u0=start)
    result = compared(replace(spec, problem=problem), **CLOSE)
    np.testing.assert_allclose(result.final_state[0], 0.5, atol=0.02)


def test_an_adaptive_leaf_leaves_nothing_to_the_trial():
    """It has shortened its own steps already, so its first failure ends the run."""
    failing = Formula("blow up", [0], lambda u, p, t: u[:1] * 0.0 + np.nan * (t > 0.6))
    spec = spec_with(sequence(doubled(leaf_of("own", "Heun", "blow up", **CHOSEN))))
    result = run(replace(spec, problem=with_operators(spec.problem, failing)))
    assert (result.retcode, result.failure.node) == ("Unstable", "own")
    # The leaf alone takes some 25 attempts to get there, and each other trial would as many.
    assert result.rhs_calls < 150


def test_a_first_step_that_cannot_be_halved():
    """The whole interval takes its place, as that of an estimate. At time 0 it can be."""
    child = leaf_of("own", "RK4", dt="step")
    spec = spec_with(sequence(doubled(child, first_step=1e-17)))
    result = compared(spec, **CLOSE)
    first, second = substeps_of(result)
    assert first[0][1] == 5e-18 and second[0][1] > 1e-3


def test_a_leaf_that_fails_in_every_trial_ends_the_run():
    """The failure is the leaf's, and not that of the trial that cannot be shorter."""
    failing = Formula("blow up", [0], lambda u, p, t: u[:1] * 0.0 + np.nan * (t > 0.5))
    child = leaf_of("own", "Heun", "blow up", dt="step")
    spec = spec_with(sequence(leaf_of("first", "Heun", "feed"), doubled(child)))
    result = run(replace(spec, problem=with_operators(spec.problem, failing)))
    assert result.failure.node == "own"
    assert (result.retcode, result.failure.macro_step) == ("Unstable", 1)
    np.testing.assert_array_equal(result.final_state, result.checkpoints[-1].u)
    assert result.final_time == 0.5
    assert len([r for r in result.tape.records if isinstance(r, MacroRecord)]) == 1


def test_a_full_buffer_loses_nothing():
    child = sequence(BALANCE, leaf_of("own", "ROS2", **CHOSEN), node_id="child")
    spec = spec_with(sequence(doubled(child), RELAX), outputs=[1.0])
    whole = run(spec)
    assert whole.succeeded
    small = Capacities(intervals=2, accepted_steps=2, macro_steps=3, checkpoints=2)
    with pytest.warns(RuntimeWarning, match="larger record buffers"):
        result = run(replace(spec, options=replace(spec.options, capacities=small)))
    assert result.tape == whole.tape
    np.testing.assert_array_equal(result.final_state, whole.final_state)


def test_the_program_does_not_depend_on_the_number_of_trials():
    counts = []
    for reltol in (1e-2, 1e-6):
        counted = Formula("counted", [0], lambda u, p, t: -u[:1] * (1.0 + t))
        node = sequence(doubled(leaf_of("own", "Heun", "counted", dt="step"), reltol=reltol))
        spec = spec_with(node)
        result = run(replace(spec, problem=with_operators(spec.problem, counted)))
        assert result.succeeded and result.compilations == 1
        counts.append((counted.traces, result.accepted))
    assert counts[0][0] == counts[1][0] and counts[0][1] < counts[1][1]


# Refusals


def test_what_a_tolerance_cannot_have():
    ros3 = leaf_of("own", "ROS3P", dt="step")
    for options, child, error, match in (
        ({"reuse_jacobian": True}, ros3, ConfigError, "reuse_jacobian needs ROS2"),
        ({"reuse_jacobian": "trial"}, ros3, UnsupportedError, "reuse_jacobian 'trial'"),
        ({"locate": ("mix",), "hold": ("mix",)}, ros3, ConfigError, "no switching functions"),
        ({"hold": ("other",)}, ros3, ConfigError, "no leaf of its child reads"),
        ({}, MapNode(id="relax", operator="relax"), ConfigError, "needs a leaf"),
    ):
        with pytest.raises(error, match=match):
            run(spec_with(SequenceNode(id="root", children=(doubled(child, **options),))))


def test_ros2_reuse_is_refused_until_the_runtime_caches_jacobians():
    child = leaf_of("own", "ROS2", dt="step")
    with pytest.raises(UnsupportedError, match="reuse_jacobian"):
        run(spec_with(sequence(doubled(child, reuse_jacobian=True))))


def test_replay_cannot_resample_a_trial_hold_after_an_earlier_leaf():
    child = sequence(
        leaf_of("first", "Heun", "plain", dt="step"),
        leaf_of("second", "Heun", "main", dt="step"),
        node_id="child",
    )
    spec = spec_with(sequence(doubled(child, hold=("mix",))))
    result = run(spec)
    assert result.succeeded
    with pytest.raises(UnsupportedError, match=r"tolerance\.hold sampled after another leaf"):
        replay(spec, result.tape)


def test_replay_cannot_resample_a_trial_hold_on_a_second_half_firing():
    # The first macro step caches main. In the second it fires only after the midpoint.
    child = leaf_of("own", "Heun", "plain", dt="step", frozen=(FrozenOperator("main", 0.9),))
    spec = spec_with(sequence(doubled(child, hold=("mix",), abstol=10.0)))
    result = run(spec)
    assert result.succeeded
    start, size, _ = substeps_of(result)[-1][-1]
    assert start < 0.9 < start + size
    with pytest.raises(UnsupportedError, match=r"tolerance\.hold.*periodic"):
        replay(spec, result.tape)
