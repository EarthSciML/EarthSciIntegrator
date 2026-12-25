"""Gradients of runs with the singly diagonally implicit methods, against three oracles.

`plain_adjoint.assert_gradient_is_right` states the oracles, and `implicit_gradients.SOLVED` the
tolerance for the first of them.
"""

from dataclasses import replace

import numpy as np
import pytest

from earthsci_integrator import RunError, gradient, run
from earthsci_integrator.adjoint import prepare
from earthsci_integrator.host.replay import clock_of_run
from implicit_gradients import (
    BLOCK_SOLVERS,
    CHOSEN,
    OVER,
    SOLVED,
    assert_solver_agrees_with_dense,
    assert_the_loop_agrees,
    one_leaf,
)
from plain_adjoint import assert_gradient_is_right
from test_implicit_methods import SDIRK


@pytest.mark.parametrize("over", OVER)
@pytest.mark.parametrize("problem", ["nonstiff", "stiff"])
@pytest.mark.parametrize("alg", SDIRK)
def test_fixed_steps(alg, problem, over):
    assert_gradient_is_right(one_leaf(problem, alg, over), SOLVED)


@pytest.mark.parametrize(("problem", "over"), [("nonstiff", "final"), ("stiff", "time")])
@pytest.mark.parametrize("alg", SDIRK)
def test_steps_that_the_leaf_chose(alg, problem, over):
    assert_gradient_is_right(one_leaf(problem, alg, over, chosen=True), SOLVED)


@pytest.mark.parametrize("alg", SDIRK)
@pytest.mark.parametrize("chosen", [False, True])
def test_the_replay_ends_every_iteration_where_the_run_did(alg, chosen):
    """The stages it keeps are the run's own, so the state it reaches is that of the run."""
    spec, sweep, *_ = prepare(one_leaf("stiff", alg, "final", chosen=chosen))
    forward = run(spec)
    sweep.begin(clock_of_run(spec, forward.tape), forward.checkpoints)
    last = next(sweep.backwards())
    # Both programs round alike, but not each sum in the same order.
    np.testing.assert_allclose(last.carry.u, forward.final_state, rtol=1e-14)


@pytest.mark.parametrize("solver", BLOCK_SOLVERS)
@pytest.mark.parametrize("alg", ["SDIRK2", "TRBDF2"])
def test_every_solver_agrees_with_dense(alg, solver):
    assert_solver_agrees_with_dense(BLOCK_SOLVERS[solver], alg)


@pytest.mark.parametrize("alg", SDIRK)
def test_stages_in_a_loop(alg):
    assert_the_loop_agrees(one_leaf("nonstiff", alg, "time"))


def test_a_singular_matrix_is_reported():
    """The run is that of an operator whose Jacobian the reverse sweep then finds changed."""
    spec, sweep, *_ = prepare(one_leaf("nonstiff", "TRBDF2", "final"))
    forward = run(spec)
    operator = spec.problem.operators["quadratic"]
    jac = operator.jac
    sweep.begin(clock_of_run(spec, forward.tape), forward.checkpoints)
    replayed = next(sweep.backwards())
    operator.jac = lambda *arguments: jac(*arguments)._replace(value=np.full((2, 2), np.nan))
    carry = sweep.take_back(sweep.cotangents(np.ones(2)), replayed)
    with pytest.raises(RunError, match="singular"):
        sweep.on_host(carry)


def test_the_iterations_do_not_change_the_gradient():
    """A stage that is solved less exactly moves the point of the derivative, and nothing else."""
    loose = one_leaf("stiff", "TRBDF2", "final", control=CHOSEN)
    node = loose.config.schedule
    tight = replace(node, control=replace(node.control, reltol=1e-12, abstol=1e-14))
    tight = replace(loose, config=replace(loose.config, schedule=tight))
    made, expected = gradient(loose), gradient(tight)
    assert abs(made.functional - expected.functional) <= 1e-4 * abs(expected.functional)
    np.testing.assert_allclose(made.u0, expected.u0, atol=1e-3 * np.max(np.abs(expected.u0)))
