"""Attempts of a `solve` node that fail, and each action it can recover with.

The iterations and the evaluations of every attempt are compared exactly with those of the same
attempts in plain NumPy, and a root to 1e-12, relative to its largest element or 1.
"""

from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

import plain_solve as plain
from agree import assert_agree
from earthsci_integrator.host.driver import run
from earthsci_integrator.operators.interface import BlockDiagonalLayout, ok
from earthsci_integrator.operators.toy_algebraic import ToyObserveds
from earthsci_integrator.schedule import (
    AlternateMethod,
    Newton,
    PseudoTransient,
    Relax,
    RevertWarmStart,
    ScaleParameter,
    SequenceNode,
    Underrelax,
)
from hand_built import Formula, failing, leaf
from solve_cases import (
    BLOCK,
    DENSE,
    SPARSE,
    TOLERANCE,
    algebraic,
    assert_same_work,
    equations_of,
    solve,
    solve_node,
    spec_of,
)

LIMITS = {"tolerance": TOLERANCE, "maxiter": 60}


def close(found, expected):
    np.testing.assert_allclose(
        found, expected, rtol=0, atol=1e-12 * max(1, np.max(np.abs(expected)))
    )


def arctangent(start):
    """Newton's method diverges from further than 1.39 from the root 0.5."""
    return algebraic(
        lambda z, p: -jnp.arctan(z - 0.5),
        lambda z, p: jnp.diag(-1.0 / (1.0 + jnp.square(z - 0.5))),
        [start],
    )


def parabola(level, start=1.0):
    """0 = p - 1 - z^2, which has no root below p = 1."""
    return algebraic(
        lambda z, p: p[0] - 1.0 - z * z, lambda z, p: jnp.diag(-2.0 * z), [start], p=[level]
    )


def attempts(problem, *starts_and_steps, counts=None, **options):
    """Make plain attempts until one converges, and return its root and all of their work."""
    equations = equations_of(problem)
    if counts is not None:
        equations.counts = counts
    for start, step in starts_and_steps:
        try:
            z, iterations, _ = plain.solved(
                equations, np.asarray(start, float), step, **{**LIMITS, **options}
            )
        except plain.Failed:
            continue
        return z, iterations, equations.counts
    return None, None, equations.counts


def assert_failed(result, problem):
    assert result.retcode == "SolveFailure"
    assert result.failure.node == "root"
    np.testing.assert_array_equal(result.final_state, problem.u0)
    assert result.recoveries == ()


@pytest.mark.parametrize("scope", ["global", "block"])
def test_an_attempt_that_does_not_converge_fails(scope):
    problem = arctangent(3.0)
    assert_failed(solve(problem, iteration=Newton(), step_scope=scope), problem)
    # One iteration fewer than it needs is not enough either.
    needs = attempts(arctangent(1.0), ([1.0], plain.newton()))[1]
    assert solve(arctangent(1.0), iteration=Newton(), maxiter=needs).succeeded
    problem = arctangent(1.0)
    assert_failed(solve(problem, iteration=Newton(), maxiter=needs - 1), problem)


@pytest.mark.parametrize("linsolve", [DENSE, BLOCK, SPARSE], ids=lambda spec: spec.kind)
@pytest.mark.parametrize("scope", ["global", "block"])
def test_a_singular_jacobian_fails_unless_the_step_is_shifted(scope, linsolve):
    """0 = 1 - z^2 in two cells, one of which starts where the derivative is zero."""
    problem = algebraic(
        lambda z, p: 1.0 - z * z,
        lambda z, p: (-2.0 * z)[None, None],
        [0.5, 0.0],
        layout=BlockDiagonalLayout(np.arange(2), cells=2, block_size=1),
    )
    options = {"linsolve": linsolve, "step_scope": scope}
    assert_failed(solve(problem, iteration=Newton(), **options), problem)
    result = solve(problem, iteration=PseudoTransient(dt0=0.1), **options)
    by_cell = linsolve is not DENSE
    equations = equations_of(problem, by_cell=by_cell)
    z, iterations, _ = plain.solved(
        equations,
        problem.u0,
        plain.pseudo_time(dt0=0.1),
        by_block=scope == "block",
        tolerance=TOLERANCE,
        maxiter=100,
    )
    assert result.tape.records[0].iterations == iterations
    assert_same_work(result, equations.counts)
    close(result.final_state, z)


def test_a_residual_that_is_not_a_number_stops_a_step_or_shortens_it():
    """From z = 3 the step for 0 = -log z reaches a negative z."""
    problem = algebraic(lambda z, p: -jnp.log(z), lambda z, p: jnp.diag(-1.0 / z), [3.0])
    assert_failed(solve(problem, iteration=Newton()), problem)
    result = solve(problem, iteration=Newton(), linesearch="backtracking")
    with np.errstate(invalid="ignore"):
        z, iterations, counts = attempts(problem, ([3.0], plain.newton(backtracking=True)))
    assert result.tape.records[0].iterations == iterations
    assert_same_work(result, counts)
    close(result.final_state, z)


# Recovery


def assert_recovered(result, z, iterations, counts, actions):
    assert result.succeeded, result.failure
    (recovery,) = result.recoveries
    assert (recovery.path, recovery.iterations) == ("0/root", iterations)
    assert recovery.actions == actions
    record = result.tape.records[0]
    assert (record.recover, record.iterations) == (actions, iterations)
    assert_same_work(result, counts)
    close(result.final_state, z)


def test_a_failed_solve_recovers_with_shorter_steps():
    problem = arctangent(2.0)
    result = solve(problem, iteration=Newton(), maxiter=60, recover=(Underrelax(0.5),))
    expected = attempts(problem, ([2.0], plain.newton()), ([2.0], plain.newton(omega=0.5)))
    assert_recovered(result, *expected, ("underrelax",))


def test_a_failed_solve_recovers_with_another_method():
    problem = arctangent(3.0)
    other = AlternateMethod(iteration=PseudoTransient(dt0=0.5), linesearch="none", maxiter=60)
    result = solve(problem, iteration=Newton(), maxiter=60, recover=(other,))
    expected = attempts(problem, ([3.0], plain.newton()), ([3.0], plain.pseudo_time(dt0=0.5)))
    assert_recovered(result, *expected, ("method",))


def test_another_method_solves_the_blocks_of_the_linear_solver():
    """A relaxation with a `group` stops each group on its own. The Newton steps that recover
    from it take the node's `linsolve`, whose blocks are the cells and join the groups."""
    level = np.array([3.0, 1.0, 2.0, 0.5])

    def value(z, p):
        a, b = z.reshape(2, 2)
        x, y = level.reshape(2, 2)
        return jnp.concatenate([x - a - a**3 - b, y - 2.0 * b + a])

    def derivative(z, p):
        a, one = z[:2], jnp.ones(2)
        return jnp.stack([jnp.stack([-1.0 - 3.0 * a**2, -one]), jnp.stack([one, -2.0 * one])])

    problem = algebraic(
        value,
        derivative,
        np.zeros(4),
        layout=BlockDiagonalLayout(np.arange(4), cells=2, block_size=2),
        observeds=ToyObserveds(sizes={"room": 4}, values=lambda z, p: {"room": 0.0 * z + 1e-3}),
    )
    result = solve(
        problem,
        iteration=Relax(capacity={"z": "room"}, group=("i",), group_dims={"z": (1,)}),
        linsolve=BLOCK,
        maxiter=3,
        recover=(AlternateMethod(iteration=Newton(), linesearch="none", maxiter=60),),
    )
    equations = equations_of(problem, by_cell=True)
    z, iterations, _ = plain.solved(equations, np.zeros(4), plain.newton(), **LIMITS)
    (recovery,) = result.recoveries
    assert (recovery.actions, recovery.iterations) == (("method",), iterations)
    close(result.final_state, z)


def test_a_residual_beside_a_large_unknown_is_not_lost():
    """0 = -atan(z - 0.5) from z = 3.5, by Newton's method without a line search or bounds,
    diverges: |z| more than squares in each iteration, and |G| tends to pi / 2.

    Where |z| is above 2^53 |G|, z + G rounds to z. The residual z - mid(l, z + G, u), evaluated
    as it is written, is then 0, and a runtime that tests it reports convergence far from the
    root. The solve must fail, whatever the tolerance.
    """
    z, literal = 3.5, np.inf
    while literal > TOLERANCE:
        g = -np.arctan(z - 0.5)
        literal = abs(z - np.minimum(np.maximum(z + g, -np.inf), np.inf))
        z += g * (1.0 + (z - 0.5) ** 2) if literal > TOLERANCE else 0.0
    assert abs(z) > 1e16
    assert abs(g) > 1.57
    result = solve(arctangent(3.5), iteration=Newton(), maxiter=60)
    assert result.retcode == "SolveFailure"
    np.testing.assert_array_equal(result.final_state, [3.5])


def test_a_failed_solve_recovers_with_a_scaled_parameter():
    """Two doublings of 0.3 pass 1. The parameter of the run keeps its value."""
    problem = parabola(0.3)
    options = {"iteration": PseudoTransient(dt0=0.1), "maxiter": 60}
    result = solve(problem, recover=(ScaleParameter("p0", 2.0, max=4),), **options)
    counts = equations_of(problem).counts
    for level in (0.3, 0.6, 1.2):
        z, iterations, _ = attempts(
            parabola(level), ([1.0], plain.pseudo_time(dt0=0.1)), counts=counts
        )
    assert_recovered(result, z, iterations, counts, ("scale_param",) * 2)
    np.testing.assert_array_equal(result.checkpoints[-1].p, problem.p)
    # One doubling is not enough.
    assert_failed(solve(problem, recover=(ScaleParameter("p0", 2.0),), **options), problem)


def kicked(problem, rate):
    """Return the problem with an operator that moves its unknown at a constant rate."""
    kick = Formula("kick", [0], lambda u, p, t: jnp.full(1, rate))
    return replace(problem, operators={**problem.operators, "kick": kick})


def kicked_solve(problem, **method):
    node = SequenceNode(
        id="both",
        children=(leaf("kick", "kick", alg="ForwardEuler"), solve_node(problem, **method)),
    )
    return run(spec_of(problem, node))


def test_a_failed_solve_recovers_from_the_initial_values():
    base = arctangent(1.0)
    problem = kicked(base, 4.0)
    options = {"iteration": Newton(), "maxiter": 60}
    result = kicked_solve(problem, recover=(RevertWarmStart(),), **options)
    z, iterations, counts = attempts(base, ([5.0], plain.newton()), ([1.0], plain.newton()))
    assert result.recoveries[0].actions == ("revert_warm_start",)
    assert result.tape.records[1].iterations == iterations
    assert_same_work(result, counts)
    close(result.final_state, z)
    # A node that starts there anyway does not fail.
    started = kicked_solve(problem, warm_start="initial", **options)
    assert started.succeeded and started.recoveries == ()
    assert_agree(started.final_state, result.final_state)


def test_actions_are_tried_in_order_until_one_converges():
    problem = arctangent(40.0)
    damped = AlternateMethod(iteration=Newton(), linesearch="backtracking", maxiter=60)
    ladder = (Underrelax(0.9), RevertWarmStart(), damped, Underrelax(0.1))
    result = solve(problem, iteration=Newton(), maxiter=60, recover=ladder)
    expected = attempts(
        problem,
        ([40.0], plain.newton()),
        ([40.0], plain.newton(omega=0.9)),
        ([40.0], plain.newton()),
        ([40.0], plain.newton(backtracking=True)),
    )
    assert_recovered(result, *expected, ("underrelax", "revert_warm_start", "method"))


def test_the_node_fails_when_no_action_helps():
    problem = parabola(0.5)
    ladder = (Underrelax(0.5), RevertWarmStart(), ScaleParameter("p0", 1.1, max=2))
    result = solve(problem, iteration=PseudoTransient(dt0=0.1), maxiter=20, recover=ladder)
    assert_failed(result, problem)
    assert "'root'" in result.failure.message


# What is wrong before the first attempt


@pytest.mark.parametrize(
    "options, bounds, message",
    [
        ({"scale": {"z": "p0"}}, {}, "scale of 'z' at element 0 is not positive"),
        ({}, {"z": (1.0, "p0")}, "lower bound of 'z' at element 0 exceeds its upper bound"),
    ],
)
def test_bounds_and_scales_that_make_no_sense_are_named(options, bounds, message):
    problem = algebraic(
        lambda z, p: 1.0 - z, lambda z, p: -jnp.eye(1), [0.0], p=[-1.0], bounds=bounds
    )
    result = solve(problem, iteration=Newton(), **options)
    assert_failed(result, problem)
    assert message in result.failure.message


class Checked:
    """An operator whose document check fails where `fails(u)`, with a finite wrong value."""

    reads, depends_on_t, linear_in_u = None, False, False

    def __init__(self, operator, fails):
        self.operator, self.fails = operator, fails
        self.name, self.layout, self.writes = operator.name, operator.layout, operator.writes
        self.jac, self.ft = operator.jac, operator.ft

    def rhs(self, u, p, t, forcing):
        failed = self.fails(u)
        value = jnp.where(failed, 0.0, self.operator.value(u, p, {}))
        return ok(value)._replace(fault=failing(failed))


def square_root(fails):
    """0 = 4 - z^2 from z = 1, where Newton's first step ends at 2.5."""
    problem = algebraic(lambda z, p: 4.0 - z * z, lambda z, p: jnp.diag(-2.0 * z), [1.0])
    checked = Checked(problem.operators["g"], fails)
    return problem, replace(problem, operators={"g": checked}, documents=("one", "two"))


def test_a_check_that_fails_in_every_attempt_ends_the_run():
    problem, checked = square_root(lambda u: u[0] > 1.5)
    result = solve(checked, iteration=Newton(), recover=(Underrelax(0.9),))
    assert result.retcode not in ("Success", "SolveFailure")
    assert (result.failure.document, result.failure.node) == ("two", "root")
    np.testing.assert_array_equal(result.final_state, problem.u0)


def test_an_attempt_recovers_from_a_failed_check():
    _, checked = square_root(lambda u: u[0] > 2.2)
    result = solve(checked, iteration=Newton(), maxiter=60, recover=(Underrelax(0.5),))
    assert result.succeeded and result.recoveries[0].actions == ("underrelax",)
    # The tolerance of the residual over its derivative at the root.
    np.testing.assert_allclose(result.final_state, 2.0, rtol=0, atol=TOLERANCE / 4 + 1e-15)


def test_a_line_search_passes_over_a_failed_check():
    _, checked = square_root(lambda u: u[0] > 2.2)
    result = solve(checked, iteration=Newton(), linesearch="backtracking")
    assert result.succeeded and result.recoveries == ()
    np.testing.assert_allclose(result.final_state, 2.0, rtol=0, atol=TOLERANCE / 4 + 1e-15)
