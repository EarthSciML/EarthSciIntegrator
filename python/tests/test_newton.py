"""Newton's method for one stage, compared with plain Python iteration by iteration.

An iterate is compared at a relative tolerance of 1e-14 times the condition number of the
iteration's matrix: that is how much the solves of two implementations may differ, with
some fifty units in the last place for the evaluations and sums around them.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator.kernels import newton
from earthsci_integrator.kernels.linear import DenseLU
from earthsci_integrator.kernels.newton import NewtonOptions, Stage, newton_stage
from earthsci_integrator.kernels.norms import Tolerances, error_norm
from earthsci_integrator.operators.interface import Evaluation, ok
from hand_built import failing
from plain_implicit import plain_newton

GAMMA = 0.3


def tolerances_of(size, abstol, reltol=0.0):
    every = jnp.ones(size, bool)
    return Tolerances(jnp.full(size, abstol), jnp.float64(reltol), every, ~every)


def options_of(size, abstol, reltol=0.0, adaptive=False):
    tolerances = tolerances_of(size, abstol, reltol)
    return NewtonOptions(lambda e, u, at: error_norm(e, u, at, tolerances), adaptive)


def solve_stage(f, matrix, known, h, guess, options, *, rate=1.0, needed=True):
    solver = DenseLU()
    factors, _ = solver.factor(jnp.asarray(matrix))
    known = jnp.asarray(known)
    stage = Stage(known, GAMMA, jnp.float64(0.5), jnp.asarray(h), 1.0 / (h * GAMMA))
    return newton_stage(
        f, partial(solver.solve, factors), stage, known, jnp.asarray(guess),
        jnp.float64(rate), options, needed=needed,
    )  # fmt: skip


# Iterates


def reaction(xp, u, t):
    return xp.stack([-40.0 * u[0] * u[1] + t, 40.0 * u[0] * u[1] - 3.0 * u[1] ** 2, u[0] - u[2]])


def reaction_jacobian(u):
    a, b, _ = u
    return np.array([[-40.0 * b, -40.0 * a, 0.0], [40.0 * b, 40.0 * a - 6.0 * b, 0.0], [1, 0, -1]])


@pytest.mark.parametrize("adaptive", [False, True])
def test_every_iterate_is_that_of_the_plain_iteration(monkeypatch, adaptive):
    known, h = np.array([1.0, 0.4, 0.0]), 0.02
    matrix = np.eye(3) / (h * GAMMA) - reaction_jacobian(known)
    tolerances = (np.full(3, 1e-8), 1e-8)
    expected = plain_newton(
        lambda u, t: reaction(np, u, t), matrix, known, GAMMA, 0.5, h, known, np.zeros(3),
        1.0, tolerances, adaptive,
    )  # fmt: skip
    assert expected.converged and len(expected.iterates) >= 4
    rtol = 1e-14 * np.linalg.cond(matrix)
    options = options_of(3, 1e-8, 1e-8, adaptive)
    for m, iterate in enumerate(expected.iterates, start=1):
        monkeypatch.setattr(newton, "MOST_ITERATIONS", m)
        made = solve_stage(
            lambda u, t: ok(reaction(jnp, u, t)), matrix, known, h, np.zeros(3), options
        )
        assert made.iterations == m
        assert made.converged == (m == len(expected.iterates))
        np.testing.assert_allclose(made.z, iterate, rtol=rtol)
    # A rate is a quotient of increments, so it has the error of an increment, which is
    # that of the iterate over the size of the increment.
    np.testing.assert_allclose(made.rate, expected.rate, rtol=1e-3)
    # The next stage starts from it.
    np.testing.assert_allclose(
        made.z, h * reaction(np, known + GAMMA * np.asarray(made.z), 0.5), rtol=1e-8
    )


# Why an iteration ends
#
# For u' = a u + 1 the increments shrink by a factor that the matrix decides. With
# w = 1 - h gamma a and the matrix (w / (1 - ratio)) / (h gamma), each increment is `ratio`
# times the one before.


def linear_case(ratio, scale, *, adaptive=False, rate=1.0):
    """Return the runtime's and the plain result for increments that change by `ratio`."""
    a, h, known = -2.0, 0.1, np.array([1.0])
    matrix = np.array([[(1.0 - h * GAMMA * a) / (1.0 - ratio) / (h * GAMMA)]])
    expected = plain_newton(
        lambda u, t: a * u + 1.0, matrix, known, GAMMA, 0.5, h, known, np.zeros(1), rate,
        (np.array([scale]), 0.0), adaptive,
    )  # fmt: skip
    options = options_of(1, scale, adaptive=adaptive)
    made = solve_stage(
        lambda u, t: ok(a * u + 1.0), matrix, known, h, np.zeros(1), options, rate=rate
    )
    return made, expected


@pytest.mark.parametrize(
    ("case", "outcome", "iterations"),
    [
        ({"ratio": 0.0, "scale": 1e5}, "first", 1),
        ({"ratio": 0.5, "scale": 1e5}, "first", 1),
        ({"ratio": 0.1, "scale": 20.0, "adaptive": True, "rate": 0.2}, "rate", 1),
        ({"ratio": 0.1, "scale": 20.0, "adaptive": False, "rate": 0.2}, "rate", 2),
        ({"ratio": 0.1, "scale": 20.0, "adaptive": True}, "rate", 2),
        # A rate above 1 from the stage before must not pass for a small one.
        ({"ratio": 0.1, "scale": 20.0, "adaptive": True, "rate": 1.5}, "rate", 2),
        ({"ratio": 0.5, "scale": 1e-2}, "rate", 10),
        ({"ratio": -1.0, "scale": 1.0}, "limit", 2),
        ({"ratio": -1.0, "scale": 1e-3}, "rounding", 2),
        ({"ratio": -3.0, "scale": 1.0}, "diverged", 2),
        ({"ratio": -1.5, "scale": 1e-3}, "iterations", 10),
        ({"ratio": 0.95, "scale": 1e-3}, "iterations", 10),
    ],
)
def test_every_reason_to_end(case, outcome, iterations):
    made, expected = linear_case(**case)
    assert (expected.outcome, len(expected.iterates)) == (outcome, iterations)
    assert made.converged == expected.converged
    assert made.iterations == iterations
    np.testing.assert_allclose(made.z, expected.z, rtol=1e-14)
    np.testing.assert_allclose(made.rate, expected.rate, rtol=1e-12)


@pytest.mark.parametrize("ratio", [-1.0, -3.0])
def test_an_increment_that_ends_the_iteration_is_not_applied(ratio):
    made, expected = linear_case(ratio, 1.0)
    assert made.iterations == 2
    np.testing.assert_allclose(made.z, expected.iterates[0], rtol=1e-14)
    assert made.rate == 1.0  # nor does its rate count


@pytest.mark.parametrize("bad", [jnp.nan, jnp.inf])
def test_an_increment_that_is_not_finite(bad):
    options = options_of(1, 1.0)
    made = solve_stage(lambda u, t: ok(u * bad), np.eye(1), [1.0], 0.1, np.zeros(1), options)
    assert not made.converged
    assert made.iterations == 1
    assert made.z == 0.0


def test_a_failed_check_ends_the_iteration():
    def f(u, t):
        return Evaluation(-u, failing(u[0] < 0.99))

    made = solve_stage(f, np.eye(1) * 50.0, [1.0], 0.1, np.zeros(1), options_of(1, 1e-9))
    assert not made.converged
    assert made.iterations == 2  # the first one is at the start of the step
    assert (made.fault.document, made.fault.check, made.fault.element) == (1, 4, 7)


def test_a_stage_that_is_not_needed():
    options = options_of(1, 1.0)
    made = solve_stage(
        lambda u, t: ok(-u), np.eye(1), [1.0], 0.1, np.ones(1), options, needed=False
    )
    assert (made.iterations, made.converged) == (0, False)


# Many stages at once


def test_each_lane_takes_its_own_iterations():
    """A lane agrees with the stage alone to 1e-13: batched solves may round differently."""

    def one(stiffness, known, scale):
        jacobian = jnp.stack([jnp.stack([-stiffness, 0.0]), jnp.stack([stiffness, -1.0])])
        h = 0.2
        matrix = jnp.eye(2) / (h * GAMMA) - jacobian
        options = options_of(2, scale)

        def f(u, t):
            loss = stiffness * u[0] * (1.0 + 0.5 * u[1])
            return ok(jnp.stack([-loss, loss - u[1]]))

        return solve_stage(f, matrix, known, h, jnp.zeros(2), options)

    lanes = (
        jnp.array([1e-4, 3.0, 30.0]),
        jnp.array([[1.0, 0.0], [1.0, 0.1], [2.0, 9.0]]),
        jnp.array([1e3, 1e-6, 1e-6]),
    )
    together = jax.jit(jax.vmap(one))(*lanes)
    alone = [one(*(x[i] for x in lanes)) for i in range(3)]
    assert len({int(result.iterations) for result in alone}) == 3
    for i, result in enumerate(alone):
        assert together.iterations[i] == result.iterations
        assert together.converged[i] == result.converged
        np.testing.assert_allclose(together.z[i], result.z, rtol=1e-13)


def test_one_program_serves_any_number_of_iterations():
    traces = 0

    @jax.jit
    def program(scale):
        def f(u, t):
            nonlocal traces
            traces += 1
            return ok(-2.0 * u * u)

        return solve_stage(
            f, np.eye(1) * 40.0, [1.0], 0.1, np.zeros(1), options_of(1, scale)
        ).iterations

    counts = [int(program(scale)) for scale in (1e5, 1.0, 1e-6)]
    assert counts == sorted(set(counts))
    assert program._cache_size() == 1
    assert traces <= 2  # JAX may trace a loop's body twice, whatever the count
