"""The implicit methods, compared with steps in plain Python and with exact solutions.

A step agrees with the plain one to 1e-13, relative to the largest state: the matrices here
have condition numbers below 100, and a Newton iteration ends in both at the same iterate.
An error estimate is a sum of stage values that almost cancel, so it is compared to 1e-13 of
the states and not of itself.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator.kernels.controllers import Failure
from earthsci_integrator.kernels.implicit import (
    PreviousStep,
    imex_euler_step,
    linearized_step,
    sdirk_step,
    theta_step,
)
from earthsci_integrator.kernels.linear import DenseLU
from earthsci_integrator.kernels.linearized import Linearized
from earthsci_integrator.kernels.newton import NewtonOptions
from earthsci_integrator.kernels.norms import Tolerances, error_norm
from earthsci_integrator.operators.interface import DenseLayout, Evaluation, ok
from earthsci_integrator.tableau import tableau
from hand_built import failing
from plain_implicit import plain_one_stage, plain_sdirk_step

SDIRK = ("BackwardEuler", "TRBDF2", "SDIRK2", "Kvaerno3", "Kvaerno4")
T, H = jnp.float64(0.4), jnp.float64(0.15)
U = np.array([1.2, -0.7, 0.4])
ABSTOL, RELTOL = np.full(3, 1e-9), 1e-9


def push(xp, u, t):
    return xp.stack([0.3 * t * t + u[2], 0.0 * t - 0.1 * u[0], u[1] * u[1]])


def pull(xp, u, t):
    return xp.stack([-9.0 * u[0] + t, u[0] * u[1] - 4.0 * u[1], 2.0 * u[0] - u[2] ** 3])


def both(xp, u, t):
    return push(xp, u, t) + pull(xp, u, t)


def push_jacobian(u, t):
    return np.array([[0.0, 0.0, 1.0], [-0.1, 0.0, 0.0], [0.0, 2.0 * u[1], 0.0]])


def pull_jacobian(u, t):
    return np.array([[-9.0, 0.0, 0.0], [u[1], u[0] - 4.0, 0.0], [2.0, 0.0, -3.0 * u[2] ** 2]])


def both_jacobian(u, t):
    return push_jacobian(u, t) + pull_jacobian(u, t)


def plain(formula):
    return lambda u, t: formula(np, u, t)


def traced(formula):
    return lambda u, t: ok(formula(jnp, u, t))


def linear_of(jacobian, size=3):
    """Return the derivatives of a leaf whose Jacobian is `jacobian(u, t)`, never traced."""
    return Linearized(
        jac=lambda u, t: ok(jnp.asarray(jacobian(np.asarray(u), float(t)))),
        ft=None,
        layout=DenseLayout(np.arange(size)),
        solver=DenseLU(),
    )


def newton_of(size=3, *, adaptive=False, abstol=1e-9, reltol=1e-9):
    every = jnp.ones(size, bool)
    tolerances = Tolerances(jnp.full(size, abstol), jnp.float64(reltol), every, ~every)
    return NewtonOptions(lambda e, u, at: error_norm(e, u, at, tolerances), adaptive)


def assert_agrees(made, expected):
    assert made.failure == Failure.NONE
    assert not expected.failure
    assert made.fault.check == -1
    close = {"rtol": 0.0, "atol": 1e-13 * np.abs(expected.u).max()}
    np.testing.assert_allclose(made.u, expected.u, **close)
    if expected.error is not None:
        assert np.abs(expected.error).max() > 1e-6  # there is something to compare
        np.testing.assert_allclose(made.error, expected.error, **close)
    assert (made.work.rhs, made.work.newton_iterations) == (expected.rhs, expected.iterations)
    assert made.work.newton_solves == expected.solves
    assert (made.work.jacobians, made.work.factorizations) == (1, 1)


# One step


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("alg", SDIRK)
def test_a_step_of_every_method(alg, adaptive):
    earlier = (U + 0.02, 0.3)
    previous = PreviousStep(jnp.bool_(True), jnp.asarray(earlier[0]), jnp.float64(earlier[1]))
    made = sdirk_step(
        tableau(alg), traced(both), linear_of(both_jacobian), jnp.asarray(U), T, H,
        newton_of(adaptive=adaptive), want_error=adaptive, previous=previous,
    )  # fmt: skip
    expected = plain_sdirk_step(
        tableau(alg), plain(both), both_jacobian, U, 0.4, 0.15, (ABSTOL, RELTOL), adaptive, earlier
    )
    assert expected.iterations > 2 * expected.solves
    assert (made.error is None) == (expected.error is None)
    assert_agrees(made, expected)


@pytest.mark.parametrize("theta", [0.3, 0.5, 1.0])
def test_a_step_of_the_theta_method(theta):
    def explicit(u, t):
        return (0.15 * (1.0 - theta)) * both(np, u, t)

    made = theta_step(
        theta, traced(both), linear_of(both_jacobian), jnp.asarray(U), T, H, newton_of()
    )
    expected = plain_one_stage(
        None if theta == 1.0 else explicit, plain(both), both_jacobian, U, 0.4, 0.15,
        (ABSTOL, RELTOL), gamma=theta,
    )  # fmt: skip
    assert_agrees(made, expected)


def test_the_theta_method_with_no_implicit_part():
    made = theta_step(0.0, traced(both), None, jnp.asarray(U), T, H, newton_of())
    np.testing.assert_allclose(made.u, U + 0.15 * both(np, U, 0.4), rtol=1e-13)
    assert (made.work.rhs, made.work.jacobians, made.work.factorizations) == (1, 0, 0)


@pytest.mark.parametrize("split", [False, True])
def test_a_step_of_implicit_explicit_euler(split):
    explicit, implicit = (push, pull) if split else (None, both)
    jacobian = pull_jacobian if split else both_jacobian
    made = imex_euler_step(
        traced(explicit) if split else None, traced(implicit), linear_of(jacobian),
        jnp.asarray(U), T, H, newton_of(),
    )  # fmt: skip
    expected = plain_one_stage(
        (lambda u, t: 0.15 * push(np, u, t)) if split else None, plain(implicit), jacobian,
        U, 0.4, 0.15, (ABSTOL, RELTOL),
    )  # fmt: skip
    assert_agrees(made, expected)
    # The explicit part is evaluated at the start of the step and the other at its end.
    residual = made.u - U - 0.15 * pull(np, np.asarray(made.u), 0.55)
    if split:
        np.testing.assert_allclose(residual, 0.15 * push(np, U, 0.4), atol=1e-9)


@pytest.mark.parametrize(("theta", "split"), [(0.5, False), (1.0, False), (1.0, True)])
def test_a_linearized_step(theta, split):
    parts = (traced(push), traced(pull)) if split else (traced(both),)
    jacobian = pull_jacobian if split else both_jacobian
    made = linearized_step(parts, linear_of(jacobian), jnp.asarray(U), T, H, theta)
    change = np.linalg.solve(np.eye(3) - 0.15 * theta * jacobian(U, 0.4), 0.15 * both(np, U, 0.4))
    np.testing.assert_allclose(made.u, U + change, rtol=1e-13)
    assert made.work.rhs == len(parts)
    assert (made.work.jacobians, made.work.factorizations) == (1, 1)
    assert made.work.newton_iterations == 0


MATRIX = np.array([[-30.0, 2.0, 0.0], [1.0, -4.0, 0.5], [0.0, 3.0, -1.0]])


def affine(xp, u, t, rate=0.0):
    return xp.asarray(MATRIX) @ u + xp.asarray([1.0, -2.0, 0.5]) + rate * t


@pytest.mark.parametrize("theta", [0.5, 0.8, 1.0])
def test_linearized_steps_are_the_converged_ones_for_an_affine_right_hand_side(theta):
    """The first iteration is then exact and the second changes the last bits only."""
    linear, u = linear_of(lambda u, t: MATRIX), jnp.asarray(U)
    once = linearized_step((traced(affine),), linear, u, T, H, theta)
    converged = theta_step(theta, traced(affine), linear, u, T, H, newton_of())
    np.testing.assert_allclose(once.u, converged.u, rtol=1e-13)
    if theta == 1.0:
        euler = sdirk_step(tableau("BackwardEuler"), traced(affine), linear, u, T, H, newton_of())
        split = imex_euler_step(None, traced(affine), linear, u, T, H, newton_of())
        np.testing.assert_allclose(once.u, euler.u, rtol=1e-13)
        np.testing.assert_allclose(once.u, split.u, rtol=1e-13)


def test_linearized_steps_hold_the_time_at_the_start_of_the_step():
    """With a term c(t) the two differ by h (I - h J)^-1 (c(t + h) - c(t))."""

    def moving(xp, u, t):
        return affine(xp, u, t, rate=3.0)

    linear, u = linear_of(lambda u, t: MATRIX), jnp.asarray(U)
    once = linearized_step((traced(moving),), linear, u, T, H)
    converged = imex_euler_step(None, traced(moving), linear, u, T, H, newton_of())
    expected = 0.15 * np.linalg.solve(np.eye(3) - 0.15 * MATRIX, np.full(3, 3.0 * 0.15))
    np.testing.assert_allclose(converged.u - once.u, expected, rtol=1e-11)


# Order


def solve_smooth(step, rate, steps):
    """Return the largest error at t = 1 of `u' = rate (u - g(t)) + g'(t)` and a nonlinear state.

    The first state follows g(t) = cos t. The second is w' = -w^2, with w = 1 / (1 + t).
    """

    def f(xp, u, t):
        return xp.stack([rate * (u[0] - xp.cos(t)) - xp.sin(t), -u[1] * u[1]])

    def jacobian(u, t):
        return ok(jnp.stack([jnp.stack([rate, 0.0 * t]), jnp.stack([0.0 * t, -2.0 * u[1]])]))

    linear = Linearized(jacobian, None, DenseLayout(np.arange(2)), DenseLU())
    h = jnp.float64(1.0 / steps)

    def body(u, i):
        made = step(traced(f), linear, u, i * h, h, newton_of(2, abstol=1e-12, reltol=0.0))
        return made.u, made.failure

    end, failures = jax.jit(lambda: jax.lax.scan(body, jnp.ones(2), jnp.arange(steps) * 1.0))()
    assert not failures.any()
    return np.abs(end - np.array([np.cos(1.0), 0.5]))


def linearized_euler(f, linear, u, t, h, newton):
    return linearized_step((f,), linear, u, t, h)


METHODS = {
    **{
        alg: (partial(sdirk_step, tableau(alg)), order)
        for alg, order in zip(SDIRK, (1, 2, 2, 3, 4), strict=True)
    },
    "Theta at 0.5": (partial(theta_step, 0.5), 2),
    "Theta at 0.7": (partial(theta_step, 0.7), 1),
    "IMEXEuler": (partial(imex_euler_step, None), 1),
    "linearized BackwardEuler": (linearized_euler, 1),
}


@pytest.mark.parametrize("name", METHODS)
def test_the_order_without_stiffness(name):
    step, order = METHODS[name]
    coarse, fine = (solve_smooth(step, -1.0, steps) for steps in (20, 40))
    observed = np.log2(coarse.max() / fine.max())
    assert observed == pytest.approx(order, abs=0.3)


@pytest.mark.parametrize("name", [name for name in METHODS if name != "linearized BackwardEuler"])
def test_a_stiff_problem_at_steps_far_above_its_time_scale(name):
    """At h times the rate of 5e4 the methods stay stable and converge.

    The stiff state may lose order, down to the order of the stages, so only the nonlinear
    state is held to the order of the method. An explicit method would overflow.
    """
    step, order = METHODS[name]
    coarse, fine = (solve_smooth(step, -1e6, steps) for steps in (20, 40))
    assert np.log2(coarse[1] / fine[1]) == pytest.approx(order, abs=0.3)
    assert fine[0] < 1e-4
    assert fine[0] < 0.6 * coarse[0] or fine[0] < 1e-9


# Failures


def failing_step(kind, rate, f, newton, **options):
    linear, u = linear_of(lambda u, t: np.array([[rate]]), 1), jnp.ones(1)
    if kind == "theta":
        return theta_step(0.5, f, linear, u, T, 2.0 * H, newton)
    if kind == "imex":
        return imex_euler_step(f, f, linear, u, T, H, newton)
    return sdirk_step(tableau(kind), f, linear, u, T, H, newton, **options)


@pytest.mark.parametrize("kind", ["BackwardEuler", "TRBDF2", "theta", "imex"])
def test_a_singular_matrix_ends_the_attempt_before_its_first_stage(kind):
    gamma = tableau(kind).A[-1][-1] if kind in SDIRK else 1.0
    # The check would fail in every evaluation, and none is needed.
    f = lambda u, t: Evaluation(u, failing(t > 0.0))  # noqa: E731
    made = failing_step(kind, 1.0 / (H * gamma), f, newton_of(1))
    assert made.failure == Failure.SINGULAR_MATRIX
    assert (made.work.rhs, made.work.newton_iterations, made.work.newton_solves) == (0, 0, 0)
    assert (made.work.jacobians, made.work.factorizations) == (1, 1)
    assert made.fault.check == -1


@pytest.mark.parametrize("kind", ["BackwardEuler", "Kvaerno4", "theta", "imex"])
def test_a_stage_that_diverges_ends_the_attempt(kind):
    made = failing_step(kind, 0.0, traced(lambda xp, u, t: -100.0 * u), newton_of(1, reltol=0.0))
    assert made.failure == Failure.NO_CONVERGENCE
    # Each increment is over four times the one before, and no later stage is solved.
    explicit = kind != "BackwardEuler"
    assert (made.work.newton_solves, made.work.newton_iterations) == (1, 2)
    assert made.work.rhs == 2 + explicit


def test_a_failed_check_ends_the_attempt():
    f = lambda u, t: Evaluation(-u, failing(t > 0.42))  # noqa: E731
    made = failing_step("TRBDF2", -1.0, f, newton_of(1))
    assert (made.fault.document, made.fault.check, made.fault.element) == (1, 4, 7)
    assert (made.work.rhs, made.work.newton_solves) == (2, 1)


def test_the_first_step_has_no_divided_difference():
    unknown = PreviousStep(jnp.bool_(False), jnp.zeros(3), jnp.float64(0.0))
    made = sdirk_step(
        tableau("BackwardEuler"), traced(both), linear_of(both_jacobian), jnp.asarray(U),
        jnp.float64(0.0), H, newton_of(), want_error=True, previous=unknown,
    )  # fmt: skip
    np.testing.assert_array_equal(made.error, np.zeros(3))


def test_steps_under_vmap_are_the_steps_alone():
    """A lane agrees to 1e-13 with the step alone: batched solves may round differently."""

    def step(rate, h):
        linear = Linearized(
            jac=lambda u, t: ok(jnp.stack([jnp.stack([rate * 2.0 * u[0]])])),
            ft=None,
            layout=DenseLayout(np.arange(1)),
            solver=DenseLU(),
        )
        f = traced(lambda xp, u, t: rate * u * u)
        return sdirk_step(
            tableau("Kvaerno3"), f, linear, jnp.ones(1), T, h, newton_of(1), want_error=True
        )

    rates, sizes = jnp.array([-1e-9, -3.0, -60.0]), jnp.array([1e-3, 0.1, 0.9])
    together = jax.jit(jax.vmap(step))(rates, sizes)
    alone = [step(rate, h) for rate, h in zip(rates, sizes, strict=True)]
    assert len({int(result.work.rhs) for result in alone}) == 3
    for i, result in enumerate(alone):
        assert together.failure[i] == result.failure
        assert together.work.rhs[i] == result.work.rhs
        np.testing.assert_allclose(together.u[i], result.u, rtol=1e-13)
        np.testing.assert_allclose(together.error[i], result.error, atol=1e-13)
