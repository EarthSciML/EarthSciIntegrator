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

from earthsci_integrator import run
from earthsci_integrator.host.tape import LeafRecord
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
from earthsci_integrator.problem import Problem, StateLayout
from earthsci_integrator.program.status import ReturnCode
from earthsci_integrator.schedule import Control, Domain, ImexPartition, LinsolveSpec, MacroStep
from earthsci_integrator.tableau import tableau
from hand_built import Formula, failing, leaf
from plain_control import plain_adaptive
from plain_implicit import plain_one_stage, plain_sdirk_step
from plain_run import spec_of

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


# Leaves
#
# A run is compared at 1e-12 per step taken, and the sizes a leaf chooses at 1e-8: an error
# estimate is a difference of stage values that are known to the rounding of a solution, so
# it has that error times the size of the states over its own.


def operator_of(name, formula, jacobian, check=None):
    """Return an operator over three states with a Jacobian written in NumPy or in JAX."""
    operator = Formula(name, [0, 1, 2], lambda u, p, t: formula(jnp, u, t), check)
    operator.jac = lambda u, p, t, forcing: ok(jacobian(u, t))
    operator.ft = None  # no implicit method reads it
    return operator


def push_operator():
    return operator_of("push", push, lambda u, t: _matrix(push_jacobian, u))


def pull_operator():
    return operator_of("pull", pull, lambda u, t: _matrix(pull_jacobian, u))


def _matrix(jacobian, u):
    """Return a Jacobian that `jacobian` writes in NumPy, which is affine in u but one entry."""
    zero = jacobian(np.zeros(3), 0.0)
    matrix = jnp.asarray(zero)
    for i, unit in enumerate(np.eye(3)):
        matrix = matrix + (jacobian(unit, 0.0) - zero) * u[i]
    if jacobian is pull_jacobian:
        matrix = matrix.at[2, 2].set(-3.0 * u[2] ** 2)
    return matrix


def split_run(alg, tspan, *, dt=None, outputs=None, operators=None, u0=U, **options):
    """Return the result of a leaf over the two operators, at fixed steps if `dt` is given."""
    operators = operators or (push_operator(), pull_operator())
    problem = Problem(
        name="three",
        layout=StateLayout.of({"x": (), "y": (), "z": ()}),
        u0=np.array(u0),
        param_names=(),
        p=np.zeros(0),
        tspan=tspan,
        operators={operator.name: operator for operator in operators},
    )
    names = [operator.name for operator in operators]
    options = {"control": Control(abstol=1e-9, reltol=1e-9), **options}
    node = leaf("root", *names, alg=alg, dt=dt, linsolve=LinsolveSpec(kind="dense_lu"), **options)
    step = MacroStep(dt=None if dt is None else tspan[1] - tspan[0])
    # The tape has no place for the clips of a leaf.
    history = node.domain.on_violation != "clip"
    return run(spec_of(problem, node, tspan, None, outputs, step=step, history=history))


def leaf_steps(result):
    records = [record for record in result.tape.records if isinstance(record, LeafRecord)]
    return [step for record in records for step in record.steps]


@pytest.mark.parametrize("alg", SDIRK)
def test_fixed_steps_of_a_leaf(alg):
    result = split_run(alg, (0.0, 0.5), dt=0.125)
    u, rhs = U, 0
    for i in range(4):
        step = plain_sdirk_step(
            tableau(alg), plain(both), both_jacobian, u, 0.125 * i, 0.125, (ABSTOL, RELTOL)
        )
        u, rhs = step.u, rhs + step.rhs
    assert result.succeeded
    np.testing.assert_allclose(result.states[-1], u, rtol=4e-12)
    assert (result.accepted, result.rejected) == (4, 0)
    assert (result.rhs_calls, result.jacobians, result.factorizations) == (rhs, 4, 4)


@pytest.mark.parametrize("linearized", [False, True])
@pytest.mark.parametrize(
    ("alg", "options"),
    [
        ("Theta", {"theta": 0.5}),
        ("Theta", {"theta": 0.0}),
        ("BackwardEuler", {}),
        ("IMEXEuler", {"imex": ImexPartition(("push",), ("pull",))}),
        ("IMEXEuler", {"imex": ImexPartition((), ("pull", "push"))}),
    ],
    ids=["Theta", "explicit Theta", "BackwardEuler", "split IMEXEuler", "whole IMEXEuler"],
)
def test_fixed_steps_of_the_methods_with_one_stage(alg, options, linearized):
    h, theta = 0.125, options.get("theta", 1.0)
    split = "imex" in options and bool(options["imex"].explicit)
    implicit_solve = "linearized" if linearized else "converged"
    result = split_run(alg, (0.0, 0.5), dt=h, implicit_solve=implicit_solve, **options)
    jacobian = pull_jacobian if split else both_jacobian
    implicit = pull if split else both

    def explicit(u, t):
        return h * push(np, u, t) if split else (h * (1.0 - theta)) * both(np, u, t)

    u, rhs = U, 0
    for t in h * np.arange(4):
        if theta == 0.0:
            u, rhs = u + h * both(np, u, t), rhs + 1
        elif linearized:
            matrix = np.eye(3) - h * theta * jacobian(u, t)
            u, rhs = u + np.linalg.solve(matrix, h * both(np, u, t)), rhs + 1 + split
        else:
            step = plain_one_stage(
                explicit if split or theta != 1.0 else None, plain(implicit), jacobian,
                u, t, h, (ABSTOL, RELTOL), gamma=theta,
            )  # fmt: skip
            u, rhs = step.u, rhs + step.rhs
    assert result.succeeded
    np.testing.assert_allclose(result.states[-1], u, rtol=4e-12)
    solves = 4 if theta else 0
    assert (result.rhs_calls, result.jacobians, result.factorizations) == (rhs, solves, solves)


def plain_leaf(
    alg, stops, f=both, jacobian=both_jacobian, *, u0=U, abstol=1e-9, reltol=1e-9, **options
):
    """Return the plain integration of a leaf that chooses its own steps."""
    tolerances = (np.full(3, abstol), reltol)

    def step(u, t, h, previous):
        return plain_sdirk_step(
            tableau(alg), plain(f), jacobian, u, t, h, tolerances, True, previous
        )

    return plain_adaptive(
        alg, plain(f), np.array(u0), 0.0, list(stops), implicit=step, abstol=abstol, reltol=reltol,
        **options,
    )  # fmt: skip


def assert_follows(result, expected):
    assert result.succeeded
    assert min(abs(error - 1.0) for error in expected.errors if error != 1.0) > 1e-6
    assert (result.accepted, result.rejected) == (len(expected.steps), expected.rejected)
    assert result.rhs_calls == expected.rhs
    attempts = result.accepted + result.rejected
    assert (result.jacobians, result.factorizations) == (attempts, attempts)
    if result.tape is not None:
        steps = [step[:2] for step in expected.steps]
        np.testing.assert_allclose(leaf_steps(result), steps, rtol=1e-8)
    np.testing.assert_allclose(result.states[-1], expected.states[-1], rtol=1e-9)


@pytest.mark.parametrize("alg", SDIRK)
def test_a_leaf_that_chooses_its_own_steps(alg):
    reltol = 1e-4
    control = Control(abstol=1e-9, reltol=reltol, dt0=0.3)
    stops = [0.25, 1.0]
    result = split_run(alg, (0.0, 1.0), outputs=stops, control=control)
    expected = plain_leaf(alg, stops, reltol=reltol, dt0=0.3)
    assert expected.rejected > 0
    assert_follows(result, expected)


def test_the_first_step_of_backward_euler_is_accepted_whatever_its_error():
    control = Control(abstol=1e-9, reltol=1e-3, dt0=0.4)
    result = split_run("BackwardEuler", (0.0, 1.0), control=control)
    expected = plain_leaf("BackwardEuler", [1.0], reltol=1e-3, dt0=0.4)
    assert expected.errors[0] == 1.0
    assert expected.steps[0] == (0.0, 0.4, 0)
    assert expected.rejected > 0
    assert_follows(result, expected)


def falling(xp, u, t):
    return xp.stack([0.0 * t - 1.0, -2.0 * u[1] + u[0], 0.5 * u[1] - u[2]])


FALLING = np.array([[0.0, 0.0, 0.0], [1.0, -2.0, 0.0], [0.0, 0.5, -1.0]])


def test_backward_euler_remembers_the_last_step_after_its_state_was_clipped():
    """The estimate then uses the clipped state as the start of the step (spec/methods.md §5.5)."""
    operator = operator_of("falling", falling, lambda u, t: jnp.asarray(FALLING))
    start = [0.3, 0.2, 0.1]
    result = split_run(
        "BackwardEuler", (0.0, 1.0), operators=(operator,), u0=start,
        control=Control(abstol=0.02, reltol=1e-2, dt0=0.05),
        domain=Domain(nonnegative="all", on_violation="clip"),
    )  # fmt: skip
    expected = plain_leaf(
        "BackwardEuler", [1.0], falling, lambda u, t: FALLING, u0=start, abstol=0.02, reltol=1e-2,
        dt0=0.05, clip=True, nonnegative=True,
    )  # fmt: skip
    assert sum(state[0] == 0.0 for state in expected.states) > 2
    assert expected.errors.count(1.0) == 1
    assert_follows(result, expected)


def steep(xp, u, t):
    return xp.stack([-200.0 * t * u[0], -u[1], u[0] - u[2]])


def steep_jacobian(xp, u, t):
    zero = 0.0 * t
    one = zero + 1.0
    rows = [[-200.0 * t, zero, zero], [zero, -one, zero], [one, zero, -one]]
    return xp.stack([xp.stack(row) for row in rows])


def test_a_stage_that_does_not_converge_halves_the_step():
    """The Jacobian is zero at the start, and the first stages lie where it is not."""
    operator = operator_of("steep", steep, lambda u, t: steep_jacobian(jnp, u, t))
    control = Control(abstol=1e-9, reltol=1e-4, dt0=0.5)
    result = split_run("TRBDF2", (0.0, 0.5), operators=(operator,), control=control)

    def jacobian(u, t):
        return steep_jacobian(np, u, t)

    first = plain_sdirk_step(
        tableau("TRBDF2"), plain(steep), jacobian, U, 0.0, 0.5, (ABSTOL, 1e-4), adaptive=True
    )
    assert first.failure == "newton"
    assert_follows(result, plain_leaf("TRBDF2", [0.5], steep, jacobian, reltol=1e-4, dt0=0.5))


RATE = 8.0


def growing(xp, u, t):
    return RATE * u


def growing_run(alg, **options):
    operator = operator_of("growing", growing, lambda u, t: RATE * jnp.eye(3))
    return split_run(alg, (0.0, 1.0), operators=(operator,), **options)


@pytest.mark.parametrize("alg", ["BackwardEuler", "Kvaerno3"])
def test_a_singular_matrix_rejects_a_step(alg):
    h = 1.0 / (RATE * tableau(alg).A[-1][-1])
    control = Control(abstol=1e-9, reltol=1e-3, dt0=h, dtmax=h)
    result = growing_run(alg, control=control)
    expected = plain_leaf(
        alg, [1.0], growing, lambda u, t: RATE * np.eye(3), reltol=1e-3, dt0=h, dtmax=h
    )
    assert expected.steps[0][2] > 0
    assert_follows(result, expected)


def test_failures_at_a_fixed_step_end_the_run():
    singular = growing_run("BackwardEuler", dt=0.125)
    assert singular.retcode == ReturnCode.Unstable.name
    assert singular.accepted == 0
    operator = operator_of("growing", growing, lambda u, t: 0.0 * jnp.eye(3))
    diverging = split_run("BackwardEuler", (0.0, 1.0), dt=0.5, operators=(operator,))
    assert diverging.retcode == ReturnCode.ConvergenceFailure.name
    assert diverging.accepted == 0


def test_a_program_does_not_grow_with_the_steps():
    """The number of traces of the right-hand side is that of the stages alone."""

    def traces(steps):
        operator = pull_operator()
        split_run("Kvaerno4", (0.0, 1.0), dt=1.0 / steps, operators=(operator,))
        return operator.traces

    assert traces(2) == traces(16)
