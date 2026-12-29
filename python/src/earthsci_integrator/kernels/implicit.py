"""One step of the implicit methods (spec/methods.md §5 and §6).

`f(u, t)` is a leaf's right-hand side, as for the explicit methods, and `linear` gives its
Jacobian and the solver. Each step attempt forms one Jacobian and factors one matrix, both
at the start of the step, and every stage and iteration solves with those factors. A matrix
that cannot be factored, or a stage that does not converge, is reported in the result and
never raised. The attempt counts no work after such a failure.
"""

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from ..errors import UnsupportedError
from ..operators.interface import DocumentFault
from ..tableau import Tableau
from ..time_arithmetic import stage_time
from .controllers import Failure
from .explicit import RightHandSide, first_failed
from .linearized import Linearized, Work
from .newton import NewtonOptions, Stage, newton_stage
from .sums import add_up, terms


class ImplicitResult(NamedTuple):
    """The result of one step attempt."""

    u: jax.Array
    """The new state. It means nothing after a failure."""
    error: jax.Array | None
    """The error estimate per state, for a method that has one, if it was asked for."""
    failure: jax.Array
    """int32: a `Failure`."""
    work: Work
    fault: DocumentFault
    """The first check that failed in the step's evaluations, if any."""
    stages: jax.Array | None = None
    """[stages, states]: the state of each stage of a singly diagonally implicit method."""
    change: jax.Array | None = None
    """The change of the state in a linearized step."""


class PreviousStep(NamedTuple):
    """Where the last accepted step started, for BackwardEuler's error estimate."""

    known: jax.Array
    """bool: whether there is such a step. Without one the others mean nothing."""
    u: jax.Array
    t: jax.Array


class Factored(NamedTuple):
    """The factored matrix of a step, with which later steps of the same size may solve."""

    factors: Any
    usable: jax.Array
    """bool"""
    fault: DocumentFault
    """The first check that failed in forming the Jacobian, if any."""


def factor_step(
    linear: Linearized, u: jax.Array, t: jax.Array, h: jax.Array, gamma: float
) -> Factored:
    """Factor the matrix I / (h gamma) - J of a step of size `h` from the state `u` at `t`."""
    jacobian = linear.jac(u, t)
    factors, usable = linear.factor(jacobian.value, 1.0 / (h * gamma))
    return Factored(factors, jnp.all(usable), jacobian.fault)


class _Attempt:
    """A step attempt while its stages are written out one after another.

    It holds the factors of the step's matrix and collects the work, the failure and the
    first failed check. After one of the last two, nothing more is counted. With `kept`,
    it solves with an earlier step's factors and forms none.
    """

    def __init__(
        self,
        linear: Linearized,
        u: jax.Array,
        t: jax.Array,
        h: jax.Array,
        gamma: float,
        kept: Factored | None = None,
    ) -> None:
        self.linear, self.u, self.h, self.gamma = linear, u, h, gamma
        self.sigma = 1.0 / (h * gamma)
        made = factor_step(linear, u, t, h, gamma) if kept is None else kept
        self.factors, self.fault = made.factors, made.fault
        self.failure = jnp.where(made.usable, Failure.NONE, Failure.SINGULAR_MATRIX)
        formed = jnp.int64(kept is None)
        self.work = Work(jnp.int64(0), jacobians=formed, factorizations=formed)
        self.rate = jnp.float64(1.0)

    @property
    def goes_on(self) -> jax.Array:
        return (self.failure == Failure.NONE) & (self.fault.check < 0)

    def solve(self, b: jax.Array) -> jax.Array:
        """Solve with the matrix `sigma M - J`."""
        return self.linear.solve(self.factors, b)

    def evaluate(self, f: RightHandSide, u: jax.Array, t: jax.Array) -> jax.Array:
        """Return the right-hand side, and count the call."""
        evaluation, needed = f(u, t), self.goes_on
        check = jnp.where(needed, evaluation.fault.check, -1)
        self.fault = first_failed(self.fault, evaluation.fault._replace(check=check))
        self.work = self.work._replace(rhs=self.work.rhs + needed)
        return evaluation.value

    def solve_stage(
        self,
        f: RightHandSide,
        known: jax.Array,
        t: jax.Array,
        guess: jax.Array,
        newton: NewtonOptions,
    ) -> jax.Array:
        """Return z = h f(known + gamma z, t), found by Newton's method."""
        needed = self.goes_on
        stage = Stage(known, self.gamma, t, self.h, self.sigma, self.linear.of_differential)
        made = newton_stage(f, self.solve, stage, self.u, guess, self.rate, newton, needed=needed)
        self.rate = made.rate
        self.fault = first_failed(self.fault, made.fault)
        self.failure = jnp.where(needed & ~made.converged, Failure.NO_CONVERGENCE, self.failure)
        self.work = self.work._replace(
            rhs=self.work.rhs + made.iterations,
            newton_solves=self.work.newton_solves + needed,
            newton_iterations=self.work.newton_iterations + made.iterations,
        )
        if newton.correct is not None:
            return newton.correct(f, self.linear, stage, made.z)
        return made.z

    def result(self, u: jax.Array, error: jax.Array | None = None) -> ImplicitResult:
        return ImplicitResult(u, error, self.failure.astype(jnp.int32), self.work, self.fault)


# Singly diagonally implicit Runge-Kutta methods


def sdirk_step(
    tab: Tableau,
    f: RightHandSide,
    linear: Linearized,
    u: jax.Array,
    t: jax.Array,
    h: jax.Array,
    newton: NewtonOptions,
    *,
    want_error: bool = False,
    previous: PreviousStep | None = None,
) -> ImplicitResult:
    """Take one step of size `h` from the state `u` at the time `t`.

    The unknown of stage i is z_i = h K_i. An implicit stage starts from the unknown of the
    stage before it, and the first one from zero. `previous` is needed for the error
    estimate of BackwardEuler only. Without a previous step there is nothing to estimate from,
    and the error is zero where the new state is finite.
    """
    if tab.form != "sdirk" or tab.A is None or tab.b is None or tab.c is None:
        raise UnsupportedError(f"alg {tab.name!r} as a singly diagonally implicit method")
    attempt = _Attempt(linear, u, t, h, tab.A[-1][-1])
    z: list[jax.Array] = []
    states: list[jax.Array] = []
    guess = jnp.zeros_like(u)
    for i in range(tab.stages):
        if i == 0 and tab.explicit_first_stage:
            z.append(h * attempt.evaluate(f, u, t))
            states.append(u)
            continue
        known = add_up([u, *terms(tab.A[i], 1.0, z)])
        guess = attempt.solve_stage(f, known, stage_time(jnp, t, tab.c[i], h), guess, newton)
        z.append(guess)
        states.append(known + attempt.gamma * guess)
    new = add_up([u, *terms(tab.b, 1.0, z)])
    error = None
    if want_error and tab.error_estimate == "embedded_smoothed":
        assert tab.btilde is not None  # the estimate has them
        # In an algebraic row this sum is an increment of the unknown, and no error.
        raw = linear.of_differential(add_up(terms(tab.btilde, 1.0, z)))
        error = attempt.solve(raw * attempt.sigma)
    elif want_error:
        assert previous is not None and tab.divided_difference is not None
        error = _divided_difference(tab.divided_difference, previous, u, new, t, h)
    return attempt.result(new, error)._replace(stages=jnp.stack(states))


def _divided_difference(
    constant: float,
    previous: PreviousStep,
    u: jax.Array,
    new: jax.Array,
    t: jax.Array,
    h: jax.Array,
) -> jax.Array:
    """Return the error of a BackwardEuler step from the change of slope since the last."""
    across = (t + h) - previous.t
    # Without a previous step this can divide by zero, and the result is not used.
    change = (new - u) / (h * across) - (u - previous.u) / ((t - previous.t) * across)
    unknown = jnp.where(jnp.isfinite(new), 0.0, jnp.nan)
    return jnp.where(previous.known, constant * (h * h) * jnp.abs(change), unknown)


# One implicit stage after an explicit part


def theta_step(
    theta: float,
    f: RightHandSide,
    linear: Linearized | None,
    u: jax.Array,
    t: jax.Array,
    h: jax.Array,
    newton: NewtonOptions,
) -> ImplicitResult:
    """Take one step of the theta method, which weights the end of the step by `theta`.

    At `theta` 0 the step is explicit, and `linear` is not used.
    """
    if theta == 0.0:
        slope = f(u, t)
        work = Work(rhs=jnp.int64(1))
        return ImplicitResult(u + h * slope.value, None, jnp.int32(Failure.NONE), work, slope.fault)
    assert linear is not None
    attempt = _Attempt(linear, u, t, h, theta)
    known = u
    if theta != 1.0:
        known = u + (h * (1.0 - theta)) * attempt.evaluate(f, u, t)
    z = attempt.solve_stage(f, known, t + h, jnp.zeros_like(u), newton)
    return attempt.result(known + theta * z)


def imex_euler_step(
    explicit: RightHandSide | None,
    implicit: RightHandSide,
    linear: Linearized,
    u: jax.Array,
    t: jax.Array,
    h: jax.Array,
    newton: NewtonOptions,
) -> ImplicitResult:
    """Take one step of implicit-explicit Euler.

    `linear` belongs to the implicit part. `explicit` is `None` when every term is
    implicit.
    """
    attempt = _Attempt(linear, u, t, h, 1.0)
    known = u
    if explicit is not None:
        known = u + h * attempt.evaluate(explicit, u, t)
    z = attempt.solve_stage(implicit, known, t + h, jnp.zeros_like(u), newton)
    return attempt.result(known + z)


def linearized_step(
    parts: tuple[RightHandSide, ...],
    linear: Linearized,
    u: jax.Array,
    t: jax.Array,
    h: jax.Array,
    theta: float = 1.0,
    kept: Factored | None = None,
) -> ImplicitResult:
    """Take one linearly implicit step, with everything evaluated at the start of the step.

    It solves (I - h theta J) d = h f(u, t) for the change d of the state, where f is the
    sum of `parts` and `linear` gives J, the Jacobian of the implicit part. This is the
    linearized form of BackwardEuler, of the theta method, and of implicit-explicit Euler
    with its explicit part first.

    With `kept`, what `factor_step` returned for an earlier step of the same size and
    `theta`, it takes J from that step.
    """
    attempt = _Attempt(linear, u, t, h, theta, kept)
    slope = add_up([attempt.evaluate(part, u, t) for part in parts])
    change = attempt.solve(slope / theta)
    return attempt.result(u + change)._replace(change=change)
