"""The modified Newton iteration for one implicit stage (spec/methods.md §5.2).

The iteration never raises and never branches in Python on a value. It reports a stage that
did not converge in its result. It combines values of different states only in the norm and
the linear solver it is given, so under `jax.vmap` each unit takes the iterations it would
take alone.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from ..operators.interface import DocumentFault, no_document_fault
from .explicit import RightHandSide
from .linearized import Linearized

MOST_ITERATIONS = 10
_FIRST_INCREMENT = 1e-5
"""The norm of the first increment below which one iteration is enough."""
KAPPA = 0.01
"""The bound on the estimated norm of the error that is left. The transposed systems of an
adjoint have it as a bound on the relative residual."""
_LARGEST_RATE = 2.0
_ROUNDING_LIMIT = 100.0 * float(jnp.finfo(jnp.float64).eps) ** 0.5
"""How close to 1 the rate must be for rounding alone to explain the increments."""


@dataclass(frozen=True)
class NewtonOptions:
    """How a leaf's Newton iterations measure an increment and decide that it is small."""

    norm: Callable[[jax.Array, jax.Array, jax.Array], jax.Array]
    """The scaled norm of an increment, given the increment, the state at the start of the
    step and the state of the stage."""
    adaptive: bool
    """Whether the leaf chooses its own steps. At a fixed step the rate is not trusted on
    the first iteration."""
    correct: "StageCorrection | None" = None
    """What replaces the end of every iteration. `None` leaves it as it is."""


class Stage(NamedTuple):
    """The equation z = h f(known + gamma z, t) of a stage, or 0 = h f in the rows of algebraic
    equations."""

    known: jax.Array
    """The part of the stage's state that does not depend on z."""
    gamma: float
    t: jax.Array
    h: jax.Array
    sigma: jax.Array
    """1 / (h gamma), the shift of the factored matrix."""
    of_differential: Callable[[jax.Array], jax.Array] = lambda z: z
    """Returns its argument with zeros in the rows of algebraic equations."""


type StageCorrection = Callable[[RightHandSide, Linearized | None, Stage, jax.Array], jax.Array]
"""Return the corrected stage increment given the right-hand side, its linearization,
the stage and the last iterate. The linearization is `None` for the equations 0 = f of a
`solve` node on its active set. Gradient checks differentiate the exact stage solution."""


class NewtonResult(NamedTuple):
    """Where the iteration for a stage ended."""

    z: jax.Array
    converged: jax.Array
    """bool. Without it `z` means nothing."""
    iterations: jax.Array
    """int32: the iterations, each with one evaluation and one solve."""
    rate: jax.Array
    """f64: the rate of convergence, from which the attempt's next stage starts."""
    fault: DocumentFault
    """The failed check that ended the iteration, if one did."""


class _State(NamedTuple):
    """What the loop carries."""

    z: jax.Array
    size: jax.Array
    """f64: the norm of the last increment."""
    rate: jax.Array
    iterations: jax.Array
    converged: jax.Array
    ended: jax.Array
    fault: DocumentFault


def newton_stage(
    f: RightHandSide,
    solve: Callable[[jax.Array], jax.Array],
    stage: Stage,
    u: jax.Array,
    guess: jax.Array,
    rate: jax.Array,
    options: NewtonOptions,
    *,
    needed: jax.Array | bool = True,
) -> NewtonResult:
    """Solve the equation of a stage for z, starting from `guess`.

    `solve` applies the inverse of `sigma M - J`, `u` is the state at the start of the step
    and `rate` is 1 for the first stage of an attempt and the rate of the stage before for
    the others. Unless `needed`, no iteration is made and the result has not converged.
    """
    known, gamma, t, h, sigma, of_differential = stage

    def keep_going(state: _State) -> jax.Array:
        return ~state.ended & (state.iterations < MOST_ITERATIONS)

    def iterate(state: _State) -> _State:
        at = known + gamma * state.z
        evaluation = f(at, t)
        increment = solve((h * evaluation.value - of_differential(state.z)) * sigma)
        size = options.norm(increment, u, at)

        first = state.iterations == 0
        rate = jnp.where(first, state.rate, jnp.maximum(0.3 * state.rate, size / state.size))
        # These tests come before the increment is applied, and in this order.
        finite = jnp.isfinite(size)
        at_limit = finite & ~first & (jnp.abs(rate - 1.0) <= _ROUNDING_LIMIT)
        diverged = ~finite | (~first & ~at_limit & (rate > _LARGEST_RATE))
        stopped = at_limit | diverged

        remaining = rate / (1.0 - rate)
        by_rate = (remaining >= 0.0) & (remaining * size < KAPPA)
        small = jnp.where(first, (size < _FIRST_INCREMENT) | (options.adaptive & by_rate), by_rate)
        failed_check = evaluation.fault.check >= 0
        converged = ~failed_check & jnp.where(stopped, at_limit & (size <= 1.0), small)
        return _State(
            z=jnp.where(stopped, state.z, state.z + increment),
            size=size,
            rate=jnp.where(stopped, state.rate, rate),
            iterations=state.iterations + 1,
            converged=converged,
            ended=converged | stopped | failed_check,
            fault=evaluation.fault,
        )

    start = _State(
        z=guess,
        size=jnp.float64(1.0),
        rate=rate,
        iterations=jnp.int32(0),
        converged=jnp.bool_(False),
        ended=~jnp.asarray(needed),
        fault=no_document_fault(),
    )
    end = lax.while_loop(keep_going, iterate, start)
    return NewtonResult(end.z, end.converged, end.iterations, end.rate, end.fault)
