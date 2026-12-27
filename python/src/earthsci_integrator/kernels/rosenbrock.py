"""One step of the Rosenbrock methods (spec/methods.md §4).

`f(u, t)` is the leaf's right-hand side, as for the explicit methods, and `linear` gives
its derivatives and the solver. Each step attempt forms one Jacobian and factors one
matrix, both at the start of the step. A matrix that cannot be factored is reported in
the result and never raised.
"""

from collections.abc import Callable, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from ..errors import UnsupportedError
from ..operators.interface import DocumentFault, Evaluation, no_document_fault
from ..tableau import Tableau
from ..time_arithmetic import stage_time
from .explicit import RightHandSide, first_failed
from .linearized import Linearized
from .sums import add_up, terms


class RosenbrockResult(NamedTuple):
    """The result of one step."""

    u: jax.Array
    """The new state, or the old one if the step's matrix could not be factored."""
    error: jax.Array | None
    """The error estimate per state. `None` unless it was asked for. NaN if the matrix
    could not be factored."""
    last_f: jax.Array | None
    """The right-hand side at the new state, for the next step to reuse. Only
    Rosenbrock23 computes it, and only for its error estimate."""
    stages: jax.Array
    """[stages, states]: the state of each stage, the first at the start of the step."""
    slopes: jax.Array
    """[stages, states]: the solution k of each stage."""
    usable: jax.Array
    """bool scalar: whether the matrix could be factored, in every cell. If not, the
    attempt counts no evaluation of the right-hand side, as none was needed."""
    finite: jax.Array
    """bool scalar: whether every element of `u` is finite."""
    fault: DocumentFault
    """The first check that failed in the step's evaluations, if any."""


class _Stages(NamedTuple):
    """What the two forms of the step return."""

    u: jax.Array
    error: jax.Array | None
    last_f: jax.Array | None
    stages: jax.Array
    slopes: jax.Array
    fault: DocumentFault


type _Solve = Callable[[jax.Array], jax.Array]


def rosenbrock_step(
    tab: Tableau,
    f: RightHandSide,
    linear: Linearized,
    u: jax.Array,
    t: jax.Array,
    h: jax.Array,
    *,
    first: Evaluation | None = None,
    want_error: bool = False,
    stage_loop: bool = False,
) -> RosenbrockResult:
    """Take one step of size `h` from the state `u` at the time `t`.

    `first` is the evaluation at `u` and `t` when it is already made. Only a method
    whose table has `first_same_as_last` takes it. With `stage_loop` the stages of the
    transformed form are the iterations of one device loop, which compiles the right-hand
    side and the solve once whatever the number of stages. Rosenbrock23 has no such form.
    """
    if tab.family != "rosenbrock":
        raise UnsupportedError(f"alg {tab.name!r} as a Rosenbrock method")
    # Rosenbrock23 has one diagonal coefficient, which its table calls d.
    gamma = tab.d if isinstance(tab.d, float) else tab.gamma
    assert gamma is not None  # both forms have it
    uses_ft = any(tab.d) if isinstance(tab.d, tuple) else True
    jacobian = linear.jac(u, t)
    fault, ft = jacobian.fault, None
    if uses_ft and linear.ft is not None:
        evaluation = linear.ft(u, t)
        ft, fault = evaluation.value, first_failed(fault, evaluation.fault)
    factors, usable = linear.factor(jacobian.value, jnp.float64(1.0) / (h * gamma))
    usable = jnp.all(usable)

    if linear.may_miss:
        f = _unchecked_at_nan(f)

    def solve(b: jax.Array) -> jax.Array:
        return linear.solve(factors, b)

    if tab.form == "rosenbrock23":
        made = _rosenbrock23(tab, f, solve, u, t, h, ft, first, want_error)
    else:
        made = _transformed(
            tab, f, solve, linear.of_differential, u, t, h, ft, want_error, stage_loop
        )
    # Without factors the stages mean nothing, and so do the checks that failed in them.
    in_stages = made.fault._replace(check=jnp.where(usable, made.fault.check, -1))
    new = jnp.where(usable, made.u, u)
    return RosenbrockResult(
        u=new,
        error=None if made.error is None else jnp.where(usable, made.error, jnp.nan),
        last_f=made.last_f,
        stages=made.stages,
        slopes=made.slopes,
        usable=usable,
        finite=jnp.all(jnp.isfinite(new)),
        fault=first_failed(fault, in_stages),
    )


def _unchecked_at_nan(f: RightHandSide) -> RightHandSide:
    """Return `f` without the checks that fail at a state with a NaN.

    Such a state follows from a linear solve that missed its tolerance, which rejects the attempt
    and does not end the run (spec/methods.md §4.5).
    """

    def evaluated(u: jax.Array, t: jax.Array) -> Evaluation:
        value, fault = f(u, t)
        check = jnp.where(jnp.any(jnp.isnan(u)), -1, fault.check)
        return Evaluation(value, fault._replace(check=check))

    return evaluated


def _transformed(
    tab: Tableau,
    f: RightHandSide,
    solve: _Solve,
    of_differential: _Solve,
    u: jax.Array,
    t: jax.Array,
    h: jax.Array,
    ft: jax.Array | None,
    want_error: bool,
    stage_loop: bool,
) -> _Stages:
    """Take the stages of the transformed form.

    Stage i solves for k_i with the right-hand side (f(U_i) + (h d_i) f_t) + s_i, where
    U_i = u + sum A_ij k_j and s_i = sum (C_ij / h) k_j over the stages before it. The rows of
    algebraic equations have no s_i, which `of_differential` leaves out.
    """
    matrix, coupling, c, d = tab.A, tab.C, tab.c, tab.d
    assert matrix and coupling and c and isinstance(d, tuple) and tab.b  # the form has them
    k: Sequence[jax.Array]
    states: Sequence[jax.Array]

    def over_h(w: jax.Array | float) -> jax.Array:
        return w / h

    def solve_stage(
        slope: jax.Array, d_i: jax.Array | float, coupled: list[jax.Array]
    ) -> jax.Array:
        if ft is not None:
            slope = add_up(
                [slope, *terms((d_i,) if isinstance(d_i, float) else d_i[None], h, [ft])]
            )
        return solve(slope + of_differential(add_up(coupled)) if coupled else slope)

    if stage_loop:
        rows, coupling_rows, times, weights = map(jnp.asarray, (matrix, coupling, c, d))
        repeated = jnp.asarray(tab.repeated_stages)

        def stage(i: jax.Array, done: tuple) -> tuple:
            states, k, slope, fault = done
            values = list(k)
            state = add_up([u, *terms(rows[i], 1.0, values)])

            def evaluated() -> tuple[jax.Array, DocumentFault]:
                evaluation = f(state, stage_time(jnp, t, times[i], h))
                return evaluation.value, first_failed(fault, evaluation.fault)

            slope, fault = lax.cond(repeated[i], lambda: (slope, fault), evaluated)
            new = solve_stage(slope, weights[i], terms(coupling_rows[i], over_h, values))
            return states.at[i].set(state), k.at[i].set(new), slope, fault

        empty = jnp.zeros((tab.stages, *u.shape), u.dtype)
        start = (empty, empty, jnp.zeros_like(u), no_document_fault())
        states, k, _, fault = lax.fori_loop(0, tab.stages, stage, start)
        k = list(k)
    else:
        states, k = [], []
        fault = no_document_fault()
        for i, repeats in enumerate(tab.repeated_stages):
            if repeats:
                states.append(states[-1])
            else:
                states.append(add_up([u, *terms(matrix[i], 1.0, k)]))
                evaluation = f(states[i], stage_time(jnp, t, c[i], h))
                slope, fault = evaluation.value, first_failed(fault, evaluation.fault)
            k.append(solve_stage(slope, d[i], terms(coupling[i], over_h, k)))
    error = None
    if want_error and tab.btilde is not None:
        error = add_up(terms(tab.btilde, 1.0, k))
    new = add_up([u, *terms(tab.b, 1.0, k)])
    return _Stages(new, error, None, jnp.asarray(states), jnp.asarray(k), fault)


def _rosenbrock23(
    tab: Tableau,
    f: RightHandSide,
    solve: _Solve,
    u: jax.Array,
    t: jax.Array,
    h: jax.Array,
    ft: jax.Array | None,
    first: Evaluation | None,
    want_error: bool,
) -> _Stages:
    """Take the two stages of Rosenbrock23, and the third solve for its error estimate.

    The factored matrix is that of the specification's W divided by h d, so each solution
    is multiplied by 1 / (h d).
    """
    assert isinstance(tab.d, float) and tab.c32 is not None  # the form has them
    size = h * tab.d
    sigma = 1.0 / size
    time_term = [] if ft is None else [size * ft]
    f0, fault = f(u, t) if first is None else first
    k1 = solve(add_up([f0, *time_term])) * sigma
    middle = u + (h / 2.0) * k1
    evaluation = f(middle, t + h / 2.0)
    f1, fault = evaluation.value, first_failed(fault, evaluation.fault)
    k2 = solve(f1 - k1) * sigma + k1
    new = u + h * k2
    error = last_f = None
    if want_error:
        end = f(new, t + h)
        last_f, fault = end.value, first_failed(fault, end.fault)
        third = (last_f - tab.c32 * (k2 - f1)) - 2.0 * (k1 - f0)
        k3 = solve(add_up([third, *time_term])) * sigma
        error = (h / 6.0) * ((k1 - 2.0 * k2) + k3)
    return _Stages(new, error, last_f, jnp.stack([u, middle]), jnp.stack([k1, k2]), fault)
