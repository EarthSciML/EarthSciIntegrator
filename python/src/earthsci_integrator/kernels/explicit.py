"""One step of the explicit methods (spec/methods.md §3).

`f(u, t)` is the leaf's right-hand side: the sum of its operators at the leaf's states,
with parameters and forcing already bound. It protects its own result, because it calls
operators through `numerics.call_operator`. `u` and every stage are arrays over the
leaf's states.

Each step has two forms, which agree to rounding. The stages are written out one after
another, or, with `stage_loop`, they are the iterations of one device loop. The loop
compiles the right-hand side once whatever the number of stages, but it reads and adds
the terms of zero coefficients too, and keeps every stage until the step ends.
"""

from collections.abc import Callable, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from ..errors import UnsupportedError
from ..operators.interface import DocumentFault, Evaluation, no_document_fault
from ..tableau import Matrix, Tableau
from ..time_arithmetic import stage_time
from .sums import add_up, terms

type RightHandSide = Callable[[jax.Array, jax.Array], Evaluation]


class ExplicitResult(NamedTuple):
    """The result of one step."""

    u: jax.Array
    """The new state."""
    error: jax.Array | None
    """The error estimate per state. `None` unless it was asked for and the method has an
    embedded one. RK4's estimate is made by `rk4_residuals`."""
    last_f: jax.Array | None
    """The right-hand side at the new state, when it is one of the method's stages, for
    the next step to reuse. `None` otherwise."""
    finite: jax.Array
    """bool scalar: whether every element of the new state is finite."""
    fault: DocumentFault
    """The first check that failed in the step's evaluations, if any."""
    stages: jax.Array
    """[stages, states]: the state of each stage, the first at the start of the step."""


def first_failed(earlier: DocumentFault, later: DocumentFault) -> DocumentFault:
    """Return the failed check of the earlier of two calls, or else of the later one."""
    failed = earlier.check >= 0
    return jax.tree.map(lambda a, b: jnp.where(failed, a, b), earlier, later)


def butcher_step(
    tab: Tableau,
    f: RightHandSide,
    u: jax.Array,
    stage_t: jax.Array,
    h: jax.Array,
    *,
    first: jax.Array | None = None,
    want_error: bool = False,
    stage_loop: bool = False,
) -> ExplicitResult:
    """Take one step of a method in Butcher form.

    `stage_t` holds the time of each stage. `first` is the first stage's right-hand side
    when it is already known. Sums run from `u` over ascending stages, each term formed
    as `(h * a) * k`, and a zero coefficient contributes nothing.
    """
    if tab.form != "butcher" or tab.A is None or tab.b is None:
        raise UnsupportedError(f"alg {tab.name!r} as an explicit method in Butcher form")
    matrix = tab.A
    k: Sequence[jax.Array]
    states: Sequence[jax.Array]
    if stage_loop:
        rows = jnp.asarray(matrix)

        def stage(i: jax.Array, done: tuple[jax.Array, jax.Array, DocumentFault]) -> tuple:
            states, values, fault = done
            state = add_up([u, *terms(rows[i], h, list(values))])
            evaluation = f(state, stage_t[i])
            fault = first_failed(fault, evaluation.fault)
            return states.at[i].set(state), values.at[i].set(evaluation.value), fault

        slopes = jnp.zeros((tab.stages, *u.shape), u.dtype)
        stacked = slopes.at[0].set(u)
        if first is not None:
            slopes = slopes.at[0].set(first)
        start = 0 if first is None else 1
        stacked, slopes, fault = lax.fori_loop(
            start, tab.stages, stage, (stacked, slopes, no_document_fault())
        )
        states, k = list(stacked), list(slopes)
    else:
        k = [] if first is None else [first]
        states = [] if first is None else [u]
        fault = no_document_fault()
        for i in range(len(k), tab.stages):
            states.append(add_up([u, *terms(matrix[i], h, k)]))
            evaluation = f(states[i], stage_t[i])
            k.append(evaluation.value)
            fault = first_failed(fault, evaluation.fault)
    new = add_up([u, *terms(tab.b, h, k)])
    error = None
    if want_error and tab.btilde is not None:
        error = add_up(terms(tab.btilde, h, k))
    last_is_end = tab.first_same_as_last and matrix[-1] == tab.b
    last_f = k[-1] if last_is_end else None
    return ExplicitResult(new, error, last_f, _all_finite(new), fault, jnp.asarray(states))


def shu_osher_step(
    tab: Tableau,
    f: RightHandSide,
    u: jax.Array,
    stage_t: jax.Array,
    h: jax.Array,
    *,
    first: jax.Array | None = None,
    want_error: bool = False,
    stage_loop: bool = False,
) -> ExplicitResult:
    """Take one step of a method in Shu–Osher form. The arguments are `butcher_step`'s."""
    if tab.form != "shu_osher" or tab.alpha is None or tab.beta is None:
        raise UnsupportedError(f"alg {tab.name!r} as an explicit method in Shu–Osher form")
    stages = tab.stages
    states: Sequence[jax.Array]
    slopes: Sequence[jax.Array]
    if stage_loop:
        alpha, beta = (jnp.asarray(_square(m, stages)) for m in (tab.alpha, tab.beta))

        def advance(i: jax.Array | int, y: jax.Array, k: jax.Array) -> jax.Array:
            summands = [*terms(alpha[i], 1.0, list(y)), *terms(beta[i], h, list(k))]
            return y.at[i + 1].set(add_up(summands))

        def stage(i: jax.Array, done: tuple[jax.Array, jax.Array, DocumentFault]) -> tuple:
            y, k, fault = done
            evaluation = f(y[i], stage_t[i])
            k = k.at[i].set(evaluation.value)
            return advance(i, y, k), k, first_failed(fault, evaluation.fault)

        y = jnp.zeros((stages + 1, *u.shape), u.dtype).at[0].set(u)
        k = jnp.zeros((stages, *u.shape), u.dtype)
        if first is not None:
            k = k.at[0].set(first)
            y = advance(0, y, k)
        start = 0 if first is None else 1
        y, k, fault = lax.fori_loop(start, stages, stage, (y, k, no_document_fault()))
        states, slopes = list(y), list(k)
    else:
        states = [u]
        slopes = [] if first is None else [first]
        fault = no_document_fault()
        for i in range(stages):
            if i == len(slopes):
                evaluation = f(states[i], stage_t[i])
                slopes.append(evaluation.value)
                fault = first_failed(fault, evaluation.fault)
            summands = [*terms(tab.alpha[i], 1.0, states), *terms(tab.beta[i], h, slopes)]
            states.append(add_up(summands))
    new = states[-1]
    error = None
    if want_error and (embedded := tab.embedded) is not None:
        other = [*terms(embedded.alpha, 1.0, states), *terms(embedded.beta, h, slopes)]
        error = embedded.scale * (add_up(other) - new)
    return ExplicitResult(new, error, None, _all_finite(new), fault, jnp.asarray(states[:-1]))


def rk4_residuals(
    tab: Tableau,
    f: RightHandSide,
    u: jax.Array,
    u_new: jax.Array,
    k1: jax.Array,
    t: jax.Array,
    h: jax.Array,
    end: Evaluation | None = None,
) -> Evaluation:
    """Return the residual at each point of `tab.residual_control.sigma`.

    `end` is the evaluation at `u_new` and `t + h`, when it is already known. The value has
    a leading axis over the points. The error of the step is the largest norm of the
    residuals times `tab.residual_control.scale` (spec/methods.md §3.2).
    """
    if tab.residual_control is None:
        raise UnsupportedError(f"the residual error estimate for alg {tab.name!r}")
    if end is None:
        end = f(u_new, t + h)
    fault = end.fault
    size = h.astype(u.dtype)
    hk1, hk5 = size * k1, size * end.value
    residuals = []
    for s in tab.residual_control.sigma:
        bracket = (1 - 2 * s) * (u_new - u) + (s - 1) * hk1 + s * hk5
        point = (1 - s) * u + s * u_new + s * (s - 1) * bracket
        inner = s * (3 * hk1 + 3 * hk5 + 6 * u - 6 * u_new)
        slope = k1 + s * (-4 * hk1 - 2 * hk5 - 6 * u + inner + 6 * u_new) / size
        evaluation = f(point, stage_time(jnp, t, s, h))
        fault = first_failed(fault, evaluation.fault)
        residuals.append(size * (evaluation.value - slope))
    return Evaluation(jnp.stack(residuals), fault)


def _square(triangle: Matrix, size: int) -> list[list[float]]:
    """Return a table's rows padded with zeros to a square matrix."""
    return [[*row, *[0.0] * (size - len(row))] for row in triangle]


def _all_finite(u: jax.Array) -> jax.Array:
    return jnp.all(jnp.isfinite(u))
