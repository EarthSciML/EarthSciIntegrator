"""Row scaling by powers of two, and the retry on the matrix as it was given.

Rows in different units make partial pivoting compare magnitudes that mean nothing, so
every matrix is factored with its rows scaled. Scaling can itself take a value out of the
range of the numbers. Each cell in which it did is then solved again without scaling
(spec/methods.md §4.2, "Row equilibration").

The retry is a device loop of at most one pass, whose condition is whether any cell needs
it. A cell that does not need it keeps its result by a select, so its value never depends
on another cell. Without a failure the retry costs one test. A conditional would do the
same for one matrix, but under `jax.vmap` it becomes a select that always computes both
sides, while a loop still makes no pass when nothing needs one.
"""

from collections.abc import Callable
from typing import Any, NamedTuple, Protocol

import jax
import jax.numpy as jnp
from jax import lax

from ...numerics import protected
from . import elimination
from .elimination import Elimination, smallest_normal

# The exponents of the smallest and the largest power of two that are normal in binary64.
_LOWEST, _HIGHEST = -1022, 1023


class Method(Protocol):
    """An elimination for matrices of one storage, whose first axis is the rows and whose
    second holds the entries of a row. `elimination` is the one for whole matrices."""

    def eliminate(self, matrix: jax.Array, *, pivot: bool) -> Elimination: ...

    def substitute(self, factors: Any, b: jax.Array) -> jax.Array: ...

    def substitute_transposed(self, factors: Any, b: jax.Array) -> tuple[jax.Array, jax.Array]: ...


class ScaledFactors(NamedTuple):
    """The factors of a matrix whose rows were multiplied by `scales`."""

    factors: Any
    """What the method's elimination returned."""
    scales: jax.Array
    """One scale per row, or per row and cell. All are 1 where the matrix was factored as
    it was given."""
    matrix: jax.Array
    """The matrix as it was given, for a solve that has to start again from it."""


def row_scales(matrix: jax.Array) -> jax.Array:
    """Return the power of two that multiplies each row of `matrix`. A NaN is ignored."""
    magnitude = jnp.abs(matrix)
    counted = magnitude > 0  # False for a NaN.
    return scales_for(
        largest=jnp.max(jnp.where(counted, magnitude, 0.0), axis=1),
        smallest=jnp.min(jnp.where(counted, magnitude, jnp.inf), axis=1),
    )


def scales_for(largest: jax.Array, smallest: jax.Array) -> jax.Array:
    """Return the scales of rows with these largest and smallest nonzero magnitudes.

    A scale puts the row's largest magnitude in [1, 2). It is raised where the smallest nonzero
    magnitude would fall below the normal numbers, then lowered where the largest would
    overflow, and is itself a normal number, so scaling is exact. A row that is zero, or
    whose largest magnitude is not finite, keeps 1.
    """
    exponent = jnp.maximum(-_exponent(largest), _LOWEST - _exponent(smallest))
    exponent = jnp.minimum(exponent, _HIGHEST - _exponent(largest))
    scale = _power_of_two(jnp.clip(exponent, _LOWEST, _HIGHEST))
    return jnp.where((largest > 0) & jnp.isfinite(largest), scale, 1.0)


def factor(
    matrix: jax.Array,
    *,
    pivot: bool,
    method: Method = elimination,
    scales: jax.Array | None = None,
) -> tuple[ScaledFactors, jax.Array]:
    """Factor `matrix` with its rows scaled, or as it is where that fails.

    `scales` are the powers of two that multiply the rows, by default those that the rows of
    `matrix` need. Also returns whether the factors can be used, for each cell.
    """
    applied = row_scales(matrix) if scales is None else scales
    first = method.eliminate(matrix * applied[:, None], pivot=pivot)
    failed = _is_scaled(applied) & (~first.usable | first.lost_multiplier)

    def as_given(given: jax.Array) -> tuple[Any, jax.Array, jax.Array]:
        again = method.eliminate(given, pivot=pivot)
        return again.factors, jnp.ones_like(applied), again.usable

    result = _retry(failed, as_given, matrix, (first.factors, applied, first.usable))
    factors, applied, usable = result
    return ScaledFactors(factors, applied, matrix), usable


def scaled_exactly(scales: jax.Array, b: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Return `b` with its rows scaled, and for each element whether that kept its value."""
    scaled, tiny = b * scales, smallest_normal(b)
    return scaled, (scales == 1) | (b == 0) | (jnp.isfinite(scaled) & (jnp.abs(scaled) >= tiny))


def unscaled_exactly(scales: jax.Array, b: jax.Array, y: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Return the solution of a transposed system from that of the scaled one, `y`.

    `b` is the right-hand side. Also returns for each element whether its value was kept.
    """
    x, tiny = y * scales, smallest_normal(b)
    # A number below the normal range may have been rounded before it was scaled.
    kept = (scales == 1) | (y == 0) | ((jnp.abs(y) >= tiny) & (x != 0))
    return x, kept & ((b == 0) | (jnp.abs(b) >= tiny))


def solve(
    factors: ScaledFactors, b: jax.Array, *, pivot: bool, method: Method = elimination
) -> jax.Array:
    """Return the solution x of A x = b."""
    scaled, kept = scaled_exactly(factors.scales, b)
    x = method.substitute(factors.factors, scaled)
    return _solve_again(
        factors, x, kept, lambda f: method.substitute(f, b), pivot=pivot, method=method
    )


def solve_transposed(
    factors: ScaledFactors, b: jax.Array, *, pivot: bool, method: Method = elimination
) -> jax.Array:
    """Return the solution x of Aᵀ x = b."""
    y, divided = method.substitute_transposed(factors.factors, b)
    x, kept = unscaled_exactly(factors.scales, b, y)
    kept &= divided
    return _solve_again(
        factors,
        x,
        kept,
        lambda f: method.substitute_transposed(f, b)[0],
        pivot=pivot,
        method=method,
    )


def _solve_again(
    factors: ScaledFactors,
    x: jax.Array,
    kept: jax.Array,
    substitution: Callable[[Any], jax.Array],
    *,
    pivot: bool,
    method: Method,
) -> jax.Array:
    """Return `x`, or the solution from the matrix as given where scaling spoiled `x`.

    `kept` says for each element whether scaling kept its value. The second solution is
    taken only where it is finite.
    """
    failed = _is_scaled(factors.scales) & ~jnp.all(kept & jnp.isfinite(x), axis=0)

    def as_given(given: jax.Array) -> jax.Array:
        again = method.eliminate(given, pivot=pivot)
        y = substitution(again.factors)
        return jnp.where(again.usable & jnp.all(jnp.isfinite(y), axis=0), y, x)

    return _retry(failed, as_given, factors.matrix, x)


def _retry[T](failed: jax.Array, again: Callable[[jax.Array], T], matrix: jax.Array, first: T) -> T:
    """Return `first`, with the value of `again(matrix)` in the cells that `failed`."""

    def body(state: tuple[jax.Array, T]) -> tuple[jax.Array, T]:
        pending, old = state
        # Tied to a value that changes in the loop, the matrix is no constant of the loop.
        # Otherwise the compiler moves the elimination out of the loop and always does it.
        given, pending = protected((matrix, pending))
        chosen = jax.tree.map(lambda x, y: jnp.where(pending, x, y), again(given), old)
        return jnp.zeros_like(pending), chosen

    return lax.while_loop(lambda state: jnp.any(state[0]), body, (failed, first))[1]


def _is_scaled(scales: jax.Array) -> jax.Array:
    return jnp.any(scales != 1, axis=0)


def _exponent(x: jax.Array) -> jax.Array:
    """Return e of x = m * 2**e with 1 <= m < 2, for a positive finite x."""
    return jnp.frexp(x)[1] - 1


def _power_of_two(exponent: jax.Array) -> jax.Array:
    """Return 2.0**exponent exactly, from the bits of a normal binary64 number."""
    return lax.bitcast_convert_type((exponent.astype(jnp.int64) + 1023) << 52, jnp.float64)
