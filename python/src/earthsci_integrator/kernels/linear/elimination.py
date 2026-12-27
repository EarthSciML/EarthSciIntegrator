"""Gaussian elimination and substitution, for one matrix or for one in each cell.

A matrix is an array indexed (row, column) or (row, column, cell), and a vector one
indexed (row) or (row, cell). Every operation applies to each cell on its own: a cell
chooses its own pivots and has its own flags, so its result does not depend on the cells
beside it.

The arithmetic is that of spec/methods.md §4.2, "Linear solves". Nothing here scales a
matrix; `equilibrate` does.

Every loop over rows is a device loop, so the size of a program depends neither on the
number of rows nor on the number of cells. The shapes in a device loop are fixed, so a pass
computes a whole matrix or vector and keeps the part that it changes.
"""

from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from ...numerics import protected


class Factors(NamedTuple):
    """The factors of a matrix whose rows were exchanged."""

    lu: jax.Array
    """The upper factor, and below its diagonal the multipliers of the lower one."""
    rows: jax.Array | None
    """int32[row] or int32[row, cell]: which row of the matrix each row of the factors is.
    `None` when rows are never exchanged."""


class Elimination(NamedTuple):
    """The result of `eliminate`. Each flag is a scalar, or has one element per cell."""

    factors: Any
    """What the substitutions of the same method take: here `Factors`."""
    usable: jax.Array
    """Whether no pivot is zero and every element of the factors is finite."""
    lost_multiplier: jax.Array
    """Whether the multiplier of an element that is not zero was rounded to zero."""


def smallest_normal(x: jax.Array) -> float:
    """Return the smallest normal number of the element type of `x`.

    A program may flush a smaller number to zero.
    """
    return float(jnp.finfo(x.dtype).tiny)


def eliminate(matrix: jax.Array, *, pivot: bool) -> Elimination:
    """Factor `matrix`, exchanging rows when `pivot` is set."""
    size, cells = matrix.shape[0], matrix.shape[2:]
    index = _indices(size, matrix.ndim - 1)

    def step(k: jax.Array, state: tuple) -> tuple:
        (lu, rows), nonzero, lost = state
        if rows is not None:
            chosen = protected(largest_row(lu[:, k], k))
            lu, rows = protected((exchange(lu, k, chosen), exchange(rows, k, chosen)))
        entries, divisor = lu[:, k], lu[k, k]
        multipliers, pivot_row = protected((multiples(entries, divisor), lu[k]))
        below = index > k
        nonzero &= divisor != 0
        lost |= jnp.any(below & (entries != 0) & (multipliers == 0), axis=0)
        # Of the rows below k, the columns after k are eliminated, column k takes the
        # multipliers, and the columns before k keep the multipliers they hold.
        reduced = jnp.where(index > k, lu - multipliers[:, None] * pivot_row, lu)
        reduced = jnp.where(index == k, multipliers[:, None], reduced)
        return Factors(jnp.where(below[:, None], reduced, lu), rows), nonzero, lost

    order = jnp.broadcast_to(index.astype(jnp.int32), (size, *cells)) if pivot else None
    start = Factors(matrix, order), jnp.ones(cells, bool), jnp.zeros(cells, bool)
    factors, nonzero, lost = lax.fori_loop(0, size, step, start)
    finite = jnp.all(jnp.isfinite(factors.lu), axis=(0, 1))
    return Elimination(factors, nonzero & finite, lost)


def substitute(factors: Factors, b: jax.Array) -> jax.Array:
    """Return the solution x of A x = b."""
    lu, rows = factors
    x = b if rows is None else jnp.take_along_axis(b, rows, axis=0)
    x, _ = _sweep(x, lambda k: lu[:, k], divide=False, descending=False)
    x, _ = _sweep(x, lambda k: lu[:, k], divide=True, descending=True)
    return x


def substitute_transposed(factors: Factors, b: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Return the solution x of Aᵀ x = b, and whether every division kept its result.

    A division loses its result when an element that is not zero gives a quotient below
    the smallest normal number.
    """
    lu, rows = factors
    x, kept = _sweep(b, lambda k: lu[k], divide=True, descending=False)
    x, _ = _sweep(x, lambda k: lu[k], divide=False, descending=True)
    if rows is not None:
        x = jnp.put_along_axis(x, rows, x, axis=0, inplace=False)
    return x, kept


def _indices(size: int, ndim: int) -> jax.Array:
    """Return 0, 1, ... along the first of `ndim` axes, the others having length one."""
    return jnp.arange(size).reshape(size, *(1,) * (ndim - 1))


def largest_row(column: jax.Array, k: jax.Array) -> jax.Array:
    """Return the first row from `k` on whose element of `column` is largest.

    The rule compares each element with the largest so far, starting from row k, and takes
    it when it is greater. So a NaN is never taken, except that one in row k stays, since
    nothing is greater than it.
    """
    magnitude = jnp.abs(column)
    candidate = (_indices(column.shape[0], column.ndim) >= k) & ~jnp.isnan(magnitude)
    # `argmax` returns the first of equal elements.
    first_largest = jnp.argmax(jnp.where(candidate, magnitude, -1.0), axis=0)
    return jnp.where(jnp.isnan(magnitude[k]), k, first_largest)


def exchange(x: jax.Array, k: jax.Array, chosen: jax.Array) -> jax.Array:
    """Return `x` with rows `k` and `chosen` exchanged. `chosen` may differ by cell."""
    row = _indices(x.shape[0], x.ndim)
    index = jnp.broadcast_to(chosen, (1, *x.shape[1:]))
    other = jnp.take_along_axis(x, index, axis=0)
    return jnp.where(row == k, other, jnp.where(row == chosen, x[k], x))


def multiples(entries: jax.Array, divisor: jax.Array) -> jax.Array:
    """Return `entries` divided by `divisor`, as products with its reciprocal.

    The quotient is formed directly where the reciprocal is not finite, and also where it
    is below the smallest normal number, since a program may flush it to zero.
    """
    reciprocal = 1.0 / divisor
    exact = jnp.isfinite(reciprocal) & (jnp.abs(reciprocal) >= smallest_normal(entries))
    return jnp.where(exact, entries * reciprocal, entries / divisor)


def _sweep(
    x: jax.Array, coefficients: Callable[[jax.Array], jax.Array], *, divide: bool, descending: bool
) -> tuple[jax.Array, jax.Array]:
    """Solve a triangular system in place of its right-hand side `x`, one unknown at a time.

    `coefficients(k)` holds what multiplies unknown k in every equation. The diagonal is
    one unless `divide` is set. Also returns whether every division kept its result.
    """
    size, tiny = x.shape[0], smallest_normal(x)
    row = _indices(size, x.ndim)

    def step(i: jax.Array, state: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        x, kept = state
        k = size - 1 - i if descending else i
        column, unknown = coefficients(k), x[k]
        if divide:
            quotient = unknown / column[k]
            kept &= (unknown == 0) | ~(jnp.abs(quotient) < tiny)
            unknown = quotient
        column, unknown = protected((column, unknown))
        left = row < k if descending else row > k
        x = jnp.where(left, x - column * unknown, jnp.where(row == k, unknown, x))
        return x, kept

    return lax.fori_loop(0, size, step, (x, jnp.ones(x.shape[1:], bool)))
