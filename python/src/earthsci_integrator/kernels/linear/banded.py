"""The LU factorization of one banded matrix in each column of a grid, all columns at once.

This is `banded` of spec/methods.md §4.2. A band is stored by rows: row r of a matrix with
`lower` diagonals below the main one and `upper` above it has its column c at `c - r + lower`.
So the rows that one elimination step changes are a window that slides down the band by one row
in every step, and a step brings in one stored row whole. The loop over the rows is a device
loop, and a step's work depends on the width of the band only.

A column may have a border: a few more unknowns that couple to any of its others. These are
solved through the Schur complement of the band. A column in which that fails is solved with
its whole matrix, so that a row of the border can be a pivot of the band.
"""

from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ...numerics import protected
from . import equilibrate
from .dense_fallback import solve_with_blocks, usable_with_blocks
from .elimination import Elimination, exchange, largest_row, multiples, smallest_normal
from .equilibrate import ScaledFactors


class BandFactors(NamedTuple):
    """The factors of a band, whose first axis is the elimination steps and last the columns."""

    upper: jax.Array
    """The pivot's row of the upper factor, from the diagonal on."""
    lower: jax.Array
    """The multipliers of the rows below the pivot, in the order the rows had in that step."""
    rows: jax.Array
    """int32[step, column]: how far below row k the row was that step k exchanged it with."""


@dataclass(frozen=True)
class Band:
    """Elimination and substitution in bands, indexed (row, place in the row, column)."""

    lower: int
    """The diagonals below the main one."""

    def eliminate(self, matrix: jax.Array, *, pivot: bool = True) -> Elimination:
        """Factor the bands, exchanging rows, which adds `lower` diagonals above."""
        assert pivot
        below, width = self.lower, matrix.shape[1]
        rows = _padded(matrix, below)
        # The first rows by column. An index past the end of a row stands for a zero.
        at = np.arange(below)[:, None]
        window = rows.at[at, below - at + np.arange(width)].get(mode="fill", fill_value=0)

        def step(window: jax.Array, new: jax.Array) -> tuple[jax.Array, tuple]:
            window = jnp.concatenate([window, new[None]])
            chosen = protected(largest_row(window[:, 0], jnp.int32(0)))
            window = exchange(window, jnp.int32(0), chosen)
            row, entries = window[0], window[1:, 0]
            multipliers = protected(multiples(entries, row[0]))
            lost = jnp.any((entries != 0) & (multipliers == 0), axis=0)
            left = window[1:, 1:] - multipliers[:, None] * row[1:]
            made = BandFactors(row, multipliers, chosen.astype(jnp.int32))
            return jnp.concatenate([left, jnp.zeros_like(window[1:, :1])], axis=1), (made, lost)

        _, (factors, lost) = lax.scan(step, window, rows[below:])
        usable = jnp.all(factors.upper[:, 0] != 0, axis=0)
        for part in (factors.upper, factors.lower):
            usable &= jnp.all(jnp.isfinite(part), axis=(0, 1))
        return Elimination(factors, usable, jnp.any(lost, axis=0))

    def substitute(self, factors: BandFactors, b: jax.Array) -> jax.Array:
        """Return the solution x of A x = b, both indexed (row, column)."""

        def forward(window: jax.Array, step: tuple) -> tuple[jax.Array, jax.Array]:
            new, multipliers, chosen = step
            window = exchange(jnp.concatenate([window, new[None]]), jnp.int32(0), chosen)
            return window[1:] - multipliers * window[0], window[0]

        def back(known: jax.Array, step: tuple) -> tuple[jax.Array, jax.Array]:
            y, row = step
            x = (y - jnp.sum(row[1:] * known, axis=0)) / row[0]
            return _pushed(x, known)[0], x

        rows = _padded(b, self.lower)
        steps = rows[self.lower :], factors.lower, factors.rows
        _, y = lax.scan(forward, rows[: self.lower], steps)
        known = jnp.zeros((factors.upper.shape[1] - 1, *b.shape[1:]), b.dtype)
        return lax.scan(back, known, (y, factors.upper), reverse=True)[1]

    def substitute_transposed(
        self, factors: BandFactors, b: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """Return the solution x of Aᵀ x = b, and whether every division kept its result."""
        tiny = smallest_normal(b)

        def forward(known: jax.Array, step: tuple) -> tuple[jax.Array, tuple]:
            # `known` is what the unknowns found so far take from the equations that follow.
            value, row = step
            value = value - known[0]
            y = value / row[0]
            kept = (value == 0) | ~(jnp.abs(y) < tiny)
            known = known[1:] + row[1:] * y
            return jnp.concatenate([known, jnp.zeros_like(y)[None]]), (y, kept)

        def back(window: jax.Array, step: tuple) -> tuple[jax.Array, jax.Array]:
            y, multipliers, chosen = step
            y = y - jnp.sum(multipliers * window, axis=0)
            return _pushed(y, window, chosen)

        known = jnp.zeros((factors.upper.shape[1], *b.shape[1:]), b.dtype)
        _, (y, kept) = lax.scan(forward, known, (b, factors.upper))
        window = jnp.zeros((self.lower, *b.shape[1:]), b.dtype)
        steps = y, factors.lower, factors.rows
        first, rest = lax.scan(back, window, steps, reverse=True)
        return jnp.concatenate([first, rest])[: b.shape[0]], jnp.all(kept, axis=0)


def _padded(x: jax.Array, rows: int) -> jax.Array:
    """Return `x` with rows of zeros after its last."""
    return jnp.concatenate([x, jnp.zeros((rows, *x.shape[1:]), x.dtype)])


def _pushed(
    first: jax.Array, window: jax.Array, chosen: jax.Array | None = None
) -> tuple[jax.Array, jax.Array]:
    """Put `first` ahead of `window`, whose last row then drops out, and return both.

    With `chosen`, that row and the first are exchanged before.
    """
    window = jnp.concatenate([first[None], window])
    if chosen is not None:
        window = exchange(window, jnp.int32(0), chosen)
    return window[:-1], window[-1]


class BorderedFactors(NamedTuple):
    """The factors of a band and of the Schur complement of its border."""

    band: ScaledFactors
    border: jax.Array
    """[band row, border unknown, column]: the solution of the band for the border's columns."""
    complement: ScaledFactors
    accepted: jax.Array
    """bool[column]: whether these can be used. Other columns are solved whole."""
    matrix: jax.Array
    """The matrix as it was given."""


@dataclass(frozen=True)
class BandedLU:
    """`banded`, for matrices stored as a `ColumnLayout` says.

    Its flag has one element per column, and no column's result depends on another's. A vector
    holds unknown i of column c at `i * columns + c`, those of the border after the others.
    """

    size: int
    """The unknowns of a column's band."""
    border: int
    lower: int
    upper: int
    """The diagonals below and above the main one."""

    @property
    def _method(self) -> Band:
        return Band(self.lower)

    def factor(self, matrix: jax.Array) -> tuple[Any, jax.Array]:
        """Factor every column's matrix, and say for each whether it can be solved."""
        band, right, below, corner = self._parts(matrix)
        if self.border == 0:
            return equilibrate.factor(band, pivot=True, method=self._method)
        # A row's largest magnitude is over the border's entries too.
        scales = equilibrate.row_scales(jnp.concatenate([band, right], axis=1))
        factors, usable = equilibrate.factor(band, pivot=True, method=self._method, scales=scales)
        solved = jax.vmap(lambda b: self._solve_band(factors, b), in_axes=1, out_axes=1)(right)
        complement, solvable = equilibrate.factor(
            corner - jnp.einsum("ilc,ljc->ijc", below, solved), pivot=True
        )
        accepted = usable & solvable & jnp.all(jnp.isfinite(solved), axis=(0, 1))
        made = BorderedFactors(factors, solved, complement, accepted, matrix)
        return made, usable_with_blocks(accepted, self._whole(matrix), self.size + self.border)

    def solve(self, factors: Any, b: jax.Array) -> jax.Array:
        """Return the solution x of A x = b."""
        by_column = b.reshape(self.size + self.border, -1)
        if self.border == 0:
            return self._solve_band(factors, by_column).reshape(b.shape)
        _, _, below, _ = self._parts(factors.matrix)
        y = self._solve_band(factors.band, by_column[: self.size])
        rest = by_column[self.size :] - jnp.einsum("ilc,lc->ic", below, y)
        x = equilibrate.solve(factors.complement, rest, pivot=True)
        y = y - jnp.einsum("ljc,jc->lc", factors.border, x)
        x = self._checked(factors, by_column, jnp.concatenate([y, x]), equilibrate.solve)
        return x.reshape(b.shape)

    def solve_transposed(self, factors: Any, b: jax.Array) -> jax.Array:
        """Return the solution x of Aᵀ x = b."""
        by_column, solve = b.reshape(self.size + self.border, -1), equilibrate.solve_transposed
        if self.border == 0:
            return solve(factors, by_column, pivot=True, method=self._method).reshape(b.shape)
        _, _, below, _ = self._parts(factors.matrix)
        first = by_column[: self.size]
        rest = by_column[self.size :] - jnp.einsum("ljc,lc->jc", factors.border, first)
        x = solve(factors.complement, rest, pivot=True)
        first = first - jnp.einsum("ilc,ic->lc", below, x)
        y = solve(factors.band, first, pivot=True, method=self._method)
        x = self._checked(factors, by_column, jnp.concatenate([y, x]), solve)
        return x.reshape(b.shape)

    def _solve_band(self, factors: ScaledFactors, b: jax.Array) -> jax.Array:
        return equilibrate.solve(factors, b, pivot=True, method=self._method)

    def _checked(
        self, factors: BorderedFactors, b: jax.Array, x: jax.Array, solve: Any
    ) -> jax.Array:
        """Return `x` with the columns that the band and its border did not solve."""
        return solve_with_blocks(
            x,
            b,
            accepted=factors.accepted,
            spoiled=~jnp.all(jnp.isfinite(x), axis=0),
            blocks=self._whole(factors.matrix),
            solve=solve,
        )

    def _parts(self, matrix: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Return the band, and the entries of the border: in the rows of the band, in the
        columns of the band, and in neither."""
        size, border = self.size, self.border
        shapes = (size, self.lower + self.upper + 1), (size, border), (border, size)
        ends = np.cumsum([np.prod(shape) for shape in shapes])
        band, right, below, corner = jnp.split(matrix, ends)
        columns = matrix.shape[-1]
        return (
            band.reshape(*shapes[0], columns),
            right.reshape(*shapes[1], columns),
            below.reshape(*shapes[2], columns),
            corner.reshape(border, border, columns),
        )

    def _whole(self, matrix: jax.Array) -> Any:
        """Return the function from some columns to their whole matrices."""
        size, total = self.size, self.size + self.border
        row, place = np.indices((size, self.lower + self.upper + 1)).reshape(2, -1)
        column = row + place - self.lower
        inside = np.flatnonzero((column >= 0) & (column < size))

        def blocks(columns: jax.Array) -> jax.Array:
            band, right, below, corner = self._parts(jnp.take(matrix, columns, axis=1))
            whole = jnp.zeros((total, total, columns.size), matrix.dtype)
            entries = band.reshape(-1, columns.size)[inside]
            whole = whole.at[row[inside], column[inside]].set(entries)
            whole = whole.at[:size, size:].set(right)
            return whole.at[size:, :size].set(below).at[size:, size:].set(corner)

        return blocks
