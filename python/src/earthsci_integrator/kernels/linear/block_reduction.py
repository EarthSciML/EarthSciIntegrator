"""Sparse elimination for blocks whose zeros are known (spec/operator-interface.md §8.3).

A `BlockReduction` is made once from the entries that may be nonzero in any block. It
holds the order in which unknowns are eliminated, without exchanging rows, and the entries
that the elimination fills in. A factorization then touches only those entries.

Two orders are tried. The first takes rows with at most one entry left beside the diagonal,
which solves a tridiagonal block and one whose diagnostic variables can be substituted away.
Otherwise each pivot is the one that couples the fewest rows and columns, and this order is
used only when it costs well under a dense factorization.

Pivots that no exchange has protected can be weak. Each cell's factors are therefore
accepted only if partial pivoting would have chosen the same pivots, or if the numbers
stayed small enough. A cell whose factors are refused is solved with its dense block and
partial pivoting (`dense_fallback`).
"""

import heapq
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ...operators.interface import SparseBlockLayout
from . import equilibrate
from .dense_fallback import solve_with_blocks, usable_with_blocks
from .elimination import smallest_normal
from .equilibrate import ScaledFactors

LARGEST_GROWTH = 1e3
"""The largest product of a multiplier and an entry of a pivot's row, relative to the
block's largest entry, in factors with a weak pivot."""
LARGEST_MULTIPLIER = 1e8
"""The largest multiplier in such factors."""


class Pivot(NamedTuple):
    """One elimination step. The columns and rows are ascending."""

    row: int
    next: tuple[int, ...]
    """The columns after the diagonal in the pivot's row of the upper factor."""
    below: tuple[int, ...]
    """The rows eliminated with this pivot."""


@dataclass(frozen=True, eq=False)
class BlockReduction:
    """The elimination of every block of one pattern."""

    size: int
    """The unknowns of a block."""
    pivots: tuple[Pivot, ...]
    rows: np.ndarray
    columns: np.ndarray
    """int64: the place of each entry in the block. The entries that may be nonzero come
    first, row by row with the diagonal ahead, and then the fill."""
    entries: int
    """The number of those that are not fill."""

    @classmethod
    def from_pattern(
        cls, size: int, rows: Iterable[int], columns: Iterable[int]
    ) -> "BlockReduction | None":
        """Return the elimination of blocks whose nonzero entries are among those given.

        The diagonal always counts. Returns `None` for a block with fewer than three
        unknowns, and for one where the elimination would save too little.
        """
        if size < 3:
            return None
        in_row, in_column = _couplings(size, rows, columns)
        given = _entries(in_row)
        pivots = _by_substitution([*map(set, in_row)], [*map(set, in_column)])
        if pivots is None:
            pivots = _by_fewest_couplings(in_row, in_column)
        return None if pivots is None else cls._of(given, pivots)

    @classmethod
    def in_order(
        cls, size: int, rows: Iterable[int], columns: Iterable[int], order: Sequence[int]
    ) -> "BlockReduction":
        """Return the elimination of the same blocks that takes the unknowns in this order."""
        in_row, in_column = _couplings(size, rows, columns)
        given = _entries(in_row)
        return cls._of(given, [_eliminate(p, in_row, in_column) for p in order])

    @classmethod
    def _of(cls, given: list[tuple[int, int]], pivots: list[Pivot]) -> "BlockReduction":
        touched = {(i, j) for pivot in pivots for i in pivot.below for j in pivot.next}
        places = np.array(given + sorted(touched.difference(given)))
        return cls(len(pivots), tuple(pivots), places[:, 0], places[:, 1], len(given))

    def layout(self, positions: np.ndarray) -> SparseBlockLayout:
        """Return the storage of blocks over the states at `positions`, without the fill."""
        rows, columns = self.rows[: self.entries], self.columns[: self.entries]
        return SparseBlockLayout(positions, positions.size // self.size, rows, columns)

    @property
    def cost(self) -> int:
        """The divisions and the multiplications with a subtraction of one factorization."""
        return sum(_cost(len(pivot.below), len(pivot.next)) for pivot in self.pivots)


def _cost(below: int, following: int) -> int:
    return below * (following + 1)


def _couplings(
    size: int, rows: Iterable[int], columns: Iterable[int]
) -> tuple[list[set[int]], list[set[int]]]:
    """Return the entries beside the diagonal: the columns in each row, the rows in each column."""
    in_row: list[set[int]] = [set() for _ in range(size)]
    in_column: list[set[int]] = [set() for _ in range(size)]
    for i, j in zip(rows, columns, strict=True):
        if i != j:
            in_row[i].add(int(j))
            in_column[j].add(int(i))
    return in_row, in_column


def _entries(in_row: list[set[int]]) -> list[tuple[int, int]]:
    """Return the entries row by row, each row with its diagonal ahead."""
    return [(i, j) for i, columns in enumerate(in_row) for j in (i, *sorted(columns))]


def _by_substitution(rows: list[set[int]], columns: list[set[int]]) -> list[Pivot] | None:
    """Eliminate rows with at most one entry left beside the diagonal, the shortest first.

    Returns `None` if rows are left over that all have more. Uses up its arguments.
    """
    ready = [(len(row), i) for i, row in enumerate(rows) if len(row) <= 1]
    heapq.heapify(ready)
    done = [False] * len(rows)
    order = []
    while ready:
        length, p = heapq.heappop(ready)
        if done[p] or length != len(rows[p]):
            continue  # The row has changed since it was listed.
        order.append(_eliminate(p, rows, columns))
        done[p] = True
        for i in order[-1].below:
            if len(rows[i]) <= 1:
                heapq.heappush(ready, (len(rows[i]), i))
    return order if len(order) == len(rows) else None


def _by_fewest_couplings(rows: list[set[int]], columns: list[set[int]]) -> list[Pivot] | None:
    """Eliminate in Markowitz's order: the least product of entries in the row and column.

    Ties go to the shorter row, then to the lower index. Returns `None` when the cost is
    above half of a dense factorization's. Uses up its arguments.
    """
    size = len(rows)
    budget = size**3 // 6
    missing = size * (size - 1) - sum(map(len, rows))
    # An absent entry saves at most `size` operations.
    if (size - 1) * size * (size + 1) // 3 - missing * size > budget:
        return None

    def key(i: int) -> tuple[int, int, int]:
        return len(rows[i]) * len(columns[i]), len(rows[i]), i

    waiting = [key(i) for i in range(size)]
    heapq.heapify(waiting)
    done = [False] * size
    order = []
    while waiting:
        first = heapq.heappop(waiting)
        p = first[2]
        if done[p] or first != key(p):
            continue  # The row or column has changed since it was listed.
        budget -= _cost(len(columns[p]), len(rows[p]))
        if budget < 0:
            return None
        order.append(_eliminate(p, rows, columns))
        done[p] = True
        for i in {*order[-1].below, *order[-1].next}:
            heapq.heappush(waiting, key(i))
    return order


def _eliminate(p: int, rows: list[set[int]], columns: list[set[int]]) -> Pivot:
    """Take pivot `p` out of the pattern, adding what the elimination fills in."""
    pivot = Pivot(p, tuple(sorted(rows[p])), tuple(sorted(columns[p])))
    for q in pivot.next:
        columns[q].remove(p)
    for i in pivot.below:
        rows[i].remove(p)
        for q in pivot.next:
            if q != i:
                rows[i].add(q)
                columns[q].add(i)
    return pivot


class ReducedFactors(NamedTuple):
    """The factors of every cell's block, whose rows were multiplied by `scales`."""

    values: jax.Array
    """[entries with fill, cells]: the upper factor, and the multipliers of the lower."""
    scales: jax.Array
    """[rows, cells]"""
    matrix: jax.Array
    """[entries, cells]: the matrix as it was given."""
    accepted: jax.Array
    """bool[cells]: whether `values` can be used. Other cells are solved densely."""
    weak: jax.Array
    """bool[cells]: whether partial pivoting would have chosen another pivot."""
    whole: ScaledFactors | None = None
    """The factors of whole blocks, for the cells that are not accepted, if they are kept."""


class _Tables(NamedTuple):
    """The pivots as arrays, one row per pivot. Lists are padded with places past the end."""

    row: np.ndarray
    diagonal: np.ndarray
    below_rows: np.ndarray
    below: np.ndarray
    next_columns: np.ndarray
    next: np.ndarray
    updated: np.ndarray
    """[pivots, below, next]: the entries that the pivot changes."""


class EliminatedBlocks(NamedTuple):
    """What an elimination without exchanges leaves. Each flag has one element per cell."""

    values: jax.Array
    """[entries with fill, cells]: the upper factor, and the multipliers of the lower."""
    usable: jax.Array
    """Whether every pivot is a finite number that is not zero, and every value is finite."""
    kept: jax.Array
    """Whether no multiplier was rounded to zero, and none above 1 is a very large one."""
    weak: jax.Array
    """Whether partial pivoting would have chosen another pivot."""
    growth: jax.Array
    """The largest product of a multiplier and an entry of a pivot's row."""


@dataclass(frozen=True, eq=False)
class FixedOrder:
    """Elimination and substitution in blocks stored by `reduction`'s entries, indexed
    (entry, cell).

    No cell's result depends on another's. Every loop is a device loop, so the program's size
    depends on neither the unknowns nor the cells.
    """

    reduction: BlockReduction

    @cached_property
    def _tables(self) -> _Tables:
        reduction = self.reduction
        size, count = reduction.size, reduction.rows.size
        places = zip(reduction.rows.tolist(), reduction.columns.tolist(), strict=True)
        entry = {place: i for i, place in enumerate(places)}
        widest_below = max(len(pivot.below) for pivot in reduction.pivots)
        widest_next = max(len(pivot.next) for pivot in reduction.pivots)
        below = np.full((size, widest_below), count)
        following = np.full((size, widest_next), count)
        below_rows, next_columns = np.full_like(below, size), np.full_like(following, size)
        updated = np.full((size, widest_below, widest_next), count)
        for k, (p, columns, rows) in enumerate(reduction.pivots):
            below_rows[k, : len(rows)] = rows
            next_columns[k, : len(columns)] = columns
            below[k, : len(rows)] = [entry[i, p] for i in rows]
            following[k, : len(columns)] = [entry[p, q] for q in columns]
            for b, i in enumerate(rows):
                updated[k, b, : len(columns)] = [entry[i, q] for q in columns]
        row = np.array([pivot.row for pivot in reduction.pivots])
        diagonal = np.array([entry[p, p] for p in row.tolist()])
        return _Tables(row, diagonal, below_rows, below, next_columns, following, updated)

    def eliminate(self, matrix: jax.Array) -> EliminatedBlocks:
        """Factor every cell's block."""
        tables = jax.tree.map(jnp.asarray, self._tables)
        fill = self.reduction.rows.size - self.reduction.entries
        cells = matrix.shape[1]

        def step(k: jax.Array, state: tuple) -> tuple:
            values, usable, kept, weak, growth = state
            below, updated = tables.below[k], tables.updated[k]
            pivot = values[tables.diagonal[k]]
            entries = _taken(values, below)
            multipliers = jnp.where(entries == 0, 0.0, entries / pivot)
            products = multipliers[:, None] * _taken(values, tables.next[k])
            exists = (updated < values.shape[0])[..., None]
            larger = jnp.abs(entries) > jnp.abs(pivot)
            bad = (entries != 0) & (multipliers == 0)
            bad |= larger & (jnp.abs(multipliers) > LARGEST_MULTIPLIER)
            usable &= (pivot != 0) & jnp.isfinite(pivot)
            kept &= ~jnp.any(bad, axis=0)
            weak |= jnp.any(larger, axis=0)
            largest = jnp.max(jnp.where(exists, jnp.abs(products), 0.0), axis=(0, 1), initial=0.0)
            values = values.at[below].set(multipliers, mode="drop")
            values = values.at[updated].add(-products, mode="drop")
            return EliminatedBlocks(values, usable, kept, weak, jnp.maximum(growth, largest))

        yes = jnp.ones(cells, bool)
        start = EliminatedBlocks(
            jnp.concatenate([matrix, jnp.zeros((fill, cells), matrix.dtype)]),
            usable=yes,
            kept=yes,
            weak=~yes,
            growth=jnp.zeros(cells, matrix.dtype),
        )
        made = lax.fori_loop(0, self.reduction.size, step, start)
        finite = jnp.all(jnp.isfinite(made.values), axis=0)
        return made._replace(usable=made.usable & finite)

    def substitute(self, values: jax.Array, b: jax.Array) -> jax.Array:
        tables = jax.tree.map(jnp.asarray, self._tables)
        size = self.reduction.size

        def forward(k: jax.Array, x: jax.Array) -> jax.Array:
            change = _taken(values, tables.below[k]) * x[tables.row[k]]
            return x.at[tables.below_rows[k]].add(-change, mode="drop")

        def back(i: jax.Array, x: jax.Array) -> jax.Array:
            k = size - 1 - i
            p = tables.row[k]
            known = _taken(values, tables.next[k]) * _taken(x, tables.next_columns[k])
            return x.at[p].set((x[p] - jnp.sum(known, axis=0)) / values[tables.diagonal[k]])

        return lax.fori_loop(0, size, back, lax.fori_loop(0, size, forward, b))

    def substitute_transposed(self, values: jax.Array, b: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Return the solution, and for each cell whether every division kept its result."""
        tables = jax.tree.map(jnp.asarray, self._tables)
        size, tiny = self.reduction.size, smallest_normal(b)

        def forward(
            k: jax.Array, state: tuple[jax.Array, jax.Array]
        ) -> tuple[jax.Array, jax.Array]:
            x, kept = state
            p = tables.row[k]
            quotient = x[p] / values[tables.diagonal[k]]
            kept &= (x[p] == 0) | ~(jnp.abs(quotient) < tiny)
            change = _taken(values, tables.next[k]) * quotient
            x = x.at[p].set(quotient).at[tables.next_columns[k]].add(-change, mode="drop")
            return x, kept

        def back(i: jax.Array, x: jax.Array) -> jax.Array:
            k = size - 1 - i
            known = _taken(values, tables.below[k]) * _taken(x, tables.below_rows[k])
            return x.at[tables.row[k]].add(-jnp.sum(known, axis=0))

        x, kept = lax.fori_loop(0, size, forward, (b, jnp.ones(b.shape[1:], bool)))
        return lax.fori_loop(0, size, back, x), kept


@dataclass(frozen=True, eq=False)
class ReducedBlockLU(FixedOrder):
    """A solver for blocks stored by `reduction`'s entries.

    Its flag has one element per cell.
    """

    pivot: bool = False
    """Whether every solution must be one that partial pivoting gives. If so, no factors with a
    weak pivot are accepted. Weak pivots are common in stiff chemistry, so the cells that have
    them keep the factors of their whole blocks from one solve to the next."""

    def factor(self, matrix: jax.Array) -> tuple[ReducedFactors, jax.Array]:
        """Factor every cell's block, and say for each whether it can be solved."""
        scales = self._row_scales(matrix)
        scaled = matrix * scales[self.reduction.rows[: self.reduction.entries]]
        made = self.eliminate(scaled)
        sound = ~made.weak
        if not self.pivot:
            sound |= made.growth <= LARGEST_GROWTH * jnp.max(jnp.abs(scaled), axis=0)
        accepted = made.usable & made.kept & sound
        factors = ReducedFactors(made.values, scales, matrix, accepted, made.weak)
        if not self.pivot:
            return factors, usable_with_blocks(accepted, self._blocks(matrix), self.reduction.size)

        def whole(matrix: jax.Array) -> tuple[ScaledFactors, jax.Array]:
            blocks = self._blocks(matrix)(jnp.arange(accepted.size))
            return equilibrate.factor(blocks, pivot=True)

        shapes = jax.eval_shape(whole, matrix)
        kept, solvable = lax.cond(
            jnp.all(accepted),
            lambda _: jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), shapes),
            whole,
            matrix,
        )
        return factors._replace(whole=kept), accepted | solvable

    def solve(self, factors: ReducedFactors, b: jax.Array) -> jax.Array:
        """Return the solution x of A x = b."""
        by_cell = b.reshape(factors.scales.shape)
        scaled, kept = equilibrate.scaled_exactly(factors.scales, by_cell)
        x = self.substitute(factors.values, scaled)
        return self._solve_again(factors, by_cell, x, kept, equilibrate.solve).reshape(b.shape)

    def solve_transposed(self, factors: ReducedFactors, b: jax.Array) -> jax.Array:
        """Return the solution x of Aᵀ x = b."""
        by_cell = b.reshape(factors.scales.shape)
        y, divided = self.substitute_transposed(factors.values, by_cell)
        x, kept = equilibrate.unscaled_exactly(factors.scales, by_cell, y)
        solve = equilibrate.solve_transposed
        return self._solve_again(factors, by_cell, x, kept & divided, solve).reshape(b.shape)

    def _row_scales(self, matrix: jax.Array) -> jax.Array:
        rows, size = jnp.asarray(self.reduction.rows[: self.reduction.entries]), self.reduction.size
        magnitude = jnp.abs(matrix)
        counted = magnitude > 0  # False for a NaN.
        return equilibrate.scales_for(
            largest=jax.ops.segment_max(jnp.where(counted, magnitude, 0.0), rows, size),
            smallest=jax.ops.segment_min(jnp.where(counted, magnitude, jnp.inf), rows, size),
        )

    def _solve_again(
        self,
        factors: ReducedFactors,
        b: jax.Array,
        x: jax.Array,
        kept: jax.Array,
        solve: Callable[..., jax.Array],
    ) -> jax.Array:
        """Return `x`, or the dense solution where the factors or `x` cannot be used.

        `kept` says for each element whether scaling kept its value.
        """
        scaled = jnp.any(factors.scales != 1, axis=0)
        finite = jnp.all(jnp.isfinite(x), axis=0)
        spoiled = (scaled & ~jnp.all(kept, axis=0)) | ((scaled | factors.weak) & ~finite)
        accepted, whole = factors.accepted, factors.whole
        if whole is not None:
            x = lax.cond(
                jnp.all(accepted),
                lambda x: x,
                lambda x: jnp.where(accepted, x, solve(whole, b, pivot=True)),
                x,
            )
            spoiled, accepted = spoiled & accepted, jnp.ones_like(accepted)
        return solve_with_blocks(
            x,
            b,
            accepted=accepted,
            spoiled=spoiled,
            blocks=self._blocks(factors.matrix),
            solve=solve,
        )

    def _blocks(self, matrix: jax.Array) -> Callable[[jax.Array], jax.Array]:
        """Return the function from some cells to their whole blocks."""
        reduction = self.reduction
        rows, columns = (x[: reduction.entries] for x in (reduction.rows, reduction.columns))

        def blocks(cells: jax.Array) -> jax.Array:
            whole = jnp.zeros((reduction.size, reduction.size, cells.size), matrix.dtype)
            return whole.at[rows, columns].set(jnp.take(matrix, cells, axis=1))

        return blocks


def _taken(x: jax.Array, places: jax.Array) -> jax.Array:
    """Return the rows of `x` at `places`, with zeros for a place past the end."""
    return x.at[places].get(mode="fill", fill_value=0)


def independent_blocks(size: int, rows: np.ndarray, columns: np.ndarray) -> int:
    """Return the most cells into which a matrix of `size` divides, given its entries.

    Unknown `i * cells + c` belongs to cell `c`. The answer is the largest number that
    divides `size` and every difference between the row and the column of an entry.
    """
    return int(np.gcd.reduce(np.abs(np.append(rows - columns, size))))


def reduce_blocks(
    positions: np.ndarray, cells: int, rows: np.ndarray, columns: np.ndarray
) -> tuple[SparseBlockLayout, ReducedBlockLU] | None:
    """Return the storage and the solver of blocks with these entries, or `None`.

    `rows` and `columns` are places in the block, and may repeat. It is `None` when the
    elimination would save too little.
    """
    size = positions.size // cells
    reduction = BlockReduction.from_pattern(size, rows, columns)
    if reduction is None:
        return None
    return reduction.layout(positions), ReducedBlockLU(reduction)
