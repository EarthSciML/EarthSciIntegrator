"""The incomplete LU factorization that keeps the entries of the matrix, ILU(0)
(spec/methods.md §15.3).

The entries are known when the program is built, so the order of the operations is too. Those
that wait for no other make one step of a device loop, and a loop runs over the steps: the
factorization and the substitutions take as many iterations as their longest chain of
dependent operations, at most twice.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ...operators.interface import SparseBlockLayout

type _Steps = tuple[np.ndarray, ...]
"""Arrays of indices of the same operations, each [step, operation]. The first has the target of
each operation, which is past the end where a step has fewer operations than another."""


class IncompleteFactors(NamedTuple):
    """The factors of P = L D U, with ones on the diagonals of L and U."""

    entries: jax.Array
    """Those of L and U, in the places that the matrix has its own."""
    pivots: jax.Array


@dataclass(frozen=True, eq=False)
class IncompleteLU:
    """ILU(0) of a matrix that is stored by its entries, which must include the diagonal.

    The rows are eliminated in ascending order without exchanges, and what an elimination would
    add outside the entries of the matrix is dropped.
    """

    layout: SparseBlockLayout
    """The storage of one block, of the whole matrix."""

    def factor(self, matrix: jax.Array) -> tuple[IncompleteFactors, jax.Array]:
        """Factor `matrix`, and say whether every pivot is finite and not zero."""
        # An entry of L is kept times its pivot until the end, so every operation is a subtraction.
        entries = matrix.ravel()
        if self._elimination is not None:

            def eliminate(x: jax.Array, step: _Steps) -> tuple[jax.Array, None]:
                target, left, right, pivot = step
                return x.at[target].add(-(x[left] * (1.0 / x[pivot]) * x[right]), mode="drop"), None

            entries, _ = lax.scan(eliminate, entries, self._elimination)
        pivots = entries[self._diagonal]
        usable = jnp.all(jnp.isfinite(pivots) & (pivots != 0))
        rows, columns = self.layout.rows, self.layout.columns
        divided = jnp.where(
            rows > columns, entries * (1.0 / pivots[columns]), entries / pivots[rows]
        )
        return IncompleteFactors(divided, pivots), usable

    def solve(self, factors: IncompleteFactors, b: jax.Array) -> jax.Array:
        """Return the solution x of P x = b."""
        x = _substitute(self._lower, factors.entries, b) / factors.pivots
        return _substitute(self._upper, factors.entries, x)

    def solve_transposed(self, factors: IncompleteFactors, b: jax.Array) -> jax.Array:
        """Return the solution x of Pᵀ x = b."""
        x = _substitute(self._upper_transposed, factors.entries, b) / factors.pivots
        return _substitute(self._lower_transposed, factors.entries, x)

    # The operations, worked out on the host

    @cached_property
    def _diagonal(self) -> np.ndarray:
        rows, columns = self.layout.rows, self.layout.columns
        found = np.flatnonzero(rows == columns)
        return found[np.argsort(rows[found])]

    @cached_property
    def _elimination(self) -> _Steps | None:
        """The operations `entry (i, j) -= entry (i, k) * (1 / pivot k) * entry (k, j)`."""
        rows, columns = self.layout.rows.tolist(), self.layout.columns.tolist()
        by_row: list[dict[int, int]] = [{} for _ in range(self.layout.block_size)]
        for entry in np.lexsort((columns, rows)).tolist():
            by_row[rows[entry]][columns[entry]] = entry
        final = [0] * len(rows)  # the first step at which an entry has its last value
        operations = []
        for i, row in enumerate(by_row):
            for k, left in row.items():
                if k >= i:
                    break
                pivot = by_row[k][k]
                for j, right in by_row[k].items():
                    if j > k and (target := row.get(j)) is not None:
                        step = max(final[target], final[left], final[right], final[pivot])
                        final[target] = step + 1
                        operations.append((step, target, left, right, pivot))
        return _in_steps(operations, len(rows))

    @cached_property
    def _lower(self) -> _Steps | None:
        return self._substitution(self.layout.rows, self.layout.columns, ascending=True)

    @cached_property
    def _upper(self) -> _Steps | None:
        return self._substitution(self.layout.rows, self.layout.columns, ascending=False)

    @cached_property
    def _upper_transposed(self) -> _Steps | None:
        return self._substitution(self.layout.columns, self.layout.rows, ascending=True)

    @cached_property
    def _lower_transposed(self) -> _Steps | None:
        return self._substitution(self.layout.columns, self.layout.rows, ascending=False)

    def _substitution(
        self, targets: np.ndarray, sources: np.ndarray, *, ascending: bool
    ) -> _Steps | None:
        """Return the operations `x[target] -= entry * x[source]` of a triangular solve, whose
        unknowns are found in this order."""
        own = np.flatnonzero(targets > sources if ascending else targets < sources)
        own = own[np.argsort(sources[own] if ascending else -sources[own], kind="stable")]
        final = [0] * self.layout.block_size
        operations = []
        for entry, target, source in zip(
            own.tolist(), targets[own].tolist(), sources[own].tolist(), strict=True
        ):
            step = final[source]
            final[target] = max(final[target], step + 1)
            operations.append((step, target, source, entry))
        return _in_steps(operations, self.layout.block_size)


def _in_steps(operations: Sequence[Iterable[int]], size: int) -> _Steps | None:
    """Return operations, given as their step and their indices, as arrays of equal steps.

    A step with more operations than the average is divided, so the arrays hold at most about
    twice the operations. A target of `size` stands for none.
    """
    if not operations:
        return None
    step, *indices = np.array(operations, dtype=np.int64).T
    order = np.argsort(step, kind="stable")
    counts = np.bincount(step)
    width = -(-step.size // counts.size)
    # Keep whole steps when padding them still fits the same space bound.
    if counts.max() * counts.size <= 2 * step.size:
        width = int(counts.max())
    # The number of each operation in its step, and of the first part of each step.
    within = np.arange(step.size) - np.repeat(np.cumsum(counts) - counts, counts)
    parts = -(-counts // width)
    first = np.repeat(np.cumsum(parts) - parts, counts)
    place = first + within // width, within % width
    made = []
    for number, index in enumerate(indices):
        table = np.full((parts.sum(), width), size if number == 0 else 0, dtype=np.int32)
        table[place] = index[order]
        made.append(table)
    return tuple(made)


def _substitute(steps: _Steps | None, entries: jax.Array, x: jax.Array) -> jax.Array:
    if steps is None:
        return x

    def subtract(x: jax.Array, step: _Steps) -> tuple[jax.Array, None]:
        target, source, entry = step
        return x.at[target].add(-(entries[entry] * x[source]), mode="drop"), None

    return lax.scan(subtract, x, steps)[0]
