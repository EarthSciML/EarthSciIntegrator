"""The LU factorization of one small matrix in each cell, all cells at once."""

from dataclasses import dataclass

import jax

from . import equilibrate
from .equilibrate import ScaledFactors


@dataclass(frozen=True)
class BlockLU:
    """`block_lu` on a block-diagonal matrix, indexed (row, column, cell).

    A vector holds state i of cell c at `i * cells + c`, as `BlockDiagonalLayout` orders
    the states. The flag has one element per cell. Each cell chooses its own pivots, and
    is solved again without row scaling on its own, so a singular cell changes no other.
    """

    pivot: bool = True
    """Whether rows are exchanged."""

    def factor(self, matrix: jax.Array) -> tuple[ScaledFactors, jax.Array]:
        """Factor every cell's block, and say for each whether its factors can be used."""
        return equilibrate.factor(matrix, pivot=self.pivot)

    def solve(self, factors: ScaledFactors, b: jax.Array) -> jax.Array:
        """Return the solution x of A x = b."""
        x = equilibrate.solve(factors, b.reshape(factors.scales.shape), pivot=self.pivot)
        return x.reshape(b.shape)

    def solve_transposed(self, factors: ScaledFactors, b: jax.Array) -> jax.Array:
        """Return the solution x of Aᵀ x = b."""
        by_cell = b.reshape(factors.scales.shape)
        return equilibrate.solve_transposed(factors, by_cell, pivot=self.pivot).reshape(b.shape)
