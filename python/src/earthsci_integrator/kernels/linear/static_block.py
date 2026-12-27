"""The LU factorization of blocks in a given order, without exchanging rows.

This is `static_block_lu` of spec/methods.md §4.2. The order comes from the plan, and the
entries of a block and of its factors are fixed when the leaf is built. A small pivot in that
order can make a solution inaccurate, and nothing here checks for one: the solver that does is
`sparse_block_lu`. Rows are not scaled, which without exchanges would change no solution.
"""

import jax
import jax.numpy as jnp

from .block_reduction import FixedOrder


class StaticBlockLU(FixedOrder):
    """A solver for blocks stored by `reduction`'s entries, in the order of its pivots.

    Its flag has one element per cell. It is false where a pivot is zero or an element of the
    factors is not finite.
    """

    def factor(self, matrix: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Factor every cell's block, and say for each whether its factors can be used."""
        made = self.eliminate(matrix)
        return made.values, made.usable

    def solve(self, factors: jax.Array, b: jax.Array) -> jax.Array:
        """Return the solution x of A x = b."""
        by_cell = jnp.reshape(b, (self.reduction.size, -1))
        return self.substitute(factors, by_cell).reshape(b.shape)

    def solve_transposed(self, factors: jax.Array, b: jax.Array) -> jax.Array:
        """Return the solution x of Aᵀ x = b."""
        by_cell = jnp.reshape(b, (self.reduction.size, -1))
        return self.substitute_transposed(factors, by_cell)[0].reshape(b.shape)
