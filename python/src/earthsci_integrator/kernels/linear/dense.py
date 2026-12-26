"""The LU factorization of a whole matrix, with partial pivoting."""

from dataclasses import dataclass

import jax

from . import equilibrate
from .equilibrate import ScaledFactors


@dataclass(frozen=True)
class DenseLU:
    """`dense_lu`: one matrix of N by N. Its flag is a scalar."""

    def factor(self, matrix: jax.Array) -> tuple[ScaledFactors, jax.Array]:
        """Factor `matrix`, and say whether the factors can be used."""
        return equilibrate.factor(matrix, pivot=True)

    def solve(self, factors: ScaledFactors, b: jax.Array) -> jax.Array:
        """Return the solution x of A x = b."""
        return equilibrate.solve(factors, b, pivot=True)

    def solve_transposed(self, factors: ScaledFactors, b: jax.Array) -> jax.Array:
        """Return the solution x of Aᵀ x = b."""
        return equilibrate.solve_transposed(factors, b, pivot=True)
