"""A solver for vectors whose elements are in another order than its own."""

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any

import jax
import numpy as np

if TYPE_CHECKING:
    from . import LinearSolver


@dataclass(frozen=True, eq=False)
class Reordered:
    """`solver`, with vectors in the order of a leaf's states. The matrix is as `solver` has it."""

    solver: "LinearSolver"
    order: np.ndarray
    """int64: the place among the leaf's states of each unknown of `solver`."""

    @cached_property
    def _back(self) -> np.ndarray:
        return np.argsort(self.order)

    def factor(self, matrix: jax.Array) -> tuple[Any, jax.Array]:
        """Factor `matrix`, and say for each of its parts whether it can be solved."""
        return self.solver.factor(matrix)

    def solve(self, factors: Any, b: jax.Array) -> jax.Array:
        """Return the solution x of A x = b."""
        return self.solver.solve(factors, b[self.order])[self._back]

    def solve_transposed(self, factors: Any, b: jax.Array) -> jax.Array:
        """Return the solution x of Aᵀ x = b."""
        return self.solver.solve_transposed(factors, b[self.order])[self._back]
