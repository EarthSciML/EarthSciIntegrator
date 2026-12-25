"""A solver for matrices with states that have no entries in their rows but the diagonal."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

import jax
import jax.numpy as jnp

from ...operators.interface import DecoupledLayout

if TYPE_CHECKING:
    from . import LinearSolver


class _Factors(NamedTuple):
    coupled: Any
    """Those of `DecoupledSolver.solver`."""
    diagonal: jax.Array
    couplings: jax.Array


@dataclass(frozen=True, eq=False)
class DecoupledSolver:
    """Solves for the decoupled states first, and with `solver` for the others."""

    solver: "LinearSolver"
    layout: DecoupledLayout

    def factor(self, matrix: jax.Array) -> tuple[_Factors, jax.Array]:
        """Factor `matrix`, and say for each part of the coupled states if it can be solved."""
        coupled, diagonal, couplings = self.layout.parts(matrix)
        factors, usable = self.solver.factor(coupled)
        return _Factors(factors, diagonal, couplings), usable

    def solve(self, factors: _Factors, b: jax.Array) -> jax.Array:
        """Return the solution x of A x = b."""
        layout = self.layout
        x = jnp.zeros_like(b).at[layout.decoupled].set(b[layout.decoupled] / factors.diagonal)
        moved = b.at[layout.rows].add(-factors.couplings * x[layout.columns])
        return x.at[layout.coupled].set(self.solver.solve(factors.coupled, moved[layout.coupled]))

    def solve_transposed(self, factors: _Factors, b: jax.Array) -> jax.Array:
        """Return the solution x of Aᵀ x = b."""
        layout = self.layout
        own = self.solver.solve_transposed(factors.coupled, b[layout.coupled])
        x = b.at[layout.coupled].set(own)
        moved = x.at[layout.columns].add(-factors.couplings * x[layout.rows])
        return moved.at[layout.decoupled].divide(factors.diagonal)
