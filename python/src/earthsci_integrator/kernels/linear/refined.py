"""Iterative refinement, and factors in single precision (spec/methods.md §4.5)."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

import jax
import jax.numpy as jnp

from . import elimination
from .equilibrate import row_scales
from .rows import BlockLayout, product, product_transposed

if TYPE_CHECKING:
    from . import LinearSolver


class SingleFactors(NamedTuple):
    """Factors in f32 of a matrix whose rows were multiplied by `scales`, which are f64."""

    factors: Any
    scales: jax.Array


@dataclass(frozen=True)
class SinglePrecisionBlockLU:
    """`block_lu` of an f64 matrix with factors in f32.

    The rows are scaled as for factors in f64, but a matrix that then cannot be factored is not
    factored again without the scales, which could only be further from the range of f32. The
    right-hand side of each cell is brought to a largest element of 1, so its own magnitude does
    not have to fit.
    """

    pivot: bool = True

    def factor(self, matrix: jax.Array) -> tuple[SingleFactors, jax.Array]:
        """Factor every cell's block, and say for each whether its factors can be used."""
        scales = row_scales(matrix)
        scaled = (matrix * scales[:, None]).astype(jnp.float32)
        made = elimination.eliminate(scaled, pivot=self.pivot)
        return SingleFactors(made.factors, scales), made.usable

    def solve(self, factors: SingleFactors, b: jax.Array) -> jax.Array:
        """Return the solution x of A x = b."""
        scaled, size = _to_unit(b.reshape(factors.scales.shape) * factors.scales)
        x = elimination.substitute(factors.factors, scaled)
        return (x.astype(b.dtype) * size).reshape(b.shape)

    def solve_transposed(self, factors: SingleFactors, b: jax.Array) -> jax.Array:
        """Return the solution x of Aᵀ x = b."""
        unit, size = _to_unit(b.reshape(factors.scales.shape))
        y, _ = elimination.substitute_transposed(factors.factors, unit)
        return (y.astype(b.dtype) * size * factors.scales).reshape(b.shape)


def _to_unit(b: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Return `b` in f32, divided by the largest magnitude of each cell, and that."""
    size = jnp.max(jnp.abs(b), axis=0)
    size = jnp.where(size == 0, 1.0, size)
    return (b / size).astype(jnp.float32), size


class RefinedFactors(NamedTuple):
    matrix: jax.Array
    factors: Any


@dataclass(frozen=True, eq=False)
class Refined:
    """`solver`, whose solutions are corrected `sweeps` times.

    A sweep solves for the residual of the solution with the same factors and adds what it
    finds. The residual is formed in the precision of the matrix, and no sweep is left out.
    """

    solver: "LinearSolver"
    layout: BlockLayout
    sweeps: int

    def factor(self, matrix: jax.Array) -> tuple[RefinedFactors, jax.Array]:
        """Factor `matrix`, and say for each of its parts whether the factors can be used."""
        factors, usable = self.solver.factor(matrix)
        return RefinedFactors(matrix, factors), usable

    def solve(self, factors: RefinedFactors, b: jax.Array) -> jax.Array:
        """Return the solution x of A x = b."""
        x = self.solver.solve(factors.factors, b)
        for _ in range(self.sweeps):
            rest = b - product(self.layout, factors.matrix, x)
            x = x + self.solver.solve(factors.factors, rest)
        return x

    def solve_transposed(self, factors: RefinedFactors, b: jax.Array) -> jax.Array:
        """Return the solution x of Aᵀ x = b."""
        x = self.solver.solve_transposed(factors.factors, b)
        for _ in range(self.sweeps):
            rest = b - product_transposed(self.layout, factors.matrix, x)
            x = x + self.solver.solve_transposed(factors.factors, rest)
        return x
