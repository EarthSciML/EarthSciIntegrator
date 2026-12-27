"""What the linearly implicit and the implicit methods read besides the right-hand side, and
the work that every method counts."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np

from ..operators.interface import DecoupledLayout, Evaluation, MatrixLayout
from .linear import LeafGMRES, LinearSolver, shifted
from .linear.rows import BlockLayout, product

type Derivative = Callable[[jax.Array, jax.Array], Evaluation]
"""A derivative of a leaf's right-hand side, from the leaf's states and the time."""

type SolveCorrection = Callable[[Callable[[jax.Array], jax.Array], jax.Array, jax.Array], jax.Array]
"""Takes the product with the matrix of a linear system, the right-hand side and the solution that
was found, and returns the solution to use. The checks of a gradient need one, because the
derivative of a step is that of the exact solutions of its systems."""


@dataclass(frozen=True, eq=False)
class Linearized:
    """A leaf's derivatives in one step, with the solver for the matrices made of them.

    Parameters and forcing are already bound. Both derivatives protect their results, as
    the right-hand side does.
    """

    jac: Derivative
    """The Jacobian, stored as `layout` says."""
    ft: Derivative | None
    """The partial time derivative, over the leaf's states. `None` when no operator of the
    leaf depends on time."""
    layout: MatrixLayout
    """The storage of the leaf's matrices. Its positions are the leaf's states."""
    solver: LinearSolver
    algebraic: np.ndarray | None = None
    """bool: the rows of algebraic equations, which are 0 = f. `None` when every row is
    u' = f (spec/methods.md §14.1)."""
    correct: SolveCorrection | None = None
    """What replaces every solution of a solver that does not solve to the rounding of f64."""

    @property
    def may_miss(self) -> bool:
        """Whether a solution can be NaN although the factors can be used."""
        return isinstance(self.solver, LeafGMRES)

    def of_differential(self, value: jax.Array) -> jax.Array:
        """Return `value` with zeros in the rows of the algebraic equations.

        It is the product of the mass matrix M with `value`.
        """
        return of_differential_rows(self.algebraic, value)

    def factor(self, jacobian: jax.Array, sigma: jax.Array) -> tuple[Any, jax.Array]:
        """Factor `sigma * M - jacobian`, where M is the identity unless there are algebraic
        rows.

        Returns the factors and whether they can be used: a scalar for a dense matrix, one
        element per cell for a block-diagonal one.
        """
        matrix = shifted(self.layout, jacobian, sigma, self.algebraic)
        factors, usable = self.solver.factor(matrix)
        return (factors if self.correct is None else (matrix, factors)), usable

    def solve(self, factors: Any, b: jax.Array) -> jax.Array:
        """Solve with the factors. The result means nothing where they cannot be used."""
        if self.correct is None:
            return self.solver.solve(factors, b)
        matrix, factors = factors
        layout = cast(BlockLayout | DecoupledLayout, self.layout)
        return self.correct(lambda x: product(layout, matrix, x), b, self.solver.solve(factors, b))


def of_differential_rows(algebraic: np.ndarray | None, value: jax.Array) -> jax.Array:
    """Return `value` with zeros in the rows that `algebraic` marks, if there are any."""
    return value if algebraic is None else jnp.where(algebraic, 0.0, value)


class Work(NamedTuple):
    """The work of one step attempt, or its total, as spec/profile.md §3.2 counts it.

    Every field is an int64 count. A method leaves out what it never does.
    """

    rhs: jax.Array
    """Evaluations of the leaf's right-hand side."""
    jacobians: jax.Array | int = 0
    """Jacobians formed, each the sum over the leaf's operators."""
    factorizations: jax.Array | int = 0
    """Matrices factored. A retry without row scaling is not another one, and the blocks
    of all cells together are one."""
    newton_solves: jax.Array | int = 0
    """Stage equations given to Newton's method."""
    newton_iterations: jax.Array | int = 0
    """Its iterations, each with one solve and one evaluation, which `rhs` counts too."""


def no_work() -> Work:
    """Return the total before any step attempt."""
    return Work(*(jnp.int64(0) for _ in Work._fields))
