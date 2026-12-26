"""Direct solvers for the matrices of the linearly implicit and implicit methods.

A method forms `shifted(layout, jacobian, sigma)`, factors it once per step attempt, and
solves with the factors as often as it needs. The solvers never raise in a program: a
matrix that cannot be factored gives a flag that is false, and the caller must then not
use what `solve` returns.
"""

from typing import Any, Protocol

import jax
import jax.numpy as jnp
import numpy as np

from ...errors import ConfigError, UnsupportedError
from ...operators.interface import MatrixLayout, SparseBlockLayout
from ...schedule import LinsolveSpec
from .block import BlockLU
from .block_reduction import ReducedBlockLU, independent_blocks, reduce_blocks
from .dense import DenseLU

__all__ = [
    "BlockLU",
    "DenseLU",
    "LinearSolver",
    "ReducedBlockLU",
    "independent_blocks",
    "make_solver",
    "reduce_blocks",
    "shifted",
]


class LinearSolver(Protocol):
    """A direct solver for matrices of one layout. It is static, like an operator."""

    def factor(self, matrix: jax.Array) -> tuple[Any, jax.Array]:
        """Factor `matrix`, stored as its layout says.

        Returns the factors, a pytree of arrays, and whether they can be used: a scalar for
        a dense matrix, one element per cell for a block-diagonal one.
        """

    def solve(self, factors: Any, b: jax.Array) -> jax.Array:
        """Return the solution x of A x = b, both in the order of the layout's positions."""

    def solve_transposed(self, factors: Any, b: jax.Array) -> jax.Array:
        """Return the solution x of Aᵀ x = b, from the factors of A."""


def shifted(
    layout: MatrixLayout,
    jacobian: jax.Array,
    sigma: jax.Array | float,
    algebraic: np.ndarray | None = None,
) -> jax.Array:
    """Return `sigma * M - jacobian` in the layout's storage.

    M is the identity, except that it is zero in the rows of the layout's states for which
    `algebraic` holds (spec/methods.md §14). A diagonal element is `sigma - J[i, i]`,
    rounded once, or `-J[i, i]`, and any other is `-J[i, j]`.
    """
    if isinstance(layout, SparseBlockLayout):
        diagonal = layout.rows == layout.columns
        if algebraic is not None:
            sigma = jnp.where(algebraic.reshape(-1, layout.cells)[layout.rows], 0.0, sigma)
        return jnp.where(diagonal[:, None], sigma - jacobian, -jacobian)
    _require_implemented(layout, None)
    size = layout.shape[0]
    if algebraic is not None:
        sigma = jnp.where(algebraic.reshape(size, 1, *layout.shape[2:]), 0.0, sigma)
    diagonal = jnp.eye(size, dtype=bool).reshape(size, size, *(1,) * (jacobian.ndim - 2))
    return jnp.where(diagonal, sigma - jacobian, -jacobian)


def make_solver(spec: LinsolveSpec, layout: MatrixLayout, node: str | None = None) -> LinearSolver:
    """Return the solver that `spec` asks for, for matrices stored as `layout` says.

    `node` is the id of the schedule node, for the error message.
    """
    if spec.kind not in ("dense_lu", "block_lu"):
        raise UnsupportedError(f"linsolve {spec.kind!r}", node)
    _require_implemented(layout, node)
    if spec.kind == "dense_lu":
        if layout.structure != "dense":
            raise UnsupportedError(f"linsolve 'dense_lu' on {layout.structure!r} storage", node)
        return DenseLU()
    if layout.structure != "block_diagonal":
        where = f" (schedule node {node!r})" if node is not None else ""
        raise ConfigError(f"linsolve 'block_lu' needs a block-diagonal Jacobian{where}")
    if spec.refine:
        raise UnsupportedError("linsolve 'block_lu' with iterative refinement", node)
    return BlockLU(pivot=spec.pivot is not False)


def _require_implemented(layout: MatrixLayout, node: str | None) -> None:
    if layout.structure not in ("dense", "block_diagonal"):
        raise UnsupportedError(f"a Jacobian in {layout.structure!r} storage", node)
