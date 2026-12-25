"""Solvers for the matrices of the linearly implicit and implicit methods.

A method forms `shifted(layout, jacobian, sigma)`, factors it once per step attempt, and
solves with the factors as often as it needs. The solvers never raise in a program: a
matrix that cannot be factored gives a flag that is false, and the caller must then not
use what `solve` returns. An iterative solver that does not converge returns NaN.
"""

from collections.abc import Callable, Sequence
from typing import Any, Literal, Protocol

import jax
import jax.numpy as jnp
import numpy as np

from ...errors import ConfigError, UnsupportedError
from ...operators.interface import (
    BlockDiagonalLayout,
    CellBlockLayout,
    ColumnLayout,
    DecoupledLayout,
    MatrixLayout,
    SparseBlockLayout,
)
from ...schedule import LinsolveSpec
from .banded import BandedLU
from .block import BlockLU
from .block_reduction import (
    BlockReduction,
    ReducedBlockLU,
    independent_blocks,
    reduce_blocks,
)
from .decoupled import DecoupledSolver
from .dense import DenseLU
from .incomplete import IncompleteLU
from .krylov import DEFAULT_TOLERANCE, GMRES, DiagonalPreconditioner, Unpreconditioned
from .refined import Refined, SinglePrecisionBlockLU
from .reordered import Reordered
from .static_block import StaticBlockLU

__all__ = [
    "GMRES",
    "BandedLU",
    "BlockLU",
    "DecoupledSolver",
    "DenseLU",
    "DiagonalPreconditioner",
    "IncompleteLU",
    "LinearSolver",
    "ReducedBlockLU",
    "Refined",
    "Reordered",
    "SinglePrecisionBlockLU",
    "StaticBlockLU",
    "Unpreconditioned",
    "independent_blocks",
    "make_solver",
    "reduce_blocks",
    "require_supported_solver",
    "shifted",
]


class LinearSolver(Protocol):
    """A solver for matrices of one layout. It is static, like an operator."""

    def factor(self, matrix: jax.Array) -> tuple[Any, jax.Array]:
        """Factor `matrix`, stored as its layout says.

        Returns the factors, a pytree of arrays, and whether they can be used: a scalar for
        a dense matrix, and otherwise one element per cell or column.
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
    if isinstance(layout, DecoupledLayout):
        inner, diagonal, couplings = layout.parts(jacobian)
        own = held = None
        if algebraic is not None:
            own, held = algebraic[layout.coupled], algebraic[layout.decoupled]
        diagonal = (sigma if held is None else jnp.where(held, 0.0, sigma)) - diagonal
        return jnp.concatenate(
            [shifted(layout.inner, inner, sigma, own).ravel(), diagonal, -couplings]
        )
    if isinstance(layout, CellBlockLayout):
        own = None if algebraic is None else algebraic[layout.order]
        return shifted(layout.blocks, jacobian, sigma, own)
    if isinstance(layout, ColumnLayout):
        at = layout.diagonal
        if algebraic is not None:
            sigma = jnp.where(algebraic[layout.order].reshape(at.size, -1), 0.0, sigma)
        return jnp.negative(jacobian).at[at].set(sigma - jacobian[at])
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


SOLVERS = ("dense_lu", "block_lu", "sparse_block_lu", "static_block_lu", "banded", "gmres")
"""The kinds of `linsolve` that `make_solver` knows."""
DIRECT_SOLVERS = SOLVERS

_PRECONDITIONERS = ("bjacobi_ilu0", "none")

UNSUPPORTED_SOLVERS: tuple[tuple[str, Callable[[LinsolveSpec], bool]], ...] = (
    ("linsolve {0.kind!r}", lambda spec: spec.kind not in SOLVERS),
    (
        "linsolve {0.kind!r} with precond {0.precond!r}",
        lambda spec: spec.precond not in (None, *_PRECONDITIONERS),
    ),
    (
        "linsolve {0.kind!r} with fallback {0.fallback!r}",
        lambda spec: spec.fallback not in (None, *_PRECONDITIONERS),
    ),
    (
        "linsolve {0.kind!r} with iterative refinement",
        lambda spec: bool(spec.refine) and spec.kind != "block_lu",
    ),
)
"""What a linear solver cannot be, each with whether it is so.

The specification names the solvers `block_tridiagonal`, `bicgstab` and `matrix_free` and the
preconditioners `asm_lu` and `column_bjacobi` without an algorithm, and has `sparse_block_lu`
require zero sweeps of refinement (spec/run-config.md §4.2)."""


def require_supported_solver(spec: LinsolveSpec, node: str | None = None) -> None:
    """Raise `UnsupportedError` for a solver, or an option of one, that this package lacks."""
    for construct, applies in UNSUPPORTED_SOLVERS:
        if applies(spec):
            raise UnsupportedError(construct.format(spec), node)


def make_solver(
    spec: LinsolveSpec,
    layout: MatrixLayout,
    node: str | None = None,
    elimination: Sequence[int] | None = None,
    factors: Literal["f64", "f32"] = "f64",
) -> LinearSolver:
    """Return the solver that `spec` asks for, for matrices stored as `layout` says.

    `node` is the id of the schedule node, for the error message. `static_block_lu` needs
    `elimination`, the order in which it eliminates the unknowns of a block. `factors` is the
    precision of the factors, which only those of `block_lu` can have below f64.
    """
    require_supported_solver(spec, node)
    if factors != "f64" and spec.kind != "block_lu":
        raise UnsupportedError(f"factors in {factors} of linsolve {spec.kind!r}", node)
    if isinstance(layout, DecoupledLayout):
        inner = make_solver(spec, layout.inner, node, elimination, factors)
        return DecoupledSolver(inner, layout)
    where = f" (schedule node {node!r})" if node is not None else ""
    if spec.kind == "gmres":
        if not isinstance(layout, SparseBlockLayout) or layout.cells != 1:
            raise ConfigError(f"linsolve 'gmres' needs a Jacobian stored by its entries{where}")
        return GMRES(
            layout,
            _preconditioner(spec.precond or "bjacobi_ilu0", layout),
            fallback=_preconditioner(spec.fallback, layout) if spec.fallback else None,
            restart=spec.restart,
            maxiter=spec.maxiter,
            rtol=DEFAULT_TOLERANCE if spec.rtol is None else spec.rtol,
        )
    if spec.kind == "banded":
        if not isinstance(layout, ColumnLayout):
            raise ConfigError(f"linsolve 'banded' needs a Jacobian stored by columns{where}")
        solver = BandedLU(layout.size, layout.border, layout.lower, layout.upper)
        return Reordered(solver, layout.order)
    if isinstance(layout, CellBlockLayout) and spec.kind in ("block_lu", "sparse_block_lu"):
        return Reordered(make_solver(spec, layout.blocks, node, factors=factors), layout.order)
    if spec.kind in ("sparse_block_lu", "static_block_lu") and isinstance(
        layout, SparseBlockLayout
    ):
        reduction = _reduction_of(layout, elimination)
        if reduction is not None and spec.kind == "static_block_lu" and elimination is not None:
            return StaticBlockLU(reduction)
        if reduction is not None and spec.kind == "sparse_block_lu":
            return ReducedBlockLU(reduction, pivot=True)
    if spec.kind == "static_block_lu":
        raise ConfigError(
            f"linsolve 'static_block_lu' needs blocks with a recorded elimination order{where}"
        )
    _require_implemented(layout, node)
    if spec.kind == "dense_lu":
        if layout.structure != "dense":
            raise UnsupportedError(f"linsolve 'dense_lu' on {layout.structure!r} storage", node)
        return DenseLU()
    if layout.structure != "block_diagonal":
        raise ConfigError(f"linsolve {spec.kind!r} needs a block-diagonal Jacobian{where}")
    pivot = spec.pivot is not False
    blocks = BlockLU(pivot) if factors == "f64" else SinglePrecisionBlockLU(pivot)
    if not spec.refine:
        return blocks
    assert isinstance(layout, BlockDiagonalLayout)
    return Refined(blocks, layout, spec.refine)


def _preconditioner(name: str, layout: SparseBlockLayout) -> LinearSolver:
    return Unpreconditioned() if name == "none" else IncompleteLU(layout)


def _reduction_of(
    layout: SparseBlockLayout, elimination: Sequence[int] | None
) -> BlockReduction | None:
    """Return the elimination of blocks stored so, in this order if one is given.

    It is `None` where the zeros save too little, and where the entries are not stored in the
    order of `BlockReduction.layout`, which is the only one that its solvers take.
    """
    entries = layout.block_size, layout.rows.tolist(), layout.columns.tolist()
    if elimination is not None:
        reduction = BlockReduction.in_order(*entries, elimination)
    elif (found := BlockReduction.from_pattern(*entries)) is not None:
        reduction = found
    else:
        return None
    stored = reduction.layout(layout.positions)
    same = np.array_equal(stored.rows, layout.rows) and np.array_equal(
        stored.columns, layout.columns
    )
    return reduction if same else None


def _require_implemented(layout: MatrixLayout, node: str | None) -> None:
    if layout.structure not in ("dense", "block_diagonal"):
        raise UnsupportedError(f"a Jacobian in {layout.structure!r} storage", node)
