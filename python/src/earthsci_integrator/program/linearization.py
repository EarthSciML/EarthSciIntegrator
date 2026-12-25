"""The matrices of a leaf with a linearly implicit or an implicit method.

Each operator returns its Jacobian over its own states in its own storage. The leaf's
matrix is over the leaf's states, in the storage that the leaf's `linsolve` factors, and
every operator's Jacobian is added into it.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..errors import ConfigError, UnsupportedError
from ..kernels.explicit import first_failed
from ..kernels.linear import LinearSolver, make_solver
from ..kernels.linearized import Linearized
from ..numerics import call_operator
from ..operators.interface import (
    BlockDiagonalLayout,
    DenseLayout,
    Evaluation,
    Forcing,
    MatrixLayout,
    Operator,
    no_document_fault,
)
from ..schedule import StepOptions
from .bindings import as_index
from .context import BuildContext


class _Entry(NamedTuple):
    """An operator whose Jacobian enters the leaf's matrix, and where."""

    operator: Operator
    rows: np.ndarray | None
    """The row, and the column, in the leaf's matrix of each row of the operator's: one
    per state, per state and cell for blocks inside a dense matrix, or one per block row
    for blocks inside blocks. One past the last for states that the leaf does not advance.
    `None` when the two matrices have the same rows."""


@dataclass(frozen=True, eq=False)
class Linearization:
    """How a leaf forms its Jacobian and its time derivative, and solves with them."""

    layout: MatrixLayout
    """The storage of the leaf's matrices, over all the states the leaf advances."""
    solver: LinearSolver
    entries: tuple[_Entry, ...]

    def jacobian(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        """Return the sum of the operators' Jacobians at the model state `u`."""
        matrix, fault = jnp.zeros(self.layout.shape, u.dtype), no_document_fault()
        for operator, rows in self.entries:
            evaluation = call_operator(operator.jac, u, p, t, forcing)
            if rows is None:
                matrix = matrix + evaluation.value
            else:
                # States the leaf does not advance have no row or column in its matrix.
                place = matrix.at[rows[:, None], rows[None, :]]
                matrix = place.add(evaluation.value, mode="drop")
            fault = first_failed(fault, evaluation.fault)
        return Evaluation(matrix, fault)

    def time_derivative(
        self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing
    ) -> Evaluation:
        """Return the sum of the time derivatives of the operators that depend on time."""
        positions = self.layout.positions
        value, fault = jnp.zeros(positions.size, u.dtype), no_document_fault()
        for operator, _ in self.entries:
            if operator.depends_on_t:
                evaluation = call_operator(operator.ft, u, p, t, forcing)
                part = as_index(np.searchsorted(positions, operator.writes))
                value = value.at[part].add(evaluation.value)
                fault = first_failed(fault, evaluation.fault)
        return Evaluation(value, fault)

    def at_step(
        self, place: Callable[[jax.Array], jax.Array], p: jax.Array, forcing: Forcing
    ) -> Linearized:
        """Return what a step's kernel takes, as functions of the leaf's states.

        `place` returns the model state with the leaf's states in it.
        """
        depends_on_t = any(operator.depends_on_t for operator, _ in self.entries)
        return Linearized(
            jac=lambda u, t: self.jacobian(place(u), p, t, forcing),
            ft=(lambda u, t: self.time_derivative(place(u), p, t, forcing))
            if depends_on_t
            else None,
            layout=self.layout,
            solver=self.solver,
        )


def build_linearization(
    node: StepOptions,
    context: BuildContext,
    positions: np.ndarray,
    operators: Sequence[str] | None = None,
) -> Linearization:
    """Return the linearization of a leaf that advances the states at `positions`.

    `operators` names those whose Jacobian the method forms, by default all of the leaf's.

    The leaf's `linsolve` decides the storage. `dense_lu` factors one matrix over all the
    states, whatever the operators' storage. `block_lu` factors one block per cell, which
    needs every operator to be block-diagonal over the same cells, with whole rows of
    cells in the leaf's order; otherwise this raises `ConfigError`.
    """
    if node.linsolve is None:
        raise ConfigError(f"schedule node {node.id!r}: alg {node.alg!r} needs a linsolve")
    if node.jacobian != "symbolic":
        raise UnsupportedError(f"jacobian {node.jacobian!r}", node.id)
    names = node.operators if operators is None else operators
    chosen = [context.problem.operators[name] for name in names]
    for operator in chosen:
        if operator.layout.structure not in ("dense", "block_diagonal"):
            raise UnsupportedError(f"a Jacobian in {operator.layout.structure!r} storage", node.id)
    layout: MatrixLayout = DenseLayout(positions)
    if node.linsolve.kind == "block_lu":
        layout = _block_layout(positions, chosen, node.id)
    return Linearization(
        layout=layout,
        solver=make_solver(node.linsolve, layout, node.id),
        entries=tuple(_Entry(operator, _rows(operator, layout, node.id)) for operator in chosen),
    )


def supports_block_lu(operators: Sequence[Operator]) -> bool:
    """Whether the combined leaf can store every operator in whole rows of cells."""
    positions = np.unique(np.concatenate([operator.writes for operator in operators]))
    try:
        layout = _block_layout(positions, operators, "auto")
        for operator in operators:
            _rows(operator, layout, "auto")
    except ConfigError:
        return False
    return True


def _block_layout(
    positions: np.ndarray, operators: Sequence[Operator], node: str
) -> BlockDiagonalLayout:
    """Return the storage of one block per cell over `positions`."""
    cells = {
        operator.layout.cells if isinstance(operator.layout, BlockDiagonalLayout) else None
        for operator in operators
    }
    if len(cells) == 1 and (count := cells.pop()) is not None and positions.size % count == 0:
        return BlockDiagonalLayout(positions, cells=count, block_size=positions.size // count)
    raise _no_blocks(node)


def _no_blocks(node: str) -> ConfigError:
    return ConfigError(
        f"schedule node {node!r}: linsolve 'block_lu' needs operators whose Jacobians are "
        "block-diagonal over the same cells; 'dense_lu' takes any"
    )


def _rows(operator: Operator, layout: MatrixLayout, node: str) -> np.ndarray | None:
    """Return `_Entry.rows` of an operator in a leaf's matrix."""
    own = operator.layout
    states = own.positions
    if own.structure == layout.structure and np.array_equal(states, layout.positions):
        return None
    size = layout.positions.size
    found = np.minimum(np.searchsorted(layout.positions, states), size - 1)
    found = np.where(layout.positions[found] == states, found, size)
    if isinstance(own, BlockDiagonalLayout):
        found = found.reshape(own.block_size, own.cells)
        if isinstance(layout, BlockDiagonalLayout):
            # Each row of the operator's blocks is one row of the leaf's, or none of it is.
            rows, cell = np.divmod(found[:, 0], layout.cells)
            expected = rows[:, None] * layout.cells + np.arange(layout.cells)
            outside = np.all(found == size, axis=1)
            if not np.all(outside | ((cell == 0) & np.all(found == expected, axis=1))):
                raise _no_blocks(node)
            return rows
    return found
