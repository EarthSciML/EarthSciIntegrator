"""The rows of a matrix in any of the storages that a `solve` node factors.

The system of a nonlinear iteration differs from one row to the next: each row has a scale
and a shift of its own, and the row of an unknown that is held is that of the identity. A
vector here has one element for each of the layout's positions, in their order.
"""

import jax
import jax.numpy as jnp
import numpy as np

from ...operators.interface import (
    BlockDiagonalLayout,
    CellBlockLayout,
    DenseLayout,
    SparseBlockLayout,
)

type BlockLayout = DenseLayout | BlockDiagonalLayout | SparseBlockLayout | CellBlockLayout


def by_row(layout: BlockLayout, x: jax.Array) -> jax.Array:
    """Return an array that broadcasts to a matrix and holds `x[i]` in every entry of row i."""
    if isinstance(layout, CellBlockLayout):
        return by_row(layout.blocks, x[layout.order])
    if isinstance(layout, DenseLayout):
        return x[:, None]
    by_cell = x.reshape(layout.block_size, layout.cells)
    if isinstance(layout, SparseBlockLayout):
        return by_cell[layout.rows]
    return by_cell[:, None]


def _by_column(layout: BlockLayout, x: jax.Array) -> jax.Array:
    """Return an array that broadcasts to a matrix and holds `x[j]` in every entry of column j."""
    if isinstance(layout, CellBlockLayout):
        return _by_column(layout.blocks, x[layout.order])
    if isinstance(layout, DenseLayout):
        return x
    by_cell = x.reshape(layout.block_size, layout.cells)
    return by_cell[layout.columns] if isinstance(layout, SparseBlockLayout) else by_cell


def _on_diagonal(layout: BlockLayout) -> np.ndarray:
    if isinstance(layout, CellBlockLayout):
        return _on_diagonal(layout.blocks)
    if isinstance(layout, SparseBlockLayout):
        return (layout.rows == layout.columns)[:, None]
    diagonal = np.eye(layout.shape[0], dtype=bool)
    return diagonal if isinstance(layout, DenseLayout) else diagonal[:, :, None]


def system_matrix(
    layout: BlockLayout,
    jacobian: jax.Array,
    scale: jax.Array,
    shift: jax.Array,
    held: jax.Array,
) -> jax.Array:
    """Return the matrix whose row i is that of `shift[i] I - scale[i] jacobian`, or of the
    identity where `held[i]`."""
    diagonal = _on_diagonal(layout)
    free = jnp.where(diagonal, by_row(layout, shift), 0.0) - by_row(layout, scale) * jacobian
    return jnp.where(by_row(layout, held), diagonal.astype(jacobian.dtype), free)


def without_columns(layout: BlockLayout, matrix: jax.Array, held: jax.Array) -> jax.Array:
    """Return the matrix with zeros in the columns of the `held` unknowns, but in their rows."""
    return jnp.where(_by_column(layout, held) & ~by_row(layout, held), 0.0, matrix)


def product(layout: BlockLayout, matrix: jax.Array, x: jax.Array) -> jax.Array:
    """Return the matrix times `x`."""
    return _product(layout, matrix, x, transposed=False)


def product_transposed(layout: BlockLayout, matrix: jax.Array, x: jax.Array) -> jax.Array:
    """Return the transposed matrix times `x`."""
    return _product(layout, matrix, x, transposed=True)


def _product(
    layout: BlockLayout, matrix: jax.Array, x: jax.Array, *, transposed: bool
) -> jax.Array:
    if isinstance(layout, CellBlockLayout):
        made = _product(layout.blocks, matrix, x[layout.order], transposed=transposed)
        return jnp.zeros_like(made).at[layout.order].set(made)
    if isinstance(layout, DenseLayout):
        return x @ matrix if transposed else matrix @ x
    by_cell = x.reshape(layout.block_size, layout.cells)
    if isinstance(layout, SparseBlockLayout):
        to, read = layout.rows, layout.columns
        if transposed:
            to, read = read, to
        made = jnp.zeros_like(by_cell).at[to].add(matrix * by_cell[read])
    else:
        made = jnp.einsum("crn,cn->rn" if transposed else "rcn,cn->rn", matrix, by_cell)
    return made.ravel()


def by_position(layout: BlockLayout, usable: jax.Array) -> jax.Array:
    """Return for each position whether the factors of its block can be used."""
    if isinstance(layout, CellBlockLayout):
        made = by_position(layout.blocks, usable)
        return jnp.zeros_like(made).at[layout.order].set(made)
    if isinstance(layout, DenseLayout):
        return jnp.broadcast_to(usable, layout.positions.shape)
    return jnp.broadcast_to(usable, (layout.block_size, layout.cells)).ravel()
