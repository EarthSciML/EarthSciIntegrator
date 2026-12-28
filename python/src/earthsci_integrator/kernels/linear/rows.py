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
    if isinstance(layout, CellBlockLayout):
        made = product(layout.blocks, matrix, x[layout.order])
        return jnp.zeros_like(made).at[layout.order].set(made)
    if isinstance(layout, DenseLayout):
        return matrix @ x
    by_cell = x.reshape(layout.block_size, layout.cells)
    if isinstance(layout, SparseBlockLayout):
        made = jnp.zeros_like(by_cell).at[layout.rows].add(matrix * by_cell[layout.columns])
    else:
        made = jnp.einsum("rcn,cn->rn", matrix, by_cell)
    return made.ravel()


def ordered_product(layout: BlockLayout, matrix: jax.Array, x: jax.Array) -> jax.Array:
    """GMRES sums each row in ascending column order (§15.3)."""
    if isinstance(layout, CellBlockLayout):
        made = ordered_product(layout.blocks, matrix, x[layout.order])
        return jnp.zeros_like(made).at[layout.order].set(made)
    if isinstance(layout, SparseBlockLayout):
        order = np.lexsort((layout.columns, layout.rows))
        by_cell = x.reshape(layout.block_size, layout.cells)
        terms = matrix[order] * by_cell[layout.columns[order]]

        def add(i: jax.Array, result: jax.Array) -> jax.Array:
            return result.at[rows[i]].add(terms[i])

        rows = jnp.asarray(layout.rows[order])
        return jax.lax.fori_loop(0, len(order), add, jnp.zeros_like(by_cell)).ravel()
    vector = x if isinstance(layout, DenseLayout) else x.reshape(layout.block_size, layout.cells)
    terms = jnp.moveaxis(matrix * vector, 1, 0)
    return jax.lax.scan(lambda y, term: (y + term, None), jnp.zeros_like(vector), terms)[0].ravel()


def by_position(layout: BlockLayout, usable: jax.Array) -> jax.Array:
    """Return for each position whether the factors of its block can be used."""
    if isinstance(layout, CellBlockLayout):
        made = by_position(layout.blocks, usable)
        return jnp.zeros_like(made).at[layout.order].set(made)
    if isinstance(layout, DenseLayout):
        return jnp.broadcast_to(usable, layout.positions.shape)
    return jnp.broadcast_to(usable, (layout.block_size, layout.cells)).ravel()
