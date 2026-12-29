"""The rows of a matrix in any of the storages that a `solve` node factors.

The system of a nonlinear iteration differs from one row to the next: each row has a scale
and a shift of its own, and the row of an unknown that is held is that of the identity. A
vector here has one element for each of the layout's positions, in their order.
"""

from typing import cast

import jax
import jax.numpy as jnp
import numpy as np

from ...operators.interface import (
    BlockDiagonalLayout,
    CellBlockLayout,
    DecoupledLayout,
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


def product(layout: BlockLayout | DecoupledLayout, matrix: jax.Array, x: jax.Array) -> jax.Array:
    """Return the matrix times `x`."""
    return _product(layout, matrix, x, transposed=False)


def product_transposed(
    layout: BlockLayout | DecoupledLayout, matrix: jax.Array, x: jax.Array
) -> jax.Array:
    """Return the transposed matrix times `x`."""
    return _product(layout, matrix, x, transposed=True)


def _product(
    layout: BlockLayout | DecoupledLayout, matrix: jax.Array, x: jax.Array, *, transposed: bool
) -> jax.Array:
    if isinstance(layout, DecoupledLayout):
        inner, diagonal, couplings = layout.parts(matrix)
        coupled, decoupled = layout.coupled, layout.decoupled
        own = _product(cast(BlockLayout, layout.inner), inner, x[coupled], transposed=transposed)
        made = jnp.zeros_like(x).at[coupled].set(own).at[decoupled].set(diagonal * x[decoupled])
        to, read = layout.rows, layout.columns
        if transposed:
            to, read = read, to
        return made.at[to].add(couplings * x[read])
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


def ordered_product(layout: BlockLayout, matrix: jax.Array, x: jax.Array) -> jax.Array:
    """GMRES sums each row in ascending column order (§15.3)."""
    if isinstance(layout, CellBlockLayout):
        made = ordered_product(layout.blocks, matrix, x[layout.order])
        return jnp.zeros_like(made).at[layout.order].set(made)
    if isinstance(layout, SparseBlockLayout):
        rows, columns = layout.rows, layout.columns
        # Leaf layouts are already in row-major order. Reduced blocks need not be.
        if np.any(rows[1:] < rows[:-1]) or np.any(
            (rows[1:] == rows[:-1]) & (columns[1:] < columns[:-1])
        ):
            order = np.lexsort((columns, rows))
            rows, columns, matrix = rows[order], columns[order], matrix[order]
        by_cell = x.reshape(layout.block_size, layout.cells)
        terms = matrix * by_cell[columns]

        def add(i: jax.Array, result: jax.Array) -> jax.Array:
            return result.at[targets[i]].add(terms[i])

        targets = jnp.asarray(rows)
        return jax.lax.fori_loop(0, len(rows), add, jnp.zeros_like(by_cell)).ravel()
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


def finite_blocks(layout: BlockLayout, matrix: jax.Array) -> jax.Array:
    """Return for each block whether all its entries are finite, as a solver returns whether its
    factors can be used."""
    if isinstance(layout, CellBlockLayout):
        return finite_blocks(layout.blocks, matrix)
    if isinstance(layout, DenseLayout):
        return jnp.all(jnp.isfinite(matrix))
    return jnp.all(jnp.isfinite(matrix), axis=tuple(range(matrix.ndim - 1)))


def meets_transposed(
    layout: BlockLayout | DecoupledLayout,
    matrix: jax.Array,
    x: jax.Array,
    b: jax.Array,
    limit: float,
) -> jax.Array:
    """Return for each block whether `x` solves the transposed system with the right-hand side
    `b`, up to a residual of `limit` times `b`, both in the 2-norm of the block.

    A decoupled state is in no block. It takes one division, and does not count.
    """
    if isinstance(layout, DecoupledLayout):
        matrix, *_ = layout.parts(matrix)
        x, b, layout = x[layout.coupled], b[layout.coupled], cast(BlockLayout, layout.inner)
    rest = b - product_transposed(layout, matrix, x)
    if isinstance(layout, CellBlockLayout):
        rest, b, layout = rest[layout.order], b[layout.order], layout.blocks
    if isinstance(layout, DenseLayout):
        rest, b = rest[:, None], b[:, None]
    else:
        rest, b = (v.reshape(layout.block_size, layout.cells) for v in (rest, b))
    size = jnp.max(jnp.abs(b), axis=0)
    size = jnp.where(size == 0, 1.0, size)
    # The comparison is false for a NaN.
    return jnp.linalg.norm(rest / size, axis=0) <= limit * jnp.linalg.norm(b / size, axis=0)
