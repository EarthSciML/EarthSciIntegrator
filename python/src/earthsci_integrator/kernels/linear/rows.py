"""The rows of a matrix in any of the storages that a `solve` node factors.

The system of a nonlinear iteration differs from one row to the next: each row has a scale
and a shift of its own, and the row of an unknown that is held is that of the identity. A
vector here has one element for each of the layout's positions, in their order.
"""

from typing import cast

import jax
import jax.numpy as jnp
import numpy as np

from ...numerics import total
from ...operators.interface import (
    BlockDiagonalLayout,
    CellBlockLayout,
    DecoupledLayout,
    DenseLayout,
    SparseBlockLayout,
)

type BlockLayout = DenseLayout | BlockDiagonalLayout | SparseBlockLayout | CellBlockLayout

_GROUP = 8
"""The most terms of a row that one pass of a sparse product adds up. It is a power of 2."""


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
    """Return the matrix times `x`.

    The stored terms of a row are added as `numerics.total` adds them, in ascending order of the
    columns. Only the couplings of a `DecoupledLayout` are added to that
    sum afterwards, in an order that the compiler chooses.
    """
    return _product(layout, matrix, x, transposed=False)


def product_transposed(
    layout: BlockLayout | DecoupledLayout, matrix: jax.Array, x: jax.Array
) -> jax.Array:
    """Return the transposed matrix times `x`, summed as in `product`."""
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
        return total(matrix * x[:, None]) if transposed else total(matrix * x, axis=1)
    by_cell = x.reshape(layout.block_size, layout.cells)
    if isinstance(layout, SparseBlockLayout):
        to, read = layout.rows, layout.columns
        if transposed:
            to, read = read, to
        # The layout of a leaf is in this order already. That of reduced blocks need not be.
        if np.any((to[1:] < to[:-1]) | ((to[1:] == to[:-1]) & (read[1:] < read[:-1]))):
            order = np.lexsort((read, to))
            to, read, matrix = to[order], read[order], matrix[order]
        return _sum_rows(to, matrix * by_cell[read], layout.block_size).ravel()
    terms = matrix * (by_cell[:, None] if transposed else by_cell)
    return total(terms, axis=0 if transposed else 1).ravel()


def _sum_rows(rows: np.ndarray, terms: jax.Array, count: int) -> jax.Array:
    """Return the sum of the terms of each of `count` rows, as `total` of the row's terms alone.

    `rows` holds the row of each term, in ascending order. The terms are summed in groups of
    `_GROUP`, then the sums of the groups in the same way until each row has one. Because
    `_GROUP` is a power of 2, this adds the pairs that `total` does, and the tables stay in
    proportion to the terms and the rows also where one row is much longer than the others.
    """
    active = np.arange(count)
    counts = np.bincount(rows, minlength=count)
    levels: list[jax.Array] = []
    result = np.empty(count, dtype=int)
    offset = 0
    while True:
        groups = np.maximum(-(-counts // _GROUP), 1)
        number = np.arange(rows.size) - (np.cumsum(counts) - counts)[rows]
        starts = np.cumsum(groups) - groups
        group = starts[rows] + number // _GROUP
        most = min(int(counts.max(initial=0)), _GROUP)
        table = np.full((most, int(groups.sum())), rows.size)
        table[number % _GROUP, group] = np.arange(rows.size)
        terms = total(terms.at[table].get(mode="fill", fill_value=0.0))

        # Remember each finished row's position in the concatenated levels.
        done = groups == 1
        if done.all() and not levels:
            return terms
        if done.any():
            levels.append(terms)
            result[active[done]] = offset + starts[done]
            if done.all():
                return jnp.concatenate(levels)[result]

            offset += len(terms)
            terms = terms[np.repeat(~done, groups)]
            active = active[~done]
            groups = groups[~done]
        counts = groups
        rows = np.repeat(np.arange(active.size), counts)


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
