"""Solving a few cells with their whole blocks and partial pivoting.

A solver that uses the structure of its blocks can meet a cell that it cannot solve. This
happens in a device loop that takes a few of those cells at a time and makes no pass when
there are none, so the whole blocks of all cells never exist at once.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import lax

from . import equilibrate

_CELLS_AT_ONCE, _ELEMENTS_AT_ONCE = 64, 2**22
"""The most cells in one pass of the loop, and the most elements of their blocks."""


def replaced(
    chosen: jax.Array, value: Callable[[jax.Array, jax.Array], jax.Array], x: jax.Array, size: int
) -> jax.Array:
    """Return `x` with `value(cells, x[..., cells])` in the cells that are `chosen`.

    `value` is given a few cells in each pass, the more the smaller the `size` of a block.
    When there are fewer left, it is given the last cell in place of the others, and what it
    returns for those is not used.
    """
    count = chosen.size
    at_once = min(count, _CELLS_AT_ONCE, max(1, _ELEMENTS_AT_ONCE // size**2))

    selected = jnp.count_nonzero(chosen)
    (indices,) = jnp.nonzero(chosen, size=count, fill_value=count)

    def body(state: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        cursor, result = state
        found = indices.at[cursor + jnp.arange(at_once)].get(mode="fill", fill_value=count)
        cells = jnp.minimum(found, count - 1)
        new = value(cells, result[..., cells])
        result = result.at[..., found].set(new, mode="drop")
        return cursor + at_once, result

    return lax.while_loop(lambda state: state[0] < selected, body, (jnp.asarray(0), x))[1]


type Blocks = Callable[[jax.Array], jax.Array]
"""Returns the whole blocks of the cells it is given, indexed (row, column, cell)."""


def usable_with_blocks(accepted: jax.Array, blocks: Blocks, size: int) -> jax.Array:
    """Return for each cell whether it is `accepted` or its whole block can be factored."""
    return replaced(
        ~accepted,
        lambda cells, _: equilibrate.factor(blocks(cells), pivot=True)[1],
        accepted,
        size,
    )


def solve_with_blocks(
    x: jax.Array,
    b: jax.Array,
    *,
    accepted: jax.Array,
    spoiled: jax.Array,
    blocks: Blocks,
    solve: Callable[..., jax.Array],
) -> jax.Array:
    """Return `x` with the solutions from whole blocks in the cells that need them.

    These are the cells that are not `accepted`, and those whose solution is `spoiled`, which
    keep it where the whole block gives none that is finite. `solve` is `equilibrate.solve` or
    `equilibrate.solve_transposed`.
    """

    def value(cells: jax.Array, old: jax.Array) -> jax.Array:
        factors, usable = equilibrate.factor(blocks(cells), pivot=True)
        y = solve(factors, jnp.take(b, cells, axis=1), pivot=True)
        better = usable & jnp.all(jnp.isfinite(y), axis=0)
        return jnp.where(better | ~accepted[cells], y, old)

    return replaced(~accepted | spoiled, value, x, x.shape[0])
