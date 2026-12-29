"""The storage of a leaf's matrix by cells or by columns of the model's grid.

Which one a leaf can have follows from its states' index sets and from what its operators'
Jacobians join (spec/operator-interface.md §4 and §8.3). It is worked out once, on the host.
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np

from ..errors import ConfigError
from ..kernels.linear import reduce_blocks
from ..kernels.linear.block_reduction import BlockReduction
from ..operators.interface import (
    BlockDiagonalLayout,
    CellBlockLayout,
    ColumnLayout,
    Couplings,
    DecoupledLayout,
    DenseLayout,
    MatrixLayout,
    Operator,
    SparseBlockLayout,
)
from ..problem import StateLayout, StateVariable

type Entries = tuple[np.ndarray, np.ndarray]
"""The rows and the columns of some entries of a matrix."""


# What operators join


def stored_entries(layout: MatrixLayout) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the entries that an operator's array holds: the places in `layout.positions` of
    the row and the column of each, and where it is in the array when that is flattened."""
    size = layout.positions.size
    if isinstance(layout, DenseLayout):
        if layout.pattern is None:
            rows, columns = (x.ravel() for x in np.indices((size, size)))
        else:
            # An entry may be listed twice, or be on the diagonal.
            listed = layout.pattern[0] * size + layout.pattern[1]
            rows, columns = np.divmod(np.union1d(listed, np.arange(size) * (size + 1)), size)
        return rows, columns, rows * size + columns
    if isinstance(layout, SparseBlockLayout):
        row, column = layout.rows, layout.columns
    else:
        assert isinstance(layout, BlockDiagonalLayout)
        row, column = (x.ravel() for x in np.indices((layout.block_size, layout.block_size)))
    cell = np.arange(layout.cells)
    rows, columns = ((x[:, None] * layout.cells + cell).ravel() for x in (row, column))
    return rows, columns, np.arange(rows.size)


def unique_indices(indices: np.ndarray) -> np.ndarray:
    """Return distinct indices in order using NumPy's linear-time stable integer radix sort."""
    keys = np.sort(indices, kind="stable")
    return keys[np.r_[True, keys[1:] != keys[:-1]]] if keys.size else keys


def state_places(states: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Map model indices to leaf positions, with a sentinel for states outside the leaf."""
    first, last = positions[0], positions[-1]
    inverse = np.full(last - first + 2, positions.size, dtype=np.int64)
    inverse[positions - first] = np.arange(positions.size)
    inside = (states >= first) & (states <= last)
    return inverse[np.where(inside, states - first, -1)]


def entries_among(
    operator: Any, positions: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the entries of an operator's Jacobian between the states at `positions`.

    These are the places in `positions` of the row and the column of each, and which of all its
    entries they are.
    """
    if hasattr(operator, "entries"):
        rows, columns = operator.entries
    else:
        rows, columns, _ = stored_entries(operator.layout)
        rows, columns = operator.layout.positions[rows], operator.layout.positions[columns]
    rows, columns = state_places(rows, positions), state_places(columns, positions)
    inside = np.flatnonzero((rows < positions.size) & (columns < positions.size))
    return rows[inside], columns[inside], inside


def _all_entries(operators: Sequence[Operator], positions: np.ndarray) -> Entries:
    found = [entries_among(operator, positions)[:2] for operator in operators]
    rows, columns = (np.concatenate(part) for part in zip(*found, strict=True))
    return rows, columns


def _couplings(operator: Any, refuse: "_Refusal") -> Couplings:
    couplings: Couplings | None = getattr(operator, "couplings", None)
    if couplings is None:
        raise refuse(f"nothing says what the Jacobian of operator {operator.name!r} joins")
    return couplings


class _Refusal(NamedTuple):
    """Makes the error for a leaf that cannot have the storage its solver needs."""

    node: str
    kind: str
    storage: str

    def __call__(self, reason: str) -> ConfigError:
        return ConfigError(
            f"schedule node {self.node!r}: linsolve {self.kind!r} needs a Jacobian stored by "
            f"{self.storage}, and {reason}"
        )


# The states of a leaf


def _whole_states(
    model: StateLayout, positions: np.ndarray, refuse: _Refusal
) -> list[StateVariable]:
    """Return the states at `positions`, which must be whole and name their dimensions."""
    found = []
    for state in model.variables:
        start, end = np.searchsorted(positions, [state.offset, state.offset + state.size])
        if start == end:
            continue
        if end - start != state.size:
            raise refuse(f"it advances only a part of {state.name!r}")
        if len(state.index_sets) != len(state.shape):
            raise refuse(f"the dimensions of {state.name!r} have no names")
        found.append(state)
    return found


def _number_along(state: StateVariable, axes: Iterable[int]) -> np.ndarray:
    """Return for each element of a state its number along some of its dimensions, the first
    of which varies fastest."""
    number, stride = np.zeros(state.size, np.int64), 1
    if not state.shape:  # a scalar, which has no subscripts
        return number
    subscripts = np.unravel_index(np.arange(state.size), state.shape, order="F")
    for axis in axes:
        number = number + subscripts[axis] * stride
        stride *= state.shape[axis]
    return number


# Cells


def cell_numbers(operator: Operator, states: Sequence[StateVariable]) -> np.ndarray | None:
    """Return the cell of each element that an operator writes, the elements of `states`.

    The cells are those whose blocks its Jacobian does not join. It is `None` if there are none.
    """
    couplings: Couplings | None = getattr(operator, "couplings", None)
    if couplings is None:
        layout = operator.layout
        if not isinstance(layout, BlockDiagonalLayout | SparseBlockLayout):
            return None
        return np.arange(layout.positions.size) % layout.cells
    if (axes := couplings.cell_axes) is None:
        return None
    return np.concatenate(
        [
            _number_along(state, [state.index_sets.index(axis) for axis in axes])
            if axes
            else np.arange(state.size)
            for state in states
        ]
    )


def group_numbers(
    states: Sequence[StateVariable], dimensions: Mapping[str, tuple[int, ...]]
) -> np.ndarray:
    """Return the group of each element of `states`. For each state `dimensions` has the
    positions in its shape, from 1, of the index sets whose combinations are the groups."""
    return np.concatenate(
        [_number_along(state, [d - 1 for d in dimensions[state.name]]) for state in states]
    )


def in_cells(
    model: StateLayout,
    positions: np.ndarray,
    operators: Sequence[Operator],
    node: str,
    kind: str,
) -> CellBlockLayout:
    """Return the storage of one block for each cell of the operators' cell axes.

    A block holds every element that the leaf's states have in the cell, in the leaf's order.
    """
    refuse = _Refusal(node, kind, "cells")
    axes: tuple[str, ...] = ()
    for operator in operators:
        own = _couplings(operator, refuse).cell_axes
        if own is None:
            raise refuse(f"the Jacobian of operator {operator.name!r} joins cells")
        if axes and own and own != axes:
            raise refuse(f"its operators number their cells by {axes} and by {own}")
        axes = axes or own
    if not axes:
        raise refuse("no operator of it has cells of several elements")

    cells, extents = [], set()
    for state in _whole_states(model, positions, refuse):
        if any(state.index_sets.count(axis) != 1 for axis in axes):
            raise refuse(f"{state.name!r} does not have each of the dimensions {axes} once")
        along = [state.index_sets.index(axis) for axis in axes]
        extents.add(tuple(state.shape[axis] for axis in along))
        cells.append(_number_along(state, along))
    if len(extents) != 1:
        raise refuse(f"its states have different extents along {axes}")
    count = int(np.prod(extents.pop()))
    # Every cell has as many elements, because each state is whole.
    by_cell = np.argsort(np.concatenate(cells), kind="stable").reshape(count, -1)
    order = by_cell.T.ravel()
    blocks = BlockDiagonalLayout(positions[order], count, by_cell.shape[1])
    layout = CellBlockLayout(positions, order, blocks)
    for operator in operators:
        try:
            layout.places(*entries_among(operator, positions)[:2])
        except ConfigError as error:
            raise refuse(f"operator {operator.name!r} does not fit: {error}") from None
    return layout


def sparse_blocks(
    layout: BlockDiagonalLayout | CellBlockLayout,
    operators: Sequence[Operator],
    elimination: Sequence[int] | None = None,
) -> BlockDiagonalLayout | SparseBlockLayout | CellBlockLayout:
    """Return the same storage without the entries that are always zero.

    With `elimination`, blocks are eliminated in that order. Without it, they stay whole when
    their zeros would save too little.
    """
    if isinstance(layout, CellBlockLayout):
        blocks = layout.blocks
        rows, columns = _all_entries(operators, layout.positions)
        unknown = np.argsort(layout.order)
        rows, columns = unknown[rows], unknown[columns]
    else:
        blocks = layout
        rows, columns = _all_entries(operators, layout.positions)
    size = blocks.block_size
    rows, columns = np.divmod(
        np.unique(rows // blocks.cells * size + columns // blocks.cells), size
    )
    sparse: BlockDiagonalLayout | SparseBlockLayout
    if elimination is not None:
        reduction = BlockReduction.in_order(size, rows, columns, elimination)
        sparse = reduction.layout(blocks.positions)
    else:
        reduced = reduce_blocks(blocks.positions, blocks.cells, rows, columns)
        if reduced is None:
            return layout
        sparse = reduced[0]
    if isinstance(layout, CellBlockLayout):
        return CellBlockLayout(layout.positions, layout.order, sparse)
    return sparse


def by_entries(
    positions: np.ndarray, operators: Sequence[Operator], cells: int = 1
) -> SparseBlockLayout:
    """Return the storage of a matrix by the entries that may be nonzero and the diagonal, row by
    row and in the order of the columns (spec/methods.md §15.3).

    There is one matrix for each of `cells` cells, which no entry joins. An entry of one cell is
    stored for all.
    """
    size = positions.size // cells
    rows, columns = (places // cells for places in _all_entries(operators, positions))
    entries = unique_indices(np.concatenate([rows * size + columns, np.arange(size) * (size + 1)]))
    return SparseBlockLayout(positions, cells, *np.divmod(entries, size))


def elimination_order(
    model: StateLayout,
    positions: np.ndarray,
    blocks: BlockDiagonalLayout,
    operators: Sequence[Operator],
    node: str,
) -> list[int]:
    """Return the order in which the plan eliminates the states of a cell, which are numbered
    in the leaf's order. All of the operators must agree on it."""
    refuse = _Refusal(node, "static_block_lu", "cells with a recorded elimination order")
    offsets = {state.name: state.offset for state in model.variables}
    names = [state.name for state in model.variables if state.offset in positions]
    orders = {}
    for operator in operators:
        recorded = _couplings(operator, refuse).elimination
        own = tuple(name for name in recorded if name in names)
        if sorted(own, key=offsets.__getitem__) != names:
            raise refuse(f"operator {operator.name!r} records no order of all of {names}")
        orders[own] = operator.name
    if len(orders) != 1:
        raise refuse(f"operators {sorted(orders.values())} record different orders")
    order = [names.index(name) for name in orders.popitem()[0]]
    if len(order) != blocks.block_size:
        raise refuse(f"a cell has {blocks.block_size} elements of its {len(order)} states")
    return order


# States that only frozen operators advance


def with_decoupled(
    inner: BlockDiagonalLayout | SparseBlockLayout | CellBlockLayout | ColumnLayout,
    positions: np.ndarray,
    operators: Sequence[Operator],
) -> DecoupledLayout:
    """Return the storage over all the states of a leaf at `positions`.

    `inner` stores the matrix of those that the leaf's own operators advance.
    """
    coupled = state_places(inner.positions, positions)
    rows, columns = _all_entries(operators, positions)
    active = np.zeros(positions.size, dtype=bool)
    active[coupled] = True
    own = active[rows] & ~active[columns]
    couplings = unique_indices(rows[own] * positions.size + columns[own])
    return DecoupledLayout(positions, coupled, inner, *np.divmod(couplings, positions.size))


# Columns


class _Element(NamedTuple):
    """Where some elements of a leaf's states are in the columns of the grid."""

    column: np.ndarray
    state: np.ndarray
    level: np.ndarray
    """-1 for a state without a vertical dimension."""
    inner: np.ndarray
    """The number along the state's other dimensions, those within a level."""


def in_columns(
    model: StateLayout,
    positions: np.ndarray,
    operators: Sequence[Operator],
    formed: Sequence[Operator],
    node: str,
) -> ColumnLayout:
    """Return the storage of one matrix for each column of the grid.

    `operators` are the leaf's, and `formed` those whose Jacobian its method forms. States with
    a vertical dimension are in the bands of the columns, and the others in their borders.
    """
    refuse = _Refusal(node, "banded", "columns")
    for operator in formed:
        locality = _couplings(operator, refuse).locality
        if locality not in ("pointwise", "column"):
            raise refuse(f"operator {operator.name!r} has the locality {locality!r}")
    states = _whole_states(model, positions, refuse)
    names = {name for state in states for name in state.index_sets}
    roles = {
        (own.vertical[0], frozenset(own.vertical) & names, frozenset(own.other) & names)
        for own in (getattr(operator, "couplings", None) for operator in operators)
        if own is not None and own.vertical
    }
    if len(roles) != 1:
        raise refuse(
            "its column operators disagree on the columns"
            if roles
            else "none of its operators has a vertical axis"
        )
    _, vertical, other = roles.pop()
    element = _elements(states, vertical, other, refuse)
    columns = int(element.column.max()) + 1
    in_band = element.level >= 0
    if not np.any(in_band):
        raise refuse("none of its states has a vertical dimension")
    keys = element.inner, element.state, element.level
    border = np.flatnonzero(~in_band)
    border = border[np.lexsort([x[border] for x in (element.column, *keys)])]
    band = np.flatnonzero(in_band)
    size = band.size // columns
    rows, places = _all_entries(formed, positions)

    def ordered(keys: Sequence[np.ndarray]) -> ColumnLayout:
        """Return the storage with the unknowns of a band sorted by `keys`, the last first."""
        order = np.concatenate(
            [band[np.lexsort([x[band] for x in (element.column, *keys)])], border]
        )
        unknown = np.empty_like(order)
        unknown[order] = np.arange(order.size)
        row, column = unknown[rows], unknown[places]
        if np.any(row % columns != column % columns):
            raise refuse("an operator joins two columns")
        both = (row < band.size) & (column < band.size)
        below = row[both] // columns - column[both] // columns
        return ColumnLayout(
            positions,
            order,
            columns=columns,
            size=size,
            border=border.size // columns,
            lower=int(np.max(below, initial=0)),
            upper=int(np.max(-below, initial=0)),
        )

    # The order of spec/operator-interface.md §4: by level, unless another gives a narrower band.
    best = ordered(keys)
    if border.size or best.lower == best.upper == 0:
        return best
    inner, state, level = keys
    if np.unique(state).size > 1:
        by_state = ordered((inner, level, state))
        if _storage(by_state) < _storage(best):
            best = by_state
    if np.any(inner):
        by_element = ordered((level, inner, state))
        if _storage(by_element) < _storage(best) and _work(by_element) <= _work(best):
            best = by_element
    return best


def _storage(layout: ColumnLayout) -> int:
    """Return the diagonals of a factored band, with those that exchanges fill."""
    return 2 * layout.lower + layout.upper + 1


def _work(layout: ColumnLayout) -> int:
    """Return the entries that one elimination step changes."""
    return layout.lower * (layout.lower + layout.upper)


def _elements(
    states: Sequence[StateVariable],
    vertical: frozenset[str],
    other: frozenset[str],
    refuse: _Refusal,
) -> _Element:
    """Return where every element of a leaf's states is, in the leaf's order."""
    parts, horizontal = [], set()
    for number, state in enumerate(states):
        along: dict[str, list[int]] = {"vertical": [], "other": [], "horizontal": []}
        for axis, name in enumerate(state.index_sets):
            role = "vertical" if name in vertical else "other" if name in other else "horizontal"
            along[role].append(axis)
        if len(along["vertical"]) > 1:
            raise refuse(f"{state.name!r} has two vertical dimensions")
        horizontal.add(tuple((state.index_sets[i], state.shape[i]) for i in along["horizontal"]))
        level = _number_along(state, along["vertical"])
        parts.append(
            _Element(
                column=_number_along(state, along["horizontal"]),
                state=np.full(state.size, number),
                level=level if along["vertical"] else np.full(state.size, -1),
                inner=_number_along(state, along["other"]),
            )
        )
    if len(horizontal) != 1:
        raise refuse(f"its states have different horizontal dimensions: {sorted(horizontal)}")
    return _Element(*(np.concatenate(part) for part in zip(*parts, strict=True)))
