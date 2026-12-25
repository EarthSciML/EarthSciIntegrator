"""The places of a Jacobian's entries (spec/plan.md §5.4 and §6.2).

A plan describes a Jacobian as a list of bands. Band k says which entries field `J_k` of the
Jacobian document holds: its rows are a box of elements of one state, and the column of each
follows from the row's subscripts. The places are computed once, on the host.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import prod
from typing import Any

import numpy as np

from ..errors import UnsupportedError
from ..problem import StateLayout, StateVariable

type Index = Any
"""A subscript as the plan writes it: a name, an integer or an expression."""


@dataclass(frozen=True, eq=False)
class Band:
    """The entries that one field of a Jacobian document holds."""

    row: str
    column: str
    elements: np.ndarray
    """The element of the field that holds each entry."""
    rows: np.ndarray
    """The element of the row's state, for each entry."""
    columns: np.ndarray
    """The element of the column's state, for each entry."""
    is_diagonal: bool
    """Whether entry i is in row i and column i and is element i of the field, for every
    element of the row's state."""


def read_band(raw: Mapping[str, Any], layout: StateLayout) -> Band:
    """Return the places of a band of the plan.

    Elements count column-major. An entry whose column is outside its state stands for
    nothing and is left out.
    """
    states = {variable.name: variable for variable in layout.variables}
    row, column = states[raw["row"]], states[raw["col"]]
    contracted = raw.get("contracted", ())
    ranges = [*raw["rows"], *(entry[1:] for entry in contracted)]
    names = [*raw["row_idx"], *(entry[0] for entry in contracted)]
    box = tuple(high - low + 1 for low, high in ranges)
    shape = (*row.shape, *(entry[2] for entry in contracted))
    own = [
        np.arange(low, high + 1).reshape([-1 if d == axis else 1 for d in range(len(box))])
        for axis, (low, high) in enumerate(ranges)
    ]
    # The last of two axes with one name is the one that the name stands for.
    values = {
        name: axis for name, axis in zip(names, own, strict=True) if not isinstance(name, int)
    }
    subscripts = [np.broadcast_to(_evaluate(index, values, raw), box) for index in raw["col_idx"]]
    inside = np.ones(box, bool)
    for subscript, extent in zip(subscripts, column.shape, strict=True):
        inside &= (subscript >= 1) & (subscript <= extent)
    kept = inside.ravel(order="F")

    def places(subscripts: Sequence[np.ndarray], shape: tuple[int, ...]) -> np.ndarray:
        place, stride = np.zeros(box, np.int64), 1
        for subscript, extent in zip(subscripts, shape, strict=True):
            place = place + (subscript - 1) * stride
            stride *= extent
        return place.ravel(order="F")[kept]

    elements = places(own, shape)
    rows = places(own[: len(row.shape)], row.shape)
    columns = places(subscripts, column.shape)
    every = np.arange(row.size)
    return Band(
        row=row.name,
        column=column.name,
        elements=elements,
        rows=rows,
        columns=columns,
        is_diagonal=not contracted
        and all(np.array_equal(place, every) for place in (elements, rows, columns)),
    )


def field_size(raw: Mapping[str, Any], row: StateVariable) -> int:
    """Return the number of elements of a band's field."""
    return row.size * prod(entry[2] for entry in raw.get("contracted", ()))


_ARITHMETIC = {"+": np.add, "-": np.subtract, "*": np.multiply}


def _evaluate(index: Index, values: Mapping[str, np.ndarray], band: Mapping[str, Any]) -> Any:
    """Return a column subscript for every row of a band."""
    if isinstance(index, int):
        return np.int64(index)
    if isinstance(index, str):
        return values[index]
    arguments = index.get("args", ())
    if index["op"] == "index" and arguments[0].get("op") == "const":
        table = np.asarray(arguments[0]["value"])
        subscripts = [_evaluate(x, values, band) - 1 for x in arguments[1:]]
        return np.rint(table[tuple(np.broadcast_arrays(*subscripts))]).astype(np.int64)
    if index["op"] in _ARITHMETIC and arguments:
        operands = [_evaluate(x, values, band) for x in arguments]
        if index["op"] == "-" and len(operands) == 1:
            return -operands[0]
        result = operands[0]
        for operand in operands[1:]:
            result = _ARITHMETIC[index["op"]](result, operand)
        return result
    raise UnsupportedError(
        f"the operation {index['op']!r} in a column subscript of the Jacobian band "
        f"({band['row']}, {band['col']})"
    )
