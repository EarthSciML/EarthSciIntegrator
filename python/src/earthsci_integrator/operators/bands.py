"""The places of a Jacobian's entries (spec/plan.md §5.4 and §6.2).

A plan describes a Jacobian as a list of bands. Band k says which entries field `J_k` of the
Jacobian document holds: its rows are a box of elements of one state, and the column of each
follows from the row's subscripts. A guard leaves out the points of the box at which it is
false. The places are computed once, on the host.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import reduce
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


def read_band(raw: Mapping[str, Any], layout: StateLayout) -> Band:
    """Return the places of a band of the plan.

    Elements count column-major. An entry whose column is outside its state stands for
    nothing and is left out, and so is a point at which the band's guard is false. Where a
    part of the guard cannot be evaluated here, the band keeps the points that the other
    parts allow, which are more than it needs.
    """
    states = {variable.name: variable for variable in layout.variables}
    row, column = states[raw["row"]], states[raw["col"]]
    contracted = raw.get("contracted", ())
    ranges = [*raw["rows"], *(entry[1:] for entry in contracted)]
    names = [*raw["row_idx"], *(entry[0] for entry in contracted)]
    shape = (*row.shape, *(entry[2] for entry in contracted))
    # One row for each axis of the box, one column for each of its points.
    box = [high - low + 1 for low, high in ranges]
    points = np.indices(box).reshape(len(ranges), prod(box), order="F")
    points += np.array([low for low, _ in ranges], np.int64)[:, None]

    def evaluate(expression: Index, points: np.ndarray) -> np.ndarray:
        # The last of two axes with one name is the one that the name stands for.
        values = {
            name: axis
            for name, axis in zip(names, points, strict=True)
            if not isinstance(name, int)
        }
        return np.broadcast_to(_evaluate(expression, values), points.shape[1:])

    for condition in _conditions(raw.get("where")):
        try:
            points = points[:, evaluate(condition, points) != 0]
        except UnsupportedError:
            continue
    try:
        subscripts = np.array(
            [np.rint(evaluate(index, points)) for index in raw["col_idx"]], np.int64
        ).reshape(len(raw["col_idx"]), points.shape[1])
    except UnsupportedError as error:
        raise UnsupportedError(
            f"{error.construct} in a column subscript of the Jacobian band "
            f"({raw['row']}, {raw['col']})"
        ) from error
    extents = np.array(column.shape, np.int64)[:, None]
    inside = np.all((subscripts >= 1) & (subscripts <= extents), axis=0)
    points, subscripts = points[:, inside], subscripts[:, inside]

    def places(subscripts: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
        strides = np.cumprod((1, *shape))[:-1]
        return strides @ (subscripts - 1)

    return Band(
        row=row.name,
        column=column.name,
        elements=places(points, shape),
        rows=places(points[: len(row.shape)], row.shape),
        columns=places(subscripts, column.shape),
    )


def field_size(raw: Mapping[str, Any], row: StateVariable) -> int:
    """Return the number of elements of a band's field."""
    return row.size * prod(entry[2] for entry in raw.get("contracted", ()))


def _conditions(guard: Index | None) -> list[Index]:
    """Return the conditions that a guard joins with `and`, in the order it tests them.

    A later one may hold a table that has no entry where an earlier one is false.
    """
    if guard is None:
        return []
    if isinstance(guard, Mapping) and guard["op"] == "and":
        return [condition for part in guard["args"] for condition in _conditions(part)]
    return [guard]


_ARITHMETIC = {"+": np.add, "-": np.subtract, "*": np.multiply}

_COMPARISONS: dict[str, Callable[[Any, Any], np.ndarray]] = {
    "<": np.less,
    "<=": np.less_equal,
    ">": np.greater,
    ">=": np.greater_equal,
    "==": np.equal,
    "!=": np.not_equal,
}

_CONNECTIVES = {"and": np.logical_and, "or": np.logical_or}


def _evaluate(index: Index, values: Mapping[str, np.ndarray]) -> Any:
    """Return an expression over index names at some points, with 1 for true and 0 for false.

    Raises `UnsupportedError`, naming the construct, for one that it cannot evaluate.
    """
    if isinstance(index, int | float):
        return np.asarray(index)
    if isinstance(index, str):
        if index not in values:
            raise UnsupportedError(f"the name {index!r}")
        return values[index]
    operation, arguments = index["op"], index.get("args", ())
    if operation == "index" and isinstance(arguments[0], Mapping) and arguments[0]["op"] == "const":
        table = np.asarray(arguments[0]["value"])
        subscripts = [np.rint(_evaluate(x, values)).astype(np.int64) - 1 for x in arguments[1:]]
        for subscript, extent in zip(subscripts, table.shape, strict=True):
            if np.any((subscript < 0) | (subscript >= extent)):
                raise UnsupportedError("a subscript outside its table")
        return table[tuple(np.broadcast_arrays(*subscripts))]
    if operation in _ARITHMETIC and arguments:
        operands = [_evaluate(x, values) for x in arguments]
        if operation == "-" and len(operands) == 1:
            return -operands[0]
        return reduce(_ARITHMETIC[operation], operands)
    if operation in _COMPARISONS and len(arguments) == 2:
        first, second = (_evaluate(x, values) for x in arguments)
        return _COMPARISONS[operation](first, second).astype(np.int64)
    if operation in _CONNECTIVES and arguments:
        operands = [_evaluate(x, values) != 0 for x in arguments]
        return reduce(_CONNECTIVES[operation], operands).astype(np.int64)
    if operation == "not" and len(arguments) == 1:
        return np.logical_not(_evaluate(arguments[0], values)).astype(np.int64)
    raise UnsupportedError(f"the operation {operation!r}")
