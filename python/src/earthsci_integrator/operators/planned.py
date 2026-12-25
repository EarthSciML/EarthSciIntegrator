"""Operators built from the derived documents of a plan (spec/operator-interface.md §8)."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..errors import ConfigError, UnsupportedError
from ..problem import StateLayout, StateVariable
from .bands import Band, field_size, read_band
from .documents import BoundDocument
from .interface import (
    BlockDiagonalLayout,
    DenseLayout,
    Evaluation,
    Forcing,
    MatrixLayout,
    ok,
)


@dataclass(frozen=True, kw_only=True, eq=False)
class PlannedOperator:
    """A term operator of a plan.

    It has no Jacobian and no time derivative when the plan has no document for them, or
    when no leaf solves linear systems with it.
    """

    name: str
    entry: Mapping[str, Any]
    """The operator's entry in the plan."""
    model: StateLayout
    advanced_with: frozenset[str]
    """The states of the leaves that advance it. Its Jacobian has no other columns."""
    right_hand_side: BoundDocument
    jacobian: BoundDocument | None
    own_columns_only: bool
    """Whether the Jacobian document has only the bands whose column it advances."""
    time_derivative: BoundDocument | None

    @property
    def structure(self) -> Mapping[str, Any]:
        structure: Mapping[str, Any] = self.entry["structure"]
        return structure

    @cached_property
    def written(self) -> tuple[StateVariable, ...]:
        """The states it advances, in the model's order."""
        names = set(self.entry["writes"])
        return tuple(variable for variable in self.model.variables if variable.name in names)

    @cached_property
    def writes(self) -> np.ndarray:
        return _positions(self.written)

    @cached_property
    def reads(self) -> np.ndarray:
        states = {variable.name: variable for variable in self.model.variables}
        parts = [states[band.column].offset + np.unique(band.columns) for band in self._bands]
        return np.unique(np.concatenate([np.empty(0, np.int64), *parts]))

    @property
    def depends_on_t(self) -> bool:
        return bool(self.structure["depends_on_t"])

    @property
    def linear_in_u(self) -> bool:
        return bool(self.structure["linear_in_u"])

    @cached_property
    def _coupled(self) -> tuple[StateVariable, ...]:
        """The states of its Jacobian's rows and columns, in the model's order.

        They include states that it reads and that another operator of a leaf advances.
        """
        columns = {band.column for band in self._bands}
        names = set(self.entry["writes"]) | (columns & self.advanced_with)
        return tuple(variable for variable in self.model.variables if variable.name in names)

    @cached_property
    def layout(self) -> MatrixLayout:
        states = self._coupled
        positions = _positions(states)
        shapes = {variable.shape for variable in states}
        if self.structure["class"] == "block_diagonal" and len(shapes) == 1:
            return BlockDiagonalLayout(positions, cells=states[0].size, block_size=len(states))
        return DenseLayout(positions)

    @cached_property
    def _bands(self) -> tuple[Band, ...]:
        return tuple(read_band(raw, self.model) for raw in self.structure["bands"])

    @cached_property
    def _placement(self) -> "Placement":
        assert self.jacobian is not None
        coupled = {variable.name: variable for variable in self._coupled}
        own = set(self.entry["writes"])
        if self.own_columns_only and not own >= set(coupled):
            raise ConfigError(
                f"{self.jacobian.document.path} has no derivatives by "
                f"{sorted(set(coupled) - own)}, which a leaf of operator {self.name!r} advances"
            )
        bands, fields, number = [], [], 0
        for raw, band in zip(self.structure["bands"], self._bands, strict=True):
            if self.own_columns_only and band.column not in own:
                continue
            number += 1
            if band.column in coupled:
                bands.append(band)
                fields.append(_field(self.jacobian, number, field_size(raw, coupled[band.row])))
        return Placement.of(bands, fields, self._coupled, self.layout)

    @cached_property
    def _time_parts(self) -> tuple[tuple[slice, slice], ...]:
        """For each field of the time derivative: its place in the result and in what the
        document computes."""
        assert self.time_derivative is not None
        offsets = _offsets(self.written)
        parts = []
        for number, band in enumerate(self.structure["time_bands"], start=1):
            offset, size = offsets[band["row"]]
            start = _field(self.time_derivative, number, size)
            parts.append((slice(offset, offset + size), slice(start, start + size)))
        return tuple(parts)

    def rhs(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        document = self.right_hand_side
        values, fault = document(u, p, t, forcing)
        return Evaluation(document.take(values, [state.name for state in self.written]), fault)

    def jac(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        if self.jacobian is None:
            raise UnsupportedError(f"a Jacobian of operator {self.name!r}, which has none")
        values, fault = self.jacobian(u, p, t, forcing)
        return Evaluation(self._placement.place(values), fault)

    def ft(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        result = jnp.zeros(self.writes.size, u.dtype)
        if not self.depends_on_t:
            return ok(result)
        if self.time_derivative is None:
            raise UnsupportedError(f"a time derivative of operator {self.name!r}, which has none")
        values, fault = self.time_derivative(u, p, t, forcing)
        for row, elements in self._time_parts:
            result = result.at[row].add(values[elements])
        return Evaluation(result, fault)


@dataclass(frozen=True, eq=False)
class Placement:
    """How what a Jacobian document computes becomes a matrix in an operator's storage.

    Bands that fill the diagonal of a block for every cell are added row by row, so that a
    program with them has the same constants for any number of cells. The entries of the
    others are added one by one, all at once.
    """

    shape: tuple[int, ...]
    whole: tuple[np.ndarray, np.ndarray]
    """For each band over all cells: the start of its field, and its block entry."""
    cells: int
    single: tuple[np.ndarray, np.ndarray]
    """For each other entry: its element among the values, and its place in the matrix."""

    @classmethod
    def of(
        cls,
        bands: Sequence[Band],
        fields: Sequence[int],
        states: Sequence[StateVariable],
        layout: MatrixLayout,
    ) -> "Placement":
        """Return the placement of `bands`, whose fields start at `fields`, over `states`."""
        offsets = _offsets(states)
        order = {name: number for number, name in enumerate(offsets)}
        blocks = isinstance(layout, BlockDiagonalLayout)
        cells = layout.cells if isinstance(layout, BlockDiagonalLayout) else 1
        whole = []
        elements, places = [np.empty(0, np.int64)], [np.empty(0, np.int64)]
        for band, start in zip(bands, fields, strict=True):
            if blocks:
                entry = order[band.row] * len(order) + order[band.column]
                if band.is_diagonal:
                    whole.append((start, entry))
                    continue
                if not np.array_equal(band.rows, band.columns):
                    raise ConfigError(
                        f"the Jacobian band ({band.row}, {band.column}) couples cells, and the "
                        "plan says that the operator's Jacobian is block-diagonal"
                    )
                places.append(entry * cells + band.rows)
            else:
                size = layout.positions.size
                row = offsets[band.row][0] + band.rows
                places.append(row * size + offsets[band.column][0] + band.columns)
            elements.append(start + band.elements)
        starts, entries = np.array(sorted(whole), np.int64).reshape(-1, 2).T
        return cls(
            shape=layout.shape,
            whole=(starts, entries),
            cells=cells,
            single=(np.concatenate(elements), np.concatenate(places)),
        )

    def place(self, values: jax.Array) -> jax.Array:
        """Return the matrix. Entries in the same place are added."""
        matrix = jnp.zeros(self.shape, values.dtype)
        starts, entries = self.whole
        if starts.size:
            first = int(starts[0])
            if np.array_equal(starts, first + self.cells * np.arange(starts.size)):
                rows = values[first : first + self.cells * starts.size]
                rows = rows.reshape(starts.size, self.cells)
            else:
                rows = jax.vmap(
                    lambda start: jax.lax.dynamic_slice(values, (start,), (self.cells,))
                )(jnp.asarray(starts))
            by_entry = matrix.reshape(-1, self.cells)
            matrix = by_entry.at[entries].add(rows).reshape(self.shape)
        elements, places = self.single
        if elements.size:
            matrix = matrix.ravel().at[places].add(values[elements]).reshape(self.shape)
        return matrix


def _positions(states: Sequence[StateVariable]) -> np.ndarray:
    """Return the canonical positions of some states' elements."""
    parts = [np.arange(state.offset, state.offset + state.size) for state in states]
    return np.concatenate([np.empty(0, np.int64), *parts])


def _offsets(states: Sequence[StateVariable]) -> dict[str, tuple[int, int]]:
    """Return where each state starts when only these are kept, and its size."""
    offsets, offset = {}, 0
    for state in states:
        offsets[state.name] = (offset, state.size)
        offset += state.size
    return offsets


def _field(document: BoundDocument, number: int, size: int) -> int:
    """Return where field `J_<number>` starts in what a derivative document computes."""
    name = f"JacobianEval.J_{number}"
    start, found = document.blocks.get(name, (0, None))
    if found != size:
        raise ConfigError(
            f"{document.document.path} has {found or 'no'} elements of {name}, not {size}"
        )
    return start
