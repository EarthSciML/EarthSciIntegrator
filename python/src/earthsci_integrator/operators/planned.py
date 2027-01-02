"""Operators built from the derived documents of a plan (spec/operator-interface.md §8)."""

from collections.abc import Iterable, Mapping, Sequence
from copy import copy
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..errors import ConfigError, UnsupportedError
from ..kernels.explicit import first_failed
from ..kernels.linear import independent_blocks
from ..problem import StateLayout, StateVariable
from .bands import Band, field_size, read_band
from .documents import BoundDocument
from .interface import (
    BlockDiagonalLayout,
    Couplings,
    DenseLayout,
    Evaluation,
    Forcing,
    FrozenSamples,
    LeafLayout,
    MapEvaluation,
    Samples,
    SparseBlockLayout,
    Surfaces,
    no_document_fault,
    ok,
)


@dataclass(frozen=True, eq=False)
class Sampler:
    """A document that computes the values of observeds."""

    document: BoundDocument
    outputs: Mapping[str, str]
    """For each observed, the state of the document whose derivative is its value."""

    @property
    def buffers(self) -> frozenset[int]:
        """The numbers of the forcing buffers it reads."""
        return self.document.buffers

    def __call__(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Samples:
        """Return the values of all of them. The document must read no observeds itself."""
        made = self.document(u, p, t, forcing)
        return Samples(self.values(made.value, self.outputs), made.fault)

    def values(self, computed: jax.Array, names: Iterable[str]) -> dict[str, jax.Array]:
        """Return the values of some of them from what the document computes."""
        return {name: self.document.take(computed, [self.outputs[name]]) for name in names}


@dataclass(frozen=True, eq=False)
class PlannedLimit:
    """A step limit of a plan: an observed that a document of its own computes."""

    observed: str
    values: Sampler
    handed: Mapping[str, jax.Array] = field(default_factory=dict)
    """The observeds that are handed on to it, column-major."""

    def given(self, values: Mapping[str, jax.Array]) -> "PlannedLimit":
        return replace(self, handed={**self.handed, **values})

    @property
    def buffers(self) -> frozenset[int]:
        """The numbers of the forcing buffers it reads."""
        return self.values.buffers

    def value(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        """Return the observed, an array of one element."""
        made, fault = self.values.document(u, p, t, forcing, self.handed)
        return Evaluation(self.values.values(made, [self.observed])[self.observed], fault)


@dataclass(frozen=True, kw_only=True, eq=False)
class SwitchingDocuments:
    """What an operator with switching surfaces has besides the documents of the plan."""

    surfaces: Surfaces
    functions: BoundDocument
    """Computes the switching functions."""
    outputs: tuple[str, ...]
    """The states whose derivatives these are, in the order of the surfaces."""
    shifted: Mapping[str, BoundDocument]
    """For the path of each document of the plan that has the comparisons, the same with a
    state that shifts them."""
    shifts: Mapping[str, slice]
    """For each of these states, where its elements are among the shifts."""


@dataclass(frozen=True, kw_only=True, eq=False)
class PlannedOperator:
    """A term operator of a plan.

    Its documents take the observeds that the plan holds for it as states. The schedule node
    that calls it must supply all that they read with `given`. Only `sample` evaluates
    missing observeds at the state of the call.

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
    samplers: tuple[Sampler, ...] = ()
    values: Mapping[str, jax.Array] = field(default_factory=dict)
    """The observeds it is given, column-major."""
    switches: SwitchingDocuments | None = None
    """`None` for an operator without switching surfaces that a leaf locates."""
    own_names: Mapping[str, str] = field(default_factory=dict)
    """What its documents call an observed that it is given, where they have another name."""

    @property
    def surfaces(self) -> Surfaces | None:
        return None if self.switches is None else self.switches.surfaces

    def switching(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        assert self.switches is not None
        values, fault = self._evaluate(self.switches.functions, u, p, t, forcing)
        return Evaluation(self.switches.functions.take(values, self.switches.outputs), fault)

    @cached_property
    def observeds(self) -> tuple[str, ...]:
        return tuple(name for sampler in self.samplers for name in sampler.outputs)

    @cached_property
    def buffers(self) -> frozenset[int]:
        """The numbers of the forcing buffers it reads, those for its observeds included."""
        own = self.right_hand_side, self.jacobian, self.time_derivative
        documents = [*own, *(sampler.document for sampler in self.samplers)]
        if self.switches is not None:
            documents += [self.switches.functions, *self.switches.shifted.values()]
        return frozenset(i for document in documents if document for i in document.buffers)

    @property
    def held(self) -> tuple[str, ...]:
        """The observeds that a leaf holds for it during each step."""
        return tuple(self.entry.get("held", ()))

    def given(self, values: Mapping[str, jax.Array]) -> "PlannedOperator":
        # A copy keeps the places of the Jacobian's entries, which are found only once.
        operator = copy(self)
        named = {self.own_names.get(name, name): value for name, value in values.items()}
        object.__setattr__(operator, "values", {**self.values, **named})
        return operator

    def sample(
        self, names: tuple[str, ...], u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing
    ) -> Samples:
        values = {name: self.values[name] for name in names if name in self.values}
        fault = no_document_fault()
        for sampler in self.samplers:
            wanted = [name for name in sampler.outputs if name in names and name not in values]
            if wanted:
                inputs = self.sample(sampler.document.observeds, u, p, t, forcing)
                fault = first_failed(fault, inputs.fault)
                made = sampler.document(u, p, t, forcing, inputs.values)
                fault = first_failed(fault, made.fault)
                values |= sampler.values(made.value, wanted)
        return Samples(values, fault)

    def _evaluate(
        self, document: BoundDocument, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing
    ) -> Evaluation:
        """Evaluate a document with the observeds that this operator is given."""
        values = {**self.values, **self._shifts(document, p)}
        self._require_values(document, values)
        return document(u, p, t, forcing, values)

    def _shifts(self, document: BoundDocument, p: jax.Array) -> dict[str, jax.Array]:
        """Return the shifts that follow the parameters, by the states of a document for them."""
        if self.switches is None or p.size == document.model_parameters:
            return {}
        shifts = p[document.model_parameters :]
        return {name: shifts[places] for name, places in self.switches.shifts.items()}

    def _require_values(self, document: BoundDocument, values: Mapping[str, jax.Array]) -> None:
        for name in document.observeds:
            if name not in values:
                raise ConfigError(f"operator {self.name!r} needs held observed {name!r}")

    def _shifted(self, document: BoundDocument, p: jax.Array) -> BoundDocument:
        """Return the document to evaluate for one of the plan's: the one with shifts, if the
        parameters have them and it has comparisons to shift."""
        if self.switches is None or p.size == document.model_parameters:
            return document
        return self.switches.shifted.get(document.path, document)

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
        # One band at a time: an operator can have thousands, each as large as its states.
        bands = (
            self._band(number)
            for number, raw in enumerate(self.structure["bands"])
            if raw["col"] in states
        )
        parts = [states[band.column].offset + np.unique(band.columns) for band in bands]
        return np.unique(np.concatenate([np.empty(0, np.int64), *parts]))

    def _band(self, number: int) -> Band:
        """Return the entries of a band of the plan between states of the model."""
        return read_band(self.structure["bands"][number], self.model)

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
        columns = {raw["col"] for raw in self.structure["bands"]}
        names = set(self.entry["writes"]) | (columns & self.advanced_with)
        return tuple(variable for variable in self.model.variables if variable.name in names)

    @property
    def couplings(self) -> Couplings:
        column, block = self.structure.get("column"), self.structure.get("block")
        elimination: tuple[str, ...] = ()
        if block is not None and "cell_axes" not in block:
            elimination = tuple(block["vars"][number - 1] for number in block["ordering"])
        return Couplings(
            locality=self.entry["locality"]["class"],
            vertical=() if column is None else (column["axis"], *column.get("faces", ())),
            other=() if column is None else tuple(column.get("other", ())),
            cell_axes=None if block is None else tuple(block.get("cell_axes", ())),
            elimination=elimination,
        )

    @cached_property
    def entries(self) -> tuple[np.ndarray, np.ndarray]:
        """The canonical positions of the row and the column of each entry of its Jacobian."""
        positions = _positions(self._coupled)
        rows, columns = _joined([places for _, places in self._entries])
        return positions[rows], positions[columns]

    def stored_as(self, layout: LeafLayout) -> "PlannedOperator":
        """Return the operator whose Jacobian is stored as a leaf's matrix, without the
        entries of states that the leaf does not advance."""
        operator = copy(self)
        operator.__dict__.pop("_placement", None)
        operator.__dict__["layout"] = layout
        return operator

    @cached_property
    def layout(self) -> DenseLayout | BlockDiagonalLayout | SparseBlockLayout | LeafLayout:
        """Blocks for the cells of a block-diagonal Jacobian, and for the parts of another one
        that its entries do not join, which are its columns if it couples only the vertical."""
        states = self._coupled
        positions = _positions(states)
        rows, columns = _joined([places for _, places in self._entries])
        shapes = {variable.shape for variable in states}
        declared = self.structure["class"] == "block_diagonal" and len(shapes) == 1
        if declared:
            cells = states[0].size
        else:
            cells = independent_blocks(positions.size, rows, columns)
        if cells == 1 and not declared:
            off = rows != columns
            return DenseLayout(positions, pattern=(rows[off], columns[off]))
        if np.any(rows % cells != columns % cells):
            raise ConfigError(
                f"the Jacobian of operator {self.name!r} couples cells, and the plan says that "
                "it is block-diagonal"
            )
        size = positions.size // cells
        rows, columns = np.divmod(np.unique(rows // cells * size + columns // cells), size)
        if rows.size == size * size:
            return BlockDiagonalLayout(positions, cells=cells, block_size=size)
        return SparseBlockLayout(positions, cells, rows, columns)

    @cached_property
    def _bands(self) -> Mapping[int, Band]:
        """The bands between coupled states, by their number in the plan, counted from 0."""
        coupled = {variable.name for variable in self._coupled}
        return {
            number: self._band(number)
            for number, raw in enumerate(self.structure["bands"])
            if raw["col"] in coupled
        }

    @cached_property
    def _entries(self) -> tuple[tuple[int, tuple[np.ndarray, np.ndarray]], ...]:
        """For each band between coupled states: its number, and the row and the column of
        each of its elements."""
        offsets = offsets_of(self._coupled)
        return tuple(
            (number, (offsets[band.row][0] + band.rows, offsets[band.column][0] + band.columns))
            for number, band in self._bands.items()
        )

    @cached_property
    def _placement(self) -> "Placement":
        assert self.jacobian is not None
        coupled = {variable.name: variable for variable in self._coupled}
        own = set(self.entry["writes"])
        if self.own_columns_only and not own >= set(coupled):
            raise ConfigError(
                f"{self.jacobian.path} has no derivatives by "
                f"{sorted(set(coupled) - own)}, which a leaf of operator {self.name!r} advances"
            )
        layout, size = self.layout, self.layout.positions.size
        at = None
        if not isinstance(layout, DenseLayout):
            positions = _positions(self._coupled)
            if not np.array_equal(positions, layout.positions):
                inverse = np.full(self.model.size, size, dtype=np.int64)
                inverse[layout.positions] = np.arange(size)
                at = inverse[positions]
        found = []
        for number, (rows, columns) in self._entries:
            elements = self._sources(number)
            if isinstance(layout, DenseLayout):
                places = rows * size + columns
            elif at is None:
                places = layout.places(rows, columns)
            else:
                rows, columns = at[rows], at[columns]
                advanced = (rows < size) & (columns < size)
                elements = elements[advanced]
                places = layout.places(rows[advanced], columns[advanced])
            found.append((elements, places))
        return Placement.of(found, layout.shape)

    def _elements(self, number: int) -> np.ndarray:
        """Return which of the values that the Jacobian's document computes are the entries of a
        band."""
        assert self.jacobian is not None
        raw, own = self.structure["bands"][number], set(self.entry["writes"])
        # The document numbers the bands that it has.
        has = [
            not self.own_columns_only or each["col"] in own
            for each in self.structure["bands"][: number + 1]
        ]
        row = next(state for state in self._coupled if state.name == raw["row"])
        start = derivative_field(self.jacobian, sum(has), field_size(raw, row))
        return start + self._bands[number].elements

    def _sources(self, number: int) -> np.ndarray:
        """Return which of the values of `_fields` are the entries of a band."""
        return self._elements(number)

    def _fields(self, values: jax.Array, forcing: Forcing) -> jax.Array:
        """Return the values that are placed in the Jacobian from those of its document."""
        return values

    @cached_property
    def _time_parts(self) -> tuple[tuple[slice, slice], ...]:
        """For each field of the time derivative: its place in the result and in what the
        document computes."""
        assert self.time_derivative is not None
        offsets = offsets_of(self.written)
        parts = []
        for number, band in enumerate(self.structure["time_bands"], start=1):
            offset, size = offsets[band["row"]]
            start = derivative_field(self.time_derivative, number, size)
            parts.append((slice(offset, offset + size), slice(start, start + size)))
        return tuple(parts)

    def rhs(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        document = self._shifted(self.right_hand_side, p)
        values, fault = self._evaluate(document, u, p, t, forcing)
        return Evaluation(document.take(values, [state.name for state in self.written]), fault)

    def jac(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        if self.jacobian is None:
            raise UnsupportedError(f"a Jacobian of operator {self.name!r}, which has none")
        values, fault = self._evaluate(self._shifted(self.jacobian, p), u, p, t, forcing)
        return Evaluation(self._placement.place(self._fields(values, forcing)), fault)

    def ft(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        result = jnp.zeros(self.writes.size, u.dtype)
        if not self.depends_on_t:
            return ok(result)
        if self.time_derivative is None:
            raise UnsupportedError(f"a time derivative of operator {self.name!r}, which has none")
        document = self._shifted(self.time_derivative, p)
        values, fault = self._evaluate(document, u, p, t, forcing)
        for row, elements in self._time_parts:
            result = result.at[row].add(values[elements])
        return Evaluation(result, fault)


@dataclass(frozen=True, kw_only=True, eq=False)
class PlannedObserveds:
    """The observeds that a `solve` node reads of an algebraic operator of a plan."""

    sampler: Sampler
    frozen: PlannedOperator | None
    unknowns: tuple[str, ...]
    """The unknowns whose residuals the same document computes, or none if it does not."""
    values: Mapping[str, jax.Array] = field(default_factory=dict)
    """The observeds that a solve does not change, column-major."""

    @property
    def buffers(self) -> frozenset[int]:
        """The numbers of the forcing buffers it reads, those for `frozen` included."""
        return self.sampler.buffers | (self.frozen.buffers if self.frozen else frozenset())

    @property
    def sizes(self) -> Mapping[str, int]:
        blocks = self.sampler.document.blocks
        return {name: blocks[own][1] for name, own in self.sampler.outputs.items()}

    def given(self, values: Mapping[str, jax.Array]) -> "PlannedObserveds":
        return replace(self, values={**self.values, **values})

    def sample(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> FrozenSamples:
        document, outputs = self.sampler.document, self.sampler.outputs
        # The document can declare the observeds that it computes as states. It reads none.
        unread = {own: jnp.zeros(document.blocks[own][1], u.dtype) for own in outputs.values()}
        made = document(u, p, t, forcing, {**unread, **self.values})
        residual = document.take(made.value, self.unknowns) if self.unknowns else None
        return FrozenSamples(self.sampler.values(made.value, outputs), residual, made.fault)


@dataclass(frozen=True, kw_only=True, eq=False)
class PlannedMap:
    """A map operator of a plan.

    Its mask is empty: a planned map is one formula, clipping included, and neither the plan
    nor the document tells the branches of a formula apart.
    """

    name: str
    document: BoundDocument
    writes: np.ndarray
    param_writes: np.ndarray
    states: tuple[str, ...]
    """The states of the document whose derivatives are the values of `writes`, in order."""
    parameters: tuple[str, ...]
    """Those for `param_writes`."""
    handed: Mapping[str, jax.Array] = field(default_factory=dict)
    """The observeds that are handed on to it, column-major."""

    @property
    def buffers(self) -> frozenset[int]:
        """The numbers of the forcing buffers it reads."""
        return self.document.buffers

    def given(self, values: Mapping[str, jax.Array]) -> "PlannedMap":
        return replace(self, handed={**self.handed, **values})

    def apply(
        self, u: jax.Array, p: jax.Array, t: jax.Array, dt: jax.Array, forcing: Forcing
    ) -> MapEvaluation:
        # The node sets the parameter from which the document reads the size of its step.
        made, fault = self.document(u, p, t, forcing, self.handed)
        return MapEvaluation(
            value=self.document.take(made, self.states),
            parameters=self.document.take(made, self.parameters),
            mask=jnp.zeros(0, jnp.uint8),
            fault=fault,
        )


@dataclass(frozen=True, eq=False)
class Placement:
    """How what a Jacobian document computes becomes a matrix in an operator's storage.

    A band that fills entries of the matrix for every cell is added one entry at a time, so
    that a program with it has the same constants for any number of cells. The elements of
    the other bands are added one by one, all at once.
    """

    shape: tuple[int, ...]
    whole: tuple[np.ndarray, np.ndarray]
    """For each entry a band gives for every cell: where it starts among the values, and
    the entry's number."""
    cells: int
    single: tuple[np.ndarray, np.ndarray]
    """For each other element: its place among the values and in the matrix."""

    @classmethod
    def of(
        cls, bands: Sequence[tuple[np.ndarray, np.ndarray]], shape: tuple[int, ...]
    ) -> "Placement":
        """Return the placement of `bands`: each the places of its elements among the values
        and in a matrix of `shape`, whose last axis is the cells if it has blocks."""
        cells = shape[-1]
        whole, single = [], []
        for elements, places in bands:
            order = np.argsort(places, kind="stable")
            starts, entries = elements[order][::cells], places[order][::cells] // cells
            along = np.arange(cells)
            if np.array_equal(elements[order], (starts[:, None] + along).ravel()) and (
                np.array_equal(places[order], (entries[:, None] * cells + along).ravel())
            ):
                whole.append((starts, entries))
            else:
                single.append((elements, places))
        return cls(shape, _joined(whole), cells, _joined(single))

    def place(self, values: jax.Array) -> jax.Array:
        """Return the matrix. Elements in the same place are added."""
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


def _joined(pairs: Sequence[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    none = np.empty(0, np.int64)
    return (
        np.concatenate([none, *(first for first, _ in pairs)]),
        np.concatenate([none, *(second for _, second in pairs)]),
    )


def _positions(states: Sequence[StateVariable]) -> np.ndarray:
    """Return the canonical positions of some states' elements."""
    parts = [np.arange(state.offset, state.offset + state.size) for state in states]
    return np.concatenate([np.empty(0, np.int64), *parts])


def offsets_of(states: Sequence[StateVariable]) -> dict[str, tuple[int, int]]:
    """Return where each state starts when only these are kept, and its size."""
    offsets, offset = {}, 0
    for state in states:
        offsets[state.name] = (offset, state.size)
        offset += state.size
    return offsets


def derivative_field(document: BoundDocument, number: int, size: int) -> int:
    """Return where field `J_<number>` starts in what a derivative document computes."""
    name = f"JacobianEval.J_{number}"
    start, found = document.blocks.get(name, (0, None))
    if found != size:
        raise ConfigError(f"{document.path} has {found or 'no'} elements of {name}, not {size}")
    return start
