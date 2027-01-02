"""The operators of a grouped `subcycle` at one of its groups (spec/methods.md §18.1 and §18.5).

A group is a cell of some index sets. `at_group` turns the problem of a plan into one whose
states are those that the node advances, at one group only: each keeps its dimensions, with
one element along those of the group. Which group it is, is a value and not a constant, so one
compiled program serves every group. What the documents read of the rest of the model is its
state at the start of the node's interval.

That state and the group's cell follow the buffers of data that every operator takes.
"""

import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from functools import cached_property
from math import prod
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np

from ..errors import ConfigError, UnsupportedError
from ..problem import Problem, StateLayout
from ..schedule import (
    MapNode,
    MaximumLimit,
    ScheduleNode,
    SolveNode,
    StepOptions,
    SubcycleNode,
    UnderrelaxFrozen,
    walk,
)
from .bands import Band, read_band
from .documents import Block, BoundDocument, describe_check, fault_of, take_blocks
from .interface import AlgebraicEquations, Evaluation, Forcing, HandedObserveds
from .planned import (
    PlannedLimit,
    PlannedMap,
    PlannedObserveds,
    PlannedOperator,
    Sampler,
    SwitchingDocuments,
)

type Number = Callable[["GroupDocument"], int]
"""Gives a document at a group its number in `Problem.documents`."""


@dataclass(frozen=True, eq=False)
class AtCell:
    """The elements that some arrays, one after another, have at a cell of the group's sets."""

    first: np.ndarray
    """int64: the position of each at the first cell."""
    strides: np.ndarray
    """int64[elements, sets]: how far each moves from a cell to the next along a set."""

    @classmethod
    def of(cls, shape: Sequence[int], along: Sequence[int | None], offset: int = 0) -> "AtCell":
        """Return the elements of a column-major array that starts at `offset`. `along` has the
        dimension of each set, or `None` for a set that the array does not have."""
        steps = np.cumprod([1, *shape], dtype=np.int64)
        kept = [1 if axis in along else extent for axis, extent in enumerate(shape)]
        at = np.indices(kept).reshape(len(shape), prod(kept), order="F")
        by_set = [0 if axis is None else int(steps[axis]) for axis in along]
        return cls(offset + steps[:-1] @ at, np.tile(np.array(by_set, np.int64), (prod(kept), 1)))

    @classmethod
    def joined(cls, parts: Sequence["AtCell"], sets: int) -> "AtCell":
        return cls(
            np.concatenate([np.empty(0, np.int64), *(part.first for part in parts)]),
            np.concatenate([np.empty((0, sets), np.int64), *(part.strides for part in parts)]),
        )

    @property
    def size(self) -> int:
        return self.first.size

    def positions(self, cell: jax.Array) -> jax.Array:
        """Return the positions at a cell, whose subscripts count from 1."""
        return jnp.asarray(self.first) + jnp.asarray(self.strides) @ (cell.astype(jnp.int64) - 1)

    def at(self, steps: np.ndarray) -> np.ndarray:
        """Return the positions some steps along the sets away from the first cell."""
        found: np.ndarray = self.first + self.strides @ steps
        return found

    def take(self, values: jax.Array, cell: jax.Array) -> jax.Array:
        return values[self.positions(cell)] if self.strides.any() else values[self.first]


@dataclass(frozen=True, eq=False)
class GroupFrame:
    """Where the states of each group of a `subcycle` node are in the state of the model."""

    sets: tuple[str, ...]
    extents: tuple[int, ...]
    """The number of members of each set."""
    whole: StateLayout
    """That of the model."""
    layout: StateLayout
    """The states that the node advances, at one group."""
    axes: Mapping[str, tuple[int, ...]]
    """For each of them, the dimension of each set."""
    elements: AtCell
    """Those of `layout` in the state of the model."""

    @classmethod
    def of(cls, node: SubcycleNode, whole: StateLayout) -> "GroupFrame":
        if unknown := node.group_dims.keys() - {variable.name for variable in whole.variables}:
            raise ConfigError(f"schedule node {node.id!r}: the model has no states {unknown}")
        variables, parts, extents, offset = [], [], set(), 0
        axes = {name: tuple(d - 1 for d in dims) for name, dims in node.group_dims.items()}
        for variable in whole.variables:
            if (along := axes.get(variable.name)) is None:
                continue
            if len(along) != len(node.group) or not set(along) <= set(range(len(variable.shape))):
                raise ConfigError(
                    f"schedule node {node.id!r}: group_dims does not say where "
                    f"{variable.name!r} has the sets {node.group}"
                )
            extents.add(tuple(variable.shape[axis] for axis in along))
            shape = tuple(1 if i in along else x for i, x in enumerate(variable.shape))
            variables.append(replace(variable, shape=shape, offset=offset))
            offset += variables[-1].size
            parts.append(AtCell.of(variable.shape, along, variable.offset))
        if len(extents) != 1:
            raise ConfigError(
                f"schedule node {node.id!r}: its states have different extents along {node.group}"
            )
        elements = AtCell.joined(parts, len(node.group))
        return cls(node.group, extents.pop(), whole, StateLayout(tuple(variables)), axes, elements)

    @property
    def count(self) -> int:
        """The number of groups."""
        return prod(self.extents)

    @cached_property
    def _steps(self) -> np.ndarray:
        return np.cumprod([1, *self.extents], dtype=np.int64)[:-1]

    def cell(self, group: jax.Array) -> jax.Array:
        """Return the subscripts of a group, int32 and from 1. The first set varies fastest."""
        along = group.astype(jnp.int64) // jnp.asarray(self._steps) % jnp.asarray(self.extents)
        return (along + 1).astype(jnp.int32)

    def group(self, cell: jax.Array) -> jax.Array:
        """Return the number of the group at a cell."""
        return jnp.sum((cell.astype(jnp.int64) - 1) * jnp.asarray(self._steps))

    def positions(self, group: int) -> np.ndarray:
        """Return the positions in the state of the model of one group's elements."""
        cell = group // self._steps % np.array(self.extents)
        return self.elements.at(cell)

    def split(self, name: str, elements: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the group of some elements of a state, and the place of each among those that
        the state has there. Elements count from 0 in each state."""
        (state,) = (each for each in self.whole.variables if each.name == name)
        (own,) = (each for each in self.layout.variables if each.name == name)
        subscripts = np.array(np.unravel_index(elements, state.shape, order="F"))
        along = self.axes[name]
        groups = self._steps @ subscripts[list(along)]
        subscripts[list(along)] = 0
        return groups, np.cumprod((1, *own.shape))[:-1] @ subscripts


# Documents


@dataclass(frozen=True, eq=False)
class _Input:
    """Where the value of a state of a document comes from."""

    name: str
    offset: int | None
    """The place among the group's own states of one that the node advances."""
    at: AtCell | None
    """The elements to take of the values of the whole domain, for a program of one cell."""
    size: int
    given: bool
    """Whether it is an observed that the caller gives."""


@dataclass(frozen=True, kw_only=True, eq=False)
class GroupDocument:
    """A document of a plan at one group. It stands for its `BoundDocument`.

    EarthSciAST's program for one cell evaluates it, if there is one. Otherwise it is evaluated
    over the whole domain, with the group's states in their places, and the group's elements
    are taken from the result.
    """

    whole: BoundDocument
    frame: GroupFrame
    cell_program: Any | None
    over_domain: frozenset[str] = frozenset()
    """Of the observeds it is given and the states whose derivatives it computes, those whose
    values are of the whole domain."""
    unread: frozenset[str] = frozenset()
    """The observeds it is given and does not read."""
    whole_too: Mapping[str, str] = field(default_factory=dict)
    """Names for the values over the whole domain of states whose values at the group it returns
    too. It then has no program for one cell."""
    number: int = -1

    @property
    def path(self) -> str:
        return self.whole.path

    @property
    def program(self) -> Any:
        return self.whole.program

    @property
    def buffers(self) -> frozenset[int]:
        return self.whole.buffers

    @property
    def observeds(self) -> tuple[str, ...]:
        return self.whole.observeds

    @property
    def model_parameters(self) -> int:
        return self.whole.model_parameters

    def describe(self, check: int, details: Sequence[int]) -> str:
        return describe_check(self.cell_program, check, details)

    def take(self, values: jax.Array, names: Sequence[str]) -> jax.Array:
        return take_blocks(self.blocks, values, names)

    def _along(self, name: str) -> list[int | None]:
        """Return the dimension that a state of the document has for each set of the group."""
        own = self.whole.index_sets.get(name, ())
        return [own.index(each) if own.count(each) == 1 else None for each in self.frame.sets]

    @cached_property
    def _outputs(self) -> tuple[dict[str, Block], AtCell]:
        """The blocks of what a call returns, and where they are in the whole domain's."""
        blocks, parts, start, offset = {}, [], 0, 0
        named = {own: name for name, own in self.whole_too.items()}
        for state in self.whole.program.state_layout:
            places = {state.name: self.elements_of(state.name)}
            if state.name in named:
                places[named[state.name]] = AtCell.of(state.shape, [None] * len(self.frame.sets))
            for name, at in places.items():
                parts.append(replace(at, first=at.first + offset))
                blocks[name] = (start, at.size)
                start += at.size
            offset += prod(state.shape)
        return blocks, AtCell.joined(parts, len(self.frame.sets))

    @property
    def blocks(self) -> Mapping[str, Block]:
        return self._outputs[0]

    def elements_of(self, name: str) -> AtCell:
        """Return which elements of a state over the whole domain it computes."""
        along = [None] * len(self.frame.sets) if name in self.over_domain else self._along(name)
        return AtCell.of(self._shape_of(name), along)

    def _widened(self, name: str, value: jax.Array, cell: jax.Array) -> jax.Array:
        """Return an observed over the whole domain, with zeros where it is not read."""
        if name in self.over_domain:
            return value
        whole = jnp.zeros(prod(self._shape_of(name)), value.dtype)
        if name in self.unread:
            return whole
        return whole.at[self.elements_of(name).positions(cell)].set(value)

    def _shape_of(self, name: str) -> tuple[int, ...]:
        """Return the shape over the whole domain of a state of the document."""
        program = self.whole.program
        shape: tuple[int, ...]
        layout = (*program.state_layout, *program.aux_layout)
        (shape,) = (each.shape for each in layout if each.name == name)
        return shape

    @cached_property
    def _inputs(self) -> tuple[tuple[_Input, ...], tuple[_Input, ...]]:
        """What each state of the program for one cell is, those it writes and the others."""
        assert self.cell_program is not None
        whole = {variable.name: variable for variable in self.frame.whole.variables}
        own = {variable.name: variable.offset for variable in self.frame.layout.variables}
        program = self.whole.program
        shapes = {each.name: each.shape for each in (*program.state_layout, *program.aux_layout)}

        def source(state: Any) -> _Input:
            name, shape = state.name, shapes[state.name]
            given = name in self.whole.observeds and name not in self.unread
            at = None
            if name in whole and name not in own:
                at = AtCell.of(shape, self._along(name), whole[name].offset)
            elif given and name in self.over_domain:
                at = AtCell.of(shape, self._along(name))
            return _Input(name, own.get(name), at, prod(state.shape), given)

        layouts = self.cell_program.state_layout, self.cell_program.aux_layout
        states, others = (tuple(map(source, layout)) for layout in layouts)
        return states, others

    def __call__(
        self,
        u: jax.Array,
        p: jax.Array,
        t: jax.Array,
        forcing: Forcing,
        values: Mapping[str, jax.Array] | None = None,
    ) -> Evaluation:
        """Return the derivatives as `blocks` says. `u` has the group's states only, and the last
        two of `forcing` are the state around them and the cell."""
        *_, base, cell = forcing
        given = values or {}
        arguments = self.whole.arguments(p, t, forcing)
        if self.cell_program is None:
            model = base.at[self.frame.elements.positions(cell)].set(u)
            whole = {name: self._widened(name, given[name], cell) for name in self.observeds}
            made = self.whole(model, p, t, forcing, whole)
            return Evaluation(self._outputs[1].take(made.value, cell), made.fault)

        def value(source: _Input) -> jax.Array:
            if source.offset is not None:
                return u[source.offset : source.offset + source.size]
            if source.given:
                own = given[source.name]
                return own if source.at is None else source.at.take(own, cell)
            if source.at is not None:
                return source.at.take(base, cell)
            return jnp.zeros(source.size, u.dtype)

        def vector(sources: tuple[_Input, ...]) -> jax.Array:
            return jnp.concatenate([u[:0], *map(value, sources)])

        states, others = map(vector, self._inputs)
        result, record = self.cell_program.fragment(
            states, others, *arguments, cell.astype(jnp.int32)[:, None]
        )
        record = jax.tree.map(lambda each: each[0], record)
        return Evaluation(result, fault_of(self.cell_program, self.number, record))


def _cell_program(document: BoundDocument, sets: Sequence[str]) -> Any | None:
    """Return EarthSciAST's program of a document at one cell, or `None` if it refuses one, with a
    warning that says why."""
    import earthsci_ast
    from earthsci_ast.errors import SimulationError

    try:
        program = earthsci_ast.lanes(document.program, "columns", sets, capacity=1)
        # It leaves out a state without the sets, whose derivative is then zero.
        left_out = sorted(document.blocks.keys() - {state.name for state in program.state_layout})
        if not left_out:
            return program
        reason = f"its program for one cell has no {', '.join(left_out)}"
    except SimulationError as refusal:
        reason = str(refusal)
    warnings.warn(
        f"{document.path} is evaluated over the whole domain in every group of a subcycle over "
        f"{', '.join(sets)}: {reason}",
        RuntimeWarning,
        stacklevel=2,
    )
    return None


# Operators


@dataclass(frozen=True, kw_only=True, eq=False)
class GroupOperator(PlannedOperator):
    """A term operator, or an algebraic one, at one group."""

    frame: GroupFrame

    @cached_property
    def _found(self) -> dict[int, tuple[Band, np.ndarray | None]]:
        """The results of `_at_group` so far, by the number of the band."""
        return {}

    def _band(self, number: int) -> Band:
        return self._at_group(number)[0]

    def _at_group(self, number: int) -> tuple[Band, np.ndarray | None]:
        """Return the entries of a band that any group has, and bool[groups, entries], which of
        them each has, or `None` if every group has all."""
        if number in self._found:
            return self._found[number]
        frame, band = self.frame, read_band(self.structure["bands"][number], self.frame.whole)
        sizes = {state.name: state.size for state in frame.layout.variables}
        whole = next(state.size for state in frame.whole.variables if state.name == band.row)
        groups, rows = frame.split(band.row, band.rows)
        others, columns = frame.split(band.column, band.columns)
        if np.any(groups != others):
            raise ConfigError(
                f"the Jacobian of operator {self.name!r} couples {band.row!r} of a group to "
                f"{band.column!r} of another"
            )
        # A field has the dimensions of its rows, and after them those that are summed over.
        elements = rows + sizes[band.row] * (band.elements // whole)
        entries, place = np.unique(elements * sizes[band.column] + columns, return_inverse=True)
        has = np.zeros((frame.count, entries.size), bool)
        has[groups, place] = True
        elements, columns = np.divmod(entries, sizes[band.column])
        made = Band(band.row, band.column, elements, elements % sizes[band.row], columns)
        self._found[number] = made, None if has.all() else has
        return self._found[number]

    @cached_property
    def _partial(self) -> tuple[dict[int, int], np.ndarray, np.ndarray] | None:
        """The bands that not every group has whole, or `None` without any: where the entries of
        each start among those of all, which values of the document these are, and bool[groups,
        entries], which of them each group has."""
        starts, elements, has, start = {}, [], [], 0
        for number in self._bands:
            _, own = self._at_group(number)
            if own is not None:
                starts[number] = start
                start += own.shape[1]
                elements.append(self._elements(number))
                has.append(own)
        return (starts, np.concatenate(elements), np.concatenate(has, axis=1)) if starts else None

    def _sources(self, number: int) -> np.ndarray:
        if self._partial is None or number not in self._partial[0]:
            return self._elements(number)
        # They follow the values of the document.
        assert self.jacobian is not None
        first = sum(size for _, size in self.jacobian.blocks.values()) + self._partial[0][number]
        return first + np.arange(self._bands[number].elements.size)

    def _fields(self, values: jax.Array, forcing: Forcing) -> jax.Array:
        if self._partial is None:
            return values
        _, elements, has = self._partial
        own = jnp.asarray(has)[self.frame.group(forcing[-1])]
        return jnp.concatenate([values, jnp.where(own, values[elements], 0.0)])


@dataclass(frozen=True, eq=False)
class GroupArray:
    """An array parameter of the plan at one group."""

    values: np.ndarray
    at: AtCell

    @property
    def size(self) -> int:
        return self.at.size

    def __call__(self, forcing: Forcing) -> jax.Array:
        return self.at.take(jnp.asarray(self.values), forcing[-1])


# The problem


@dataclass(frozen=True, eq=False)
class _Scheduled:
    """What the child of a `subcycle` node names."""

    operators: tuple[str, ...]
    algebraic: tuple[str, ...]
    maps: tuple[str, ...]
    limits: tuple[str, ...]
    nodes: frozenset[str]

    @classmethod
    def of(cls, node: SubcycleNode) -> "_Scheduled":
        operators, algebraic, maps = dict[str, None](), dict[str, None](), dict[str, None]()
        below = list(walk(node.child))
        for each in below:
            match each:
                case StepOptions():
                    operators.update(dict.fromkeys(each.evaluated))
                case SolveNode():
                    algebraic.update(dict.fromkeys(each.operators))
                case MapNode():
                    maps[each.operator] = None
        limits = [each.source for each in node.limits if not isinstance(each, MaximumLimit)]
        return cls(
            tuple(operators),
            tuple(algebraic),
            tuple(maps),
            tuple(dict.fromkeys(limits)),
            frozenset(each.id for each in below),
        )


@dataclass(frozen=True, eq=False)
class _Builder:
    """Puts the documents of a plan at the groups of one node."""

    problem: Problem
    node: SubcycleNode
    frame: GroupFrame
    number: Number
    names: _Scheduled
    programs: dict[BoundDocument, Any | None] = field(default_factory=dict)

    def program(self, document: BoundDocument) -> Any | None:
        if document not in self.programs:
            self.programs[document] = _cell_program(document, self.frame.sets)
        return self.programs[document]

    @cached_property
    def handed(self) -> tuple[HandedObserveds, ...]:
        return tuple(each for each in self.problem.handed if each.node in self.names.nodes)

    @cached_property
    def over_domain(self) -> frozenset[str]:
        """The observeds whose values over the whole domain some document reads, because EarthSciAST
        has no program of it for one cell."""
        problem, found = self.problem, set[str]()
        readers: list[tuple[BoundDocument, Mapping[str, str]]] = []
        shifts = set[str]()
        samplers: list[Sampler] = []
        for name in (*self.names.operators, *self.names.algebraic):
            operator = problem.operators[name]
            assert isinstance(operator, PlannedOperator)
            own = operator.right_hand_side, operator.jacobian, operator.time_derivative
            readers += [(each, {}) for each in own if each is not None]
            samplers += operator.samplers
            if operator.switches is not None:
                readers += [(each, {}) for each in _located_by(operator.switches)]
                shifts |= operator.switches.shifts.keys()
        for name in self.names.algebraic:
            equations = problem.algebraic[name]
            if isinstance(equations.observeds, PlannedObserveds):
                readers.append((equations.observeds.sampler.document, {}))
            if isinstance(equations.invariant, Sampler):
                samplers.append(equations.invariant)
        for handed in self.handed:
            assert isinstance(handed.sample, Sampler)
            samplers.append(handed.sample)
            for of_map, names in handed.readers.items():
                readers.append((_map_of(problem, of_map).document, names))
            for of_limit, names in handed.limit_readers.items():
                readers.append((_limit_of(problem, of_limit).values.document, names))
        if (located := problem.switching.get(self.node.id)) is not None:
            assert isinstance(located, Sampler)
            samplers.append(located)
        for document, names in readers:
            if self.program(document) is None:
                # Which shifts an operator has is for `_at_every_cell` to say.
                found.update(names.get(x, x) for x in document.observeds if x not in shifts)
        # What a document computes over the whole domain it also reads there.
        before = -1
        while before != len(found):
            before = len(found)
            for sampler in samplers:
                if self.program(sampler.document) is None or found & sampler.outputs.keys():
                    found.update(sampler.document.observeds)
        return frozenset(found)

    def document(
        self,
        whole: BoundDocument,
        *,
        over_domain: Iterable[str] = (),
        unread: Iterable[str] = (),
        whole_too: Mapping[str, str] | None = None,
    ) -> BoundDocument:
        needs_whole = whole_too or set(over_domain) & whole.blocks.keys()
        made = GroupDocument(
            whole=whole,
            frame=self.frame,
            cell_program=None if needs_whole else self.program(whole),
            over_domain=frozenset(over_domain),
            unread=frozenset(unread),
            whole_too=whole_too or {},
            number=whole.number,
        )
        if made.cell_program is not None:
            made = replace(made, number=self.number(made))
        # What an operator asks of a document, both have.
        return cast(BoundDocument, made)

    @property
    def right_hand_sides(self) -> tuple[BoundDocument, ...]:
        """Those of the operators of the leaves, over the whole domain."""
        operators = [self.problem.operators[name] for name in self.names.operators]
        documents = [getattr(each, "right_hand_side", None) for each in operators]
        return tuple(each for each in documents if isinstance(each, BoundDocument))

    def reader(self, whole: BoundDocument, names: Mapping[str, str] | None = None) -> BoundDocument:
        """Return a document that reads observeds, for which it has other `names`."""
        named = names or {}
        over = [own for own in whole.observeds if named.get(own, own) in self.over_domain]
        return self.document(whole, over_domain=over)

    def sampler(self, whole: Sampler, *, located: bool = False) -> Sampler:
        """Return what samples observeds. Those `located` come with their switching functions."""
        document = whole.document
        over = {own for name, own in whole.outputs.items() if name in self.over_domain}
        if located:
            assert self.node.tolerance is not None
            regimes = (*self.node.tolerance.locate, *self.node.tolerance.switching)
            entries = list(zip(whole.outputs.values(), regimes, strict=True))
            lacking = {
                regime
                for own, regime in entries[: len(self.node.tolerance.locate)]
                if not _has_each(document, own, self.frame.sets)
            }
            # A group compares the functions of such a regime at every cell.
            over |= {own for own, regime in entries if regime in lacking}
            if any(regime in self.over_domain for _, regime in entries):
                # A group also compares regimes that no leaf holds, where those are that it reads.
                over = set(whole.outputs.values())
        over |= set(document.observeds) & self.over_domain
        return replace(whole, document=self.document(document, over_domain=over))

    def operator(self, name: str) -> GroupOperator:
        whole = self.problem.operators[name]
        assert isinstance(whole, PlannedOperator)
        return self.at_group(whole, samplers=tuple(map(self.sampler, whole.samplers)))

    def at_group(self, whole: PlannedOperator, **changes: Any) -> GroupOperator:
        own = {each.name: getattr(whole, each.name) for each in fields(PlannedOperator)}
        documents: dict[str, Any] = {
            kind: None if own[kind] is None else self.reader(own[kind])
            for kind in ("right_hand_side", "jacobian", "time_derivative")
            if kind not in changes
        }
        if whole.switches is not None:
            documents["switches"] = self.switches(whole.name, whole.switches)
        return GroupOperator(
            frame=self.frame, **{**own, "model": self.frame.layout, **documents, **changes}
        )

    def _switches_of(self, name: str) -> SwitchingDocuments | None:
        switches: SwitchingDocuments | None
        switches = getattr(self.problem.operators[name], "switches", None)
        return switches

    @cached_property
    def _at_every_cell(self) -> dict[str, frozenset[str]]:
        """For each operator with switching surfaces, the states that shift those that a group has
        at every cell, and not only at its own (spec/methods.md §18.5).

        An operator needs all of its surfaces if some document with them has no program for one
        cell, and then a leaf watches them all, for its other operators too.
        """
        needed = {
            name: frozenset(switches.shifts)
            if any(self.program(each) is None for each in _located_by(switches))
            else frozenset[str]()
            for name in self.names.operators
            if (switches := self._switches_of(name)) is not None
        }
        for leaf in walk(self.node.child):
            if isinstance(leaf, StepOptions) and leaf.locates_surfaces:
                # An operator is advanced by one leaf only.
                own = [name for name in leaf.operators if name in needed]
                watched = frozenset[str]().union(*(needed[name] for name in own))
                for name in own:
                    switches = self._switches_of(name)
                    assert switches is not None
                    needed[name] = watched & switches.shifts.keys()
        return needed

    @cached_property
    def _sites(self) -> tuple[dict[tuple[str, bool], slice], AtCell]:
        """Return the numbers of the surfaces of a group, for each state that shifts some of them
        and whether these are at every cell, and which of the whole problem's they are.

        Two leaves can share surfaces that only one of them watches at every cell. They number
        these apart.
        """
        found: dict[tuple[str, bool], tuple[int, AtCell]] = {}
        for name, everywhere in self._at_every_cell.items():
            switches = self._switches_of(name)
            assert switches is not None
            functions = cast(GroupDocument, self._functions(switches, everywhere))
            for (shift, places), output in zip(
                switches.shifts.items(), switches.outputs, strict=True
            ):
                found[shift, shift in everywhere] = places.start, functions.elements_of(output)
        numbers, parts, start = {}, [], 0
        for key, (offset, at) in sorted(found.items(), key=lambda each: (each[1][0], each[0])):
            numbers[key] = slice(start, start + at.size)
            parts.append(replace(at, first=at.first + offset))
            start += at.size
        return numbers, AtCell.joined(parts, len(self.frame.sets))

    @property
    def surfaces(self) -> AtCell:
        """Which of the problem's switching surfaces a group has."""
        return self._sites[1]

    def _functions(self, switches: SwitchingDocuments, everywhere: frozenset[str]) -> BoundDocument:
        """Return what computes the switching functions of an operator."""
        over = set(switches.functions.observeds) & self.over_domain
        outputs = zip(switches.shifts, switches.outputs, strict=True)
        over |= {output for shift, output in outputs if shift in everywhere}
        return self.document(switches.functions, over_domain=over)

    def switches(self, name: str, whole: SwitchingDocuments) -> SwitchingDocuments:
        """Return what locates the surfaces that a group has of an operator."""
        numbers, everywhere = self._sites[0], self._at_every_cell[name]
        shifts = {shift: numbers[shift, shift in everywhere] for shift in whole.shifts}
        shifted = {}
        for path, document in whole.shifted.items():
            over = set(document.observeds) & (self.over_domain | everywhere)
            shifted[path] = self.document(document, over_domain=over)
        # What is known of a surface is the same at every cell.
        sizes = [places.stop - places.start for places in whole.shifts.values()]
        firsts = np.cumsum([0, *sizes[:-1]])
        counts = [places.stop - places.start for places in shifts.values()]
        surfaces = replace(
            whole.surfaces,
            slots=np.concatenate([np.r_[places] for places in shifts.values()]),
            zero_side=np.repeat(whole.surfaces.zero_side[firsts], counts),
            state_free=np.repeat(whole.surfaces.state_free[firsts], counts),
            independent_cells=False,
        )
        functions = self._functions(whole, everywhere)
        return replace(
            whole, surfaces=surfaces, functions=functions, shifted=shifted, shifts=shifts
        )

    def equations(self, name: str) -> AlgebraicEquations:
        whole = self.problem.algebraic[name]
        observeds, invariant = whole.observeds, whole.invariant
        if observeds is not None:
            assert isinstance(observeds, PlannedObserveds)
            document, outputs = observeds.sampler.document, observeds.sampler.outputs
            over = (set(document.observeds) - set(outputs.values())) & self.over_domain
            elsewhere = self._frozen_elsewhere(name)
            # The solve reads such an observed at the group, and the Jacobian at every cell.
            far = {each: f"{each} at every cell" for each in elsewhere}
            own = self.document(
                document,
                over_domain=over,
                unread=outputs.values(),
                whole_too={far[each]: outputs[each] for each in far},
            )
            outputs = {**outputs, **{name: name for name in far.values()}}
            sampler = replace(observeds.sampler, document=own, outputs=outputs)
            observeds = replace(observeds, sampler=sampler)
            if (frozen := observeds.frozen) is not None:
                assert frozen.jacobian is not None
                over = {frozen.own_names[each] for each in elsewhere}
                jacobian = self.document(frozen.jacobian, over_domain=over)
                names = {far.get(each, each): x for each, x in frozen.own_names.items()}
                at_group = self.at_group(frozen, samplers=(), jacobian=jacobian, own_names=names)
                observeds = replace(observeds, frozen=at_group)
        if invariant is not None:
            assert isinstance(invariant, Sampler)
            invariant = self.sampler(invariant)
        return replace(
            whole,
            arrays={each: self._array(name, each) for each in whole.arrays},
            observeds=observeds,
            invariant=invariant,
        )

    def _frozen_elsewhere(self, name: str) -> frozenset[str]:
        """Return the frozen observeds of an algebraic operator of which the Jacobian with them
        frozen reads other elements than those of the group."""
        equations = self.problem.algebraic[name]
        observeds = equations.observeds
        assert isinstance(observeds, PlannedObserveds)
        if observeds.frozen is None:
            return frozenset()
        jacobian = observeds.frozen.jacobian
        assert jacobian is not None
        # A program for one cell reads nothing of another.
        if self.program(jacobian) is not None:
            return frozenset()
        found = _reads_elsewhere(self.frame, jacobian)
        own_names = observeds.frozen.own_names
        read = frozenset(each for each, own in own_names.items() if own in found)
        if read and self.program(observeds.sampler.document) is not None:
            raise UnsupportedError(
                f"a subcycle with group over a solve whose Jacobian reads frozen observeds of "
                f"other groups ({jacobian.path}), which the Julia and Rust runtimes evaluate for "
                "one group only, so that the solve fails",
                self.node.id,
            )
        relaxed = {
            each
            for node in walk(self.node.child)
            if isinstance(node, SolveNode) and name in node.operators
            for action in node.method.recover
            if isinstance(action, UnderrelaxFrozen)
            for each in action.factors
        }
        if both := sorted(relaxed & read):
            raise UnsupportedError(
                f"a subcycle with group over a solve with underrelax_frozen of {both}, which its "
                "Jacobian reads of other groups",
                self.node.id,
            )
        return read

    def _array(self, operator: str, name: str) -> GroupArray:
        """Return an array that is a bound or a scale of unknowns, which has their shape."""
        values = np.asarray(self.problem.algebraic[operator].arrays[name])
        if values.size == 1:
            return GroupArray(values, AtCell.of((1,), [None] * len(self.frame.sets)))
        written = self.problem.operators[operator].entry["writes"]  # type: ignore[attr-defined]
        for state in self.frame.whole.variables:
            if state.name in written and state.size == values.size:
                return GroupArray(values, AtCell.of(state.shape, self.frame.axes[state.name]))
        raise ConfigError(f"{name!r} has {values.size} elements, as no unknown of {operator!r} has")

    def map(self, name: str) -> PlannedMap:
        whole = _map_of(self.problem, name)
        if whole.param_writes.size:
            raise UnsupportedError(
                f"a map operator that sets parameters ({name!r}) in a subcycle with group",
                self.node.id,
            )
        offsets = {state.offset: state for state in self.frame.whole.variables}
        states = [offsets[i].name for i in whole.writes.tolist() if i in offsets]
        return replace(
            whole,
            document=self.reader(whole.document, self._handed_to(name, "readers")),
            writes=np.concatenate(
                [np.empty(0, np.int64), *map(self.frame.layout.positions, states)]
            ),
        )

    def limit(self, name: str) -> PlannedLimit:
        whole = _limit_of(self.problem, name)
        document = self.reader(whole.values.document, self._handed_to(name, "limit_readers"))
        made = replace(whole, values=replace(whole.values, document=document))
        if (size := document.blocks[made.values.outputs[name]][1]) != 1:
            raise ConfigError(
                f"{document.path} computes {size} elements for a group, not one limit"
            )
        return made

    def _handed_to(self, name: str, kind: str) -> dict[str, str]:
        """Return the names that a map or a limit has for the observeds handed on to it."""
        found: dict[str, str] = {}
        for handed in self.handed:
            found |= getattr(handed, kind).get(name, {})
        return found

    def handed_on(self, whole: HandedObserveds) -> HandedObserveds:
        assert isinstance(whole.sample, Sampler)
        sample = self.sampler(whole.sample)
        blocks = sample.document.blocks
        sizes = {name: blocks[sample.outputs[name]][1] for name in whole.sizes}
        return replace(whole, sizes=sizes, sample=sample)


def _reads_at(frame: GroupFrame, report: Any, group: int) -> Mapping[str, Any]:
    """Return what the elements of a group read of each state, by EarthSciAST's report."""
    import earthsci_ast

    cell = np.array(np.unravel_index(group, frame.extents, order="F"), np.int32) + 1
    found: Mapping[str, Any] = earthsci_ast.reads_at_cells(report, frame.sets, cell[:, None])
    return found


def _reads_elsewhere(frame: GroupFrame, document: BoundDocument) -> frozenset[str]:
    """Return the observeds of which some group reads another element than its own."""
    import earthsci_ast

    at_group = GroupDocument(whole=document, frame=frame, cell_program=None)
    own = {name: at_group.elements_of(name) for name in document.observeds}
    left = {name: at for name, at in own.items() if at.strides.any()}
    report, found = earthsci_ast.element_reads(document.program), set[str]()
    for group in range(frame.count if left else 0):
        cell = np.array(np.unravel_index(group, frame.extents, order="F"))
        for name, read in _reads_at(frame, report, group).items():
            if name in left and (
                read.at is None or not np.isin(read.at, left[name].at(cell)).all()
            ):
                found.add(name)
    return frozenset(found)


def _located_by(switches: SwitchingDocuments) -> tuple[BoundDocument, ...]:
    """Return the documents that locate the surfaces of an operator."""
    return switches.functions, *switches.shifted.values()


def _has_each(document: BoundDocument, name: str, sets: Sequence[str]) -> bool:
    """Return whether a state of a document has each of the index sets once."""
    own = document.index_sets.get(name, ())
    return all(own.count(each) == 1 for each in sets)


@dataclass(frozen=True, eq=False)
class _Compared:
    """Which elements of the located regimes, and of their switching functions, a group compares
    (spec/methods.md §18.6).

    They are the elements of a regime that its leaves read, at whatever cell. A regime that none
    of them holds is read through the definitions of those that they hold: at the group's cell and
    at the cells of what it reads. A switching function goes with the elements of its regime.
    Of a regime without the group's sets that no leaf holds, and of its functions, every element
    is compared.
    """

    node: str
    frame: GroupFrame
    document: BoundDocument
    """The switching document, over the whole domain."""
    states: tuple[str, ...]
    """Its state for each entry."""
    regimes: tuple[str, ...]
    """The located regimes: the first entries."""
    regime_of: tuple[int, ...]
    """The number of the regime of each of the other entries."""
    readers: tuple[BoundDocument, ...]
    """The right-hand sides of the leaves. Their derivatives read no more."""

    def __post_init__(self) -> None:
        """Raise `UnsupportedError` where the Julia and Rust runtimes compare other elements."""
        own = [set(self.document.index_sets.get(name, ())) & self._sets for name in self.states]
        held = self._held
        whole = [groups is not None for _, groups in self._groups_of]
        for k, regime in enumerate(self.regimes):
            if own[k] and not whole[k] and regime not in held:
                raise self._refusal(
                    f"{regime!r}, which does not have each of its sets once and no leaf holds"
                )
        for k, number in enumerate(self.regime_of, len(self.regimes)):
            regime = self.regimes[number]
            if whole[number] and own[k] and not whole[k]:
                raise self._refusal(
                    f"{regime!r}, a function of which does not have each of its sets once"
                )
            if not whole[number] and own[k] and regime in held:
                raise self._refusal(
                    f"{regime!r}, which does not have each of its sets once, and has a function "
                    "with some"
                )

    def _refusal(self, regime: str) -> UnsupportedError:
        return UnsupportedError(
            f"a subcycle with group that locates {regime} ({self.document.path}): the Julia and "
            "Rust runtimes compare different elements",
            self.node,
        )

    @property
    def _sets(self) -> set[str]:
        return set(self.frame.sets)

    @cached_property
    def _held(self) -> set[str]:
        """The observeds that some leaf holds."""
        return {name for reader in self.readers for name in reader.observeds}

    @property
    def _has_unheld(self) -> bool:
        return not self._held.issuperset(self.regimes)

    @cached_property
    def _groups_of(self) -> list[tuple[int, np.ndarray | None]]:
        """The elements of each entry, and the group at the cell of each, or `None` for an entry
        that does not have each of the sets once."""
        shapes = {state.name: state.shape for state in self.document.program.state_layout}
        found: list[tuple[int, np.ndarray | None]] = []
        for name in self.states:
            shape, own = shapes[name], self.document.index_sets.get(name, ())
            groups = None
            if _has_each(self.document, name, self.frame.sets):
                steps = np.cumprod([1, *self.frame.extents])
                at = np.indices(shape).reshape(len(shape), -1, order="F")
                groups = np.zeros(prod(shape), np.int64)
                for step, each in zip(steps, self.frame.sets, strict=False):
                    groups += step * at[own.index(each)]
            found.append((prod(shape), groups))
        return found

    @cached_property
    def _reports(self) -> list[Any]:
        import earthsci_ast

        return [earthsci_ast.element_reads(reader.program) for reader in self.readers]

    def of(self, group: int) -> list[np.ndarray]:
        """Return the elements of each entry that a group compares."""
        every = [np.arange(size) for size, _ in self._groups_of]
        read: dict[int, np.ndarray] = {}
        for reader, report in zip(self.readers, self._reports, strict=True):
            held = set(reader.observeds) & set(self.regimes)
            at_cell = _reads_at(self.frame, report, group)
            for name in held:
                k, own = self.regimes.index(name), at_cell.get(name)
                more = np.empty(0, np.int64)
                if own is not None:
                    if own.at is None and self._groups_of[k][1] is None and self._has_unheld:
                        raise self._refusal(
                            f"{name!r}, which does not have each of its sets once and is read at "
                            "every element, beside a regime that no leaf holds"
                        )
                    more = every[k] if own.at is None else np.asarray(own.at, np.int64)
                read[k] = np.union1d(read.get(k, more), more)
        cells = {group}
        for k, elements in read.items():
            if (groups := self._groups_of[k][1]) is not None:
                cells.update(groups[elements].tolist())

        def at(k: int, cells: set[int]) -> np.ndarray:
            groups = self._groups_of[k][1]
            return every[k] if groups is None else np.flatnonzero(np.isin(groups, list(cells)))

        compared = [read[k] if k in read else at(k, cells) for k in range(len(self.regimes))]
        for k, regime in enumerate(self.regime_of, len(self.regimes)):
            groups = self._groups_of[regime][1]
            compared.append(
                every[k] if groups is None else at(k, set(groups[compared[regime]].tolist()))
            )
        return compared

    def masks(self, sampled: GroupDocument) -> tuple[np.ndarray, ...]:
        """Return `Problem.compared` for what `sampled` computes of the entries."""
        count = self.frame.count
        places = [sampled.elements_of(name) for name in self.states]
        masks = tuple(np.zeros((count, each.size), bool) for each in places)
        for group in range(count):
            steps = np.array(np.unravel_index(group, self.frame.extents, order="F"))
            for mask, place, elements in zip(masks, places, self.of(group), strict=True):
                mask[group] = np.isin(place.at(steps), elements)
        return masks


def _map_of(problem: Problem, name: str) -> PlannedMap:
    operator = problem.maps[name]
    assert isinstance(operator, PlannedMap)
    return operator


def _limit_of(problem: Problem, name: str) -> PlannedLimit:
    limit = problem.limits[name]
    assert isinstance(limit, PlannedLimit)
    return limit


def at_group(problem: Problem, node: SubcycleNode, number: Number) -> Problem:
    """Return what one group of a `subcycle` node integrates.

    Raises `UnsupportedError` for a child that this runtime cannot run group by group.
    """
    frame = GroupFrame.of(node, problem.layout)
    names = _Scheduled.of(node)
    own = _Builder(problem, node, frame, number, names)
    located = problem.switching.get(node.id)
    switching: dict[str, Sampler] = {}
    compared: tuple[np.ndarray, ...] = ()
    if located is not None:
        assert isinstance(located, Sampler) and node.tolerance is not None
        sampler = switching[node.id] = own.sampler(located, located=True)
        regimes = node.tolerance.locate
        compared = _Compared(
            node=node.id,
            frame=frame,
            document=located.document,
            states=tuple(located.outputs.values()),
            regimes=regimes,
            regime_of=tuple(map(regimes.index, node.tolerance.switching)),
            readers=own.right_hand_sides,
        ).masks(cast(GroupDocument, sampler.document))
    return Problem(
        name=problem.name,
        layout=frame.layout,
        u0=problem.u0[frame.positions(0)],
        param_names=problem.param_names,
        p=problem.p,
        tspan=problem.tspan,
        operators={name: own.operator(name) for name in (*names.operators, *names.algebraic)},
        algebraic={name: own.equations(name) for name in names.algebraic},
        maps={name: own.map(name) for name in names.maps},
        limits={name: own.limit(name) for name in names.limits},
        switching=switching,
        fixed_parameters=problem.fixed_parameters,
        fields=problem.fields,
        forcing=problem.forcing,
        kept=problem.kept,
        surfaces=own.surfaces.size,
        own_surfaces=own.surfaces,
        handed=tuple(map(own.handed_on, own.handed)),
        frame=frame,
        compared=compared,
    )


def grouped_nodes(root: ScheduleNode) -> tuple[SubcycleNode, ...]:
    """Return the `subcycle` nodes with `group`."""
    return tuple(node for node in walk(root) if isinstance(node, SubcycleNode) and node.group)
