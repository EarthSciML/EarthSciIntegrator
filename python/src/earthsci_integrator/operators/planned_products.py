"""The products of a planned operator that a discrete adjoint needs.

Each comes from documents of the plan (spec/plan.md §6.6). Each is what a document of its own
computes from cotangents and directions that it has as states, except the product with the
transposed Jacobian of an operator whose steps form the Jacobian. That one has no document, and
is formed from the entries of the Jacobian document.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from functools import cached_property
from math import prod
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..errors import ConfigError
from ..problem import StateLayout, StateVariable
from .bands import Band, field_size, read_band
from .documents import BoundDocument
from .interface import DataWindow, Evaluation, Forcing
from .planned import PlannedObserveds, PlannedOperator, derivative_field, offsets_of

OF_PARAMETERS = frozenset({"vjp_p", "hess_p", "ft_vjp_p", "bounds_vjp_p"})
"""The products that are derivatives with respect to the parameters."""

OF_DATA = frozenset({"vjp_forcing", "hess_forcing", "ft_vjp_forcing"})
"""The products that are derivatives with respect to data-fed parameters."""

DOCUMENT_KINDS = {
    "vjp_u": "vjp_u",
    "vjp_p": "vjp",
    "hess_u": "hess_u",
    "hess_p": "hess_p",
    "ft_vjp_u": "ft_vjp_u",
    "ft_vjp_p": "ft_vjp_p",
    "bounds_vjp_p": "frozen_vjp",
    "vjp_forcing": "vjp_forcing",
    "hess_forcing": "hess_forcing",
    "ft_vjp_forcing": "ft_vjp_forcing",
}
"""For each product, the kind of its document, which is also its key in the operator's entry."""

OF_BOUNDS = "bounds_vjp_p"
"""The product of the observeds of a solve, which can be bounds of its unknowns."""

_MOST_LENGTHS = 4
"""The largest number of lengths into which the runs of a band's elements are sorted. A band
with more is read one element at a time, or its program would have a part for each length."""


_WITH_ONE_COTANGENT = ("vjp", "vjp_u", "frozen_vjp", "vjp_forcing")
"""The kinds of the documents of first derivatives, whose entries have `lam` and `vjp`."""


@dataclass(frozen=True)
class _Box:
    """The derivatives by a part of a `DataWindow`, which are consecutive in a document."""

    source: int
    """Where they start among what the document computes."""
    start: int
    """Where the window starts in the result."""
    window: tuple[int, ...]
    """The shape of the window."""
    offset: tuple[int, ...]
    """The place of the first of them in the window."""
    shape: tuple[int, ...]

    def put(self, result: jax.Array, made: jax.Array) -> jax.Array:
        """Return `result` with the derivatives in it. Both are column-major."""
        own = made[self.source : self.source + prod(self.shape)].reshape(self.shape[::-1])
        end = self.start + prod(self.window)
        whole = result[self.start : end].reshape(self.window[::-1])
        whole = lax.dynamic_update_slice(whole, own, self.offset[::-1])
        return result.at[self.start : end].set(whole.ravel())


@dataclass(frozen=True, eq=False)
class ProductDocument:
    """A document of one product, bound to the model.

    It takes a fixed number of pairs of a cotangent and a direction and computes the gradient of
    the sum over the pairs. The sum of fewer pairs has zeros in the others.
    """

    document: BoundDocument
    cotangents: tuple[Mapping[str, str], ...]
    """For each pair, the document's name of the cotangent of each state that has one."""
    directions: tuple[Mapping[str, str], ...]
    """For each pair, its name of the direction in each state, or in time. Empty for a product
    that has none."""
    targets: tuple[tuple[int, int, int], ...]
    """For each part of the result: where it starts among what the document computes, where in
    the result, and its size."""
    size: int
    """The size of the result: of the model state, of the parameters or of the windows of data."""
    boxes: tuple[_Box, ...] = ()
    """The parts of the result with respect to data."""

    def __call__(
        self,
        u: jax.Array,
        p: jax.Array,
        t: jax.Array,
        forcing: Forcing,
        values: Mapping[str, jax.Array],
    ) -> Evaluation:
        """Return the product. `values` holds the document's inputs and observeds."""
        made, fault = self.document(u, p, t, forcing, values)
        result = jnp.zeros(self.size, made.dtype)
        for source, target, size in self.targets:
            result = result.at[target : target + size].set(made[source : source + size])
        for box in self.boxes:
            result = box.put(result, made)
        return Evaluation(result, fault)


def product_inputs(entry: Mapping[str, Any], kind: str) -> tuple[str, ...]:
    """Return the states of a product document that hold its cotangents and directions.

    `entry` is the operator's entry in the plan and `kind` that of the document.
    """
    pairs = _pairs(entry, kind)
    return tuple(name for side in pairs for by_state in side for name in by_state.values())


def component_of(kind: str) -> str:
    """Return the component whose states are the inputs and the outputs of a document."""
    return "VjpEval" if kind in _WITH_ONE_COTANGENT else "HvpEval"


def _pairs(
    entry: Mapping[str, Any], kind: str
) -> tuple[tuple[Mapping[str, str], ...], tuple[Mapping[str, str], ...]]:
    listed, component = entry[kind], component_of(kind)
    if kind in _WITH_ONE_COTANGENT:
        sides: tuple[Sequence[Mapping[str, str]], ...] = ([listed["lam"]], [])
    else:
        sides = (listed["mu"], listed["w"])
    cotangents, directions = (
        tuple({state: f"{component}.{name}" for state, name in each.items()} for each in side)
        for side in sides
    )
    return cotangents, directions


def bind_product(
    entry: Mapping[str, Any],
    product: str,
    document: BoundDocument,
    model: StateLayout,
    parameters: Mapping[str, tuple[int, int]],
    windows: Sequence[DataWindow] = (),
) -> ProductDocument:
    """Return a product of the operator with the plan entry `entry`.

    `document` must have been bound to compute the derivatives of the states of `component_of`,
    with `product_inputs` among its observeds. The derivatives of these are zeros, and unused.

    `parameters` has the start and the size of each parameter and each field in the parameters
    of a run. The derivatives by an array parameter that is no field are left out, and so are
    those by data that has none of `windows`.
    """
    kind = DOCUMENT_KINDS[product]
    outputs: Mapping[str, str] = entry[kind]["vjp" if kind in _WITH_ONE_COTANGENT else "hvp"]
    if product in OF_DATA:
        boxes = _boxes(entry[kind], document, windows)
        cotangents, directions = _pairs(entry, kind)
        size = sum(window.size for window in windows)
        return ProductDocument(document, cotangents, directions, (), size, boxes)
    if product in OF_PARAMETERS:
        size = max((start + count for start, count in parameters.values()), default=0)
        places = dict(parameters)
    else:
        size = model.size
        places = {state.name: (state.offset, state.size) for state in model.variables}
    parts = []
    for name, own in outputs.items():
        start, found = document.blocks.get(f"{component_of(kind)}.{own}", (0, None))
        if found is None:
            raise ConfigError(f"{document.path} does not compute {own!r}, which the plan names")
        if name not in places:
            if product in OF_PARAMETERS:
                continue
            raise ConfigError(f"{document.path} has a derivative by {name!r}, not a state")
        target, expected = places[name]
        if found != expected:
            raise ConfigError(f"{document.path} has {found} elements of {own!r}, not {expected}")
        parts.append((start, target, found))
    cotangents, directions = _pairs(entry, kind)
    return ProductDocument(document, cotangents, directions, _joined(sorted(parts)), size)


def _boxes(
    listed: Mapping[str, Any], document: BoundDocument, windows: Sequence[DataWindow]
) -> tuple[_Box, ...]:
    """Return where the derivatives by each window's parameter are in a document."""
    boxes, start = [], 0
    outputs = listed["vjp" if "vjp" in listed else "hvp"]
    for window in windows:
        if window.name in outputs:
            own = outputs[window.name]
            offset, shape = box_of(listed, window.name)
            blocks = {name.partition(".")[2]: block for name, block in document.blocks.items()}
            source, size = blocks.get(own, (0, None))
            if size != prod(shape):
                raise ConfigError(
                    f"{document.path} has {size} elements of {own!r}, and its box {prod(shape)}"
                )
            inside = tuple(a - b for a, b in zip(offset, window.offset, strict=True))
            boxes.append(_Box(source, start, window.shape, inside, shape))
        start += window.size
    return tuple(boxes)


def box_of(listed: Mapping[str, Any], name: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return the offset and the shape of the elements of a data-fed parameter by which a
    product has derivatives. `listed` is the product's entry in the plan."""
    box = listed["boxes"][name]
    return tuple(box["offset"]), tuple(box["shape"])


def _joined(parts: Sequence[tuple[int, int, int]]) -> tuple[tuple[int, int, int], ...]:
    """Return the parts with those as one that continue each other on both sides."""
    joined: list[tuple[int, int, int]] = []
    for source, target, size in parts:
        if joined and (joined[-1][0] + joined[-1][2], joined[-1][1] + joined[-1][2]) == (
            source,
            target,
        ):
            joined[-1] = (*joined[-1][:2], joined[-1][2] + size)
        else:
            joined.append((source, target, size))
    return tuple(joined)


@dataclass(frozen=True, kw_only=True, eq=False)
class DifferentiatedOperator(PlannedOperator):
    """A planned operator with those transposed products whose documents the plan has.

    It is an `AdjointOperator` if it has all of them. A product without its documents is no
    attribute of the operator, so `hasattr` tells whether it is there.
    """

    parameter_names: tuple[str, ...]
    """The names of the run's parameters, in their order, and then those of its fields."""
    whole_jacobian: BoundDocument | None
    """The Jacobian with every column, and not only those of the states that a leaf advances
    with the operator. `None` if `vjp_u` has a document, which is then what computes it."""
    products: Mapping[str, ProductDocument]

    @classmethod
    def of(
        cls,
        operator: PlannedOperator,
        parameter_names: tuple[str, ...],
        whole_jacobian: BoundDocument | None,
        products: Mapping[str, ProductDocument],
    ) -> "DifferentiatedOperator":
        """Return a planned operator with these products."""
        own = {field.name: getattr(operator, field.name) for field in fields(operator)}
        return cls(
            **own,
            parameter_names=parameter_names,
            whole_jacobian=whole_jacobian,
            products=products,
        )

    @property
    def not_differentiated(self) -> tuple[str, ...]:
        """The parameters by which the plan has no derivatives of this operator. They are those
        that its run configuration did not ask for."""
        kind = DOCUMENT_KINDS["vjp_p"]
        has = self.entry[kind]["vjp"] if "vjp_p" in self.products else ()
        return tuple(name for name in self.parameter_names if name not in has)

    @property
    def vjp_forcing(self) -> Callable[..., Evaluation]:
        return self._with_one_cotangent("vjp_forcing")

    @property
    def hess_forcing(self) -> Callable[..., Evaluation]:
        return self._with_pairs("hess_forcing")

    @property
    def ft_vjp_forcing(self) -> Callable[..., Evaluation]:
        return self._with_one_cotangent("ft_vjp_forcing")

    @property
    def vjp_u(self) -> Callable[..., Evaluation]:
        if "vjp_u" in self.products:
            return self._with_one_cotangent("vjp_u")
        if self.whole_jacobian is None:
            raise AttributeError("the plan has no document with the operator's whole Jacobian")
        return self._times_jacobian

    @property
    def vjp_p(self) -> Callable[..., Evaluation]:
        return self._with_one_cotangent("vjp_p")

    @property
    def hess_u(self) -> Callable[..., Evaluation]:
        return self._with_pairs("hess_u")

    @property
    def hess_p(self) -> Callable[..., Evaluation]:
        return self._with_pairs("hess_p")

    @property
    def ft_vjp_u(self) -> Callable[..., Evaluation]:
        return self._with_one_cotangent("ft_vjp_u")

    @property
    def ft_vjp_p(self) -> Callable[..., Evaluation]:
        return self._with_one_cotangent("ft_vjp_p")

    def _product(self, name: str) -> ProductDocument:
        if name not in self.products:
            raise AttributeError(f"the plan has no document for {name}")
        return self.products[name]

    def _with_one_cotangent(self, name: str) -> Callable[..., Evaluation]:
        product = self._product(name)

        def call(
            u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing, w: jax.Array
        ) -> Evaluation:
            # A document in time has one direction, which is 1.
            time = jnp.ones((1, 1), u.dtype), {"t": (0, 1)}
            return self._evaluate_product(product, u, p, t, forcing, w[None], *time)

        return call

    def _with_pairs(self, name: str) -> Callable[..., Evaluation]:
        product = self._product(name)

        def call(
            u: jax.Array,
            p: jax.Array,
            t: jax.Array,
            forcing: Forcing,
            mu: jax.Array,
            v: jax.Array,
        ) -> Evaluation:
            places = offsets_of(self.model.variables)
            return self._evaluate_product(product, u, p, t, forcing, mu, v, places)

        return call

    def _evaluate_product(
        self,
        product: ProductDocument,
        u: jax.Array,
        p: jax.Array,
        t: jax.Array,
        forcing: Forcing,
        cotangents: jax.Array,
        directions: jax.Array,
        places: Mapping[str, tuple[int, int]],
    ) -> Evaluation:
        """Return a product with these pairs, and zeros in the other ones.

        `places` holds the start and the size of each state in a direction.
        """
        count = cotangents.shape[0]
        if count > len(product.cotangents):
            raise ConfigError(
                f"{product.document.path} takes {len(product.cotangents)} pairs of a cotangent "
                f"and a direction, and a step needs {count}"
            )
        sizes = {"t": 1} | {state.name: state.size for state in self.model.variables}
        product = replace(product, document=self._shifted(product.document, p))
        values = {**self.values, **self._shifts(product.document, p)}
        for names, rows, at in (
            (product.cotangents, cotangents, offsets_of(self.written)),
            (product.directions, directions, places),
        ):
            for number, by_state in enumerate(names):
                for state, name in by_state.items():
                    if number < count and state in at:
                        start, size = at[state]
                        values[name] = rows[number, start : start + size]
                    else:
                        values[name] = jnp.zeros(sizes[state], rows.dtype)
        self._require_values(product.document, values)
        return product(u, p, t, forcing, values)

    @cached_property
    def _entries_of_columns(self) -> tuple["Lattice", ...]:
        """The entries of the whole Jacobian, over the document, `writes` and the model state."""
        assert self.whole_jacobian is not None
        states = {state.name: state for state in self.model.variables}
        rows = offsets_of(self.written)
        found = []
        for number, raw in enumerate(self.structure["bands"], start=1):
            band = read_band(raw, self.model)
            start = derivative_field(self.whole_jacobian, number, field_size(raw, states[band.row]))
            found.append(_points(band, start, rows[band.row][0], states[band.column]))
        return lattices(found)

    def _times_jacobian(
        self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing, w: jax.Array
    ) -> Evaluation:
        """Return Jᵀ w, the sum over the entries of J in the storage that the plan gives it."""
        assert self.whole_jacobian is not None
        document = self._shifted(self.whole_jacobian, p)
        entries, fault = self._evaluate(document, u, p, t, forcing)
        result = jnp.zeros(self.model.size, u.dtype)
        for lattice in self._entries_of_columns:
            result = lattice.add_product(result, entries, w)
        return Evaluation(result, fault)


@dataclass(frozen=True, eq=False)
class PlannedInitialState:
    """The initial state that a plan's `ic` equations give, with the plan's products of it."""

    model: StateLayout
    document: BoundDocument
    """Its derivatives are the initial values."""
    by_parameters: ProductDocument | None
    by_data: ProductDocument | None
    differentiated: frozenset[str]

    def value(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        """Return the model state, with zeros for the states that have no such equation."""
        made = self.document(u, p, t, forcing)
        names = [state.name for state in self.model.variables]
        return Evaluation(self.document.take(made.value, names), made.fault)

    def vjp(
        self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing, w: jax.Array
    ) -> tuple[Evaluation | None, Evaluation | None]:
        """Return the cotangents of the parameters and of the windows of data."""
        places = offsets_of(self.model.variables)

        def product(document: ProductDocument | None) -> Evaluation | None:
            if document is None:
                return None
            (names,) = document.cotangents
            values = {}
            for state, own in names.items():
                start, size = places[state]
                values[own] = w[start : start + size]
            return document(u, p, t, forcing, values)

        return product(self.by_parameters), product(self.by_data)


@dataclass(frozen=True, eq=False)
class DifferentiatedObserveds(PlannedObserveds):
    """The observeds that a `solve` node reads, with the product that the plan has of them."""

    product: ProductDocument
    states: Mapping[str, str]
    """For each observed, the state of the product's source document that holds its value."""

    @classmethod
    def of(
        cls, observeds: PlannedObserveds, product: ProductDocument, states: Mapping[str, str]
    ) -> "DifferentiatedObserveds":
        own = {field.name: getattr(observeds, field.name) for field in fields(observeds)}
        return cls(**own, product=product, states=states)

    def vjp_p(
        self,
        u: jax.Array,
        p: jax.Array,
        t: jax.Array,
        forcing: Forcing,
        w: Mapping[str, jax.Array],
    ) -> Evaluation:
        (names,) = self.product.cotangents
        document = self.product.document
        values = dict(self.values)
        given = {self.states[observed]: x for observed, x in w.items()}
        for state, name in names.items():
            _, size = document.blocks[name]
            values[name] = given[state] if state in given else jnp.zeros(size)
        return self.product(u, p, t, forcing, values)


def _points(band: Band, start: int, row: int, column: StateVariable) -> np.ndarray:
    """Return, for each entry of a band, its place in the document, in `writes` and in the
    model state."""
    return np.stack(
        [start + band.elements, row + band.rows, column.offset + band.columns], axis=1
    ).astype(np.int64)


@dataclass(frozen=True, eq=False)
class Lattice:
    """Entries of a matrix whose places follow from a few numbers.

    Each entry has a place in the values, one in the vector it is multiplied by, and one in the
    result. The entries form runs of `length` in which each place grows by 1, and the first
    entries of the runs are regular too. So a program has as many constants for a grid of any
    size.
    """

    length: int
    steps: tuple[tuple[int, tuple[int, ...]], ...]
    """For each dimension of the runs' first entries: their number, and how much the three
    places grow from one to the next."""
    starts: np.ndarray
    """The three places of the first entry of each part of the lattice, one row for each."""

    def places(self) -> jax.Array:
        """Return the three places of the first entry of each run, one row for each place."""
        places = jnp.asarray(self.starts.T)
        for count, step in self.steps:
            along = jnp.arange(count) * jnp.asarray(step)[:, None]
            places = (places[:, :, None] + along[:, None, :]).reshape(3, -1)
        return places

    def add_product(self, result: jax.Array, values: jax.Array, w: jax.Array) -> jax.Array:
        """Return `result` plus the product of the entries with `w`."""
        entries, rows, columns = self.places()
        if self.length == 1:
            return result.at[columns].add(values[entries] * w[rows])

        def runs(x: jax.Array, first: jax.Array) -> jax.Array:
            return jax.vmap(lambda at: lax.dynamic_slice(x, (at,), (self.length,)))(first)

        return lax.scatter_add(
            result,
            columns[:, None],
            runs(values, entries) * runs(w, rows),
            lax.ScatterDimensionNumbers(
                update_window_dims=(1,),
                inserted_window_dims=(),
                scatter_dims_to_operand_dims=(0,),
            ),
        )


def lattices(bands: Sequence[np.ndarray]) -> tuple[Lattice, ...]:
    """Return the entries of some bands as lattices, one for all parts of the same shape.

    Each band has a row for each entry: its places in the values, in the vector and in the
    result.
    """
    by_shape: dict[tuple[int, tuple[tuple[int, tuple[int, ...]], ...]], list[np.ndarray]] = {}
    for points in bands:
        for length, starts in _runs(points):
            steps: list[tuple[int, tuple[int, ...]]] = []
            while (found := _first_dimension(starts)) is not None:
                steps.append(found)
                starts = starts[:: found[0]]
            by_shape.setdefault((length, tuple(steps)), []).append(starts)
    return tuple(
        Lattice(length, steps, np.concatenate(starts))
        for (length, steps), starts in by_shape.items()
    )


def _runs(points: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """Return the first entries of the runs of a band, by the length of the runs."""
    if len(points) == 0:
        return []
    ends = np.flatnonzero(np.any(np.diff(points, axis=0) != 1, axis=1)) + 1
    first = np.concatenate([[0], ends])
    lengths = np.diff(np.concatenate([first, [len(points)]]))
    # Find the few lengths in order without sorting all runs of an irregular band.
    different: list[int] = []
    remaining = lengths
    while remaining.size:
        if len(different) == _MOST_LENGTHS:
            return [(1, points)]
        length = int(remaining.min())
        different.append(length)
        remaining = remaining[remaining != length]
    return [(length, points[first[lengths == length]]) for length in different]


def _first_dimension(points: np.ndarray) -> tuple[int, tuple[int, ...]] | None:
    """Return the length and the step of the regular parts that points consist of, if they do."""
    if len(points) < 2:
        return None
    differences = np.diff(points, axis=0)
    step = differences[0]
    other = np.flatnonzero(np.any(differences != step, axis=1))
    count = int(other[0]) + 1 if other.size else len(points)
    if count == 1 or len(points) % count:
        return None
    parts = points.reshape(-1, count, points.shape[1])
    if not np.array_equal(parts, parts[:, :1] + np.arange(count)[:, None] * step):
        return None
    return count, tuple(step.tolist())
