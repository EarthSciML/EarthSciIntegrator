"""What a leaf or a map node calls (spec/operator-interface.md).

An operator is a static object. A program closes over it and never takes it as an
argument, and every call is a pure function of its arguments that JAX can trace. Where
the specification's calls add to an output in place, these return the contribution, and
the caller adds the contributions in the operators' declared order, starting from +0.0.

Every call takes the whole model state `u` in canonical order, the parameter vector `p`,
the time `t` in seconds and the forcing buffers.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from math import prod
from typing import Any, Literal, NamedTuple, Protocol

import jax
import jax.numpy as jnp
import numpy as np

from ..errors import ConfigError

type Forcing = tuple[jax.Array, ...]
"""One binary64 buffer per data-fed parameter and then one per kept observed, both in the
problem's order. Empty without either."""


class DocumentFault(NamedTuple):
    """The first check of a document that failed in a call, if any."""

    document: jax.Array
    """int32: the document's number in `Problem.documents`."""
    check: jax.Array
    """int32: the number of the check in the document, or -1 when every check passed."""
    element: jax.Array
    """int64: the element at which it failed, in row-major order."""
    details: jax.Array
    """int64[4]: the subscripts the check reports."""


def no_document_fault() -> DocumentFault:
    """Return the record of a call in which no check failed."""
    return DocumentFault(
        document=jnp.int32(-1),
        check=jnp.int32(-1),
        element=jnp.int64(-1),
        details=jnp.zeros(4, jnp.int64),
    )


class Evaluation(NamedTuple):
    """The result of a call: its value, and whether the document's checks passed."""

    value: jax.Array
    fault: DocumentFault


def ok(value: jax.Array) -> Evaluation:
    """Return `value` as the result of a call that has no checks."""
    return Evaluation(value, no_document_fault())


class MapEvaluation(NamedTuple):
    """The result of applying a map operator."""

    value: jax.Array
    """The new value of each state in `writes`."""
    parameters: jax.Array
    """The new value of each parameter in `param_writes`."""
    mask: jax.Array
    """uint8[n]: the discrete decisions the map took, for the tape. Often empty."""
    fault: DocumentFault


class MatrixLayout(Protocol):
    """How an operator's Jacobian is stored (spec/operator-interface.md §4).

    The rows and the columns both stand for the states of `positions`, in that order.
    """

    @property
    def structure(
        self,
    ) -> Literal["dense", "block_diagonal", "sparse_block", "cell_block", "column", "decoupled"]:
        """The structure's name in the specification. `sparse_block` is this runtime's own
        name for block-diagonal storage without the entries that are always zero."""

    @property
    def positions(self) -> np.ndarray:
        """int64[N]: canonical positions of the states, ascending. They include `writes`."""

    @property
    def shape(self) -> tuple[int, ...]:
        """The shape of the array that `jac` returns."""


@dataclass(frozen=True, eq=False)
class DenseLayout:
    """No structure: entry (row, column) of an array of N by N."""

    positions: np.ndarray
    pattern: tuple[np.ndarray, np.ndarray] | None = None
    """The rows and the columns of the entries that may be nonzero off the diagonal, if they
    are known. A solver may then eliminate only those."""
    structure: Literal["dense"] = field(default="dense", init=False)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.positions.size, self.positions.size)


def _divided(
    rows: np.ndarray, columns: np.ndarray, cells: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the row, the column and the cell of entries between unknowns `i * cells + c`."""
    (row, cell), (column, other) = np.divmod(rows, cells), np.divmod(columns, cells)
    if np.any(cell != other):
        at = np.flatnonzero(cell != other)[0]
        raise ConfigError(
            f"an entry of the Jacobian couples blocks {cell[at]} and {other[at]} of its "
            f"{cells} independent blocks"
        )
    return row, column, cell


@dataclass(frozen=True, eq=False)
class BlockDiagonalLayout:
    """One block of `block_size` by `block_size` for each of `cells` cells.

    State `i` of cell `c` is entry `i * cells + c` of `positions`. The array is indexed
    (row, column, cell), so it holds the specification's order when it is flattened.
    """

    positions: np.ndarray
    cells: int
    block_size: int
    structure: Literal["block_diagonal"] = field(default="block_diagonal", init=False)

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.block_size, self.block_size, self.cells)

    def places(self, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """Return where the array, when flattened, holds the entries between these states.

        A state is given by its place in `positions`. Raises `ConfigError` for an entry
        between two cells.
        """
        row, column, cell = _divided(rows, columns, self.cells)
        return (row * self.block_size + column) * self.cells + cell


@dataclass(frozen=True, eq=False)
class SparseBlockLayout:
    """The blocks of a `BlockDiagonalLayout` without the entries that are always zero.

    The array is indexed (entry, cell). Every cell has the same entries, and each only once.
    """

    positions: np.ndarray
    cells: int
    rows: np.ndarray
    columns: np.ndarray
    """The place of each entry in the block."""
    structure: Literal["sparse_block"] = field(default="sparse_block", init=False)

    @property
    def block_size(self) -> int:
        return self.positions.size // self.cells

    @property
    def shape(self) -> tuple[int, int]:
        return (self.rows.size, self.cells)

    def places(self, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """Return where the array, when flattened, holds the entries between these states.

        A state is given by its place in `positions`. Raises `ConfigError` for an entry
        between two cells, or one that the array does not have.
        """
        row, column, cell = _divided(rows, columns, self.cells)
        stored = self.rows * self.block_size + self.columns
        by_entry = np.argsort(stored)
        found = places_among(row * self.block_size + column, stored[by_entry])
        if np.any(found == stored.size):
            raise ConfigError("an entry of the Jacobian is not among those of its blocks")
        place: np.ndarray = by_entry[found] * self.cells + cell
        return place


@dataclass(frozen=True, eq=False)
class CellBlockLayout:
    """The blocks of cells that hold the leaf's states in any order (spec/operator-interface.md
    §4, `cell_block`).

    Unknown `i * cells + c` of `blocks` is state `order[i * cells + c]` of `positions`.
    """

    positions: np.ndarray
    order: np.ndarray
    blocks: BlockDiagonalLayout | SparseBlockLayout
    structure: Literal["cell_block"] = field(default="cell_block", init=False)

    @property
    def cells(self) -> int:
        return self.blocks.cells

    @property
    def shape(self) -> tuple[int, ...]:
        return self.blocks.shape

    @cached_property
    def _unknown(self) -> np.ndarray:
        return np.argsort(self.order)

    def places(self, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """Return where the array, when flattened, holds the entries between these states.

        A state is given by its place in `positions`. Raises `ConfigError` for an entry
        between two cells.
        """
        return self.blocks.places(self._unknown[rows], self._unknown[columns])


@dataclass(frozen=True, eq=False)
class ColumnLayout:
    """One banded matrix with a dense border for each of `columns` columns of a grid
    (spec/operator-interface.md §4, `column`).

    Unknown `i * columns + c` is state `order[i * columns + c]` of `positions`, for column c.
    The first `size` unknowns i of a column are those of its band, and the other `border` are
    those of its border. The array is indexed (entry, column). The band comes first, row by
    row, each row from `lower` places before the diagonal to `upper` after it, whether or not
    the matrix has them. Then come the border's entries, each part row by row: those in the
    rows of the band, those in the columns of the band, and those in neither.
    """

    positions: np.ndarray
    order: np.ndarray
    columns: int
    size: int
    border: int
    lower: int
    upper: int
    structure: Literal["column"] = field(default="column", init=False)

    @property
    def shape(self) -> tuple[int, int]:
        size, border = self.size, self.border
        entries = size * (self.lower + self.upper + 1) + border * (2 * size + border)
        return entries, self.columns

    @cached_property
    def _unknown(self) -> np.ndarray:
        return np.argsort(self.order)

    @property
    def diagonal(self) -> np.ndarray:
        """The place among a column's entries of each unknown's own."""
        every = np.arange(self.size + self.border)
        return self._entry(every, every)

    def _entry(self, row: np.ndarray, column: np.ndarray) -> np.ndarray:
        """Return the place among a column's entries of those between its unknowns."""
        size, border, width = self.size, self.border, self.lower + self.upper + 1
        in_band = (row < size) & (column < size)
        place = column - row + self.lower
        if np.any(in_band & ((place < 0) | (place >= width))):
            raise ConfigError("an entry of the Jacobian lies outside the band of its column")
        ends = np.cumsum([size * width, size * border, border * size])
        entry: np.ndarray = np.select(
            [in_band, row < size, column < size],
            [
                row * width + place,
                ends[0] + row * border + column - size,
                ends[1] + (row - size) * size + column,
            ],
            ends[2] + (row - size) * border + column - size,
        )
        return entry

    def places(self, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """Return where the array, when flattened, holds the entries between these states.

        A state is given by its place in `positions`. Raises `ConfigError` for an entry
        between two columns, or outside the band of its own.
        """
        row, column, cell = _divided(self._unknown[rows], self._unknown[columns], self.columns)
        return self._entry(row, column) * self.columns + cell


def places_among(states: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Return the place of each of `states` in `positions`, which ascends, one past the last if
    it is not there."""
    found = np.minimum(np.searchsorted(positions, states), positions.size - 1)
    return np.where(positions[found] == states, found, positions.size)


@dataclass(frozen=True, eq=False)
class DecoupledLayout:
    """The storage of a leaf that advances some states by its frozen operators alone.

    The rows of these states have no entries, but other rows can have some in their columns
    (spec/operator-interface.md §4, decoupled DOFs). The array is flat. It holds the matrix of
    the other states as `inner` stores it, then the diagonal of the decoupled states, and then
    the couplings.
    """

    positions: np.ndarray
    coupled: np.ndarray
    """int64: the place in `positions` of each state of `inner`, ascending."""
    inner: BlockDiagonalLayout | SparseBlockLayout | CellBlockLayout | ColumnLayout
    rows: np.ndarray
    columns: np.ndarray
    """int64: the places in `positions` of the row and the column of each coupling, each only
    once, in the order of the row and then of the column."""
    structure: Literal["decoupled"] = field(default="decoupled", init=False)

    @cached_property
    def decoupled(self) -> np.ndarray:
        return np.flatnonzero(self.inner_index < 0)

    @cached_property
    def inner_index(self) -> np.ndarray:
        """The position in the inner matrix, or -1 for a frozen-only state."""
        index = np.full(self.positions.size, -1, dtype=np.int64)
        index[self.coupled] = np.arange(self.coupled.size)
        return index

    @cached_property
    def _coupling_index(self) -> dict[int, int]:
        start = self.shape[0] - self.rows.size
        keys = self.rows * self.positions.size + self.columns
        return {int(key): place for place, key in enumerate(keys, start)}

    @property
    def shape(self) -> tuple[int]:
        return (prod(self.inner.shape) + self.decoupled.size + self.rows.size,)

    def parts(self, matrix: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Return the matrix of `inner`, the diagonal and the couplings."""
        start = prod(self.inner.shape)
        end = start + self.decoupled.size
        return matrix[:start].reshape(self.inner.shape), matrix[start:end], matrix[end:]

    def places(self, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """Return where the array holds the entries between these states.

        A state is given by its place in `positions`. Raises `ConfigError` for an entry in the
        row of a decoupled state, and for one that `inner` has no place for.
        """
        row, column = self.inner_index[rows], self.inner_index[columns]
        if np.any(row < 0):
            raise ConfigError("an entry of the Jacobian is in the row of a decoupled state")
        between = column < 0
        result = np.empty_like(row)
        result[~between] = self.inner.places(row[~between], column[~between])
        if np.any(between):
            keys = rows[between] * self.positions.size + columns[between]
            result[between] = np.fromiter(map(self._coupling_index.__getitem__, keys), np.int64)
        return result


type LeafLayout = SparseBlockLayout | CellBlockLayout | ColumnLayout | DecoupledLayout
"""A storage of a leaf's matrix that has no place for some entries."""


@dataclass(frozen=True, kw_only=True)
class Couplings:
    """What a plan says about the elements that an operator's Jacobian joins (spec/plan.md
    §5.2 and §5.4). It decides which storage a leaf can have."""

    locality: Literal["pointwise", "column", "stencil", "global"]
    vertical: tuple[str, ...] = ()
    """For a column operator, the index sets along a column: its axis and the face sets of it."""
    other: tuple[str, ...] = ()
    """The index sets whose elements a column holds together, beside the vertical ones."""
    cell_axes: tuple[str, ...] | None = None
    """The index sets that number the cells it does not join. Empty when these are all of its
    states' index sets, and `None` when the plan has no blocks for it."""
    elimination: tuple[str, ...] = ()
    """The states of a block in the order of the plan's elimination, if a cell has one
    element of each."""


class Operator(Protocol):
    """A term operator: an additive part of the right-hand side."""

    @property
    def name(self) -> str: ...

    @property
    def writes(self) -> np.ndarray:
        """int64: canonical positions of the states it advances, ascending."""

    @property
    def reads(self) -> np.ndarray | None:
        """Canonical positions of the states it depends on, or `None` for unknown."""

    @property
    def depends_on_t(self) -> bool: ...

    @property
    def linear_in_u(self) -> bool:
        """Whether its Jacobian is independent of the state."""

    @property
    def layout(self) -> MatrixLayout: ...

    def rhs(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        """Return the tendency of each state in `writes`."""

    def jac(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        """Return the Jacobian in the storage that `layout` describes."""

    def ft(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        """Return the partial time derivative of the tendency of each state in `writes`."""


class StructuredOperator(Operator, Protocol):
    """An operator that knows which elements its Jacobian joins, and can store it as a leaf's."""

    @property
    def couplings(self) -> Couplings: ...

    @property
    def entries(self) -> tuple[np.ndarray, np.ndarray]:
        """The canonical positions of the row and the column of each entry of its Jacobian
        that may be nonzero. An entry may repeat."""

    def stored_as(self, layout: LeafLayout) -> Operator:
        """Return the operator whose `jac` returns the leaf's array. It leaves out entries of
        states that are not in the layout."""


@dataclass(frozen=True, eq=False)
class Surfaces:
    """The switching surfaces of an operator (spec/methods.md §16).

    On each a switching function is 0, the difference of what a comparison compares.
    """

    slots: np.ndarray
    """int64: the number of each among those of the whole problem, ascending."""
    zero_side: np.ndarray
    """int8: the side its comparison takes where its function is 0: -1 or 1, as where the
    function is negative or positive."""
    state_free: np.ndarray
    """bool: whether its function depends on the time and the parameters alone."""
    buffers: frozenset[int] | None = None
    """The numbers of the forcing buffers that the functions read. `None` stands for all."""
    independent_cells: bool = False
    """Each state-dependent site and block of writes follows the same independent cell order."""
    sites_per_cell: int = 1
    """Number of state-dependent site blocks when cells are independent."""


class SwitchingOperator(Operator, Protocol):
    """An operator whose right-hand side is discontinuous across surfaces.

    Its calls also take the parameters followed by a shift for each surface of the problem. A
    shift of infinity holds the comparison on the side where its function is negative, and one of
    minus infinity on the other, at every state. Without shifts it evaluates what is written.
    """

    @property
    def surfaces(self) -> Surfaces | None:
        """Its surfaces, or `None` if it has none that a leaf can locate."""

    def switching(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        """Return the switching function of each of its surfaces."""


class Samples(NamedTuple):
    """The values of some observeds, by name."""

    values: Mapping[str, jax.Array]
    fault: DocumentFault


class FrozenSamples(NamedTuple):
    """The observeds that the method, a bound or a scale of a `solve` node reads."""

    values: Mapping[str, jax.Array]
    """Each a vector of its elements, the first subscript changing fastest."""
    residual: jax.Array | None
    """The operator's residual, where the document that computes the observeds gives it too."""
    fault: DocumentFault


class SolveObserveds(Protocol):
    """The observeds that a `solve` node reads of an algebraic operator."""

    @property
    def sizes(self) -> Mapping[str, int]:
        """The number of elements of each."""

    @property
    def frozen(self) -> "HoldingOperator | None":
        """The residual with the observeds that a `picard` method freezes held at values that
        it is given, or `None` where no method freezes any. Only its Jacobian is used."""

    def given(self, values: Mapping[str, jax.Array]) -> "SolveObserveds":
        """Return the same with these values of `AlgebraicEquations.invariant`."""

    def sample(
        self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing
    ) -> FrozenSamples: ...


type Bound = float | str | None
"""A bound of an unknown: a number, the name of a parameter or an observed, or `None` for no
bound. An array has one value for each element."""


class ArrayAtGroup(Protocol):
    """An array parameter of which one group of a `subcycle` node reads its own elements."""

    @property
    def size(self) -> int:
        """The number of these."""

    def __call__(self, forcing: Forcing) -> jax.Array:
        """Return them, column-major."""


@dataclass(frozen=True, eq=False)
class AlgebraicEquations:
    """What a `solve` node needs of an algebraic operator besides its residual.

    The operator itself is one of `Problem.operators`. Its `writes` are its unknowns, its
    `rhs` is the residual paired with each of them (spec/methods.md §15.1), and its `jac` is
    the derivative of these by the unknowns.
    """

    bounds: Mapping[str, tuple[Bound, Bound]] = field(default_factory=dict)
    """The lower and the upper bound of each unknown that has one."""
    arrays: Mapping[str, np.ndarray | ArrayAtGroup] = field(default_factory=dict)
    """The elements of the array parameters that a bound or a scale names, column-major."""
    observeds: SolveObserveds | None = None
    is_local_to: Callable[[tuple[str, ...]], bool] | None = None
    """Whether the residual in each cell of these index sets reads no other cell's unknowns.
    `None` for an operator whose own storage says so."""
    invariant: Callable[[jax.Array, jax.Array, jax.Array, Forcing], Samples] | None = None
    """The observeds that read no unknown. A solve evaluates them once, at its start, and gives
    them to the operator, which is then a `HoldingOperator`, and to `observeds`."""

    @property
    def evaluated(self) -> tuple[Any, ...]:
        """What a solve evaluates besides the residual and its Jacobian."""
        return tuple(each for each in (self.observeds, self.invariant) if each is not None)


class AdjointObserveds(SolveObserveds, Protocol):
    """Those that are bounds of unknowns, for an adjoint (spec/adjoint.md §4.6)."""

    def vjp_p(
        self,
        u: jax.Array,
        p: jax.Array,
        t: jax.Array,
        forcing: Forcing,
        w: Mapping[str, jax.Array],
    ) -> Evaluation:
        """Return the gradient with respect to the parameters of the sum of the products of some
        observeds with the vectors `w`. None of these observeds depends on the state."""


class HoldingOperator(Operator, Protocol):
    """An operator that can be given the values of observeds it reads.

    To the operator they are then constants, so its Jacobian has no part from them. Its `reads`
    and `layout` leave out what it reads only through the observeds it is given.
    """

    def given(self, values: Mapping[str, jax.Array]) -> Operator:
        """Return the operator that reads these values in place of the observeds."""


class SamplingOperator(HoldingOperator, Protocol):
    """An operator that evaluates the observeds it can be given.

    A leaf evaluates those it holds once at the start of each step: the ones of the leaf's
    `freeze`, and the ones that the operator lists in an optional attribute `held`. A
    `split_explicit` node evaluates them at other states or times than the rest of the
    operator (spec/operator-interface.md §8.6).
    """

    @property
    def observeds(self) -> tuple[str, ...]:
        """The names of the observeds it can be given."""

    def sample(
        self, names: tuple[str, ...], u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing
    ) -> Samples:
        """Return the values of the named observeds at a state."""

    def given(self, values: Mapping[str, jax.Array]) -> "SamplingOperator":
        """Return the operator that reads these values, as does its `sample`."""


@dataclass(frozen=True)
class DataWindow:
    """The elements of a data-fed parameter by which operators have derivatives.

    The derivatives by the others are zero. The derivatives by several windows are one vector,
    one window after another, each column-major.
    """

    name: str
    buffer: int
    """The position of the parameter's buffer among those of the problem."""
    declared: tuple[int, ...]
    """The shape of the parameter, whose first axis is that of the records when it has two."""
    offset: tuple[int, ...]
    """The place of the window's first element, counted from 0 along each axis."""
    shape: tuple[int, ...]
    axes: tuple[str, ...] = ()
    """The index sets of the declared shape."""

    @property
    def size(self) -> int:
        return prod(self.shape)

    def whole(self, values: np.ndarray) -> np.ndarray:
        """Return an array of the parameter's shape with the window's elements in it."""
        result = np.zeros(self.declared)
        places = (slice(o, o + n) for o, n in zip(self.offset, self.shape, strict=True))
        result[tuple(places)] = values.reshape(self.shape, order="F")
        return result


class InitialState(Protocol):
    """The initial state as the model's `ic` equations give it (spec/adjoint.md §6.2)."""

    @property
    def differentiated(self) -> frozenset[str]:
        """The parameters, fields and data-fed parameters that `vjp` covers."""

    def value(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        """Return the model state, with zeros for the states that have no such equation."""

    def vjp(
        self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing, w: jax.Array
    ) -> tuple[Evaluation | None, Evaluation | None]:
        """Return the transposed derivatives of the state times `w`: those by the parameters of
        the run, and those by `Problem.windows`. `None` stands for zeros."""


class AdjointOperator(Operator, Protocol):
    """An operator with the products of its derivatives that a discrete adjoint needs.

    `w` and each row of `mu` hold one f64 element for each state in `writes`. A result with
    respect to the state, and each row of `v`, cover the whole model state, and a result with
    respect to the parameters covers all of them. J is the derivative of `rhs` with respect to
    the state. An explicit method's adjoint needs `vjp_u` and `vjp_p` only.

    The products with respect to data are only for an operator that reads data by which a run is
    differentiated, and their results cover `Problem.windows`. An operator with an attribute
    `buffers` reads those of the problem's buffers alone.
    """

    def vjp_u(
        self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing, w: jax.Array
    ) -> Evaluation:
        """Return Jᵀ w."""

    def vjp_p(
        self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing, w: jax.Array
    ) -> Evaluation:
        """Return the transposed derivative of `rhs` with respect to the parameters, times w."""

    def hess_u(
        self,
        u: jax.Array,
        p: jax.Array,
        t: jax.Array,
        forcing: Forcing,
        mu: jax.Array,
        v: jax.Array,
    ) -> Evaluation:
        """Return the gradient with respect to the state of the sum over i of mu[i]ᵀ J v[i]."""

    def hess_p(
        self,
        u: jax.Array,
        p: jax.Array,
        t: jax.Array,
        forcing: Forcing,
        mu: jax.Array,
        v: jax.Array,
    ) -> Evaluation:
        """Return the gradient of the same sum with respect to the parameters."""

    def ft_vjp_u(
        self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing, w: jax.Array
    ) -> Evaluation:
        """Return the gradient with respect to the state of wᵀ `ft`."""

    def ft_vjp_p(
        self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing, w: jax.Array
    ) -> Evaluation:
        """Return the gradient of the same product with respect to the parameters."""

    def vjp_forcing(
        self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing, w: jax.Array
    ) -> Evaluation:
        """Return the transposed derivative of `rhs` with respect to data, times w."""

    def hess_forcing(
        self,
        u: jax.Array,
        p: jax.Array,
        t: jax.Array,
        forcing: Forcing,
        mu: jax.Array,
        v: jax.Array,
    ) -> Evaluation:
        """Return the gradient of the sum that `hess_u` differentiates with respect to data."""

    def ft_vjp_forcing(
        self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing, w: jax.Array
    ) -> Evaluation:
        """Return the gradient of wᵀ `ft` with respect to data."""


class StepLimitValue(Protocol):
    """A step limit whose value depends on the state (spec/run-config.md §3.4)."""

    def value(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        """Return the largest admissible step in seconds, an array of one element."""


class ReadingLimit(StepLimitValue, Protocol):
    """A step limit that reads observeds which a `sequence` node hands on to it."""

    def given(self, values: Mapping[str, jax.Array]) -> "ReadingLimit":
        """Return the limit that reads these values of the observeds, column-major."""


class SwitchingValues(Protocol):
    """What a `subcycle` node that locates regime switches compares (spec/plan.md §6.10)."""

    def __call__(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Samples:
        """Return a value for each of the node's `SubcycleTolerance.switching_entries`.

        A regime has as many elements, in the same order, as the operators that hold it read.
        """


class MapOperator(Protocol):
    """A map operator: new values for states and parameters."""

    @property
    def name(self) -> str: ...

    @property
    def writes(self) -> np.ndarray:
        """int64: canonical positions of the states it sets, ascending."""

    @property
    def param_writes(self) -> np.ndarray:
        """int64: positions in the parameter vector of the parameters it sets."""

    def apply(
        self, u: jax.Array, p: jax.Array, t: jax.Array, dt: jax.Array, forcing: Forcing
    ) -> MapEvaluation:
        """Return the new values, all computed from the state before the map.

        `dt` is the length of the map node's interval.
        """


class ReadingMap(MapOperator, Protocol):
    """A map operator that reads observeds which a `sequence` node hands on to it."""

    def given(self, values: Mapping[str, jax.Array]) -> "ReadingMap":
        """Return the map that reads these values of the observeds, column-major."""


@dataclass(frozen=True, eq=False)
class HandedObserveds:
    """Observeds that a `sequence` node evaluates once for several children (spec/plan.md §6.14).

    They are evaluated at the entry of child `first`, and the maps that children `first` to
    `last` apply read them. If step limits read them too, that is the child before which a
    `subcycle` node around the sequence evaluates its limits.
    """

    node: str
    """The id of the `sequence` node."""
    first: int
    last: int
    sizes: Mapping[str, int]
    """The observeds and the elements of each."""
    sample: Callable[[jax.Array, jax.Array, jax.Array, Forcing], Samples]
    """Evaluates all of them from the state, the parameters, the time and the forcing."""
    readers: Mapping[str, Mapping[str, str]]
    """For each map that reads some, from the names it has for them to the names here."""
    limit_readers: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    """The same for each step limit."""


@dataclass(frozen=True, eq=False)
class KeptObserveds:
    """Observeds that depend on the parameters alone (spec/operator-interface.md §8.7).

    A run evaluates them once, from its parameters, and passes the values to its program.
    """

    sizes: Mapping[str, int]
    """The observeds, in the order of their buffers, and the elements of each."""
    evaluate: Callable[[jax.Array], tuple[Forcing, DocumentFault]]
    """The compiled program that computes the buffers, column-major, from the parameters."""


class MapProducts(NamedTuple):
    """The transposed derivatives of a map, times a cotangent of the values it sets."""

    u: jax.Array
    """With respect to the model state before the map."""
    p: jax.Array
    """With respect to the parameters before the map."""
    fault: DocumentFault


class AdjointMapOperator(MapOperator, Protocol):
    """A map operator with the products of its derivatives, its decisions held fixed.

    `mask` holds the decisions that `apply` took. The products are those of the states the map
    sets. No derivative of the parameters it sets is defined.
    """

    def apply_frozen(
        self,
        u: jax.Array,
        p: jax.Array,
        t: jax.Array,
        dt: jax.Array,
        forcing: Forcing,
        mask: jax.Array,
    ) -> MapEvaluation:
        """Return what `apply` does with the decisions of `mask` in place of its own."""

    def map_vjp(
        self,
        u: jax.Array,
        p: jax.Array,
        t: jax.Array,
        dt: jax.Array,
        forcing: Forcing,
        mask: jax.Array,
        w: jax.Array,
    ) -> MapProducts:
        """Return the products with `w`, one f64 element for each state in `writes`."""

    def map_jvp(
        self,
        u: jax.Array,
        p: jax.Array,
        t: jax.Array,
        dt: jax.Array,
        forcing: Forcing,
        mask: jax.Array,
        v_u: jax.Array,
        v_p: jax.Array,
    ) -> Evaluation:
        """Return the change of each state in `writes` for changes of the state and of the
        parameters before the map."""
