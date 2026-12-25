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
from typing import Literal, NamedTuple, Protocol

import jax
import jax.numpy as jnp
import numpy as np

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
    ) -> Literal["dense", "block_diagonal", "sparse_block", "cell_block", "column"]:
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


class Samples(NamedTuple):
    """The values of some observeds, by name."""

    values: Mapping[str, jax.Array]
    fault: DocumentFault


class SamplingOperator(Operator, Protocol):
    """An operator that can be given the values of observeds it reads.

    A `split_explicit` node evaluates these at other states or times than the rest of the
    operator (spec/operator-interface.md §8.6). To the operator they are then constants, so
    its Jacobian has no part from them. Its `reads` and `layout` leave out what it reads
    only through the observeds it is given.
    """

    @property
    def observeds(self) -> tuple[str, ...]:
        """The names of the observeds it can be given."""

    def sample(
        self, names: tuple[str, ...], u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing
    ) -> Samples:
        """Return the values of the named observeds at a state."""

    def given(self, values: Mapping[str, jax.Array]) -> "SamplingOperator":
        """Return the operator that reads these values in place of the observeds. Its
        `sample` reads them too."""


class AdjointOperator(Operator, Protocol):
    """An operator with the products of its derivatives that a discrete adjoint needs.

    `w` and each row of `mu` hold one f64 element for each state in `writes`. A result with
    respect to the state, and each row of `v`, cover the whole model state, and a result with
    respect to the parameters covers all of them. J is the derivative of `rhs` with respect to
    the state. An explicit method's adjoint needs `vjp_u` and `vjp_p` only.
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
    `last` apply read them.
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
