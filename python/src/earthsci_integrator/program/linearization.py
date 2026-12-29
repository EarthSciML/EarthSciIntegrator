"""The matrices of a leaf with a linearly implicit or an implicit method.

Each operator returns its Jacobian over its own states in its own storage. The leaf's
matrix is over the leaf's states, in the storage that the leaf's `linsolve` factors, and
every operator's Jacobian is added into it.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np

from ..errors import ConfigError, UnsupportedError
from ..kernels.explicit import first_failed
from ..kernels.linear import (
    BlockLU,
    LinearSolver,
    independent_blocks,
    make_solver,
    reduce_blocks,
    require_supported_solver,
)
from ..kernels.linear.krylov import GMRES, LEAF_ITERATIONS, LEAF_RESTART, LeafGMRES
from ..kernels.linearized import Linearized, SolveCorrection
from ..numerics import call_operator
from ..operators.interface import (
    BlockDiagonalLayout,
    CellBlockLayout,
    ColumnLayout,
    Couplings,
    DecoupledLayout,
    DenseLayout,
    Evaluation,
    Forcing,
    HoldingOperator,
    MatrixLayout,
    Operator,
    SparseBlockLayout,
    no_document_fault,
    places_among,
)
from ..schedule import CoupledNode, LinsolveSpec, PrecisionRoles, SolveNode, StepOptions
from .bindings import as_index
from .context import BuildContext
from .forcing import ForcingEpochs
from .storage import (
    by_entries,
    elimination_order,
    entries_among,
    in_cells,
    in_columns,
    sparse_blocks,
    state_places,
    stored_entries,
    unique_indices,
    with_decoupled,
)


def _only_factors_differ(node: StepOptions, precision: Mapping[str, PrecisionRoles]) -> bool:
    """Return whether the leaf and its operators use f64 for all but the leaf's factors.

    A parsed configuration names every leaf. One made by hand that names only an operator or the
    default is refused, because nothing resolves it.
    """
    others = ("default", *getattr(node, "evaluated", node.operators))
    own = precision.get(node.id, PrecisionRoles())
    given = (precision.get(name, PrecisionRoles()) for name in others)
    return all(roles == PrecisionRoles() for roles in (replace(own, factors="f64"), *given))


def _factors(node: StepOptions, precision: Mapping[str, PrecisionRoles]) -> str:
    return precision.get(node.id, PrecisionRoles()).factors


UNSUPPORTED_PRECISIONS: tuple[
    tuple[str, Callable[[StepOptions, Mapping[str, PrecisionRoles]], bool]], ...
] = (
    (
        "a precision other than f64",
        lambda node, precision: not _only_factors_differ(node, precision),
    ),
    ("factors in f16", lambda node, precision: _factors(node, precision) == "f16"),
    (
        "factors in f32 of a coupled node",
        lambda node, precision: (
            _factors(node, precision) == "f32" and isinstance(node, CoupledNode)
        ),
    ),
    ("factors in bf16", lambda node, precision: _factors(node, precision) == "bf16"),
    (
        "factors in f32 of a method without a matrix",
        lambda node, precision: _factors(node, precision) == "f32" and node.linsolve is None,
    ),
    (
        "factors in f32 of linsolve {0.linsolve.kind!r}",
        lambda node, precision: (
            _factors(node, precision) == "f32"
            and node.linsolve is not None
            and node.linsolve.kind != "block_lu"
        ),
    ),
    (
        "refine above 0 of linsolve 'block_lu' with factors in f64",
        lambda node, precision: (
            _factors(node, precision) == "f64"
            and node.linsolve is not None
            and node.linsolve.kind == "block_lu"
            and bool(node.linsolve.refine)
        ),
    ),
)
"""The precisions that a leaf cannot have, each with whether a leaf asks for it in the
`precision` of its run (spec/plan.md §7.5)."""


class _Entry(NamedTuple):
    """An operator whose Jacobian enters the leaf's matrix, and how."""

    operator: Operator
    add: Callable[[jax.Array, jax.Array], jax.Array]
    """Returns the leaf's matrix, its first argument, with the operator's added."""


@dataclass(frozen=True, eq=False)
class Linearization:
    """How a leaf forms its Jacobian and its time derivative, and solves with them."""

    layout: MatrixLayout
    """The storage of the leaf's matrices, over all the states the leaf advances."""
    solver: LinearSolver | GMRES
    """`GMRES` only for a `solve` node."""
    entries: tuple[_Entry, ...]
    algebraic: np.ndarray | None = None
    """bool: which of the leaf's states are algebraic unknowns, if any are."""
    low_precision: bool = False
    """Whether the factors are in a lower precision than the matrix."""
    correct: SolveCorrection | None = None
    """`Linearized.correct`."""

    def jacobian(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        """Return the sum of the operators' Jacobians at the model state `u`."""
        matrix, fault = jnp.zeros(self.layout.shape, u.dtype), no_document_fault()
        for operator, add in self.entries:
            evaluation = call_operator(operator.jac, u, p, t, forcing)
            matrix = add(matrix, evaluation.value)
            fault = first_failed(fault, evaluation.fault)
        return Evaluation(matrix, fault)

    def time_derivative(
        self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing
    ) -> Evaluation:
        """Return the sum of the time derivatives of the operators that depend on time."""
        positions = self.layout.positions
        value, fault = jnp.zeros(positions.size, u.dtype), no_document_fault()
        for operator, _ in self.entries:
            if operator.depends_on_t:
                evaluation = call_operator(operator.ft, u, p, t, forcing)
                part = as_index(np.searchsorted(positions, operator.writes))
                value = value.at[part].add(evaluation.value)
                fault = first_failed(fault, evaluation.fault)
        return Evaluation(value, fault)

    def of(self, operator: Operator) -> "Linearization":
        """Return the same for another form of the one operator, with the same layout."""
        ((before, add),) = self.entries
        if before.layout is self.layout:
            operator = _stored_as(operator, self.layout)
        return replace(self, entries=(_Entry(operator, add),))

    def given(self, values: Mapping[str, Mapping[str, jax.Array]]) -> "Linearization":
        """Return the same for operators that are given the values of observeds, by operator."""
        if not values:
            return self
        return replace(
            self,
            entries=tuple(
                entry._replace(operator=cast(HoldingOperator, operator).given(own))
                if (own := values.get((operator := entry.operator).name))
                else entry
                for entry in self.entries
            ),
        )

    def at_step(
        self,
        place: Callable[[jax.Array], jax.Array],
        p: jax.Array,
        forcing: ForcingEpochs,
        given: Mapping[str, Mapping[str, jax.Array]] = {},
    ) -> Linearized:
        """Return what a step's kernel takes, as functions of the leaf's states.

        `place` returns the model state with the leaf's states in it, and `given` holds the
        observeds that the operators are given during the step.
        """
        own = self.given(given)
        depends_on_t = any(operator.depends_on_t for operator, _ in self.entries)
        return Linearized(
            jac=lambda u, t: own.jacobian(place(u), p, *forcing.at(t)),
            ft=(lambda u, t: own.time_derivative(place(u), p, *forcing.at(t)))
            if depends_on_t
            else None,
            layout=self.layout,
            solver=cast(LinearSolver, self.solver),
            algebraic=self.algebraic,
            correct=self.correct,
        )


def automatic_linsolve(operators: Sequence[Operator]) -> LinsolveSpec:
    """Return the linear solver of a leaf that names none (spec/run-config.md §4.2).

    It is `block_lu` when the operators' Jacobians are block-diagonal over the same cells,
    and `dense_lu` otherwise.
    """
    dense = LinsolveSpec(kind="dense_lu", automatic=True)
    if not operators:
        return dense
    positions = unique_indices(np.concatenate([operator.writes for operator in operators]))
    try:
        layout = _block_layout(positions, operators, "")
        for operator in operators:
            _index(operator, layout, "")
    except ConfigError:
        return dense
    return LinsolveSpec(kind="block_lu", pivot=True, refine=0, automatic=True)


def build_linearization(
    node: StepOptions,
    context: BuildContext,
    positions: np.ndarray,
    operators: Sequence[str] | None = None,
) -> Linearization:
    """Return the linearization of a leaf that advances the states at `positions`.

    `operators` names those whose Jacobian the method forms, by default all of the leaf's.

    The leaf's `linsolve` decides the storage. `dense_lu` factors one matrix over all the
    states, whatever the operators' storage. `block_lu`, `sparse_block_lu` and
    `static_block_lu` factor one block per cell, which needs every operator to be
    block-diagonal over the same cells, with whole rows of cells in the leaf's order. The first
    two also take operators of a plan that join only the elements inside a cell of the same
    axes. `banded` factors one matrix per column of a grid, which needs operators of a plan
    that join only the elements of a column. What does not fit raises `ConfigError`. `gmres`
    stores the entries that may be nonzero, for one matrix over all the states or, at prescribed
    steps, for each cell of a leaf whose cells could step alone.

    For a theta method with one operator, a solver that nobody named gives way to one for the
    independent blocks of the operator's nonzero entries, when these are known.
    """
    if node.linsolve is None:
        raise ConfigError(f"schedule node {node.id!r}: alg {node.alg!r} needs a linsolve")
    if node.jacobian != "symbolic":
        raise UnsupportedError(f"jacobian {node.jacobian!r}", node.id)
    require_supported_solver(node.linsolve, node.id)
    names = node.operators if operators is None else operators
    chosen = [context.problem.operators[name] for name in names]
    for operator in chosen:
        if operator.layout.structure not in ("dense", "block_diagonal", "sparse_block"):
            raise UnsupportedError(f"a Jacobian in {operator.layout.structure!r} storage", node.id)
    # The states that only a frozen operator advances have no entries in their rows.
    advanced = [context.problem.operators[name].writes for name in node.operators]
    coupled = unique_indices(np.concatenate(advanced)) if advanced else positions
    if coupled.size == positions.size:
        coupled = positions
    factors: Any = _factors(node, context.config.precision)
    if (
        node.linsolve.automatic
        and factors == "f64"
        and node.alg == "Theta"
        and len(chosen) == 1
        and coupled is positions
    ):
        independent = _by_independent_blocks(chosen[0], positions, node.id)
        if independent is not None:
            return independent
    # Factors in single precision are those of blocks alone.
    linsolve = _of_one_cell(node.linsolve, chosen) if factors == "f64" else node.linsolve
    kind = linsolve.kind
    if kind in ("dense_lu", "gmres"):
        coupled = positions
    layout, elimination = _leaf_layout(node, kind, context, coupled, chosen)
    if coupled is not positions:
        layout = with_decoupled(cast(Any, layout), positions, chosen)
    low_precision, options = factors != "f64", context.options
    return Linearization(
        layout=layout,
        solver=make_solver(linsolve, layout, node.id, elimination, factors),
        entries=tuple(_entry(operator, layout, node.id) for operator in chosen),
        algebraic=context.algebraic_rows(node),
        low_precision=low_precision,
        correct=options.correct_solves if low_precision or kind == "gmres" else None,
    )


def _cells_alone(node: StepOptions, context: BuildContext, positions: np.ndarray) -> int:
    """Return the number of systems that `gmres` solves on a leaf (spec/methods.md §4.5).

    It is the number of cells where the leaf's steps are prescribed and it could step its cells
    alone (spec/partitioning.md §2.1), whatever its `dt_scope`, and otherwise 1.
    """
    if node.is_adaptive or "leaf" in node.bind_dt.values():
        return 1
    states = [x for x in context.problem.layout.variables if x.offset in positions]
    shapes = {state.shape for state in states}
    if len(shapes) != 1 or sum(state.size for state in states) != positions.size:
        return 1
    cells = states[0].size

    def pointwise(operator: Operator) -> bool:
        couplings: Couplings | None = getattr(operator, "couplings", None)
        if couplings is not None:
            return couplings.locality == "pointwise" and couplings.cell_axes == ()
        own = operator.layout
        return isinstance(own, BlockDiagonalLayout | SparseBlockLayout) and own.cells == cells

    alone = all(pointwise(context.problem.operators[name]) for name in node.operators)
    return cells if alone else 1


def initialization_derivative(
    node: SolveNode, context: BuildContext, operators: Sequence[Operator]
) -> Linearization:
    """Use the initialization's storage for gradient checks and the transposed solve."""
    spec = node.method.linsolve
    assert spec is not None
    formed = build_solve_linearization(node, spec, context, operators)
    if isinstance(formed.solver, GMRES):
        # The sparse system is one block. LeafGMRES supplies the stage solver interface.
        assert isinstance(formed.layout, SparseBlockLayout)
        # Bound the Krylov workspace even when the grid spans many unknowns.
        solver = replace(
            formed.solver,
            restart=LEAF_RESTART if spec.restart is None else spec.restart,
            maxiter=LEAF_ITERATIONS if spec.maxiter is None else spec.maxiter,
        )
        return replace(
            formed,
            solver=LeafGMRES(formed.layout, (solver,)),
            correct=context.options.correct_solves,
        )
    return formed


def build_solve_linearization(
    node: SolveNode, linsolve: LinsolveSpec, context: BuildContext, operators: Sequence[Operator]
) -> Linearization:
    """Return the linearization of a `solve` node over the unknowns of its `operators`.

    The storage follows from `linsolve` as it does for a leaf. `gmres` stores the entries of
    one matrix over all the unknowns that may be nonzero.
    """
    assert linsolve.kind in SOLVE_LINSOLVES
    layout: MatrixLayout
    positions = context.positions(node)
    if linsolve.kind == "gmres":
        layout = by_entries(positions, operators)
        entries = tuple(_entry(operator, layout, node.id) for operator in operators)
        return Linearization(layout, GMRES.of(linsolve, layout), entries)
    linsolve = _of_one_cell(linsolve, operators)
    layout, _ = _leaf_layout(node, linsolve.kind, context, positions, operators)
    solver = make_solver(linsolve, layout, node.id)
    entries = tuple(_entry(operator, layout, node.id) for operator in operators)
    return Linearization(layout, solver, entries)


BLOCK_SOLVERS = ("block_lu", "sparse_block_lu")
SOLVE_LINSOLVES = ("dense_lu", *BLOCK_SOLVERS, "gmres")
"""The kinds of `linsolve` that a `solve` node can have."""


def _of_one_cell(linsolve: LinsolveSpec, operators: Sequence[Operator]) -> LinsolveSpec:
    """Return `dense_lu` in place of a solver by blocks if all the states are of one cell."""
    whole = all(
        isinstance(operator.layout, DenseLayout)
        and (couplings := getattr(operator, "couplings", None)) is not None
        and couplings.cell_axes == ()
        for operator in operators
    )
    if linsolve.kind in BLOCK_SOLVERS and operators and whole:
        return LinsolveSpec(kind="dense_lu")
    return linsolve


def _leaf_layout(
    node: StepOptions | SolveNode,
    kind: str,
    context: BuildContext,
    positions: np.ndarray,
    chosen: Sequence[Operator],
) -> tuple[MatrixLayout, list[int] | None]:
    """Return the storage that a linear solver of this kind factors, over the states at
    `positions`, and the order of `static_block_lu`'s elimination."""
    if kind == "banded":
        every = [context.problem.operators[name] for name in node.operators]
        return in_columns(context.problem.layout, positions, every, chosen, node.id), None
    if kind == "gmres":
        assert isinstance(node, StepOptions)  # a solve node has one system
        return by_entries(positions, chosen, _cells_alone(node, context, positions)), None
    if kind not in ("block_lu", "sparse_block_lu", "static_block_lu"):
        return DenseLayout(positions), None
    blocks: BlockDiagonalLayout | CellBlockLayout
    try:
        blocks = _block_layout(positions, chosen, node.id, kind)
        for operator in chosen:
            _index(operator, blocks, node.id)
    except ConfigError:
        if kind == "static_block_lu" or not any(hasattr(each, "couplings") for each in chosen):
            raise
        blocks = in_cells(context.problem.layout, positions, chosen, node.id, kind)
    if kind == "block_lu":
        return blocks, None
    if kind == "sparse_block_lu":
        return sparse_blocks(blocks, chosen), None
    assert isinstance(blocks, BlockDiagonalLayout)
    order = elimination_order(context.problem.layout, positions, blocks, chosen, node.id)
    return sparse_blocks(blocks, chosen, order), order


def _stored_as(operator: Any, layout: MatrixLayout) -> Operator:
    """Return the operator with its Jacobian in the leaf's storage, if it can store it so."""
    if hasattr(operator, "stored_as") and not isinstance(layout, DenseLayout | BlockDiagonalLayout):
        operator = operator.stored_as(layout)
    return operator


def _entry(operator: Operator, layout: MatrixLayout, node: str) -> _Entry:
    """Return how the Jacobian of an operator is added into a leaf's matrix."""
    operator = _stored_as(operator, layout)
    if operator.layout is layout:
        return _Entry(operator, _adding_at(None))
    if isinstance(layout, DenseLayout | BlockDiagonalLayout):
        return _Entry(operator, _adding_at(_index(operator, layout, node)))
    assert isinstance(layout, ColumnLayout | CellBlockLayout | SparseBlockLayout | DecoupledLayout)
    rows, columns, advanced = entries_among(operator, layout.positions)
    if isinstance(layout, DecoupledLayout):
        # A square operator block includes zero rows for states it only reads.
        active = layout.inner_index[rows] >= 0
        rows, columns, advanced = rows[active], columns[active], advanced[active]
    read, places = stored_entries(operator.layout)[2][advanced], layout.places(rows, columns)

    def add(matrix: jax.Array, value: jax.Array) -> jax.Array:
        return matrix.ravel().at[places].add(value.ravel()[read]).reshape(matrix.shape)

    return _Entry(operator, add)


def _by_independent_blocks(
    operator: Operator, positions: np.ndarray, node: str
) -> Linearization | None:
    """Return the linearization over the independent blocks of one operator's entries.

    The entries that may be nonzero divide the leaf's states into blocks that do not depend
    on each other (spec/operator-interface.md §8.3). Each is solved by a sparse elimination
    if that saves enough, and by `block_lu` if not. Returns `None` when the entries are not
    known, or join all the states.
    """
    own = operator.layout
    read: Any  # where the operator's array holds each entry of each cell
    if isinstance(own, SparseBlockLayout) and positions.size % own.cells == 0:
        cells, size = own.cells, positions.size // own.cells
        try:
            rows, columns = _index(operator, BlockDiagonalLayout(positions, cells, size), node)
        except ConfigError:
            return None
        inside = (rows < size) & (columns < size)
        read, rows, columns = np.flatnonzero(inside), rows[inside], columns[inside]
    elif isinstance(own, DenseLayout) and own.pattern is not None:
        rows, columns = (places_among(own.positions, positions)[x] for x in own.pattern)
        inside = (rows < positions.size) & (columns < positions.size)
        rows, columns = rows[inside], columns[inside]
        cells = independent_blocks(positions.size, rows, columns)
        diagonal = np.arange(positions.size // cells)
        entries = np.stack([rows // cells, columns // cells], axis=1)
        entries = np.unique(np.concatenate([entries, np.stack([diagonal] * 2, axis=1)]), axis=0)
        rows, columns = entries.T
        at = np.searchsorted(own.positions, positions).reshape(-1, cells)
        read = at[rows], at[columns]
    else:
        return None

    # The blocks of an operator that divides its states itself may divide further.
    parts = independent_blocks(positions.size // cells, rows, columns)
    if cells * parts == 1:
        return None
    rows, columns, part = rows // parts, columns // parts, rows % parts
    layout: MatrixLayout
    solver: LinearSolver
    reduced = reduce_blocks(positions, cells * parts, rows, columns)
    if reduced is not None:
        layout, solver = reduced
        entry = {place: i for i, place in enumerate(zip(layout.rows, layout.columns, strict=True))}
        place: Any = (np.array([entry[x] for x in zip(rows, columns, strict=True)]), part)
    else:
        layout = BlockDiagonalLayout(positions, cells * parts, positions.size // (cells * parts))
        solver, place = BlockLU(), (rows, columns, part)

    def add(matrix: jax.Array, value: jax.Array) -> jax.Array:
        by_part = matrix.reshape(*matrix.shape[:-1], parts, cells)
        return by_part.at[place].add(value[read]).reshape(matrix.shape)

    return Linearization(layout, solver, (_Entry(operator, add),))


def _block_layout(
    positions: np.ndarray, operators: Sequence[Operator], node: str, kind: str = "block_lu"
) -> BlockDiagonalLayout:
    """Return the storage of one block per cell over `positions`."""
    cells = {
        operator.layout.cells
        if isinstance(operator.layout, BlockDiagonalLayout | SparseBlockLayout)
        else None
        for operator in operators
    }
    if len(cells) == 1 and (count := cells.pop()) is not None and positions.size % count == 0:
        return BlockDiagonalLayout(positions, cells=count, block_size=positions.size // count)
    raise _no_blocks(node, kind)


def _no_blocks(node: str, kind: str = "block_lu") -> ConfigError:
    return ConfigError(
        f"schedule node {node!r}: linsolve {kind!r} needs operators whose Jacobians are "
        "block-diagonal over the same cells; 'dense_lu' takes any"
    )


def _adding_at(index: Any) -> Callable[[jax.Array, jax.Array], jax.Array]:
    if index is None:
        return lambda matrix, value: matrix + value
    # States the leaf does not advance have no row or column in its matrix.
    return lambda matrix, value: matrix.at[index].add(value, mode="drop")


def _index(operator: Operator, layout: DenseLayout | BlockDiagonalLayout, node: str) -> Any:
    """Return where an operator's array goes in a leaf's matrix, as an index of the matrix.

    It is `None` when the two have the same storage and the same states. An operator's
    states that the leaf does not advance get a place past the end.
    """
    own = operator.layout
    if own.structure == layout.structure and np.array_equal(own.positions, layout.positions):
        return None
    rows = state_places(own.positions, layout.positions)
    if isinstance(own, BlockDiagonalLayout | SparseBlockLayout):
        rows = rows.reshape(own.block_size, own.cells)
        if isinstance(layout, BlockDiagonalLayout):
            # Each row of the operator's blocks is one row of the leaf's, or none of it is.
            row, cell = np.divmod(rows[:, 0], layout.cells)
            expected = row[:, None] * layout.cells + np.arange(layout.cells)
            outside = np.all(rows == layout.positions.size, axis=1)
            if not np.all(outside | ((cell == 0) & np.all(rows == expected, axis=1))):
                raise _no_blocks(node)
            rows = row
        if isinstance(own, SparseBlockLayout):
            return rows[own.rows], rows[own.columns]
    return rows[:, None], rows[None, :]
