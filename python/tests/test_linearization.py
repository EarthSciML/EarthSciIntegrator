"""A leaf's Jacobian and time derivative, summed over its operators, and its matrices.

The expected sums are plain loops over the elements. Adding a few numbers rounds each sum
a few times, so sums are compared at a relative tolerance of 1e-14 of their terms, which
are all of size 1.
"""

from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator.errors import ConfigError, UnsupportedError
from earthsci_integrator.kernels.linear import BlockLU, DenseLU, ReducedBlockLU
from earthsci_integrator.operators.interface import (
    BlockDiagonalLayout,
    DenseLayout,
    Evaluation,
    SparseBlockLayout,
    no_document_fault,
)
from earthsci_integrator.problem import Problem, StateLayout
from earthsci_integrator.program.forcing import ForcingEpochs
from earthsci_integrator.program.linearization import automatic_linsolve, build_linearization
from earthsci_integrator.schedule import FrozenOperator, LinsolveSpec
from exact_operators import cell_problem
from hand_built import context_of, failing, leaf
from plain_linear import rounding

ATOL = 1e-14
DENSE, BLOCK = LinsolveSpec(kind="dense_lu"), LinsolveSpec(kind="block_lu")
STATES = 12


NO_DATA = ForcingEpochs(())


@dataclass(eq=False)
class Stored:
    """An operator with a constant Jacobian and time derivative, both multiplied by `t`."""

    name: str
    layout: DenseLayout | BlockDiagonalLayout | SparseBlockLayout
    matrix: np.ndarray
    slope: np.ndarray
    writes: np.ndarray
    depends_on_t: bool = True
    reads = None
    linear_in_u = True
    fails_at: float = np.inf

    def jac(self, u, p, t, forcing):
        return Evaluation(t * self.matrix, self._fault(t))

    def ft(self, u, p, t, forcing):
        return Evaluation(t * self.slope, self._fault(t))

    def _fault(self, t):
        return failing(t >= self.fails_at)

    def add_to(self, whole):
        """Add the Jacobian to a matrix over the whole state, one element at a time."""
        positions = self.layout.positions
        if isinstance(self.layout, DenseLayout):
            for i, row in enumerate(positions):
                for j, column in enumerate(positions):
                    whole[row, column] += self.matrix[i, j]
            return
        cells = self.layout.cells
        if isinstance(self.layout, SparseBlockLayout):
            for values, i, j in zip(
                self.matrix, self.layout.rows, self.layout.columns, strict=True
            ):
                for c in range(cells):
                    whole[positions[i * cells + c], positions[j * cells + c]] += values[c]
            return
        for c in range(cells):
            for i in range(self.layout.block_size):
                for j in range(self.layout.block_size):
                    row, column = positions[i * cells + c], positions[j * cells + c]
                    whole[row, column] += self.matrix[i, j, c]


def dense(name, positions, rng, writes=None, **options):
    positions = np.asarray(positions)
    writes = positions if writes is None else np.asarray(writes)
    layout = DenseLayout(positions)
    matrix = rng.uniform(-1, 1, layout.shape)
    return Stored(name, layout, matrix, rng.uniform(-1, 1, writes.size), writes, **options)


def blocks(name, positions, cells, rng, writes=None, **options):
    positions = np.asarray(positions)
    writes = positions if writes is None else np.asarray(writes)
    layout = BlockDiagonalLayout(positions, cells=cells, block_size=positions.size // cells)
    matrix = rng.uniform(-1, 1, layout.shape)
    return Stored(name, layout, matrix, rng.uniform(-1, 1, writes.size), writes, **options)


def sparse_blocks(name, positions, cells, entries, rng, **options):
    """Return an operator that stores these entries of each cell's block only."""
    rows, columns = np.array(entries).T
    layout = SparseBlockLayout(np.asarray(positions), cells, rows, columns)
    matrix = rng.uniform(-1, 1, layout.shape)
    writes = options.pop("writes", layout.positions)
    writes = np.asarray(writes)
    return Stored(name, layout, matrix, rng.uniform(-1, 1, writes.size), writes, **options)


def linearize(operators, linsolve, **options):
    """Return the linearization of a leaf over `operators`, and the states it advances."""
    problem = Problem(
        name="stored",
        layout=StateLayout.of({"x": (STATES,)}),
        u0=np.zeros(STATES),
        param_names=(),
        p=np.zeros(0),
        tspan=(0.0, 1.0),
        operators={operator.name: operator for operator in operators},
    )
    options = {"alg": "Rodas4", **options}
    frozen = {entry.operator for entry in options.get("frozen", ())}
    active = [name for name in problem.operators if name not in frozen]
    node = leaf("only", *active, linsolve=linsolve, **options)
    positions = np.unique(np.concatenate([operator.writes for operator in operators]))
    return build_linearization(node, context_of(problem, node), positions), positions


def evaluate(function, t=1.0):
    return jax.jit(lambda t: function(jnp.zeros(STATES), jnp.zeros(0), t, ()))(t)


def expected_jacobian(operators, positions):
    whole = np.zeros((STATES, STATES))
    for operator in operators:
        operator.add_to(whole)
    return whole[np.ix_(positions, positions)]


def as_dense(layout, matrix):
    """Return a matrix in a leaf's storage as one over the leaf's states."""
    if isinstance(layout, DenseLayout):
        return np.asarray(matrix)
    whole, cells = np.zeros((layout.positions.size,) * 2), layout.cells
    for c in range(cells):
        rows = np.arange(layout.block_size) * cells + c
        whole[np.ix_(rows, rows)] = matrix[..., c]
    return whole


def one_dense(rng):
    return [dense("a", range(STATES), rng)]


def dense_apart(rng):
    return [dense("a", [0, 3, 7], rng), dense("b", [1, 3, 4, 7, 11], rng)]


def dense_and_blocks(rng):
    return [dense("a", [0, 1, 2, 3], rng), blocks("b", range(2, 10), 4, rng)]


def blocks_of_other_cells(rng):
    return [blocks("a", range(12), 4, rng), blocks("b", range(12), 3, rng)]


def not_all_advanced(rng):
    """Both read states that the leaf does not advance."""
    return [
        dense("a", [0, 2, 5, 11], rng, writes=[2, 5]),
        blocks("b", range(4, 12), 4, rng, writes=range(4, 8)),
    ]


def same_blocks(rng):
    return [blocks("a", range(12), 4, rng), blocks("b", range(12), 4, rng)]


def blocks_of_some_species(rng):
    """Three species in four cells: the operators couple 0 with 2, 1 with 2, and 1 alone."""
    return [
        blocks("a", [*range(0, 4), *range(8, 12)], 4, rng),
        blocks("b", range(4, 12), 4, rng),
        blocks("c", range(4, 8), 4, rng),
    ]


def blocks_not_all_advanced(rng):
    return [
        blocks("a", range(12), 4, rng, writes=range(4, 12)),
        blocks("b", range(4, 8), 4, rng),
    ]


def sparse_and_whole_blocks(rng):
    return [
        sparse_blocks("a", range(12), 4, [(0, 0), (0, 2), (2, 1)], rng),
        blocks("b", range(4, 12), 4, rng),
    ]


def sparse_blocks_not_all_advanced(rng):
    entries = [(0, 0), (1, 0), (1, 2), (2, 1)]
    return [sparse_blocks("a", range(12), 4, entries, rng, writes=range(4, 12))]


IN_BLOCKS = [
    same_blocks,
    blocks_of_some_species,
    blocks_not_all_advanced,
    sparse_and_whole_blocks,
    sparse_blocks_not_all_advanced,
]
IN_ONE_MATRIX = [
    one_dense,
    dense_apart,
    dense_and_blocks,
    blocks_of_other_cells,
    not_all_advanced,
    *IN_BLOCKS,
]


@pytest.mark.parametrize(
    ("make", "linsolve"),
    [*((make, DENSE) for make in IN_ONE_MATRIX), *((make, BLOCK) for make in IN_BLOCKS)],
    ids=lambda value: value.kind if isinstance(value, LinsolveSpec) else value.__name__,
)
def test_the_sums_and_the_solutions(make, linsolve, rng):
    operators = make(rng)
    linearization, positions = linearize(operators, linsolve)
    np.testing.assert_array_equal(linearization.layout.positions, positions)
    expected = expected_jacobian(operators, positions)

    jacobian = evaluate(linearization.jacobian)
    assert jacobian.value.shape == linearization.layout.shape
    assert jacobian.fault.check == -1
    np.testing.assert_allclose(
        as_dense(linearization.layout, jacobian.value), expected, rtol=0, atol=ATOL
    )

    slope = np.zeros(STATES)
    for operator in operators:
        slope[operator.writes] += operator.slope
    np.testing.assert_allclose(
        evaluate(linearization.time_derivative).value, slope[positions], rtol=0, atol=ATOL
    )

    # The solution is wrong by the rounding of the solver, relative to its largest element.
    linear, b = (
        linearization.at_step(lambda u: u, jnp.zeros(0), NO_DATA),
        rng.normal(size=slope.size),
    )
    factors, usable = linear.factor(jacobian.value, 20.0)
    assert np.all(usable)
    matrix = 20.0 * np.eye(positions.size) - expected
    x = np.linalg.solve(matrix, b[positions])
    np.testing.assert_allclose(
        linear.solve(factors, b[positions]), x, rtol=0, atol=rounding(matrix) * np.max(np.abs(x))
    )


@pytest.mark.parametrize(
    "make",
    [
        one_dense,
        dense_and_blocks,
        blocks_of_other_cells,
        lambda rng: [blocks("a", range(8), 4, rng), blocks("b", range(2, 10), 4, rng)],
        lambda rng: [
            blocks("a", range(12), 4, rng, writes=range(8)),
            blocks("b", range(4, 12), 4, rng, writes=range(4, 10)),
        ],
    ],
    ids=["dense", "mixed", "other cells", "cells shifted", "some cells of a species"],
)
def test_blocks_that_do_not_fit_are_refused(make, rng):
    with pytest.raises(ConfigError, match=r"'only'.*block_lu"):
        linearize(make(rng), BLOCK)


def test_a_solver_that_nobody_named_follows_the_storage(rng):
    for make in IN_ONE_MATRIX:
        expected = "block_lu" if make in IN_BLOCKS else "dense_lu"
        assert automatic_linsolve(make(rng)).kind == expected
        assert automatic_linsolve(make(rng)).automatic
    assert automatic_linsolve(()).kind == "dense_lu"


# Independent blocks

NAMED, NOT_NAMED = LinsolveSpec(kind="dense_lu"), LinsolveSpec(kind="dense_lu", automatic=True)
TRIDIAGONAL = [(i, j) for i in range(4) for j in (i - 1, i, i + 1) if 0 <= j < 4]
SHORTER = [(i, j) for i, j in TRIDIAGONAL if max(i, j) < 3]


def known_zeros(positions, entries, rng, **options):
    """Return an operator with a whole matrix whose entries are nonzero only at `entries`."""
    operator = dense("a", positions, rng, **options)
    rows, columns = np.array(entries).T
    keep = np.eye(operator.layout.positions.size, dtype=bool)
    keep[rows, columns] = True
    operator.matrix = np.where(keep, operator.matrix, 0.0)
    operator.layout = DenseLayout(operator.layout.positions, pattern=(rows, columns))
    return operator


def interleaved(cells, entries):
    return [(i * cells + c, j * cells + c) for i, j in entries for c in range(cells)]


@pytest.mark.parametrize(
    ("make", "solver", "cells"),
    [
        (lambda rng: known_zeros(range(12), interleaved(3, TRIDIAGONAL), rng), ReducedBlockLU, 3),
        # Two columns that differ in their entries, of which the first lacks the last.
        (
            lambda rng: known_zeros(range(8), interleaved(2, TRIDIAGONAL)[:-1], rng),
            ReducedBlockLU,
            2,
        ),
        # It also reads four states that the leaf does not advance.
        (
            lambda rng: known_zeros(
                range(12), [*interleaved(2, TRIDIAGONAL), (0, 9)], rng, writes=range(8)
            ),
            ReducedBlockLU,
            2,
        ),
        (lambda rng: known_zeros(range(12), [(0, 0)], rng), BlockLU, 12),
        (lambda rng: known_zeros(range(12), interleaved(6, [(0, 1), (1, 0)]), rng), BlockLU, 6),
        (lambda rng: sparse_blocks("a", range(12), 3, TRIDIAGONAL, rng), ReducedBlockLU, 3),
        # Each cell holds two chains that do not touch.
        (
            lambda rng: sparse_blocks("a", range(12), 2, interleaved(2, SHORTER), rng),
            ReducedBlockLU,
            4,
        ),
        (lambda rng: sparse_blocks("a", range(12), 3, [(0, 2), (2, 0), (1, 3)], rng), BlockLU, 6),
        (
            lambda rng: sparse_blocks(
                "a", range(12), 2, [*TRIDIAGONAL, (0, 5)], rng, writes=range(8)
            ),
            ReducedBlockLU,
            2,
        ),
    ],
)
def test_independent_blocks_are_solved_apart(make, solver, cells, rng):
    operator = make(rng)
    linearization, positions = linearize([operator], NOT_NAMED, alg="Theta")
    assert isinstance(linearization.solver, solver)
    assert linearization.layout.cells == cells
    named, _ = linearize([operator], NAMED, alg="Theta")
    assert isinstance(named.solver, DenseLU)
    b, found = rng.normal(size=positions.size), []
    for each in (linearization, named):
        linear = each.at_step(lambda u: u, jnp.zeros(0), NO_DATA)
        factors, usable = linear.factor(evaluate(each.jacobian).value, 20.0)
        assert np.all(usable)
        found.append(linear.solve(factors, b))
    matrix = 20.0 * np.eye(positions.size) - expected_jacobian([operator], positions)
    np.testing.assert_allclose(*found, rtol=0, atol=rounding(matrix) * np.max(np.abs(found[1])))


@pytest.mark.parametrize(
    ("make", "options"),
    [
        (lambda rng: known_zeros(range(12), [(0, 1), (1, 2)], rng), {"alg": "Theta"}),
        (lambda rng: dense("a", range(12), rng), {"alg": "Theta"}),
        (lambda rng: known_zeros(range(12), interleaved(3, TRIDIAGONAL), rng), {}),
    ],
    ids=["joined", "entries not known", "another method"],
)
def test_one_matrix_stays_whole(make, options, rng):
    linearization, _ = linearize([make(rng)], NOT_NAMED, **options)
    assert isinstance(linearization.solver, DenseLU)


def test_what_is_not_supported(rng):
    operators = one_dense(rng)
    with pytest.raises(UnsupportedError, match=r"bicgstab.*'only'"):
        linearize(operators, LinsolveSpec(kind="bicgstab"))
    with pytest.raises(ConfigError, match=r"'only'.*banded.*nothing says what .*'a' joins"):
        linearize(operators, LinsolveSpec(kind="banded"))
    with pytest.raises(UnsupportedError, match=r"jacobian 'fd'.*'only'"):
        linearize(operators, DENSE, jacobian="fd")
    with pytest.raises(ConfigError, match=r"'only'.*linsolve"):
        linearize(operators, None)
    other = dense("b", range(3), rng)
    other.layout = type("Column", (), {"structure": "column", "positions": np.arange(3)})()
    with pytest.raises(UnsupportedError, match=r"'column' storage.*'only'"):
        linearize([*operators, other], DENSE)


def test_only_operators_that_depend_on_time_are_asked_for_its_derivative(rng):
    moving, still = dense("a", [0, 1], rng), dense("b", [1, 2], rng, depends_on_t=False)
    still.ft = None  # calling it would raise
    linearization, _ = linearize([moving, still], DENSE)
    np.testing.assert_allclose(
        evaluate(linearization.time_derivative).value, [*moving.slope, 0.0], rtol=0, atol=ATOL
    )
    alone, _ = linearize([still], DENSE)
    assert alone.at_step(lambda u: u, jnp.zeros(0), NO_DATA).ft is None


def test_some_of_the_operators(rng):
    """The matrix is over all the leaf's states, whichever operators enter it."""
    operators = dense_apart(rng)
    _, positions = linearize(operators, DENSE)
    problem = replace(cell_problem(), operators={o.name: o for o in operators})
    node = leaf("only", "a", "b", alg="Rodas4", linsolve=DENSE)
    linearization = build_linearization(node, context_of(problem, node), positions, ["b"])
    np.testing.assert_allclose(
        evaluate(linearization.jacobian).value,
        expected_jacobian(operators[1:], positions),
        rtol=0,
        atol=ATOL,
    )


def test_the_first_failed_check_is_carried(rng):
    operators = dense_apart(rng)
    operators[1].fails_at = 2.0
    linearization, _ = linearize(operators, DENSE)
    for function in (linearization.jacobian, linearization.time_derivative):
        assert evaluate(function, 1.0).fault.check == no_document_fault().check
        assert evaluate(function, 3.0).fault.check == 4


def test_program_size_does_not_depend_on_the_number_of_cells(rng):
    def lines(cells):
        problem = cell_problem(cells)
        node = leaf("only", "reaction", alg="Rodas4", linsolve=BLOCK)
        linearization = build_linearization(
            node, context_of(problem, node), problem.operators["reaction"].writes
        )

        def solved(u, p):
            linear = linearization.at_step(lambda u: u, p, NO_DATA)
            factors, _ = linear.factor(linear.jac(u, jnp.float64(0.0)).value, jnp.float64(3.0))
            return linear.solve(factors, u)

        return jax.jit(solved).lower(problem.u0, problem.p).as_text().count("\n")

    assert lines(3) == lines(300)


def test_square_block_keeps_the_frozen_column_and_drops_its_zero_row(rng):
    x = blocks("x", range(4), 2, rng, writes=[0, 1])
    x.matrix[:] = [[[1.0, 1.0], [3.0, 3.0]], [[0.0, 0.0], [0.0, 0.0]]]
    y = blocks("y", [2, 3], 2, rng)
    linear, _ = linearize([x, y], BLOCK, frozen=(FrozenOperator("y"),))
    matrix = evaluate(linear.jacobian).value
    np.testing.assert_array_equal(matrix, [1, 1, 0, 0, 3, 3])
