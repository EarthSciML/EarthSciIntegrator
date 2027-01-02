"""Blocks of cells whose states are not in the order of the cells, and those with zeros.

These are `block_lu` and `sparse_block_lu` on `cell_block` storage. Tolerances are those of
`solver_checks.agree_with_numpy`; forming a matrix takes at most one operation per element,
compared at 1e-15.
"""

import numpy as np
import pytest

from earthsci_integrator.errors import ConfigError
from earthsci_integrator.kernels.linear import (
    BlockLU,
    ReducedBlockLU,
    Reordered,
    make_solver,
    shifted,
)
from earthsci_integrator.kernels.linear.block_reduction import BlockReduction
from earthsci_integrator.operators.interface import (
    BlockDiagonalLayout,
    CellBlockLayout,
    SparseBlockLayout,
)
from earthsci_integrator.schedule import LinsolveSpec
from solver_checks import (
    agree_with_numpy,
    elements,
    grows_in_proportion,
    operations,
    same_in_lanes_and_loops,
    seconds,
    solutions,
)

BLOCK, SPARSE = LinsolveSpec(kind="block_lu"), LinsolveSpec(kind="sparse_block_lu")
SIZE = 9


def arrow(size):
    """Every unknown couples to the last. Partial pivoting may exchange any row with the last."""
    last = size - 1
    return [(i, i) for i in range(size)] + [
        edge for i in range(last) for edge in ((i, last), (last, i))
    ]


def layout_of(spec, cells, rng, size=SIZE):
    order = rng.permutation(size * cells)
    positions = 5 + np.arange(size * cells)
    blocks = BlockDiagonalLayout(positions[order], cells, size)
    if spec is SPARSE:
        reduction = BlockReduction.from_pattern(size, *np.array(arrow(size)).T)
        blocks = reduction.layout(positions[order])
    return CellBlockLayout(positions, order, blocks)


def store(layout, whole):
    """Store blocks, indexed (row, column, cell), through `places`."""
    size, cells = layout.blocks.block_size, layout.cells
    row, column = np.array(arrow(size)).T
    if isinstance(layout.blocks, BlockDiagonalLayout):
        row, column = np.indices((size, size)).reshape(2, -1)
    matrix = np.zeros(layout.shape)
    for c in range(cells):
        rows, columns = (layout.order[x * cells + c] for x in (row, column))
        matrix.reshape(-1)[layout.places(rows, columns)] = whole[row, column, c]
    return matrix


def by_cell(layout, vector):
    return vector[layout.order].reshape(-1, layout.cells)


def blocks_for(spec, cells, rng, size=SIZE, dominant=True):
    whole = rng.uniform(-1, 1, (size, size, cells))
    if spec is SPARSE:
        zeros = np.ones((size, size), bool)
        zeros[tuple(np.array(arrow(size)).T)] = False
        whole[zeros] = 0.0
    if dominant:
        whole[np.arange(size), np.arange(size)] = 1.0 + np.abs(whole).sum(axis=1)
    return whole


specs = pytest.mark.parametrize("spec", [BLOCK, SPARSE], ids=lambda spec: spec.kind)


@specs
@pytest.mark.parametrize("size", [3, SIZE, 30])
@pytest.mark.parametrize("cells", [1, 40])
def test_solutions_agree_with_a_dense_solve(spec, size, cells, rng):
    layout, whole = layout_of(spec, cells, rng, size), blocks_for(spec, cells, rng, size)
    solver = make_solver(spec, layout)
    assert isinstance(solver, Reordered)
    b = rng.normal(size=size * cells)
    x, y, usable = solutions(solver, store(layout, whole), b)
    assert usable.tolist() == [True] * cells
    agree_with_numpy(whole, *(by_cell(layout, v) for v in (b, x, y)))


@specs
def test_blocks_that_need_exchanges(spec, rng):
    """Random blocks, and one whose first pivot is zero."""
    layout, whole = layout_of(spec, 90, rng), blocks_for(spec, 90, rng, dominant=False)
    whole[0, 0, 3] = 0.0
    b = rng.normal(size=layout.order.size)
    x, y, usable = solutions(make_solver(spec, layout), store(layout, whole), b)
    assert np.all(usable)
    agree_with_numpy(whole, *(by_cell(layout, v) for v in (b, x, y)))


def test_sparse_factors_are_used_only_with_the_pivots_of_partial_pivoting(rng):
    layout, whole = layout_of(SPARSE, 2, rng), np.stack([np.eye(SIZE)] * 2, axis=-1)
    solver = make_solver(SPARSE, layout).solver
    # The last row has a larger entry than the pivot, but too little for the numbers to grow.
    whole[SIZE - 1, solver.reduction.pivots[0].row, 1] = 1.5
    factors, usable = solver.factor(store(layout, whole))
    assert factors.accepted.tolist() == [True, False]
    assert usable.tolist() == [True, True]
    loose = ReducedBlockLU(solver.reduction).factor(store(layout, whole))[0]
    assert loose.accepted.tolist() == [True, True]


@specs
@pytest.mark.parametrize("bad", ["singular", "infinite", "nan"])
def test_a_bad_cell_is_reported_and_changes_no_other(spec, bad, rng):
    layout, whole = layout_of(spec, 4, rng), blocks_for(spec, 4, rng)
    if bad == "singular":
        whole[2, :, 1] = 0.0
    else:
        whole[2, 2, 1] = np.inf if bad == "infinite" else np.nan
    b = rng.normal(size=layout.order.size)
    x, y, usable = solutions(make_solver(spec, layout), store(layout, whole), b)
    assert usable.tolist() == [True, False, True, True]
    agree_with_numpy(whole, *(by_cell(layout, v) for v in (b, x, y)), [0, 2, 3])


@specs
def test_a_nearly_singular_cell(spec, rng):
    layout, whole = layout_of(spec, 1, rng), np.eye(SIZE)[..., None].copy()
    whole[[2, SIZE - 1, SIZE - 1], [SIZE - 1, 2, SIZE - 1], 0] = [1.0, 1.0, 1.0 + 1e-9]
    b = rng.normal(size=layout.order.size)
    x, y, usable = solutions(make_solver(spec, layout), store(layout, whole), b)
    assert np.linalg.cond(whole[..., 0]) > 1e9
    assert usable.tolist() == [True]
    agree_with_numpy(whole, *(by_cell(layout, v) for v in (b, x, y)))


@specs
def test_the_matrix_of_a_method(spec, rng):
    """With states that no operator's rate advances, which have a zero in place of sigma."""
    layout, jacobian = layout_of(spec, 6, rng), 0.1 * blocks_for(spec, 6, rng)
    algebraic = np.zeros(layout.order.size, bool)
    algebraic[layout.order[[0, 2 * 6 + 5]]] = True
    matrix = np.asarray(shifted(layout, store(layout, jacobian), 2.5, algebraic))
    mass = np.where(algebraic[layout.order], 0.0, 1.0).reshape(SIZE, 6)
    whole = 2.5 * np.eye(SIZE)[..., None] * mass - jacobian
    np.testing.assert_allclose(matrix, store(layout, whole), rtol=1e-15)
    b = rng.normal(size=layout.order.size)
    x, y, usable = solutions(make_solver(spec, layout), matrix, b)
    assert np.all(usable)
    agree_with_numpy(whole, *(by_cell(layout, v) for v in (b, x, y)))


@specs
def test_lanes_and_loops(spec, rng):
    layout = layout_of(spec, 3, rng)
    whole = [blocks_for(spec, 3, rng) for _ in range(3)]
    # Scaled to unit rows, so that repeated solves stay of size one.
    matrices = np.stack([store(layout, w / np.abs(w).max(axis=1, keepdims=True)) for w in whole])
    b = rng.normal(size=(3, layout.order.size))
    same_in_lanes_and_loops(make_solver(spec, layout), matrices, b)


def test_blocks_without_enough_zeros_are_eliminated_whole(rng):
    blocks = BlockDiagonalLayout(np.arange(12), 4, 3)
    assert make_solver(SPARSE, blocks) == BlockLU()


def test_an_entry_between_cells_is_refused():
    layout = CellBlockLayout(
        np.arange(6), np.array([0, 2, 4, 1, 3, 5]), BlockDiagonalLayout(np.arange(6), 3, 2)
    )
    assert layout.places(np.array([1]), np.array([0])).tolist() == [2 * 3]
    with pytest.raises(ConfigError, match="couples blocks 1 and 0"):
        layout.places(np.array([2]), np.array([0]))


def test_an_entry_that_sparse_blocks_do_not_have_is_refused():
    layout = SparseBlockLayout(np.arange(6), 3, np.array([1, 0, 0]), np.array([1, 1, 0]))
    assert layout.places(np.array([0, 5]), np.array([3, 5])).tolist() == [3, 2]
    with pytest.raises(ConfigError, match="not among"):
        layout.places(np.array([3]), np.array([0]))


# Cost


@specs
def test_the_program_does_not_grow_with_the_cells(spec, rng):
    def count(cells):
        layout = layout_of(spec, cells, rng)
        return operations(make_solver(spec, layout), layout.shape, layout.order.size)

    assert count(100) == count(1000)


@specs
def test_the_work_grows_as_the_cells_do(spec, rng):
    def count(cells):
        layout = layout_of(spec, cells, rng)
        return elements(make_solver(spec, layout), layout.shape, layout.order.size)

    assert grows_in_proportion(count, 100)


@specs
@pytest.mark.solver_timing
def test_the_time_grows_as_the_cells_do(spec, rng):
    def time_of(cells):
        layout = layout_of(spec, cells, rng)
        whole = np.broadcast_to(np.eye(SIZE)[..., None], (SIZE, SIZE, cells))
        return seconds(make_solver(spec, layout), store_all(layout, whole), np.ones(SIZE * cells))

    # 16 times the cells. A cost that grew with their square would take 256 times as long.
    # The factor 3 is for a busy machine.
    small, middle, large = (time_of(cells) for cells in (1000, 4000, 16000))
    assert middle < 3 * 4 * small
    assert large < 3 * 16 * small


def store_all(layout, whole):
    if isinstance(layout.blocks, SparseBlockLayout):
        return whole[layout.blocks.rows, layout.blocks.columns]
    return whole
