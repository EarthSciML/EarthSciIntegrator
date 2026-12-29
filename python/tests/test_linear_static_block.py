"""Blocks eliminated in a given order without exchanges, `static_block_lu`.

Solutions are compared as `solver_checks.agree_with_numpy` says. That holds without exchanges
where the diagonal dominates, so these matrices are of that kind unless a test says otherwise.
"""

import numpy as np
import pytest

from earthsci_integrator.errors import ConfigError
from earthsci_integrator.kernels.linear import StaticBlockLU, make_solver, shifted
from earthsci_integrator.kernels.linear.block_reduction import BlockReduction
from earthsci_integrator.operators.interface import BlockDiagonalLayout, SparseBlockLayout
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

STATIC = LinsolveSpec(kind="static_block_lu")


def pattern_of(size, rng, filled=0.25):
    """Return the rows and columns of random entries, without the diagonal."""
    entries = rng.random((size, size)) < filled
    np.fill_diagonal(entries, False)
    return np.nonzero(entries)


def made(size, cells, rng, pattern=None, order=None):
    """Return a storage, its solver, and blocks whose diagonals dominate."""
    rows, columns = pattern_of(size, rng) if pattern is None else pattern
    order = rng.permutation(size).tolist() if order is None else order
    layout = BlockReduction.in_order(size, rows, columns, order).layout(np.arange(size * cells))
    whole = np.zeros((size, size, cells))
    whole[rows, columns] = rng.uniform(-1, 1, (len(rows), cells))
    whole[np.arange(size), np.arange(size)] = 1.0 + np.abs(whole).sum(axis=1)
    return layout, make_solver(STATIC, layout, elimination=order), whole


def store(layout, whole):
    return whole[layout.rows, layout.columns]


@pytest.mark.parametrize("size", [1, 2, 5, 24])
@pytest.mark.parametrize("cells", [1, 50])
def test_solutions_agree_with_a_dense_solve(size, cells, rng):
    layout, solver, whole = made(size, cells, rng)
    assert isinstance(solver, StaticBlockLU)
    b = rng.normal(size=(size, cells))
    x, y, usable = solutions(solver, store(layout, whole), b)
    assert usable.tolist() == [True] * cells
    agree_with_numpy(whole, b, x, y)


def test_the_pivots_are_taken_in_the_given_order(rng):
    order = [2, 0, 3, 1]
    _, solver, _ = made(4, 1, rng, order=order)
    assert [pivot.row for pivot in solver.reduction.pivots] == order


def test_the_order_decides_whether_a_matrix_can_be_factored(rng):
    """[[0, 1], [1, 1]] can be factored only from its second unknown on."""
    whole = np.array([[0.0, 1.0], [1.0, 1.0]])[..., None]
    b = np.array([[1.0], [3.0]])
    pattern = np.array([0, 1]), np.array([1, 0])
    for order, factored in (([0, 1], False), ([1, 0], True)):
        layout, solver, _ = made(2, 1, rng, pattern, order)
        x, y, usable = solutions(solver, store(layout, whole), b)
        assert usable.tolist() == [factored]
        if factored:
            # Every number of this elimination is a small integer.
            np.testing.assert_array_equal(x, [[2.0], [1.0]])
            np.testing.assert_array_equal(y, [[2.0], [1.0]])


def test_a_small_pivot_is_used_as_it_is(rng):
    """Nothing in this solver looks for a better pivot, so the error is that of a pivot of
    1e-6: up to 1e6 times as large as with exchanges."""
    layout, solver, _ = made(2, 1, rng, (np.array([0, 1]), np.array([1, 0])), [0, 1])
    whole = np.array([[1e-6, 1.0], [1.0, 1.0]])[..., None]
    b = np.array([[1.0], [3.0]])
    x, y, usable = solutions(solver, store(layout, whole), b)
    assert usable.tolist() == [True]
    for found, matrix in ((x, whole[..., 0]), (y, whole[..., 0].T)):
        np.testing.assert_allclose(found, np.linalg.solve(matrix, b), rtol=1e-9)


@pytest.mark.parametrize("bad", ["zero pivot", "infinite", "nan", "overflow"])
def test_a_bad_cell_is_reported_and_changes_no_other(bad, rng):
    layout, solver, whole = made(6, 5, rng)
    if bad == "overflow":
        last = solver.reduction.pivots[0].row
        whole[:, :, 3] = 1e200 * (np.ones((6, 6)) - np.eye(6)) * (whole[..., 3] != 0)
        whole[np.arange(6), np.arange(6), 3] = 1.0
        whole[last, last, 3] = 1e-200
    else:
        value = {"zero pivot": 0.0, "infinite": np.inf, "nan": np.nan}[bad]
        whole[2, :, 3] = 0.0
        whole[2, 2, 3] = value
    b = rng.normal(size=(6, 5))
    x, y, usable = solutions(solver, store(layout, whole), b)
    assert usable.tolist() == [True, True, True, False, True]
    agree_with_numpy(whole, b, x, y, [0, 1, 2, 4])


def test_the_matrix_of_a_method(rng):
    """With a state that no operator's rate advances, which has a zero in place of sigma."""
    layout, solver, jacobian = made(5, 3, rng)
    jacobian = -jacobian
    algebraic = np.zeros((5, 3), bool)
    algebraic[2, 1] = True
    matrix = np.asarray(shifted(layout, store(layout, jacobian), 2.5, algebraic.ravel()))
    whole = 2.5 * np.eye(5)[..., None] * ~algebraic - jacobian
    # One operation at most.
    np.testing.assert_allclose(matrix, store(layout, whole), rtol=1e-15)
    b = rng.normal(size=(5, 3))
    x, y, usable = solutions(solver, matrix, b)
    assert np.all(usable)
    agree_with_numpy(whole, b, x, y)


def test_lanes_and_loops(rng):
    layout, solver, whole = made(6, 3, rng)
    lanes = [whole * scale / np.abs(whole).max(axis=1, keepdims=True) for scale in (1.0, 1.1, 0.9)]
    matrices = np.stack([store(layout, each) for each in lanes])
    same_in_lanes_and_loops(solver, matrices, rng.normal(size=(3, 18)))


def test_an_order_and_fixed_entries_are_needed():
    blocks = BlockDiagonalLayout(np.arange(6), 3, 2)
    sparse = SparseBlockLayout(np.arange(6), 3, np.arange(2), np.arange(2))
    for layout, order in ((blocks, [0, 1]), (sparse, None)):
        with pytest.raises(ConfigError, match=r"static_block_lu.*chemistry"):
            make_solver(STATIC, layout, "chemistry", order)


# Cost


def test_the_program_does_not_grow_with_the_cells(rng):
    pattern, order = pattern_of(12, rng), list(range(12))

    def count(cells):
        layout, solver, _ = made(12, cells, rng, pattern, order)
        return operations(solver, layout.shape, layout.positions.size)

    assert count(100) == count(1000)


def test_the_work_grows_as_the_cells_do(rng):
    pattern, order = pattern_of(12, rng), list(range(12))

    def count(cells):
        layout, solver, _ = made(12, cells, rng, pattern, order)
        return elements(solver, layout.shape, layout.positions.size)

    assert grows_in_proportion(count, 100)


@pytest.mark.solver_timing
def test_the_time_grows_as_the_cells_do(rng):
    pattern, order = pattern_of(12, rng), list(range(12))

    def time_of(cells):
        layout, solver, whole = made(12, cells, rng, pattern, order)
        return seconds(solver, store(layout, whole), np.ones(12 * cells))

    # 16 times the cells. A cost that grew with their square would take 256 times as long.
    # The factor 3 is for a busy machine.
    small, middle, large = (time_of(cells) for cells in (1000, 4000, 16000))
    assert middle < 3 * 4 * small
    assert large < 3 * 16 * small
