"""One banded matrix, with or without a border, in each column of a grid.

Solutions are compared with NumPy's for the same dense matrix within a multiple of the
condition number (`solver_checks.agree_with_numpy`): partial pivoting loses that much in any
storage. Forming a matrix takes at most one operation per element, compared at 1e-15.
"""

import numpy as np
import pytest

from earthsci_integrator.errors import ConfigError
from earthsci_integrator.kernels.linear import BandedLU, make_solver, shifted
from earthsci_integrator.operators.interface import ColumnLayout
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

SHAPES = {
    "tridiagonal": (12, 0, 1, 1),
    "wide below": (15, 0, 4, 1),
    "wide above": (15, 0, 1, 4),
    "diagonal": (6, 0, 0, 0),
    "upper": (9, 0, 0, 2),
    "lower": (9, 0, 2, 0),
    "full": (5, 0, 4, 4),
    "one unknown": (1, 0, 0, 0),
    "long": (150, 0, 3, 2),
    "border": (12, 1, 1, 2),
    "wide border": (10, 4, 2, 1),
    "border of a diagonal": (7, 2, 0, 0),
}
shapes = pytest.mark.parametrize("shape", SHAPES.values(), ids=SHAPES)


def layout_of(shape, columns, order=None):
    size, border, lower, upper = shape
    unknowns = (size + border) * columns
    order = np.arange(unknowns) if order is None else order
    return ColumnLayout(np.arange(unknowns), order, columns, size, border, lower, upper)


def inside(shape):
    """Return which entries of a column's matrix are stored."""
    size, border, lower, upper = shape
    row, column = np.indices((size + border,) * 2)
    in_band = (column - row <= upper) & (row - column <= lower)
    return in_band | (row >= size) | (column >= size)


def well_conditioned(shape, columns, rng):
    """Return matrices whose rows, exchanged at random within the band, are dominated by one
    element: these need pivoting, and their solutions are accurate."""
    size, border, lower, upper = shape
    stored = inside(shape)
    whole = 0.05 * rng.uniform(-1, 1, (*stored.shape, columns)) * stored[..., None]
    for c in range(columns):
        rows = np.arange(size + border)
        for k in range(0, size - 1, 2):
            if lower and upper and rng.random() < 0.7:
                rows[[k, k + 1]] = rows[[k + 1, k]]
        whole[rows, np.arange(size + border), c] = rng.choice([-1, 1], size + border)
    return whole


def store(layout, whole):
    row, column = np.nonzero(inside((layout.size, layout.border, layout.lower, layout.upper)))
    matrix = np.zeros(layout.shape)
    for c in range(layout.columns):
        # With the unknowns in the order of the states.
        places = layout.places(
            layout.order[row * layout.columns + c], layout.order[column * layout.columns + c]
        )
        matrix.reshape(-1)[places] = whole[row, column, c]
    return matrix


def solver_of(layout):
    return BandedLU(layout.size, layout.border, layout.lower, layout.upper)


@shapes
@pytest.mark.parametrize("columns", [1, 7])
def test_solutions_agree_with_a_dense_solve(shape, columns, rng):
    layout, whole = layout_of(shape, columns), well_conditioned(shape, columns, rng)
    b = rng.normal(size=whole.shape[1:])
    x, y, usable = solutions(solver_of(layout), store(layout, whole), b)
    assert usable.tolist() == [True] * columns
    agree_with_numpy(whole, b, x, y)


@shapes
def test_random_matrices(shape, rng):
    """These have no dominant elements, so that exchanges are of every distance."""
    layout, stored = layout_of(shape, 20), inside(shape)
    whole = rng.normal(size=(*stored.shape, 20)) * stored[..., None]
    b = rng.normal(size=whole.shape[1:])
    x, y, usable = solutions(solver_of(layout), store(layout, whole), b)
    assert np.all(usable)
    # The solution of the border can lose the conditioning of the band alone, beyond that of
    # the whole matrix.
    size = layout.size
    band = max(np.linalg.cond(whole[:size, :size, c], np.inf) for c in range(20))
    agree_with_numpy(whole, b, x, y, growth=band if layout.border else 1.0)


def test_zeros_on_the_diagonal_are_exchanged(rng):
    layout, whole = layout_of((6, 0, 1, 1), 2), np.zeros((6, 6, 2))
    whole[np.arange(6), np.arange(6)] = [1.0, 0.0]
    for k in (0, 2, 4):
        whole[k, k + 1, 1] = whole[k + 1, k, 1] = 2.0
    b = rng.normal(size=(6, 2))
    x, y, usable = solutions(solver_of(layout), store(layout, whole), b)
    assert usable.tolist() == [True, True]
    agree_with_numpy(whole, b, x, y)


def test_a_border_supplies_the_pivot_of_a_singular_band(rng):
    shape = 5, 1, 1, 1
    layout, whole = layout_of(shape, 80), well_conditioned(shape, 80, rng)
    # Every column but the first has a band with a zero column, and a regular matrix.
    whole[:5, 2, 1:] = 0.0
    whole[5, 2], whole[2, 5] = 1.0, 1.0
    b = rng.normal(size=(6, 80))
    x, y, usable = solutions(solver_of(layout), store(layout, whole), b)
    assert np.all(usable)
    agree_with_numpy(whole, b, x, y)


@pytest.mark.parametrize("shape", [(9, 0, 2, 1), (9, 2, 2, 1)], ids=["band", "border"])
@pytest.mark.parametrize("bad", ["zero column", "equal rows", "infinite", "nan"])
def test_a_bad_column_is_reported_and_changes_no_other(shape, bad, rng):
    layout, whole = layout_of(shape, 5), well_conditioned(shape, 5, rng)
    if bad == "zero column":
        whole[:, 3, 2] = 0.0
    elif bad == "equal rows":
        # Zero but for two columns that both rows have, so that elimination is exact.
        whole[3:5, :, 2] = 0.0
        whole[3:5, 3:5, 2] = 1.0
        whole[[2, 5, 6], 3, 2] = whole[[2, 5, 6], 4, 2] = 0.0
        whole[9:, 3:5, 2] = 0.0
    else:
        whole[3, 3, 2] = np.inf if bad == "infinite" else np.nan
    b = rng.normal(size=whole.shape[1:])
    x, y, usable = solutions(solver_of(layout), store(layout, whole), b)
    assert usable.tolist() == [True, True, False, True, True]
    agree_with_numpy(whole, b, x, y, [0, 1, 3, 4])


def test_a_nearly_singular_column_is_solved_as_well_as_its_condition_allows(rng):
    layout, whole = layout_of((8, 0, 1, 1), 2), well_conditioned((8, 0, 1, 1), 2, rng)
    whole[3:5, :, 1] = 0.0
    whole[3:5, 3:5, 1] = [[1.0, 1.0], [1.0, 1.0 + 1e-9]]
    b = rng.normal(size=(8, 2))
    x, y, usable = solutions(solver_of(layout), store(layout, whole), b)
    assert np.linalg.cond(whole[..., 1]) > 1e9
    assert usable.tolist() == [True, True]
    agree_with_numpy(whole, b, x, y)


def test_rows_of_very_different_size(rng):
    """Without scaling, the pivots would be chosen by the units of the rows."""
    shape = 12, 0, 2, 2
    layout, whole = layout_of(shape, 4), well_conditioned(shape, 4, rng)
    units = 2.0 ** rng.integers(-300, 300, 12)
    b = rng.normal(size=(12, 4))
    x, _, usable = solutions(
        solver_of(layout), store(layout, units[:, None, None] * whole), units[:, None] * b
    )
    assert np.all(usable)
    # Scaling by powers of two is exact, so the solution is that of the matrix before.
    plain, _, _ = solutions(solver_of(layout), store(layout, whole), b)
    np.testing.assert_allclose(x, plain, rtol=1e-12)


def test_a_right_hand_side_that_scaling_spoils_is_solved_without_it():
    layout = layout_of((3, 0, 1, 1), 2)
    whole = np.stack([np.eye(3), 1.5 * 2.0**-1022 * np.eye(3)], axis=-1)
    b = np.full((3, 2), 4.0)
    x, y, usable = solutions(solver_of(layout), store(layout, whole), b)
    assert np.all(usable)
    np.testing.assert_array_equal(x, b / whole[0, 0])
    np.testing.assert_array_equal(y, b / whole[0, 0])


@pytest.mark.parametrize("shape", [(9, 0, 2, 1), (9, 2, 2, 1)], ids=["band", "border"])
def test_the_matrix_of_a_method(shape, rng):
    """In an order of the unknowns that is not the states', with states that no operator's
    rate advances: these have a zero in place of sigma."""
    unknowns = (shape[0] + shape[1]) * 4
    order = rng.permutation(unknowns)
    layout, jacobian = layout_of(shape, 4, order), 0.3 * well_conditioned(shape, 4, rng)
    algebraic, sigma = np.zeros(unknowns, bool), 2.5
    algebraic[order[[1 * 4 + 0, 5 * 4 + 3]]] = True
    jacobian[1, 1], jacobian[5, 5] = 1.0, 1.0
    matrix = np.asarray(shifted(layout, store(layout, jacobian), sigma, algebraic))
    mass = np.eye(shape[0] + shape[1])[..., None] * np.where(algebraic[order], 0, 1).reshape(-1, 4)
    whole = sigma * mass - jacobian
    np.testing.assert_allclose(matrix, store(layout, whole), rtol=1e-15)

    solver = make_solver(LinsolveSpec(kind="banded"), layout)
    b = rng.normal(size=unknowns)
    x, y, usable = solutions(solver, matrix, b)
    assert np.all(usable)
    by_column = [v[order].reshape(-1, 4) for v in (b, x, y)]
    agree_with_numpy(whole, *by_column)


@pytest.mark.parametrize("shape", [(9, 0, 2, 1), (9, 2, 2, 1)], ids=["band", "border"])
def test_lanes_and_loops(shape, rng):
    layout = layout_of(shape, 3)
    matrices = np.stack([store(layout, well_conditioned(shape, 3, rng)) for _ in range(3)])
    b = rng.normal(size=(3, 3 * (shape[0] + shape[1])))
    same_in_lanes_and_loops(solver_of(layout), matrices, b)


def test_an_entry_outside_the_storage_is_refused():
    layout = layout_of((4, 1, 1, 0), 2)
    assert layout.places(np.array([2, 8]), np.array([0, 0])).tolist() == [
        2 * (1 * 2 + 0),
        2 * (4 * 2 + 4) + 0,
    ]
    with pytest.raises(ConfigError, match="outside the band"):
        layout.places(np.array([0]), np.array([2]))
    with pytest.raises(ConfigError, match="couples blocks 0 and 1"):
        layout.places(np.array([0]), np.array([1]))


# Cost


def test_the_program_grows_with_neither_unknowns_nor_columns():
    def count(size, columns, border=0):
        layout = layout_of((size, border, 2, 3), columns)
        return operations(solver_of(layout), layout.shape, layout.positions.size)

    assert count(40, 10) == count(40, 1000) == count(400, 10)
    assert count(40, 100, 1) == count(40, 1000, 1) == count(400, 100, 1)


def test_the_work_grows_as_the_unknowns_do():
    """And not with their square, as it would if each row's pass computed whole columns."""

    def count(size, columns):
        layout = layout_of((size, 0, 3, 3), columns)
        return elements(solver_of(layout), layout.shape, layout.positions.size)

    assert grows_in_proportion(lambda size: count(size, 32), 64)
    assert grows_in_proportion(lambda columns: count(64, columns), 32)


@pytest.mark.solver_timing
def test_the_time_grows_as_the_unknowns_do(rng):
    def time_of(size, columns):
        layout = layout_of((size, 0, 3, 3), columns)
        whole = np.zeros(layout.shape)
        whole[layout.diagonal] = 1.0
        return seconds(solver_of(layout), whole, np.ones(layout.positions.size))

    # 16 times the unknowns. A cost that grew with their square would take 256 times as long,
    # and a dense factorization 4096 times. The factor 3 is for a busy machine.
    small, middle, large = (time_of(size, 32) for size in (256, 1024, 4096))
    assert middle < 3 * 4 * small
    assert large < 3 * 16 * small
