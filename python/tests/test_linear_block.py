"""The LU factorization of one matrix in each cell.

The tolerances are those of test_linear_dense, for the same reasons: 1e-13 of the largest
number compared in a cell against the plain implementation, and a multiple of the condition
number against NumPy's solver. A cell's result with and without other cells beside it is
compared at 1e-13, because a compiler may round the two programs differently.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

from earthsci_integrator.kernels.linear import BlockLU
from plain_linear import plain_factor, plain_solve, plain_solve_transposed, rounding

RTOL = 1e-13
SIZE = 4
pivoting = pytest.mark.parametrize("pivot", [True, False], ids=["pivoted", "unpivoted"])
batches = pytest.mark.parametrize("cells", [1, 3, 1000])


def close(actual, expected, rtol=RTOL):
    """Compare arrays indexed (..., cell), each cell relative to its own largest number."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape
    axes = tuple(range(expected.ndim - 1))
    error = np.max(np.abs(actual - expected), axis=axes)
    assert np.all(error <= rtol * np.max(np.abs(expected), axis=axes))


def blocks(rng, cells, pivot=True, size=SIZE):
    """Return well-conditioned blocks. Without exchanges, their diagonals dominate."""
    if not pivot:
        return 0.2 * rng.uniform(-1, 1, (size, size, cells)) + np.eye(size)[..., None]
    each = [np.linalg.qr(rng.normal(size=(size, size)))[0] for _ in range(cells)]
    return np.stack(each, axis=-1) + 0.02 * rng.normal(size=(size, size, cells))


def solve(matrix, b, pivot=True):
    solver = BlockLU(pivot=pivot)

    @jax.jit
    def program(matrix, b):
        factors, usable = solver.factor(matrix)
        return solver.solve(factors, b), solver.solve_transposed(factors, b), usable

    x, y, usable = program(matrix, b.reshape(-1))
    assert x.shape == y.shape == (b.size,)
    return np.reshape(x, b.shape), np.reshape(y, b.shape), np.asarray(usable)


@batches
@pivoting
def test_every_cell_is_solved_as_the_specification_says(rng, cells, pivot):
    matrix, b = blocks(rng, cells, pivot), rng.normal(size=(SIZE, cells))
    factors, usable = jax.jit(BlockLU(pivot=pivot).factor)(matrix)
    x, y, _ = solve(matrix, b, pivot)
    expected = [plain_factor(matrix[..., c], pivot=pivot) for c in range(cells)]
    assert usable.shape == (cells,)
    assert np.all(usable)
    close(factors.factors.lu, np.stack([e.lu for e in expected], axis=-1))
    if pivot:
        np.testing.assert_array_equal(
            factors.factors.rows, np.stack([e.rows for e in expected], axis=-1)
        )
    else:
        assert factors.factors.rows is None
    each = list(enumerate(expected))
    close(x, np.stack([plain_solve(e, b[:, c]) for c, e in each], axis=-1))
    close(y, np.stack([plain_solve_transposed(e, b[:, c]) for c, e in each], axis=-1))


@batches
def test_the_solutions_agree_with_numpys(rng, cells):
    matrix, b = rng.normal(size=(SIZE, SIZE, cells)), rng.normal(size=(SIZE, cells))
    x, y, usable = solve(matrix, b)
    assert np.all(usable)
    for c in range(cells):
        block = matrix[..., c]
        close(x[:, [c]], np.linalg.solve(block, b[:, [c]]), rounding(block))
        close(y[:, [c]], np.linalg.solve(block.T, b[:, [c]]), rounding(block.T))


def test_cells_choose_their_own_pivots():
    matrix = np.stack(
        [
            np.array([[1.0, 0.0], [1.0, 1.0]]),  # A tie: the first row.
            np.array([[0.0, 1.0], [1.0, 0.0]]),
            np.array([[1.0, 1.9], [1.9, 1.0]]),
        ],
        axis=-1,
    )
    factors, usable = BlockLU().factor(jnp.asarray(matrix))
    assert np.all(usable)
    np.testing.assert_array_equal(factors.factors.rows, [[0, 1, 1], [1, 0, 0]])


@pivoting
@pytest.mark.parametrize("bad", ["singular", "infinite", "nan", "out of range"])
def test_a_bad_cell_changes_no_other(rng, pivot, bad):
    cells, at = 7, 3
    matrix, b = blocks(rng, cells, pivot), rng.normal(size=(SIZE, cells))
    if bad == "singular":
        matrix[..., at] = 1.0
    elif bad == "infinite":
        matrix[1, 2, at] = np.inf
    elif bad == "nan":
        matrix[0, 0, at] = np.nan
    else:
        # Scaling this cell's right-hand side overflows, so it alone is solved again.
        matrix[..., at] = 1.5 * 2.0**-1022 * np.eye(SIZE)
        b[:, at] = 4.0
    x, y, usable = solve(matrix, b, pivot)
    others = np.arange(cells) != at
    assert np.all(usable[others])
    assert usable[at] == (bad == "out of range")
    if usable[at]:
        close(x[:, [at]], b[:, [at]] / matrix[0, 0, at])
    x_alone, y_alone, _ = solve(matrix[..., others], b[:, others], pivot)
    close(x[:, others], x_alone)
    close(y[:, others], y_alone)


def test_without_exchanges_a_zero_pivot_is_not_usable():
    matrix, b = np.array([[0.0, 1.0], [1.0, 0.0]])[..., None], np.ones((2, 1))
    assert solve(matrix, b, pivot=True)[2].tolist() == [True]
    assert solve(matrix, b, pivot=False)[2].tolist() == [False]


@pivoting
def test_the_program_does_not_grow_with_the_cells(pivot):
    solver = BlockLU(pivot=pivot)

    def program(matrix, b):
        factors, usable = solver.factor(matrix)
        return solver.solve(factors, b), solver.solve_transposed(factors, b), usable

    def operations(cells):
        matrix = np.ones((SIZE, SIZE, cells))
        return jax.jit(program).lower(matrix, np.ones(SIZE * cells)).as_text().count(" = ")

    # An axis of length one needs no broadcast, so one cell takes a little less.
    assert operations(1) <= operations(3) == operations(1000)


def test_a_batch_of_lanes_in_a_loop_is_traced_once(rng):
    lanes, cells, traces = 3, 5, 0
    matrix = np.stack([blocks(rng, cells) for _ in range(lanes)])
    b = rng.normal(size=(lanes, SIZE * cells))
    solver = BlockLU()

    @jax.jit
    @jax.vmap
    def iterate(matrix, x, count):
        def body(state):
            nonlocal traces
            traces += 1
            i, x = state
            return i + 1, solver.solve(solver.factor(matrix)[0], x)

        return lax.while_loop(lambda state: state[0] < count, body, (0, x))[1]

    for counts in ([1, 2, 3], [3, 0, 1]):
        x = iterate(matrix, b, np.array(counts))
        for lane, count in enumerate(counts):
            expected = b[lane].reshape(SIZE, cells)
            for _ in range(count):
                expected, _, _ = solve(matrix[lane], expected)
            # Each solve multiplies the rounding of the one before by at most about 2.
            close(np.reshape(x[lane], (SIZE, cells)), expected, 10 * RTOL)
    assert traces == 1
