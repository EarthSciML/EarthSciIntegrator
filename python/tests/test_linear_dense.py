"""The LU factorization of a whole matrix.

Against the plain implementation of the same algorithm the tolerance is 1e-13 of the
largest number compared. An element of the factors or of a solution takes at most one
operation per row, each rounding by about 1e-16, and the matrices compared are well
conditioned. A wrong pivot or multiplier changes the result by far more. Against NumPy's
solver, which orders its operations differently, the tolerance grows with the condition
number (`plain_linear.rounding`).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

from earthsci_integrator.kernels.linear import DenseLU
from earthsci_integrator.kernels.linear.elimination import eliminate
from plain_linear import plain_factor, plain_solve, plain_solve_transposed, rounding

RTOL = 1e-13
SOLVER = DenseLU()
sizes = pytest.mark.parametrize("size", [1, 2, 3, 10, 40])


def close(actual, expected, rtol=RTOL):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=rtol * np.max(np.abs(expected)))


def well_conditioned(rng, size):
    """Return a matrix that needs row exchanges and whose condition number is small."""
    orthogonal, _ = np.linalg.qr(rng.normal(size=(size, size)))
    return orthogonal + 0.1 * rng.normal(size=(size, size)) / size


@jax.jit
def solve(matrix, b):
    factors, usable = SOLVER.factor(matrix)
    return SOLVER.solve(factors, b), SOLVER.solve_transposed(factors, b), usable


@sizes
def test_the_factors_are_the_specifications(rng, size):
    matrix = well_conditioned(rng, size)
    factors, usable = jax.jit(SOLVER.factor)(matrix)
    expected = plain_factor(matrix)
    assert usable.shape == ()
    assert usable
    np.testing.assert_array_equal(factors.factors.rows, expected.rows)
    close(factors.factors.lu, expected.lu)


@sizes
def test_the_solutions_are_the_specifications(rng, size):
    matrix, b = well_conditioned(rng, size), rng.normal(size=size)
    x, y, _ = solve(matrix, b)
    expected = plain_factor(matrix)
    close(x, plain_solve(expected, b))
    close(y, plain_solve_transposed(expected, b))


@sizes
def test_the_solutions_agree_with_numpys(rng, size):
    rows_in_other_units = 10.0 ** rng.integers(-8, 8, size=size)
    for matrix in (rng.normal(size=(size, size)), well_conditioned(rng, size)):
        b = rng.normal(size=size)
        x, y, usable = solve(matrix, b)
        assert usable
        close(x, np.linalg.solve(matrix, b), rounding(matrix))
        close(y, np.linalg.solve(matrix.T, b), rounding(matrix.T))
        # Row scaling makes the units of the rows, all but a factor of 2, irrelevant.
        x, _, usable = solve(matrix * rows_in_other_units[:, None], b * rows_in_other_units)
        assert usable
        close(x, np.linalg.solve(matrix, b), 4 * rounding(matrix))


def test_the_first_of_equal_pivots_is_taken():
    matrix = np.array([[1.0, 2.0, 0.0], [-3.0, 1.0, 1.0], [3.0, 1.0, 5.0]])
    assert eliminate(jnp.asarray(matrix), pivot=True).factors.rows.tolist() == [1, 0, 2]
    # In the second column the candidates are then 7/3 and 2.
    matrix = np.array([[2.0, 1.0, 1.0], [2.0, 3.0, 1.0], [-2.0, 1.0, 1.0]])
    assert eliminate(jnp.asarray(matrix), pivot=True).factors.rows.tolist() == [0, 1, 2]


@pytest.mark.parametrize(
    ("column", "chosen"),
    [
        ([1.0, np.nan, 2.0], 2),
        ([2.0, np.nan, 1.0], 0),
        # Nothing is greater than a NaN, so one in the pivot's own row stays there.
        ([np.nan, 5.0, 2.0], 0),
        ([0.0, np.nan, 0.0], 0),
    ],
)
def test_a_nan_is_not_chosen_over_a_number(column, chosen):
    matrix = np.eye(3)
    matrix[:, 0] = column
    result = eliminate(jnp.asarray(matrix), pivot=True)
    assert result.factors.rows[0] == chosen
    assert not result.usable


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("position", [(0, 0), (0, 2), (2, 0), (1, 1), (2, 2)])
def test_a_matrix_that_is_not_finite_is_not_usable(rng, value, position):
    matrix = well_conditioned(rng, 3)
    matrix[position] = value
    assert not solve(matrix, np.ones(3))[2]


@pytest.mark.parametrize(
    "matrix",
    [
        np.zeros((3, 3)),
        np.ones((3, 3)),
        np.diag([1.0, 0.0, 2.0]),
        np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [1.0, 0.0, 1.0]]),
        np.array([[0.0]]),
    ],
)
def test_a_singular_matrix_is_not_usable(matrix):
    assert not solve(matrix, np.ones(len(matrix)))[2]


def test_a_zero_on_the_diagonal_is_exchanged():
    x, y, usable = solve(np.array([[0.0, 2.0], [4.0, 0.0]]), np.array([2.0, 4.0]))
    assert usable
    close(x, [1.0, 1.0])
    close(y, [2.0, 0.5])


def test_a_few_hundred_unknowns(rng):
    matrix, b = rng.normal(size=(300, 300)), rng.normal(size=300)
    x, y, usable = solve(matrix, b)
    assert usable
    close(x, np.linalg.solve(matrix, b), rounding(matrix))
    close(y, np.linalg.solve(matrix.T, b), rounding(matrix.T))


def test_the_program_does_not_grow_with_the_matrix():
    def operations(size):
        lowered = jax.jit(solve).lower(np.eye(size), np.ones(size))
        return lowered.as_text().count(" = ")

    assert operations(3) == operations(300)


def test_a_batch_of_lanes(rng):
    matrices = np.stack([well_conditioned(rng, 5) for _ in range(4)])
    matrices[2] = 1.0  # Singular.
    b = rng.normal(size=(4, 5))
    x, y, usable = jax.jit(jax.vmap(solve))(matrices, b)
    assert usable.tolist() == [True, True, False, True]
    for lane in (0, 1, 3):
        alone = plain_factor(matrices[lane])
        close(x[lane], plain_solve(alone, b[lane]))
        close(y[lane], plain_solve_transposed(alone, b[lane]))


def test_in_a_loop_the_solver_is_traced_once(rng):
    traces = 0
    matrix, b = well_conditioned(rng, 4), rng.normal(size=4)

    @jax.jit
    def iterate(matrix, x, count):
        def body(state):
            nonlocal traces
            traces += 1
            i, x, usable = state
            factors, this = SOLVER.factor(matrix)
            return i + 1, SOLVER.solve(factors, x), usable & this

        return lax.while_loop(lambda state: state[0] < count, body, (0, x, jnp.bool_(True)))

    for count in (3, 5):
        _, x, usable = iterate(matrix, b, count)
        assert usable
        expected = b
        for _ in range(count):
            expected = np.linalg.solve(matrix, expected)
        close(x, expected, count * rounding(matrix))
    assert traces == 1
