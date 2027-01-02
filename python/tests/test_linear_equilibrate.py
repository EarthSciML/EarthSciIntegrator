"""Row scaling by powers of two, and the retry without it."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator.kernels.linear import BlockLU, DenseLU
from earthsci_integrator.kernels.linear.elimination import eliminate, substitute
from earthsci_integrator.kernels.linear.equilibrate import row_scales
from plain_linear import plain_factor, plain_solve

SMALLEST = 2.0**-1022
"""The smallest normal number. A program may flush a smaller one to zero."""
SOLVER = DenseLU()


@jax.jit
def solve(matrix, b):
    factors, usable = SOLVER.factor(matrix)
    return SOLVER.solve(factors, b), SOLVER.solve_transposed(factors, b), usable, factors


@pytest.mark.parametrize(
    ("row", "scale"),
    [
        ([1.0, 0.0], 1.0),
        ([-1.999, 0.5], 1.0),
        ([2.0, 0.0], 0.5),
        ([9.986424384982036e17, 0.0], 2.0**-59),
        ([1e-300, 0.0], 2.0**997),
        ([SMALLEST, 0.0], 2.0**1022),
        # The largest number would need 2**-1023, which is not a normal number.
        ([np.finfo(np.float64).max, 0.0], SMALLEST),
        # Raised, so that the smallest element stays a normal number.
        ([2.0**300, 2.0**-780], 2.0**-242),
        ([2.0**1023, SMALLEST], 1.0),
        # A row with no largest finite magnitude, or with none but zero, stays as it is.
        ([0.0, 0.0], 1.0),
        ([np.inf, 4.0], 1.0),
        ([np.nan, np.nan], 1.0),
        ([np.nan, 4.0], 0.25),
    ],
)
def test_a_row_scale_is_the_specifications(row, scale):
    # Exact: a power of two is built from its bits.
    assert jax.jit(row_scales)(jnp.asarray([row])).tolist() == [scale]


def test_row_scales_are_powers_of_two(rng):
    magnitudes = 10.0 ** rng.uniform(-300, 300, size=(200, 1))
    matrix = magnitudes * rng.uniform(-1, 1, size=(200, 3))
    scales = np.asarray(jax.jit(row_scales)(matrix))
    fraction, _ = np.frexp(scales)
    assert np.all(fraction == 0.5)
    largest = np.max(np.abs(matrix * scales[:, None]), axis=1)
    assert np.all((largest >= 1) & (largest < 2))


def test_rows_in_different_units_need_the_scaling():
    # Without scaling the first row is the pivot, and the second row's 1 is lost beside
    # 1e20: the first unknown comes out as 0.
    matrix, b = jnp.array([[1.0, 1e20], [1.0, 1.0]]), jnp.array([1e20, 2.0])
    unscaled = eliminate(matrix, pivot=True)
    assert unscaled.usable
    assert abs(substitute(unscaled.factors, b)[0] - 1.0) > 0.5
    x, _, usable, factors = solve(matrix, b)
    assert usable
    assert factors.scales.tolist() == [2.0**-66, 1.0]
    # The solution is 1 to within 1e-20, found by a few operations.
    np.testing.assert_allclose(x, [1.0, 1.0], rtol=1e-15)


P = 2.0
RETRIES = {
    # Elimination of the scaled rows cancels to a number below the normal range.
    "pivot": ([[P**1022, 1 - P**-53], [P**1022, 1.0]], [P**1022, P**1022], [1.0, 0.0], False),
    # The multiplier of the second row falls below the normal range. A device that keeps such
    # a number needs no retry, and both answers are right.
    "subnormal multiplier": (
        [[1.5, 0.0], [P**-1021, 2.0]],
        [1.5 * P**100, 0.0],
        [P**100, -(P**-922)],
        False,
    ),
    # Without exchanges the second pivot is 2**100, and the multiplier of the third row falls
    # below every number.
    "multiplier": (
        [[P**-100, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, P**-800, P**200]],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, -(P**-1000)],
        False,
    ),
    "right-hand side overflows": (
        [[1.5 * SMALLEST, 0.0], [0.0, 1.0]],
        [4.0, 0.0],
        [4.0 / (1.5 * SMALLEST), 0.0],
        False,
    ),
    "right-hand side vanishes": (
        [[1.0, P**1000], [0.0, 1.0]],
        [P**-100, 0.0],
        [P**-100, 0.0],
        False,
    ),
    "transposed solve overflows": (
        [[P**1023, 1.0], [P**1023, 2.0]],
        [0.0, 4.0],
        [-4.0, 4.0],
        True,
    ),
    "transposed division vanishes": (
        [[1.5 * P**-1000, 1.5 * P**-1000], [1.5 * P**-1000, -1.5 * P**-1000]],
        [0.0, SMALLEST],
        [P**-22 / 3, -(P**-22) / 3],
        True,
    ),
}


@pytest.mark.parametrize("name", RETRIES)
@pytest.mark.parametrize("solver", [DenseLU(), BlockLU(), BlockLU(pivot=False)], ids=str)
def test_what_scaling_takes_out_of_range_is_solved_without_it(name, solver):
    matrix, b, expected, transposed = RETRIES[name]
    matrix = np.array(matrix)
    if isinstance(solver, BlockLU):
        matrix = matrix[..., None]
    factors, usable = jax.jit(solver.factor)(matrix)
    assert np.all(usable)
    x = jax.jit(solver.solve_transposed if transposed else solver.solve)(factors, np.array(b))
    # A handful of operations, each rounding by about 1e-16.
    np.testing.assert_allclose(x, expected, rtol=1e-15)
    # Only a failure of the factorization itself discards the scaled factors.
    kept = np.any(np.asarray(factors.scales) != 1)
    if name != "subnormal multiplier":
        exchanges = getattr(solver, "pivot", True)
        assert kept == (name != "pivot" and (name != "multiplier" or exchanges))


def test_scaling_that_changes_nothing(rng):
    # Every row's largest magnitude is in [1, 2) already.
    matrix = rng.uniform(-1, 1, size=(6, 6)) + 0.0
    matrix[np.arange(6), rng.permutation(6)] = 1.5
    b = rng.normal(size=6)
    x, _, usable, factors = solve(matrix, b)
    assert usable
    assert np.all(np.asarray(factors.scales) == 1)
    expected = plain_solve(plain_factor(matrix, scale=False), b)
    # One operation per row and element, on a matrix whose condition number is small.
    np.testing.assert_allclose(x, expected, rtol=0, atol=1e-13 * np.max(np.abs(expected)))


@pytest.mark.parametrize("lanes", [False, True], ids=["alone", "lanes"])
@pytest.mark.parametrize("solver", [DenseLU(), BlockLU()], ids=str)
def test_a_retry_that_is_not_needed_is_not_computed(solver, lanes):
    """The elimination of the retry stays inside the loop that skips it.

    A compiler moves out of a loop what does not change in it, and would then eliminate
    again in every solve. In the compiled program an operation keeps the name of the place
    it was written, so a loop inside the retry must not appear in the outermost function.
    """
    shape = (4, 4) if isinstance(solver, DenseLU) else (4, 4, 3)
    matrix = jnp.ones(shape) + 4 * jnp.eye(4).reshape(4, 4, *(1,) * (len(shape) - 2))
    solve = solver.solve
    factors, _ = solver.factor(matrix)
    b = jnp.ones(factors.scales.size)
    if lanes:
        solve = jax.vmap(solve)
        factors, b = jax.tree.map(lambda x: jnp.stack([x, x]), (factors, b))
    text = jax.jit(solve).lower(factors, b).compile().as_text()
    inside_the_retry = "while/body/while"
    assert inside_the_retry in text
    assert inside_the_retry not in text[text.index("ENTRY") :]
