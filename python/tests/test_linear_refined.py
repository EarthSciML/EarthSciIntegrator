"""Refinement of `block_lu`, and its factors in single precision, against NumPy."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator.errors import UnsupportedError
from earthsci_integrator.kernels.linear import (
    BlockLU,
    Refined,
    SinglePrecisionBlockLU,
    make_solver,
)
from earthsci_integrator.operators.interface import BlockDiagonalLayout
from earthsci_integrator.schedule import LinsolveSpec
from solver_checks import agree_with_numpy, same_in_lanes_and_loops, solutions

SIZE, CELLS = 5, 4
LAYOUT = BlockDiagonalLayout(np.arange(SIZE * CELLS), CELLS, SIZE)
SINGLE = np.finfo(np.float32).eps


def solver_of(refine, factors="f32", **options):
    spec = LinsolveSpec(kind="block_lu", refine=refine, **options)
    return make_solver(spec, LAYOUT, factors=factors)


def errors(whole, b, found, *, transposed=False):
    """Return the relative error of each cell in the largest norm, and its condition number."""
    made = []
    for c in range(CELLS):
        matrix = whole[..., c].T if transposed else whole[..., c]
        expected = np.linalg.solve(matrix, b[:, c])
        made.append(np.max(np.abs(found[:, c] - expected)) / np.max(np.abs(expected)))
    return np.array(made), np.array([np.linalg.cond(whole[..., c], np.inf) for c in range(CELLS)])


@pytest.fixture
def system(rng):
    whole = rng.normal(size=(SIZE, SIZE, CELLS)) + 4 * np.eye(SIZE)[..., None]
    return whole, rng.normal(size=(SIZE, CELLS))


def test_each_sweep_takes_away_a_part_of_the_error(system):
    """The error of a solve with factors in f32 is about its condition number times the spacing
    of f32, and every sweep multiplies it by as much again, down to the rounding of f64."""
    whole, b = system
    for sweeps in range(4):
        for transposed in (False, True):
            found = solutions(solver_of(sweeps), whole, b)[transposed]
            error, condition = errors(whole, b, found, transposed=transposed)
            factor = 10 * SIZE * condition * SINGLE
            double = 10 * SIZE * condition * np.finfo(float).eps
            assert np.all(error <= factor ** (sweeps + 1) + double)
            if sweeps == 0:
                assert np.all(error > 1e-10)


def test_three_sweeps_give_the_accuracy_of_f64(system):
    whole, b = system
    x, y, usable = solutions(solver_of(3), whole, b)
    assert np.all(usable)
    agree_with_numpy(whole, b, x, y)


def test_an_ill_conditioned_block(system):
    """Rows of very different size, some past the range of f32, which the scales take away."""
    whole, b = system
    sizes = 10.0 ** np.array([-60, -20, 0, 30, 70])
    whole, b = sizes[:, None, None] * whole, sizes[:, None] * b
    x, _, usable = solutions(solver_of(3), whole, b)
    assert np.all(usable)
    for c in range(CELLS):
        own = whole[..., c] / sizes[:, None]
        expected = np.linalg.solve(own, b[:, c] / sizes)
        np.testing.assert_allclose(x[:, c], expected, rtol=1e-12 * np.linalg.cond(own))


def test_a_block_beyond_the_reach_of_f32_does_not_converge(rng):
    """With a condition number above the inverse spacing of f32 the sweeps do not help."""
    size = 5
    matrix = 1.0 / (1.0 + np.arange(size)[:, None] + np.arange(size))
    matrix = matrix @ matrix  # Its condition number is above 1e10.
    whole = np.repeat(matrix[..., None], CELLS, axis=2)
    b = rng.normal(size=(size, CELLS))
    x, _, _ = solutions(solver_of(3), whole, b)
    x64, _, _ = solutions(solver_of(0, factors="f64"), whole, b)
    assert np.all(errors(whole, b, x)[0] > 1e-3)
    assert np.all(errors(whole, b, x64)[0] < 1e-3)


def test_a_singular_block_is_reported_alone(system):
    whole, b = system
    whole[1, :, 2] = 0.0
    x, y, usable = solutions(solver_of(3), whole, b)
    assert usable.tolist() == [True, True, False, True]
    agree_with_numpy(whole, b, x, y, cells=[0, 1, 3])


def test_right_hand_sides_past_the_range_of_f32(system):
    whole, b = system
    sizes = np.array([1e-200, 1e-50, 1e50, 1e200])
    x, y, _ = solutions(solver_of(3), whole, b * sizes)
    agree_with_numpy(whole, b, x / sizes, y / sizes)


def test_lanes_and_loops(rng):
    matrices = rng.normal(size=(3, SIZE, SIZE, CELLS)) + 6 * np.eye(SIZE)[..., None]
    same_in_lanes_and_loops(solver_of(3), matrices, rng.normal(size=(3, SIZE * CELLS)))


def test_the_factors_are_in_f32(system):
    factors, _ = SinglePrecisionBlockLU().factor(jnp.asarray(system[0]))
    assert factors.factors.lu.dtype == jnp.float32


def test_only_block_lu_is_refined_or_has_factors_in_f32():
    with pytest.raises(UnsupportedError, match=r"sparse_block_lu.*refinement"):
        make_solver(LinsolveSpec(kind="sparse_block_lu", refine=1), LAYOUT)
    with pytest.raises(UnsupportedError, match="factors in f32 of linsolve 'sparse_block_lu'"):
        make_solver(LinsolveSpec(kind="sparse_block_lu"), LAYOUT, factors="f32")
    with pytest.raises(UnsupportedError, match=r"refine above 0.*'block_lu'.*f64"):
        make_solver(LinsolveSpec(kind="block_lu", refine=1), LAYOUT)


def test_the_refined_solver_and_its_sweeps():
    solver = solver_of(2)
    assert isinstance(solver, Refined)
    assert (solver.solver, solver.sweeps) == (SinglePrecisionBlockLU(pivot=True), 2)
    assert solver_of(0) == SinglePrecisionBlockLU(pivot=True)
    assert solver_of(0, factors="f64") == BlockLU(pivot=True)


def test_every_solve_makes_all_of_its_sweeps(system):
    """A block whose solution is exact at once is solved as often as the others."""
    whole, b = system
    whole[..., 0] = np.eye(SIZE)

    def solves(sweeps):
        solver = solver_of(sweeps)

        def both(matrix, b):
            factors, _ = solver.factor(matrix)
            return solver.solve(factors, b), solver.solve_transposed(factors, b)

        return str(jax.make_jaxpr(both)(whole, b.ravel())).count("new_dtype=float32")

    counts = [solves(sweeps) for sweeps in range(4)]
    assert np.all(np.diff(counts) == counts[1] - counts[0]) and counts[1] > counts[0]
    # The sweeps are not in a loop that could end early.
    np.testing.assert_allclose(solutions(solver_of(3), whole, b)[0][:, 0], b[:, 0], rtol=1e-14)
