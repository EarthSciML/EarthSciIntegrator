"""GMRES as the linear solver of a leaf (spec/methods.md §4.5), against NumPy and against plain
loops of the same algorithm.

The tolerances are those of `test_linear_krylov`.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator.kernels.linear import make_solver
from earthsci_integrator.operators.interface import SparseBlockLayout
from earthsci_integrator.schedule import LinsolveSpec
from plain_krylov import plain_gmres, plain_ilu0, plain_ilu0_solve
from solver_checks import solutions
from test_linear_krylov import RTOL, agrees, grid, scattered, stored


def solver_of(layout, **options):
    return make_solver(LinsolveSpec(kind="gmres", **options), layout)


def attempt(solver, entries, b, *, transposed=False):
    factors, _ = solver.factor(jnp.asarray(entries))
    found = solver.attempt(factors, jnp.asarray(b), transposed=transposed)
    return np.asarray(found.x), found.iterations.tolist(), found.converged.tolist()


def in_cells(matrices):
    """Return the storage of one matrix per cell by the entries that any of them has."""
    whole = np.stack(matrices, axis=-1)
    size, _, cells = whole.shape
    rows, columns = np.nonzero(np.any(whole != 0, axis=-1) | np.eye(size, dtype=bool))
    return SparseBlockLayout(np.arange(size * cells), cells, rows, columns), whole[rows, columns]


@pytest.mark.parametrize("precond", ["none", "bjacobi_ilu0"])
def test_a_solve_and_its_transpose_agree_with_numpy(precond, rng):
    for whole in (scattered(rng, 40), grid(6, wind=0.7), np.array([[3.0]])):
        layout, entries = stored(whole)
        b = rng.normal(size=len(whole))
        x, y, usable = solutions(solver_of(layout, precond=precond), entries, b)
        assert np.all(usable)
        agrees(whole, b, x)
        agrees(whole.T, b, y)


@pytest.mark.parametrize("precond", ["none", "bjacobi_ilu0"])
@pytest.mark.parametrize(("restart", "maxiter"), [(None, None), (5, 400), (5, 12), (None, 3)])
def test_the_transposed_iterations_are_those_of_the_plain_algorithm(precond, restart, maxiter, rng):
    """The preconditioner is the transposed one, applied on the right."""
    for whole in (scattered(rng, 30), grid(5, wind=0.4)):
        layout, entries = stored(whole)
        b = rng.normal(size=len(whole))
        solver = solver_of(layout, precond=precond, restart=restart, maxiter=maxiter)
        x, (count,), (converged,) = attempt(solver, entries, b, transposed=True)
        ilu = plain_ilu0(whole)
        expected = plain_gmres(
            whole.T,
            b,
            (lambda v: v)
            if precond == "none"
            else (lambda v, ilu=ilu: plain_ilu0_solve(ilu, v, transposed=True)),
            RTOL * np.linalg.norm(b),
            restart=restart or 30,
            maxiter=maxiter or 300,
        )
        assert converged == expected.converged
        assert abs(count - expected.iterations) <= (1 if converged else 0)
        assert np.all(np.isfinite(x)) if converged else np.all(np.isnan(x))


def test_a_column_of_zeros_has_not_converged():
    """Nothing is left of the right-hand side in the least-squares problem of a zero matrix."""
    layout, _ = stored(np.zeros((3, 3)))
    solver = solver_of(layout, precond="none")
    x, count, converged = attempt(solver, np.zeros((3, 1)), np.ones(3))
    assert (count, converged) == ([1], [False]) and np.all(np.isnan(x))


def test_a_residual_is_tested_before_each_cycle():
    """The estimate of the residual reaches zero at the end of a full cycle, or a residual is small
    enough at once: neither takes another iteration."""
    layout, entries = stored(np.diag([2.0, 2.0]))
    x, count, converged = attempt(solver_of(layout, precond="none", restart=1), entries, np.ones(2))
    assert (count, converged) == ([1], [True])
    np.testing.assert_allclose(x, [0.5, 0.5], rtol=1e-15)
    loose = solver_of(layout, precond="none", rtol=1.0)
    assert attempt(loose, entries, np.ones(2))[1:] == ([0], [True])


@pytest.mark.parametrize(
    ("first", "fallback"), [("bjacobi_ilu0", "none"), ("none", "bjacobi_ilu0")]
)
def test_the_fallback_solves_what_the_first_preconditioner_does_not(first, fallback, rng):
    if first == "bjacobi_ilu0":
        whole = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])  # A zero pivot.
        options = {}
    else:
        whole, options = grid(6, wind=0.7), {"maxiter": 20}
    layout, entries = stored(whole)
    b = rng.normal(size=len(whole))
    alone = solver_of(layout, precond=first, **options)
    x, _, usable = solutions(alone, entries, b)
    assert not np.all(usable) or np.all(np.isnan(x))
    rescued = solver_of(layout, precond=first, fallback=fallback, **options)
    x, y, usable = solutions(rescued, entries, b)
    assert np.all(usable)
    agrees(whole, b, x)
    agrees(whole.T, b, y)
    # It starts from zero with all of its iterations: nothing of the first solve is in its result.
    named = attempt(solver_of(layout, precond=fallback, **options), entries, b)[0]
    np.testing.assert_array_equal(attempt(rescued, entries, b)[0], named)


def test_a_matrix_is_singular_if_no_preconditioner_can_be_used():
    layout, _ = stored(np.zeros((3, 3)))
    entries, b = np.zeros((3, 1)), np.ones(3)
    for fallback in (None, "bjacobi_ilu0"):
        assert not np.any(solutions(solver_of(layout, fallback=fallback), entries, b)[2])
    x, _, usable = solutions(solver_of(layout, fallback="none"), entries, b)
    assert np.all(usable) and np.all(np.isnan(x))


def test_each_cell_is_a_system_of_its_own(rng):
    """The cells need different numbers of iterations, and each gives what it gives alone: one is
    solved, one by its fallback alone, one by neither, and one has nothing to do."""
    easy, hard = np.diag(np.full(4, 2.0)), scattered(rng, 4, density=1.0)
    matrices = [easy, hard, np.zeros((4, 4)), hard]
    layout, entries = in_cells(matrices)
    b = rng.normal(size=(4, 4))
    b[:, 3] = 0.0
    solver = solver_of(layout, precond="none", fallback="bjacobi_ilu0", maxiter=2)
    for transposed in (False, True):
        x, count, converged = attempt(solver, entries, b.ravel(), transposed=transposed)
        x = x.reshape(4, 4)
        assert converged == [True, True, False, True]
        assert count[0] == 1 and count[1] == 2 + 1 and count[3] == 0
        assert np.all(np.isnan(x[:, 2])) and not np.any(x[:, 3])
        for cell in (0, 1):
            agrees(matrices[cell].T if transposed else matrices[cell], b[:, cell], x[:, cell])
    assert solver.factor(jnp.asarray(entries))[1].tolist() == [True] * 4


def test_the_options_are_those_of_the_specification():
    layout, _ = stored(grid(2))
    (made,) = solver_of(layout).solvers
    assert (made.restart, made.maxiter, made.rtol) == (30, 300, 1e-12)
    first, second = solver_of(
        layout, precond="none", fallback="bjacobi_ilu0", rtol=1e-3, restart=4, maxiter=9
    ).solvers
    for own in (first, second):
        assert (own.restart, own.maxiter, own.rtol) == (4, 9, 1e-3)
    assert type(first.preconditioner) is not type(second.preconditioner)
    tight = solver_of(layout, fallback="none", rtol=1e-3)
    assert [own.rtol for own in tight.at_most(0.01).solvers] == [1e-3, 1e-3]
    assert [own.rtol for own in tight.at_most(1e-6).solvers] == [1e-6, 1e-6]


def test_the_memory_of_a_cycle_does_not_grow_with_the_iterations():
    """The program holds the 30 vectors of a cycle, however many unknowns or iterations."""
    side = 12
    layout, entries = stored(grid(side))

    def shapes(**options):
        solver = solver_of(layout, precond="none", **options)

        def solve(matrix, b):
            factors, _ = solver.factor(matrix)
            return solver.solve(factors, b)

        return str(jax.make_jaxpr(solve)(entries, np.ones(side**2)))

    assert "f64[30,144]" in shapes() and "f64[300," not in shapes()
    assert shapes().replace("300", "_") == shapes(maxiter=5000).replace("5000", "_")
    assert "f64[200,144]" in shapes(restart=200, maxiter=200)
