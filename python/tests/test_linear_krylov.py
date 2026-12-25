"""GMRES and its preconditioners, against NumPy and against plain loops of the same algorithm.

A solve that converges leaves a residual of at most `rtol` times the right-hand side, so the
error of the solution is at most the condition number times that, relative to its own size. The
tests allow 10 times as much, since the residual that the iteration tracks is itself rounded.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator.kernels.linear import (
    GMRES,
    DiagonalPreconditioner,
    IncompleteLU,
    Unpreconditioned,
    make_solver,
)
from earthsci_integrator.kernels.linear.krylov import gmres
from earthsci_integrator.operators.interface import DenseLayout, SparseBlockLayout
from earthsci_integrator.schedule import LinsolveSpec
from plain_krylov import plain_gmres, plain_ilu0, plain_ilu0_solve
from solver_checks import operations, solutions

RTOL = 1e-12


def stored(whole, also=()):
    """Return the storage of a matrix by its entries that are not zero, and the entries."""
    keep = (whole != 0) | np.eye(len(whole), dtype=bool)
    for place in also:
        keep[place] = True
    rows, columns = np.nonzero(keep)
    layout = SparseBlockLayout(np.arange(len(whole)), 1, rows, columns)
    return layout, whole[rows, columns][:, None]


def scattered(rng, size, *, density=0.15, diagonal=4.0):
    """Return a matrix with entries in random places and a large diagonal."""
    whole = np.where(rng.random((size, size)) < density, rng.normal(size=(size, size)), 0.0)
    np.fill_diagonal(whole, diagonal + rng.random(size))
    return whole


def grid(side, wind=0.0):
    """Return the matrix of diffusion on a square grid, with a wind along one axis."""
    one = 2 * np.eye(side) - np.eye(side, k=1) - np.eye(side, k=-1)
    blown = np.eye(side) - np.eye(side, k=-1)
    return np.kron(one, np.eye(side)) + np.kron(np.eye(side), one + wind * blown)


def solver_of(layout, **options):
    return make_solver(LinsolveSpec(kind="gmres", **options), layout)


def agrees(whole, b, x, rtol=RTOL):
    expected = np.linalg.solve(whole, b)
    allowed = 10 * rtol * np.linalg.cond(whole) * np.linalg.norm(expected)
    assert np.linalg.norm(x - expected) <= allowed


@pytest.mark.parametrize("precond", ["none", "bjacobi_ilu0"])
@pytest.mark.parametrize("restart", [None, 7])
def test_a_solve_and_its_transpose_agree_with_numpy(precond, restart, rng):
    for whole in (scattered(rng, 40), grid(6, wind=0.7), np.array([[3.0]])):
        layout, entries = stored(whole)
        b = rng.normal(size=len(whole))
        solver = solver_of(layout, precond=precond, restart=restart, maxiter=1000)
        x, y, usable = solutions(solver, entries, b)
        assert np.all(usable)
        agrees(whole, b, x)
        agrees(whole.T, b, y)


def test_an_ill_conditioned_matrix(rng):
    """Rows of very different size, which ILU(0) takes away."""
    whole = np.diag(10.0 ** np.linspace(0, 9, 30)) @ scattered(rng, 30, diagonal=6.0)
    assert np.linalg.cond(whole) > 1e8
    layout, entries = stored(whole)
    b = whole @ rng.normal(size=30)
    x, y, usable = solutions(solver_of(layout), entries, b)
    assert np.all(usable)
    agrees(whole, b, x)
    agrees(whole.T, b, y)


def iterations(solver, whole, entries, b, *, transposed=False):
    factors, _ = solver.factor(jnp.asarray(entries))
    found = solver._iterate(
        factors,
        jnp.asarray(b),
        solver.rtol * np.linalg.norm(b),
        transposed=transposed,
        fallback=False,
    )
    return np.asarray(found.x), int(found.iterations), bool(found.converged)


@pytest.mark.parametrize("precond", ["none", "bjacobi_ilu0"])
@pytest.mark.parametrize(("restart", "maxiter"), [(None, None), (5, 400), (5, 12), (None, 3)])
@pytest.mark.parametrize("transposed", [False, True])
def test_the_iterations_are_those_of_the_plain_algorithm(
    precond, restart, maxiter, transposed, rng
):
    """The operations are the same but their sums are rounded in another order, which can move
    a stopping test that is met at the size of the rounding by one iteration."""
    for whole in (scattered(rng, 30), grid(5, wind=0.4)):
        layout, entries = stored(whole)
        b = rng.normal(size=len(whole))
        solver = solver_of(layout, precond=precond, restart=restart, maxiter=maxiter)
        x, count, converged = iterations(solver, whole, entries, b, transposed=transposed)
        ilu = plain_ilu0(whole)
        expected = plain_gmres(
            whole.T if transposed else whole,
            b,
            (lambda v: v)
            if precond == "none"
            else (lambda v, ilu=ilu: plain_ilu0_solve(ilu, v, transposed=transposed)),
            RTOL * np.linalg.norm(b),
            restart=restart,
            maxiter=maxiter,
        )
        assert abs(count - expected.iterations) <= (1 if expected.converged else 0)
        assert converged == expected.converged
        if count == expected.iterations:
            scale = np.linalg.norm(expected.x) * np.linalg.cond(whole)
            assert np.linalg.norm(x - expected.x) <= 10 * RTOL * scale


def test_a_matrix_that_needs_every_restart(rng):
    """A cyclic shift moves nothing towards the solution before the last vector of the space,
    so cycles that are shorter than the matrix never converge, and a full one does at its end."""
    whole = np.roll(np.eye(8), 1, axis=0)
    layout, entries = stored(whole)
    b = np.eye(8)[0]
    x, count, converged = iterations(solver_of(layout, precond="none"), whole, entries, b)
    assert (count, converged) == (8, True)
    np.testing.assert_allclose(x, np.linalg.solve(whole, b), atol=1e-15)
    short = solver_of(layout, precond="none", restart=4, maxiter=20)
    _, count, converged = iterations(short, whole, entries, b)
    assert (count, converged) == (20, False)
    # And one that converges a little in each of many cycles.
    whole = grid(6)
    layout, entries = stored(whole)
    b = rng.normal(size=36)
    slow = solver_of(layout, precond="none", restart=3, maxiter=1000)
    x, count, converged = iterations(slow, whole, entries, b)
    assert converged and count > 30 * 3
    agrees(whole, b, x)


def test_a_solve_that_does_not_converge_gives_nan(rng):
    layout, entries = stored(grid(5))
    b = rng.normal(size=25)
    solver = solver_of(layout, precond="none", maxiter=4)
    x, y, usable = solutions(solver, entries, b)
    assert np.all(usable)
    assert np.all(np.isnan(x)) and np.all(np.isnan(y))
    # The last iterate is there for a caller that wants it.
    x, count, converged = iterations(solver, None, entries, b)
    assert (count, converged) == (4, False) and np.all(np.isfinite(x))


def test_a_singular_matrix(rng):
    whole = scattered(rng, 6)
    whole[2] = 0.0
    layout, entries = stored(whole)
    b = rng.normal(size=6)
    _, _, usable = solutions(solver_of(layout), entries, b)
    assert not np.any(usable)
    x, _, usable = solutions(solver_of(layout, precond="none"), entries, b)
    assert np.all(usable) and np.all(np.isnan(x))


def test_numbers_that_are_not_finite_do_not_pass(rng):
    whole = scattered(rng, 6)
    layout, entries = stored(whole)
    b = rng.normal(size=6)
    for solver in (solver_of(layout), solver_of(layout, precond="none")):
        for broken, right in (
            (np.where(np.arange(len(entries))[:, None] == 1, np.nan, entries), b),
            (entries, np.where(np.arange(6) == 2, np.inf, b)),
        ):
            x, y, usable = solutions(solver, broken, right)
            assert not np.all(usable) or (np.all(np.isnan(x)) and np.all(np.isnan(y)))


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


def test_a_right_hand_side_of_zeros_takes_no_iterations():
    whole = grid(3)
    layout, entries = stored(whole)
    x, count, converged = iterations(solver_of(layout), whole, entries, np.zeros(9))
    assert (count, converged) == (0, True)
    assert not np.any(x)


# The incomplete factorization


def test_the_incomplete_factors_are_those_of_the_plain_algorithm(rng):
    """At 1e-13 of the largest element: the operations are the same, in another order."""
    for whole in (scattered(rng, 40, density=0.3, diagonal=8.0), grid(6, wind=1.0)):
        layout, entries = stored(whole)
        solver, plain = IncompleteLU(layout), plain_ilu0(whole)
        b = rng.normal(size=len(whole))
        x, y, usable = solutions(solver, entries, b)
        assert np.all(usable)
        for found, transposed in ((x, False), (y, True)):
            expected = plain_ilu0_solve(plain, b, transposed=transposed)
            np.testing.assert_allclose(found, expected, atol=1e-13 * np.max(np.abs(expected)))


def test_the_incomplete_factors_of_a_full_pattern_are_exact(rng):
    whole = rng.normal(size=(7, 7)) + 7 * np.eye(7)
    layout, entries = stored(whole)
    b = rng.normal(size=7)
    x, y, _ = solutions(IncompleteLU(layout), entries, b)
    np.testing.assert_allclose(x, np.linalg.solve(whole, b), rtol=1e-12)
    np.testing.assert_allclose(y, np.linalg.solve(whole.T, b), rtol=1e-12)


def test_the_steps_of_the_factorization_are_its_longest_chain():
    """The rows of a grid can be eliminated along its diagonals. The arrays of the steps hold
    at most about twice the operations."""
    layout, _ = stored(grid(12))
    solver = IncompleteLU(layout)
    for steps, chain, count in (
        (solver._elimination, 2 * 12, 2 * 12 * 11),
        (solver._lower, 2 * 12, 2 * 12 * 11),
    ):
        made, width = steps[0].shape
        assert made <= 2 * chain
        assert np.sum(steps[0] < len(layout.rows)) >= count
        assert made * width <= 2 * count + width


def test_the_diagonal_preconditioner_takes_one_for_a_zero():
    factors, usable = DiagonalPreconditioner().factor(jnp.array([[2.0, 1.0], [1.0, 0.0]]))
    assert np.all(usable)
    assert DiagonalPreconditioner().solve(factors, jnp.ones(2)).tolist() == [0.5, 1.0]


# The program


def test_the_program_does_not_grow_with_the_matrix_or_the_iterations():
    def size(side, **options):
        layout, entries = stored(grid(side))
        return operations(solver_of(layout, **options), entries.shape, side * side)

    assert size(4) == size(12)
    assert size(4, restart=2, maxiter=10) == size(4, restart=3, maxiter=10_000)


def test_lanes_stop_on_their_own(rng):
    """Lanes that need different numbers of iterations give what each gives alone, at the
    tolerance of the solve."""
    whole = grid(4, wind=0.3)
    layout, entries = stored(whole)
    scale = np.where(layout.rows == layout.columns, np.array([[1.0], [3.0], [50.0]]), 1.0)
    lanes = scale[..., None] * entries
    b = rng.normal(size=(3, 16))
    solver = solver_of(layout, precond="none")

    @jax.jit
    @jax.vmap
    def solve(entries, b):
        factors, _ = solver.factor(entries)
        return solver.approximate(factors, b, RTOL * jnp.linalg.norm(b))

    found = solve(lanes, b)
    assert len(set(found.iterations.tolist())) == 3
    for lane in range(3):
        own = np.zeros((16, 16))
        own[layout.rows, layout.columns] = lanes[lane, :, 0]
        agrees(own, b[lane], found.x[lane])


def test_the_solver_that_an_object_asks_for():
    layout, _ = stored(grid(3))
    made = solver_of(layout)
    assert isinstance(made.preconditioner, IncompleteLU)
    assert (made.restart, made.maxiter, made.rtol, made.fallback) == (None, None, 1e-12, None)
    made = solver_of(
        layout, precond="none", fallback="bjacobi_ilu0", rtol=1e-6, restart=4, maxiter=9
    )
    assert made.preconditioner == Unpreconditioned()
    assert isinstance(made.fallback, IncompleteLU)
    assert (made.restart, made.maxiter, made.rtol) == (4, 9, 1e-6)
    assert not made.factors_blocks
    assert GMRES(DenseLayout(np.arange(2)), DiagonalPreconditioner()).factors_blocks is False


def test_an_iteration_on_functions():
    """The kernel needs only the products, and says how it ended."""
    diagonal = jnp.array([1.0, 2.0, 4.0])
    found = gmres(lambda x: diagonal * x, lambda x: x, jnp.ones(3), tolerance=1e-13)
    np.testing.assert_allclose(found.x, 1 / diagonal, rtol=1e-13)
    assert (int(found.iterations), bool(found.converged)) == (3, True)
