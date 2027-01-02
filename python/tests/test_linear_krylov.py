"""GMRES and its preconditioners, against NumPy and against plain loops of the same algorithm.

A solve that meets its tolerance leaves a residual of at most `RTOL` times the right-hand side,
so the error of the solution is at most the condition number times that, relative to its own
size. The tests allow 10 times as much, since the residual that the iteration tracks is itself
rounded.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator.kernels.linear.block import BlockLU
from earthsci_integrator.kernels.linear.incomplete import IncompleteLU
from earthsci_integrator.kernels.linear.krylov import (
    GMRES,
    DiagonalPreconditioner,
    Unpreconditioned,
    gmres,
    two_norm,
)
from earthsci_integrator.kernels.linear.rows import product, product_transposed
from earthsci_integrator.operators.interface import (
    BlockDiagonalLayout,
    DenseLayout,
    SparseBlockLayout,
)
from earthsci_integrator.schedule import LinsolveSpec
from plain_krylov import plain_gmres, plain_ilu0, plain_ilu0_solve, plain_product, plain_total

RTOL = 1e-12


def stored(whole):
    """Return the storage of a matrix by its entries that are not zero, and the entries."""
    rows, columns = np.nonzero((whole != 0) | np.eye(len(whole), dtype=bool))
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
    return GMRES.of(LinsolveSpec(kind="gmres", **options), layout)


def solve(solver, matrix, b, rtol=RTOL):
    factors, usable = solver.factor(matrix)
    found = solver.solve(factors, b, rtol * jnp.linalg.norm(b))
    return found.x, found.iterations, usable


def solutions(solver, matrix, b):
    """Return the last iterate, the number of iterations and whether the factors are usable."""
    x, iterations, usable = jax.jit(solve, static_argnums=0)(solver, matrix, b)
    return np.asarray(x), int(iterations), bool(np.all(usable))


def agrees(whole, b, x):
    expected = np.linalg.solve(whole, b)
    allowed = 10 * RTOL * np.linalg.cond(whole) * np.linalg.norm(expected)
    assert np.linalg.norm(x - expected) <= allowed


@pytest.mark.parametrize("precond", ["none", "bjacobi_ilu0"])
@pytest.mark.parametrize("restart", [None, 7])
def test_a_solution_agrees_with_numpy(precond, restart, rng):
    for whole in (scattered(rng, 40), grid(6, wind=0.7), np.array([[3.0]])):
        layout, entries = stored(whole)
        b = rng.normal(size=len(whole))
        solver = solver_of(layout, precond=precond, restart=restart, maxiter=1000)
        x, _, usable = solutions(solver, entries, b)
        assert usable
        agrees(whole, b, x)


def test_an_ill_conditioned_matrix(rng):
    """Rows of very different size, which ILU(0) takes away."""
    whole = np.diag(10.0 ** np.linspace(0, 9, 30)) @ scattered(rng, 30, diagonal=6.0)
    assert np.linalg.cond(whole) > 1e8
    layout, entries = stored(whole)
    b = whole @ rng.normal(size=30)
    x, _, usable = solutions(solver_of(layout), entries, b)
    assert usable
    agrees(whole, b, x)


@pytest.mark.parametrize("precond", ["none", "bjacobi_ilu0"])
@pytest.mark.parametrize(("restart", "maxiter"), [(None, None), (5, 400), (5, 12), (None, 3)])
def test_the_iterations_are_those_of_the_plain_algorithm(precond, restart, maxiter, rng):
    """The sums are in the same order, but the triangular solves are not, and the compiler may
    fuse a multiplication with an addition. That can move a stopping test that is met at the size
    of the rounding by one iteration."""
    for whole in (scattered(rng, 30), grid(5, wind=0.4)):
        layout, entries = stored(whole)
        b = rng.normal(size=len(whole))
        solver = solver_of(layout, precond=precond, restart=restart, maxiter=maxiter)
        x, count, _ = solutions(solver, entries, b)
        ilu = plain_ilu0(whole)
        expected = plain_gmres(
            whole,
            b,
            (lambda v: v) if precond == "none" else (lambda v, ilu=ilu: plain_ilu0_solve(ilu, v)),
            RTOL * np.linalg.norm(b),
            restart=restart,
            maxiter=maxiter,
        )
        assert abs(count - expected.iterations) <= (1 if expected.converged else 0)
        if count == expected.iterations:
            scale = np.linalg.norm(expected.x) * np.linalg.cond(whole)
            assert np.linalg.norm(x - expected.x) <= 10 * RTOL * scale


def test_a_matrix_that_needs_every_restart(rng):
    """A cyclic shift moves nothing towards the solution before the last vector of the space,
    so cycles that are shorter than the matrix never converge, and a full one does at its end."""
    whole = np.roll(np.eye(8), 1, axis=0)
    layout, entries = stored(whole)
    b = np.eye(8)[0]
    x, count, _ = solutions(solver_of(layout, precond="none"), entries, b)
    assert count == 8
    np.testing.assert_allclose(x, np.linalg.solve(whole, b), atol=1e-15)
    short = solver_of(layout, precond="none", restart=4, maxiter=20)
    x, count, _ = solutions(short, entries, b)
    assert count == 20 and np.linalg.norm(b - whole @ x) >= 0.5
    # And one that converges a little in each of many cycles.
    whole = grid(6)
    layout, entries = stored(whole)
    b = rng.normal(size=36)
    slow = solver_of(layout, precond="none", restart=3, maxiter=1000)
    x, count, _ = solutions(slow, entries, b)
    assert 30 * 3 < count < 1000
    agrees(whole, b, x)


def test_a_singular_matrix_has_no_usable_factors(rng):
    whole = scattered(rng, 6)
    whole[2] = 0.0
    layout, entries = stored(whole)
    assert not solutions(solver_of(layout), entries, rng.normal(size=6))[2]


def test_numbers_that_are_not_finite_do_not_pass(rng):
    whole = scattered(rng, 6)
    layout, entries = stored(whole)
    b = rng.normal(size=6)
    for solver in (solver_of(layout), solver_of(layout, precond="none")):
        for broken, right in (
            (np.where(np.arange(len(entries))[:, None] == 1, np.nan, entries), b),
            (entries, np.where(np.arange(6) == 2, np.inf, b)),
        ):
            x, _, usable = solutions(solver, broken, right)
            assert not usable or np.any(np.isnan(x))


def test_a_right_hand_side_of_zeros_takes_no_iterations():
    layout, entries = stored(grid(3))
    x, count, _ = solutions(solver_of(layout), entries, np.zeros(9))
    assert count == 0 and not np.any(x)


# The incomplete factorization


def incomplete(layout, entries, b):
    solver = IncompleteLU(layout)
    factors, usable = solver.factor(jnp.asarray(entries))
    assert usable
    return solver.solve(factors, jnp.asarray(b))


def test_the_incomplete_factors_are_those_of_the_plain_algorithm(rng):
    """At 1e-13 of the largest element: the operations are the same, in another order."""
    for whole in (scattered(rng, 40, density=0.3, diagonal=8.0), grid(6, wind=1.0)):
        layout, entries = stored(whole)
        b = rng.normal(size=len(whole))
        expected = plain_ilu0_solve(plain_ilu0(whole), b)
        found = incomplete(layout, entries, b)
        np.testing.assert_allclose(found, expected, atol=1e-13 * np.max(np.abs(expected)))


def test_the_incomplete_factors_of_a_full_pattern_are_exact(rng):
    whole = rng.normal(size=(7, 7)) + 7 * np.eye(7)
    b = rng.normal(size=7)
    np.testing.assert_allclose(incomplete(*stored(whole), b), np.linalg.solve(whole, b), rtol=1e-12)


def test_the_steps_of_the_factorization_are_its_longest_chain():
    """The rows of a grid can be eliminated along its diagonals. The arrays of the steps hold
    at most about twice the operations."""
    layout, _ = stored(grid(12))
    solver = IncompleteLU(layout)
    chain, count = 2 * 12, 2 * 12 * 11
    for steps in (solver._elimination, solver._lower, solver._upper):
        made, width = steps[0].shape
        assert made <= 2 * chain
        assert np.sum(steps[0] < len(layout.rows)) >= count
        assert made * width <= 2 * count + width


def test_the_diagonal_preconditioner_takes_one_for_a_zero():
    factors, usable = DiagonalPreconditioner().factor(jnp.array([[2.0, 1.0], [1.0, 0.0]]))
    assert np.all(usable)
    assert DiagonalPreconditioner().solve(factors, jnp.ones(2)).tolist() == [0.5, 1.0]


# The program


def test_the_program_grows_only_with_the_levels_of_its_sums():
    """Four times the unknowns add two levels to each tree, and more iterations add nothing."""

    def size(side, **options):
        layout, entries = stored(grid(side))
        program = jax.jit(solve, static_argnums=0)
        lowered = program.lower(solver_of(layout, **options), entries, np.ones(side**2))
        return lowered.as_text().count(" = ")

    assert 0 < size(8) - size(4) == size(16) - size(8)
    assert size(4, restart=2, maxiter=10) == size(4, restart=3, maxiter=10_000)


def test_lanes_stop_on_their_own(rng):
    """Lanes that need different numbers of iterations are each solved to the tolerance."""
    whole = grid(4, wind=0.3)
    layout, entries = stored(whole)
    scale = np.where(layout.rows == layout.columns, np.array([[1.0], [3.0], [50.0]]), 1.0)
    lanes = scale[..., None] * entries
    b = rng.normal(size=(3, 16))
    solver = solver_of(layout, precond="none")
    x, iterations, _ = jax.jit(jax.vmap(lambda matrix, b: solve(solver, matrix, b)))(lanes, b)
    assert len(set(iterations.tolist())) == 3
    for lane in range(3):
        own = np.zeros((16, 16))
        own[layout.rows, layout.columns] = lanes[lane, :, 0]
        agrees(own, b[lane], x[lane])


def test_the_solver_that_an_object_asks_for():
    layout, _ = stored(grid(3))
    made = solver_of(layout)
    assert isinstance(made.preconditioner, IncompleteLU)
    assert (made.restart, made.maxiter, made.rtol) == (None, None, 1e-12)
    made = solver_of(layout, precond="none", rtol=1e-6, restart=4, maxiter=9)
    assert made.preconditioner == Unpreconditioned()
    assert (made.restart, made.maxiter, made.rtol) == (4, 9, 1e-6)
    assert not made.factors_blocks
    assert not GMRES(DenseLayout(np.arange(2)), DiagonalPreconditioner()).factors_blocks


def test_an_iteration_on_functions():
    """The kernel needs only the products."""
    diagonal = jnp.array([1.0, 2.0, 4.0])
    found = gmres(lambda x: diagonal * x, lambda x: x, jnp.ones(3), tolerance=1e-13)
    np.testing.assert_allclose(found.x, 1 / diagonal, rtol=1e-13)
    assert int(found.iterations) == 3


def test_ilu_reciprocal_multiplication_exposes_a_zero_pivot():
    whole = np.array([[10.0, 1.0], [3.0, 0.30000000000000004]])
    layout, entries = stored(whole)
    assert plain_ilu0(whole) is None
    _, usable = jax.jit(IncompleteLU(layout).factor)(entries)
    assert not usable


# The order of the sums


def short_numbers(rng, *shape):
    """Return numbers of very different size whose products are exact, so that a sum of products
    has the same bits whether or not the compiler fuses the multiplications with the additions."""
    return rng.integers(-(2**20), 2**20, shape) * 2.0 ** rng.integers(-20, 20, shape)


@pytest.mark.parametrize("size", [1, 2, 3, 7, 8, 9, 64, 65, 100, 1001])
def test_a_norm_is_a_balanced_tree(size, rng):
    """Bit for bit, and zeros after the last element do not change it."""
    x = short_numbers(rng, size)
    expected = np.sqrt(plain_total(x * x))
    assert float(jax.jit(two_norm)(x)) == expected
    assert float(jax.jit(two_norm)(np.append(x, np.zeros(37)))) == expected


@pytest.mark.parametrize("storage", ["entries", "shuffled entries", "dense", "blocks"])
def test_a_product_adds_each_row_as_a_balanced_tree(storage, rng):
    """Bit for bit, with rows from one term to all of them."""
    size = 150
    whole = np.where(rng.random((size, size)) < 0.1, short_numbers(rng, size, size), 0.0)
    whole[3], whole[:, 5], whole[7] = 1.0, 1.0, 0.0
    whole[3] *= short_numbers(rng, size)
    whole[:, 5] *= short_numbers(rng, size)
    x = short_numbers(rng, size)
    stores = np.ones((size, size), bool)
    if "entries" in storage:
        layout, entries = stored(whole)
        stores = (whole != 0) | np.eye(size, dtype=bool)
        if storage == "shuffled entries":
            order = rng.permutation(len(entries))
            entries = entries[order]
            layout = SparseBlockLayout(
                layout.positions, 1, layout.rows[order], layout.columns[order]
            )
    elif storage == "dense":
        layout, entries = DenseLayout(np.arange(size)), whole
    else:
        layout, entries = BlockDiagonalLayout(np.arange(size), 1, size), whole[:, :, None]
    for multiply, own, kept in (
        (product, whole, stores),
        (product_transposed, whole.T, stores.T),
    ):
        found = jax.jit(multiply, static_argnums=0)(layout, entries, x)
        expected = plain_product(own, x, kept)
        np.testing.assert_array_equal(found, expected)
        in_turn = [sum((row * x)[own_kept]) for row, own_kept in zip(own, kept, strict=True)]
        assert np.any(expected != in_turn)


def test_a_product_with_one_long_row_has_linear_workspace():
    """The other rows are not stored at the length of the longest."""
    size = 2000
    whole = np.eye(size)
    whole[0] = 1.0
    layout, entries = stored(whole)
    made = jax.make_jaxpr(lambda matrix, x: product(layout, matrix, x))(entries, np.ones(size))
    largest = max(variable.aval.size for line in made.eqns for variable in line.outvars)
    assert largest <= 8 * (size + len(entries))
    # Bound all reduction tables together, including those for later tree levels.
    cumulative = sum(table.size for table in made.consts if table.ndim == 2)
    assert cumulative <= 8 * (size + len(entries))


def test_unknowns_of_zero_after_the_last_do_not_change_a_solve(rng):
    """Two programs may fuse operations differently, so they agree to the rounding of a solve."""
    whole = scattered(rng, 37)
    padded = np.eye(60)
    padded[:37, :37] = whole
    b = rng.normal(size=37)
    for precond in ("none", "bjacobi_ilu0"):
        found = []
        for matrix, right in ((whole, b), (padded, np.append(b, np.zeros(23)))):
            layout, entries = stored(matrix)
            solver = solver_of(layout, precond=precond, maxiter=37)
            found.append(solutions(solver, entries, right))
        (x, count, _), (longer, same, _) = found
        assert count == same
        np.testing.assert_allclose(longer[:37], x, atol=1e-14 * np.linalg.cond(whole), rtol=0)
        assert not np.any(longer[37:])


def test_gmres_cancellation_in_tree_order():
    """The sum of the first row is 0 in this order, and 1 from left to right."""
    whole = np.eye(4)
    whole[0] = [1.0, 1e16, -1e16, 1.0]
    layout, entries = stored(whole)
    shuffled = SparseBlockLayout(layout.positions, 1, layout.rows[::-1], layout.columns[::-1])
    solver = solver_of(shuffled, precond="none", maxiter=1)
    b = np.ones(4)
    expected = plain_gmres(whole, b, lambda v: v, 0.0, maxiter=1)
    x, count, _ = solutions(solver, entries[::-1], b)
    assert count == expected.iterations
    np.testing.assert_allclose(x, expected.x, rtol=1e-14)


def test_exact_block_preconditioning_has_linear_workspace():
    def workspace(cells):
        solver = GMRES(BlockDiagonalLayout(np.arange(2 * cells), cells, 2), BlockLU())
        program = jax.jit(solve, static_argnums=0)
        compiled = program.lower(solver, np.ones((2, 2, cells)), np.ones(2 * cells)).compile()
        return compiled.memory_analysis().temp_size_in_bytes

    assert workspace(1024) <= 5 * workspace(256)
