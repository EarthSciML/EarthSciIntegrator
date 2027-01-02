"""GMRES as the linear solver of a leaf (spec/methods.md §4.5), against NumPy and against plain
loops of the same algorithm.

The tolerances are those of `test_linear_krylov`.
"""

from dataclasses import replace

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
@pytest.mark.parametrize("transposed", [False, True])
def test_the_iterations_are_those_of_the_plain_algorithm(
    precond, restart, maxiter, transposed, rng
):
    """The preconditioner of a transposed system is the transposed one, applied on the right."""
    for whole in (scattered(rng, 30), grid(5, wind=0.4)):
        layout, entries = stored(whole)
        b = rng.normal(size=len(whole))
        solver = solver_of(layout, precond=precond, restart=restart, maxiter=maxiter)
        x, (count,), (converged,) = attempt(solver, entries, b, transposed=transposed)
        ilu = plain_ilu0(whole)
        expected = plain_gmres(
            whole.T if transposed else whole,
            b,
            (lambda v: v)
            if precond == "none"
            else (lambda v, ilu=ilu: plain_ilu0_solve(ilu, v, transposed=transposed)),
            RTOL * np.linalg.norm(b),
            restart=restart or 30,
            maxiter=maxiter or 300,
            by_residual=True,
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


def test_a_singular_matrix_has_not_converged():
    """With a row of zeros most systems have no solution. The vector that a full cycle has left is
    not zero but rounding, so the estimate of the residual becomes small. The residual does not."""
    matrices, sides = [], []
    for seed in range(50):
        rng = np.random.default_rng(seed)
        matrices.append(scattered(rng, 6))
        matrices[-1][2] = 0.0
        sides.append(rng.normal(size=6))
    layout, entries = in_cells(matrices)
    b = np.stack(sides, axis=-1)
    solver = solver_of(layout, precond="none")
    for transposed in (False, True):
        for own, right in zip(matrices, sides, strict=True):
            matrix = own.T if transposed else own
            rest = right - matrix @ np.linalg.lstsq(matrix, right)[0]
            assert np.linalg.norm(rest) > 1e-3 * np.linalg.norm(right)
        x, _, converged = attempt(solver, entries, b.ravel(), transposed=transposed)
        assert not any(converged) and np.all(np.isnan(x))


def test_a_residual_above_the_limit_starts_another_cycle():
    """The first pivot of ILU(0) is so small that the preconditioner takes away digits of the
    solution. The estimate of the residual does not notice."""
    found = 0
    for seed in range(8):
        rng = np.random.default_rng(seed)
        whole = 3 * np.eye(6) + np.eye(6, k=1) + np.eye(6, k=-1)
        whole[0, 0] = 1e-5
        layout, entries = stored(whole)
        b, solver = rng.normal(size=6), solver_of(layout)
        limit = RTOL * np.linalg.norm(b)
        (own,) = solver.solvers
        factors, _ = own.factor(jnp.asarray(entries))
        by_estimate = replace(own, by_residual=False).solve(factors, jnp.asarray(b), limit)
        assert by_estimate.converged
        x, (count,), (converged,) = attempt(solver, entries, b)
        assert converged and np.linalg.norm(b - whole @ x) <= 1.1 * limit
        rest = np.linalg.norm(b - whole @ np.asarray(by_estimate.x))
        if rest < 0.9 * limit:
            assert count == by_estimate.iterations
        elif rest > 1.1 * limit:
            found += 1
            assert count > by_estimate.iterations
            # Without iterations for another cycle the solve misses.
            short = solver_of(layout, maxiter=int(by_estimate.iterations))
            assert attempt(short, entries, b)[1:] == ([by_estimate.iterations], [False])
    assert found >= 3


def test_a_residual_is_tested_before_each_cycle():
    """The residual is small enough after a full cycle with the last iteration allowed, or at once:
    neither takes another iteration."""
    layout, entries = stored(np.diag([2.0, 2.0]))
    x, count, converged = attempt(
        solver_of(layout, precond="none", restart=1, maxiter=1), entries, np.ones(2)
    )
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
    # The two programs may fuse operations differently, so they agree to rounding.
    named, own, _ = attempt(solver_of(layout, precond=fallback, **options), entries, b)
    found, together, _ = attempt(rescued, entries, b)
    np.testing.assert_allclose(found, named, rtol=0, atol=1e-14 * np.max(np.abs(named)))
    assert together[0] == own[0] + attempt(alone, entries, b)[1][0]


def test_fallback_ilu_is_factored_only_on_a_miss(monkeypatch):
    layout, entries = stored(np.diag([2.0, 3.0]))
    solver = solver_of(layout, precond="none", fallback="bjacobi_ilu0", maxiter=1)
    ilu = type(solver.solvers[1].preconditioner)
    factor = ilu.factor
    calls = []

    def counted(self, matrix):
        calls.append(None)
        return factor(self, matrix)

    monkeypatch.setattr(ilu, "factor", counted)
    # Count executed calls, avoiding tracing of both branches of lax.cond.
    with jax.disable_jit():
        factors, _ = solver.factor(jnp.asarray(entries))
        solver.solve(factors, jnp.array([2.0, 0.0]))
        assert not calls
        solver.solve(factors, jnp.array([2.0, 3.0]))
        assert len(calls) == 1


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


def test_stencil_layout_uses_integer_deduplication(monkeypatch):
    from types import SimpleNamespace

    from earthsci_integrator.program.storage import by_entries

    def unexpected(*args, **kwargs):
        pytest.fail("comparison sort or binary search in layout construction")

    positions = np.arange(0, 200, 2)
    operator = SimpleNamespace(entries=(positions[::-1], positions[::-1] + 2))
    with monkeypatch.context() as patch:
        patch.setattr(np, "union1d", unexpected)
        patch.setattr(np, "searchsorted", unexpected)
        layout = by_entries(positions, [operator, operator])
    np.testing.assert_array_equal(layout.rows, np.arange(199) // 2)
    np.testing.assert_array_equal(layout.columns, (np.arange(199) + 1) // 2)


def test_leaf_product_uses_the_stored_order(monkeypatch):
    layout, entries = stored(grid(3))
    solver = solver_of(layout, precond="none")
    monkeypatch.setattr(np, "lexsort", lambda *args: pytest.fail("already ordered"))
    x, _, _ = attempt(solver, entries, np.ones(9))
    agrees(grid(3), np.ones(9), x)


def test_final_residual_needs_no_preconditioning(host_callbacks):
    from earthsci_integrator.kernels.linear.krylov import gmres

    calls = []

    def precondition(x):
        jax.debug.callback(calls.append, x)
        return x

    def solve(b):
        return gmres(lambda x: x, precondition, b, tolerance=1e-12, by_residual=True).x

    b = jnp.eye(2)
    np.testing.assert_array_equal(jax.jit(jax.vmap(solve))(b), b)
    jax.effects_barrier()
    assert len(calls) == 4  # One iteration and one correction per cell.


def test_tangent_preserves_sparse_blocks():
    from earthsci_integrator.conformance.adjoint_checks import _with_exact_tangent_of_solve

    layout, entries = in_cells([np.diag([2.0, 4.0])] * 100)
    solver = solver_of(layout, precond="none", rtol=0.5)
    matrix = jnp.asarray(entries)
    x = jnp.ones(200)

    def tangent(b):
        def solution(right):
            return _with_exact_tangent_of_solve(layout, solver, matrix, right, x)

        return jax.jvp(solution, (b,), (b,))[1]

    assert "f64[200,200]" not in str(jax.make_jaxpr(tangent)(x))
    np.testing.assert_allclose(tangent(x), np.repeat([0.5, 0.25], 100))


def test_finite_difference_of_a_stage_with_loose_gmres():
    from earthsci_integrator.conformance.adjoint_checks import _solved_to_rounding
    from earthsci_integrator.kernels.linearized import Linearized
    from earthsci_integrator.kernels.newton import Stage
    from earthsci_integrator.operators.interface import ok

    layout, entries = stored(np.diag([-1.0, -5.0]))
    solver = solver_of(layout, precond="none", rtol=0.6, maxiter=1)
    linear = Linearized(lambda u, t: ok(jnp.asarray(entries)), None, layout, solver)
    stage = Stage(jnp.zeros(2), 1.0, jnp.float64(0), jnp.float64(1), jnp.float64(1))

    def replay(p):
        def rhs(u, t):
            return ok(p + jnp.array([-1.0, -5.0]) * u)

        return _solved_to_rounding(rhs, linear, stage, jnp.zeros(2))

    delta = 1e-5
    difference = (replay(delta) - replay(-delta)) / (2 * delta)
    np.testing.assert_allclose(difference, [0.5, 1 / 6], rtol=1e-12)
