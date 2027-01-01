"""Pseudo-time steps limited to a share of the box, `ptc.step_limit` (spec/methods.md §15.4).

A root is compared with that of the same iteration in plain NumPy to 1e-12, relative to its
largest element or 1, since the two differ by rounding alone. Iterations and evaluations are
compared exactly.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import plain_solve as plain
from earthsci_integrator.kernels import iteration
from earthsci_integrator.operators.interface import BlockDiagonalLayout
from earthsci_integrator.schedule import (
    AlternateMethod,
    LinsolveSpec,
    Newton,
    PseudoTransient,
    Underrelax,
)
from solve_cases import BLOCK, DENSE, SPARSE, TOLERANCE, algebraic, equations_of, solve
from test_solve_failures import assert_recovered
from test_solve_methods import compare

GMRES = LinsolveSpec(kind="gmres")


def humps(cells=4, *, starts=None, bounds=(0.0, 1.0)):
    """In each cell a rate that falls through zero, rises through it and falls again.

    The roots of 5 (0.2 - z) (0.5 - z) (0.9 - z) are the same in all cells, whose rates differ.
    """
    rate = 5.0 * 10.0 ** np.arange(cells)

    def value(z, p):
        return rate * (0.2 - z) * (0.5 - z) * (0.9 - z)

    def derivative(z, p):
        a, b, c = 0.2 - z, 0.5 - z, 0.9 - z
        return (-rate * (a * b + a * c + b * c))[None, None]

    return algebraic(
        value,
        derivative,
        np.zeros(cells) if starts is None else starts,
        layout=BlockDiagonalLayout(np.arange(cells), cells=cells, block_size=1),
        bounds={"z": bounds},
    )


def ended(problem, *, scope="block", linsolve=BLOCK, scale=None, bounds=(0.0, 1.0), **options):
    """Return the unknowns of a run that made the plain iterations."""
    lower, upper = (np.full(problem.u0.size, x, float) for x in bounds)
    more = {} if scale is None else {"scale": {"z": scale}}
    result = solve(
        problem,
        iteration=PseudoTransient(**options),
        linsolve=linsolve,
        step_scope=scope,
        maxiter=200,
        **more,
    )
    equations = equations_of(
        problem,
        by_cell=linsolve in (BLOCK, SPARSE),
        lower=lower,
        upper=upper,
        scale=None if scale is None else np.full(problem.u0.size, scale),
    )
    step = plain.pseudo_time(**options)
    compare(result, equations, problem.u0, step, by_block=scope == "block", maxiter=200)
    return result.final_state


def test_nonsingular_steps_skip_the_matrix_scan(monkeypatch):
    scans = []
    finite = iteration.finite_blocks

    def counted(layout, matrix):
        jax.debug.callback(lambda: scans.append(True))
        return finite(layout, matrix)

    monkeypatch.setattr(iteration, "finite_blocks", counted)
    ended(humps(), step_limit=0.0625)
    jax.effects_barrier()
    assert not scans


@pytest.mark.parametrize("linsolve", [DENSE, BLOCK, SPARSE], ids=lambda spec: spec.kind)
@pytest.mark.parametrize("scope", ["global", "block"])
@pytest.mark.parametrize("limit", [1.0, 0.25, 0.0625])
def test_the_iterates_are_those_of_the_specification(limit, scope, linsolve):
    ended(humps(), scope=scope, linsolve=linsolve, step_limit=limit)


@pytest.mark.parametrize("scale", [0.01, 30.0])
def test_a_scale_changes_no_step_within_the_limit(scale):
    """Step 1 and the shift both have the scale, so a block of one unknown takes the same steps."""
    kept = ended(humps(), step_limit=0.0625)
    np.testing.assert_allclose(ended(humps(), step_limit=0.0625, scale=scale), kept, atol=1e-12)


def test_the_first_stable_root_is_found():
    """The solver without a limit passes it. Each root is exact but for the residual's tolerance
    of 1e-12, over the least slope of the rate, 1.05."""
    starts = [0.0, 0.0, 1.0, 0.49]
    limited = ended(humps(starts=starts), step_limit=0.0625)
    np.testing.assert_allclose(limited, [0.2, 0.2, 0.9, 0.2], rtol=0, atol=2e-12)


@pytest.mark.parametrize("scope", ["global", "block"])
def test_a_singular_block_takes_the_step_of_the_flow(scope):
    """The rate rises exactly as fast as the inverse of the longest step: G = 1 + 2 z at zero
    with a share of a half, where sigma = 1 / 0.5. The flow then moves z by a half."""
    problem = algebraic(
        lambda z, p: jnp.where(z < 0.5, 1.0 + 2.0 * z, 8.0 - 12.0 * z),
        lambda z, p: jnp.where(z < 0.5, 2.0, -12.0)[None, None],
        [0.0, 0.0],
        layout=BlockDiagonalLayout(np.arange(2), cells=2, block_size=1),
        bounds={"z": (0.0, 1.0)},
    )
    found = ended(problem, scope=scope, step_limit=0.5)
    np.testing.assert_allclose(found, 2.0 / 3.0, rtol=0, atol=1e-12)
    # A preconditioner that cannot be factored still fails the attempt.
    options = {"iteration": PseudoTransient(step_limit=0.5), "linsolve": GMRES}
    assert solve(problem, **options).retcode == "SolveFailure"


def test_an_infinite_jacobian_is_not_a_singular_block():
    problem = algebraic(
        lambda z, p: 1.0 - z,
        lambda z, p: jnp.full((1, 1), jnp.inf),
        [0.5],
        bounds={"z": (0.0, 1.0)},
    )
    assert solve(problem, iteration=PseudoTransient(step_limit=0.5)).retcode == "SolveFailure"


@pytest.mark.parametrize("bounds", [(None, None), (0.0, None), (0.0, 0.0)])
def test_without_a_finite_box_the_steps_are_those_without_a_limit(bounds):
    lower, upper = (
        default if x is None else x for x, default in zip(bounds, (-np.inf, np.inf), strict=True)
    )
    options = {"dt0": 0.1, "growth": 4.0, "dt_min": 0.05}
    problem = humps(starts=np.zeros(4), bounds=bounds)
    limited, free = (
        ended(problem, bounds=(lower, upper), step_limit=c, **options) for c in (0.125, None)
    )
    np.testing.assert_array_equal(limited, free)


def test_an_unknown_without_a_rate_is_moved_no_farther():
    """The first unknown starts with no rate, and the second moves it through the coupling."""
    problem = algebraic(
        lambda z, p: jnp.stack([-z[0] + 10.0 * z[1], 1.0 - z[1] - z[1] ** 3]),
        lambda z, p: jnp.array([[-1.0, 10.0], [0.0, 0.0]]).at[1, 1].set(-1.0 - 3.0 * z[1] ** 2),
        [0.0, 0.0],
        bounds={"z": (0.0, 20.0)},
    )
    options = {"scope": "global", "bounds": (0.0, 20.0), "step_limit": 0.02}
    found = ended(problem, linsolve=DENSE, **options)
    # The tolerance of the residual, times the inverse Jacobian.
    np.testing.assert_allclose(found, [6.823278038280193, 0.6823278038280193], rtol=1e-11)
    # The systems of GMRES have the same solutions, to its tolerance of 1e-12.
    limited = PseudoTransient(step_limit=0.02)
    other = solve(problem, iteration=limited, linsolve=GMRES, maxiter=200)
    np.testing.assert_allclose(other.final_state, found, rtol=1e-11)


def test_a_failed_solve_recovers_with_limited_steps():
    problem = humps(1, starts=[0.45])
    limited = PseudoTransient(step_limit=0.0625)
    recover = (Underrelax(0.5), AlternateMethod(iteration=limited, linesearch="none", maxiter=60))
    result = solve(problem, iteration=Newton(), maxiter=1, recover=recover)
    equations = equations_of(problem, lower=np.zeros(1), upper=np.ones(1))
    for step in (plain.newton(), plain.newton(omega=0.5)):
        with pytest.raises(plain.Failed):
            plain.solved(equations, problem.u0, step, tolerance=TOLERANCE, maxiter=1)
    z, iterations, _ = plain.solved(
        equations, problem.u0, plain.pseudo_time(step_limit=0.0625), tolerance=TOLERANCE, maxiter=60
    )
    assert_recovered(result, z, iterations, equations.counts, ("underrelax", "method"))
