"""Each method of a `solve` node against the same iteration in plain NumPy.

A root is compared to 1e-12, relative to its largest element or 1: both runs make the same
iterations with matrices whose condition numbers are below 1e3, so they differ by rounding.
Iterations and evaluations are compared exactly.
"""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import plain_solve as plain
from earthsci_integrator.kernels import line_search
from earthsci_integrator.kernels.algebraic import Blocks, Box
from earthsci_integrator.operators.interface import (
    BlockDiagonalLayout,
    ok,
)
from earthsci_integrator.operators.toy import toy_problem
from earthsci_integrator.operators.toy_algebraic import ToyObserveds
from earthsci_integrator.parse_schedule import parse_node
from earthsci_integrator.schedule import (
    Converged,
    Newton,
    Picard,
    PseudoTransient,
    Relax,
    UnderrelaxFrozen,
)
from solve_cases import (
    BLOCK,
    DENSE,
    SPARSE,
    TOLERANCE,
    algebraic,
    assert_same_work,
    equations_of,
    solve,
)

ROOTS = {
    "cubic_roots": [0.6823278038280193, 1.0, 1.2134116627622296, 1.378796700129551],
    "box_lcp": [0.25, 0.0],
    "phase_joint": [1.0, 0.0, 0.0, 0.0, 1.0, 0.75],
    "picard_roots": [
        0.2367329038645632,
        0.4238537990697833,
        0.5673642266809228,
        0.6823278038280195,
    ],
    "picard_stiff": [1.1147471097045167, 1.5159802276928207, 1.787609408374904, 2.0],
}
INF = np.inf
BOUNDS = {
    "cubic_roots": (np.full(4, -INF), np.full(4, INF)),
    "box_lcp": (np.zeros(2), np.array([0.25, 10.0])),
    "phase_joint": (np.array([0.0] * 4 + [-INF] * 2), np.full(6, INF)),
}


def close(found, expected, rtol=1e-12):
    np.testing.assert_allclose(
        found, expected, rtol=0, atol=rtol * max(1.0, np.max(np.abs(expected)))
    )


def compare(result, equations, z0, step, **options):
    """Assert that a run made the plain iteration, and return the root."""
    options = {"tolerance": TOLERANCE, "maxiter": 100, **options}
    z, iterations, active = plain.solved(equations, z0, step, **options)
    assert result.succeeded, result.failure
    (record, _) = result.tape.records
    assert record.iterations == iterations
    close(result.final_state, z)
    np.testing.assert_array_equal(result.final_state, record.z)
    assert_same_work(result, equations.counts)
    found = {"lower": set(), "upper": set(), "degenerate": set()}
    for name, sets in record.active.items():
        offset = {"z": 0, "s": 0, "w": 4}[name]
        for bound, elements in vars(sets).items():
            found[bound] |= {offset + i for i in elements}
    for bound, expected in zip(("lower", "upper", "degenerate"), active, strict=True):
        assert found[bound] == set(np.flatnonzero(expected).tolist())
    return z


@pytest.mark.parametrize("scope", ["global", "block"])
@pytest.mark.parametrize("linesearch", ["none", "backtracking"])
@pytest.mark.parametrize("linsolve", [DENSE, BLOCK, SPARSE], ids=lambda spec: spec.kind)
@pytest.mark.parametrize("problem", ["cubic_roots", "phase_joint"])
def test_newton_takes_the_iterates_of_the_specification(problem, linsolve, linesearch, scope):
    toy = toy_problem(problem)
    lower, upper = BOUNDS[problem]
    # Newton's method leaves the region it converges in unless it starts near the solids.
    start = toy.u0 if problem == "cubic_roots" else np.array([0.9, 0.1, 0.1, 0.0, 1.1, 0.8])
    result = solve(
        _starting_at(toy, start),
        iteration=Newton(),
        linsolve=linsolve,
        linesearch=linesearch,
        step_scope=scope,
    )
    equations = equations_of(toy, by_cell=linsolve is not DENSE, lower=lower, upper=upper)
    step = plain.newton(backtracking=linesearch == "backtracking")
    z = compare(result, equations, start, step, by_block=scope == "block")
    close(z, ROOTS[problem], 1e-11)  # the tolerance of the residual, times the inverse Jacobian


def _starting_at(problem, u0):
    return replace(problem, u0=np.asarray(u0, float))


@pytest.mark.parametrize("linsolve", [DENSE, BLOCK], ids=lambda spec: spec.kind)
@pytest.mark.parametrize("scope", ["global", "block"])
@pytest.mark.parametrize(
    "options",
    [
        {"dt0": 1},
        {"dt0": 0.1, "growth": "uncapped"},
        {"dt0": 0.01, "growth": 4.0, "dt_min": 0.1},
    ],
    ids=["capped", "uncapped", "least step"],
)
def test_pseudo_time_takes_the_iterates_of_the_specification(options, scope, linsolve):
    toy = toy_problem("cubic_roots")
    node = parse_node({"solve": "g", "unknowns": ["z"], "method": {"ptc": options}})
    result = solve(toy, iteration=node.method.iteration, linsolve=linsolve, step_scope=scope)
    growth = options.get("growth", 2.0)
    step = plain.pseudo_time(
        dt0=float(options["dt0"]),
        growth=INF if growth == "uncapped" else growth,
        dt_min=options.get("dt_min", 0.0),
    )
    equations = equations_of(toy, by_cell=linsolve is BLOCK)
    z = compare(result, equations, toy.u0, step, by_block=scope == "block")
    close(z, ROOTS["cubic_roots"], 1e-11)


@pytest.mark.parametrize(
    "iteration, linesearch",
    [
        (Newton(), "none"),
        (Newton(), "backtracking"),
        (Newton(chord=True), "backtracking"),
        (PseudoTransient(dt0=0.1), "none"),
    ],
    ids=["newton", "backtracking", "chord", "ptc"],
)
@pytest.mark.parametrize("scale", [1.0, 0.125])
def test_a_solve_between_bounds_ends_at_them(iteration, linesearch, scale):
    toy = toy_problem("box_lcp")
    start = [0.1, 1.0]
    result = solve(
        _starting_at(toy, start),
        iteration=iteration,
        linesearch=linesearch,
        scale={"z": scale},
    )
    lower, upper = BOUNDS["box_lcp"]
    equations = equations_of(toy, lower=lower, upper=upper, scale=np.full(2, scale))
    if isinstance(iteration, Newton):
        step = plain.newton(backtracking=linesearch == "backtracking", chord=iteration.chord)
    else:
        step = plain.pseudo_time(dt0=0.1)
    compare(result, equations, np.array(start), step)
    np.testing.assert_array_equal(result.final_state, ROOTS["box_lcp"])


# Newton's method overshoots the root of the arctangent from further than 1.39 away.
def _arctangents(starts):
    size = len(starts)
    return algebraic(
        lambda z, p: -jnp.arctan(z - 0.5),
        lambda z, p: (-1.0 / (1.0 + (z - 0.5) ** 2))[None, None],
        starts,
        layout=BlockDiagonalLayout(np.arange(size), cells=size, block_size=1),
    )


@pytest.mark.parametrize("linsolve", [DENSE, BLOCK], ids=lambda spec: spec.kind)
@pytest.mark.parametrize("scope", ["global", "block"])
@pytest.mark.parametrize("chord", [False, True])
def test_a_line_search_damps_a_step_that_overshoots(chord, scope, linsolve):
    starts = [3.5, 0.6, -20.0]
    problem = _arctangents(starts)
    result = solve(
        problem,
        iteration=Newton(chord=chord),
        linesearch="backtracking",
        linsolve=linsolve,
        step_scope=scope,
    )
    equations = equations_of(problem, by_cell=linsolve is BLOCK)
    step = plain.newton(backtracking=True, chord=chord)
    compare(result, equations, np.array(starts), step, by_block=scope == "block")
    close(result.final_state, np.full(3, 0.5))
    assert result.solves.residuals > result.solves.iterations + 1
    if chord:
        assert result.solves.jacobians < result.solves.iterations

    undamped = solve(problem, iteration=Newton(), linsolve=linsolve)
    assert undamped.retcode == "SolveFailure"


def test_a_block_that_has_converged_keeps_its_iterate():
    """A cell that starts at its root is not moved, and one alone takes the same iterates."""
    problem = _arctangents([0.5, 3.5, 0.6])
    options = {"linsolve": BLOCK, "linesearch": "backtracking", "step_scope": "block"}
    together = solve(problem, iteration=Newton(), **options)
    assert together.final_state[0] == 0.5
    alone = solve(_arctangents([3.5]), iteration=Newton(), **options)
    close(together.final_state[1], alone.final_state[0], 1e-15)
    assert together.solves.iterations == alone.solves.iterations


def test_full_step_skips_bound_lengths(monkeypatch):
    z = jnp.zeros(2)
    step = jnp.ones(2)
    problem = line_search.Search(
        residual=lambda at: ok(step - at),
        box=Box(-step, step),
        scale=step,
        groups=Blocks.whole(2),
        separable=True,
        z=z,
        g=step,
        moving=step.astype(bool),
        held=z.astype(bool),
    )

    def unexpected(*args):
        pytest.fail("computed breakpoints before the ladder failed")

    monkeypatch.setattr(line_search, "_next_bound", unexpected)
    with jax.disable_jit():
        found = line_search.search(problem, step, None, bounded=True)
    assert found.evaluations == 1
    np.testing.assert_array_equal(found.z, step)


def valley():
    """Two unknowns whose rates depend almost only on 0.3 a + b, with the root at a = 0.

    A step runs along the valley of the merit, and every halved length fails. The length at
    which a reaches zero crosses it.
    """
    rate, loss = np.array([4.62, 1.0]), np.array([0.3, 0.0])
    slope = -rate[:, None] * np.array([0.3, 1.0]) - 1e-3 * np.eye(2)
    return algebraic(
        lambda z, p: rate * (0.5 - (0.3 * z[0] + z[1])) - loss - 1e-3 * z,
        lambda z, p: jnp.asarray(slope),
        [0.1, 0.1],
        bounds={"z": (0.0, 1.0)},
    )


def triple():
    """Three unknowns, the third the sum of the others, of which only the third is not zero.

    At the start all three are free and the matrix is singular.
    """
    alpha, beta = np.array([1.0, 0.0, 1.0]), np.array([0.0, 1.0, 1.0])
    loss = np.array([0.7, 0.8, 1.3])
    slope = -np.outer(alpha, [1.0, 0.0, 1.0]) - np.outer(beta, [0.0, 1.0, 1.0])
    return algebraic(
        lambda z, p: alpha * (1.0 - z[0] - z[2]) + beta * (1.0 - z[1] - z[2]) - loss,
        lambda z, p: jnp.asarray(slope),
        [0.0, 0.0, 0.0],
        bounds={"z": (0.0, 1.0)},
    )


@pytest.mark.parametrize(
    "problem, root, iterations",
    [(valley, [0.0, 0.5 / 1.001], 6), (triple, [0.0, 0.0, 0.35], 5)],
    ids=["valley", "triple"],
)
def test_a_shifted_search_makes_the_iterations_of_the_other_implementations(
    problem, root, iterations
):
    """The Rust and Julia tests of the same equations pin these numbers of iterations."""
    result = solve(problem(), iteration=Newton(shift=1.0), linesearch="backtracking", maxiter=50)
    assert result.tape.records[0].iterations == iterations
    close(result.final_state, root)


# Picard


def _frozen_step(omega=None):
    """Return the plain step of `picard_roots` with nu frozen, relaxed by `omega`."""
    kept = {}

    def jacobian(z, state):
        return np.diag(-(1.0 + z * z))

    if omega is None:
        return plain.newton(jacobian=jacobian)

    def relaxed(e, state):
        z, nu = state["z"], 1.0 + state["z"] ** 2
        bar = nu if "bar" not in kept else omega * nu + (1.0 - omega) * kept["bar"]
        e.counts["jacobians"] += 2 if "bar" in kept else 1
        kept["bar"] = bar
        g = state["g"] + (nu - bar) * z
        s = e.solve(np.diag(bar), np.zeros(4, bool), g, [True] * len(e.blocks))
        state["z"] = z + s
        state["g"] = e.g(state["z"])

    return relaxed


def _nu(z):
    return 1.0 + z * z


@pytest.mark.parametrize("linsolve", [DENSE, BLOCK], ids=lambda spec: spec.kind)
def test_picard_freezes_what_it_is_told_to(linsolve):
    toy = toy_problem("picard_roots")
    result = solve(toy, iteration=Picard(("nu",)), linsolve=linsolve)
    equations = equations_of(toy, by_cell=linsolve is BLOCK)
    z, iterations, _ = plain.solved(
        equations, toy.u0, _frozen_step(), tolerance=TOLERANCE, maxiter=100
    )
    # The values of nu are evaluated beside each Jacobian.
    assert_same_work(result, {**equations.counts, "observeds": iterations})
    close(result.final_state, z)
    close(z, ROOTS["picard_roots"], 1e-11)


@pytest.mark.parametrize("residual", [None, 1e-6])
@pytest.mark.parametrize("name", ["picard_roots", "picard_faces"])
def test_a_solve_stops_when_an_observed_does_not_change(name, residual):
    toy = toy_problem(name)
    slices = {"l1_by": "face", "l1_stride": 2, "l1_count": 2} if name == "picard_faces" else {}
    converged = Converged(residual=residual, rel_change="nu", tol=1e-10, **slices)
    result = solve(toy, iteration=Picard(("nu",)), converged=converged, linsolve=BLOCK)
    equations = equations_of(toy, by_cell=True)
    change = plain.Change(_nu, 1e-10, (2, 2) if slices else None)
    z, _, iterations = plain.attempt(
        equations,
        toy.u0,
        _frozen_step(),
        tolerance=INF if residual is None else residual,
        maxiter=100,
        change=change,
    )
    assert result.tape.records[0].iterations == iterations
    assert_same_work(result, equations.counts)
    close(result.final_state, z)


def test_picard_recovers_with_relaxed_observeds():
    toy = toy_problem("picard_stiff")
    result = solve(
        toy,
        iteration=Picard(("nu",)),
        linsolve=BLOCK,
        maxiter=40,
        recover=(UnderrelaxFrozen({"nu": 0.5}),),
    )
    equations = equations_of(toy, by_cell=True)
    options = {"tolerance": TOLERANCE, "maxiter": 40}
    with pytest.raises(plain.Failed):
        plain.solved(equations, toy.u0, _frozen_step(), **options)
    z, iterations, _ = plain.solved(equations, toy.u0, _frozen_step(0.5), **options)
    (recovery,) = result.recoveries
    assert (recovery.actions, recovery.iterations) == (("underrelax_frozen",), iterations)
    assert_same_work(result, {**equations.counts, "observeds": 40 + iterations})
    close(result.final_state, z)
    close(z, ROOTS["picard_stiff"], 1e-11)


# Relaxation

CELLS = BlockDiagonalLayout(np.arange(6), cells=3, block_size=2)
GOAL = np.array([1.0, 0.3, 0.0, 2.0, 0.5, 0.02])


def _salts(*, gives_residual=False, accuracy=1.0):
    """Six amounts in three cells that relax to GOAL, each with a capacity and a measure."""

    def value(z, p):
        return GOAL - z

    def observed(z, p):
        by_cell = z.reshape(2, 3)
        return {
            "capacity": 0.5 + 0.1 * z,
            "measure": accuracy * (GOAL - z) / jnp.maximum(1.0, z),
            "small": ((z < 0.05) & (GOAL < 0.05)).astype(float),
            "full": (by_cell[0] + by_cell[1] > 2.4).astype(float).repeat(2).reshape(3, 2).T.ravel(),
            "sum": jnp.sum(by_cell, axis=0),
        }

    observeds = ToyObserveds(
        sizes={"capacity": 6, "measure": 6, "small": 6, "full": 6, "sum": 3},
        values=observed,
        residual=(lambda z, p, _: value(z, p)) if gives_residual else None,
    )
    problem = algebraic(
        value,
        lambda z, p: jnp.zeros((2, 2, 3)),
        np.array([0.1, 0.9, 0.2, 3.0, 0.5, 0.4]),
        layout=CELLS,
        bounds={"z": (0.0, None)},
        observeds=observeds,
    )

    def plain_observeds(z):
        made = {name: np.asarray(x) for name, x in observed(z, None).items()}
        return made["capacity"], made["measure"], made["small"], made["full"]

    return problem, plain_observeds


@pytest.mark.parametrize("gives_residual", [False, True])
@pytest.mark.parametrize("maxiter, accept", [(200, False), (4, True)])
def test_relaxation_makes_the_passes_of_the_specification(gives_residual, maxiter, accept):
    problem, observeds = _salts(gives_residual=gives_residual)
    result = solve(
        problem,
        iteration=Relax(
            capacity={"z": "capacity"},
            measure={"z": "measure"},
            snap={"z": "small"},
            stop={"z": "full"},
        ),
        converged=Converged(residual=1e-2),
        linsolve=None,
        maxiter=maxiter,
        on_maxiter="accept" if accept else "fail",
    )
    equations = equations_of(problem, by_cell=True, lower=np.zeros(6))
    z, _, passes = plain.relax(
        equations,
        problem.u0,
        observeds,
        equations.blocks,
        tolerance=1e-2,
        maxiter=maxiter,
        accept=accept,
    )
    assert result.succeeded
    record = result.tape.records[0]
    assert record.iterations == passes
    close(result.final_state, z)
    assert np.all(z[[2, 5]] < 0.4)
    counts = dict(equations.counts)
    if gives_residual:
        del counts["residuals"]  # the same evaluation gives both
    assert_same_work(result, counts)
    at_bound = tuple(np.flatnonzero(z == 0).tolist())
    assert record.active == (
        {} if not at_bound else {"z": type(record.active["z"])(lower=at_bound)}
    )


def test_relaxation_without_a_measure_that_does_not_finish_fails():
    problem, _ = _salts()
    result = solve(
        problem,
        iteration=Relax(capacity={"z": "capacity"}),
        converged=Converged(residual=1e-14),
        linsolve=None,
        maxiter=3,
    )
    assert result.retcode == "SolveFailure"


# Shifted steps


@pytest.mark.parametrize("scope", ["global", "block"])
def test_a_shift_lets_newton_pass_a_singular_matrix(scope):
    """The two unknowns enter only by their sum, so no interior point has a unique root."""

    def value(z, p):
        excess = 1.0 - z[0] - z[1]
        return jnp.stack([excess, excess])

    problem = algebraic(
        value, lambda z, p: jnp.full((2, 2), -1.0), [0.2, 0.1], bounds={"z": (0.0, 1.0)}
    )
    plain_newton = solve(problem, iteration=Newton())
    assert plain_newton.retcode == "SolveFailure"
    shifted = solve(problem, iteration=Newton(shift=0.5), step_scope=scope)
    assert shifted.succeeded
    # The residual alone is determined, to the tolerance of the solve.
    assert abs(np.sum(shifted.final_state) - 1.0) <= TOLERANCE


def test_a_shifted_step_solves_the_specified_system():
    """One iteration solves (sigma I - G_z) s = G with sigma = c max |G| / (u - l)."""
    goal = np.array([1.0, 3.0])
    g = goal - 2.0 * 0.5
    sigma = 2.0 * np.max(g) / 100.0
    expected = 0.5 + g / (sigma + 2.0)
    left = np.max(np.abs(goal - 2.0 * expected))
    problem = algebraic(
        lambda z, p: goal - 2.0 * z,
        lambda z, p: -2.0 * jnp.eye(2),
        [0.5, 0.5],
        bounds={"z": (-50.0, 50.0)},
    )
    result = solve(
        problem, iteration=Newton(shift=2.0), converged=Converged(residual=left * (1 + 1e-9))
    )
    assert result.solves.iterations == 1
    close(result.final_state, expected)
