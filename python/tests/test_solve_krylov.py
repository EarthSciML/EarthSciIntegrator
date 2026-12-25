"""Solve nodes whose linear systems are solved by iteration, against the same algorithm in plain
NumPy and against direct solves.

The plain runs make the same operations in another order, so the iterates differ by rounding
times the condition numbers of the systems, which are below 1e3: 1e-10 allows for a hundred
iterations. A run with another linear solver ends within the residual's tolerance of the same
root, times the norm of the inverse Jacobian, which is at most ten in these problems.
"""

import json
import subprocess
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import plain_solve as plain
from earthsci_integrator import load_plan, run
from earthsci_integrator.host import driver
from earthsci_integrator.host.tape import SolveRecord
from earthsci_integrator.operators.interface import DenseLayout
from earthsci_integrator.operators.toy import toy_problem
from earthsci_integrator.problem import RunOptions
from earthsci_integrator.schedule import (
    Converged,
    LinsolveSpec,
    Newton,
    PseudoTransient,
)
from plain_krylov import plain_forcing, plain_gmres, plain_ilu0, plain_ilu0_solve
from planner import PLANNER, needs_compiler, needs_planner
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
from test_solve_plans import FIXTURES

GMRES = LinsolveSpec(kind="gmres")
SIDE = 4


class Iterative(plain.Equations):
    """Equations whose linear systems are solved by GMRES. `krylov` holds the options of
    `gmres`, and `inexact` says that the tolerance is the forcing term."""

    def configure(self, precond="bjacobi_ilu0", rtol=1e-12, inexact=False, entries=None, **limits):
        self.precond, self.rtol, self.inexact = precond, rtol, inexact
        self.entries, self.limits, self.norms = entries, limits, []
        self.krylov_iterations = []
        return self

    def solve(self, matrix, held, b, on):
        norm = np.linalg.norm(b)
        relative = self.rtol
        if self.inexact:
            self.norms.append(norm)
            relative = plain_forcing(self.norms)[-1]
        known = np.where(held, b, 0.0)
        rest = np.where(held, 0.0, b - matrix @ known)
        own = np.where(held[:, None] | held[None, :], np.eye(self.size), matrix)
        found = plain_gmres(
            own, rest, self.preconditioner(own, held), relative * norm, **self.limits
        )
        self.krylov_iterations.append(found.iterations)
        return np.where(held, b, found.x)

    def preconditioner(self, matrix, held):
        if self.precond == "none":
            return lambda v: v
        if self.precond == "diagonal":
            diagonal = np.diagonal(matrix)
            return lambda v: v / np.where(diagonal == 0, 1.0, diagonal)
        if self.precond == "blocks":
            self.counts["factorizations"] += 1
            whole = np.zeros_like(matrix)
            for block in self.blocks:
                whole[np.ix_(block, block)] = matrix[np.ix_(block, block)]
            return lambda v: np.linalg.solve(whole, v)
        entries = self.entries
        if entries is not None:
            entries = entries & ~(held[:, None] & ~np.eye(self.size, dtype=bool))
        factors = plain_ilu0(matrix, entries)
        if factors is None:
            raise plain.Failed
        return lambda v: plain_ilu0_solve(factors, v)


def grid_matrix(wind=0.5):
    one = 2 * np.eye(SIDE) - np.eye(SIDE, k=1) - np.eye(SIDE, k=-1)
    blown = np.eye(SIDE) - np.eye(SIDE, k=-1)
    return np.kron(one, np.eye(SIDE)) + np.kron(np.eye(SIDE), one + wind * blown)


def grid_problem(**equations):
    """Diffusion on a square grid with a cubic loss and a source, whose ILU(0) is not exact."""
    matrix, source = grid_matrix(), 2.0 + 2.0 * np.cos(np.arange(SIDE**2))
    rows, columns = np.nonzero(matrix)
    return algebraic(
        lambda z, p: source - matrix @ z - 3.0 * z**3,
        lambda z, p: -matrix - jnp.diag(9.0 * z**2),
        np.full(SIDE**2, 0.2),
        layout=DenseLayout(np.arange(SIDE**2), pattern=(rows, columns)),
        **equations,
    )


BOX = {"lower": np.zeros(SIDE**2), "upper": np.full(SIDE**2, 0.7)}


def iterations_of(result):
    (record,) = (each for each in result.tape.records if isinstance(each, SolveRecord))
    return record.iterations


def compare(result, equations, z0, step, *, maxiter=100, tolerance=TOLERANCE):
    """Compare the root, the iterations and the work with a plain run."""
    z, iterations, _ = plain.solved(equations, z0, step, tolerance=tolerance, maxiter=maxiter)
    assert result.succeeded, result.failure
    assert iterations_of(result) == iterations
    np.testing.assert_allclose(result.final_state, z, rtol=0, atol=1e-10)
    assert_same_work(result, equations.counts)
    return z


@pytest.mark.parametrize(
    ("linesearch", "bounded"),
    # Between these bounds full steps do not converge, with any linear solver.
    [("none", False), ("backtracking", False), ("backtracking", True)],
)
@pytest.mark.parametrize("chord", [False, True])
@pytest.mark.parametrize(
    ("linsolve", "options", "inexact"),
    [
        (GMRES, {}, False),
        (
            LinsolveSpec(kind="gmres", precond="none", restart=5, maxiter=200),
            {"precond": "none", "restart": 5, "maxiter": 200},
            False,
        ),
        (LinsolveSpec(kind="gmres", rtol=1e-3), {"rtol": 1e-3}, False),
        (GMRES, {}, True),
        (DENSE, {"precond": "diagonal"}, True),
    ],
    ids=["ilu0", "restarted", "loose", "ilu0 inexact", "dense_lu inexact"],
)
def test_newton_takes_the_iterates_of_the_specification(
    linsolve, options, inexact, chord, linesearch, bounded
):
    problem = grid_problem(**({"bounds": {"z": (0.0, 0.7)}} if bounded else {}))
    result = solve(
        problem,
        iteration=Newton(inexact=inexact, chord=chord),
        linsolve=linsolve,
        linesearch=linesearch,
    )
    base = equations_of(problem, **(BOX if bounded else {}))
    equations = Iterative(
        base.residual, base.jacobian, base.size, base.lower, base.upper
    ).configure(inexact=inexact, entries=grid_matrix() != 0, **options)
    step = plain.newton(backtracking=linesearch == "backtracking", chord=chord)
    z = compare(result, equations, problem.u0, step)
    if "precond" in options:  # ILU(0) is nearly exact here.
        assert max(equations.krylov_iterations) > 1
    if bounded:
        assert np.any(z == 0.7) and np.any(z < 0.7)
    exact = solve(problem, iteration=Newton(chord=chord), linsolve=DENSE, linesearch=linesearch)
    np.testing.assert_allclose(z, exact.final_state, rtol=0, atol=20 * TOLERANCE)
    if linsolve is GMRES and not inexact:
        assert iterations_of(result) == iterations_of(exact)


@pytest.mark.parametrize("linsolve", [BLOCK, SPARSE], ids=lambda spec: spec.kind)
@pytest.mark.parametrize("scope", ["global", "block"])
def test_blocks_precondition_an_inexact_newton_step(linsolve, scope):
    """The blocks are the whole matrix here, so the first iteration of GMRES is exact."""
    toy = toy_problem("cubic_roots")
    result = solve(toy, iteration=Newton(inexact=True), linsolve=linsolve, step_scope=scope)
    base = equations_of(toy, by_cell=True, independent=False)
    equations = Iterative(base.residual, base.jacobian, base.size, blocks=base.blocks).configure(
        precond="blocks", inexact=True
    )
    z, iterations, _ = plain.solved(
        equations,
        toy.u0,
        plain.newton(),
        tolerance=TOLERANCE,
        maxiter=100,
        by_block=scope == "block",
    )
    assert result.succeeded and iterations_of(result) == iterations
    np.testing.assert_allclose(result.final_state, z, rtol=0, atol=1e-11)
    assert_same_work(result, equations.counts)


def test_pseudo_time_with_gmres():
    problem = grid_problem()
    result = solve(problem, iteration=PseudoTransient(dt0=0.1), linsolve=GMRES)
    base = equations_of(problem)
    equations = Iterative(base.residual, base.jacobian, base.size).configure(
        entries=grid_matrix() != 0
    )
    compare(result, equations, problem.u0, plain.pseudo_time(dt0=0.1))


def test_a_singular_preconditioner_fails_the_attempt():
    """ILU(0) of a matrix with a zero first pivot fails, although the matrix is regular."""
    matrix = np.array([[0.0, 1.0], [1.0, 0.0]])
    problem = algebraic(
        lambda z, p: 1.0 - matrix @ z, lambda z, p: jnp.asarray(-matrix), [0.0, 0.5]
    )
    failed = solve(problem, iteration=Newton(), linsolve=GMRES)
    assert failed.retcode == "SolveFailure"
    for linsolve, inexact in ((LinsolveSpec(kind="gmres", precond="none"), False), (DENSE, True)):
        made = solve(problem, iteration=Newton(inexact=inexact), linsolve=linsolve)
        assert made.succeeded
        np.testing.assert_allclose(made.final_state, [1.0, 1.0], rtol=1e-12)


def test_an_iterate_that_did_not_converge_is_a_step():
    """With one iteration of GMRES for each step, Newton's method converges slowly."""
    problem = grid_problem()
    linsolve = LinsolveSpec(kind="gmres", maxiter=1)
    result = solve(problem, iteration=Newton(), linsolve=linsolve)
    exact = solve(problem, iteration=Newton(), linsolve=DENSE)
    assert result.succeeded
    assert iterations_of(result) > iterations_of(exact)
    np.testing.assert_allclose(result.final_state, exact.final_state, rtol=0, atol=20 * TOLERANCE)


def test_a_shift_enters_the_matrix_that_gmres_solves():
    """One iteration solves (sigma I - G_z) s = G with sigma = c max |G| / (u - l)."""
    goal = np.array([1.0, 3.0])
    g = goal - 2.0 * 0.5
    expected = 0.5 + g / (2.0 * np.max(g) / 100.0 + 2.0)
    left = np.max(np.abs(goal - 2.0 * expected))
    problem = algebraic(
        lambda z, p: goal - 2.0 * z,
        lambda z, p: -2.0 * jnp.eye(2),
        [0.5, 0.5],
        bounds={"z": (-50.0, 50.0)},
    )
    result = solve(
        problem,
        iteration=Newton(shift=2.0),
        linsolve=GMRES,
        converged=Converged(residual=left * (1 + 1e-9)),
    )
    assert result.solves.iterations == 1
    np.testing.assert_allclose(result.final_state, expected, rtol=1e-11)


# Plans


def planned(directory, fixture, case, change=None):
    """Plan a fixture now, after `change(model, config)`, and run it."""
    source = FIXTURES / fixture
    config = json.loads((source / f"{case}.run.json").read_text())
    model = json.loads((source / config["model"]).read_text())
    if change is not None:
        change(model, config)
    config["model"] = "model.esm"
    (directory / "model.esm").write_text(json.dumps(model))
    (directory / "case.run.json").write_text(json.dumps(config))
    command = [PLANNER, directory / "case.run.json", directory / "plan"]
    made = subprocess.run(command, capture_output=True, text=True, check=False)
    assert made.returncode == 0, made.stderr
    return load_plan(directory / "plan", options=RunOptions(history=True)).spec


def variables(spec, name):
    (variable,) = (v for v in spec.problem.layout.variables if v.name == name)
    return slice(variable.offset, variable.offset + variable.size)


@needs_compiler
@needs_planner
@pytest.mark.parametrize(
    ("fixture", "case"),
    [
        ("toy_cubic_roots", "newton"),
        ("toy_cubic_roots", "ptc"),
        ("toy_box_lcp", "newton"),
        ("toy_box_lcp", "newton_inexact"),
        ("toy_phase_joint", "ptc"),
        ("toy_picard_roots", "picard"),
    ],
)
def test_a_plan_with_gmres_agrees_with_its_direct_solve(fixture, case, tmp_path):
    """1e-10 is the tolerance of the same comparison in the other implementations."""
    found = {}
    for name, linsolve in (
        ("direct", None),
        ("ilu0", {"gmres": {}}),
        ("none", {"gmres": {"precond": "none", "restart": 2}}),
    ):

        def change(model, config, linsolve=linsolve):
            if linsolve is not None:
                config["schedule"]["method"]["linsolve"] = linsolve

        (tmp_path / name).mkdir()
        result = run(planned(tmp_path / name, fixture, case, change))
        assert result.succeeded, result.failure
        found[name] = result.final_state
    for name in ("ilu0", "none"):
        np.testing.assert_allclose(found[name], found["direct"], rtol=1e-10, atol=1e-10)


@needs_compiler
@needs_planner
@pytest.mark.parametrize(
    ("newton", "linsolve"),
    [
        ({"inexact": True}, {"dense_lu": {}}),
        ({}, {"gmres": {"precond": "none", "rtol": 0.1}}),
    ],
    ids=["inexact", "gmres"],
)
def test_a_held_step_enters_the_right_hand_side(newton, linsolve, tmp_path):
    """The same case and numbers as in the tests of the other implementations. If the held step
    did not enter, the free row's residual would be about 9e-5."""

    def change(model, config):
        states = model["models"]["Box"]["variables"]
        states["z"]["lb"] = -1.0
        states["zmax"]["default"] = [1e-6, 1.0]
        states["a"]["default"] = [[1.0, 0.0], [100.0, 1.0]]
        states["b"]["default"] = [2e-6, 1e-5]
        config["schedule"]["sequence"][1]["method"] = {
            "newton": newton,
            "linsolve": linsolve,
            "linesearch": "none",
            "converged": {"residual": 9.5e-7},
            "maxiter": 1,
        }

    spec = planned(tmp_path, "box_held_step", "held_step", change)
    result = run(spec)
    assert result.succeeded, result.failure
    z = result.final_state[variables(spec, "Box.z")]
    assert z[0] == 1e-6
    assert abs(z[1] + 9e-5) < 1e-16


@needs_compiler
@needs_planner
def test_a_shift_with_gmres_is_one_for_all_unknowns(tmp_path):
    """The same case and numbers as in the tests of the other implementations."""

    def change(model, config):
        pair = model["models"]["Pair"]
        own = pair["variables"]
        own["z"] |= {"lb": 0.0, "ub": 1.0}
        own["z0"]["default"] = [0.5, 0.5]
        own["a"] = {"type": "parameter", "default": 0.125}
        own["c"]["default"] = [0.0625, 0.75]
        own["capacity"] = {"type": "unknown", "shape": ["cell"]}

        def at(name):
            return {"op": "index", "args": [name, "i"]}

        slope = {"op": "ifelse", "args": [{"op": "==", "args": ["i", 1]}, "a", 1.0]}
        pair["equations"][0]["lhs"]["expr"] = {
            "op": "-",
            "args": [{"op": "*", "args": [slope, at("z")]}, at("c")],
        }
        pair["equations"].append({"lhs": "capacity", "rhs": "z0"})
        config["schedule"]["method"] = {
            "relax": {"capacity": {"Pair.z": "Pair.capacity"}, "group": ["cell"]},
            "linsolve": {"gmres": {}},
            "converged": {"residual": 1e-12},
            "maxiter": 1,
            "recover": [{"method": {"newton": {"shift": 1.0}}}],
        }

    spec = planned(tmp_path, "block_steps", "newton_block", change)
    p = np.array(spec.problem.p)
    p[spec.problem.param_names.index("Pair.a")] = -0.125
    result = run(replace(spec, problem=replace(spec.problem, p=p)))
    assert result.succeeded, result.failure
    (record,) = (each for each in result.tape.records if isinstance(each, SolveRecord))
    assert record.recover == ("method",)
    np.testing.assert_allclose(
        result.final_state[variables(spec, "Pair.z")], [1.0, 0.75], rtol=1e-12
    )


# The program


@pytest.mark.parametrize("inexact", [False, True])
def test_the_program_does_not_depend_on_the_iterations(inexact, monkeypatch):
    """The program is traced and compiled once, and nothing leaves the device while it runs."""
    compile_segment = driver.compile_segment

    def guarded(*args, **options):
        program = compile_segment(*args, **options)

        def call(*args):
            with jax.transfer_guard("disallow_explicit"):
                return program(*args)

        return call

    monkeypatch.setattr(driver, "compile_segment", guarded)

    def traces(**options):
        problem, count = grid_problem(), 0
        operator = problem.operators["g"]
        value = operator.value

        def counted(*args):
            nonlocal count
            count += 1
            return value(*args)

        object.__setattr__(operator, "value", counted)
        linsolve = LinsolveSpec(kind="gmres", precond="none", **options)
        result = solve(problem, iteration=Newton(inexact=inexact), linsolve=linsolve)
        assert result.succeeded and result.compilations == 1
        return count, iterations_of(result)

    (few, short), (many, long) = traces(), traces(maxiter=2)
    assert few == many
    assert short < long
