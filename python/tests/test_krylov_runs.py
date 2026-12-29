"""Leaves whose linear systems are solved by iteration, or with refined factors, against runs with
a dense matrix.

The matrices have condition numbers below 1e4 in these runs. A solution that leaves a residual of
`rtol` has an error of at most the condition number times that, and mostly far less, since the
right-hand sides are not the worst ones. The states after four steps are compared at 100 times
`rtol`. The error estimates change by as little, so the numbers of steps are equal.
"""

from dataclasses import replace
from functools import cache

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator import gradient, run
from earthsci_integrator.conformance.adjoint_checks import dot_product_mismatch
from earthsci_integrator.host import driver
from earthsci_integrator.kernels.linear import (
    LeafGMRES,
    Refined,
    Reordered,
    SinglePrecisionBlockLU,
)
from earthsci_integrator.operators.interface import BlockDiagonalLayout, ok
from earthsci_integrator.problem import Problem, StateLayout
from earthsci_integrator.program.forcing import ForcingEpochs
from earthsci_integrator.program.linearization import build_linearization
from earthsci_integrator.schedule import (
    Control,
    ImexPartition,
    LinsolveSpec,
    PrecisionRoles,
    SequenceNode,
    walk,
)
from earthsci_integrator.tableau import tableau
from hand_built import Formula, context_of, leaf
from plain_adjoint import differentiating, differs, with_products
from plain_run import spec_of
from planner import needs_compiler, needs_planner
from structured_operators import CELLS, SPECIES
from test_adjoint_solvers import OBSERVED
from test_solve_krylov import planned
from test_structured_runs import METHODS, PROBLEMS, node_of

RTOL = 1e-12
GMRES_ILU0 = LinsolveSpec(kind="gmres")
RESTARTED = LinsolveSpec(kind="gmres", precond="none", restart=8, maxiter=500)
REFINED = LinsolveSpec(kind="block_lu", refine=3)
DENSE = LinsolveSpec(kind="dense_lu")
COUNTS = ("accepted", "rejected", "rhs_calls", "jacobians", "factorizations")
ANY_MATRIX = [
    alg for alg in METHODS if alg == "Rosenbrock23" or tableau(alg).family != "rosenbrock"
]
"""The methods that keep their order with factors that are not exact, so that they may have
them in f32."""


def spec_for(name, alg, linsolve, *, factors="f64", products=False, steps=4, **options):
    problem = PROBLEMS[name]()
    node = replace(node_of(name, linsolve.kind, alg, **options), linsolve=linsolve)
    if products:
        for operator in problem.operators.values():
            with_products(operator)
    end = steps * (node.dt or 0.005)
    spec = spec_of(problem, node, (0.0, end), end)
    precision = {} if factors == "f64" else {"root": PrecisionRoles(factors=factors)}
    return replace(spec, config=replace(spec.config, precision=precision))


@cache
def dense_run(name, alg):
    return run(spec_for(name, alg, DENSE))


def assert_agree(found, dense, rtol, counts=COUNTS):
    assert found.succeeded and dense.succeeded
    np.testing.assert_allclose(found.states[-1], dense.states[-1], rtol=rtol)
    for count in counts:
        assert getattr(found, count) == getattr(dense, count)


@pytest.mark.parametrize("alg", METHODS)
@pytest.mark.parametrize("name", ["column with a pool", "cells"])
def test_a_stiff_run_with_gmres_agrees_with_a_dense_one(name, alg):
    assert_agree(run(spec_for(name, alg, GMRES_ILU0)), dense_run(name, alg), 100 * RTOL)


@pytest.mark.parametrize("alg", ["Rodas4", "TRBDF2", "Theta", "IMEXEuler"])
@pytest.mark.parametrize("rtol", [1e-12, 1e-8])
def test_a_run_without_a_preconditioner_agrees_to_its_tolerance(rtol, alg):
    """An implicit stage is solved until its own test is met, so another number of evaluations
    may be needed when its systems are solved less well."""
    found = run(spec_for("column", alg, replace(RESTARTED, rtol=rtol)))
    assert_agree(found, dense_run("column", alg), 100 * rtol, ("accepted", "rejected"))


@pytest.mark.parametrize("alg", ANY_MATRIX)
def test_a_run_with_refined_factors_agrees_with_a_dense_one(alg):
    """Three sweeps with factors in f32 reach the rounding of f64: each takes away a factor of the
    condition number times 6e-8."""
    found = run(spec_for("cells", alg, REFINED, factors="f32"))
    assert_agree(found, dense_run("cells", alg), 1e-10)


@pytest.mark.parametrize("alg", ["Rosenbrock23", "TRBDF2"])
def test_steps_that_the_leaf_chooses(alg):
    options = {"dt": None, "control": Control(abstol=1e-6, reltol=1e-6), "steps": 40}
    dense = run(spec_for("cells", alg, DENSE, **options))
    assert dense.accepted > 4
    for linsolve, factors in ((GMRES_ILU0, "f64"), (REFINED, "f32")):
        found = run(spec_for("cells", alg, linsolve, factors=factors, **options))
        # A step size is a small power of an error estimate, which cancels most of its digits.
        assert_agree(found, dense, 1e-8, ("accepted", "rejected"))


def test_a_system_that_is_not_solved_rejects_the_step():
    """A shorter step makes the matrix easier, so a leaf that chooses its steps goes on, and one
    that does not fails."""
    linsolve = LinsolveSpec(kind="gmres", precond="none", maxiter=6, rtol=1e-10)
    fixed = run(spec_for("column", "Rodas4", linsolve, dt=0.05))
    assert not fixed.succeeded
    options = {"dt": None, "steps": 1}
    control = Control(abstol=1e-3, reltol=1e-3, dt0=0.005)
    found = run(spec_for("column", "Rodas4", linsolve, control=control, **options))
    dense = run(spec_for("column", "Rodas4", DENSE, control=control, **options))
    assert found.succeeded and found.rejected > dense.rejected
    np.testing.assert_allclose(found.states[-1], dense.states[-1], rtol=1e-2)


def test_a_fallback_rescues_a_run():
    linsolve = LinsolveSpec(kind="gmres", precond="none", maxiter=3)
    assert not run(spec_for("cells", "Rodas4", linsolve)).succeeded
    rescued = run(spec_for("cells", "Rodas4", replace(linsolve, fallback="bjacobi_ilu0")))
    # The matrix has an arrow in each cell, whose tip comes last, so its ILU(0) is exact.
    assert_agree(rescued, dense_run("cells", "Rodas4"), 100 * RTOL)


# Gradients

GRADIENTS = ["Rosenbrock23", "Rodas4", "TRBDF2", "Theta", "IMEXEuler"]


@cache
def dense_gradient(name, alg):
    return gradient(differentiated(name, alg, DENSE)).u0


def differentiated(name, alg, linsolve, factors="f64"):
    spec = spec_for(name, alg, linsolve, factors=factors, products=True)
    return differentiating(spec, OBSERVED[name], wrt=("u0",))


@pytest.mark.parametrize(
    ("name", "linsolve", "factors", "alg"),
    [
        pytest.param(name, linsolve, factors, alg, id=f"{label}-{alg}")
        for label, name, linsolve, factors in (
            ("ilu0", "column", GMRES_ILU0, "f64"),
            ("restarted", "column", RESTARTED, "f64"),
            ("f32", "cells", REFINED, "f32"),
        )
        for alg in GRADIENTS
        if factors == "f64" or alg in ANY_MATRIX
    ],
)
def test_a_gradient_agrees_with_that_of_a_dense_run(name, linsolve, factors, alg):
    """The transposed solves have the tolerance of the others."""
    made = gradient(differentiated(name, alg, linsolve, factors)).u0
    assert differs(made, dense_gradient(name, alg)) <= 100 * RTOL


def test_a_gradient_with_states_that_only_an_explicit_operator_advances():
    """The matrix has no block for them, and neither has the test of the residual."""
    cells = 3
    rates = np.linspace(1.0, 4.0, cells)

    def reaction(u, p, t):
        x, y = u.reshape(3, cells)[:2]
        return jnp.concatenate([rates * (y - x) - x * y, x * y - y])

    def growth(u, p, t):
        x, _, z = u.reshape(3, cells)
        return x * z

    def jac(u, p, t, forcing):
        x, y = u.reshape(3, cells)[:2]
        rows = [[-rates - y, rates - x], [y, x - 1.0]]
        return ok(jnp.array(rows))

    implicit = Formula("reaction", np.arange(2 * cells), reaction)
    implicit.layout = BlockDiagonalLayout(np.arange(2 * cells), cells=cells, block_size=2)
    implicit.jac = jac
    problem = Problem(
        name="tracer",
        layout=StateLayout.of({name: (cells,) for name in "xyz"}),
        u0=np.linspace(0.5, 1.5, 3 * cells),
        param_names=(),
        p=np.zeros(0),
        tspan=(0.0, 0.4),
        operators={
            "reaction": with_products(implicit),
            "growth": with_products(Formula("growth", 2 * cells + np.arange(cells), growth)),
        },
    )
    for operator in problem.operators.values():
        operator.reads = np.arange(3 * cells)

    def spec(linsolve, factors):
        partition = ImexPartition(("growth",), ("reaction",))
        options = {"alg": "IMEXEuler", "dt": 0.1, "linsolve": linsolve, "imex": partition}
        node = leaf("root", "reaction", "growth", **options)
        made = differentiating(spec_of(problem, node, (0.0, 0.4), 0.4), "z", wrt=("u0",))
        roles = {"root": PrecisionRoles(factors=factors)}
        return replace(made, config=replace(made.config, precision=roles))

    refined = spec(LinsolveSpec(kind="block_lu", refine=2), "f32")
    found = gradient(refined)
    assert differs(found.u0, gradient(spec(DENSE, "f64")).u0) <= 1e-10
    mismatch = dot_product_mismatch(refined, found)
    assert max(mismatch.macro_step, mismatch.whole_run) <= 1e-12


@pytest.mark.parametrize("alg", ["Rodas4", "TRBDF2"])
@pytest.mark.parametrize("rtol", [1e-12, 1e-8])
def test_the_dot_product_identity_holds_to_the_tolerance_of_the_solves(rtol, alg):
    """The limit is that of spec/adjoint.md §7.1."""
    spec = differentiated("column", alg, replace(RESTARTED, rtol=rtol))
    mismatch = dot_product_mismatch(spec, gradient(spec))
    assert mismatch.macro_steps == 4
    assert max(mismatch.macro_step, mismatch.whole_run) <= max(100 * rtol, 1e-12)


def test_the_dot_product_identity_with_refined_factors():
    spec = differentiated("cells", "Rosenbrock23", REFINED, "f32")
    mismatch = dot_product_mismatch(spec, gradient(spec))
    assert max(mismatch.macro_step, mismatch.whole_run) <= 1e-12


# The program


def test_the_program_does_not_depend_on_the_steps_or_the_iterations(monkeypatch):
    """The program is traced and compiled once, and nothing leaves the device while it runs."""
    compile_segment = driver.compile_segment

    def guarded(*args, **options):
        program = compile_segment(*args, **options)

        def call(*args):
            with jax.transfer_guard("disallow_explicit"):
                return program(*args)

        return call

    monkeypatch.setattr(driver, "compile_segment", guarded)

    def traces(steps, **options):
        spec = spec_for("column", "Rodas4", replace(RESTARTED, **options), steps=steps)
        node = SequenceNode(id="top", children=(spec.config.schedule,))
        spec = replace(spec, config=replace(spec.config, schedule=node))
        operator, count = spec.problem.operators["mixing"], 0
        rhs = operator.rhs

        def counted(*args):
            nonlocal count
            count += 1
            return rhs(*args)

        operator.rhs = counted
        result = run(spec)
        assert result.succeeded and result.compilations == 1
        return count

    assert traces(1) == traces(50) == traces(5, rtol=1e-6) == traces(5, maxiter=5000)


# Which solver a leaf gets


def test_the_storage_and_the_solver_of_each_kind():
    def solver_of(name, linsolve, factors="f64"):
        problem = PROBLEMS[name]()
        node = replace(node_of(name, linsolve.kind, "Rosenbrock23"), linsolve=linsolve)
        precision = {"root": PrecisionRoles(factors=factors)}
        context = context_of(problem, node, precision=precision)
        return build_linearization(node, context, np.arange(problem.u0.size))

    made = solver_of("cells", GMRES_ILU0)
    # Each species joins itself and the state it reacts with, which joins all.
    assert made.layout.shape == ((SPECIES + 1 + 2 * SPECIES) * CELLS, 1)
    assert isinstance(made.solver, LeafGMRES)
    rows, columns = made.layout.rows, made.layout.columns
    assert np.all(np.diff(rows * made.layout.block_size + columns) > 0)

    made = solver_of("cells", REFINED, "f32")
    assert isinstance(made.solver, Reordered)
    assert isinstance(made.solver.solver, Refined)
    assert made.solver.solver.solver == SinglePrecisionBlockLU(pivot=True)


def test_the_entries_hold_the_jacobian():
    problem = PROBLEMS["column with a pool"]()
    u, place = jnp.asarray(problem.u0), lambda states: states
    found = {}
    for kind in ("dense_lu", "gmres"):
        node = node_of("column with a pool", kind, "Rodas4")
        made = build_linearization(node, context_of(problem, node), np.arange(u.size))
        found[kind] = (
            made.at_step(place, jnp.zeros(0), ForcingEpochs(())).jac(u, 0.1).value,
            made.layout,
        )
    (dense, _), (entries, layout) = found["dense_lu"], found["gmres"]
    whole = np.zeros(dense.shape)
    whole[layout.rows, layout.columns] = entries[:, 0]
    np.testing.assert_allclose(whole, dense, rtol=1e-14)


# Plans


def leaves(value):
    """Yield every leaf of a run configuration that names a linear solver or could."""
    if isinstance(value, dict):
        if value.get("alg") in ("Rodas4", "auto"):
            yield value
        value = list(value.values())
    for each in value if isinstance(value, list) else ():
        yield from leaves(each)


def planned_with(directory, fixture, case, linsolve, *, alg=None, factors=None):
    """Plan a fixture whose implicit leaf has another solver. Its steps are the same for all
    cells, because this runtime has no other scope."""

    def change(model, config):
        (own,) = leaves(config["schedule"])
        own.pop("linsolve", None)
        own["id"] = "implicit"
        own.setdefault("control", {})["dt_scope"] = "global"
        if linsolve is not None:
            own["linsolve"] = linsolve
        if alg is not None:
            own["alg"] = alg
        if factors is not None:
            config["precision"] = {"implicit": {"factors": factors}}

    name = f"{linsolve}-{factors}".translate(str.maketrans("", "", "{}':, "))
    (directory / name).mkdir()
    return planned(directory / name, fixture, case, change)


PLANS = [
    ("toy_robertson", "rodas4"),
    ("toy_column_imex", "rodas4"),
    ("cell_block_wide", "rodas4"),
    ("pointwise_chemistry", "named"),
]


@needs_compiler
@needs_planner
@pytest.mark.parametrize(("fixture", "case"), PLANS)
def test_a_planned_leaf_with_gmres(fixture, case, tmp_path):
    """The planner writes the solver that the run configuration names. The runs take up to some
    hundred steps, each with a system that is solved to 1e-12: 1e-8 for their ends."""
    dense = planned_with(tmp_path, fixture, case, {"dense_lu": {}})
    made = planned_with(tmp_path, fixture, case, {"gmres": {}})
    node = implicit_leaf_of(made)
    assert node.linsolve.kind == "gmres" and not node.linsolve.automatic
    found, expected = run(made), run(dense)
    assert found.succeeded and expected.succeeded
    np.testing.assert_allclose(found.final_state, expected.final_state, rtol=1e-8, atol=1e-14)
    assert (found.accepted, found.rejected) == (expected.accepted, expected.rejected)


def implicit_leaf_of(spec):
    (node,) = (each for each in walk(spec.config.schedule) if each.id == "implicit")
    return node


@needs_compiler
@needs_planner
def test_a_planned_leaf_with_factors_in_f32(tmp_path):
    """The states come to rest, where the error estimates are made of rounding, and so the step
    sizes differ between any two solvers. The ends are compared at the tolerance of the steps."""
    options = {"alg": "Rosenbrock23"}
    case = "cell_block_wide", "rodas4"
    dense = planned_with(tmp_path, *case, {"dense_lu": {}}, **options)
    made = planned_with(tmp_path, *case, {"block_lu": {"refine": 3}}, factors="f32", **options)
    assert made.config.precision["implicit"] == PrecisionRoles(factors="f32")
    found, expected = run(made), run(dense)
    assert found.succeeded and expected.succeeded
    np.testing.assert_allclose(found.final_state, expected.final_state, rtol=1e-6, atol=1e-9)


@needs_compiler
@needs_planner
def test_a_solver_that_nobody_named_is_direct(tmp_path):
    for (fixture, case), kind in zip(
        PLANS[1:], ("banded", "sparse_block_lu", "block_lu"), strict=True
    ):
        (tmp_path / fixture).mkdir()
        node = implicit_leaf_of(planned_with(tmp_path / fixture, fixture, case, None))
        assert node.linsolve.kind == kind
