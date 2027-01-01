"""Gradients through `solve` nodes, against three oracles and against exact solutions.

`plain_adjoint.assert_gradient_is_right` states the oracles and their tolerances. The solves
converge to 1e-12, which the oracle's one Newton step squares.
"""

import json
import math
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from differentiated_plans import FIXTURES, fixture_config, make_plan
from earthsci_integrator import UnsupportedError, gradient, load_plan
from earthsci_integrator.forcing import DataBuffer
from earthsci_integrator.host.tape import SolveRecord
from earthsci_integrator.operators.interface import (
    AlgebraicEquations,
    DataWindow,
    DenseLayout,
    MapEvaluation,
    MapProducts,
    no_document_fault,
    ok,
)
from earthsci_integrator.operators.toy_algebraic import ToyObserveds, ToyResidual
from earthsci_integrator.problem import Problem, StateLayout
from earthsci_integrator.schedule import (
    AlternateMethod,
    LeafNode,
    MacroStep,
    MapNode,
    MaximumLimit,
    Newton,
    PseudoTransient,
    Relax,
    ScaleParameter,
    SequenceNode,
    SubcycleNode,
)
from hand_built import Formula
from plain_adjoint import assert_gradient_is_right, differentiating, with_products
from plain_run import spec_of
from solve_cases import solve_node

NAMES = ("decay", "gain", "slope", "floor", "top")
P = np.array([0.9, 1.4, 0.8, 0.52, 1.1])


def residual(u, p, _):
    x, z = u[:2], u[2:]
    return jnp.stack(
        [
            p[1] * x[0] - z[0] - z[0] ** 3,
            p[2] * z[0] + x[1] - 2.0 * z[1],
            jnp.sin(x[0]) - z[2] + 0.1 * z[1] * z[0],
        ]
    )


class Exchange:
    """A map that adds dt times the unknowns to the slow states."""

    name = "exchange"
    writes = np.arange(2)
    param_writes = np.arange(0)

    def apply(self, u, p, t, dt, forcing):
        return self.apply_frozen(u, p, t, dt, forcing, jnp.zeros(0, jnp.uint8))

    def apply_frozen(self, u, p, t, dt, forcing, mask):
        return MapEvaluation(self.frozen(u, p, dt, mask), p[:0], mask, no_document_fault())

    def frozen(self, u, p, dt, mask):
        return u[:2] + dt * p[2] * (u[2:4] + u[4])

    def map_vjp(self, u, p, t, dt, forcing, mask, w):
        by_u = jnp.zeros_like(u).at[:2].set(w).at[2:4].set(dt * p[2] * w)
        by_u = by_u.at[4].set(dt * p[2] * jnp.sum(w))
        return MapProducts(
            by_u, jnp.zeros_like(p).at[2].set(dt * jnp.dot(w, u[2:4] + u[4])), no_document_fault()
        )


def bounds_of(u, p):
    return {"cap": p[4] * jnp.array([1.0, 1.0, 0.55])}


def bounds_products(u, p, t, forcing, w):
    return ok(jax.vjp(lambda p: bounds_of(u, p)["cap"], p)[1](w["cap"])[0])


def problem():
    """Two slow states and three unknowns, bounded by a parameter and by an observed."""
    unknowns = ToyResidual(
        name="g",
        layout=DenseLayout(np.arange(2, 5)),
        value=residual,
        derivative=lambda u, p, _: jax.jacfwd(residual)(u, p, _)[:, 2:],
    )
    decay = Formula("decay", [0, 1], lambda u, p, t: jnp.stack([-p[0] * u[0], u[0] - u[1] ** 2]))
    observeds = ToyObserveds(sizes={"cap": 3}, values=bounds_of)
    object.__setattr__(observeds, "vjp_p", bounds_products)
    products = {}
    for operator in (unknowns, decay):
        own = with_products(
            type("Products", (), {"rhs": operator.rhs, "writes": operator.writes})()
        )
        products[operator] = own
    for operator, own in products.items():
        for name in ("vjp_u", "vjp_p", "ft_vjp_u", "ft_vjp_p", "hess_u", "hess_p"):
            object.__setattr__(operator, name, getattr(own, name))
    decay.reads = decay.writes
    return Problem(
        name="slow and algebraic",
        layout=StateLayout.of({"x": (2,), "z": (3,)}),
        u0=np.array([1.2, 0.1, 0.5, 0.5, 0.5]),
        param_names=NAMES,
        p=P,
        tspan=(0.0, 1.0),
        operators={"g": unknowns, "decay": decay},
        algebraic={"g": AlgebraicEquations(bounds={"z": ("floor", "cap")}, observeds=observeds)},
        maps={"exchange": Exchange()},
    )


def run_of(variable="x", given=None, dt=0.125, **changes):
    given = given or problem()
    solve = replace(
        solve_node(given, "solve", iteration=Newton(), linesearch="backtracking"), **changes
    )
    children = (
        LeafNode(id="leaf", operators=("decay",), alg="Heun", dt=0.05),
        solve,
        MapNode(id="map", operator="exchange"),
    )
    node = SequenceNode(id="root", children=children)
    return differentiating(spec_of(given, node, (0.0, 1.0), None, step=MacroStep(dt=dt)), variable)


def solves_of(made):
    return [record for record in made.run.tape.records if isinstance(record, SolveRecord)]


@pytest.mark.parametrize("variable", ["x", "z"])
def test_solves_with_bounds_between_other_nodes(variable):
    made = assert_gradient_is_right(run_of(variable))
    active = {(each.lower, each.upper) for r in solves_of(made) for each in r.active.values()}
    # Some solves hold unknowns at each kind of bound, and which ones changes during the run.
    assert len(active) > 1
    assert any(lower for lower, _ in active) and any(upper for _, upper in active)
    assert made.p[NAMES.index("floor")] != 0.0 and made.p[NAMES.index("top")] != 0.0


def test_a_scaled_parameter():
    """Its derivative is that at the scaled value, times the scale, in the bound too."""
    spec = run_of("z")
    node = spec.config.schedule.children[1]
    # One iteration from so small a pseudo-time step fails.
    method = replace(
        node.method,
        iteration=PseudoTransient(dt0=1e-6),
        maxiter=1,
        recover=(
            ScaleParameter("top", 0.9, max=1),
            AlternateMethod(iteration=Newton(), linesearch="backtracking"),
        ),
    )
    made = assert_gradient_is_right(run_of("z", method=method))
    assert {record.recover for record in solves_of(made)} == {("scale_param", "method")}
    assert made.p[NAMES.index("top")] != 0.0


@pytest.mark.parametrize(
    "substeps",
    [{"n": 4}, {"limits": (MaximumLimit(0.06),)}],
    ids=["n", "limits"],
)
def test_a_jacobian_that_is_kept_over_a_subcycle(substeps):
    """The solution is the tape's, and the reverse of a solve forms the Jacobian there, so what
    the run kept is not in the gradient."""

    def spec(chord):
        method = replace(run_of().config.schedule.children[1].method, iteration=Newton(chord=chord))
        given = run_of("z", dt=0.25, method=method)
        node = SubcycleNode(id="parts", child=given.config.schedule, **substeps)
        return replace(given, config=replace(given.config, schedule=node))

    own, kept = gradient(spec(True)), assert_gradient_is_right(spec("subcycle"))
    assert 2 * kept.run.solves.jacobians < own.run.solves.jacobians
    # The solves end within 1e-12 of their roots, and the run adds those errors up.
    np.testing.assert_allclose(kept.u0, own.u0, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(kept.p, own.p, rtol=1e-9, atol=1e-10)


def refused(match, spec):
    with pytest.raises(UnsupportedError, match=match) as error:
        gradient(spec)
    assert error.value.node == "solve"


def test_what_is_refused():
    spec = run_of()
    method = spec.config.schedule.children[1].method
    relax = replace(method, iteration=Relax(capacity={"z": "cap"}), linsolve=None)
    refused("the adjoint of a solve by the method relax", run_of(method=relax))
    without = problem()
    object.__delattr__(without.algebraic["g"].observeds, "vjp_p")
    refused(r"bounds are the observeds \['cap'\], without their products", run_of(given=without))
    without = problem()
    object.__delattr__(without.operators["g"], "vjp_p")
    refused("operator 'g', which has no vjp_p", run_of(given=without))


def test_data_that_a_solve_reads_is_refused_in_a_gradient_with_respect_to_it():
    given = problem()
    data = DataBuffer.constant("F", np.ones(2))
    window = DataWindow(name="F", buffer=0, declared=(2,), offset=(0,), shape=(2,))
    given = replace(given, forcing=(data,), windows=(window,))
    for name, read in {"g": {0}, "decay": set()}.items():
        object.__setattr__(given.operators[name], "buffers", frozenset(read))
    spec = run_of(given=given)
    adjoint = replace(spec.config.adjoint, wrt=("forcing:F",))
    spec = replace(spec, config=replace(spec.config, adjoint=adjoint))
    refused("with respect to data that the solve of operator 'g' reads", spec)


# Plans


def planned(directory, name="adjoint_box/newton", **changes):
    config = fixture_config(name)
    schedule = config["schedule"]
    schedule["method"] = {**schedule["method"], **changes}
    config["schedule"] = schedule
    return load_plan(make_plan(directory, config), adjoint=config["adjoint"])


def golden(name):
    wanted = json.loads((FIXTURES / f"{name}.run.json").read_text())["adjoint"]
    return load_plan(FIXTURES / f"{name}.golden", adjoint=wanted)


def by_name(plan, made):
    names = [name.rpartition(".")[2] for name in plan.spec.problem.param_names]
    return dict(zip(names, made.p.tolist(), strict=True))


def test_planned_bounds():
    """Both unknowns are at a bound: z = (cap zmax_1, zlo), with zmax_1 = 0.25."""
    plan = golden("adjoint_box/newton")
    made = gradient(plan)
    assert by_name(plan, made) == {"beta": 0.0, "cap": 0.25, "zlo": 1.0}
    np.testing.assert_array_equal(made.u0, [0.0, 0.0])


def test_a_planned_bound_at_a_scaled_parameter(tmp_path):
    """The bound is 1.5 cap zmax_1, at the scale that the recovery recorded."""
    first = {"ptc": {"dt0": 1e-6}, "converged": {"residual": 1e-12}, "maxiter": 1}
    recover = [
        {"scale_param": "Box.cap", "by": 1.5, "max": 1},
        {"method": {"newton": {}, "maxiter": 50}},
    ]
    config = fixture_config("adjoint_box/newton")
    config["schedule"]["method"] = {**first, "recover": recover}
    plan = load_plan(make_plan(tmp_path, config), adjoint=config["adjoint"])
    made = gradient(plan)
    np.testing.assert_array_equal(made.run.final_state, [0.375, 0.0])
    assert math.isclose(by_name(plan, made)["cap"], 0.375, rel_tol=1e-14)


def test_a_planned_bound_that_is_an_array(tmp_path):
    """2 z_1 + z_2 = b_1 and z_1 + 2 z_2 = b_2 with 0 <= z <= zmax. For b = (1, 1) the first is at
    its bound of 0.25, and so z_2 = (b_2 - zmax_1) / 2."""
    config = fixture_config("toy_box_lcp/newton")
    model = json.loads(Path(config["model"]).read_text())
    model["models"]["Box"]["variables"]["b"]["default"] = [1.0, 1.0]
    (tmp_path / "model.esm").write_text(json.dumps(model))
    wanted = {"functional": {"sum": "Box.z", "over": "final"}, "wrt": ["fields:Box.*"]}
    config |= {"model": str(tmp_path / "model.esm"), "adjoint": wanted}
    plan = load_plan(make_plan(tmp_path / "made", config), adjoint=wanted)
    made = gradient(plan)
    np.testing.assert_allclose(made.run.final_state, [0.25, 0.375], rtol=1e-12)
    found = by_name(plan, made)
    assert math.isclose(found["zmax[1]"], 0.5, rel_tol=1e-12)
    assert math.isclose(found["b[2]"], 0.5, rel_tol=1e-12)
    assert found["zmax[2]"] == found["b[1]"] == 0.0


def test_a_planned_solve_of_each_cell():
    """z + z^3 = a c in each cell, so the sum of z has the derivative sum of c / (1 + 3 z^2)."""
    plan = golden("adjoint_cubic/newton")
    made = gradient(plan)
    z = made.run.final_state
    expected = np.sum(np.arange(1.0, 5.0) / (1.0 + 3.0 * z * z))
    # The solve converges to 1e-10 or better, and the derivative is as smooth as z.
    assert math.isclose(by_name(plan, made)["a"], expected, rel_tol=1e-12)


def test_planned_blocks():
    """In one cell w = kappa (w + 1), as a salt stays solid, and in the other w = 1.5 kappa.

    So the sum has the derivative 1 / (1 - kappa)^2 + 1.5 at kappa = 0.5.
    """
    plan = golden("toy_phase_joint/adjoint")
    made = gradient(plan)
    assert math.isclose(by_name(plan, made)["kappa"], 5.5, rel_tol=1e-12)
