"""`coupled` nodes of plans: the kinetics of Robertson with its conservation law as an equation.

The toy is `robertson_dae` of spec/toy-problems.md. No suite of conformance cases has it, so the
checks and the tolerances are those with which the Julia and the Rust runtime test these plans.
"""

import json
import shutil
import subprocess
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest

from earthsci_integrator import DataOptions, gradient, load_plan, replay, run
from earthsci_integrator.conformance.adjoint_checks import (
    dot_product_mismatch,
    finite_difference_error,
)
from earthsci_integrator.problem import RunOptions
from earthsci_integrator.schedule import CoupledNode, LeafNode, StepOptions, walk
from planner import PLANNER, needs_compiler, needs_planner

CONFORMANCE = Path(__file__).parents[2] / "tests" / "conformance"
FIXTURES = CONFORMANCE / "plans" / "fixtures"

pytestmark = needs_compiler


def planned(name, **options):
    return load_plan(FIXTURES / f"{name}.golden", **options).spec


@pytest.fixture(scope="module")
def expected():
    """The last state of the ordinary differential equation, with the reference's tolerances."""
    spec = planned("toy_robertson/rodas4")
    return state_of(spec, run(spec).final_state)


def state_of(spec, u):
    return {v.name.rpartition(".")[2]: u[v.offset] for v in spec.problem.layout.variables}


@pytest.mark.parametrize(
    ("name", "tolerance"),
    # The errors of the methods at the plans' tolerances differ that much.
    [("rodas4", 1e-8), ("kvaerno4", 1e-6), ("trbdf2", 1e-4), ("inconsistent", 1e-8)],
)
def test_the_run_agrees_with_that_of_the_ordinary_equation(name, tolerance, expected):
    spec = planned(f"toy_robertson_dae/{name}", options=RunOptions(history=True))
    result = run(spec)
    assert result.retcode == "Success"
    made = state_of(spec, result.final_state)
    for state in ("y1", "y2"):
        assert abs(made[state] - expected[state]) <= tolerance * abs(expected[state]), state
    totals = np.asarray(result.states).sum(axis=1)[1:]  # the first is before the first solve
    assert np.abs(1.0 - totals).max() <= 1e-14
    np.testing.assert_array_equal(replay(spec, result.tape).final_state, result.final_state)


def assert_gradient_is_right(spec):
    made = gradient(spec)
    assert finite_difference_error(spec, made, (1e-3, 1e-4, 1e-5)).smallest <= 1e-5
    mismatch = dot_product_mismatch(spec, made)
    assert max(mismatch.macro_step, mismatch.whole_run) <= 1e-12
    assert state_of(spec, made.u0)["y3"] == 0.0


@pytest.mark.parametrize("alg", ["kvaerno4", "trbdf2"])
def test_the_gradient_by_the_initial_state(alg):
    name = f"toy_robertson_dae/{alg}_adjoint"
    config = json.loads((FIXTURES / f"{name}.run.json").read_text())
    assert_gradient_is_right(planned(name, adjoint=config["adjoint"]))


@needs_planner
def test_the_gradient_of_a_rosenbrock_method(tmp_path):
    """The equation is linear in the state, so it needs no second derivatives."""
    source = FIXTURES / "toy_robertson_dae"
    config = json.loads((source / "rodas4.run.json").read_text())
    other = json.loads((source / "kvaerno4_adjoint.run.json").read_text())
    model = source / config["model"]
    shutil.copy(model, tmp_path)
    config = config | {"model": model.name, "adjoint": other["adjoint"]}
    (tmp_path / "run.json").write_text(json.dumps(config))
    subprocess.run([PLANNER, tmp_path / "run.json", tmp_path / "plan"], check=True)
    assert_gradient_is_right(load_plan(tmp_path / "plan", adjoint=config["adjoint"]).spec)


def as_leaves(node):
    """Return a schedule with a leaf in place of each `coupled` node."""
    if isinstance(node, CoupledNode):
        return LeafNode(**{f.name: getattr(node, f.name) for f in fields(StepOptions)})
    if hasattr(node, "child"):
        return replace(node, child=as_leaves(node.child))
    if hasattr(node, "children"):
        return replace(node, children=tuple(map(as_leaves, node.children)))
    return node


@pytest.mark.parametrize(
    "name", ["operator_bind_dt/coupled", "reseact_mini/coupled", "reseact_mini/coupled_rosenbrock"]
)
def test_without_an_equation_the_node_is_a_leaf(name):
    """One program makes the steps of both, so the states are equal bit for bit."""
    data = DataOptions(model=CONFORMANCE / "toys" / "reseact_mini.esm")
    spec = planned(name, **({} if name.startswith("operator") else {"data": data}))
    leaves = replace(spec, config=replace(spec.config, schedule=as_leaves(spec.config.schedule)))
    assert any(isinstance(node, CoupledNode) for node in walk(spec.config.schedule))
    assert not any(isinstance(node, CoupledNode) for node in walk(leaves.config.schedule))
    made, expected = run(spec), run(leaves)
    assert made.retcode == "Success"
    np.testing.assert_array_equal(made.states, expected.states)
