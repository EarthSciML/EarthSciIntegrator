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

from agree import assert_agree
from earthsci_integrator import DataOptions, UnsupportedError, gradient, load_plan, replay, run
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
    assert_agree(replay(spec, result.tape).states, result.states)


def assert_gradient_is_right(spec):
    made = gradient(spec)
    assert finite_difference_error(spec, made, (1e-3, 1e-4, 1e-5)).smallest <= 1e-5
    mismatch = dot_product_mismatch(spec, made)
    assert max(mismatch.macro_step, mismatch.whole_run) <= 1e-12
    assert state_of(spec, made.u0)["y3"] == 0.0
    return made


@pytest.mark.parametrize("alg", ["kvaerno4", "trbdf2"])
def test_the_gradient_by_the_initial_state(alg):
    name = f"toy_robertson_dae/{alg}_adjoint"
    config = json.loads((FIXTURES / f"{name}.run.json").read_text())
    assert_gradient_is_right(planned(name, adjoint=config["adjoint"]))


def made_plan(directory, alg, wrt):
    """Return the run of a plan of the toy that is made here, with a gradient by `wrt`."""
    source = FIXTURES / "toy_robertson_dae"
    config = json.loads((source / f"{alg}.run.json").read_text())
    adjoint = json.loads((source / "kvaerno4_adjoint.run.json").read_text())["adjoint"]
    model = source / config["model"]
    shutil.copy(model, directory)
    config = config | {"model": model.name, "adjoint": adjoint | {"wrt": wrt}}
    (directory / "run.json").write_text(json.dumps(config))
    subprocess.run([PLANNER, directory / "run.json", directory / "plan"], check=True)
    return load_plan(directory / "plan", adjoint=config["adjoint"]).spec


@needs_planner
def test_the_gradient_of_a_rosenbrock_method(tmp_path):
    """The equation is linear in the state, so it needs no second derivatives."""
    assert_gradient_is_right(made_plan(tmp_path, "rodas4", ["u0"]))


BY_PARAMETERS = {
    "kvaerno4": {
        "k1": -4.247558919218587,
        "k2": -2.2883551610020264e-9,
        "k3": 1.3730808406107777e-5,
    },
    "trbdf2": {
        "k1": -4.247634497752981,
        "k2": -2.2883964703187618e-9,
        "k3": 1.3731056292149996e-5,
    },
}
"""What the Rust runtime gives for the same plans."""


@needs_planner
@pytest.mark.parametrize("alg", BY_PARAMETERS)
def test_the_gradient_by_the_parameters(tmp_path, alg):
    """The two runtimes round differently in a hundred steps and more: 1e-12 of each derivative."""
    spec = made_plan(tmp_path, alg, ["u0", "params:numeric"])
    made = assert_gradient_is_right(spec)
    for name, value in zip(spec.problem.param_names, made.p, strict=True):
        expected = BY_PARAMETERS[alg][name.rpartition(".")[2]]
        assert abs(value - expected) <= 1e-12 * abs(expected), name


@needs_planner
def test_a_rosenbrock_method_needs_second_derivatives_by_the_parameters(tmp_path):
    """The planner derives none of an equation (spec/plan.md §6.6)."""
    with pytest.raises(UnsupportedError, match="'conservation', which has no hess_p"):
        gradient(made_plan(tmp_path, "rodas4", ["params:numeric"]))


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
