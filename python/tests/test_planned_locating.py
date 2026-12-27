"""The located regime switches of spec/toy-problems.md §1.19 to §1.21, planned and run.

The specification's configurations give each cell a `group` of its own, which this runtime does
not have. Here all cells are one group, so a switch of one ends the substep of the others too.
Every bound and every count of the specification holds all the same.
"""

import json
import subprocess
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from earthsci_integrator import load_plan, run
from planner import PLANNER, needs_compiler, needs_planner

pytestmark = [needs_compiler, needs_planner]
CONFORMANCE = Path(__file__).parents[2] / "tests/conformance"
ROS2 = {
    "leaf": "dyn",
    "alg": "ROS2",
    "dt": "step",
    "linsolve": "dense_lu",
    "control": {"dt_scope": "global"},
}
EULER = {"leaf": "dyn", "alg": "ForwardEuler", "dt": "step"}


def toy(name):
    return json.loads((CONFORMANCE / f"toys/{name}.esm").read_text())


def subcycle(child, flags, most=None, *, reltol, abstol=1e-8, locate=None, **tolerance):
    node = {"id": "trials", "subcycle": child}
    node["tolerance"] = {"reltol": reltol, "abstol": abstol, "hold": flags, **tolerance}
    node["tolerance"]["locate"] = flags if locate is None else locate
    if most is not None:
        node |= {"limits": [{"max": most}], "resolution": "none"}
    return node


def configured(states, dt, node, **operators):
    return {
        "esm_integrator": "0.1.0",
        "operators": {"dyn": {"select": {"variables": states}}, **operators},
        "step": {"dt": dt},
        "schedule": node,
    }


def planned(tmp_path, model, raw):
    """Run the planner and return its process."""
    (tmp_path / "model.esm").write_text(json.dumps(model))
    (tmp_path / "case.run.json").write_text(json.dumps({**raw, "model": "model.esm"}))
    command = [PLANNER, tmp_path / "case.run.json", tmp_path / "plan"]
    return subprocess.run(command, check=False, capture_output=True, text=True)


def solved(tmp_path, model, raw):
    """Return the final value of each variable, and the counts of the locations."""
    made = planned(tmp_path, model, raw)
    assert made.returncode == 0, made.stderr
    plan = load_plan(tmp_path / "plan")
    result = run(plan)
    assert result.succeeded, result.failure
    layout = plan.spec.problem.layout
    values = {
        variable.name.removeprefix("Box."): result.final_state[layout.positions(variable.name)]
        for variable in layout.variables
    }
    return values, result.locations


# `regime_locate`, §1.19

K = np.array([2.0, 50.0])
SWITCH = np.log(2.0) / K


def regime_locate(reltol=1e-4, *, locate=True, model=None, extra=()):
    flags = ["Box.fast", "Box.on", *extra]
    located = ["Box.on", "Box.fast", *extra] if locate else []
    node = subcycle({"sequence": [ROS2]}, flags, 0.5, reltol=reltol, locate=located)
    if not locate:
        del node["tolerance"]["locate"]
    return model or toy("regime_locate"), configured(["Box.x", "Box.y"], 1, node)


def assert_x(values):
    np.testing.assert_allclose(values["x"], [5.0, 7.0], rtol=0, atol=3e-8)


def test_regime_locate(tmp_path):
    values, found = solved(tmp_path, *regime_locate())
    assert_x(values)
    exact = 0.5 * np.exp(-2.0 * K * (2.0 - SWITCH))
    np.testing.assert_allclose(values["y"], exact, rtol=1e-2, atol=1e-7)
    assert found.switches == 4 and found.iterates <= 20


def test_regime_locate_converges(tmp_path):
    exact = 0.5 * np.exp(-2.0 * K[0] * (2.0 - SWITCH[0]))
    errors = []
    for number, reltol in enumerate((1e-3, 1e-4, 1e-5)):
        directory = tmp_path / str(number)
        directory.mkdir()
        values, _ = solved(directory, *regime_locate(reltol))
        assert_x(values)
        errors.append(abs(values["y"][0] - exact))
    assert all(second < first for first, second in pairwise(errors))


def test_regime_locate_hold(tmp_path):
    values, found = solved(tmp_path, *regime_locate(locate=False))
    assert np.max(np.abs(values["x"] - [5.0, 7.0])) > 1e3 * 3e-8
    assert found == (0, 0, 0, 0)


def test_regime_locate_from_a_threshold(tmp_path):
    model = toy("regime_locate")
    model["models"]["Box"]["variables"]["y"]["default"] = 0.5
    values, found = solved(tmp_path, *regime_locate(model=model))
    assert_x(values)
    np.testing.assert_allclose(values["y"], 0.5 * np.exp(-4.0 * K), rtol=1e-2, atol=1e-7)
    # The first trial takes the regime entered, so only the switches of `on` are located.
    assert found.switches == 2 and found.iterates <= 10


def test_regime_locate_with_a_function_that_jumps(tmp_path):
    model = toy("regime_locate")
    box = model["models"]["Box"]
    box["variables"] |= {
        "slow": {"type": "unknown", "shape": ["cell"], "units": "1"},
        "d": {"type": "parameter", "default": -0.5},
        "ys": {"type": "parameter", "default": 0.25},
    }
    read = {"op": "+", "args": ["y", {"op": "*", "args": ["d", "fast"]}]}
    condition = {"op": "<", "args": [read, "ys"]}
    box["equations"].append({"lhs": "slow", "rhs": {"op": "ifelse", "args": [condition, 1, 0]}})
    (rate,) = [
        equation["rhs"]
        for equation in box["equations"]
        if isinstance(equation["lhs"], dict) and equation["lhs"]["args"] == ["y"]
    ]
    rate["expr"]["args"][2]["args"].append({"op": "index", "args": ["slow", "i"]})
    values, found = solved(tmp_path, *regime_locate(model=model, extra=["Box.slow"]))
    assert_x(values)
    exact = 0.5 * np.exp(-3.0 * K * (2.0 - SWITCH))
    np.testing.assert_allclose(values["y"], exact, rtol=1e-2, atol=1e-7)
    assert found.switches == 4 and found.iterates <= 24


@pytest.mark.parametrize(
    ("hold", "locate"), [(["Box.on"], ["Box.fast"]), (["Box.decay"], ["Box.decay"])]
)
def test_regime_locate_refusals(tmp_path, hold, locate):
    node = subcycle({"sequence": [ROS2]}, hold, 0.5, reltol=1e-4, locate=locate)
    raw = configured(["Box.x", "Box.y"], 1, node)
    made = planned(tmp_path, toy("regime_locate"), raw)
    assert made.returncode != 0 and "subcycle_locate_invalid" in made.stdout + made.stderr


# `regime_jump`, §1.20

RATES = np.array([1.0e-3, 1.3e-3])


def regime_jump(tmp_path, most, reltol, leaf=ROS2):
    child = {"sequence": [leaf, {"map": "expel"}]}
    node = subcycle(child, ["Box.poor"], most, reltol=reltol)
    raw = configured(["Box.x", "Box.z"], 4, node, expel={"map": {"Box.z": "Box.z_kept"}})
    values, found = solved(tmp_path, toy("regime_jump"), raw)
    np.testing.assert_array_equal(values["z"], 0.0)
    assert found.switches == 2
    return values["x"] - 0.99 * np.exp(-RATES * (20.0 - np.log(1 / 0.99) / RATES) / 2.0)


@pytest.mark.parametrize("most", [0.5, 0.45, 0.37, 0.3, 0.23, 0.17])
@pytest.mark.parametrize("reltol", [1e-3, 1e-4])
def test_regime_jump(tmp_path, most, reltol):
    assert np.max(np.abs(regime_jump(tmp_path, most, reltol))) <= 1e-9


@pytest.mark.parametrize("most", [0.5, 0.37, 0.23])
def test_regime_jump_with_forward_euler(tmp_path, most):
    """The one substep before the switch ends past it, so four quarters test the error."""
    assert np.max(np.abs(regime_jump(tmp_path, most, 1e-4, EULER))) <= 1e-5


SMOOTH = 0.015594615780424856


def event_error(child=EULER, abstol=1e-7, **more):
    node = subcycle(child, ["Box.before"], reltol=1e-7, abstol=abstol, error_outputs=True)
    return {**node, **more}


@pytest.mark.parametrize(
    ("name", "exact"), [("regime_event_error", 1 / 64), ("regime_event_smooth_error", SMOOTH)]
)
def test_regime_event_error(tmp_path, name, exact):
    """A first trial whose error cancels says nothing of the error before the switch."""
    raw = configured(["Box.x", "Box.z"], 1, event_error())
    values, _ = solved(tmp_path, toy(name), raw)
    np.testing.assert_allclose(values["z"], exact, rtol=0, atol=5e-4)


@pytest.mark.parametrize(
    ("abstol", "expected", "close"),
    [(1e-7, SMOOTH, 5e-4), (0.1, 0.011895671726826151, 1e-8)],
)
def test_regime_event_probe_solve(tmp_path, abstol, expected, close):
    """The leading solve has no solution where the one substep ends."""
    method = {"newton": {}, "converged": {"residual": 1e-12}, "maxiter": 8}
    solve = {"id": "q_solve", "solve": "alg", "unknowns": ["Box.q"], "method": method}
    child = {"sequence": [solve, EULER]}
    node = event_error(child, abstol, after="q_solve", limits=[{"max": 1}])
    raw = configured([], 1, node)
    raw["operators"] = {
        "dyn": {"select": {"terms": ["Box"]}},
        "alg": {"select": {"terms": ["Box.residual[1]"]}},
    }
    values, _ = solved(tmp_path, toy("regime_event_probe_solve"), raw)
    np.testing.assert_allclose(values["z"], expected, rtol=0, atol=close)


def at_its_limit(tmp_path, name, states, flags):
    leaf = {key: value for key, value in ROS2.items() if key != "control"}
    node = subcycle(leaf, flags, 0.05, reltol=1e-6)
    del node["resolution"]
    values, found = solved(tmp_path, toy(name), configured(states, 0.1, node))
    return values["s"][0], values["r"][0], found


def test_regime_used_up(tmp_path):
    states = ["Box.s", "Box.z", "Box.q", "Box.r"]
    s, r, found = at_its_limit(tmp_path, "regime_used_up", states, ["Box.on", "Box.late"])
    assert abs(s - (0.01 + 0.01 * (1e-5 * 0.08 - 0.08**2 / 2))) < 1e-8
    assert abs(r - 0.04) < 1e-9 and found.switches == 2


def test_regime_two_tests(tmp_path):
    flags = ["Box.dry", "Box.on"]
    s, r, found = at_its_limit(tmp_path, "regime_two_tests", ["Box.s", "Box.r"], flags)
    assert abs(s - 0.01) < 1e-9 and abs(r - 0.08) < 1e-8 and found.switches == 1


def test_regime_pulse(tmp_path):
    """The margin misses the pulse, so the regimes are those at the switch."""
    _, r, found = at_its_limit(tmp_path, "regime_pulse", ["Box.s", "Box.r"], ["Box.on"])
    assert abs(r - 0.05) < 1e-12 and found.switches == 1


@pytest.mark.parametrize("spans_the_return", [False, True])
def test_regime_threshold_start(tmp_path, spans_the_return):
    """Three quantities start on their thresholds, and only the return of one is located."""
    model = toy("regime_threshold_start")
    flags = ["Box.on", "Box.along", "Box.back"]
    leaf = {key: value for key, value in ROS2.items() if key != "control"}
    # Large tolerances let the first pair pass the return, at which it is then cut short.
    abstol = 1000 if spans_the_return else 1e-8
    start = 1.0 if spans_the_return else 0.0
    model["models"]["Box"]["variables"]["r"]["default"] = start
    node = subcycle(leaf, flags, 0.05, reltol=1e-6, abstol=abstol)
    del node["resolution"]
    states = [f"Box.{name}" for name in "srzcqvw"]
    values, found = solved(tmp_path, model, configured(states, 0.1, node))
    for name, exact in {"s": 0.2, "z": 0.0, "r": start + 0.1, "c": 0.1, "w": 0.04}.items():
        assert abs(values[name][0] - exact) < 1e-8, name
    assert found.switches == 1


# `regime_fold`, §1.21


def regime_fold(most, reltol, hold=("path", "late"), locate=("path", "late")):
    hold, locate = ([f"Box.{name}" for name in names] for names in (hold, locate))
    return configured(["Box.x"], 1, subcycle(ROS2, hold, most, reltol=reltol, locate=locate))


@pytest.mark.parametrize("most", [0.5, 0.37, 0.23])
@pytest.mark.parametrize("reltol", [1e-3, 1e-4])
def test_regime_fold(tmp_path, most, reltol):
    values, found = solved(tmp_path, toy("regime_fold"), regime_fold(most, reltol))
    np.testing.assert_allclose(values["x"], 2.0, rtol=0, atol=1e-9)
    assert (found.switches, found.margins) == (2, 2)


def test_regime_fold_with_a_threshold_beyond_the_margin(tmp_path):
    model = toy("regime_fold")
    variables = model["models"]["Box"]["variables"]
    for name, value in {"eps": 1e-8, "rate_drop": 1.0, "xc": [0.7, 1.4]}.items():
        variables[name]["default"] = value
    values, _ = solved(tmp_path, model, regime_fold(0.37, 1e-4))
    np.testing.assert_allclose(values["x"], [0.7, 1.4], rtol=0, atol=1e-8)


def test_regime_fold_located_without_being_held(tmp_path):
    raw = regime_fold(0.5, 1e-4, locate=("path", "late", "code"))
    values, found = solved(tmp_path, toy("regime_fold"), raw)
    np.testing.assert_allclose(values["x"], 2.0, rtol=0, atol=1e-9)
    assert found.switches == 2
    made = planned(tmp_path, toy("regime_fold"), regime_fold(0.5, 1e-4, hold=("path",)))
    assert made.returncode != 0 and "subcycle_locate_invalid" in made.stdout + made.stderr
