"""The located regime switches of spec/toy-problems.md §1.19 to §1.21, planned and run.

In the models with cells each is a `group` of its own, as the specification says. Without groups a
switch of one cell ends the substep of the others too, and every bound and count holds all the same.
"""

import json
import subprocess
from itertools import pairwise
from pathlib import Path

import jax
import numpy as np
import pytest

from earthsci_integrator import load_plan, run
from earthsci_integrator.kernels.location import MOST_ITERATES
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


def subcycle(
    child, flags, most=None, *, reltol, abstol=1e-8, locate=None, grouped=True, **tolerance
):
    node = {"id": "trials", "subcycle": child, **({"group": ["cell"]} if grouped else {})}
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


def regime_locate(reltol=1e-4, *, locate=True, model=None, extra=(), grouped=True):
    flags = ["Box.fast", "Box.on", *extra]
    located = ["Box.on", "Box.fast", *extra] if locate else []
    child = {"sequence": [ROS2]}
    node = subcycle(child, flags, 0.5, reltol=reltol, locate=located, grouped=grouped)
    if not locate:
        del node["tolerance"]["locate"]
    return model or toy("regime_locate"), configured(["Box.x", "Box.y"], 1, node)


def assert_x(values, reltol=1e-4):
    """The slope of x changes a bracket and a margin past a switch, of a trial of at most 1."""
    np.testing.assert_allclose(values["x"], [5.0, 7.0], rtol=0, atol=6 * reltol)


@pytest.mark.parametrize("grouped", [True, False], ids=["groups", "together"])
def test_regime_locate(tmp_path, grouped):
    values, found = solved(tmp_path, *regime_locate(grouped=grouped))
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
        assert_x(values, reltol)
        errors.append(abs(values["y"][0] - exact))
    assert all(second < first for first, second in pairwise(errors))


def test_regime_locate_hold(tmp_path):
    values, found = solved(tmp_path, *regime_locate(locate=False))
    (tmp_path / "located").mkdir()
    located, _ = solved(tmp_path / "located", *regime_locate())
    off, error = (np.max(np.abs(each["x"] - [5.0, 7.0])) for each in (values, located))
    assert off > 1e2 * error
    assert found == (0, 0, 0, 0)


def test_regime_locate_from_a_threshold(tmp_path):
    model = toy("regime_locate")
    model["models"]["Box"]["variables"]["y"]["default"] = 0.5
    values, found = solved(tmp_path, *regime_locate(model=model))
    assert_x(values)
    np.testing.assert_allclose(values["y"], 0.5 * np.exp(-4.0 * K), rtol=1e-2, atol=1e-7)
    # The first trial takes the regime entered, so only the switches of `on` are located.
    assert found.switches == 2 and found.iterates <= 10


@pytest.mark.parametrize("grouped", [True, False], ids=["groups", "together"])
def test_regime_locate_with_a_function_that_jumps(tmp_path, grouped):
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
    values, found = solved(
        tmp_path, *regime_locate(model=model, extra=["Box.slow"], grouped=grouped)
    )
    assert_x(values)
    exact = 0.5 * np.exp(-3.0 * K * (2.0 - SWITCH))
    np.testing.assert_allclose(values["y"], exact, rtol=1e-2, atol=1e-7)
    assert found.switches == 4
    # A secant that lands on an exact zero tells nothing, so the search halves from there. Whether
    # one does depends on the rounding, and only `MOST_ITERATES` bounds the halving. On the CPU one
    # does in a group, and none where the cells go together.
    lucky = jax.default_backend() == "cpu" and not grouped
    most = 24 if lucky else MOST_ITERATES * found.switches
    assert found.iterates <= most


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
    """An event passes its switch by less than two shares `reltol` of the trial."""
    assert np.all(np.abs(regime_jump(tmp_path, most, reltol)) <= 3 * reltol * most * RATES)


@pytest.mark.parametrize("most", [0.5, 0.37, 0.23])
def test_regime_jump_with_forward_euler(tmp_path, most):
    """The one substep before the switch ends past it, so four quarters test the error."""
    assert np.max(np.abs(regime_jump(tmp_path, most, 1e-4, EULER))) <= 1e-5


SMOOTH = 0.015594615780424856


def event_error(child=EULER, abstol=1e-7, **more):
    tolerance = {"reltol": 1e-7, "abstol": abstol, "error_outputs": True}
    return {**subcycle(child, ["Box.before"], grouped=False, **tolerance), **more}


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


def at_its_limit(tmp_path, name, states, flags, reltol=1e-6):
    leaf = {key: value for key, value in ROS2.items() if key != "control"}
    node = subcycle(leaf, flags, 0.05, reltol=reltol, grouped=False)
    del node["resolution"]
    values, found = solved(tmp_path, toy(name), configured(states, 0.1, node))
    return values["s"][0], values["r"][0], found


def test_regime_used_up(tmp_path):
    states = ["Box.s", "Box.z", "Box.q", "Box.r"]
    s, r, found = at_its_limit(tmp_path, "regime_used_up", states, ["Box.on", "Box.late"])
    assert abs(s - (0.01 + 0.01 * (1e-5 * 0.08 - 0.08**2 / 2))) < 2e-8
    assert abs(r - 0.04) < 1e-7 and found.switches == 2


def test_regime_two_tests(tmp_path):
    flags = ["Box.dry", "Box.on"]
    s, r, found = at_its_limit(tmp_path, "regime_two_tests", ["Box.s", "Box.r"], flags)
    assert abs(s - 0.01) < 1.1e-8 and abs(r - 0.08) < 1.1e-7 and found.switches == 1


def test_regime_pulse(tmp_path):
    """The margin misses the pulse, so the regimes are those at the switch.

    The bracket has to be narrower than the margin.
    """
    states, flags = ["Box.s", "Box.r"], ["Box.on"]
    _, r, found = at_its_limit(tmp_path, "regime_pulse", states, flags, reltol=1e-14)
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
    node = subcycle(leaf, flags, 0.05, reltol=1e-6, abstol=abstol, grouped=False)
    del node["resolution"]
    states = [f"Box.{name}" for name in "srzcqvw"]
    values, found = solved(tmp_path, model, configured(states, 0.1, node))
    for name, exact in {"s": 0.2, "z": 0.0, "r": start + 0.1, "c": 0.1, "w": 0.04}.items():
        assert abs(values[name][0] - exact) < 1e-8, name
    assert found.switches == 1


# `regime_fold`, §1.21


def regime_fold(most, reltol, hold=("path", "late"), locate=("path", "late"), grouped=True):
    hold, locate = ([f"Box.{name}" for name in names] for names in (hold, locate))
    node = subcycle(ROS2, hold, most, reltol=reltol, locate=locate, grouped=grouped)
    return configured(["Box.x"], 1, node)


@pytest.mark.parametrize("grouped", [True, False], ids=["groups", "together"])
@pytest.mark.parametrize("most", [0.5, 0.37, 0.23])
@pytest.mark.parametrize("reltol", [1e-3, 1e-4])
def test_regime_fold(tmp_path, most, reltol, grouped):
    raw = regime_fold(most, reltol, grouped=grouped)
    values, found = solved(tmp_path, toy("regime_fold"), raw)
    np.testing.assert_allclose(values["x"], 2.0, rtol=0, atol=1e-9)
    assert (found.switches, found.margins) == (2, 2)


def at(name):
    return {"op": "index", "args": [name, "i"]}


def apply(op, *args):
    return {"op": op, "args": list(args)}


def fold(rates=None, **variables):
    """Return the toy with other rates of its equations, and other defaults of its variables."""
    model = toy("regime_fold")
    box = model["models"]["Box"]
    for name, value in variables.items():
        box["variables"][name]["default"] = value
    for equation in box["equations"]:
        lhs = equation["lhs"]
        name = lhs if isinstance(lhs, str) else lhs["args"][0]
        if name in (rates or {}):
            equation["rhs"]["expr"] = rates[name]
    return model


def test_regime_fold_of_one_switch(tmp_path):
    """One jump is located only to the share of the trial."""
    model = fold(eps=10.0, rate_drop=0.0)
    _, found = solved(tmp_path, model, regime_fold(0.37, 1e-4))
    assert found.switches == 2 and found.iterates <= 40


TWO_THRESHOLDS = {"eps": 1e-8, "rate_drop": 1.0, "xc": [0.7, 1.4]}


def test_regime_fold_with_a_threshold_beyond_the_margin(tmp_path):
    values, _ = solved(tmp_path, fold(**TWO_THRESHOLDS), regime_fold(0.37, 1e-4))
    np.testing.assert_allclose(values["x"], [0.7, 1.4], rtol=0, atol=1e-8)


def test_regime_fold_of_two_thresholds_in_one_regime(tmp_path):
    farther = apply("*", at("xc"), apply("+", 1, "eps"))
    first = apply("ifelse", apply(">", at("x"), at("xc")), 1, 0)
    rates = {
        "path": apply("ifelse", apply(">", at("x"), farther), 2, first),
        "x": apply("-", 1, apply("*", at("path"), apply("-", 2, at("path")))),
    }
    raw = regime_fold(0.37, 1e-4, hold=("path",), locate=("path",))
    values, _ = solved(tmp_path, fold(rates, **TWO_THRESHOLDS), raw)
    np.testing.assert_allclose(values["x"], [0.7, 1.4], rtol=0, atol=1e-8)


def of_code(value):
    """Return a flag that has no switching function."""
    return apply("ifelse", apply("==", at("code"), value), 1, 0)


def past(offset, then, otherwise):
    return apply("ifelse", apply(">", at("x"), 1.0 + offset), then, otherwise)


FAR = apply("*", apply("-", at("x"), 1), apply("-", at("x"), 1.000100005))


@pytest.mark.parametrize(
    ("rates", "stops_at"),
    [
        # `path` is 1 at the end of the first size tried, and `late` alone at the margin.
        (
            {
                "path": apply("ifelse", apply(">", apply("-", at("code"), at("late")), 0.5), 1, 0),
                "late": apply("ifelse", apply(">", FAR, 0), 1, 0),
            },
            1.00005,
        ),
        # `path` is 1 only in the middle of that size.
        (
            {
                "code": past(1.00005e-4, 2, past(6e-5, 0, past(4e-5, 1, 0))),
                "path": of_code(1),
                "late": of_code(2),
            },
            1.00004,
        ),
    ],
)
def test_regime_fold_with_a_first_switch_that_the_margin_misses(tmp_path, rates, stops_at):
    model = fold(rates, x=1.0, xc=[1.00005, 1.00005], rate_drop=1.0)
    values, _ = solved(tmp_path, model, regime_fold(1.0, 1e-4))
    np.testing.assert_allclose(values["x"], stops_at, rtol=0, atol=2e-8)


def test_regime_fold_located_without_being_held(tmp_path):
    raw = regime_fold(0.5, 1e-4, locate=("path", "late", "code"))
    values, found = solved(tmp_path, toy("regime_fold"), raw)
    np.testing.assert_allclose(values["x"], 2.0, rtol=0, atol=1e-9)
    assert found.switches == 2
    made = planned(tmp_path, toy("regime_fold"), regime_fold(0.5, 1e-4, hold=("path",)))
    assert made.returncode != 0 and "subcycle_locate_invalid" in made.stdout + made.stderr
