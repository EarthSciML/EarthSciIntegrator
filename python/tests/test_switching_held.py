"""Leaves with switching surfaces beside inputs that they hold during each step.

A held input is a constant of the step, so the rates that decide the side of a surface have the
value from the start of the step that the state belongs to (spec/plan.md §5.4.1,
spec/methods.md §16.3). The planned models are those of the fixtures `held_switching_start`,
`held_inputs` and `held_lifted_observed`, each with a closed form.
"""

import json
import subprocess
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator import RunOptions, UnsupportedError, load_plan, replay, run
from earthsci_integrator.host.tape import LeafRecord
from earthsci_integrator.program.carry import TrialHolds
from earthsci_integrator.program.forcing import ForcingEpochs
from earthsci_integrator.program.method import Equations
from earthsci_integrator.program.step_start import Lasting, StepStart
from earthsci_integrator.schedule import Control
from made_plans import derivative_of, op, unknown
from plain_schedule import HeldTerm
from planner import PLANNER, needs_compiler, needs_planner
from switching_problem import Switching, spec_for, steps_of

FIXTURES = Path(__file__).parents[2] / "tests/conformance/plans/fixtures"
LINEAR = 1e-12
"""Relative. The steps are linear in the states once the inputs are held, so what is left is
rounding, and the width to which a crossing is located."""


def planned(tmp_path, fixture, case, edit=lambda model, config: None):
    """Plan a configuration of a fixture after `edit`."""
    model = json.loads((FIXTURES / fixture / "model.esm").read_text())
    config = json.loads((FIXTURES / fixture / f"{case}.run.json").read_text())
    edit(model, config)
    (tmp_path / "model.esm").write_text(json.dumps(model))
    (tmp_path / "case.run.json").write_text(json.dumps({**config, "model": "model.esm"}))
    command = [PLANNER, tmp_path / "case.run.json", tmp_path / "plan"]
    subprocess.run(command, check=True, capture_output=True)
    return load_plan(tmp_path / "plan", options=RunOptions(history=True)).spec


def completed(spec):
    """Run, and assert that the recorded steps lead to the same states.

    The replay is another program, whose operations may be rounded in their own way.
    """
    result = run(spec)
    assert result.succeeded, result.failure
    again = replay(spec, result.tape)
    np.testing.assert_allclose(again.final_state, result.final_state, rtol=1e-12, atol=1e-14)
    return result


def values(spec, result, *names):
    positions = spec.problem.layout.positions
    return np.concatenate([result.final_state[positions(name)] for name in names])


def first_record(result):
    return next(record for record in result.tape.records if isinstance(record, LeafRecord))


# The start of an invocation


@needs_compiler
@needs_planner
@pytest.mark.parametrize("case", ["rodas4", "tsit5"])
def test_a_start_on_the_surface_follows_the_held_rate(tmp_path, case):
    """`x` starts on the surface, where the comparison is false, and the held rate 0.5 carries it
    upward. From the side below, the first step would be a crossing within rounding of 0."""
    spec = planned(tmp_path, "held_switching_start", case)
    result = completed(spec)
    assert steps_of(result)[0, 1] > 1e-6
    final = values(spec, result, "M.x", "Rad.y", "S.c")
    np.testing.assert_allclose(final, [1.5, 0.5, 2.0], rtol=LINEAR)


@needs_compiler
@needs_planner
@pytest.mark.parametrize("dt0", [None, 1.0])
def test_a_start_whose_first_attempts_are_rejected(tmp_path, dt0):
    """The side does not depend on the size of the step, so a rejection does not change it."""

    def edit(model, config):
        s = model["models"]["S"]
        s["variables"]["z"] = unknown(0.0) | {"units": "1"}
        rate = op("*", 4, op("sin", op("*", 40, "t")))
        s["equations"].append(derivative_of("z", rate))
        if dt0 is not None:
            config["schedule"]["sequence"][0]["control"]["dt0"] = dt0

    spec = planned(tmp_path, "held_switching_start", "tsit5", edit)
    result = completed(spec)
    if dt0 is not None:
        assert first_record(result).rejected > 1
    assert steps_of(result)[0, 1] > 1e-6
    final = values(spec, result, "M.x", "Rad.y", "S.c")
    np.testing.assert_allclose(final, [1.5, 0.5, 2.0], rtol=LINEAR)


@needs_compiler
@needs_planner
@pytest.mark.parametrize("case", ["rodas4", "tsit5"])
def test_a_crossing_in_the_middle_of_a_step(tmp_path, case):
    """`x` rises from 0.75 at the held rate 0.5 and meets the surface at 0.5."""

    def edit(model, config):
        model["models"]["M"]["variables"]["x"]["default"] = 0.75
        config["schedule"]["sequence"][0]["control"]["dt0"] = 1

    spec = planned(tmp_path, "held_switching_start", case, edit)
    result = completed(spec)
    np.testing.assert_allclose(steps_of(result)[0], [0.0, 0.5], rtol=0, atol=1e-12)
    final = values(spec, result, "M.x", "Rad.y", "S.c")
    np.testing.assert_allclose(final, [1.25, 0.5, 1.5], rtol=LINEAR)


def with_two_values(model, component, value):
    """Give a component a parameter of two elements, and return its equations."""
    model["index_sets"] = {"k": {"kind": "interval", "size": 2}}
    model["models"][component]["variables"]["T"] = {
        "type": "parameter",
        "shape": ["k"],
        "default": [value, value],
    }
    return model["models"][component]["equations"]


def beyond_on_the_lower_side(model, config):
    """The value below the surface is missing where `x` is 1."""
    equations = with_two_values(model, "S", 1.0)
    model["models"]["M"]["variables"]["x"]["default"] = 0.0
    equations[0]["rhs"]["args"][2] = op("index", "T", op("+", "M.x", 2))
    equations[0]["rhs"] = op("-", equations[0]["rhs"], "c")


def beyond_in_the_held_value(model, config):
    equations = with_two_values(model, "Rad", 0.5)
    model["models"]["M"]["variables"]["x"]["default"] = 0.0
    equations[0]["rhs"] = op("index", "T", op("+", "M.x", 2))


def beyond_on_the_upper_side(model, config):
    """The value above the surface is missing, which `x` reaches at 0.5."""
    equations = with_two_values(model, "S", 1.0)
    equations[0]["rhs"]["args"][0]["args"][1] = 1.25
    equations[0]["rhs"]["args"][1] = op("index", "T", op("+", "Rad.y", 2))
    equations[0]["rhs"] = op("-", equations[0]["rhs"], "c")


@needs_compiler
@needs_planner
@pytest.mark.parametrize("case", ["rodas4", "tsit5"])
@pytest.mark.parametrize(
    "edit", [beyond_on_the_lower_side, beyond_in_the_held_value, beyond_on_the_upper_side]
)
def test_a_fault_while_the_side_is_decided(tmp_path, case, edit):
    """Each document reads element 3 of an array of two. Loading evaluates the model's own state,
    where it does not, and the run starts at `x` = 1."""
    spec = planned(tmp_path, "held_switching_start", case, edit)
    u0 = spec.problem.u0.copy()
    u0[spec.problem.layout.positions("M.x")] = 1.0
    result = run(replace(spec, problem=replace(spec.problem, u0=u0)))
    assert not result.succeeded
    assert "index 3, outside 1..2" in result.failure.message
    reached = 0.5 if edit is beyond_on_the_upper_side else 0.0
    np.testing.assert_allclose(result.failure.time, reached, rtol=0, atol=1e-12)


def push_that_ends(model, config):
    """Hold a rate for `x` that is 1 in steps of at least 0.5 and 0 in shorter ones.

    The first attempt has size 1. `z` makes the leaf reject it, and take only short steps.
    """
    rad, s = (model["models"][name] for name in ("Rad", "S"))
    rad["variables"]["h"] = {"type": "parameter", "units": "1", "default": 1.0}
    rad["equations"][0]["rhs"] = op("ifelse", op("<", "h", 0.5), 0, 1)
    s["variables"]["z"] = unknown(0.0) | {"units": "1"}
    s["equations"].append(derivative_of("z", op("*", 4, op("sin", op("*", 40, "t")))))
    leaf = config["schedule"]["sequence"][0]
    leaf["bind_dt"] = {"Rad.h": "leaf"}
    leaf["control"]["dt0"] = 1


@needs_compiler
@needs_planner
def test_a_held_input_that_depends_on_the_size_of_the_step_is_refused(tmp_path):
    spec = planned(tmp_path, "held_switching_start", "tsit5", push_that_ends)
    refusal = "held inputs beside switching surfaces and a parameter bound to the leaf's step"
    with pytest.raises(UnsupportedError, match=refusal) as error:
        run(spec)
    assert error.value.node == "adaptive"


@needs_compiler
@needs_planner
def test_beside_a_frozen_operator_each_attempt_decides_with_its_own_held_input(tmp_path):
    """The accepted steps hold a rate of 0, so `x` stays on the surface, where `c` has rate 1."""

    def edit(model, config):
        push_that_ends(model, config)
        model["models"]["Q"] = {
            "variables": {"q": unknown(0.0) | {"units": "1"}},
            "equations": [derivative_of("q", 2)],
        }
        config["operators"]["q"] = {"select": {"components": "Q"}}
        config["schedule"]["sequence"][0]["frozen"] = ["q"]

    spec = planned(tmp_path, "held_switching_start", "tsit5", edit)
    result = completed(spec)
    first = first_record(result)
    assert first.rejected > 0 and max(h for _, h in first.steps) < 0.5
    final = values(spec, result, "M.x", "Q.q", "S.c")
    np.testing.assert_allclose(final, [1.0, 2.0, 1.0], rtol=LINEAR)


# Crossings, with operators written by hand


def test_a_crossing_is_decided_with_the_value_its_step_held(modes):
    """`x' = o`, where `o = 0.9 - x` is held, and so 0.9 in the step from 0 that meets `x = 1`.

    With that rate the trajectory crosses. The value at the crossing, -0.1, would hold it below.
    """
    formulas = {"o": lambda xp, u, p, t, o: 0.9 - u[:1]}
    push = HeldTerm(
        "push",
        np.array([0]),
        lambda xp, u, p, t, o: o("o"),
        formulas=formulas,
        observeds=("o",),
        held=("o",),
    )
    own = Switching(lambda xp, u, t, side: 0.0 * u, lambda xp, u, t: u[:1] - 1.0, 1, 1)
    control = Control(reltol=1e-6, abstol=1e-8, dt0=2.0)
    spec = spec_for(own, [0.0], push, tf=2.0, control=control)
    node = replace(spec.config.schedule, operators=("switching", "push"))
    spec = replace(spec, config=replace(spec.config, schedule=node))
    result = run(spec)
    jax.effects_barrier()
    assert result.succeeded
    np.testing.assert_allclose(steps_of(result)[0], [0.0, 1.0 / 0.9], rtol=1e-12)
    assert modes[:2] == [([-1], []), ([1], [])]
    taken = [*modes]
    modes.clear()
    again = replay(spec, result.tape)
    jax.effects_barrier()
    assert modes == taken
    np.testing.assert_allclose(again.final_state, result.final_state, rtol=1e-12)


def array_push():
    return HeldTerm(
        "push",
        np.array([0]),
        lambda xp, u, p, t, o: xp.diff(o("rates")),
        formulas={"rates": lambda xp, u, p, t, o: u[0] + xp.array([1.0, 3.0])},
        observeds=("rates",),
        held=("rates",),
        states=1,
    )


def test_switching_watch_infers_the_shape_of_a_held_array():
    """The difference of the two held rates carries x through 1 at t = 0.5."""
    own = Switching(lambda xp, u, t, side: 0.0 * u, lambda xp, u, t: u[:1] - 1.0, 1, 1)
    spec = spec_for(own, [0.0], array_push(), tf=1.0, control=Control(dt0=1.0))
    node = replace(spec.config.schedule, operators=("switching", "push"))
    result = completed(replace(spec, config=replace(spec.config, schedule=node)))
    np.testing.assert_allclose(steps_of(result)[0], [0.0, 0.5], atol=LINEAR, rtol=0)
    np.testing.assert_allclose(result.final_state, [2.0], rtol=LINEAR)


# Held inputs without surfaces


def test_step_start_binds_an_active_operator_once(monkeypatch):
    calls = []
    given = HeldTerm.given

    def counted(operator, values):
        calls.append(values)
        return given(operator, values)

    monkeypatch.setattr(HeldTerm, "given", counted)
    u = jnp.zeros(1)
    equations = Equations(
        (array_push(),), (slice(None),), slice(None), u, lambda h: u, ForcingEpochs(())
    )
    start = StepStart({"push": ("rates",)}, (), (), {})
    last = Lasting((), TrialHolds((), ()))
    bound, _, _ = start.equations(equations, u, 0.0, 1.0, last)
    assert len(calls) == 1
    np.testing.assert_array_equal(bound.operators[0].now_given["rates"], [1.0, 3.0])


@needs_compiler
@needs_planner
def test_a_held_observed_declared_without_a_shape(tmp_path):
    """A leaf holds `K = c0 (1 + a)`, which its definition spreads over the cells of `a`.

    Each linearized step is then backward Euler of every cell's relaxation towards `g`.
    """
    spec = planned(tmp_path, "held_lifted_observed", "split")
    result = completed(spec)
    a, g, age = np.array([[1.0, 0.5], [2.0, 1.5], [0.25, 3.0]]), np.array([3.0, 1.0, 2.0]), 1.0
    for _ in range(round(result.final_time)):
        rate = 0.5 * (1.0 + a)
        weight = rate / (1.0 + rate)
        g = (g + (weight * a).sum(axis=1)) / (1.0 + weight.sum(axis=1))
        a = (1.0 - weight) * a + weight * g[:, None]
        age -= 0.5 * age
    final = values(spec, result, "Host.a", "Host.g", "Mtc.age")
    np.testing.assert_allclose(final, [*a.ravel(order="F"), *g, age], rtol=LINEAR)


@needs_compiler
@needs_planner
def test_each_substep_of_a_leaf_holds_its_own_value(tmp_path):
    def edit(model, config):
        config["step"]["dt"] = 120
        leaf = config["schedule"]["sequence"][0]
        leaf["alg"], leaf["dt"] = "ForwardEuler", 60
        del leaf["linsolve"]

    def heat(temperature):
        return -0.0002 * (temperature - 250.0) * (temperature / 290.0)

    spec = planned(tmp_path, "held_inputs", "split", edit)
    result = completed(spec)
    temperature = 290.0
    for _ in range(round(result.final_time / 120.0)):
        for _ in range(2):
            temperature += 60.0 * (0.001 * (295.0 - temperature) + 0.5 * heat(temperature))
        temperature += 120.0 * heat(temperature)
    np.testing.assert_allclose(values(spec, result, "Asm.T"), [temperature], rtol=LINEAR)
