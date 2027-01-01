"""Planned runs whose right-hand sides switch on the state, and the documents behind them.

The configurations are those of `tests/conformance/switching`, which spec/toy-problems.md §1.13
solves exactly. A run is held to 1e-7 of the solution, relative or absolute below 1. The
integration tolerance is 1e-8 and each located crossing has the width of the bracket, so that is
what is left of an error that a missed crossing would make 1e-3 or more.
"""

import copy
import json
import subprocess
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator import RunOptions, UnsupportedError, load_plan, replay, run
from earthsci_integrator.operators import plan_problem
from earthsci_integrator.operators.sites import Sites, discover, shift_name, with_shifts
from made_plans import at, cellwise, derivative_of, document, op, structure, unknown, write_plan
from planner import PLANNER, needs_compiler, needs_planner
from switching_problem import lowered

pytestmark = needs_compiler
CONFORMANCE = Path(__file__).parents[2] / "tests/conformance"
HISTORY = RunOptions(history=True)
TIMES = np.arange(5.0, 201.0, 5.0)
METHODS = ["TRBDF2", "Kvaerno4", "Tsit5"]


def configured(name, directory="switching"):
    raw = json.loads((CONFORMANCE / directory / name).read_text())
    model = json.loads((CONFORMANCE / directory / raw["model"]).read_text())
    return raw, model


def planned(tmp_path, raw, model, alg=None):
    """Plan a configuration, with another method if `alg` is given."""
    raw = copy.deepcopy(raw)
    if alg is not None:
        raw["schedule"]["alg"] = alg
        for option in ("jacobian", "linsolve") if alg == "Tsit5" else ():
            raw["schedule"].pop(option, None)
    (tmp_path / "model.esm").write_text(json.dumps(model))
    (tmp_path / "case.run.json").write_text(json.dumps({**raw, "model": "model.esm"}))
    command = [PLANNER, tmp_path / "case.run.json", tmp_path / "plan"]
    subprocess.run(command, check=True, capture_output=True)
    return load_plan(tmp_path / "plan", options=HISTORY)


def switched(tmp_path, case, alg, **changes):
    raw, model = configured(f"{case}.TRBDF2.run.json")
    for key, value in changes.items():
        raw[key] = {**raw.get(key, {}), **value}
    return planned(tmp_path, raw, model, alg)


def exact(case, t):
    if case == "slide":
        return np.minimum(0.01 * t, 1.0)
    if case == "cross":
        return np.where(t <= 100, 0.01 * t, 1.0 + 0.1 * (t - 100))
    if case == "leave":
        return np.where(t <= 150, np.minimum(0.01 * t, 1.0), 1.0 + 5e-5 * (t - 150) ** 2)
    return np.stack(
        [
            np.minimum(0.01 * t, 1.0),
            np.where(t <= 125, 0.008 * t, 1.0 + 0.1 * (t - 125)),
            np.where(t <= 150, np.minimum(0.0125 * t, 1.0), 1.0 + 5e-5 * (t - 150) ** 2),
            np.minimum(0.02 * t, 3.5),
        ],
        axis=-1,
    )


def assert_solves(case, plan):
    plan = replace(plan.spec, output_times=TIMES)
    result = run(plan)
    assert result.succeeded, result.failure
    expected = exact(case, result.times).reshape(result.states.shape)
    error = np.abs(result.states - expected) / np.maximum(expected, 1.0)
    assert error.max() <= 1e-7
    # Another program, which rounds the same operations in its own way.
    again = replay(plan, result.tape)
    assert again.tape == result.tape
    np.testing.assert_allclose(again.states, result.states, rtol=1e-12)
    return result


# Runs


CASES = [
    *((case, alg) for case in ("slide", "cross", "leave", "cells") for alg in METHODS),
    ("cells_elementwise", "TRBDF2"),
    ("cross", "Rodas4"),
    ("slide", "BackwardEuler"),
]


@needs_planner
@pytest.mark.parametrize(("case", "alg"), CASES)
def test_a_configuration_against_its_exact_solution(tmp_path, case, alg):
    result = assert_solves(case, switched(tmp_path, case, alg))
    if case == "slide":
        on_it = result.states[np.isin(result.times, [100.0, 150.0, 200.0]), 0]
        np.testing.assert_allclose(on_it, 1.0, rtol=0, atol=1e-8)


@needs_planner
def test_a_smallest_step_does_not_keep_a_crossing_from_being_located(tmp_path):
    raw, model = configured("slide.TRBDF2.run.json")
    raw["step"]["dt"] = 10
    raw["schedule"]["control"]["dtmin"] = 1e-6
    assert_solves("slide", planned(tmp_path, raw, model))


@needs_planner
def test_coupled_sliding_surfaces_are_refused_with_the_node(tmp_path):
    plan = switched(tmp_path, "coupled", "TRBDF2")
    with pytest.raises(UnsupportedError, match="coupled") as error:
        run(plan)
    assert error.value.node == plan.spec.config.schedule.id


@needs_planner
def test_a_sliding_mode_of_a_rosenbrock_method_is_refused_by_name(tmp_path):
    with pytest.raises(UnsupportedError, match=r"sliding mode.*M\.x against M\.x_c.*Rosenbrock"):
        run(switched(tmp_path, "slide", "Rodas4"))


@needs_planner
def test_surfaces_that_read_no_state(tmp_path):
    """Each state is piecewise quadratic in time, which the method solves to 1e-9."""
    plan = switched(tmp_path, "state_free", None)
    surfaces = next(iter(plan.spec.problem.operators.values())).surfaces
    assert 0 < np.count_nonzero(~surfaces.state_free) < surfaces.state_free.size
    result = run(plan)
    cell = np.arange(1, 41)
    slope = np.select([cell == 3, cell == 7], [1.5, 0.5], 1.0)
    positions = plan.spec.problem.layout.positions
    final = {name: result.final_state[positions(name)] for name in ("M.x", "M.s", "M.z")}
    expected = np.where(cell == 3, 2.0, -2.0) + 2.0 - 0.375 / slope
    np.testing.assert_allclose(final["M.x"], expected, rtol=0, atol=1e-9)
    np.testing.assert_allclose(final["M.s"], 2.0, rtol=0, atol=1e-9)
    np.testing.assert_allclose(final["M.z"], 5.0, rtol=0, atol=1e-9)
    again = replay(plan, result.tape)
    np.testing.assert_allclose(again.final_state, result.final_state, rtol=1e-12)


@needs_planner
@pytest.mark.parametrize("alg", ["ForwardEuler", *METHODS, "Rodas4", "BackwardEuler"])
def test_every_comparison_starts_on_its_zero_side(tmp_path, alg):
    """The slopes are whole numbers held for 10 time units, so only rounding is left."""
    fixture = "plans/fixtures/zero_side"
    name = "forward_euler" if alg == "ForwardEuler" else "tsit5"
    raw, model = configured(f"{name}.run.json", fixture)
    if alg not in ("ForwardEuler", "Tsit5"):
        raw["schedule"] |= {"jacobian": "symbolic", "linsolve": "dense_lu"}
    plan = planned(tmp_path, raw, model, None if alg == "ForwardEuler" else alg)
    result = run(plan)
    positions = plan.spec.problem.layout.positions
    final = [result.final_state[positions(f"M.{name}")].item() for name in "cdef"]
    expected = [1, 2, 1, 2] if alg == "ForwardEuler" else [1, 2, 1, 1]
    np.testing.assert_allclose(final, expected, rtol=0, atol=1e-12)


@needs_planner
def test_a_frozen_operator_is_evaluated_as_written(tmp_path):
    raw, _ = configured("slide.TRBDF2.run.json")
    model = json.loads((CONFORMANCE / "toys/switch_zero_start.esm").read_text())
    raw["operators"]["f"] = {"select": {"components": "F"}}
    raw["schedule"]["frozen"] = ["f"]
    raw["step"]["dt"] = 1
    plan = planned(tmp_path, raw, model, "Rodas4")
    result = run(plan)
    positions = plan.spec.problem.layout.positions
    names = ("M.x", "M.y", "M.c", "M.n", "F.d")
    final = [result.final_state[positions(name)].item() for name in names]
    np.testing.assert_allclose(final, [2, 2, 0, 2, 2], rtol=0, atol=1e-12)


def test_held_inputs_and_surfaces_are_refused_together_on_a_leaf_that_locates(tmp_path):
    rate = op("ifelse", op("<", "M.x", 0.5), "M.h", 0.0)
    model = {
        "variables": {"x": unknown(0.0), "h": unknown(1.0)},
        "equations": [derivative_of("M.x", rate), derivative_of("M.h", 0.0)],
    }
    entry = {"writes": ["M.x"], "held": ["M.h"], "structure": structure()}
    documents = {("a", "rhs"): document({"M": model})}
    write_plan(tmp_path / "plan", documents, {"a": entry}, {"alg": "Tsit5"})
    refusal = r"of the operator 'a' with held inputs \(M\.h\) and 1 switching surfaces"
    with pytest.raises(UnsupportedError, match=refusal) as error:
        load_plan(tmp_path / "plan")
    assert error.value.node == "root"


# Programs


@pytest.mark.parametrize(
    "case",
    ["toy_robertson/rodas4", "cell_block_leaf/trbdf2_dense", "inverse_decay/auto"],
)
def test_a_plan_without_sites_has_the_program_of_one_that_is_not_searched(case, monkeypatch):
    fixture = CONFORMANCE / "plans/fixtures" / f"{case}.golden"
    made = load_plan(fixture, options=HISTORY).spec
    assert made.config.schedule.locates_surfaces
    monkeypatch.setattr(plan_problem, "_sites", not_searched)
    assert lowered(made) == lowered(load_plan(fixture, options=HISTORY).spec)


def not_searched(files, names):
    return Sites(), {}


@needs_planner
def test_a_solve_with_comparisons_before_a_leaf_with_surfaces(tmp_path, monkeypatch):
    """A solve gives z = (x / 2 + 1) / 2 while x > 1/2, and then x falls at the rate 1 to z and
    stays there. The mode at the start of the leaf's invocation is that of the solved z: with
    the z from before the first solve, which is 0, x would fall to 1/2.
    """
    model = {
        "esm": "2.1.0",
        "metadata": {"name": "solved"},
        "models": {
            "M": {
                "variables": {"x": unknown(1.0), "z": unknown(0.0)},
                "equations": [
                    {
                        "lhs": op("*", 2, "z"),
                        "rhs": op("+", op("*", 0.5, "x"), op("ifelse", op(">", "x", 0.5), 1, 0)),
                    },
                    derivative_of("x", op("ifelse", op(">", "x", "z"), -1, 0.5)),
                ],
            }
        },
    }
    solve = {
        "id": "solve",
        "solve": "alg",
        "unknowns": ["M.z"],
        "method": {"newton": {}, "converged": {"residual": 1e-14}, "maxiter": 50},
    }
    control = {"reltol": 1e-8, "abstol": 1e-10, "dt_scope": "global"}
    raw = {
        "esm_integrator": "0.1.0",
        "operators": {
            "alg": {"select": {"terms": ["M.residual[1]"]}},
            "move": {"select": {"terms": ["M"]}},
        },
        "step": {"dt": 0.5},
        "time": {"start": 0.0, "end": 1.5},
        "schedule": {
            "id": "root",
            "sequence": [solve, {"leaf": "move", "alg": "Tsit5", "control": control}],
        },
    }
    plan = planned(tmp_path, raw, model)
    operators = plan.spec.problem.operators
    assert operators["alg"].surfaces is None
    assert operators["move"].surfaces.slots.tolist() == [0]
    assert plan.spec.problem.surfaces == 1

    def solve_alone(spec):
        return lowered(
            replace(spec, config=replace(spec.config, schedule=spec.config.schedule.children[0]))
        )

    made = run(plan)
    assert made.succeeded
    x = plan.spec.problem.layout.positions("M.x")
    np.testing.assert_allclose(
        [boundary.u[x][0] for boundary in made.checkpoints],
        [1.0, 0.75, 0.6875, 0.671875],
        atol=1e-8,
    )
    monkeypatch.setattr(plan_problem, "_sites", not_searched)
    assert solve_alone(plan.spec) == solve_alone(load_plan(tmp_path / "plan", options=HISTORY).spec)


# Documents


def comparing(comparison, left="M.x", right="M.c"):
    rate = op("ifelse", op(comparison, left, right), 1.0, 2.0)
    parameter = {"type": "parameter", "default": 0.5}
    variables = {"x": unknown(0.0), "c": parameter}
    equations = [derivative_of("M.x", rate)]
    return document({"M": {"variables": variables, "equations": equations}})


@pytest.mark.parametrize(("comparison", "side"), [("<", 1), ("<=", -1), (">", -1), (">=", 1)])
def test_the_zero_side_of_a_comparison(comparison, side):
    (site,) = discover(comparing(comparison))
    assert (site.zero_side, site.state_free) == (side, False)
    (site,) = discover(comparing(comparison, left="t"))
    assert (site.zero_side, site.state_free) == (side, True)


def test_a_comparison_of_parameters_is_no_site():
    assert list(discover(comparing("<", left="M.c"))) == []


def test_observeds_that_share_others_are_each_looked_up_once():
    """Forty observeds, each the sum of the one before and itself, are 2**40 terms in all."""
    made = comparing("<", left="M.o40")
    model = made["models"]["M"]
    for k in range(41):
        model["variables"][f"o{k}"] = unknown(0.0)
        value = op("+", f"M.o{k - 1}", f"M.o{k - 1}") if k else "M.x"
        model["equations"].append({"lhs": f"M.o{k}", "rhs": value})
    (site,) = discover(made)
    assert not site.state_free


@needs_planner
@pytest.mark.parametrize("case", ["cells", "cells_elementwise"])
def test_the_derivatives_follow_the_side_that_is_held(tmp_path, case):
    """Arms `a - k x` and `c t - b - 2 k x`, whose derivatives are single products."""
    raw, model = configured(f"{case}.TRBDF2.run.json")
    equation = model["models"]["M"]["equations"][0]
    elementwise = case == "cells_elementwise"
    rate = equation["rhs"] if elementwise else equation["rhs"]["values"][0]["expr"]
    decay = op("*", "k", "x" if elementwise else at("x"))
    condition, below, above = rate["args"]
    rate["args"] = [condition, op("-", below, decay), op("-", above, op("*", 2, decay))]
    k, c = 1e-4, [0.0, 0.0, 1e-4, 0.0]
    model["models"]["M"]["variables"]["k"] = {"type": "parameter", "units": "1/s", "default": k}
    problem = planned(tmp_path, raw, model, "Rodas4").spec.problem
    (operator,) = problem.operators.values()
    u, p = jnp.zeros(4), jnp.asarray(problem.p)
    # The state is below every threshold, and a shift of -infinity holds it above.
    for shift, is_below in ((None, True), (np.inf, True), (-np.inf, False)):
        given = p if shift is None else jnp.concatenate([p, jnp.full(4, shift)])
        jacobian = operator.jac(u, given, 50.0, ()).value.ravel()  # one block of one state per cell
        expected = -k if is_below else -2 * k
        np.testing.assert_allclose(jacobian, [expected] * 4, rtol=1e-12)
        slope = operator.ft(u, given, 50.0, ()).value
        np.testing.assert_allclose(slope, 0.0 if is_below else c, rtol=1e-12)


@needs_planner
def test_a_change_of_side_compiles_nothing(tmp_path):
    result = run(switched(tmp_path, "cells", "TRBDF2"), saveat=TIMES)
    assert result.compilations == 1


def test_a_document_without_the_sites_is_left_as_it_is():
    sites = Sites()
    number = sites.number(next(iter(discover(comparing("<")))))
    assert with_shifts(comparing("<", left="t"), sites, [number]) is None
    shifted = json.dumps(with_shifts(comparing("<"), sites, [number]))
    assert shift_name(number) in shifted


@pytest.mark.parametrize("time_switch", [False, True])
def test_two_pointwise_sites_take_constant_grid_calls(
    tmp_path, monkeypatch, time_switch, host_callbacks
):
    seen = []
    original = plan_problem.PlannedOperator.rhs

    def counted(self, u, p, t, forcing):
        jax.debug.callback(seen.append, t)
        return original(self, u, p, t, forcing)

    monkeypatch.setattr(plan_problem.PlannedOperator, "rhs", counted)

    def calls(n):
        seen.clear()
        x = at("M.x")
        above = op("ifelse", op(">", x, 1.0), -2.0, -1.0)
        if time_switch:
            above = op("ifelse", op("<", "t", 1.0), above, -3.0)
        rate = op("ifelse", op("<", x, 0.0), 1.0, above)
        grid = op("makearray", regions=[[[1, n]]], values=[cellwise(rate, n)])
        model = {
            "variables": {"x": unknown(0.0, "cell")},
            "equations": [derivative_of("M.x", grid)],
        }
        entry = {"writes": ["M.x"], "structure": structure()}
        documents = {("a", "rhs"): document({"M": model}, n)}
        path = write_plan(tmp_path / str(n), documents, {"a": entry}, {"alg": "Tsit5"})
        spec = load_plan(path).spec
        assert spec.problem.surfaces == 2 * n + time_switch
        result = run(spec)
        jax.effects_barrier()
        assert result.succeeded
        np.testing.assert_allclose(result.final_state, 0.0, atol=1e-12)
        return len(seen)

    assert calls(4) == calls(64) > 0
