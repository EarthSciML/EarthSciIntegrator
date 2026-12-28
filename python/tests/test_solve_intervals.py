"""Solve nodes in schedules whose steps depend on the state that a solve leaves.

The problems made here are compared with a plain-Python walk whose solves are those of
`plain_solve`, and the plans with the closed forms of spec/toy-problems.md §1.13 and §1.14, which
the tests of the other implementations have too.
"""

import json
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import plain_solve as plain
from earthsci_integrator import ConfigError, RunOptions, UnsupportedError, load_plan, replay, run
from earthsci_integrator.host.tape import (
    LeafRecord,
    MacroRecord,
    MapRecord,
    SolveRecord,
    SubcycleRecord,
)
from earthsci_integrator.schedule import (
    AlternateMethod,
    MacroStep,
    MapNode,
    MaximumLimit,
    Newton,
    ObservedLimit,
    SequenceNode,
    StrangNode,
    SubcycleNode,
    SubcycleTolerance,
)
from hand_built import leaf
from interval_problem import LimitFormula, MapFormula
from plain_run import spec_of
from plain_schedule import HeldTerm, PlainSchedule
from planner import PLANNER, needs_compiler, needs_planner
from solve_cases import TOLERANCE, solve_node
from solve_schedules import NEWTON, coupled_problem, drain, grow, pair, pair_jacobian
from test_chosen_intervals import compared

FIXTURES = Path(__file__).parents[2] / "tests/conformance/plans/fixtures"

# Problems made here

LIMIT = LimitFormula(lambda xp, u, p, t: 0.05 / (0.1 + u[2] * u[2]))
HALVE = MapFormula("halve", np.array([1]), lambda xp, u, p, t, dt: xp.stack([0.5 * u[1] + u[2]]))


class Solves:
    """The solves of a plain run, with the work of all of them."""

    def __init__(self):
        self.counts = None

    def __call__(self, u, p, t):
        equations = plain.Equations(
            residual=lambda z: pair(z, u[:2], np), jacobian=lambda z: pair_jacobian(z, np), size=2
        )
        self.counts = equations.counts = self.counts or equations.counts
        z, iterations, _ = plain.solved(
            equations, u[2:], plain.newton(backtracking=True), tolerance=TOLERANCE, maxiter=100
        )
        return z, iterations


def _kick(xp, u, p, t, _):
    """A short pulse, which the steps before it do not foresee."""
    return xp.stack([3.0 * xp.exp(-(((t - 0.4) / 0.02) ** 2)) + 0.0 * u[0]])


def problem_and_solve(**method):
    problem = coupled_problem()
    operators = {
        "pair": problem.operators["pair"],
        "kick": HeldTerm("kick", np.array([0]), _kick, states=4),
        "grow": HeldTerm("grow", np.array([0]), lambda xp, u, p, t, _: grow(u, p, t, xp), states=4),
        "drain": HeldTerm(
            "drain", np.array([1]), lambda xp, u, p, t, _: drain(u, p, t, xp), states=4
        ),
    }
    problem = replace(
        problem, operators=operators, limits={"Box.lim": LIMIT}, maps={"halve": HALVE}
    )
    return problem, solve_node(problem, "middle", **{**NEWTON, **method})


def solving_run(problem, node, *, step=None, **tolerances):
    given = {"step": step} if step else {}
    spec = spec_of(
        problem, node, (0.0, 1.0), None if step else 0.25, [0.5, 1.0], history=True, **given
    )
    solves = Solves()
    walk = PlainSchedule(
        problem,
        spec.config,
        maps={"halve": HALVE.plain()},
        limits={"Box.lim": lambda u, p, t: LIMIT.formula(np, u, p, t)},
        solves={"pair": solves},
    )
    result = compared(spec, walk, **tolerances)
    made = {name: value for name, value in result.solves._asdict().items() if value}
    assert made == {name: value for name, value in solves.counts.items() if value}
    return result, walk


def sequence(*children, node_id="root"):
    return SequenceNode(id=node_id, children=children)


GROW, DRAIN = leaf("grow", "grow", alg="ForwardEuler"), leaf("drain", "drain", alg="Heun")
LIMITS = (ObservedLimit("Box.lim"), MaximumLimit(0.09))


@pytest.mark.parametrize("after", [None, "middle", "halve"])
def test_macro_steps_limited_after_a_solve(after):
    problem, node = problem_and_solve()
    children = node, MapNode(id="halve", operator="halve"), GROW, DRAIN
    result, _ = solving_run(
        problem, sequence(*children), step=MacroStep(limits=LIMITS, after=after)
    )
    reasons = {r.reason for r in result.tape.records if isinstance(r, MacroRecord)}
    assert {"Box.lim", "max"} <= reasons


@pytest.mark.parametrize("after", [None, "middle"])
def test_substeps_limited_after_a_solve(after):
    problem, node = problem_and_solve()
    child = sequence(node, StrangNode(id="split", children=(GROW, DRAIN)), node_id="child")
    solving_run(problem, SubcycleNode(id="parts", child=child, limits=LIMITS, after=after))


@pytest.mark.parametrize("after", [None, "middle"])
@pytest.mark.parametrize("limits", [(), LIMITS])
def test_rejected_trials_leave_no_solution(after, limits):
    """The next solve starts from the unknowns that the last accepted substep left, and the work
    of the trials that were rejected is counted."""
    problem, node = problem_and_solve()
    kicked = leaf("grow", "grow", "kick", alg="ForwardEuler")
    parts = SubcycleNode(
        id="parts",
        child=sequence(node, kicked, node_id="child"),
        after=after,
        limits=limits,
        tolerance=SubcycleTolerance(reltol=2e-4, abstol=1e-7),
    )
    result, walk = solving_run(problem, sequence(parts, DRAIN), state_rtol=1e-9, time_rtol=1e-6)
    recorded = [r for r in result.tape.records if isinstance(r, SolveRecord)]
    assert walk.rejected_trials > 1
    # A trial makes the solves of its whole step and of its second half, and without `after`
    # also that of its first half. Those of the whole step are never recorded.
    trials = len(recorded) // 2 + walk.rejected_trials
    leading = len(recorded) // 2 if after else 2 * trials
    assert result.solves.attempts == leading + trials


def test_solutions_and_recoveries_that_outgrow_their_buffers():
    """A program that is compiled again records what one with enough room does."""
    problem, node = problem_and_solve(
        iteration=Newton(),
        maxiter=1,
        recover=(AlternateMethod(iteration=Newton(), linesearch="backtracking", maxiter=60),),
    )
    parts = SubcycleNode(
        id="parts",
        child=sequence(node, GROW, node_id="child"),
        limits=(MaximumLimit(2.0**-13),),
    )
    result = run(spec_of(problem, parts, (0.0, 1.0), 1.0, [1.0], history=True))
    assert result.succeeded
    assert result.compilations == 2
    records = [r for r in result.tape.records if isinstance(r, SolveRecord)]
    assert len(records) == 2**13
    recovered = [(r.path, r.t, r.iterations, r.recover) for r in records if r.recover]
    assert recovered
    assert [(r.path, r.t, r.iterations, r.actions) for r in result.recoveries] == recovered


# Plans


def finished(directory):
    plan = load_plan(directory, options=RunOptions(history=True))
    result = run(plan)
    assert result.succeeded, result.failure
    again = replay(plan, result.tape)
    assert again.tape == result.tape
    np.testing.assert_allclose(again.final_state, result.final_state, rtol=1e-13)
    layout = plan.spec.problem.layout
    return result, lambda name: result.final_state[layout.positions(name)]


def sizes(result, kind):
    return [record.dt for record in result.tape.records if isinstance(record, kind)]


def reasons_of(result):
    return [record.reason for record in result.tape.records if isinstance(record, MacroRecord)]


CLOSE = {"rtol": 0, "atol": 1e-12}
ROOT = 0.6823278038280195
ROOTS = np.array([0.2367329038645632, ROOT, 1.0])


@needs_compiler
def test_a_plan_whose_step_limits_follow_a_solve():
    result, value = finished(FIXTURES / "toy_solve_limit/after.golden")
    assert reasons_of(result) == ["Box.lim"] * 7 + ["tstop"]
    np.testing.assert_allclose(sizes(result, MacroRecord), [0.14] * 7 + [0.02], **CLOSE)
    assert sizes(result, SolveRecord) == sizes(result, MacroRecord)
    expected = (1 - 0.14 * ROOT) ** 7 * (1 - 0.02 * ROOT)
    np.testing.assert_allclose(value("Box.x"), [expected], **CLOSE)
    np.testing.assert_allclose(value("Box.z"), [ROOT], **CLOSE)


@needs_compiler
def test_a_plan_whose_step_limits_precede_a_solve():
    result, value = finished(FIXTURES / "toy_solve_limit/before.golden")
    assert (reasons_of(result), sizes(result, MacroRecord)) == (["max"], [1.0])
    np.testing.assert_allclose(value("Box.x"), [1 - ROOT], **CLOSE)


@needs_compiler
@pytest.mark.parametrize("case", ["after", "scalar"])
def test_a_plan_whose_substep_limits_follow_a_solve(case):
    result, value = finished(FIXTURES / f"toy_subcycle_limit/{case}.golden")
    assert [r.n for r in result.tape.records if isinstance(r, SubcycleRecord)] == [12]
    np.testing.assert_allclose(sizes(result, SolveRecord), [0.09] * 11 + [0.01], **CLOSE)
    expected = (1 - 0.09 * ROOTS) ** 11 * (1 - 0.01 * ROOTS)
    np.testing.assert_allclose(value("Box.x"), expected, **CLOSE)
    np.testing.assert_allclose(value("Box.z"), ROOTS, **CLOSE)


@needs_compiler
def test_a_plan_whose_substep_limits_precede_a_solve():
    result, value = finished(FIXTURES / "toy_subcycle_limit/before.golden")
    assert [r.n for r in result.tape.records if isinstance(r, SubcycleRecord)] == [1]
    np.testing.assert_allclose(value("Box.x"), 1 - ROOTS, **CLOSE)


@needs_compiler
def test_a_plan_whose_substep_limits_follow_a_map():
    result, value = finished(FIXTURES / "toy_subcycle_limit/after_map.golden")
    limit = 0.1 / 1.01
    made = sizes(result, LeafRecord)
    np.testing.assert_allclose(made, [limit] * 10 + [1 - 10 * limit], **CLOSE)
    assert sizes(result, MapRecord) == sizes(result, SolveRecord) == made
    expected = (ROOTS + 0.01) * (1 - made[-1] * ROOTS)
    np.testing.assert_allclose(value("Box.x"), expected, **CLOSE)


@needs_compiler
def test_a_plan_whose_substeps_follow_from_a_tolerance():
    """The bounds are those of the other implementations' tests: the exact decay to 5 percent."""
    result, value = finished(FIXTURES / "toy_subcycle_groups/tolerance_whole.golden")
    (record,) = [r for r in result.tape.records if isinstance(r, SubcycleRecord)]
    assert record.n >= 2
    assert record.n % 2 == 0
    exact = np.exp(-np.array([1.0, 40.0]) * value("Box.z"))
    assert np.all(np.abs(value("Box.x") - exact) <= 0.05 * exact + 1e-6)


@needs_compiler
@pytest.mark.parametrize("case", ["limits", "faq", "tolerance"])
def test_a_plan_with_groups_is_refused(case):
    with pytest.raises(UnsupportedError, match="a subcycle with group") as error:
        load_plan(FIXTURES / f"toy_subcycle_groups/{case}.golden")
    assert error.value.node == "groups"


# Limits that read observeds which a sequence hands on


def handing(tmp_path, *, passes=True):
    """Plan the substeps of `toy_subcycle_limit` with a map that reads the limit's observed."""
    fixture = FIXTURES / "toy_subcycle_limit"
    config = json.loads((fixture / "after.run.json").read_text())
    model = json.loads((fixture / config["model"]).read_text())
    box = model["models"]["Box"]
    box["variables"]["w"] = {"type": "unknown", "shape": ["cell"], "default": 0.0}
    decay = next(
        e for e in box["equations"] if isinstance(e["lhs"], dict) and e["lhs"]["op"] == "D"
    )
    still = json.loads(json.dumps(decay).replace('"x"', '"w"'))
    still["rhs"] = 0.0
    box["equations"].append(still)
    config["operators"]["keep"] = {"map": {"Box.w": "Box.k"}}
    config["schedule"]["subcycle"]["sequence"].insert(1, {"id": "keep", "map": "keep"})
    config["passes"] = {"handed_observeds": passes}
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "model.esm").write_text(json.dumps(model))
    (tmp_path / "case.run.json").write_text(json.dumps({**config, "model": "model.esm"}))
    command = [PLANNER, tmp_path / "case.run.json", tmp_path / "plan"]
    subprocess.run(command, check=True, capture_output=True)
    return tmp_path / "plan"


@needs_compiler
@needs_planner
def test_limits_read_what_a_sequence_hands_on(tmp_path):
    directory = handing(tmp_path / "with")
    (entry,) = json.loads((directory / "plan.json").read_text())["handed"]
    assert {path.split(".")[-2] for path in entry["readers"]} == {"limit", "map"}
    result, value = finished(directory)
    apart, _ = finished(handing(tmp_path / "without", passes=False))
    assert result.tape == apart.tape
    np.testing.assert_array_equal(result.final_state, apart.final_state)
    np.testing.assert_allclose(value("Box.w"), ROOTS + 0.01, **CLOSE)
    np.testing.assert_allclose(sizes(result, SolveRecord), [0.09] * 11 + [0.01], **CLOSE)


@needs_compiler
@needs_planner
def test_a_limit_that_is_evaluated_elsewhere_is_not_handed_values(tmp_path):
    path = handing(tmp_path) / "plan.json"
    plan = json.loads(path.read_text())
    plan["handed"][0]["from"] = 0
    path.write_text(json.dumps(plan))
    with pytest.raises(ConfigError, match="before another child"):
        load_plan(path.parent)
