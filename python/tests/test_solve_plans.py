"""Solve nodes of plans, whose algebraic operators are compiled from the plans' documents."""

import json
import subprocess
from dataclasses import fields, is_dataclass
from pathlib import Path

import numpy as np
import pytest

from agree import assert_agree
from earthsci_integrator import load_plan, replay, run
from earthsci_integrator.host.tape import SolveRecord
from earthsci_integrator.operators.toy import toy_problem
from earthsci_integrator.problem import RunOptions
from earthsci_integrator.schedule import SolveNode, walk
from planner import PLANNER, needs_compiler, needs_planner
from solve_cases import solve_node, spec_of

CONFORMANCE = Path(__file__).parents[2] / "tests" / "conformance"
FIXTURES = CONFORMANCE / "plans" / "fixtures"
CUBIC = (0.6823278038280193, 1.0, 1.2134116627622296, 1.378796700129551)
PICARD = (0.2367329038645632, 0.4238537990697833, 0.5673642266809228, 0.6823278038280195)
STIFF = (1.1147471097045167, 1.5159802276928207, 1.787609408374904, 2.0)

pytestmark = needs_compiler


def solved(case):
    fixture, _, name = case.partition("/")
    spec = load_plan(FIXTURES / fixture / f"{name}.golden", options=RunOptions(history=True)).spec
    return spec, run(spec)


def solutions(result):
    return [record for record in result.tape.records if isinstance(record, SolveRecord)]


ROOTS = {
    "block_steps/newton_block": (0.0, np.log(100.0)),
    "block_steps/ptc_block": (0.0, np.log(100.0)),
    "bounded_own_columns/split": (0.25, 0.0),
    "box_held_step/held_step": (0.0, 0.18),
    "box_scaled/scaled_ptc": (0.375, 0.0),
    "box_scaled/recover_method": (0.375, 0.0),
    "box_state_bound/state_bound": (0.25, 0.0),
    "box_state_scale/state_scale": (0.5, 0.0),
    "guess_start/newton": CUBIC,
    "guess_start/observed": CUBIC,
    "salt_dip/step_limit": (0.12722830699125282, 0.14639355366290574),
    "toy_box_lcp/newton": (0.25, 0.0),
    "toy_box_lcp/newton_inexact": (0.25, 0.0),
    "toy_box_lcp/ptc": (0.25, 0.0),
    "toy_cubic_roots/newton": CUBIC,
    "toy_cubic_roots/newton_inexact": CUBIC,
    "toy_cubic_roots/ptc": CUBIC,
    "toy_phase_joint/per_cell": (1.0, 0.0, 0.0, 0.0, 1.0, 0.75),
    "toy_phase_joint/ptc": (1.0, 0.0, 0.0, 0.0, 1.0, 0.75),
    "toy_picard_roots/picard": PICARD,
    "toy_picard_roots/rel_change": PICARD,
    "toy_picard_roots/newton_rel_change": PICARD,
    "toy_picard_roots/l1_by_face": tuple(PICARD[i] for i in (0, 2, 1, 3)),
    "toy_picard_roots/underrelax_frozen": STIFF,
}


@pytest.mark.parametrize("case", ROOTS)
def test_a_plan_reaches_the_known_root(case):
    """1e-9: the tests on a residual stop at 1e-10 or less, and no inverse Jacobian of these
    problems is larger than ten."""
    _, result = solved(case)
    assert result.succeeded, result.failure
    np.testing.assert_allclose(solutions(result)[0].z, ROOTS[case], rtol=0, atol=1e-9)


@pytest.mark.parametrize(
    "case, iterations",
    [
        ("box_held_step/held_step", 8),
        ("box_relax/relax", 9),
        ("box_relax/relax_accept", 3),
        ("box_relax_group/grouped", 9),
        ("box_relax_group/ungrouped", 9),
        ("box_relax_last/last", 9),
    ],
)
def test_the_iterations_are_those_of_the_other_implementations(case, iterations):
    """The Rust and Julia tests of these plans have the same numbers."""
    _, result = solved(case)
    assert solutions(result)[0].iterations == iterations


def test_a_relaxation_reads_one_document_for_each_pass():
    """Nine passes, one more evaluation where an unknown is set to its bound and one of the
    `last_pass` values. The Rust test of the same plan counts eleven too."""
    _, result = solved("box_relax_last/last")
    assert (result.solves.observeds, result.solves.residuals) == (11, 0)


def test_a_recovery_and_an_active_set_are_recorded():
    _, result = solved("box_scaled/recover_method")
    (record,) = solutions(result)
    assert record.recover == ("method",)
    assert (record.active["Box.z"].lower, record.active["Box.z"].upper) == ((1,), (0,))


def test_a_scale_that_is_zero_is_named():
    _, result = solved("box_state_scale/late_scale")
    assert result.retcode == "SolveFailure"
    assert "the scale of 'Box.z' at element 0" in result.failure.message


@pytest.mark.parametrize("case", ["resolve", "subcycle"])
def test_an_operator_solved_at_several_nodes(case):
    """The states are exact in f64 (spec/toy-problems.md §1.17), but for the rounding of 1/2 x."""
    _, result = solved(f"toy_resolve_decay/{case}")
    x = {"resolve": 0.5625, "subcycle": 0.586181640625}[case]
    np.testing.assert_allclose(result.final_state, [x, x / 2], rtol=1e-15)


def test_solves_after_a_leaf_that_reads_the_unknown():
    """A mapped unknown gives the values that solving it gives, to the solves' tolerance."""
    _, mapped = solved("mapped_unknown/mapped")
    _, both = solved("mapped_unknown/solved")
    np.testing.assert_allclose(mapped.states, both.states, rtol=1e-10)


@pytest.mark.parametrize("case", ["box_relax_last/last", "toy_resolve_decay/subcycle"])
def test_a_plan_is_replayed_from_its_tape(case):
    spec, forward = solved(case)
    again = replay(spec, forward.tape)
    assert_agree(again.states, forward.states)
    assert again.tape == forward.tape


# Against the hand-written equations

PLANNED = {
    "toy_cubic_roots/newton": "cubic_roots",
    "toy_cubic_roots/ptc": "cubic_roots",
    "toy_box_lcp/ptc": "box_lcp",
    "toy_phase_joint/per_cell": "phase_joint",
    "toy_picard_roots/picard": "picard_roots",
    "toy_picard_roots/rel_change": "picard_roots",
    "toy_picard_roots/underrelax_frozen": "picard_stiff",
}


@needs_planner
@pytest.mark.parametrize("case", PLANNED)
def test_a_planned_solve_is_the_hand_written_one(case, tmp_path):
    """The plan is made now from the toy model. Both runs have the same method.

    Their residuals round differently, which moves an iterate by a few units in the last place:
    1e-12. Iterations and evaluations are equal.
    """
    fixture, _, name = case.partition("/")
    source = FIXTURES / fixture / f"{name}.run.json"
    config = json.loads(source.read_text())
    config["model"] = str((source.parent / config["model"]).resolve())
    (tmp_path / "case.run.json").write_text(json.dumps(config))
    command = [PLANNER, tmp_path / "case.run.json", tmp_path / "plan"]
    made = subprocess.run(command, capture_output=True, text=True, check=False)
    assert made.returncode == 0, made.stderr
    spec = load_plan(tmp_path / "plan", options=RunOptions(history=True)).spec
    planned = run(spec)

    problem = toy_problem(PLANNED[case])
    (node,) = (node for node in walk(spec.config.schedule) if isinstance(node, SolveNode))
    method = _without_component(node.method)
    toy = solve_node(problem, warm_start=node.warm_start, **method)
    by_hand = run(spec_of(problem, toy))
    assert planned.succeeded and by_hand.succeeded
    np.testing.assert_allclose(planned.final_state, by_hand.final_state, rtol=0, atol=1e-12)
    assert planned.solves == by_hand.solves
    assert solutions(planned)[0].iterations == solutions(by_hand)[0].iterations


def _without_component(value):
    """Return a method, as the arguments of a node, with the names of the hand-written model."""

    def renamed(x):
        if isinstance(x, str):
            return x.rpartition(".")[2]
        if is_dataclass(x):
            return type(x)(**{f.name: renamed(getattr(x, f.name)) for f in fields(x)})
        if isinstance(x, tuple):
            return tuple(map(renamed, x))
        if isinstance(x, dict):
            return {renamed(k): renamed(v) for k, v in x.items()}
        return x

    return {f.name: renamed(getattr(value, f.name)) for f in fields(value)}
