"""Restart files and output streams of `coupled` nodes with algebraic operators.

A resumed run has the bits of the uninterrupted one (spec/device.md §15), so those comparisons have
no tolerance. A run with a record inside a macro step, or with other operators, is another program,
and agrees at the tolerance of that section.
"""

import json
import shutil
import subprocess
from dataclasses import replace

import numpy as np
import pytest

import algebraic_problem as system
from agree import assert_agree, assert_checkpoints_agree, assert_same_choices
from algebraic_problem import METHODS, algebraic_problem, by_cell, coupled, root_of
from earthsci_integrator import RunOptions, gradient, load_plan, run
from earthsci_integrator.host.restart import files_in
from earthsci_integrator.schedule import (
    AlternateMethod,
    Control,
    EveryNode,
    MacroStep,
    MaximumLimit,
    Newton,
    NonlinearMethod,
    RevertWarmStart,
    SequenceNode,
    StrangNode,
    SubcycleNode,
)
from hand_built import Formula, failing, leaf, with_operators
from plain_adjoint import differentiating
from plain_run import spec_of
from planner import PLANNER, needs_compiler, needs_planner
from run_files import (
    needs_writer,
    read_stream,
    restarting,
    resumed_from_each_file,
    sink,
    streamed,
)
from test_coupled_plans import FIXTURES
from test_restart import content_of

pytestmark = needs_writer

SPAN = (0.0, 1.0)
CONTROL = Control(reltol=1e-4, abstol=1e-6)
STEPS = {"one size": {"dt": 0.06}, "chosen": {"dt": None, "control": CONTROL}}
"""How a node steps. A step of 0.06 does not divide the macro steps, whose last is shorter."""


def kicked(when=0.0, by=0.1):
    """Return the system with an operator `kick` that lowers every x from the time `when` on."""
    problem = algebraic_problem(2)

    def rate(u, p, t):
        return -by * u[:2] * (t >= when)

    return with_operators(problem, Formula("kick", [0, 1], rate))


class Until:
    """The right-hand sides of a problem's operator `f`, which fail a check after a time."""

    def __init__(self, problem, last):
        self.whole, self.last = problem.operators["f"], last

    def __getattr__(self, name):
        return getattr(self.whole, name)

    def rhs(self, u, p, t, forcing):
        evaluation = self.whole.rhs(u, p, t, forcing)
        return evaluation._replace(fault=failing(t > self.last))


def after_a_kick(alg="TRBDF2", **options):
    return SequenceNode(
        id="root",
        children=(leaf("kick", "kick", alg="ForwardEuler"), coupled(alg, "own", **options)),
    )


# Restart files


@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize("alg", METHODS)
def test_a_resumed_run_is_the_rest_of_the_uninterrupted_one(tmp_path, alg, step):
    """The unknowns that the first solve after a resume starts from are those of the file, and the
    work it counts is what it counts in the uninterrupted run."""
    node = coupled(alg, **STEPS[step])
    spec = spec_of(algebraic_problem(3), node, SPAN, 0.25, [0.4, 0.5, 1.0], history=True)
    whole, _ = resumed_from_each_file(spec, tmp_path, [0.25, 0.5, 1.0])
    assert whole.solves.attempts == 4
    np.testing.assert_array_equal(run(spec).states, whole.states)
    raw = content_of(files_in(tmp_path)[1])
    boundary = whole.checkpoints[2]
    np.testing.assert_array_equal(raw["checkpoint"]["u"], boundary.u)
    assert raw["solves"]["attempts"] == 2
    assert raw["solves"]["iterations"] < whole.solves.iterations


SCHEDULES = {
    "an equation for every cell": lambda: by_cell(
        coupled("Rodas4", dt=None, control=CONTROL), kicked()
    ),
    "strang": lambda: (
        StrangNode(
            id="root",
            children=(coupled("Kvaerno3", "own", dt=None), leaf("kick", "kick", alg="Heun")),
        ),
        kicked(),
    ),
    "subcycle": lambda: (
        SubcycleNode(id="root", child=after_a_kick("Rodas3", dt="step"), n=3),
        kicked(),
    ),
    "every": lambda: (
        SequenceNode(
            id="root",
            children=(
                leaf("kick", "kick", alg="Heun"),
                EveryNode(id="slow", child=coupled("TRBDF2", "own", dt="accumulated"), period=0.3),
            ),
        ),
        kicked(),
    ),
}


@pytest.mark.parametrize("limited", [False, True], ids=["step.dt", "step.limits"])
@pytest.mark.parametrize("name", SCHEDULES)
def test_other_schedules_resume(tmp_path, name, limited):
    node, problem = SCHEDULES[name]()
    step = MacroStep(limits=(MaximumLimit(0.08),)) if limited else MacroStep(dt=0.125)
    spec = spec_of(problem, node, SPAN, None, [0.5, 1.0], step=step, history=True)
    resumed_from_each_file(spec, tmp_path, [0.25, 0.5, 1.0])


def test_the_first_solve_after_a_resume_can_start_from_the_initial_unknowns(tmp_path):
    """The unknowns of the first state, to which `revert_warm_start` goes back, are in the file."""
    another = AlternateMethod(iteration=Newton(), linesearch="backtracking", maxiter=100)
    # Two iterations are too few from either start, so every solve takes its third attempt.
    strict = replace(system.INITIALIZE, maxiter=2, recover=(RevertWarmStart(), another))
    spec = spec_of(kicked(by=2.0), after_a_kick(initialize=strict), SPAN, 0.25, [1.0], history=True)
    whole, _ = resumed_from_each_file(spec, tmp_path, [0.25, 0.5, 1.0])
    assert whole.solves.attempts == 3 * 4
    raw = content_of(files_in(tmp_path)[1])
    assert raw["checkpoint"]["warm"] == [[0.3, 0.3]]


# Output streams


def test_records_at_the_ends_of_macro_steps(tmp_path):
    problem, node = kicked(), after_a_kick(**STEPS["chosen"])
    spec = spec_of(problem, node, SPAN, 0.25, [0.25, 0.75, 1.0])
    own = sink(problem, tmp_path / "out", (0.25, 0.75, 1.0))
    silent, writing = run(spec), run(streamed(spec, own))
    np.testing.assert_array_equal(writing.states, silent.states)
    times, rows = read_stream(problem, own)
    np.testing.assert_array_equal(times, [0.0, 0.25, 0.75, 1.0])
    np.testing.assert_array_equal(rows, silent.states)
    # The first is the state before any solve. The others solve the equation.
    x, z = rows[1:, :2], rows[1:, 4:]
    np.testing.assert_allclose(z, root_of(x, problem.p), rtol=1e-3)


@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize("alg", METHODS)
def test_a_record_inside_a_macro_step_changes_nothing(tmp_path, alg, step):
    """The node goes on from the record as it does from an output there. It solves for its unknowns
    where a macro step starts, and not at the record."""
    problem = algebraic_problem(2)
    spec = spec_of(
        problem, coupled(alg, **STEPS[step]), SPAN, 0.5, [0.2, 0.5, 0.7, 1.0], history=True
    )
    own = sink(problem, tmp_path / "out", (0.2, 0.7, 1.0))
    silent, writing = run(spec), run(streamed(spec, own))
    assert silent.succeeded
    assert silent.solves.attempts == 2
    assert_same_choices(writing, silent)
    for name in ("accepted", "rejected", "rhs_calls", "jacobians", "factorizations", "solves"):
        assert getattr(writing, name) == getattr(silent, name), name
    assert_checkpoints_agree(writing.checkpoints, silent.checkpoints)
    times, rows = read_stream(problem, own)
    np.testing.assert_array_equal(times, [0.0, 0.2, 0.7, 1.0])
    np.testing.assert_array_equal(rows, writing.states[[0, 1, 3, 4]])


@pytest.mark.parametrize("alg", ["Rodas4", "TRBDF2"])
def test_the_gradient_of_a_run_with_a_record_inside_a_macro_step(tmp_path, alg):
    """The record is a stop of the node and no more, so the gradient is that of a run with a stop
    there: the reverse sweep too goes back through one first solve for each macro step."""
    problem = algebraic_problem(2, products=True)
    node = coupled(alg, **STEPS["one size"])
    spec = spec_of(problem, node, SPAN, 0.5, [0.2, 0.5, 0.7, 1.0])
    spec = differentiating(spec, "y", "final", wrt=("u0", "params:numeric"))
    own = sink(problem, tmp_path / "out", (0.2, 0.7))
    silent, writing = gradient(spec), gradient(streamed(spec, own))
    assert_agree(writing.u0, silent.u0)
    assert_agree(writing.p, silent.p)
    np.testing.assert_array_equal(read_stream(problem, own)[0], [0.0, 0.2, 0.7])


# A macro step that fails


def test_a_first_solve_that_fails_keeps_what_the_run_reached(tmp_path):
    """The kick of the third macro step puts x so far away that the solve after it runs out of
    iterations. The state goes back to where that macro step started, before the kick."""
    few = NonlinearMethod(
        iteration=Newton(),
        linsolve=system.DENSE,
        converged=system.INITIALIZE.converged,
        maxiter=8,
    )
    node = after_a_kick(initialize=few)
    times = (0.25, 0.5, 0.75, 1.0)

    def job(name, problem, start_from=None):
        spec = spec_of(problem, node, SPAN, 0.25, times, history=True)
        own = sink(problem, tmp_path / name / "out", times)
        spec = restarting(streamed(spec, own), tmp_path / name / "files", times, start_from)
        return run(spec), own

    hard, easy = kicked(0.5, 1e5), kicked(0.5, 0.1)
    whole, expected = job("whole", easy)
    failed, own = job("split", hard)
    assert (failed.retcode, failed.failure.node) == ("InitialFailure", "own")
    assert (failed.failure.macro_step, failed.failure.time, failed.final_time) == (2, 0.5, 0.5)
    np.testing.assert_array_equal(failed.times, [0.0, 0.25, 0.5])
    assert_agree(failed.states, whole.states[:3])
    np.testing.assert_array_equal(failed.final_state, failed.states[2])
    np.testing.assert_array_equal(read_stream(hard, own)[1], failed.states)
    assert len(files_in(tmp_path / "split" / "files")) == 2

    rest, own = job("split", easy, "latest")
    # The file has the bits of the program with the other kick.
    assert_agree(rest.states[1:], whole.states[3:])
    assert rest.solves == whole.solves
    (found, rows), (wanted, others) = read_stream(easy, own), read_stream(easy, expected)
    np.testing.assert_array_equal(found, wanted)
    assert_agree(rows, others)


@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize("alg", ["Rodas4", "TRBDF2"])
def test_a_step_that_fails_after_a_record_inside_its_macro_step(tmp_path, alg, step):
    """The record stays. The state goes back to the start of the macro step, where the unknowns
    are those before its first solve."""
    problem = algebraic_problem(2)
    broken = replace(problem, operators={**problem.operators, "f": Until(problem, 0.8)})
    times = [0.2, 0.5, 0.7, 0.9, 1.0]

    def job(problem, name):
        spec = spec_of(problem, coupled(alg, **STEPS[step]), SPAN, 0.5, times, history=True)
        own = sink(problem, tmp_path / name, tuple(times))
        return run(streamed(spec, own)), own

    whole, _ = job(problem, "whole")
    result, own = job(broken, "failed")
    assert result.retcode == "Failure"
    assert (result.failure.node, result.failure.macro_step) == ("root", 1)
    assert 0.7 < result.failure.time <= 0.9
    np.testing.assert_array_equal(result.times, [0.0, 0.2, 0.5, 0.7])
    assert_agree(result.states, whole.states[:4])
    found, rows = read_stream(problem, own)
    np.testing.assert_array_equal(found, result.times)
    np.testing.assert_array_equal(rows, result.states)
    assert (result.final_time, len(result.checkpoints)) == (0.5, 2)
    np.testing.assert_array_equal(result.final_state, result.checkpoints[1].u)
    assert_agree(result.final_state, whole.checkpoints[1].u)


# A plan


@needs_planner
@needs_compiler
@pytest.mark.parametrize("alg", ["rodas4", "kvaerno4", "trbdf2"])
def test_the_run_of_a_plan_resumes(tmp_path, alg):
    """The kinetics of Robertson over [0, 40], with records inside its macro steps."""
    source = FIXTURES / "toy_robertson_dae"
    config = json.loads((source / f"{alg}.run.json").read_text())
    shutil.copy(source / config["model"], tmp_path / "model.esm")
    config["model"] = "model.esm"
    config["step"] = {"dt": 10.0, "hit": ["output", "restart"]}
    own = {"format": "zarr", "path": "out.zarr", "variables": ["Rober.y1", "Rober.y2"]}
    config["output"] = {"saveat": 10.0, "sinks": [own | {"saveat": 4.0}]}

    def job(name, **settings):
        config["restart"] = {"path": "restarts", "every": 20.0, **settings}
        (tmp_path / "run.json").write_text(json.dumps(config))
        subprocess.run([PLANNER, tmp_path / "run.json", tmp_path / name], check=True)
        spec = load_plan(tmp_path / name, options=RunOptions(history=True)).spec
        result = run(spec)
        return result, read_stream(spec.problem, spec.config.output.sinks[0])

    whole, records = job("first")
    np.testing.assert_array_equal(records[0], np.arange(11) * 4.0)
    files = files_in(tmp_path / "restarts")
    assert len(files) == 2
    rest, again = job("second", **{"from": f"restarts/{files[0].name}"})
    assert rest.times[0] == 20.0
    np.testing.assert_array_equal(rest.states[1:], whole.states[3:])
    assert (rest.accepted, rest.solves) == (whole.accepted, whole.solves)
    for found, wanted in zip(again, records, strict=True):
        np.testing.assert_array_equal(found, wanted)
