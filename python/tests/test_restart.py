"""Restart files: a run stopped and resumed, and the files a run refuses.

A resumed run uses the same program, device and number of threads as the uninterrupted one,
for which spec/device.md §15 requires the same bits. So these comparisons have no tolerance.
"""

import hashlib
import json
import os
import shutil
import struct
import subprocess
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np
import pytest

import interval_problem
import test_forcing_intervals
import test_solve_forcing
import test_step_start
from earthsci_integrator import ConfigError, RunError, UnsupportedError, load_plan, run
from earthsci_integrator.host import restart, streams
from earthsci_integrator.host.restart import file_name, files_in
from earthsci_integrator.kernels.location import LocationCounts
from earthsci_integrator.parse_schedule import plan_identity
from earthsci_integrator.schedule import (
    Adjoint,
    Control,
    Functional,
    LinsolveSpec,
    MacroStep,
    MaximumLimit,
    Newton,
    RevertWarmStart,
    SequenceNode,
    StrangNode,
    SubcycleNode,
    SubcycleTolerance,
)
from exact_operators import cell_problem
from forced_problem import forced_run
from hand_built import Formula, leaf, with_operators
from interval_problem import leaf_of
from plain_run import spec_of
from planner import PLANNER, needs_compiler, needs_planner
from recorded_runs import RUNS
from run_files import (
    needs_writer,
    read_stream,
    restarting,
    resumed_from_each_file,
    sink,
    streamed,
)
from solve_cases import solve_node
from switching_problem import spec_for
from test_chosen_intervals import COURANT, GROWTH, LIMITED, RELAX, every
from test_forcing import counted
from test_solve_failures import arctangent, kicked
from test_switching import CELLS, START, sliding
from test_switching_forcing import LEVELS, RATES, one_record

pytestmark = needs_writer

ROOT = Path(__file__).parents[2]
TIGHT = Control(reltol=1e-6, abstol=1e-8)
CHOSEN = {"dt": None, "control": TIGHT}
BLOCKS = LinsolveSpec(kind="block_lu")

SCHEDULES = {
    "a fixed-step leaf": lambda: (cell_problem(5), leaf("root", "advection", dt=0.03), 0.1),
    "a leaf that chooses its steps": lambda: (
        cell_problem(5),
        leaf("root", "reaction", alg="Rodas4", linsolve=BLOCKS, **CHOSEN),
        0.25,
    ),
    "a strang schedule": lambda: (
        cell_problem(5),
        StrangNode(
            id="root",
            children=(
                leaf("transport", "advection", alg="Tsit5", **CHOSEN),
                leaf("chemistry", "reaction", alg="BS3", **CHOSEN),
            ),
        ),
        0.125,
    ),
    "a split_explicit node": lambda: RUNS["split_explicit, linearized"]()[:3],
    "a split_explicit node that converges": lambda: RUNS["split_explicit, converged"]()[:3],
    "warm starts": lambda: RUNS["Kvaerno3, chosen"]()[:3],
    "an every node": lambda: (
        interval_problem.problem(),
        SequenceNode(
            id="root",
            children=(leaf_of("often", "Heun"), every(leaf_of("rare", "BS3", "feed"), 0.23, 0.05)),
        ),
        0.1,
    ),
    "held values and frozen operators": lambda: (
        test_step_start.problem(),
        test_step_start.node_of("Tsit5", "all", dt=None, control=replace(TIGHT, dt0=0.05)),
        0.1,
    ),
    "macro steps that limits choose": lambda: (
        interval_problem.problem(),
        SequenceNode(
            id="root",
            children=(
                leaf_of("own", "BS3", **interval_problem.CHOSEN),
                every(leaf_of("rare", "Heun", "feed"), 0.17),
                RELAX,
            ),
        ),
        LIMITED,
    ),
    "substeps that limits choose": lambda: (
        interval_problem.problem(),
        SubcycleNode(id="root", child=leaf_of("fast", "Heun"), limits=(COURANT, GROWTH)),
        0.25,
    ),
    "substeps that a tolerance chooses": lambda: (
        interval_problem.problem(),
        SubcycleNode(
            id="root",
            child=leaf_of("fast", "Heun"),
            tolerance=SubcycleTolerance(reltol=1e-4, abstol=1e-6),
        ),
        0.25,
    ),
    "solves that recover": lambda: RUNS["a solve"]()[:3],
    "a map": lambda: RUNS["strang, subcycle and map"]()[:3],
}


def stop(spec, at):
    """Return the run with an operator that fails once the time is past `at`."""
    late = Formula("late", [0], lambda u, p, t: 0.0 * u[:1], check=lambda u, t: t <= at)
    schedule = SequenceNode(id="stopped", children=(spec.config.schedule, leaf("late", "late")))
    config = replace(spec.config, schedule=schedule)
    return replace(spec, problem=with_operators(spec.problem, late), config=config)


def simple_run(tmp_path, *, start_from=None, directory="restarts", times=(0.5, 1.0), **options):
    spec = spec_of(cell_problem(5), leaf("root", "advection"), (0.0, 1.0), 0.25, **options)
    return restarting(spec, tmp_path / directory, times, start_from)


# A resumed run


@pytest.mark.parametrize("name", SCHEDULES)
def test_a_resumed_run_is_the_rest_of_the_uninterrupted_one(tmp_path, name):
    problem, node, dt = SCHEDULES[name]()
    step = dt if isinstance(dt, MacroStep) else MacroStep(dt=dt)
    size = step.dt or 0.1
    outputs = np.unique([size, 0.5, 0.5 + 2 * size, 1.0])
    spec = spec_of(problem, node, (0.0, 1.0), None, outputs, step=step, history=True)
    whole, _ = resumed_from_each_file(spec, tmp_path / "files", [0.5, 1.0])
    # Writing the files changes nothing.
    np.testing.assert_array_equal(run(spec).states, whole.states)


@pytest.mark.parametrize(
    "warm_start, actions", [("previous", ()), ("initial", ()), ("previous", ("revert_warm_start",))]
)
def test_solves_after_a_resume(tmp_path, warm_start, actions):
    """An operator moves the unknown away from the root in each macro step. From there Newton's
    iteration diverges, unless it starts from the model's initial value, which the file has."""
    problem = kicked(arctangent(1.0), 16.0)
    options = {"iteration": Newton(), "maxiter": 60, "warm_start": warm_start}
    if actions:
        options["recover"] = (RevertWarmStart(),)
    elif warm_start == "previous":
        options["linesearch"] = "backtracking"
    node = SequenceNode(
        id="both",
        children=(leaf("kick", "kick", alg="ForwardEuler"), solve_node(problem, **options)),
    )
    spec = spec_of(problem, node, (0.0, 1.0), 0.25, [0.5, 1.0], history=True)
    whole, rests = resumed_from_each_file(spec, tmp_path / "files", [0.25, 0.5, 1.0])
    assert [each.actions for each in whole.recoveries] == [actions] * (4 if actions else 0)
    assert [len(rest.recoveries) for rest in rests] == ([3, 2, 0] if actions else [0, 0, 0])
    assert whole.solves.attempts == (8 if actions else 4)
    raw = content_of(files_in(tmp_path / "files")[0])
    assert raw["checkpoint"]["warm"] == [[1.0]]
    assert raw["solves"]["attempts"] == whole.solves.attempts // 4


# Data that changes


def fed_solve():
    def schedule(node):
        return SequenceNode(id="root", children=(node, leaf("grow", "grow", alg="Heun")))

    return test_solve_forcing.fed_spec("picard", schedule, test_solve_forcing.LONG)[0]


def forced(step, **options):
    """A leaf that is the whole schedule, whose macro steps are cut where data changes."""
    node = leaf("root", "forced", alg="BS3", **options)
    step = replace(step, hit=("forcing_refresh", "output"))
    return forced_run(node, (0.0, 2.6), None, (0.4, 0.5, 1.3, 1.9, 2.6), step=step, history=True)


def held_over_a_change():
    """A frozen operator fires at 0.07 and 0.37, and data changes at 0.25 and 0.5."""
    node = test_step_start.node_of("Tsit5", "all")
    return test_forcing_intervals.held_spec(node, 0.05)[0]


WITH_DATA = {
    # At 0.5 and 1.0 an epoch starts.
    "steps between changes": (lambda: forced(MacroStep(dt=0.1)), (0.3, 0.5, 1.0, 2.6)),
    "changes inside macro steps": (lambda: forced(MacroStep(dt=0.65), dt=0.1), (0.65, 1.3)),
    "macro steps that begin at a change": (lambda: forced(MacroStep(dt=1.0), dt=0.1), (1.0, 2.0)),
    "a leaf that chooses its steps": (
        lambda: forced(MacroStep(dt=1.0), **CHOSEN),
        (1.0, 2.0),
    ),
    "limits": (
        lambda: forced(MacroStep(limits=(MaximumLimit(0.11),))),
        (0.3, 0.5, 0.7, 1.05),
    ),
    "a tendency held over a change": (held_over_a_change, (0.25, 0.3, 0.5)),
    "solves": (fed_solve, (0.25, 0.5)),
}


@pytest.mark.parametrize("name", WITH_DATA)
def test_a_run_whose_data_changes_resumes(tmp_path, name):
    make, times = WITH_DATA[name]
    resumed_from_each_file(make(), tmp_path / "files", times)


def test_a_resumed_run_reads_the_epochs_that_are_left(tmp_path):
    read, seen = counted()
    node = leaf("root", "forced", alg="BS3")
    spec = forced_run(node, (0.0, 2.6), 0.1, read=read)
    run(restarting(spec, tmp_path, (1.2, 1.5)))
    for file, left in zip(files_in(tmp_path), ([2, 3, 4, 5], [3, 4, 5]), strict=True):
        seen.clear()
        run(restarting(spec, tmp_path, (1.2, 1.5), str(file)))
        assert seen == left


@pytest.mark.parametrize("macro_dt, reached", [(0.1, 1.4), (1.0, 1.0)])
def test_a_run_whose_read_failed_goes_on(tmp_path, macro_dt, reached):
    """The record that begins at 1.5 cannot be read at first. The run keeps the file of t = 1.0
    and the records before that time, and goes on once the data is there."""
    node = leaf("root", "forced", alg="BS3", dt="step" if macro_dt == 0.1 else 0.1)

    def job(directory, fails, start_from="latest"):
        spec = forced_run(node, (0.0, 2.6), macro_dt, read=counted(fails=fails)[0])
        own = sink(spec.problem, tmp_path / directory / "out", (0.5, 1.0, 1.2, 1.9, 2.6))
        spec = restarting(streamed(spec, own), tmp_path / directory / "r", (1.0,), start_from)
        return run(spec), read_stream(spec.problem, own)

    whole, expected = job("whole", None)
    failed, records = job("split", 3)
    assert failed.retcode == "Failure"
    assert failed.final_time == pytest.approx(reached, rel=1e-15)
    np.testing.assert_array_equal(records[0], [0.0, 0.5, 1.0, 1.2])
    (file,) = files_in(tmp_path / "split" / "r")
    assert content_of(file)["checkpoint"]["t"] == 1.0
    rest, records = job("split", None)
    np.testing.assert_array_equal(rest.final_state, whole.final_state)
    assert (rest.accepted, rest.rhs_calls) == (whole.accepted, whole.rhs_calls)
    for found, wanted in zip(records, expected, strict=True):
        np.testing.assert_array_equal(found, wanted)


# Switching surfaces


SURFACES = {
    "one state": (lambda: sliding(dt=0.5, outputs=[4.0]), (0.5, 1.5, 3.0)),
    "one state, implicit": (lambda: sliding("TRBDF2", dt=0.5, outputs=[4.0]), (1.5, 3.0)),
    "several, some of which cross": (lambda: spec_for(CELLS, START, dt=0.5), (1.0, 2.5, 3.0)),
    # The leaf slides at 1.5, and the data changes at 1.7 and 2.6, inside macro steps.
    "data that the field reads": (
        lambda: spec_for(
            RATES, [0.0, 0.3], forcing=[one_record([0.0, 1.7, 2.6], [-0.5, -0.9, 0.4])], dt=0.75
        ),
        (1.5, 2.25),
    ),
    "data that the functions read": (
        lambda: spec_for(
            LEVELS,
            [0.0, 0.2, 0.9, 1.5],
            forcing=[one_record([0.0, 1.3, 2.0, 3.1], [1.0, 2.5, 0.9, 0.7])],
            dt=1.0,
        ),
        (1.0, 2.0, 3.0),
    ),
}


@pytest.mark.parametrize("name", SURFACES)
def test_a_leaf_with_surfaces_resumes(tmp_path, name):
    make, times = SURFACES[name]
    resumed_from_each_file(make(), tmp_path / "files", times)


@pytest.mark.parametrize("name", SURFACES)
def test_the_modes_of_a_resumed_leaf(tmp_path, modes, name):
    """No file has the mode, because every macro step decides it from what the file has. The
    modes of the run that goes on are the last of those of the whole run."""
    make, times = SURFACES[name]
    spec = make()
    run(restarting(spec, tmp_path / "files", times))
    jax.effects_barrier()
    taken = [*modes]
    slid = []
    for file in files_in(tmp_path / "files"):
        modes.clear()
        run(restarting(spec, tmp_path / "files", times, str(file)))
        jax.effects_barrier()
        assert 0 < len(modes) < len(taken)
        assert modes == taken[-len(modes) :]
        slid.append(bool(taken[-len(modes) - 1][1]))
    assert any(slid)  # it slid up to the time of a file


# A run that failed, and plans


def test_a_run_that_failed_goes_on_from_its_latest_file(tmp_path):
    # The controller's state matters: a leaf that starts anew would take other steps.
    problem, node, _ = SCHEDULES["a leaf that chooses its steps"]()
    times = (0.3, 0.55, 0.6, 1.0)

    def job(directory, *, broken, start_from="latest"):
        spec = spec_of(problem, node, (0.0, 1.0), 0.05, [1.0])
        spec = stop(spec, 0.62 if broken else 2.0)
        own = (
            sink(problem, tmp_path / directory / "out", times),
            sink(problem, tmp_path / directory / "out", times[1:], "b", group="inner"),
        )
        spec = restarting(streamed(spec, *own), tmp_path / directory / "r", (0.25, 0.5), start_from)
        return run(spec), own

    whole, expected = job("whole", broken=False)
    failed, own = job("split", broken=True)
    assert not failed.succeeded
    assert len(read_stream(problem, own[0])[0]) == 4  # past the restart time
    rest, own = job("split", broken=False)
    np.testing.assert_array_equal(rest.times, [0.5, 1.0])
    np.testing.assert_array_equal(rest.final_state, whole.final_state)
    assert (rest.accepted, rest.rejected) == (whole.accepted, whole.rejected)
    for a, b in zip(own, expected, strict=True):
        for x, y in zip(read_stream(problem, a), read_stream(problem, b), strict=True):
            np.testing.assert_array_equal(x, y)


@needs_planner
@needs_compiler
def test_the_run_of_a_plan_resumes(tmp_path):
    fixture = ROOT / "tests" / "conformance" / "output"
    shutil.copy(fixture / "model.esm", tmp_path)
    config = json.loads((fixture / "zarr.run.json").read_text())
    config["schedule"] = {"leaf": "trend", "alg": "BS3", "control": {"reltol": 1e-6}}
    config["step"] = {"dt": 0.05, "hit": ["output", "restart"]}

    def job(name, **settings):
        config["restart"] = {"path": "restarts", "every": 0.1, **settings}
        (tmp_path / "case.run.json").write_text(json.dumps(config))
        command = [PLANNER, tmp_path / "case.run.json", tmp_path / name]
        subprocess.run(command, capture_output=True, check=True)
        plan = load_plan(tmp_path / name)
        return run(plan), plan.spec

    whole, spec = job("first")
    # stream_only leaves the first state and the last in memory.
    np.testing.assert_array_equal(whole.times, [0.0, 0.3])
    sinks = spec.config.output.sinks
    records = [read_stream(spec.problem, own) for own in sinks]
    files = files_in(tmp_path / "restarts")
    assert [file.name for file in files] == [file_name(k) for k in (2, 4, 6)]
    # The job is planned again, with another run configuration and so another plan.json.
    rest, _ = job("second", **{"from": "restarts/" + files[0].name})
    np.testing.assert_array_equal(rest.times, [0.1, 0.3])
    np.testing.assert_array_equal(rest.final_state, whole.final_state)
    assert rest.accepted == whole.accepted
    for own, expected in zip(sinks, records, strict=True):
        for found, wanted in zip(read_stream(spec.problem, own), expected, strict=True):
            np.testing.assert_array_equal(found, wanted)
    config["schedule"]["control"]["reltol"] = 1e-7
    with pytest.raises(ConfigError, match="restart_run_mismatch: written under another plan"):
        job("third", **{"from": "latest"})


def test_files_and_streams_of_a_run_whose_macro_steps_limits_choose(tmp_path):
    problem, node, step = SCHEDULES["macro steps that limits choose"]()
    spec = spec_of(problem, node, (0.0, 1.0), None, [0.3, 1.0], step=step)
    # 3 * 0.1 is not 0.3 in binary64, and they are one stop.
    times = (0.1, 3 * 0.1, 0.7)
    own = sink(problem, tmp_path / "out", (0.2, 3 * 0.1, 0.75))
    spec = streamed(restarting(spec, tmp_path / "r", times), own)
    whole = run(spec)
    records = read_stream(problem, own)
    np.testing.assert_array_equal(records[0], [0.0, 0.2, 0.3, 0.75])
    np.testing.assert_array_equal(records[1][2], whole.states[1])
    files = files_in(tmp_path / "r")
    assert [content_of(file)["checkpoint"]["t"] for file in files] == [0.1, 0.3, 0.7]
    assert np.isnan(content_of(files[1])["macro_dt"])

    rest = run(restarting(spec, tmp_path / "r", times, str(files[1])))
    np.testing.assert_array_equal(rest.final_state, whole.final_state)
    assert rest.accepted == whole.accepted
    for found, expected in zip(read_stream(problem, own), records, strict=True):
        np.testing.assert_array_equal(found, expected)
    # Later restart times shape no macro step before the file, and earlier ones do.
    run(restarting(spec, tmp_path / "r", (0.1, 3 * 0.1, 0.9), str(files[1])))
    with pytest.raises(ConfigError, match="written with other restart times"):
        run(restarting(spec, tmp_path / "r", (0.2, 3 * 0.1), str(files[1])))


# Which file


def test_latest_without_a_file_starts_again_over_its_own_streams(tmp_path):
    spec = simple_run(tmp_path, start_from="latest", times=(1.0,))
    own = sink(spec.problem, tmp_path / "out", (0.5, 0.75, 1.0))
    broken = run(stop(streamed(spec, own), 0.6))
    assert not broken.succeeded
    assert files_in(tmp_path / "restarts") == []
    assert len(read_stream(spec.problem, own)[0]) == 2
    result = run(streamed(spec, own))
    assert result.times.tolist() == [0.0, 1.0]
    assert len(read_stream(spec.problem, own)[0]) == 4
    # A stream without the claim is not this integrator's.
    other = replace(simple_run(tmp_path, start_from="latest", directory="new"))
    (tmp_path / "out" / streams.CLAIM).unlink()
    with pytest.raises(RunError, match="existing output stream"):
        run(streamed(other, own))


def test_a_stream_behind_the_latest_file(tmp_path):
    spec = simple_run(tmp_path, times=(0.25, 0.5, 0.75))
    own = sink(spec.problem, tmp_path / "out", (0.25, 0.5, 0.75, 1.0))
    whole = run(streamed(spec, own))
    expected = read_stream(spec.problem, own)
    files = files_in(tmp_path / "restarts")
    assert [f.name for f in files] == [file_name(k) for k in (1, 2, 3)]
    assert files[0].name == "restart_0000000001.msgpack"

    from earthsciio.backends.zarr_write import ZarrWriter

    def lose_records(after):
        writer = ZarrWriter()
        writer.write_close(writer.write_resume(str(tmp_path / "out"), at=after))

    lose_records(0.5)
    resumed = simple_run(tmp_path, times=(0.25, 0.5, 0.75), start_from="latest")
    with pytest.warns(
        RuntimeWarning, match="the store holds 3 records up to the restart, and the run"
    ):
        result = run(streamed(resumed, own))
    np.testing.assert_array_equal(result.times, [0.5, 1.0])
    np.testing.assert_array_equal(result.final_state, whole.final_state)
    for a, b in zip(read_stream(spec.problem, own), expected, strict=True):
        np.testing.assert_array_equal(a, b)

    lose_records(0.25)
    named = simple_run(tmp_path, times=(0.25, 0.5, 0.75), start_from=str(files[1]))
    with pytest.raises(RunError, match="the store holds 2 records up to the restart, and the run"):
        run(streamed(named, own))
    lose_records(0.0)
    with pytest.warns(RuntimeWarning), pytest.raises(RunError, match="the store holds 1 records"):
        run(streamed(resumed, own))


def test_a_directory_with_files_needs_from(tmp_path):
    run(simple_run(tmp_path))
    with pytest.raises(ConfigError, match="already holds restart files"):
        run(simple_run(tmp_path))
    with pytest.raises(ConfigError, match="No such file"):
        run(simple_run(tmp_path, start_from=str(tmp_path / "none.msgpack")))


def test_a_restart_time_must_be_a_boundary(tmp_path):
    # A leaf that is the whole schedule lands on it, but no macro step starts there.
    for options in ({}, CHOSEN):
        spec = simple_run(tmp_path, times=(0.3,))
        config = replace(spec.config, schedule=leaf("root", "advection", **options))
        with pytest.raises(ConfigError, match=r"0\.3 is not on a boundary"):
            run(replace(spec, config=config))


def test_a_directory_that_cannot_be_written(tmp_path):
    (tmp_path / "restarts").write_text("in the way")
    with pytest.raises(RunError, match="restart directory"):
        run(simple_run(tmp_path))


def test_what_restart_files_do_not_serve(tmp_path):
    spec = simple_run(tmp_path)
    adjoint = Adjoint(
        functional=Functional(reduction="sum", variable="a", over="final"), wrt=("u0",)
    )
    with pytest.raises(ConfigError, match="run_config_invalid"):
        replace(spec, config=replace(spec.config, adjoint=adjoint))
    chosen = replace(spec.config, step=MacroStep(), schedule=leaf("root", "advection", **CHOSEN))
    with pytest.raises(UnsupportedError, match=r"restart files of a run without step\.dt or"):
        run(replace(spec, config=chosen))


# The file


def content_of(path):
    import msgpack

    return msgpack.unpackb(path.read_bytes())


def test_the_fields_of_a_file(tmp_path):
    problem, node, dt = SCHEDULES["a leaf that chooses its steps"]()
    spec = spec_of(problem, node, (0.0, 1.0), dt, history=True)
    own = sink(problem, tmp_path / "out", (0.3, 1.0), group="g")
    spec = streamed(spec, own)
    spec = restarting(spec, tmp_path / "r", (0.5,), plan_sha256="ab")
    result = run(spec)
    (path,) = files_in(tmp_path / "r")
    assert [p.name for p in (tmp_path / "r").iterdir()] == [path.name]
    raw = content_of(path)
    bits = b"".join(
        struct.pack("<Q", v.size) + v.astype("<f8").tobytes() for v in (problem.u0, problem.p)
    )
    held = result.checkpoints[2]
    assert raw["checkpoint"].pop("leaves") == [
        {
            "node": "root",
            "proposal": held.leaves[0].dt,
            "eold": held.leaves[0].eold,
            "pid_history": list(held.leaves[0].pid_history),
            "accepted_any": True,
            "reject_last": False,
            "reject_more": False,
        }
    ]
    assert raw["checkpoint"] == {
        "macro_index": 2,
        "t": 0.5,
        "u": held.u.tolist(),
        "p": problem.p.tolist(),
        "every": {},
        "held": [],
        "warm": [],
        "integrals": [],
    }
    assert raw.pop("solves") == result.solves._asdict()  # all are zero
    assert raw.pop("locations") == result.locations._asdict()
    for name in ("accepted", "rejected", "rhs_calls", "jacobians", "factorizations"):
        assert 0 <= raw.pop(name) <= getattr(result, name)
    del raw["checkpoint"]
    assert len(raw.pop("sha256")) == 32
    assert len(raw.pop("stops_sha256")) == 64
    assert raw == {
        "format": "earthsci-integrator-restart",
        "version": 1,
        "producer": "python",
        "esm_integrator": "0.1.0",
        "element_type": "f64",
        "tspan": [0.0, 1.0],
        "macro_dt": 0.25,
        "algs": [["root", "Rodas4"]],
        "plan_sha256": "ab",
        "start_sha256": hashlib.sha256(bits).hexdigest(),
        "compiler": "jax",
        "rounding": "fast",
        "device_kind": jax.default_backend(),
        "times": [0.5],
        "sinks": [{"path": own.path, "group": "g", "records": 2}],
    }


def test_numbers_are_packed_in_their_element_type():
    import msgpack

    for dtype, single in ((np.float64, False), (np.float32, True)):
        values = np.array([1 / 3, -0.0, np.inf, 5e-324, np.nan], dtype)
        packed = b"".join(restart._packed({"u": values}))
        assert packed == msgpack.packb({"u": values.tolist()}, use_single_float=single)


def test_the_same_run_writes_the_same_bytes(tmp_path):
    for name in ("one", "two"):
        run(simple_run(tmp_path, directory=name))
    one, two = (files_in(tmp_path / name)[0].read_bytes() for name in ("one", "two"))
    assert one == two


def test_streams_are_on_the_disk_before_the_file_that_counts_them(tmp_path, monkeypatch):
    synced = []
    original = os.fsync

    def spy(descriptor):
        synced.append(os.path.relpath(os.readlink(f"/proc/self/fd/{descriptor}"), tmp_path))
        original(descriptor)

    monkeypatch.setattr(os, "fsync", spy)
    spec = simple_run(tmp_path, times=(0.5,))
    own = sink(spec.problem, tmp_path / "out", (0.5, 1.0), "a", group="x/y")
    run(streamed(spec, own))
    assert {"out/x/y/output_manifest.json", "out/x/y/a/c/1/0", "out/x/y", "out/x", "out", "."} <= {
        *synced[:-2]
    }
    assert synced[-2:] == ["restarts/.restart_0000000002.msgpack.tmp", "restarts"]


# A file that a run refuses


@pytest.fixture
def written(tmp_path):
    """The run that wrote a file, and the same run told to go on from it."""
    spec = simple_run(tmp_path, times=(0.5,))
    own = sink(spec.problem, tmp_path / "out", (0.5, 1.0))
    spec = streamed(spec, own)
    run(spec)
    (path,) = files_in(tmp_path / "restarts")
    return replace(
        spec,
        config=replace(spec.config, restart=replace(spec.config.restart, start_from=str(path))),
    )


def refused(spec, match, **arguments):
    stream = spec.config.output.sinks[0]
    before = read_stream(spec.problem, stream)[0]
    with pytest.raises(ConfigError, match=match) as error:
        run(spec, **arguments)
    assert spec.config.restart.start_from in str(error.value)
    # Refused before its streams were opened, so no record is gone.
    np.testing.assert_array_equal(read_stream(spec.problem, stream)[0], before)


def test_a_file_of_another_run(written):
    config = written.config

    def changed(**settings):
        return replace(written, config=replace(config, **settings))

    other = np.arange(10.0)
    refused(written, "restart_run_mismatch: written by a run with another initial state", u0=other)
    refused(written, "restart_run_mismatch: written by a run with another initial", p=np.ones(3))
    refused(changed(step=MacroStep(dt=0.125)), "another macro step")
    refused(changed(schedule=leaf("root", "advection", alg="Tsit5")), "another schedule")
    refused(changed(schedule=leaf("other", "advection")), "another schedule")
    refused(replace(written, tspan=(0.0, 2.0)), "another interval")
    planned = replace(config.restart, plan_sha256="ab")
    refused(changed(restart=planned), "restart_run_mismatch: written under another plan")


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("format", "other", "not of format"),
        ("version", 2, "not of format"),
        ("producer", None, "restart_run_mismatch: written by another implementation"),
        ("esm_integrator", "0.0.9", "another version of the specification"),
        ("element_type", "f32", "another element type"),
        ("compiler", "native", "restart_run_mismatch: written with another compiler"),
        ("rounding", "reproducible", "restart_run_mismatch: written with another rounding"),
        ("device_kind", "gpu", "restart_run_mismatch: written on another kind of device"),
        ("checkpoint", None, "it is damaged"),
        ("accepted", None, "it is damaged"),
    ],
)
def test_a_file_that_was_changed(written, field, value, match):
    import msgpack

    path = Path(written.config.restart.start_from)
    raw = content_of(path)
    raw.pop(field)
    if value is not None:
        raw[field] = value
    path.write_bytes(msgpack.packb(raw))
    refused(written, match)


def with_valid_checksum(content):
    import msgpack

    pack = msgpack.Packer().pack
    del content["sha256"]
    # The checksum is the last field of the map, and covers every byte before it.
    data = msgpack.packb({**content, "sha256": bytes(32)})
    data = data[: -len(pack("sha256") + pack(bytes(32)))]
    return data + pack("sha256") + pack(hashlib.sha256(data).digest())


def test_a_file_without_counts_of_locations(written):
    path = Path(written.config.restart.start_from)
    whole = run(written)
    content = content_of(path)
    del content["locations"]
    path.write_bytes(with_valid_checksum(content))
    resumed = run(written)
    assert resumed.locations == whole.locations == LocationCounts()
    assert resumed.accepted == whole.accepted
    np.testing.assert_array_equal(resumed.final_state, whole.final_state)


@pytest.mark.parametrize(
    "locations",
    [None, {}, {"switches": 1}, LocationCounts()._asdict() | {"margins": "many"}],
)
def test_a_file_with_damaged_counts_of_locations(written, locations):
    path = Path(written.config.restart.start_from)
    path.write_bytes(with_valid_checksum(content_of(path) | {"locations": locations}))
    refused(written, "it is damaged: (Key|Type|Value)Error")


def test_a_file_that_is_cut_short(written):
    path = Path(written.config.restart.start_from)
    path.write_bytes(path.read_bytes()[:-10])
    refused(written, "restart file")


def test_a_file_that_counts_other_records(written):
    config = written.config
    fewer = replace(config.output.sinks[0], times=(1.0,))
    spec = replace(written, config=replace(config, output=replace(config.output, sinks=(fewer,))))
    with pytest.raises(RunError, match=r"the restart file counts 2 records .* the run 1"):
        run(spec)


def test_the_identity_of_a_plan():
    plan = {
        "inputs": {"run_config": {"path": "r.json", "sha256": "aa"}, "model": {"sha256": "bb"}},
        "restart": {"path": "/r", "times": [1.0], "from": "latest"},
        "schedule": {"leaf": "x", "reltol": 1e-3},
    }
    identity = plan_identity(plan)
    assert plan["restart"]["from"] == "latest"  # the plan itself is as it was

    def with_(path, value):
        *parents, last = path
        changed = {k: dict(v) for k, v in plan.items()}
        changed["inputs"] = {k: dict(v) for k, v in plan["inputs"].items()}
        place = changed
        for key in parents:
            place = place[key]
        place[last] = value
        return plan_identity(changed)

    assert with_(("restart", "from"), "/r/restart_0000000001.msgpack") == identity
    assert with_(("inputs", "run_config", "sha256"), "cc") == identity
    assert with_(("schedule", "reltol"), 1e-4) != identity
    assert with_(("inputs", "model", "sha256"), "cc") != identity
    assert with_(("restart", "times"), [0.5, 1.0]) != identity


def test_saveat_changes_before_a_restart(tmp_path):
    problem, node, step = SCHEDULES["macro steps that limits choose"]()
    spec = spec_of(problem, node, (0.0, 1.0), None, [1.0], step=step)
    directory = tmp_path / "r"
    run(restarting(spec, directory, (0.5,)), saveat=[0.2])
    resume = restarting(spec, directory, (0.5,), "latest")
    with pytest.raises(ConfigError, match="other integration stops"):
        run(resume)
    run(resume, saveat=[0.2, 0.8])


def test_checkpoint_state_corruption(written):
    import msgpack

    path = Path(written.config.restart.start_from)
    raw = content_of(path)
    raw["checkpoint"]["u"][0] += 1.0
    path.write_bytes(msgpack.packb(raw))
    refused(written, "checksum mismatch")


def test_restart_work_counts_each_invocation_once(tmp_path, monkeypatch):
    from earthsci_integrator.host import driver

    ranges = []
    original = driver.fixed_step_rhs_calls

    def counted(clock, context, last, first):
        ranges.append((first, last))
        return original(clock, context, last, first)

    monkeypatch.setattr(driver, "fixed_step_rhs_calls", counted)
    spec = simple_run(tmp_path, times=(0.25, 0.5, 0.75, 1.0))
    node = leaf("root", "advection", alg="BS3", dt=0.125)
    whole = run(replace(spec, config=replace(spec.config, schedule=node)))
    assert sorted(ranges) == [(0, 1), (0, 4), (1, 2), (2, 3), (3, 4)]
    assert content_of(files_in(tmp_path / "restarts")[-1])["rhs_calls"] == whole.rhs_calls
