"""Whole runs: segments, stops, outputs, record buffers, failures, and their files.

States are compared at a relative tolerance of 1e-13 per step taken, which is far above the
rounding of one step and far below the effect of a wrong one. Programs with segments of
different lengths are different programs, so they agree to rounding and are compared the
same way.
"""

import json
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator import (
    Capacities,
    ConfigError,
    RunError,
    Tape,
    UnsupportedError,
    replay,
    run,
)
from earthsci_integrator.clock import build_clock
from earthsci_integrator.host import driver
from earthsci_integrator.host.results import write_result
from earthsci_integrator.host.tape import (
    ActiveSet,
    LeafRecord,
    MacroRecord,
    MapRecord,
    SolveRecord,
    SubcycleRecord,
    read_tape,
    write_tape,
)
from earthsci_integrator.program.context import build_context
from earthsci_integrator.program.status import ReturnCode
from earthsci_integrator.schedule import (
    MapNode,
    Output,
    OutputSink,
    Restart,
    SequenceNode,
    StrangNode,
)
from exact_operators import SwapAndCount, cell_problem, small_problem
from hand_built import Formula, leaf, with_operators
from plain_run import plain_run, plain_steps, spec_of
from stub_node import StubNode

RTOL = 1e-13

NESTED = SequenceNode(
    id="root",
    children=(
        StrangNode(
            id="split",
            children=(
                leaf("half", "advection"),
                leaf("fine", "reaction", alg="BS3", dt=0.03, bind_dt={"p1": "leaf"}),
            ),
        ),
        leaf("both", "advection", "reaction", alg="RK4"),
    ),
)
EMPTY = SequenceNode(id="root", children=())


def with_options(spec, **options):
    return replace(spec, options=replace(spec.options, **options))


# States


def test_a_nested_schedule_against_a_plain_integration():
    problem = cell_problem()
    outputs = [0.3, 0.8, 2.05]
    spec = spec_of(problem, NESTED, (0.0, 2.05), 0.1, outputs)
    result = run(spec)
    bounds = np.append(0.1 * np.arange(21), 2.05)
    states, steps = plain_run(problem, NESTED, bounds)
    np.testing.assert_array_equal(result.times, [0.0, *outputs])
    np.testing.assert_array_equal(result.states[0], problem.u0)
    for state, macro_steps in zip(result.states[1:], (3, 8, 21), strict=True):
        np.testing.assert_allclose(state, states[macro_steps], rtol=steps[macro_steps] * RTOL)
    assert result.succeeded
    assert result.failure is None
    assert (result.accepted, result.rejected) == (steps[-1], 0)
    assert result.compilations == 1
    assert result.final_time == 2.05
    np.testing.assert_array_equal(result.final_state, result.states[-1])


@pytest.mark.parametrize("compile_size", ["unrolled", "loop"])
def test_segments_of_different_lengths_agree(compile_size):
    problem = cell_problem()
    spec = spec_of(problem, NESTED, (0.0, 2.0), 0.1, [0.5, 2.0], compile_size=compile_size)
    states, steps = plain_run(problem, NESTED, np.append(0.1 * np.arange(20), 2.0))
    results = [
        run(with_options(spec, capacities=Capacities(macro_steps=macro_steps)))
        for macro_steps in (1, 7, 1024)
    ]
    for result in results:
        np.testing.assert_allclose(result.states[1:], states[[5, 20]], rtol=steps[-1] * RTOL)
        np.testing.assert_allclose(result.states, results[0].states, rtol=steps[-1] * RTOL)
        assert (result.accepted, result.rhs_calls) == (steps[-1], results[0].rhs_calls)
        assert result.compilations == 1


def test_a_leaf_that_is_the_whole_schedule_lands_on_its_outputs():
    problem = small_problem()
    outputs = [0.25, 0.7, 1.0, 1.6, 2.5]
    node = leaf("root", "quadratic", alg="Tsit5", dt=0.2)
    result = run(spec_of(problem, node, (0.0, 2.5), 1.0, outputs))
    rows, ends = [], []
    for t0, t1 in ((0.0, 1.0), (1.0, 2.0), (2.0, 2.5)):
        steps, after = plain_steps(0.2, t0, t1, outputs)
        rows, ends = rows + steps, ends + after

    # Every step of its own as a macro step gives the states at all of their ends.
    whole = leaf("root", "quadratic", alg="Tsit5")
    states, _ = plain_run(problem, whole, [0.0, *ends])
    np.testing.assert_array_equal(result.times, [0.0, *outputs])
    for time, state in zip(outputs, result.states[1:], strict=True):
        taken = ends.index(time) + 1
        np.testing.assert_allclose(state, states[taken], rtol=taken * RTOL)
    assert result.accepted == len(rows)
    assert result.compilations == 1


def test_an_output_is_reported_at_the_time_that_was_asked_for():
    result = run(spec_of(cell_problem(3), NESTED, (0.0, 1.0), 0.1, [0.3, 0.7]))
    assert 3 * 0.1 != 0.3
    np.testing.assert_array_equal(result.times, [0.0, 0.3, 0.7])
    # The run goes on to the end of its interval all the same.
    assert result.final_time == 1.0


@pytest.mark.parametrize("dtype", [float, int])
def test_the_callers_state_parameters_and_times(dtype):
    problem = small_problem()
    problem = replace(problem, p=problem.p.astype(dtype))
    node = SequenceNode(id="root", children=(leaf("only", "quadratic"),))
    spec = spec_of(problem, node, (0.0, 1.0), 0.25)
    u0, p = np.array([0.2, 0.3]), np.array([-0.4, 0.1])
    result = run(spec, u0=u0, p=p, saveat=[1.0, 0.5, 0.5, 0.0, 3.0])
    states, _ = plain_run(replace(problem, u0=u0, p=p), node, 0.25 * np.arange(5))
    np.testing.assert_array_equal(result.times, [0.0, 0.5, 1.0])
    np.testing.assert_allclose(result.states, states[[0, 2, 4]], rtol=4 * RTOL)
    # The caller's arrays and the problem's are not changed.
    np.testing.assert_array_equal(u0, [0.2, 0.3])
    np.testing.assert_array_equal(run(spec).states[0], problem.u0)
    with pytest.raises(ConfigError, match="u0"):
        run(spec, u0=np.zeros(3))
    with pytest.raises(ConfigError, match="p has shape"):
        run(spec, p=np.zeros(3))
    assert run(spec, saveat=[]).times.tolist() == [0.0]


def test_a_map_changes_the_state_and_the_parameters():
    problem = small_problem()
    node = SequenceNode(id="root", children=(MapNode(id="swap", operator="swap"),))
    result = run(spec_of(problem, node, (0.0, 1.5), 0.5, [0.5, 1.5]))
    np.testing.assert_array_equal(result.states, [[1.0, -0.5], [-0.5, 1.0], [-0.5, 1.0]])
    # Each macro step adds its length, a binary fraction, to parameter 0.
    np.testing.assert_array_equal(result.checkpoints[-1].p, [problem.p[0] + 1.5, problem.p[1]])
    assert (result.accepted, result.rhs_calls) == (0, 0)


def test_a_run_uncompiled_and_on_a_given_device():
    spec = spec_of(cell_problem(3), NESTED, (0.0, 0.5), 0.1)
    expected = run(spec)
    device = run(with_options(spec, device=jax.devices()[0]))
    uncompiled = run(with_options(spec, disable_jit=True))
    assert (device.compilations, uncompiled.compilations) == (1, 0)
    for result in (device, uncompiled):
        np.testing.assert_allclose(result.states, expected.states, rtol=result.accepted * RTOL)


# Compilation and host contact


def test_a_run_compiles_its_program_once():
    counted = Formula("counted", [0, 1], lambda u, p, t: -u * u)
    problem = with_operators(small_problem(), counted)
    node = SequenceNode(id="root", children=(leaf("only", "counted", alg="ForwardEuler"),))

    def traces(tf, outputs, **capacities):
        counted.traces = 0
        options = {"compile_size": "unrolled", "capacities": Capacities(**capacities)}
        assert run(spec_of(problem, node, (0.0, tf), 0.25, outputs, **options)).compilations == 1
        return counted.traces

    # One macro step, against 200 in more than 40 calls of several lengths.
    assert traces(0.25, [0.25]) == traces(50.0, [1.0, 1.25, 30.0], macro_steps=5)


def test_only_what_an_output_asks_for_leaves_the_device(monkeypatch):
    asked = []
    original = driver._due_states

    def spy(samples, u, inside, at_end):
        rows = original(samples, u, inside, at_end)
        asked.append(rows.shape)
        return rows

    monkeypatch.setattr(driver, "_due_states", spy)
    node = leaf("root", "quadratic", dt=0.2)
    run(spec_of(small_problem(), node, (0.0, 5.0), 1.0, [0.3, 0.5, 2.0, 2.5, 3.0]))
    # Two samples, then a boundary, then both. Nothing for the two macro steps without.
    assert asked == [(2, 2), (1, 2), (2, 2)]


def test_short_segments_do_not_scan_the_whole_clock(monkeypatch):
    class RunArray(np.ndarray):
        def __gt__(self, other):
            pytest.fail("compared every stop")

        def __eq__(self, other):
            pytest.fail("compared every output step")

        def __array_function__(self, func, types, args, kwargs):
            if func is np.where:
                assert self.size == 1, "masked steps outside the segment"
            return super().__array_function__(func, types, args, kwargs)

    def guarded_clock(spec, context):
        clock = build_clock(spec, context)
        (table,) = clock.leaves
        return replace(
            clock,
            stops=clock.stops.view(RunArray),
            output_steps=clock.output_steps.view(RunArray),
            leaves=(replace(table, computed=table.computed.view(RunArray)),),
        )

    monkeypatch.setattr(driver, "build_clock", guarded_clock)
    node = leaf("root", "quadratic", dt=0.25)
    outputs = [0.25, 0.5, 0.75, 1.0]
    result = run(spec_of(small_problem(), node, (0.0, 1.0), 0.25, outputs))
    np.testing.assert_array_equal(result.times, [0.0, *outputs])


# Record buffers


def stubbed(root, macro_steps=20, **capacities):
    """Run the loop with a stub in place of the schedule, over macro steps of 0.5."""
    problem = small_problem()
    tf = 0.5 * macro_steps
    spec = spec_of(problem, EMPTY, (0.0, tf), 0.5, [2.0, tf], capacities=Capacities(**capacities))
    context = build_context(spec)
    return driver.advance(root, context, build_clock(spec, context), problem.u0, problem.p)


def check_stubbed(trajectory, records):
    """Check that a stubbed run of 20 macro steps ended, with every record once."""
    u0 = small_problem().u0  # binary fractions, as the macro steps are: the sums are exact
    np.testing.assert_array_equal(trajectory.states, [u0 + 2.0, u0 + 10.0])
    assert trajectory.macro_steps == 20
    expected = [(k, i) for k in range(20) for i in range(records(k))]
    actual = zip(trajectory.steps.t.tolist(), trajectory.steps.h.tolist(), strict=True)
    assert list(actual) == expected


def test_a_buffer_of_one_macro_step_is_enough():
    root = StubNode(records=lambda k: 0 * k + 3)
    trajectory = stubbed(root, accepted_steps=3)
    check_stubbed(trajectory, lambda k: 3)
    assert trajectory.compilations == 1


def test_a_full_buffer_loses_no_record():
    root = StubNode(records=lambda k: k % 4)
    trajectory = stubbed(root, accepted_steps=7)
    check_stubbed(trajectory, lambda k: k % 4)
    assert trajectory.compilations == 1


def test_a_macro_step_that_cannot_fit_compiles_once_more():
    # Far more than twice the buffer, and only in macro step 11.
    root = StubNode(records=lambda k: jnp.where(k == 11, 50, 1))
    with pytest.warns(RuntimeWarning, match="macro step 11 needs larger record buffers"):
        trajectory = stubbed(root, accepted_steps=2)
    check_stubbed(trajectory, lambda k: 50 if k == 11 else 1)
    assert trajectory.compilations == 2
    once = StubNode()
    stubbed(once)
    assert root.traces == 2 * once.traces


# Failures


def test_a_fault_returns_the_state_of_the_macro_step_before():
    blow_up = Formula("blow_up", [0, 1], lambda u, p, t: jnp.where(t >= 1.3, jnp.inf, -u))
    problem = with_operators(small_problem(), blow_up)
    node = SequenceNode(
        id="root",
        children=(
            leaf("before", "quadratic"),
            leaf("fails", "blow_up", alg="ForwardEuler", dt=0.0625),
            leaf("after", "quadratic"),
        ),
    )
    spec = spec_of(problem, node, (0.0, 2.0), 0.25, [0.5, 1.0, 1.5, 2.0], history=True)
    result = run(spec)
    assert (result.retcode, result.succeeded) == ("Unstable", False)
    failure = result.failure
    assert (failure.code, failure.node, failure.macro_step) == ("Unstable", "fails", 5)
    # The first step whose slope is infinite starts at 1.3125.
    assert failure.time == 1.3125
    assert "'fails'" in failure.message
    assert (failure.unit, failure.document) == (None, None)

    shorter = run(spec_of(problem, node, (0.0, 1.25), 0.25, [0.5, 1.0]))
    assert result.final_time == 1.25
    np.testing.assert_allclose(result.final_state, shorter.final_state, rtol=30 * RTOL)
    np.testing.assert_array_equal(result.times, [0.0, 0.5, 1.0])
    np.testing.assert_allclose(result.states, shorter.states, rtol=30 * RTOL)
    # Nothing of the failed macro step is counted or recorded.
    assert (result.accepted, result.rhs_calls) == (shorter.accepted, shorter.rhs_calls)
    assert result.tape.records[-1].path == "4"
    assert [point.macro_index for point in result.checkpoints] == list(range(6))
    with pytest.raises(RunError, match="Unstable"):
        write_result(result, "case", "unused.json")


def test_a_fault_in_the_first_macro_step_returns_the_initial_state():
    problem = small_problem()
    context = build_context(spec_of(problem, EMPTY, (0.0, 1.0), 0.5))
    trajectory = stubbed(StubNode(fault_at=0))
    assert trajectory.macro_steps == 0
    assert trajectory.states.shape == (0, 2)
    (only,) = trajectory.checkpoints
    assert (only.macro_index, only.t) == (0, 0.0)
    np.testing.assert_array_equal(only.u, problem.u0)
    failure = driver.describe_failure(jax.device_get(trajectory.carry.status), context)
    assert (failure.code, failure.node, failure.time) == ("SolveFailure", "root", 0.125)


def test_a_failed_check_names_its_document():
    checked = Formula("checked", [0, 1], lambda u, p, t: -u, check=lambda u, t: t < 0.6)
    problem = replace(
        with_operators(small_problem(), checked), documents=("rates.esm", "limits.esm")
    )
    node = SequenceNode(id="root", children=(leaf("only", "checked", alg="ForwardEuler"),))
    result = run(spec_of(problem, node, (0.0, 2.0), 0.25))
    assert result.retcode == ReturnCode.Failure.name
    assert result.failure.document == "limits.esm"
    assert (result.failure.macro_step, result.failure.time) == (3, 0.75)
    assert "check 4" in result.failure.message and "element 7" in result.failure.message


# What a run keeps


def test_checkpoints():
    problem = cell_problem(3)
    spec = spec_of(problem, NESTED, (0.0, 0.5), 0.1)
    ends = run(spec)
    assert ends.tape is None
    assert [point.macro_index for point in ends.checkpoints] == [0, 5]
    every = run(with_options(spec, history=True))
    assert [point.macro_index for point in every.checkpoints] == list(range(6))
    states, steps = plain_run(problem, NESTED, np.append(0.1 * np.arange(5), 0.5))
    np.testing.assert_allclose(
        [point.u for point in every.checkpoints], states, rtol=steps[-1] * RTOL
    )
    np.testing.assert_allclose([p.t for p in every.checkpoints], 0.1 * np.arange(6), rtol=1e-15)
    assert every.compilations == 1


def test_the_tape_of_a_run():
    node = SequenceNode(
        id="root",
        children=(
            MapNode(id="swap", operator="swap"),
            StrangNode(
                id="split",
                children=(leaf("half", "quadratic"), leaf("fine", "quadratic", dt=0.25)),
            ),
        ),
    )
    result = run(spec_of(small_problem(), node, (0.0, 1.5), 1.0, history=True))

    def taken(path, t, dt, *steps):
        return LeafRecord(
            path=path,
            t=t,
            dt=dt,
            steps=steps,
            accepted=len(steps),
            rejected=0,
            retcode="Success",
        )

    # Every time is a binary fraction, so the records are exact.
    assert result.tape.records == (
        MapRecord(path="0/swap", t=0.0, dt=1.0, mask=()),
        taken("0/half", 0.0, 0.5, (0.0, 0.5)),
        taken("0/fine", 0.0, 1.0, (0.0, 0.25), (0.25, 0.25), (0.5, 0.25), (0.75, 0.25)),
        taken("0/half#1", 0.5, 0.5, (0.5, 0.5)),
        MacroRecord(path="0", t=0.0, dt=1.0, reason="step.dt"),
        MapRecord(path="1/swap", t=1.0, dt=0.5, mask=()),
        taken("1/half", 1.0, 0.25, (1.0, 0.25)),
        taken("1/fine", 1.0, 0.5, (1.0, 0.25), (1.25, 0.25)),
        taken("1/half#1", 1.25, 0.25, (1.25, 0.25)),
        MacroRecord(path="1", t=1.0, dt=0.5, reason="tstop"),
    )
    assert result.accepted == 10


def test_a_tape_reads_back_the_same(tmp_path):
    third = 0.1 / 3.0
    tape = Tape(
        (
            LeafRecord(
                path="0/a",
                t=0.0,
                dt=0.1,
                steps=((0.0, third), (-0.0, -np.inf)),
                accepted=2,
                rejected=1,
                retcode="DtNaN",
                clips=((1, (0, 3)),),
            ),
            MapRecord(path="0/m", t=0.0, dt=0.1, mask=(1, 0), eval_time=third),
            SubcycleRecord(path="0/s", t=0.0, dt=0.1, n=4),
            SubcycleRecord(path="0/s#1", t=0.0, dt=0.1, n=4, groups=(1, 3)),
            SolveRecord(
                path="0/z",
                t=0.0,
                dt=0.1,
                z=(0.25, np.inf),
                iterations=3,
                recover=("underrelax",),
                active={"z": ActiveSet(lower=(1,), degenerate=(1,))},
                last_pass=(third,),
            ),
            MacroRecord(path="0", t=0.0, dt=0.1, reason="step.dt"),
        )
    )
    path = tmp_path / "tape.jsonl"
    write_tape(tape, path)
    assert read_tape(path) == tape
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert lines[0]["steps"][1] == [0.0, "-Infinity"]
    assert lines[3]["groups"] == [1, 3]
    assert lines[4]["active"] == {"z": {"lower": [1], "degenerate": [1]}}
    assert "clips" not in lines[1] and "groups" not in lines[2]

    # A form that only another runtime writes: integers for times, and unset options.
    path.write_text('{"path": "0/a", "node": "map", "t": 0, "dt": 2, "mask": []}\n\n')
    assert read_tape(path).records == (MapRecord(path="0/a", t=0.0, dt=2.0, mask=()),)
    for line in ('{"path": "0"}', '{"path": "0", "node": "macro", "t": "nan", "dt": 1}', "[1"):
        path.write_text(line)
        with pytest.raises(ConfigError, match="line 1"):
            read_tape(path)


def test_the_result_file(tmp_path):
    result = run(spec_of(cell_problem(2), NESTED, (0.0, 0.5), 0.1, [0.3, 0.5]))
    path = tmp_path / "result.json"
    write_result(result, "cells.nested", path)
    raw = json.loads(path.read_text())
    assert (raw["case"], raw["producer"]) == ("cells.nested", "python")
    # The shortest form that reads back as the same number.
    np.testing.assert_array_equal(raw["t"], result.times)
    np.testing.assert_array_equal(raw["u"], result.states)
    assert raw["stats"] == {
        "accepted": result.accepted,
        "rejected": 0,
        "rhs_calls": result.rhs_calls,
    }


# What is refused


def test_what_the_run_loop_does_not_support(tmp_path):
    spec = spec_of(cell_problem(3), NESTED, (0.0, 1.0), 0.1)

    def refused(construct, spec):
        with pytest.raises(UnsupportedError, match=construct):
            run(spec)

    def configured(**settings):
        return replace(spec, config=replace(spec.config, **settings))

    sink = OutputSink(path="out", group="", times=(1.0,), axes={}, variables={})
    output = Output(times=(1.0,), stream_only=False, time_units="s", sinks=(sink,))
    refused("restart", configured(restart=Restart(path="out")))
    refused("output streams", configured(output=output))
    refused("data", replace(spec, forcing_times=np.array([0.5])))
    refused("directory", with_options(spec, checkpoint_dir=tmp_path))
    with pytest.raises(UnsupportedError, match="replaying"):
        replay(spec, Tape(()))


def test_the_tape_of_a_map_that_takes_decisions_is_refused():
    class Deciding(SwapAndCount):
        name = "deciding"

        def apply(self, u, p, t, dt, forcing):
            return super().apply(u, p, t, dt, forcing)._replace(mask=jnp.zeros(3, jnp.uint8))

    problem = with_operators(small_problem(), maps=(Deciding(),))
    node = SequenceNode(id="root", children=(MapNode(id="m", operator="deciding"),))
    spec = spec_of(problem, node, (0.0, 1.0), 0.5)
    assert run(spec).succeeded
    with pytest.raises(UnsupportedError, match="decisions") as error:
        run(with_options(spec, history=True))
    assert error.value.node == "m"
