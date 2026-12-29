"""The output streams of a run, read back with EarthSciIO.

A stream's records are the samples the run also reports in memory, as binary64. So the two
agree bit for bit, and those comparisons have no tolerance.
"""

import json
import os
import re
import threading
import time
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator import Capacities, ConfigError, RunError, UnsupportedError, replay, run
from earthsci_integrator.clock import build_clock
from earthsci_integrator.host import driver, streams
from earthsci_integrator.host import run_files as host_files
from earthsci_integrator.host.restart import file_name, files_in
from earthsci_integrator.operators.interface import ok
from earthsci_integrator.output_checks import is_group_name, node_name
from earthsci_integrator.parts import cut_into_parts
from earthsci_integrator.problem import Problem, StateLayout
from earthsci_integrator.program.context import build_context
from earthsci_integrator.schedule import (
    Control,
    Domain,
    LinsolveSpec,
    MacroStep,
    MaximumLimit,
    SequenceNode,
    StrangNode,
)
from exact_operators import cell_problem, small_problem
from forced_problem import forced_run
from hand_built import Formula, leaf, with_operators
from plain_adjoint import assert_gradient_is_right, differentiating
from plain_run import spec_of
from recorded_runs import assert_same_checkpoints
from run_files import TIME_UNITS, needs_writer, read_stream, restarting, sink, streamed
from solve_schedules import coupled_problem
from solve_schedules import schedule as solves_between_leaves
from switching_problem import Switching, spec_for
from test_adjoint_explicit import one_leaf
from test_forcing import counted
from test_switching import CELLS, START, crossing, sliding
from test_switching_forcing import one_record

pytestmark = needs_writer

TIGHT = Control(reltol=1e-6, abstol=1e-8)
DENSE = LinsolveSpec(kind="dense_lu")
RATES = np.array([1.0, -2.0, 3.0, 0.5, 4.0, -0.25, 8.0])
MANIFEST = "output_manifest.json"


def grid_problem(rates=RATES):
    """A 2 by 3 state, stored with its first axis contiguous, and a scalar. Their rates are constant."""
    slope = Formula("slope", np.arange(7), lambda u, p, t: jnp.asarray(rates))
    return Problem(
        name="grid",
        layout=StateLayout.of({"Air.T": (2, 3), "level": ()}),
        u0=np.arange(7.0),
        param_names=(),
        p=np.zeros(0),
        tspan=(0.0, 1.0),
        operators={"slope": slope},
    )


def grid_run(outputs=(1.0,), dt=0.25, **options):
    node = SequenceNode(id="root", children=(leaf("only", "slope", alg="ForwardEuler"),))
    return spec_of(grid_problem(), node, (0.0, 1.0), dt, list(outputs), **options)


def files_below(path):
    return {
        str(file.relative_to(path)): file.read_bytes() for file in path.rglob("*") if file.is_file()
    }


# What a stream holds


@pytest.mark.parametrize("group", ["", "grids/air"])
def test_a_stream_holds_the_samples_and_describes_them(tmp_path, group):
    import zarr

    times = (0.25, 0.5, 1.0)
    spec = grid_run(times)
    own = sink(spec.problem, tmp_path / "out.zarr", times, group=group)
    result = run(streamed(spec, own))
    found, rows = read_stream(spec.problem, own)
    np.testing.assert_array_equal(found, [0.0, *times])
    np.testing.assert_array_equal(found, result.times)
    np.testing.assert_array_equal(rows, result.states)
    # Rates and steps are binary fractions, so the sums are exact.
    np.testing.assert_array_equal(rows, np.arange(7.0) + np.outer(found, RATES))

    store = zarr.open_group(tmp_path / "out.zarr" / group, mode="r")
    field, clock = store["Air.T"], store["time"]
    assert field.shape == (4, 2, 3)
    assert field.dtype == np.float64
    assert field.metadata.dimension_names == ("time", "Air.T_0", "Air.T_1")
    assert dict(field.attrs) == {"model_variable": "Air.T", "units": "K"}
    assert store["level"].metadata.dimension_names == ("time",)
    assert clock.attrs["units"] == TIME_UNITS
    axis = store["Air.T_1"]
    np.testing.assert_array_equal(axis[:], [0.0, 10.0, 20.0])
    assert dict(axis.attrs) == {"units": "m", "model_axis": "Air.T_1"}
    # Row 0 of the model's first axis is every other number of the state.
    np.testing.assert_array_equal(field[0], np.arange(6.0).reshape(3, 2).T)

    base = tmp_path / "out.zarr" / group
    manifest = json.loads((base / MANIFEST).read_text())
    assert manifest["base_url"] == str(base)
    assert manifest["total_records"] == 4
    assert [entry["name"] for entry in manifest["vars"]] == ["Air.T", "level"]
    assert (base / streams.CLAIM).is_file()
    assert not list(base.glob(f"{streams._STAGING}*"))


def test_streams_have_times_and_variables_of_their_own(tmp_path):
    problem = cell_problem(5)
    outputs = [0.35, 0.5, 1.0]
    node = leaf("root", "advection", alg="Tsit5", dt=0.03)
    spec = spec_of(problem, node, (0.0, 1.0), 0.1, outputs)
    sinks = (
        sink(problem, tmp_path / "one", (0.35, 1.0), "a"),
        sink(problem, tmp_path / "one", (0.15, 0.17, 0.5), "b", group="other"),
        sink(problem, tmp_path / "two", (0.3,)),
    )
    result = run(streamed(spec, *sinks))
    # The states at every record time, from a run that reports them all in memory.
    everything = sorted({*outputs, 0.15, 0.17, 0.3})
    expected = run(replace(spec, output_times=np.array(everything)))
    at = dict(zip(expected.times.tolist(), expected.states, strict=True))
    np.testing.assert_array_equal(result.times, [0.0, *outputs])
    np.testing.assert_array_equal(result.states, [at[t] for t in result.times])
    for own, part in zip(sinks, (slice(0, 5), slice(5, 10), slice(0, 10)), strict=True):
        times, rows = read_stream(problem, own)
        np.testing.assert_array_equal(times, [0.0, *own.times])
        np.testing.assert_array_equal(rows, [at[t][part] for t in times])


def test_records_inside_the_steps_of_a_leaf_that_chooses_them(tmp_path):
    problem = small_problem()
    node = leaf("root", "quadratic", alg="Tsit5", dt=None, control=TIGHT)
    times = (0.3, 0.31, 0.7, 1.0)
    for name, step in (("fixed", MacroStep(dt=0.5)), ("chosen", MacroStep())):
        spec = spec_of(problem, node, (0.0, 1.0), None, list(times), step=step)
        own = sink(problem, tmp_path / name, times)
        result = run(streamed(spec, own))
        found, rows = read_stream(problem, own)
        np.testing.assert_array_equal(found, result.times)
        np.testing.assert_array_equal(rows, result.states)


def test_a_record_near_a_boundary_has_the_time_of_the_boundary(tmp_path):
    spec = grid_run((0.3, 1.0), dt=0.1)
    near = np.nextafter(0.3, 1)
    own = sink(spec.problem, tmp_path / "out", (near, 1.0))
    result = run(streamed(spec, own))
    times, rows = read_stream(spec.problem, own)
    np.testing.assert_array_equal(times, [0.0, 0.3, 1.0])
    assert result.accepted == 10  # and no step from one time to the other
    # Ten steps of a constant slope, each rounded.
    np.testing.assert_allclose(rows[1], np.arange(7.0) + 0.3 * RATES, rtol=1e-14)
    both = sink(spec.problem, tmp_path / "both", (0.3, np.nextafter(0.3, 1)))
    with pytest.raises(ConfigError, match="same landing tolerance"):
        streamed(spec, both)


def test_chunks_have_at_most_64_elements_along_an_axis(tmp_path):
    problem = cell_problem(150)
    spec = spec_of(problem, leaf("root", "advection"), (0.0, 1.0), 0.5, [0.5, 1.0])
    own = sink(problem, tmp_path / "out", (0.5, 1.0), "a")
    result = run(streamed(spec, own))
    chunks = {p.relative_to(tmp_path / "out/a/c") for p in (tmp_path / "out/a/c").glob("*/*")}
    assert {str(chunk) for chunk in chunks} == {f"{t}/{c}" for t in range(3) for c in range(3)}
    np.testing.assert_array_equal(read_stream(problem, own)[1], result.states[:, :150])


def test_a_stream_of_the_unknowns_of_a_solve(tmp_path):
    problem = coupled_problem()
    times = (0.2, 0.5, 1.0)
    spec = spec_of(problem, solves_between_leaves(problem), (0.0, 1.0), 0.1, list(times))
    own = sink(problem, tmp_path / "out", times, "z")
    result = run(streamed(spec, own))
    found, rows = read_stream(problem, own)
    np.testing.assert_array_equal(found, result.times)
    np.testing.assert_array_equal(rows, result.states[:, 2:])
    assert np.all(rows[1:] != 0.0)  # which they start from


# Data that changes, at 0.5, 0.7, 1.0, 1.5, 1.9, 2.0 and 2.5


@pytest.mark.parametrize(
    "step, options",
    [
        (MacroStep(dt=0.1), {}),
        (MacroStep(dt=0.65), {"dt": 0.1}),
        (MacroStep(dt=1.0), {"dt": None, "control": TIGHT}),
        (MacroStep(limits=(MaximumLimit(0.3),)), {}),
    ],
    ids=["between macro steps", "inside them", "inside those of an adaptive leaf", "limits"],
)
def test_records_beside_changes_of_data(tmp_path, step, options):
    """Records at a change, on both sides of one in a macro step, and at the end of one."""
    node = leaf("root", "forced", alg="BS3", **options)
    step = replace(step, hit=("forcing_refresh", "output"))
    own_times, others = (0.2, 0.5, 0.6, 1.3, 1.9, 2.6), (0.6, 0.7, 2.3)

    def at(outputs):
        return forced_run(node, (0.0, 2.6), None, outputs, step=step)

    everything = run(at(sorted({*own_times, *others, 1.0})))
    states = dict(zip(everything.times.tolist(), everything.states, strict=True))
    spec = at([1.0, 1.9])
    own = sink(spec.problem, tmp_path / "own", own_times)
    other = sink(spec.problem, tmp_path / "other", others)
    result = run(streamed(spec, own, other))
    np.testing.assert_array_equal(result.states, [states[t] for t in (0.0, 1.0, 1.9)])
    for stream in (own, other):
        times, rows = read_stream(spec.problem, stream)
        np.testing.assert_array_equal(times, [0.0, *stream.times])
        np.testing.assert_array_equal(rows, [states[t] for t in times.tolist()])


@pytest.mark.parametrize(
    "macro_dt, last_time, reached, final_time",
    [(1.0, 0.85, 3, 0.0), (1.0, 1.8, 6, 1.0), (0.3, 1.35, 4, 1.2)],
)
def test_records_of_a_macro_step_in_parts_that_fails(
    tmp_path, macro_dt, last_time, reached, final_time
):
    """The stream and the result keep the outputs that the run reached."""
    times = (0.2, 0.5, 0.7, 0.95, 1.4, 1.6, 2.6)
    node = leaf("root", "forced", alg="BS3", dt=0.1)
    spec = forced_run(node, (0.0, 2.6), macro_dt, times)
    expected = run(spec)
    spec = forced_run(node, (0.0, 2.6), macro_dt, times, last_time=last_time)
    own = sink(spec.problem, tmp_path / "out", times)
    result = run(streamed(spec, own))
    assert not result.succeeded
    found, rows = read_stream(spec.problem, own)
    np.testing.assert_array_equal(found, [0.0, *times[:reached]])
    np.testing.assert_array_equal(rows, expected.states[: reached + 1])
    np.testing.assert_array_equal(result.times, found)
    np.testing.assert_array_equal(result.states, rows)
    assert result.final_time == pytest.approx(final_time, rel=1e-15)


def test_a_read_that_fails_keeps_the_records_before_it(tmp_path):
    """The macro step from 1.0 has records at 1.2 and 1.5 when the data of 2.0 is needed."""
    times = (0.5, 0.9, 1.2, 1.5, 2.6)
    node = leaf("root", "forced", alg="BS3", dt=0.1)
    expected = run(forced_run(node, (0.0, 2.6), 1.0, times))
    spec = forced_run(node, (0.0, 2.6), 1.0, times, read=counted(fails=4)[0])
    own = sink(spec.problem, tmp_path / "out", times)
    result = run(streamed(spec, own))
    assert (result.retcode, result.final_time) == ("Failure", 1.0)
    assert "at t = 2.0" in result.failure.message
    found, rows = read_stream(spec.problem, own)
    np.testing.assert_array_equal(found, [0.0, 0.5, 0.9, 1.2, 1.5])
    np.testing.assert_array_equal(rows, expected.states[:5])
    np.testing.assert_array_equal(result.times, found)
    np.testing.assert_array_equal(result.states, rows)


def test_a_replay_writes_nothing(tmp_path):
    spec = grid_run((0.5, 1.0), history=True)
    spec = streamed(spec, sink(spec.problem, tmp_path / "out", (0.25, 1.0)))
    result = run(spec)
    before = files_below(tmp_path)
    again = replay(spec, result.tape)
    np.testing.assert_array_equal(again.states, result.states)
    assert files_below(tmp_path) == before


@pytest.mark.parametrize("step", [0.25, None])
def test_the_gradient_of_a_run_with_a_stream(tmp_path, step):
    """The functional is a sum over the run's own output times, and not over the stream's."""
    options = {} if step is not None else {"dt": None, "step": None, "control": TIGHT}
    spec = one_leaf("BS3", "saveat", outputs=(0.5, 1.0), **options)
    own = sink(spec.problem, tmp_path / "out", (0.35, 1.0))
    made = assert_gradient_is_right(streamed(spec, own))
    assert 0.35 not in made.run.times
    assert read_stream(spec.problem, own)[0].tolist() == [0.0, 0.35, 1.0]


# Destinations


def test_an_existing_stream_is_refused_and_kept(tmp_path):
    spec = grid_run()
    first = sink(spec.problem, tmp_path / "out", (1.0,), group="a")
    run(streamed(spec, first))
    before = files_below(tmp_path)
    other = sink(spec.problem, tmp_path / "new", (1.0,))
    with pytest.raises(RunError, match="existing output stream or node 'time'") as error:
        run(streamed(spec, other, first))
    assert f"{tmp_path / 'out'} group 'a' at t=0.0" in str(error.value)
    assert files_below(tmp_path) == before
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("claim", ["file", "directory"])
def test_a_claimed_destination_is_refused(tmp_path, claim):
    # The Julia runtime's claim is a directory.
    spec = grid_run()
    path = tmp_path / "out" / streams.CLAIM
    path.parent.mkdir()
    path.touch() if claim == "file" else path.mkdir()
    with pytest.raises(
        RunError, match=f"existing output stream or node '{re.escape(streams.CLAIM)}"
    ):
        run(streamed(spec, sink(spec.problem, tmp_path / "out", (1.0,))))
    assert [p.name for p in (tmp_path / "out").iterdir()] == [streams.CLAIM]


def test_what_else_is_at_a_destination_stays(tmp_path):
    spec = grid_run()
    (tmp_path / "out" / "notes").mkdir(parents=True)
    (tmp_path / "out" / "notes" / "read.me").write_text("mine")
    root = sink(spec.problem, tmp_path / "out", (1.0,))
    inner = sink(spec.problem, tmp_path / "out", (0.5,), group="inner")
    run(streamed(spec, inner, root))
    assert (tmp_path / "out" / "notes" / "read.me").read_text() == "mine"
    assert read_stream(spec.problem, inner)[0].tolist() == [0.0, 0.5]
    assert read_stream(spec.problem, root)[0].tolist() == [0.0, 1.0]


def test_a_destination_inside_an_array_is_refused(tmp_path):
    spec = grid_run()
    (tmp_path / "out").mkdir()
    node = {"zarr_format": 3, "node_type": "array"}
    (tmp_path / "out" / "zarr.json").write_text(json.dumps(node))
    with pytest.raises(RunError, match="is not a Zarr v3 group"):
        run(streamed(spec, sink(spec.problem, tmp_path / "out", (1.0,), group="a/b")))


def test_a_destination_that_cannot_be_written_leaves_no_other_stream(tmp_path):
    spec = grid_run()
    (tmp_path / "file").write_text("in the way")
    fine = sink(spec.problem, tmp_path / "fine", (1.0,))
    with pytest.raises(RunError, match=r"Zarr output .*file/out") as error:
        run(streamed(spec, fine, sink(spec.problem, tmp_path / "file" / "out", (1.0,))))
    assert isinstance(error.value.__cause__, OSError)
    assert not (tmp_path / "fine" / "time").exists()
    assert not (tmp_path / "fine" / streams.CLAIM).exists()
    run(streamed(spec, fine))


@pytest.mark.skipif(os.geteuid() == 0, reason="the superuser may write anywhere")
def test_a_directory_without_permission(tmp_path):
    spec = grid_run()
    (tmp_path / "locked").mkdir(mode=0o500)
    with pytest.raises(RunError, match="Permission denied"):
        run(streamed(spec, sink(spec.problem, tmp_path / "locked", (1.0,))))


def test_what_the_streams_of_a_run_must_satisfy(tmp_path):
    spec = grid_run()

    def refused(match, *sinks):
        with pytest.raises(ConfigError, match=match):
            streamed(spec, *sinks)

    good = sink(spec.problem, tmp_path / "out", (1.0,))
    axis = next(iter(good.axes))
    wrong = replace(good.axes[axis], length=9, values=None)
    field = replace(good.variables["Air.T"], node="other")
    refused("absolute path", replace(good, path="out"))
    refused("invalid group", replace(good, group="../a"))
    refused("must increase", replace(good, times=(0.5, 0.25)))
    refused("must increase", replace(good, times=(1.5,)))
    refused("no variables", replace(good, variables={}))
    refused("not a state", replace(good, variables={"x": good.variables["level"]}))
    refused("invalid layout", replace(good, axes={**good.axes, axis: wrong}))
    refused("invalid layout", replace(good, variables={"Air.T": field}))
    refused("duplicate stream", good, good)
    refused("overlaps a node", good, replace(good, group="level/x"))


def test_names_in_a_store():
    # The cases of spec/plan.md §7.3.
    assert node_name("Air.T_2-x") == "Air.T_2-x"
    assert node_name("a b/é") == "a%20b%2F%C3%A9"
    assert node_name(".x") == "%2Ex"
    assert node_name("__x") == "%5F_x"
    assert node_name("time") == "%74ime"
    assert is_group_name("") and is_group_name("a/b.c")
    for bad in ("/a", "a//b", "a/", ".", "a/..", "__a", "a/time", "a b"):
        assert not is_group_name(bad)


# A run or a write that fails


def test_a_failed_run_keeps_the_records_that_it_reached(tmp_path):
    problem = small_problem()
    problem = with_operators(
        problem, Formula("late", [0], lambda u, p, t: 0.0 * u[:1], check=lambda u, t: t <= 0.6)
    )
    node = leaf("root", "quadratic", "late", dt=0.05)
    times = (0.2, 0.4, 0.6, 0.8, 1.0)
    spec = spec_of(problem, node, (0.0, 1.0), 0.2, list(times))
    own = sink(problem, tmp_path / "out", times)
    result = run(streamed(spec, own))
    assert not result.succeeded
    found, rows = read_stream(problem, own)
    np.testing.assert_array_equal(found, result.times)
    np.testing.assert_array_equal(rows, result.states)
    assert found[-1] == 0.6


# A record inside a macro step


INTERIOR = {
    "Tsit5, one size": {"alg": "Tsit5", "dt": 1.7},
    "Rosenbrock23, one size": {"alg": "Rosenbrock23", "dt": 1.7, "linsolve": DENSE},
    "clipped": {
        "alg": "BS3",
        "dt": 1.7,
        "domain": Domain(nonnegative="all", on_violation="clip"),
    },
    **{
        alg: {"alg": alg, "dt": None, "control": TIGHT, "linsolve": DENSE}
        for alg in ("Tsit5", "BS3", "Rosenbrock23", "TRBDF2")
    },
    "BackwardEuler": {
        "alg": "BackwardEuler",
        "dt": None,
        "control": Control(reltol=1e-3, abstol=1e-5),
        "linsolve": DENSE,
    },
}


class Slope(Formula):
    """A right-hand side with the derivatives that the implicit methods read."""

    def jac(self, u, p, t, forcing):
        return ok(jax.jacfwd(self.value)(u, p, t))

    def ft(self, u, p, t, forcing):
        return ok(jax.jacfwd(self.value, 2)(u, p, t))


def interior_run(tmp_path, options, *, last_time=np.inf, **settings):
    """A run over [0, 20] in macro steps of 10, with a record or only a sample at 5."""

    def rate(u, p, t):
        return jnp.stack([-0.3 * u[0] + 0.1 * u[1] * jnp.cos(t), 0.05 * u[0] - 0.2 * u[1]])

    check = (lambda u, t: t <= last_time) if np.isfinite(last_time) else None
    problem = Problem(
        name="two",
        layout=StateLayout.of({"a": (), "b": ()}),
        u0=np.array([1.0, 2.0]),
        param_names=(),
        p=np.zeros(0),
        tspan=(0.0, 20.0),
        operators={"slope": Slope("slope", np.arange(2), rate, check=check)},
    )
    node = leaf("root", "slope", **options)
    spec = spec_of(problem, node, (0.0, 20.0), 10.0, [5.0, 10.0, 20.0], history=True, **settings)
    own = sink(problem, tmp_path / "out", (5.0, 13.0))
    return spec, own


@pytest.mark.parametrize("name", INTERIOR)
def test_a_record_inside_a_macro_step_changes_nothing(tmp_path, name):
    """The host writes the record at 5 while the macro step of 10 is unfinished. A run with the
    same stop that the host learns of only at 10 has the same steps, counts and states."""
    spec, own = interior_run(tmp_path, INTERIOR[name])
    # Both have the second record's time as an output, which is a stop.
    spec = replace(spec, output_times=np.array([5.0, 10.0, 13.0, 20.0]))
    silent, writing = run(spec), run(streamed(spec, own))
    assert silent.succeeded
    assert repr(writing.tape.records) == repr(silent.tape.records)
    for count in ("accepted", "rejected", "rhs_calls", "jacobians", "factorizations"):
        assert getattr(writing, count) == getattr(silent, count), count
    np.testing.assert_array_equal(writing.times, silent.times)
    np.testing.assert_array_equal(writing.states, silent.states)
    assert_same_checkpoints(writing.checkpoints, silent.checkpoints)
    times, rows = read_stream(spec.problem, own)
    np.testing.assert_array_equal(times, [0.0, 5.0, 13.0])
    np.testing.assert_array_equal(rows, silent.states[[0, 1, 3]])


@pytest.mark.parametrize("options", [{"dt": 0.03}, {"dt": None, "control": TIGHT}])
def test_a_record_inside_a_macro_step_does_not_change_an_integral(tmp_path, options):
    spec = one_leaf("BS3", "time", outputs=(0.35, 0.45, 1.0), step=0.5, **options)
    own = sink(spec.problem, tmp_path / "out", (0.35, 0.45))
    silent, writing = run(spec), run(streamed(spec, own))
    assert silent.integral is not None
    assert writing.integral == silent.integral
    np.testing.assert_array_equal(writing.states, silent.states)


@pytest.mark.parametrize("options", [{"dt": 0.03}, {"dt": None, "control": TIGHT}])
def test_the_integral_of_states_that_the_leaf_does_not_advance(tmp_path, options):
    """They add their sum times the length of the whole macro step, whatever its parts."""
    others = np.array([0.7, 0.1, 1.9])
    problem = Problem(
        name="partial",
        layout=StateLayout.of({"x": (4,)}),
        u0=np.array([others[0], 1.0, *others[1:]]),
        param_names=(),
        p=np.zeros(0),
        tspan=(0.0, 1.0),
        operators={"decay": Formula("decay", [1], lambda u, p, t: -u[1:2])},
    )
    outputs = [0.11, 0.17, 0.3, 0.77, 1.0]
    node = leaf("root", "decay", alg="BS3", **options)
    spec = differentiating(spec_of(problem, node, (0.0, 1.0), 0.3, outputs), "x", "time")
    own = sink(problem, tmp_path / "out", (0.11, 0.17, 0.77))
    silent, writing = run(spec), run(streamed(spec, own))
    assert silent.integral == pytest.approx(1 - np.exp(-1) + others.sum(), rel=1e-6)
    assert writing.integral == silent.integral
    assert writing.accepted == silent.accepted
    np.testing.assert_array_equal(writing.states, silent.states)


@pytest.mark.parametrize("name", ["Tsit5, one size", "TRBDF2"])
def test_a_fault_after_a_record_inside_a_macro_step(tmp_path, name):
    """The record stays, and the state and the time go back to the start of the macro step."""
    spec, own = interior_run(tmp_path, INTERIOR[name], last_time=7.0)
    whole, _ = interior_run(tmp_path, INTERIOR[name])
    at_five = run(whole).states[1]
    result = run(streamed(spec, own))
    assert not result.succeeded
    assert (result.final_time, result.failure.macro_step) == (0.0, 0)
    assert result.failure.time > 5.0
    np.testing.assert_array_equal(result.final_state, spec.problem.u0)
    assert (len(result.tape.records), len(result.checkpoints)) == (0, 1)
    times, rows = read_stream(spec.problem, own)
    np.testing.assert_array_equal(times, [0.0, 5.0])
    np.testing.assert_array_equal(rows, [spec.problem.u0, at_five])


@pytest.mark.parametrize("name", ["Tsit5, one size", "Tsit5", "TRBDF2"])
@pytest.mark.parametrize(
    "last_time, reached, completed",
    [(4.95, 0, 0), (7.0, 1, 0), (9.0, 2, 0), (17.0, 4, 1)],
    ids=["in the step to an output", "after one", "after two", "in a later macro step"],
)
def test_outputs_in_memory_inside_a_macro_step_that_fails(
    tmp_path, name, last_time, reached, completed
):
    """They stay as a stream's records do, whether or not there is a stream."""
    outputs = np.array([5.0, 8.0, 10.0, 13.0, 18.0, 20.0])
    kept = [0.0, *([5.0, 8.0, 10.0, 13.0] if completed else outputs[:reached])]
    failing, _ = interior_run(tmp_path, INTERIOR[name], last_time=last_time)
    working, _ = interior_run(tmp_path, INTERIOR[name])
    failing, working = (replace(each, output_times=outputs) for each in (failing, working))
    whole = run(working)
    own = sink(failing.problem, tmp_path / "out", tuple(outputs))
    silent, writing = run(failing), run(streamed(failing, own))
    times, rows = read_stream(failing.problem, own)
    np.testing.assert_array_equal(times, kept)
    boundary = whole.checkpoints[completed]
    for result in (silent, writing):
        np.testing.assert_array_equal(result.times, times)
        np.testing.assert_array_equal(result.states, rows)
        np.testing.assert_array_equal(result.states, whole.states[: len(kept)])
        assert result.retcode == "Failure"
        assert result.failure == silent.failure
        assert (result.failure.macro_step, result.final_time) == (completed, boundary.t)
        np.testing.assert_array_equal(result.final_state, boundary.u)
        assert len(result.checkpoints) == completed + 1
        assert result.tape.records == whole.tape.records[: 2 * completed]
    assert (writing.accepted, writing.rejected) == (silent.accepted, silent.rejected)


@pytest.mark.parametrize("last_time", [np.inf, 17.0])
def test_files_and_outputs_need_no_history(tmp_path, monkeypatch, last_time):
    """A run without history has no room for a record of a step or of a clip. Its streams,
    restart files and outputs, those of a failed macro step included, are those of one with it."""
    import msgpack

    sizes = []

    def noted(*args, **options):
        sizes.append((options["steps"], options["clips"]))
        return buffers(*args, **options)

    buffers = driver.record_buffers
    monkeypatch.setattr(driver, "record_buffers", noted)
    found = []
    for history in (True, False):
        directory = tmp_path / str(history)
        options = INTERIOR["Tsit5"] | {"domain": Domain(nonnegative="all", on_violation="clip")}
        spec, own = interior_run(directory, options, last_time=last_time)
        spec = replace(
            spec,
            output_times=np.array([5.0, 10.0, 13.0, 20.0]),
            options=replace(spec.options, history=history),
        )
        result = run(restarting(streamed(spec, own), directory / "files", (10.0,)))
        assert result.succeeded == np.isinf(last_time)
        (file,) = files_in(directory / "files")
        stored = msgpack.unpackb(file.read_bytes())
        found.append((result, stored, read_stream(spec.problem, own)))
    (whole, stored, records), (result, stored_without, records_without) = found
    assert sizes[0][0] > 0
    assert set(sizes[len(sizes) // 2 :]) == {(0, 0)}
    assert result.tape is None
    np.testing.assert_array_equal(result.times, whole.times)
    np.testing.assert_array_equal(records_without[0], records[0])
    # The two are different programs.
    np.testing.assert_allclose(result.states, whole.states, rtol=1e-13)
    np.testing.assert_allclose(records_without[1], records[1], rtol=1e-13)
    np.testing.assert_array_equal(records_without[1], result.states[[0, 1, 3]])
    for count in ("accepted", "rejected", "rhs_calls"):
        assert stored_without[count] == stored[count], count
        assert getattr(result, count) == getattr(whole, count), count
    assert stored_without["checkpoint"]["u"] == pytest.approx(stored["checkpoint"]["u"], rel=1e-13)


@pytest.mark.parametrize("options", [{"alg": "Tsit5", "dt": 1.7}, INTERIOR["Tsit5"]])
def test_outputs_before_the_limit_of_attempts(tmp_path, options):
    """The leaf ends between its steps, and not in one."""
    control = replace(options.get("control", Control()), maxiters=6 if options["dt"] else 9)
    spec, _ = interior_run(tmp_path, options | {"control": control})
    outputs = (0.01, 0.02, 9.99, 10.0, 20.0)
    spec = replace(spec, output_times=np.array(outputs))
    own = sink(spec.problem, tmp_path / "out", outputs)
    silent, writing = run(spec), run(streamed(spec, own))
    times, rows = read_stream(spec.problem, own)
    np.testing.assert_array_equal(times, [0.0, 0.01, 0.02])
    for result in (silent, writing):
        assert (result.retcode, result.final_time) == ("MaxIters", 0.0)
        np.testing.assert_array_equal(result.times, times)
        np.testing.assert_array_equal(result.states, rows)


SURFACES = {
    "slides at the record": lambda: spec_for(CELLS, START, outputs=[1.0, 2.5, 4.0]),
    "slides, implicit": lambda: sliding("TRBDF2", outputs=[0.5, 2.0, 4.0]),
    "crosses between records": lambda: crossing(outputs=[1.0, 3.0, 4.0]),
    "crosses, Rosenbrock": lambda: crossing("Rodas4", outputs=[1.0, 3.0, 4.0]),
    "slides, clipped": lambda: sliding(
        outputs=[0.5, 2.0, 4.0], domain=Domain(nonnegative="all", on_violation="clip")
    ),
    "begins on a surface": lambda: spec_for(CELLS, [1.0, *START[1:]], outputs=[0.1, 4.0]),
}


@pytest.mark.parametrize("name", SURFACES)
def test_a_record_does_not_make_a_leaf_decide_its_mode(tmp_path, modes, name):
    """The mode between switching surfaces is that of the invocation, which goes on after the
    record."""
    spec = SURFACES[name]()
    own = sink(spec.problem, tmp_path / "out", tuple(spec.output_times[:-1].tolist()))
    assert run(spec).succeeded
    jax.effects_barrier()
    taken = [*modes]
    modes.clear()
    assert run(streamed(spec, own)).succeeded
    jax.effects_barrier()
    assert len(taken) > 0
    assert modes == taken


@pytest.mark.parametrize("name", SURFACES)
def test_a_record_changes_nothing_for_a_leaf_with_surfaces(tmp_path, name):
    spec = SURFACES[name]()
    own = sink(spec.problem, tmp_path / "out", tuple(spec.output_times[:-1].tolist()))
    silent, writing = run(spec), run(streamed(spec, own))
    assert silent.succeeded
    # The steps end at the crossings, so their times are those of the crossings too.
    assert repr(writing.tape.records) == repr(silent.tape.records)
    for count in ("accepted", "rejected", "rhs_calls", "jacobians", "factorizations"):
        assert getattr(writing, count) == getattr(silent, count), count
    np.testing.assert_array_equal(writing.states, silent.states)
    np.testing.assert_array_equal(read_stream(spec.problem, own)[1], silent.states[:-1])


def test_a_run_that_cannot_go_on_in_any_mode_keeps_its_records(tmp_path):
    """A Rosenbrock method cannot slide, as the leaf would from 1 on."""
    spec = sliding("Rodas4")
    own = sink(spec.problem, tmp_path / "out", (0.5, 2.0))
    with pytest.raises(UnsupportedError, match="sliding mode"):
        run(streamed(spec, own))
    times, rows = read_stream(spec.problem, own)
    np.testing.assert_array_equal(times, [0.0, 0.5])
    # Steps of a constant rate of 1.
    np.testing.assert_allclose(rows, [[0.0], [0.5]], rtol=1e-14)


def test_where_a_mode_goes_on_in_a_macro_step_in_parts(tmp_path):
    """It is decided again only where data changes that a switching function reads."""
    level, rate = (one_record([0.0, t], [1.0, 2.0]) for t in (1.3, 2.6))

    def field(xp, u, t, side, level, rate):
        return xp.where(side < 0, 1.0, -rate)

    operator = Switching(field, lambda xp, u, t, level, rate: u - level, 1, 1, buffers=[0])
    spec = spec_for(operator, [0.0], forcing=[level, rate], dt=2.0)
    spec = streamed(spec, sink(spec.problem, tmp_path / "out", (0.5, 3.0)))
    context = build_context(spec)
    parts = cut_into_parts(build_clock(spec, context), context)
    np.testing.assert_array_equal(parts.clock.macro.bounds, [0.0, 0.5, 1.3, 2.0, 2.6, 3.0, 4.0])
    np.testing.assert_array_equal(parts.rows.continues, [0, 1, 1, 0, 1, 1])
    np.testing.assert_array_equal(parts.rows.changes, [0, 1, 0, 1, 0, 0])
    np.testing.assert_array_equal(parts.rows.keeps_mode, [0, 1, 0, 0, 1, 1])


def test_a_record_buffer_that_is_too_small_after_a_record(tmp_path):
    """The program is compiled again and goes on from the record, which is not written again."""
    spec, _ = interior_run(tmp_path, INTERIOR["Tsit5"])
    spec = replace(spec, output_times=np.array([2.0, 10.0, 20.0]))
    own = sink(spec.problem, tmp_path / "out", (2.0,))
    whole = run(spec)
    steps = whole.tape.records[0].steps
    before = sum(t < 2.0 for t, _ in steps)
    assert len(steps) - before > before  # the part after 2 has more steps than the one before
    small = replace(
        spec, options=replace(spec.options, capacities=Capacities(accepted_steps=before))
    )
    with pytest.warns(RuntimeWarning, match="macro step 0 needs larger record buffers"):
        result = run(streamed(small, own))
    np.testing.assert_array_equal(result.states, whole.states)
    assert repr(result.tape.records[0]) == repr(whole.tape.records[0])
    times, rows = read_stream(spec.problem, own)
    np.testing.assert_array_equal(times, [0.0, 2.0])
    np.testing.assert_array_equal(rows, whole.states[:2])


def test_a_later_attempt_writes_a_record_once(tmp_path):
    """The run fails after a record inside a macro step, and goes on from the file before it."""
    failing, own = interior_run(tmp_path, INTERIOR["BS3"], last_time=16.0)
    whole, _ = interior_run(tmp_path, INTERIOR["BS3"])
    expected = run(replace(whole, output_times=np.array([5.0, 13.0, 20.0])))

    def job(spec):
        return run(restarting(streamed(spec, own), tmp_path / "r", (10.0, 20.0), "latest"))

    failed = job(failing)
    assert failed.final_time == 10.0
    np.testing.assert_array_equal(read_stream(whole.problem, own)[0], [0.0, 5.0, 13.0])
    # No file is made from the unfinished macro step.
    assert [file.name for file in files_in(tmp_path / "r")] == [file_name(1)]
    rest = job(whole)
    np.testing.assert_array_equal(rest.final_state, expected.final_state)
    times, rows = read_stream(whole.problem, own)
    np.testing.assert_array_equal(times, [0.0, 5.0, 13.0])
    np.testing.assert_array_equal(rows, expected.states[:3])


def test_a_record_is_written_while_its_macro_step_is_unfinished(tmp_path, monkeypatch):
    spec, own = interior_run(tmp_path, INTERIOR["BS3"])
    seen = []
    original = host_files.RunFiles.at_stop

    def spy(self, t, carry, *, completed):
        original(self, t, carry, completed=completed)
        seen.append((t, int(carry.clock.macro_index), completed))

    monkeypatch.setattr(host_files.RunFiles, "at_stop", spy)
    run(streamed(spec, own))
    assert seen == [(5.0, 0, False), (10.0, 1, True), (13.0, 1, False), (20.0, 2, True)]


def test_a_write_that_fails_names_the_record_and_keeps_those_before(tmp_path, monkeypatch):
    spec = grid_run()
    times = (0.25, 0.5, 0.75, 1.0)
    first = sink(spec.problem, tmp_path / "first", times)
    second = sink(spec.problem, tmp_path / "second", times)
    original = streams.Stream.append

    def full(self, t, fields):
        if self.sink is second and t == 0.5:
            raise OSError(28, "No space left on device")
        original(self, t, fields)

    monkeypatch.setattr(streams.Stream, "append", full)
    with pytest.raises(RunError) as error:
        run(streamed(spec, first, second))
    assert str(error.value) == (
        f"Zarr output {second.path} group '' at t=0.5: [Errno 28] No space left on device; "
        f"committed records [{first.path} group '': 3, {second.path} group '': 2]"
    )
    assert read_stream(spec.problem, first)[0].tolist() == [0.0, 0.25, 0.5]
    assert read_stream(spec.problem, second)[0].tolist() == [0.0, 0.25]
    assert not [t for t in threading.enumerate() if t.name.startswith("earthsci-integrator")]


# The device


def test_programs_do_not_depend_on_the_number_of_records(tmp_path, monkeypatch):
    problem = cell_problem(5)
    node = StrangNode(id="root", children=(leaf("t", "advection"), leaf("c", "reaction")))
    traces = []
    original = driver.build_program

    def counted(context):
        body = original(context)

        def traced(*arguments):
            traces.append(1)
            return body(*arguments)

        return traced

    monkeypatch.setattr(driver, "build_program", counted)
    streams.read_fields.clear_cache()
    found = []
    for records in (2, 4, 16):
        traces.clear()
        times = tuple((np.arange(1, records + 1) / records).tolist())
        spec = spec_of(problem, node, (0.0, 1.0), 1 / 32, [1.0])
        own = sink(problem, tmp_path / str(records), times)
        result = run(streamed(spec, own))
        assert len(read_stream(problem, own)[0]) == records + 1
        found.append((len(traces), result.compilations, streams.read_fields._cache_size()))
    assert found == [found[0]] * 3
    assert found[0][1:] == (1, 1)


def test_only_the_fields_of_a_stream_leave_the_device(tmp_path, monkeypatch):
    problem = cell_problem(5)
    asked = []
    original = host_files.read_fields

    def spy(*arguments):
        asked.append([field.size for field in original(*arguments)])
        return original(*arguments)

    monkeypatch.setattr(host_files, "read_fields", spy)
    spec = spec_of(problem, leaf("root", "advection"), (0.0, 1.0), 0.125, [1.0])
    spec = streamed(spec, sink(problem, tmp_path / "out", (0.5, 0.75), "b"))
    run(spec)
    assert asked == [[5], [5]]


def test_a_stream_does_not_change_the_program(tmp_path, monkeypatch):
    texts = []
    original = driver.compile_segment

    def spy(body, carry, inputs, **options):
        texts.append(jax.jit(body).lower(carry, inputs).as_text())
        return original(body, carry, inputs, **options)

    monkeypatch.setattr(driver, "compile_segment", spy)
    problem = small_problem()
    own = leaf("own", "quadratic", alg="Tsit5", dt=None, control=TIGHT)
    node = SequenceNode(id="root", children=(own,))
    times = (0.25, 0.5, 1.0)
    spec = spec_of(problem, node, (0.0, 1.0), 0.25, list(times))
    states = run(spec).states
    streaming = run(streamed(spec, sink(problem, tmp_path / "out", times)))
    np.testing.assert_array_equal(streaming.states, states)
    assert texts[0] == texts[1]
    # Nothing in a segment goes to the host.
    assert not re.search("callback|infeed|outfeed|send|recv", texts[0])


def test_a_slow_writer_holds_the_run_and_not_its_records(tmp_path, monkeypatch):
    spec = grid_run(dt=1 / 16)
    pending, most, started = 0, 0, []
    lock = threading.Lock()
    original_read, original_append = host_files.read_fields, streams.Stream.append

    def read(*arguments):
        nonlocal pending, most
        with lock:
            pending += 1
            most = max(most, pending)
            started.append(time.monotonic())
        return original_read(*arguments)

    def slow(self, t, fields):
        nonlocal pending
        original_append(self, t, fields)
        if t > 0:
            time.sleep(0.05)
            with lock:
                pending -= 1

    monkeypatch.setattr(host_files, "read_fields", read)
    monkeypatch.setattr(streams.Stream, "append", slow)
    times = tuple((np.arange(1, 17) / 16).tolist())
    own = sink(spec.problem, tmp_path / "out", times)
    run(streamed(spec, own))
    assert most == streams.PENDING_STOPS
    assert pending == 0
    assert len(read_stream(spec.problem, own)[0]) == 17


def test_a_field_is_a_copy_of_the_state():
    # The next call reuses the memory of the state, so a field must not share it.
    u = jnp.arange(8.0)
    (field,) = streams.read_fields(u, ((0, 8),))
    assert field.unsafe_buffer_pointer() != u.unsafe_buffer_pointer()


def test_retry_with_other_variables_preserves_unrelated_group(tmp_path):
    spec = grid_run()
    path = tmp_path / "out"
    run(streamed(spec, sink(spec.problem, path, (1.0,), "Air.T")))
    group = path / "level"
    group.mkdir()
    (group / "keep").write_text("unrelated")
    retry = restarting(spec, tmp_path / "r", (1.0,), "latest")
    with pytest.raises(RunError, match="existing output stream or node 'level'"):
        run(streamed(retry, sink(spec.problem, path, (1.0,), "level")))
    assert (group / "keep").read_text() == "unrelated"
    assert not (path / "Air.T").exists()


def test_root_stream_preserves_existing_staging_directory(tmp_path):
    spec = grid_run()
    staging = tmp_path / "out" / ".earthsci-integrator-staging"
    staging.mkdir(parents=True)
    (staging / "keep").write_text("unrelated")
    run(streamed(spec, sink(spec.problem, staging.parent, (1.0,))))
    assert (staging / "keep").read_text() == "unrelated"


@pytest.mark.parametrize("missing", [True, False])
def test_refused_resume_preserves_first_stream(tmp_path, missing):
    spec = grid_run()
    first, second = [sink(spec.problem, tmp_path / name, (0.5, 1.0)) for name in ("a", "b")]
    spec = streamed(spec, first, second)
    directory = tmp_path / "r"
    times = (0.5, 1.0)
    run(restarting(spec, directory, times))
    before = files_below(tmp_path / "a")
    if missing:
        (tmp_path / "b" / streams.CLAIM).unlink()
    else:
        from earthsciio.backends.zarr_write import ZarrWriter

        writer = ZarrWriter()
        writer.write_close(writer.write_resume(second.path, at=0.0))
    with pytest.raises(RunError, match="no output stream" if missing else "holds 1 records"):
        run(restarting(spec, directory, times, str(files_in(directory)[0])))
    assert files_below(tmp_path / "a") == before
