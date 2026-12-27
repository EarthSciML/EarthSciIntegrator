"""Runs that write output streams and restart files, for the tests of both."""

from dataclasses import replace
from importlib.util import find_spec
from inspect import signature

import numpy as np
import pytest

from earthsci_integrator import run
from earthsci_integrator.host.restart import files_in
from earthsci_integrator.schedule import (
    Output,
    OutputAxis,
    OutputSink,
    OutputVariable,
    Restart,
)
from recorded_runs import assert_same_checkpoints


def _missing():
    """Return what a run that writes files lacks, or None."""
    for name in ("msgpack", "zarr", "earthsciio"):
        if find_spec(name) is None:
            return name
    from earthsciio.backends.zarr_write import ZarrWriter

    groups = "group" in signature(ZarrWriter.write_open).parameters
    return None if groups else "a version of earthsciio that writes Zarr groups"


needs_writer = pytest.mark.skipif(
    _missing() is not None, reason=f"{_missing()} is not installed, which writes a run's files"
)

TIME_UNITS = "seconds since 2001-02-03T04:05:06Z"


def sink(problem, path, times, *names, group=""):
    """Return a stream of some states, by default all of them, with one axis per dimension.

    An axis has the name of the index set, if the state's dimensions have any."""
    states = {v.name: v for v in problem.layout.variables if not names or v.name in names}
    axes, variables = {}, {}
    for name, state in states.items():
        own = state.index_sets or [f"{name}_{number}" for number in range(len(state.shape))]
        for axis, length in zip(own, state.shape, strict=True):
            values = tuple(10.0 * i for i in range(length))
            axes[axis] = OutputAxis(node=axis, length=length, values=values, attrs={"units": "m"})
        variables[name] = OutputVariable(node=name, axes=tuple(own), units="K")
    return OutputSink(path=str(path), group=group, times=times, axes=axes, variables=variables)


def streamed(spec, *sinks, stream_only=False):
    """Return a run that also writes some streams."""
    output = Output(
        times=tuple(spec.output_times), stream_only=stream_only, time_units=TIME_UNITS, sinks=sinks
    )
    return replace(spec, config=replace(spec.config, output=output))


def restarting(spec, path, times, start_from=None, plan_sha256=None):
    """Return a run that also writes restart files."""
    restart = Restart(
        path=str(path), times=tuple(times), start_from=start_from, plan_sha256=plan_sha256
    )
    return replace(spec, config=replace(spec.config, restart=restart))


def read_stream(problem, stream):
    """Return the record times of a stream, and its states as rows in canonical order.

    EarthSciIO reads them. The states that the stream leaves out are left out.
    """
    import zarr
    from earthsciio.backends.zarr_stream import committed_records, read_output_manifest, read_record

    base = f"{stream.path}/{stream.group}".rstrip("/")
    count = len(committed_records(read_output_manifest(base)))
    rows = [
        np.concatenate(
            [
                np.asarray(read_record(base, variable.node, i)).ravel(order="F")
                for variable in stream.variables.values()
            ]
        )
        for i in range(count)
    ]
    times = np.asarray(zarr.open_array(f"{base}/time", mode="r")[:count])
    return times, np.array(rows)


def resumed_from_each_file(spec, directory, times):
    """Return a run with files at `times`, and those that go on from each file.

    Each of the latter must be the rest of the first, bit for bit: its states, checkpoints, tape
    and work, and the files that it writes again.
    """
    whole = run(restarting(spec, directory, times))
    assert whole.succeeded
    files = files_in(directory)
    contents = [file.read_bytes() for file in files]
    assert len(files) == len(times)
    rests = []
    for number, (file, time) in enumerate(zip(files, times, strict=True)):
        for later in files[number + 1 :]:
            later.unlink()
        rest = run(restarting(spec, directory, times, str(file)))
        assert rest.succeeded
        # At the end there is nothing left to do.
        assert rest.compilations == (0 if time == spec.tspan[1] else whole.compilations)
        assert [each.read_bytes() for each in files] == contents
        after = whole.times > time
        np.testing.assert_array_equal(rest.times[1:], whole.times[after])
        np.testing.assert_array_equal(rest.states[1:], whole.states[after])
        np.testing.assert_array_equal(rest.final_state, whole.final_state)
        for name in ("accepted", "rejected", "rhs_calls", "jacobians", "factorizations", "solves"):
            assert getattr(rest, name) == getattr(whole, name), name
        first = rest.checkpoints[0].macro_index
        assert rest.checkpoints[0].t == pytest.approx(time, rel=1e-14)
        assert_same_checkpoints(rest.checkpoints, whole.checkpoints[first:])
        # A tape has text for a NaN, and every bit of the other numbers.
        records = [r for r in whole.tape.records if int(r.path.split("/")[0]) >= first]
        assert repr(list(rest.tape.records)) == repr(records)
        left = [each for each in whole.recoveries if int(each.path.split("/")[0]) >= first]
        assert list(rest.recoveries) == left
        rests.append(rest)
    return whole, rests
