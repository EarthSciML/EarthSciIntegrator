"""Runs that write output streams and restart files, for the tests of both."""

from dataclasses import replace
from importlib.util import find_spec
from inspect import signature

import numpy as np
import pytest

from earthsci_integrator.schedule import (
    Output,
    OutputAxis,
    OutputSink,
    OutputVariable,
    Restart,
)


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
    """Return a stream of some states, by default all of them, with one axis per dimension."""
    states = {v.name: v for v in problem.layout.variables if not names or v.name in names}
    axes, variables = {}, {}
    for name, state in states.items():
        own = [f"{name}_{number}" for number in range(len(state.shape))]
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
