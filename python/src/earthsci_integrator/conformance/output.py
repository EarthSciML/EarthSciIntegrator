"""The check of suite `output`: what a run's Zarr streams hold and how they describe it.

`tests/conformance/output/expected.json` has the plan's `output`, and for each group the
values at time zero and their rates, which are constant.
"""

import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from ..output_checks import destination
from ..schedule import OutputSink

ATOL = 1e-12
"""The tolerance on a value, that of the Julia and Rust runtimes' tests. The values are at most
in the hundreds, and at most eight steps of a constant rate are added to them."""


def stream_errors(sinks: tuple[OutputSink, ...], plan: Path, expected: Path) -> list[str]:
    """Return how the plan's `output`, or the stores of its streams, differ from `expected`."""
    wanted = json.loads(expected.read_text(encoding="utf-8"))
    planned = json.loads(plan.read_text(encoding="utf-8"))["output"]
    for sink in planned["sinks"]:
        sink["path"] = f"/RUN_CONFIG_DIR/{Path(sink['path']).name}"
    errors = [] if planned == wanted["plan_output"] else ["the plan's output is another"]
    for sink in sinks:
        errors += _store_errors(sink, wanted["records"][sink.group], planned["time_units"])
    return errors


def _store_errors(
    sink: OutputSink, wanted: Mapping[str, list[float]], time_units: str
) -> Iterator[str]:
    import zarr
    from earthsciio.backends.zarr_stream import committed_records, read_output_manifest, read_record

    base = destination(sink)
    store: Any = zarr.open_group(base, mode="r")
    times = np.array([0.0, *sink.times])
    count = len(committed_records(read_output_manifest(str(base))))
    if count != times.size:
        yield f"{sink.group} has {count} records, not {times.size}"
        return

    def differs(what: str, found: Any, expected: Any) -> Iterator[str]:
        if found != expected:
            yield f"{sink.group}: {what} is {found}, not {expected}"

    yield from differs("time", store["time"][:].tolist(), times.tolist())
    yield from differs("the unit of time", store["time"].attrs["units"], time_units)
    for name, axis in sink.axes.items():
        yield from differs(name, store[axis.node][:].tolist(), list(axis.values or ()))
        attributes = {**axis.attrs, "model_axis": name}
        yield from differs(f"what describes {name}", dict(store[axis.node].attrs), attributes)
    for name, variable in sink.variables.items():
        array = store[variable.node]
        shape = [sink.axes[axis].length for axis in variable.axes]
        dimensions = ("time", *(sink.axes[axis].node for axis in variable.axes))
        attributes = {"model_variable": name}
        if variable.units is not None:
            attributes["units"] = variable.units
        yield from differs(f"the shape of {name}", array.shape, (count, *shape))
        yield from differs(f"the axes of {name}", array.metadata.dimension_names, dimensions)
        yield from differs(f"the type of {name}", array.dtype, np.dtype(np.float64))
        yield from differs(f"what describes {name}", dict(array.attrs), attributes)
        for i, t in enumerate(times.tolist()):
            values = np.asarray(read_record(str(base), variable.node, i)).ravel()
            error = np.max(
                np.abs(values - (np.array(wanted["base"]) + t * np.array(wanted["rate"])))
            )
            if not error <= ATOL:
                yield f"{sink.group}: {name} at t = {t} is off by {error}, more than {ATOL}"
