"""What the output streams and the restart files of a run must satisfy (spec/plan.md §7.3).

A planner resolves both, and every runtime checks them again when it builds the run. Nothing
here opens or changes a file.
"""

import os
import re
import string
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .errors import ConfigError
from .schedule import Output, OutputSink, Restart, RunConfig
from .time_arithmetic import landing_tolerance

if TYPE_CHECKING:
    from .problem import StateLayout

_RESERVED = frozenset({"time", "zarr.json", "output_manifest.json", "blobs", "tmp", "locks"})
_KEPT_IN_NODE_NAMES = (string.ascii_letters + string.digits + "-_.").encode()
_GROUP_PART = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]*")


def node_name(name: str) -> str:
    """Return the name of the Zarr node of a variable or an axis."""
    node = "".join(
        chr(byte) if byte in _KEPT_IN_NODE_NAMES else f"%{byte:02X}" for byte in name.encode()
    )
    if node in _RESERVED or node.startswith((".", "__")):
        node = f"%{ord(node[0]):02X}{node[1:]}"
    return node


def is_group_name(group: str) -> bool:
    """Whether `group` is empty, for the root of a store, or a relative path of a Zarr group."""
    return not group or all(
        _GROUP_PART.fullmatch(part) and not part.startswith("__") and part not in _RESERVED
        for part in group.split("/")
    )


def destination(sink: OutputSink) -> Path:
    """Return the directory of a stream's arrays and manifest."""
    return Path(sink.path, sink.group)


def array_nodes(sink: OutputSink) -> tuple[str, ...]:
    """Return the names of the arrays that a stream writes, or would without coordinates."""
    axes = (axis.node for axis in sink.axes.values())
    return ("time", *axes, *(variable.node for variable in sink.variables.values()))


def describe(sink: OutputSink) -> str:
    """Return how an error names a stream."""
    return f"{sink.path} group {sink.group!r}"


def check_destinations(sinks: Sequence[OutputSink]) -> None:
    """Raise `ConfigError` if two streams have one destination, or one is in another's array.

    Symbolic links in the parts of a path that exist are resolved.
    """
    paths = [Path(os.path.realpath(destination(sink))) for sink in sinks]
    for i, (sink, path) in enumerate(zip(sinks, paths, strict=True)):
        for other in paths[:i] + paths[i + 1 :]:
            if other == path:
                raise ConfigError(f"plan output: duplicate stream at {path}")
            if other.is_relative_to(path):
                first = other.relative_to(path).parts[0]
                if first in array_nodes(sink) or first in _RESERVED:
                    raise ConfigError(f"plan output: stream {other} overlaps a node in {path}")


def check_output(output: Output, layout: "StateLayout", tspan: tuple[float, float]) -> None:
    """Raise `ConfigError` unless the streams fit the states and the interval of a run."""

    def require(holds: bool, what: str) -> None:
        if not holds:
            raise ConfigError(f"plan output: {what}")

    require(_ascending_in(output.times, tspan), "the times must increase inside the run interval")
    states = {variable.name: variable for variable in layout.variables}
    for sink in output.sinks:
        where = f"the stream {describe(sink)}"
        require(os.path.isabs(sink.path) and "\0" not in sink.path, f"{where} has no absolute path")
        require(is_group_name(sink.group), f"{where} has an invalid group")
        require(
            _ascending_in(sink.times, tspan), f"{where}: the times must increase inside the run"
        )
        require(
            not any(b - a <= landing_tolerance(np, a, b) for a, b in pairwise(sink.times)),
            f"{where}: successive times fall within the same landing tolerance",
        )
        require(bool(sink.variables), f"{where} has no variables")
        for name, axis in sink.axes.items():
            fits = axis.node == node_name(name) and axis.length > 0
            fits = fits and (axis.values is None or len(axis.values) == axis.length)
            require(fits, f"{where}: invalid coordinate axis {name!r}")
        for name, variable in sink.variables.items():
            state = states.get(name)
            require(state is not None, f"{where}: {name!r} is not a state")
            assert state is not None
            fits = variable.node == node_name(name) and set(variable.axes) <= set(sink.axes)
            fits = fits and state.shape == tuple(sink.axes[a].length for a in variable.axes)
            fits = fits and state.index_sets in ((), variable.axes)
            require(fits, f"{where}: invalid layout of {name!r}")
        nodes = array_nodes(sink)
        require(len(set(nodes)) == len(nodes), f"{where}: two arrays have the same name")
    check_destinations(output.sinks)


def check_restart(restart: Restart, config: RunConfig, tspan: tuple[float, float]) -> None:
    """Raise `ConfigError` unless a run can write and read these restart files."""
    if config.adjoint is not None:
        raise ConfigError(
            "run_config_invalid: restart resumes a forward run; an adjoint run keeps its own "
            "checkpoints"
        )
    if not os.path.isabs(restart.path):
        raise ConfigError(f"plan restart: {restart.path!r} is not an absolute path")
    if not restart.times or not _ascending_in(restart.times, tspan):
        raise ConfigError("plan restart: the times must increase inside the run interval")
    start = restart.start_from
    if start is not None and start != "latest" and not os.path.isabs(start):
        raise ConfigError(f"plan restart: from {start!r} is neither 'latest' nor an absolute path")


def _ascending_in(times: Sequence[float], tspan: tuple[float, float]) -> bool:
    t0, tf = tspan
    return all(t0 < t <= tf for t in times) and all(a < b for a, b in pairwise(times))
