"""Restart files: a checkpoint on disk, with what identifies its run (spec/tape.md §6).

A file is one MessagePack map. Every number in it is exact, so a run resumed from it goes on
from the bits the first one had.
"""

import hashlib
import os
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import ConfigError, RunError
from ..kernels.location import LocationCounts
from ..output_checks import describe
from ..program.context import BuildContext
from ..schedule import OutputSink, SplitExplicitNode, StepOptions, walk
from ..version import SPEC_VERSION
from .results import Checkpoint, LeafCheckpoint, SolveCounts
from .streams import sync

FORMAT = "earthsci-integrator-restart"
VERSION = 1
PRODUCER = "python"
_NO_SOLVES = SolveCounts()
_NO_LOCATIONS = LocationCounts()
_OF_NODES = ("solves", "locations")
"""The fields of `Counts` that have fields of their own."""
_NAME = re.compile(r"restart_([0-9]+)\.msgpack")


@dataclass(frozen=True, kw_only=True)
class Counts:
    """The work of a run up to a macro-step boundary, as in `ForwardRun`."""

    accepted: int = 0
    rejected: int = 0
    rhs_calls: int = 0
    jacobians: int = 0
    factorizations: int = 0
    solves: SolveCounts = _NO_SOLVES
    locations: LocationCounts = _NO_LOCATIONS

    @classmethod
    def from_carry(cls, counts: Any) -> "Counts":
        """The cumulative work counted by the device, transferred to the host."""
        return cls(
            accepted=int(np.sum(counts.accepted)),
            rejected=int(np.sum(counts.rejected)),
            rhs_calls=int(np.sum(counts.work.rhs)),
            jacobians=int(np.sum(counts.work.jacobians)),
            factorizations=int(np.sum(counts.work.factorizations)),
            solves=SolveCounts(*(int(np.sum(count)) for count in counts.solves)),
            locations=LocationCounts(*map(int, counts.locations)),
        )

    def __add__(self, other: "Counts") -> "Counts":
        own = {n: getattr(self, n) + getattr(other, n) for n in vars(self) if n not in _OF_NODES}
        return Counts(
            **own,
            solves=SolveCounts(*map(sum, zip(self.solves, other.solves, strict=True))),
            locations=LocationCounts(*map(sum, zip(self.locations, other.locations, strict=True))),
        )


@dataclass(frozen=True, kw_only=True, eq=False)
class RestartPoint:
    """Where a run resumes: a checkpoint, the work before it and the records of the streams."""

    checkpoint: Checkpoint
    counts: Counts
    records: tuple[tuple[str, str, int], ...]
    """The path, group and number of records of each output stream."""


def run_identity(
    context: BuildContext,
    tspan: tuple[float, float],
    u0: np.ndarray,
    p: np.ndarray,
    device: str,
    rounding: str,
) -> dict[str, Any]:
    """Return the fields that a file and the run that resumes from it must share."""
    config = context.config
    assert config.restart is not None
    algs = [
        [node.id, node.alg]
        for node in walk(config.schedule)
        if isinstance(node, StepOptions | SplitExplicitNode)
    ]
    start = hashlib.sha256()
    for vector in (u0, p):
        start.update(struct.pack("<Q", vector.size))
        start.update(vector.view(f"u{vector.itemsize}").astype("<u8").tobytes())
    return {
        "esm_integrator": SPEC_VERSION,
        "element_type": f"f{8 * u0.itemsize}",
        "tspan": list(tspan),
        "macro_dt": config.step.dt if config.step.dt is not None else float("nan"),
        "algs": algs,
        "plan_sha256": config.restart.plan_sha256,
        "start_sha256": start.hexdigest(),
        "compiler": "jax",
        "device_kind": device,
        "rounding": rounding,
    }


_MISMATCHES = {
    "esm_integrator": "written under another version of the specification",
    "element_type": "its state has another element type",
    "tspan": "written for another interval",
    "macro_dt": "written with another macro step",
    "algs": "written by another schedule (leaves or methods)",
    "plan_sha256": "restart_run_mismatch: written under another plan",
    "compiler": "restart_run_mismatch: written with another compiler",
    "device_kind": "restart_run_mismatch: written on another kind of device",
    "rounding": "restart_run_mismatch: written with another rounding",
    "start_sha256": "restart_run_mismatch: written by a run with another initial state or "
    "parameters",
}


def file_name(macro_step: int) -> str:
    """Return the name of the file for the boundary at which macro step `macro_step` starts."""
    return f"restart_{macro_step:010d}.msgpack"


def files_in(directory: Path) -> list[Path]:
    """Return the restart files of a directory, from the first macro step to the last."""
    if not directory.exists():
        return []
    try:
        found = [(_NAME.fullmatch(path.name), path) for path in directory.iterdir()]
    except OSError as error:
        raise RunError(f"restart directory {directory}: {error}") from error
    return [path for _, path in sorted((int(name[1]), path) for name, path in found if name)]


def write_file(
    directory: Path,
    identity: Mapping[str, Any],
    times: Sequence[float],
    context: BuildContext,
    point: RestartPoint,
) -> Path:
    """Write a restart file, which has its name only once it is complete and on the disk."""
    import msgpack

    path = directory / file_name(point.checkpoint.macro_index)
    counts = {
        name: count._asdict() if name in _OF_NODES else count
        for name, count in vars(point.counts).items()
    }
    content = {
        "format": FORMAT,
        "version": VERSION,
        "producer": PRODUCER,
        **identity,
        "times": list(times),
        "checkpoint": _checkpoint_map(point.checkpoint, context),
        **counts,
        "sinks": [
            {"path": store, "group": group, "records": records}
            for store, group, records in point.records
        ],
    }
    unfinished = directory / f".{path.name}.tmp"
    try:
        with open(unfinished, "wb") as file:
            # The last entry checks the exact bytes of all preceding entries.
            header = msgpack.Packer().pack_map_header(len(content) + 1)
            digest = hashlib.sha256(header)
            file.write(header)
            for part in _entries(content):
                digest.update(part)
                file.write(part)
            file.write(msgpack.packb("sha256"))
            file.write(msgpack.packb(digest.digest()))
            file.flush()
            os.fsync(file.fileno())
        unfinished.rename(path)
        sync(directory)
    except OSError as error:
        raise RunError(f"writing the restart file {path}: {error}") from error
    return path


def read_file(
    path: Path,
    identity: Mapping[str, Any],
    times: Sequence[float],
    context: BuildContext,
    start: Checkpoint,
    stops: np.ndarray,
) -> RestartPoint:
    """Read a restart file of the run with this identity and these restart times, whose start
    is `start`.

    Raises `ConfigError` for a file that is damaged, or that another run or another
    implementation wrote.
    """
    import msgpack

    def refused(what: str) -> ConfigError:
        return ConfigError(f"restart file {path}: {what}")

    try:
        data = path.read_bytes()
        content = msgpack.unpackb(data)
    except (OSError, ValueError, msgpack.UnpackException) as error:
        raise refused(str(error) or type(error).__name__) from error
    if not isinstance(content, dict) or (content.get("format"), content.get("version")) != (
        FORMAT,
        VERSION,
    ):
        raise refused(f"it is not of format {FORMAT}, version {VERSION}")
    if content.get("producer") != PRODUCER:
        raise refused(
            "restart_run_mismatch: written by another implementation, "
            f"{content.get('producer', 'which it does not name')}; a restart file is read by the "
            "one that wrote it"
        )
    for name, what in _MISMATCHES.items():
        theirs, ours = content.get(name), identity[name]
        # Compared as text, because `macro_dt` can be a NaN. It has every bit of the others.
        if repr(theirs) != repr(ours):
            raise refused(f"{what} ({name} {theirs!r}, this run's {ours!r})")
    packer = msgpack.Packer()
    trailer = packer.pack("sha256") + packer.pack(content.get("sha256"))
    prefix = memoryview(data)[: -len(trailer)]
    if not data.endswith(trailer) or hashlib.sha256(prefix).digest() != content.get("sha256"):
        raise refused("it is damaged: checksum mismatch")
    try:
        checkpoint = _checkpoint_from(content["checkpoint"], context, start)
        theirs, ours = (
            [t for t in each if t <= checkpoint.t] for each in (content["times"], times)
        )
        # A file without them is of a run that could not locate anything.
        locations = content.get("locations", _NO_LOCATIONS._asdict())
        counts = Counts(
            **{name: int(content[name]) for name in vars(Counts()) if name not in _OF_NODES},
            solves=SolveCounts(**{k: int(content["solves"][k]) for k in SolveCounts._fields}),
            locations=LocationCounts(**{k: int(locations[k]) for k in LocationCounts._fields}),
        )
        records = tuple((s["path"], s["group"], int(s["records"])) for s in content["sinks"])
    except (KeyError, TypeError, ValueError) as error:
        raise refused(f"it is damaged: {error!r}") from error
    if context.has_limited_steps and theirs != ours:
        raise refused("written with other restart times, which are tstops under step.limits")
    end = np.searchsorted(stops, checkpoint.t, side="right")
    if content.get("stops_sha256") != hashlib.sha256(stops[:end]).hexdigest():
        raise refused("restart_run_mismatch: written with other integration stops")
    return RestartPoint(checkpoint=checkpoint, counts=counts, records=records)


def recorded_counts(
    point: RestartPoint, sinks: Sequence[OutputSink], expected: Sequence[int]
) -> None:
    """Raise `RunError` unless a file has the number of records the run has of each stream."""
    recorded = {(path, group): records for path, group, records in point.records}
    for sink, count in zip(sinks, expected, strict=True):
        found = recorded.get((sink.path, sink.group))
        if found != count:
            raise RunError(
                f"Zarr output {describe(sink)} at t={point.checkpoint.t}: the restart file "
                f"counts {found} records of this stream, and the run {count}"
            )


def _checkpoint_map(checkpoint: Checkpoint, context: BuildContext) -> dict[str, Any]:
    return {
        "macro_index": checkpoint.macro_index,
        "t": checkpoint.t,
        "u": checkpoint.u,
        "leaves": [
            {
                "node": node,
                # A number, or one for each group.
                "proposal": None if np.ndim(leaf.dt) == 0 and np.isnan(leaf.dt) else leaf.dt,
                "eold": leaf.eold,
                "pid_history": leaf.pid_history,
                "accepted_any": leaf.accepted_any,
                "reject_last": leaf.reject_last,
                "reject_more": leaf.reject_more,
            }
            for node, leaf in zip(context.adaptive_numbers, checkpoint.leaves, strict=True)
        ],
        "p": checkpoint.p,
        "every": dict(sorted(zip(context.every_numbers, checkpoint.fired.tolist(), strict=True))),
        "held": list(checkpoint.held),
        "warm": list(checkpoint.warm),
        "integrals": checkpoint.integrals,
    }


def _checkpoint_from(raw: Any, context: BuildContext, start: Checkpoint) -> Checkpoint:
    """Return a file's checkpoint, whose arrays have the shapes of those of the run's start."""

    def array(values: Any, like: np.ndarray) -> np.ndarray:
        return np.array(values, dtype=like.dtype).reshape(like.shape)

    def arrays(values: Any, like: Sequence[np.ndarray]) -> tuple[np.ndarray, ...]:
        return tuple(array(*pair) for pair in zip(values, like, strict=True))

    def leaf(raw: Any, like: LeafCheckpoint) -> LeafCheckpoint:
        kept = {name: raw[name] for name in vars(like) if name != "dt"}
        if isinstance(like.dt, np.ndarray):
            own = {name: array(value, getattr(like, name)) for name, value in kept.items()}
            return LeafCheckpoint(dt=array(raw["proposal"], like.dt), **own)
        kept["pid_history"] = tuple(kept["pid_history"])
        return LeafCheckpoint(
            dt=float("nan") if raw["proposal"] is None else raw["proposal"], **kept
        )

    if [leaf["node"] for leaf in raw["leaves"]] != list(context.adaptive_numbers):
        raise ValueError("the leaves of its checkpoint are not the run's")
    return Checkpoint(
        macro_index=int(raw["macro_index"]),
        t=float(raw["t"]),
        u=array(raw["u"], start.u),
        p=array(raw["p"], start.p),
        leaves=tuple(map(leaf, raw["leaves"], start.leaves)),
        held=arrays(raw["held"], start.held),
        fired=array([raw["every"][node] for node in context.every_numbers], start.fired),
        warm=arrays(raw["warm"], start.warm),
        integrals=array(raw["integrals"], start.integrals),
    )


def _entries(content: Mapping[str, Any]) -> Any:
    import msgpack

    for name, item in content.items():
        yield msgpack.packb(name)
        yield from _packed(item)


def _packed(value: Any) -> Any:
    """Yield the MessagePack bytes of a value, with an array's numbers in its element type."""
    import msgpack

    packer = msgpack.Packer()
    if isinstance(value, dict):
        yield packer.pack_map_header(len(value))
        yield from _entries(value)
    elif isinstance(value, np.ndarray) and value.dtype.kind == "f":
        # As the packer would write each number: a type byte, then the big-endian bits.
        yield packer.pack_array_header(value.size)
        size = value.itemsize
        rows = np.empty(value.size, [("type", "u1"), ("bits", f">f{size}")])
        rows["type"] = {4: 0xCA, 8: 0xCB}[size]
        rows["bits"] = value.ravel()
        yield rows.tobytes()
    elif isinstance(value, list | tuple | np.ndarray):
        items = value.ravel().tolist() if isinstance(value, np.ndarray) else value
        yield packer.pack_array_header(len(items))
        for item in items:
            yield from _packed(item)
    else:
        yield packer.pack(value)
