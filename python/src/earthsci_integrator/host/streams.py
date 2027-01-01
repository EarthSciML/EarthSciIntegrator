"""Output streams: the Zarr stores that a run writes as it advances (spec/plan.md §7.3).

A stream is a second destination of the samples the run takes at its output times. Its
fields leave the device at a stop, in one transfer that starts there and ends on the writer
thread. EarthSciIO's writer makes the arrays and the manifest, and this module decides what
they hold, claims the destination and reports what went wrong.
"""

import json
import os
import shutil
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore
from typing import Any

import jax
import numpy as np
from jax import lax

from ..errors import RunError
from ..output_checks import array_nodes, check_destinations, describe, destination
from ..problem import StateLayout
from ..schedule import Output, OutputSink

CLAIM = ".earthsci-integrator-writer"
"""The file that marks a destination as written by this integrator."""

_STAGING = ".earthsci-integrator-staging"
_MANIFEST = "output_manifest.json"

PENDING_STOPS = 2
"""The stops whose files may be unfinished while the device goes on. The next one waits, so
that a slow file system stops the run and not its memory."""

type Spans = tuple[tuple[int, int], ...]
"""The first position in the state, and the number of elements, of each variable."""


class BehindError(RunError):
    """A store holds fewer records than the restart file that a run resumes from counts."""


class Background:
    """A thread that does the work of one stop after another, for at most `PENDING_STOPS`."""

    def __init__(self) -> None:
        self._thread = ThreadPoolExecutor(1, thread_name_prefix="earthsci-integrator-writer")
        self._free = BoundedSemaphore(PENDING_STOPS)
        self._failure: BaseException | None = None

    def reserve(self) -> None:
        """Wait until another stop may be pending. Raises what an earlier one raised."""
        self._free.acquire()
        if self._failure is not None:
            self._free.release()
            raise self._failure

    def submit(self, work: Callable[[], None]) -> None:
        """Do the work of a stop that `reserve` made room for, unless earlier work failed."""

        def guarded() -> None:
            try:
                if self._failure is None:
                    work()
            except BaseException as error:
                self._failure = error
            finally:
                self._free.release()

        self._thread.submit(guarded)

    def finish(self) -> BaseException | None:
        """Wait for all the work, end the thread, and return what went wrong first."""
        self._thread.shutdown()
        return self._failure


@partial(jax.jit, static_argnums=1)
def read_fields(u: jax.Array, spans: Spans) -> tuple[jax.Array, ...]:
    """Return some variables of the state `u`.

    They are new arrays, so the next call may reuse the memory of the state.
    """
    return tuple(lax.dynamic_slice(u, (start,), (size,)) for start, size in spans)


class Stream:
    """One open stream: its store, and how many records it holds."""

    def __init__(self, sink: OutputSink, layout: StateLayout, time_units: str) -> None:
        self.sink = sink
        self.time_units = time_units
        self.records = 0
        states = {variable.name: variable for variable in layout.variables}
        self.spans: Spans = tuple(
            (states[name].offset, states[name].size) for name in sink.variables
        )
        self._shapes = [states[name].shape for name in sink.variables]
        self._writer: Any = None
        self._handle: Any = None

    def failure(self, time: float, error: object, committed: str = "") -> RunError:
        """Return the error of this stream at a record time (spec/plan.md §7.3)."""
        kind = BehindError if isinstance(error, BehindError) else RunError
        return kind(
            f"Zarr output {describe(self.sink)} at t={time}: {error}; "
            f"committed records [{committed}]"
        )

    def create(self) -> None:
        """Claim the destination and make an empty store there."""
        from earthsciio.backends.zarr_write import ZarrWriter

        path, group = destination(self.sink), self.sink.group
        path.mkdir(parents=True, exist_ok=True)
        schema = _schema(self.sink, self.time_units)
        # Claimed before the writer makes anything, and in one step, so of two runs one fails.
        with open(path / CLAIM, "x") as claim:
            json.dump(_nodes(schema), claim)
        try:
            self._writer = ZarrWriter()
            if group:
                self._handle = self._writer.write_open(self.sink.path, schema, group=group)
            else:
                self._create_at_root(path, schema)
        except BaseException:
            discard(self.sink)
            raise

    def _create_at_root(self, path: Path, schema: Any) -> None:
        """Make an empty store whose arrays are in the root group.

        EarthSciIO's writer empties the directory of a root group first, with the claim and
        any other group in it. So it writes to a directory of its own, whose nodes are moved.
        """
        with TemporaryDirectory(dir=path, prefix=_STAGING) as directory:
            staging = Path(directory)
            self._writer.write_close(self._writer.write_open(str(staging), schema))
            manifest = json.loads((staging / _MANIFEST).read_bytes())
            manifest["base_url"] = str(path)
            (staging / _MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            for node in sorted(staging.iterdir()):
                if node.name != "zarr.json" or not (path / node.name).exists():
                    node.rename(path / node.name)
        self._handle = self._writer.write_resume(str(path))

    def check_resume(self, time: float, records: int) -> None:
        """Check the committed prefix without truncating later records."""
        import zarr
        from earthsciio.backends.zarr_stream import committed_records, read_output_manifest

        path = destination(self.sink)
        if not (path / CLAIM).is_file():
            raise RunError(f"no output stream of this integrator at {path} to resume")
        if set(_claimed_nodes(path)) != set(_nodes(_schema(self.sink, self.time_units))):
            raise RunError(f"output arrays have changed at {path}")
        committed = committed_records(read_output_manifest(str(path)))
        times = zarr.open_array(str(path / "time"), mode="r")
        committed_times = np.asarray(times[: len(committed)])
        found = int(np.searchsorted(committed_times, time, side="right"))
        if found != records:
            kind = BehindError if found < records else RunError
            raise kind(
                f"the store holds {found} records up to the restart, and the run counts {records}"
            )

    def resume(self, time: float, records: int) -> None:
        """Drop records after a restart that every stream can resume."""
        from earthsciio.backends.zarr_write import ZarrWriter

        self._writer = ZarrWriter()
        self._handle = self._writer.write_resume(
            self.sink.path, at=time, group=self.sink.group or None
        )
        self.records = records

    def append(self, time: float, fields: Sequence[Any]) -> None:
        """Write one record, which is readable when this returns.

        The state is stored with a variable's first axis contiguous, and Zarr's arrays with
        the last.
        """
        arrays = {
            variable.node: np.asarray(field, dtype=np.float64).reshape(shape, order="F")
            for variable, field, shape in zip(
                self.sink.variables.values(), fields, self._shapes, strict=True
            )
        }
        self._writer.write_record(self._handle, time, arrays)
        self._writer.write_flush(self._handle)
        self.records += 1

    def close(self) -> None:
        """Write the manifest once more, and let go of the store."""
        self._writer.write_close(self._handle)


class Streams:
    """The open streams of a run."""

    def __init__(self, output: Output | None, layout: StateLayout) -> None:
        self.output = output
        units = output.time_units if output is not None else ""
        sinks = output.sinks if output is not None else ()
        self.all = tuple(Stream(sink, layout, units) for sink in sinks)

    def create(self, time: float, *, overwrite: bool) -> None:
        """Make the stores of a run that starts at `time`.

        `overwrite` first removes the streams this integrator wrote at the destinations. Any
        other node that a stream would write is refused before a store is made, and a store
        that cannot be made takes those before it away again.
        """
        sinks = [stream.sink for stream in self.all]
        check_destinations(sinks)
        made = []
        stream: Stream
        try:
            if overwrite:
                for stream in self.all:
                    discard(stream.sink)
            for stream in self.all:
                _check_destination(stream.sink)
            for stream in self.all:
                stream.create()
                made.append(stream)
        except Exception as error:
            for other in made:
                discard(other.sink)
            raise stream.failure(time, error) from error

    def resume(self, time: float, records: Sequence[int]) -> None:
        """Open the stores at `time`, where each has a number of records."""
        check_destinations([stream.sink for stream in self.all])
        for action in (Stream.check_resume, Stream.resume):
            for stream, count in zip(self.all, records, strict=True):
                try:
                    action(stream, time, count)
                except Exception as error:
                    raise stream.failure(time, error) from error

    def append(self, number: int, time: float, fields: Sequence[Any]) -> None:
        """Write one record of stream `number`."""
        stream = self.all[number]
        try:
            stream.append(time, fields)
        except Exception as error:
            raise stream.failure(time, error, self.committed()) from error

    def committed(self) -> str:
        """Return the number of records of every stream, for an error."""
        return ", ".join(f"{describe(stream.sink)}: {stream.records}" for stream in self.all)

    def sync(self, time: float) -> None:
        """Make the files of every stream survive a crash of the machine."""
        for stream in self.all:
            try:
                sync_tree(destination(stream.sink))
                # The entries of the directories above, up to that of the store.
                above = Path(stream.sink.path).parent
                for parent in destination(stream.sink).parents:
                    sync(parent)
                    if parent == above:
                        break
                    if (parent / "zarr.json").exists():
                        sync(parent / "zarr.json")
            except OSError as error:
                raise stream.failure(time, error, self.committed()) from error

    def close(self, time: float) -> None:
        """Close every store."""
        committed = self.committed()
        for stream in self.all:
            try:
                stream.close()
            except Exception as error:
                raise stream.failure(time, error, committed) from error


def _nodes(schema: Any) -> list[str]:
    """Only written coordinates and variables, excluding dimensions without arrays."""
    return [name for name, _ in (*schema.coords, *schema.vars)]


def _claimed_nodes(path: Path) -> list[str]:
    """A claim can only name direct children of its directory."""
    claim = path / CLAIM
    if claim.is_symlink():
        raise RunError(f"invalid output claim at {path}")
    names = json.loads(claim.read_bytes())
    if (
        not isinstance(names, list)
        or "time" not in names
        or not all(
            isinstance(name, str) and name and Path(name).name == name and not name.startswith(".")
            for name in names
        )
    ):
        raise RunError(f"invalid output claim at {path}")
    return names


def discard(sink: OutputSink) -> None:
    """Remove the stream that this integrator wrote at a destination, if there is one.

    The `zarr.json` of its group stays, and so does every node that is not the stream's.
    """
    path = destination(sink)
    claim = path / CLAIM
    if not claim.is_file():
        return
    for name in _claimed_nodes(path):
        node = path / name
        if node.is_dir() and not node.is_symlink():
            shutil.rmtree(node)
        else:
            node.unlink(missing_ok=True)
    (path / _MANIFEST).unlink(missing_ok=True)
    claim.unlink()


def _check_destination(sink: OutputSink) -> None:
    """Raise an exception if a new stream cannot be written at its destination."""
    path = destination(sink)
    for parent in (path, *path.parents):
        meta = parent / "zarr.json"
        if meta.exists():
            node = json.loads(meta.read_bytes())
            if not (
                isinstance(node, dict)
                and node.get("node_type") == "group"
                and node.get("zarr_format") == 3
            ):
                raise RunError(f"{meta} is not a Zarr v3 group")
        if parent == Path(sink.path):
            break
    for name in (*array_nodes(sink), _MANIFEST, CLAIM):
        if os.path.lexists(path / name):
            raise RunError(f"existing output stream or node {name!r}")


def _schema(sink: OutputSink, time_units: str) -> Any:
    """Return the store's schema: one record to a shard, and space in chunks of at most 64."""
    from earthsciio.backends.zarr_write import OutputSchema, OutputVar

    dims = [("time", 0), *((axis.node, axis.length) for axis in sink.axes.values())]
    chunks = {name: min(max(length, 1), 64) for name, length in dims}
    coords: list[tuple[str, tuple[Any, dict[str, Any]]]] = [("time", ([], {"units": time_units}))]
    for name, axis in sink.axes.items():
        if axis.values is not None:
            values = np.asarray(axis.values, dtype=np.float64)
            coords.append((axis.node, (values, {**axis.attrs, "model_axis": name})))
    variables = []
    for name, variable in sink.variables.items():
        attrs = {"model_variable": name}
        if variable.units is not None:
            attrs["units"] = variable.units
        axes = ["time", *(sink.axes[axis].node for axis in variable.axes)]
        variables.append((variable.node, OutputVar(axes, np.float64, attrs)))
    return OutputSchema(
        dims=dims,
        time_dim="time",
        vars=variables,
        chunk_shape=chunks,
        shard_shape=chunks,
        coords=coords,
    )


def sync(path: Path) -> None:
    """Write a file, or the entries of a directory, to the disk."""
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def sync_tree(path: Path) -> None:
    """Write every file and directory at and below `path` to the disk."""

    def fail(error: OSError) -> None:
        raise error

    for directory, _, names in os.walk(path, onerror=fail):
        for name in names:
            sync(Path(directory, name))
        sync(Path(directory))
