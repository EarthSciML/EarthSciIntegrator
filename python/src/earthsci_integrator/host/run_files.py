"""The files that a run writes at its stops: its output streams and its restart files.

At a stop the run loop hands over the carry. The fields that are due start their way to the
host there, and the loop goes on to the next segment while the writer thread waits for them
and writes. No restart file is written before the records it counts are on the disk.
"""

import hashlib
import warnings
from collections import defaultdict
from collections.abc import Callable
from functools import partial
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import jax
import jax.numpy as jnp
import numpy as np

from ..clock import RunClock
from ..errors import ConfigError, RunError
from ..problem import RunSpec
from ..program.carry import Boundary, Carry
from ..program.context import BuildContext
from .checkpoints import Checkpoints
from .restart import (
    Counts,
    RestartPoint,
    files_in,
    read_file,
    recorded_counts,
    run_identity,
    write_file,
)
from .results import Checkpoint
from .streams import Background, BehindError, Streams, read_fields

type CountWork = Callable[[int, int], Counts]
"""The work counted by the host over a range of macro steps."""


class RunFiles:
    """The files of one run, as a context that is open while the run goes on.

    A run that writes none has one too, which does nothing.

    Entering it decides where the run starts: at its first state, or at the restart file that
    `restart.from` asks for. Leaving it waits for the writer thread and closes the streams.
    """

    def __init__(
        self,
        spec: RunSpec,
        context: BuildContext,
        clock: RunClock,
        start: Checkpoint,
        count: CountWork,
    ) -> None:
        self._context, self._clock, self._count = context, clock, count
        self._restart = spec.config.restart
        self._streams = Streams(spec.config.output, spec.problem.layout)
        self._writer: Background | None = None
        self._identity: dict[str, Any] = {}
        if self._restart is not None:
            # A sample at an existing boundary adds no integration stop.
            self._stops = np.union1d(clock.stops, clock.macro.bounds[1:]).astype("<f8", copy=False)
            self._digest = hashlib.sha256()
            self._hashed = 0
            device = context.options.device or jax.devices()[0]
            self._identity = run_identity(
                context, spec.tspan, start.u, start.p, device.platform, spec.options.rounding
            )
        self.start = start
        """The checkpoint from which the run goes on."""
        self._host_work = Counts()
        self.before = Counts()
        """The work that the run did before it."""
        self._reached = start.t
        self._restart_times = frozenset(clock.restart_times.tolist())
        self._due: dict[float, list[tuple[int, float]]] = defaultdict(list)
        # Every record is due at the end of a macro step or of a part of one.
        for number, outputs in enumerate(clock.stream_outputs):
            for time in clock.accepted_times[outputs].tolist():
                self._due[time].append((number, time))

    def __enter__(self) -> Self:
        t0 = self.start.t
        source = self._source()
        if isinstance(source, RestartPoint):
            self.start, self.before = source.checkpoint, source.counts
        else:
            self._streams.create(t0, overwrite=source)
            for number, stream in enumerate(self._streams.all):
                self._streams.append(number, t0, [self.start.u[a : a + n] for a, n in stream.spans])
        self._counted = self.start.macro_index
        if self._streams.all or self._restart is not None:
            self._writer = Background()
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        if self._writer is None:
            return
        failure = self._writer.finish()
        # What was raised already is not raised again, and no manifest is written after it.
        if failure is not None and error is None:
            raise failure
        if failure is None:
            try:
                self._streams.close(self._reached)
            except RunError:
                if error is None:
                    raise

    def at_stop(self, t: float, carry: Carry, *, completed: bool) -> None:
        """Start to write what is due at the stop `t`, which `carry` has reached.

        The stop can be inside a macro step, which is not `completed` then. A record is written
        there all the same, and stays if the macro step fails (spec/device.md §8.2). A restart
        file is not.

        Waits first if the files of `streams.PENDING_STOPS` stops are unfinished. Raises
        `RunError` if an earlier write failed.
        """
        due = self._due.get(t, ())
        restart = completed and self._restart is not None and t in self._restart_times
        if self._writer is None or not (due or restart):
            return
        self._writer.reserve()
        self._reached = t
        records = [
            (number, time, _to_host(read_fields(carry.u, self._streams.all[number].spans)))
            for number, time in due
        ]
        point = None
        if restart:
            # Copied, because the next call reuses the memory of the carry.
            state = Boundary.of(carry), carry.counts
            point = _to_host(jax.tree.map(lambda x: jnp.array(x, copy=True), state))
        self._writer.submit(partial(self._write, t, records, point))

    def _write(self, t: float, records: list[Any], point: Any) -> None:
        for number, time, fields in records:
            self._streams.append(number, time, fields)
        if point is None:
            return
        assert self._restart is not None
        boundary, counts = jax.tree.map(np.asarray, point)
        checkpoint = Checkpoints([jax.tree.map(lambda x: x[None], boundary)])[0]
        # Device counters are cumulative. Count only new invocations on the host.
        self._host_work += self._count(self._counted, checkpoint.macro_index)
        self._counted = checkpoint.macro_index
        # Hash only the new stops, since later ones may change on resume.
        end = int(np.searchsorted(self._stops, t, side="right"))
        self._digest.update(self._stops[self._hashed : end])
        self._hashed = end
        self._streams.sync(t)
        write_file(
            Path(self._restart.path),
            {**self._identity, "stops_sha256": self._digest.hexdigest()},
            self._restart.times,
            self._context,
            RestartPoint(
                checkpoint=checkpoint,
                counts=self.before + self._host_work + Counts.from_carry(counts),
                records=tuple((s.sink.path, s.sink.group, s.records) for s in self._streams.all),
            ),
        )

    def _source(self) -> RestartPoint | bool:
        """Return the restart file to go on from, with its streams open, or else whether the
        run may remove the streams of one like it that was stopped before its first file."""
        restart = self._restart
        if restart is None:
            return False
        directory = Path(restart.path)
        if restart.start_from is None:
            if files_in(directory):
                raise ConfigError(
                    f"the restart directory {directory} already holds restart files; resume with "
                    "restart.from or start in an empty directory"
                )
            _make(directory)
            return False
        latest = restart.start_from == "latest"
        files = files_in(directory) if latest else [Path(restart.start_from)]
        _make(directory)
        while files:
            path = files.pop()
            point = read_file(
                path, self._identity, restart.times, self._context, self.start, self._stops
            )
            self._check_boundary(path, point.checkpoint)
            try:
                self._resume(point)
            except BehindError as error:
                if not files:
                    raise
                warnings.warn(
                    f"not resuming from the restart file {path}: {error}; trying {files[-1]}",
                    RuntimeWarning,
                    stacklevel=5,
                )
            else:
                return point
        return True

    def _check_boundary(self, path: Path, checkpoint: Checkpoint) -> None:
        """Raise `ConfigError` unless a file's checkpoint is at a boundary of this run."""
        bounds, step = self._clock.macro.bounds, checkpoint.macro_index
        if self._context.has_limited_steps:
            known = checkpoint.t in self._restart_times
        else:
            known = 0 <= step < bounds.size and bounds[step] == checkpoint.t
        if not known:
            raise ConfigError(
                f"restart file {path}: t = {checkpoint.t} is not the boundary of macro step "
                f"{step} of this run"
            )

    def _resume(self, point: RestartPoint) -> None:
        """Open the streams at the records that the run had written up to a restart file."""
        t = point.checkpoint.t
        expected = [
            1 + int(np.count_nonzero(self._clock.accepted_times[outputs] <= t))
            for outputs in self._clock.stream_outputs
        ]
        recorded_counts(point, [stream.sink for stream in self._streams.all], expected)
        self._streams.resume(t, expected)


def _to_host[T](values: T) -> T:
    """Start the transfer of some arrays to the host, and return them."""
    for value in jax.tree.leaves(values):
        value.copy_to_host_async()
    return values


def _make(directory: Path) -> None:
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise RunError(f"restart directory {directory}: {error}") from error
