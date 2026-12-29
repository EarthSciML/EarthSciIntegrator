"""The data of a run on its device: which values a call needs, their reading and uploading."""

import math
from concurrent.futures import Future, ThreadPoolExecutor
from typing import NamedTuple

import jax
import numpy as np

from ..clock import boundary_of
from ..problem import RunSpec
from ..program.forcing import ForcingEpochs
from ..schedule import SplitExplicitNode, StepOptions, walk
from ..tableau import tableau


def _endpoint_buffers(spec: RunSpec) -> set[int]:
    """Buffers that stages, stage maps or switching monitors can read at the end of a step.

    Solves, frozen terms and limits read at the start. As in clock._changes_of, an
    operator without a buffer declaration can read every buffer.
    """
    problem = spec.problem
    readers: list[object] = []
    for node in walk(spec.config.schedule):
        if isinstance(node, StepOptions):
            if node.locates_surfaces:
                decides = False
                for name in node.operators:
                    surfaces = getattr(problem.operators[name], "surfaces", None)
                    if surfaces is not None:
                        if surfaces.buffers is None:
                            return set(range(len(problem.forcing)))
                        readers.append(surfaces)
                        decides |= not surfaces.state_free.all()
                if decides:
                    # Choosing the outgoing side evaluates the whole leaf at the crossing.
                    readers.extend(problem.operators[name] for name in node.operators)
                    continue
            table = tableau(node.alg)
            if table.form == "rosenbrock23" and not node.is_adaptive:
                continue
            if table.family in ("sdirk", "theta", "imex") and (
                node.implicit_solve == "linearized" or node.theta == 0
            ):
                continue
            estimates_end = node.is_adaptive and table.first_same_as_last
            if table.c and max(table.c) < 1 and not estimates_end:
                continue
            names = node.operators if node.imex is None else node.imex.implicit
            readers.extend(problem.operators[name] for name in names)
        elif isinstance(node, SplitExplicitNode):
            readers.extend(problem.maps[name] for name in node.stage_map)
            readers.extend(problem.operators[entry.operator] for entry in node.implicit_after)
            if node.carry or (
                node.fast_alg.vertical == "implicit"
                and (node.fast_alg.implicit_solve == "converged" or node.implicit_after)
            ):
                readers.extend(problem.operators[name] for name in node.fast)
            if node.average:
                readers.extend(problem.operators[name] for name in node.scalar + node.scalar_last)
    all_buffers = range(len(problem.forcing))
    return {i for reader in readers for i in getattr(reader, "buffers", all_buffers)}


class _Value(NamedTuple):
    """One value of one of the problem's buffers, by their numbers."""

    buffer: int
    number: int


class DeviceForcing:
    """The values of the epoch that the next call lies in, and of the epoch after it.

    Only the values of these two are on the device, and data that does not change is uploaded
    once. A thread reads what the next call will need while a call runs. The caller's thread
    uploads it between two calls.
    """

    def __init__(self, spec: RunSpec, bounds: np.ndarray) -> None:
        """Prepare the data of a run.

        `bounds` are the start of the run and the ends of its macro steps, or of parts of them.
        For a run whose macro steps limits choose they are its stops. Every change of the data
        is at one of them.
        """
        self._buffers = spec.problem.forcing
        self._device = spec.options.device
        self._epochs = epochs = spec.epochs
        self.rows = np.append(0, boundary_of(epochs.starts[1:], bounds))
        """int64: the position in `bounds` of the start of each epoch."""
        self._starts = bounds[self.rows]
        endpoint = _endpoint_buffers(spec) if self._buffers else set()
        self._two = [
            buffer.records_per_sample == 2 and i in endpoint
            for i, buffer in enumerate(self._buffers)
        ]
        self._changes = epochs.starts.size > 1
        self._on_device: dict[_Value, jax.Array] = {}
        self._reads: dict[_Value, Future[np.ndarray]] = {}
        self._reader: ThreadPoolExecutor | None = None

    def next_change(self, t: float) -> float:
        """Return the first time after `t` at which data changes, or infinity."""
        after = np.searchsorted(self._starts, t, side="right")
        return float(self._starts[after]) if after < self._starts.size else math.inf

    def of_call(self, t: float, end: float, *, backwards: bool = False) -> ForcingEpochs:
        """Return the data for a call from `t` to `end`, between which no epoch begins.

        It waits until every value is read, and raises `ForcingReadError` if one cannot be. The
        values of the epoch that comes next are read ahead, or those of the one before when the
        calls go `backwards`.
        """
        epoch, start = self._epoch(t), self.next_change(t)
        own, following = self._own(epoch), self._following(epoch)
        beside = epoch - 1 if backwards else epoch + 1
        ahead = [*own, *following, *self._own(beside), *self._following(beside)]
        for value in self._on_device.keys() - {*own, *following}:
            del self._on_device[value]
        for value in self._reads.keys() - set(ahead):
            self._reads.pop(value).cancel()
        # Only what the call itself reads is waited for.
        for value in [*own, *following] if end == start else own:
            if value not in self._on_device:
                self._on_device[value] = jax.device_put(self._read(value), self._device)
        for value in ahead:
            self._read_ahead(value)

        now = tuple(self._on_device[value] for value in own)
        if not (self._changes and any(self._two)):
            return ForcingEpochs(now)
        buffers = list(now)  # those of a call that ends before the next epoch are never read
        for value in following if end == start else ():
            buffers[value.buffer] = self._on_device[value]
        return ForcingEpochs(
            current=now,
            following=tuple(
                buffer if two else None for two, buffer in zip(self._two, buffers, strict=True)
            ),
            start=np.float64(start if end == start else np.inf),
            began=np.float64(self._starts[epoch]),
        )

    def close(self) -> None:
        """Give up what is being read. The next call reads what it needs again."""
        if self._reader is not None:
            self._reader.shutdown(wait=False, cancel_futures=True)
        self._reader = None
        self._reads.clear()

    def forget(self) -> None:
        """Give up every value, so that the next call reads what it needs from the source."""
        self.close()
        self._on_device.clear()

    def _epoch(self, t: float) -> int:
        return int(np.searchsorted(self._starts, t, side="right")) - 1

    def _own(self, epoch: int) -> list[_Value]:
        """Return the value of every buffer in an epoch, or nothing for one outside the run."""
        if not 0 <= epoch < self._epochs.starts.size:
            return []
        return [_Value(i, int(number)) for i, number in enumerate(self._epochs.values[epoch])]

    def _following(self, epoch: int) -> list[_Value]:
        """Return the next epoch's values that a stage at the end of an epoch reads."""
        return [value for value in self._own(epoch + 1) if self._two[value.buffer]]

    def _read(self, value: _Value) -> np.ndarray:
        """Return a value from the thread that reads ahead, or read it now."""
        started = self._reads.pop(value, None)
        if started is not None:
            return started.result()
        return self._buffers[value.buffer].value(value.number)

    def _read_ahead(self, value: _Value) -> None:
        if value in self._on_device or value in self._reads:
            return
        if self._reader is None:
            self._reader = ThreadPoolExecutor(1, thread_name_prefix="earthsci-forcing")
        self._reads[value] = self._reader.submit(self._buffers[value.buffer].value, value.number)
