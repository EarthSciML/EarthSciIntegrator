"""The data of a run on its device: which values a call needs, their reading and uploading."""

import math
from concurrent.futures import Future, ThreadPoolExecutor
from typing import NamedTuple

import jax
import numpy as np

from ..clock import boundary_of
from ..problem import RunSpec
from ..program.forcing import ForcingEpochs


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
        self._two = [buffer.records_per_sample == 2 for buffer in self._buffers]
        self._changes = epochs.starts.size > 1
        self._on_device: dict[_Value, jax.Array] = {}
        self._reads: dict[_Value, Future[np.ndarray]] = {}
        self._reader: ThreadPoolExecutor | None = None

    def next_change(self, t: float) -> float:
        """Return the first time after `t` at which data changes, or infinity."""
        after = np.searchsorted(self._starts, t, side="right")
        return float(self._starts[after]) if after < self._starts.size else math.inf

    def load(self, t: float, end: float, *, backwards: bool = False) -> None:
        """Put what a call from `t` to `end` reads on the device, and have what comes next read.

        No epoch begins between the two. Raises `ForcingReadError` if a value of the call cannot
        be read.
        """
        epoch, ends_epoch = self._epoch(t), end == self.next_change(t)
        own, following = self._own(epoch), self._following(epoch)
        beside = epoch - 1 if backwards else epoch + 1
        ahead = [*own, *following, *self._own(beside), *self._following(beside)]
        for value in self._on_device.keys() - {*own, *following}:
            del self._on_device[value]
        for value in self._reads.keys() - set(ahead):
            self._reads.pop(value).cancel()
        # Only what the call itself reads is waited for.
        for value in [*own, *following] if ends_epoch else own:
            if value not in self._on_device:
                self._on_device[value] = jax.device_put(self._read(value), self._device)
        for value in ahead:
            self._read_ahead(value)

    def of_call(self, t: float, end: float, *, backwards: bool = False) -> ForcingEpochs:
        """Return the data for a call from `t` to `end`, between which no epoch begins.

        It waits until every value is read, and raises `ForcingReadError` if one cannot be. The
        values of the epoch that comes next are read ahead, or those of the one before when the
        calls go `backwards`.
        """
        self.load(t, end, backwards=backwards)
        epoch, start = self._epoch(t), self.next_change(t)
        now = tuple(self._on_device[value] for value in self._own(epoch))
        if not (self._changes and any(self._two)):
            return ForcingEpochs(now)
        following = list(now)  # those of a call that ends before the next epoch are never read
        for value in self._following(epoch) if end == start else ():
            following[value.buffer] = self._on_device[value]
        return ForcingEpochs(
            current=now,
            following=tuple(
                buffer if two else None for two, buffer in zip(self._two, following, strict=True)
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
