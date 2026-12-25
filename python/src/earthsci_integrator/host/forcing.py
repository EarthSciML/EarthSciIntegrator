"""The data of a run on its device: which values a call needs, their reading and uploading."""

from concurrent.futures import Future, ThreadPoolExecutor
from typing import NamedTuple

import jax
import numpy as np

from ..clock import boundary_of
from ..errors import ForcingReadError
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
        """Prepare the data of a run whose macro steps, or parts of them, end at `bounds`."""
        self._buffers = spec.problem.forcing
        self._device = spec.options.device
        self._epochs = epochs = spec.epochs
        self.rows = np.append(0, boundary_of(epochs.starts[1:], bounds))
        """int64: the macro steps before the start of each epoch."""
        self._bounds = bounds
        self._two = [buffer.records_per_sample == 2 for buffer in self._buffers]
        self._changes = epochs.starts.size > 1
        self._on_device: dict[_Value, jax.Array] = {}
        self._reads: dict[_Value, Future[np.ndarray]] = {}
        self._reader: ThreadPoolExecutor | None = None

    def last_of(self, first: int) -> int:
        """Return the end of the longest call that begins with macro step `first`."""
        after = np.searchsorted(self.rows, first, side="right")
        return int(self.rows[after]) if after < self.rows.size else self._bounds.size - 1

    def within_reach(self, first: int, last: int) -> int:
        """Return the end of the longest call from macro step `first` whose data can be read.

        It is `last`, or one less when only the last step's end needs data that cannot be read.
        Raises `ForcingReadError` when the first macro step alone needs it.
        """
        try:
            self._load(first, last)
        except ForcingReadError:
            if last == first + 1:
                raise
            last -= 1
            self._load(first, last)
        return last

    def of_call(self, first: int, last: int, *, backwards: bool = False) -> ForcingEpochs:
        """Return the data for macro steps `first` to `last - 1`, all of them in one epoch.

        It waits until every value is read, and raises `ForcingReadError` if one cannot be. The
        values of the epoch that comes next are read ahead, or those of the one before when the
        calls go `backwards`.
        """
        epoch, ends_epoch = self._load(first, last, backwards=backwards)
        now = tuple(self._on_device[value] for value in self._own(epoch))
        if not (self._changes and any(self._two)):
            return ForcingEpochs(now)
        following = list(now)  # those of a call that ends before the next epoch are never read
        for value in self._following(epoch) if ends_epoch else ():
            following[value.buffer] = self._on_device[value]
        return ForcingEpochs(
            current=now,
            following=tuple(
                buffer if two else None for two, buffer in zip(self._two, following, strict=True)
            ),
            start=np.float64(self._epochs.starts[epoch + 1] if ends_epoch else np.inf),
        )

    def close(self) -> None:
        """Give up what is being read. The next call reads what it needs again."""
        if self._reader is not None:
            self._reader.shutdown(wait=False, cancel_futures=True)
        self._reader = None
        self._reads.clear()

    def _epoch(self, row: int) -> int:
        return int(np.searchsorted(self.rows, row, side="right")) - 1

    def _own(self, epoch: int) -> list[_Value]:
        """Return the value of every buffer in an epoch, or nothing for one outside the run."""
        if not 0 <= epoch < self._epochs.starts.size:
            return []
        return [_Value(i, int(number)) for i, number in enumerate(self._epochs.values[epoch])]

    def _following(self, epoch: int) -> list[_Value]:
        """Return the next epoch's values that a stage at the end of an epoch reads."""
        return [value for value in self._own(epoch + 1) if self._two[value.buffer]]

    def _load(self, first: int, last: int, *, backwards: bool = False) -> tuple[int, bool]:
        """Put what a call reads on the device, and have what comes next read.

        Returns the call's epoch and whether the call ends where the next one starts.
        """
        epoch = self._epoch(first)
        ends_epoch = last == self.last_of(first) and epoch + 1 < self._epochs.starts.size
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
        return epoch, ends_epoch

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
