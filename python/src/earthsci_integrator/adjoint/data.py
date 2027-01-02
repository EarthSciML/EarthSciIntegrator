"""Derivatives with respect to data, one for each record that a source delivered to the run
(spec/adjoint.md §6.3)."""

from collections import defaultdict
from collections.abc import Container, Sequence
from dataclasses import dataclass
from functools import partial

import numpy as np

from ..operators.interface import DataWindow
from ..problem import RunSpec
from ..schedule import GradientOutput
from .stores import GradientStores, StoredData


@dataclass(frozen=True, kw_only=True, eq=False)
class RecordGradient:
    """The derivative of the functional with respect to one record of a data-fed parameter."""

    time: float
    """The record's own time, in seconds of model time. NaN for the only one of data that never
    changes."""
    values: np.ndarray
    """f64: one for each element of the record as the model receives it, so in the declared shape
    of the parameter without the axis of the records."""


class DataGradient:
    """The derivatives of a run by the records that its operators can read."""

    def __init__(self, spec: RunSpec, windows: Sequence[DataWindow]) -> None:
        self._windows, self._buffers = windows, spec.problem.forcing
        self._values = spec.epochs.values
        self._stores: GradientStores | None = None
        self._records: dict[str, dict[float, np.ndarray]] = {}
        self._times: dict[int, dict[int, tuple[float, ...]]] = {}
        self._pending: dict[str, list[tuple[int, float]]] = {}
        for window in windows:
            buffer = self._buffers[window.buffer]
            shape = window.declared if buffer.records_per_sample == 1 else window.declared[1:]
            self._records[window.name] = defaultdict(partial(np.zeros, shape))
            times = self._times.setdefault(window.buffer, {})
            first: dict[float, int] = {}
            for epoch, number in enumerate(self._values[:, window.buffer].tolist()):
                if number not in times:
                    times[number] = buffer.record_times(number)
                for time in times[number]:
                    first.setdefault(time, epoch)
            # Insertion order is already in order of first epoch (spec/adjoint.md §6.3).
            self._pending[window.name] = [(epoch, time) for time, epoch in first.items()]

    def _ordered_times(self, name: str) -> tuple[float, ...]:
        return tuple(sorted(time for _, time in self._pending[name]))

    def write_to(self, output: GradientOutput, names: Container[str]) -> None:
        """Have the derivatives by the named parameters written to stores, and not kept."""
        data = {
            window.name: StoredData(
                window=window,
                records_per_sample=self._buffers[window.buffer].records_per_sample,
                units=self._buffers[window.buffer].units,
                times=self._ordered_times(window.name),
            )
            for window in self._windows
            if window.name in names
        }
        self._stores = GradientStores(output, data)

    def add(self, epoch: int, values: np.ndarray) -> None:
        """Add the derivatives by the windows of what the operators read in an epoch.

        Those by an epoch after the last are zeros, and nothing is added.
        """
        if epoch >= len(self._values):
            return
        start = 0
        for window in self._windows:
            own, start = values[start : start + window.size], start + window.size
            if not own.any():
                continue
            times = self._times[window.buffer][int(self._values[epoch, window.buffer])]
            whole = window.whole(own)
            records, found = self._records[window.name], whole if len(times) == 2 else whole[None]
            for time, record in zip(times, found, strict=True):
                records[time] += record

    def complete(self, epoch: int) -> None:
        """Write the records that only epochs from `epoch` on have, to which nothing will be
        added, if there are stores for them."""
        if self._stores is None:
            return
        for name, pending in self._pending.items():
            records = self._records[name]
            while pending and pending[-1][0] >= epoch:
                _, time = pending.pop()
                if self._stores.has(name):
                    self._stores.write(name, time, records[time])
                records.pop(time, None)
        if epoch == 0:
            self._stores.close()

    def by_parameter(self) -> dict[str, tuple[RecordGradient, ...]]:
        """Return the derivatives by each data-fed parameter, in the order of the records' times."""
        return {
            name: tuple(
                RecordGradient(time=np.nan if np.isinf(time) else time, values=records[time])
                for time in self._ordered_times(name)
            )
            for name, records in self._records.items()
            if self._stores is None
        }
