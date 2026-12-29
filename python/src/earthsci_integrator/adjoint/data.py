"""Derivatives with respect to data, one for each record that a source delivered to the run
(spec/adjoint.md §6.3)."""

from collections.abc import Container, Sequence
from dataclasses import dataclass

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
        self._first: dict[str, dict[float, int]] = {}
        """The first epoch that has each record."""
        for window in windows:
            buffer = self._buffers[window.buffer]
            shape = window.declared if buffer.records_per_sample == 1 else window.declared[1:]
            first: dict[float, int] = {}
            for epoch, number in enumerate(self._values[:, window.buffer].tolist()):
                for time in buffer.record_times(number):
                    first.setdefault(time, epoch)
            self._first[window.name] = first
            self._records[window.name] = {time: np.zeros(shape) for time in sorted(first)}

    def write_to(self, output: GradientOutput, names: Container[str]) -> None:
        """Have the derivatives by the named parameters written to stores, and not kept."""
        data = {
            window.name: StoredData(
                window=window,
                records_per_sample=self._buffers[window.buffer].records_per_sample,
                units=self._buffers[window.buffer].units,
                times=tuple(self._records[window.name]),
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
            buffer = self._buffers[window.buffer]
            times = buffer.record_times(int(self._values[epoch, window.buffer]))
            whole = window.whole(own)
            records, found = self._records[window.name], whole if len(times) == 2 else whole[None]
            for time, record in zip(times, found, strict=True):
                records[time] += record

    def complete(self, epoch: int) -> None:
        """Write the records that only epochs from `epoch` on have, to which nothing will be
        added, if there are stores for them."""
        if self._stores is None:
            return
        for name, first in self._first.items():
            records = self._records[name]
            for time in sorted((t for t in records if first[t] >= epoch), reverse=True):
                values = records.pop(time)
                if self._stores.has(name):
                    self._stores.write(name, time, values)
        if epoch == 0:
            self._stores.close()

    def by_parameter(self) -> dict[str, tuple[RecordGradient, ...]]:
        """Return the derivatives by each data-fed parameter, in the order of the records' times."""
        return {
            name: tuple(
                RecordGradient(time=np.nan if np.isinf(time) else time, values=values)
                for time, values in records.items()
            )
            for name, records in self._records.items()
            if self._stores is None
        }
