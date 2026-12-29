"""Derivatives with respect to data, one for each record that a source delivered to the run
(spec/adjoint.md §6.3)."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..operators.interface import DataWindow
from ..problem import RunSpec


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
        self._records: dict[str, dict[float, np.ndarray]] = {}
        for window in windows:
            buffer = self._buffers[window.buffer]
            shape = window.declared if buffer.records_per_sample == 1 else window.declared[1:]
            numbers = np.unique(self._values[:, window.buffer]).tolist()
            times = sorted({time for number in numbers for time in buffer.record_times(number)})
            self._records[window.name] = {time: np.zeros(shape) for time in times}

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

    def by_parameter(self) -> dict[str, tuple[RecordGradient, ...]]:
        """Return the derivatives by each data-fed parameter, in the order of the records' times."""
        return {
            name: tuple(
                RecordGradient(time=np.nan if np.isinf(time) else time, values=values)
                for time, values in records.items()
            )
            for name, records in self._records.items()
        }
