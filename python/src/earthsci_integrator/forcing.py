"""Data that operators read, and the epochs of a run during which none of it changes
(spec/operator-interface.md §8.4)."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .errors import ConfigError, ForcingReadError


@dataclass(frozen=True, kw_only=True, eq=False)
class DataBuffer:
    """The array that operators read of one data-fed parameter, as it changes over time.

    Its value is one record, or two that bracket the time, along the first axis of the
    parameter's shape. Nothing here interpolates: an operator that reads two blends them.
    """

    name: str
    times: np.ndarray
    """f64: the model time from which each value is in effect, ascending. The only one of data
    that never changes is minus infinity."""
    read: Callable[[int], np.ndarray]
    """Returns the value in effect from a time, given the time's number. A run calls it from its
    own thread and from another, and the two calls can overlap."""
    shape: tuple[int, ...]
    """That of every value, as operators take it."""
    records_per_sample: Literal[1, 2] = 1
    source: str = "memory"
    """What messages call the place the values come from."""
    units: str = ""
    """Those the model declares, for what is written about the data."""
    read_record_times: Callable[[int], tuple[float, ...]] | None = None
    """Returns the model times of the records that a value holds, given the value's number, along
    the records' axis. `None`: each value is one record, from the time it is in effect."""

    @classmethod
    def constant(cls, name: str, value: np.ndarray, source: str = "memory") -> "DataBuffer":
        """Return the buffer of data that never changes."""
        return cls.of_values(name, [-np.inf], [value], source=source)

    @classmethod
    def of_values(
        cls,
        name: str,
        times: Sequence[float] | np.ndarray,
        values: Sequence[np.ndarray],
        *,
        records_per_sample: Literal[1, 2] = 1,
        source: str = "memory",
    ) -> "DataBuffer":
        """Return the buffer of values that are in memory, each in effect from its time on."""
        held = [np.asarray(value, dtype=np.float64) for value in values]
        if len(held) != len(times) or not held:
            raise ConfigError(f"the data {name!r} has {len(held)} values and {len(times)} times")
        return cls(
            name=name,
            times=np.asarray(times, dtype=np.float64),
            read=held.__getitem__,
            shape=held[0].shape,
            records_per_sample=records_per_sample,
            source=source,
        )

    def __post_init__(self) -> None:
        if self.times.size == 0 or np.any(np.diff(self.times) <= 0):
            raise ConfigError(f"the times of the data {self.name!r} do not increase")

    def record_times(self, number: int) -> tuple[float, ...]:
        """Return the model times of the records that a value holds, which name the records.

        That of the only record of data that never changes is minus infinity. Raises
        `ConfigError` for values of two records that nothing tells the times of.
        """
        if self.read_record_times is not None:
            times = self.read_record_times(number)
        else:
            times = (float(self.times[number]),)
        if len(times) != self.records_per_sample:
            raise ConfigError(
                f"the data {self.name!r} from {self.source} has {self.records_per_sample} records "
                f"in each value, and the times of {len(times)} are known"
            )
        return times

    def value(self, number: int) -> np.ndarray:
        """Read one value. Raises `ForcingReadError` when that fails."""
        time = float(self.times[number])
        when = "" if np.isinf(time) else f" at t = {time}"
        where = f"the data-fed parameter {self.name!r} from {self.source}{when}"
        try:
            value = np.asarray(self.read(number))
        except Exception as error:
            raise ForcingReadError(f"cannot read {where}: {error}") from error
        if value.shape != self.shape:
            raise ForcingReadError(
                f"cannot read {where}: it has the shape {value.shape} and not {self.shape}"
            )
        return value


@dataclass(frozen=True, kw_only=True, eq=False)
class Epochs:
    """The epochs of a run. In each, every buffer keeps one value."""

    starts: np.ndarray
    """f64: the start of each epoch, ascending, the first of them the start of the run. The last
    may be the end of the run: only stages at that very time read its values."""
    values: np.ndarray
    """int64[epochs, buffers]: the number of each buffer's value."""

    @classmethod
    def of(cls, buffers: Sequence[DataBuffer], tspan: tuple[float, float]) -> "Epochs":
        """Return the epochs of a run. Raises `ConfigError` for data that begins after it."""
        t0, tf = tspan
        for buffer in buffers:
            if buffer.times[0] > t0:
                raise ConfigError(
                    f"the data {buffer.name!r} begins at t = {buffer.times[0]}, after the start "
                    f"of the run at t = {t0}"
                )
        times = np.unique(np.concatenate([[t0], *(buffer.times for buffer in buffers)]))
        starts = times[(times >= t0) & (times <= tf)]
        values = [np.searchsorted(buffer.times, starts, side="right") - 1 for buffer in buffers]
        return cls(starts=starts, values=np.array(values, int).reshape(-1, starts.size).T)
