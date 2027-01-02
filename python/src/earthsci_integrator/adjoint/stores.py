"""The Zarr stores that take the derivatives with respect to data (spec/run-config.md §7.2).

There is one for each data source. Its time axis has the records that some parameter of the
source was given, and it is known before the first record is written, so the records go to
their places in the order in which the reverse sweep completes them, the last first.
"""

import os
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import ConfigError, RunError
from ..operators.interface import DataWindow
from ..output_checks import node_name
from ..schedule import GradientOutput


@dataclass(frozen=True, kw_only=True)
class StoredData:
    """What a store needs to know of one data-fed parameter."""

    window: DataWindow
    records_per_sample: int
    units: str
    times: tuple[float, ...]
    """Those of the records that the run was given, or only minus infinity for data that never
    changes."""

    @property
    def is_constant(self) -> bool:
        return self.times == (-np.inf,)

    @property
    def axes(self) -> tuple[str, ...]:
        """The names of the declared dimensions, without that of the records."""
        return self.window.axes[self.records_per_sample - 1 :]

    @property
    def shape(self) -> tuple[int, ...]:
        return self.window.declared[self.records_per_sample - 1 :]


def check_absent(output: GradientOutput, names: Sequence[str]) -> None:
    """Raise `ConfigError` if there is something at the place of a store that is to be made."""
    for store, parameters in output.stores.items():
        path = Path(output.path, store)
        if set(parameters) & {*names} and os.path.lexists(path):
            raise ConfigError(f"adjoint.output: the store {path} exists")


class GradientStores:
    """The open stores of one gradient."""

    def __init__(self, output: GradientOutput, data: Mapping[str, StoredData]) -> None:
        """Make the stores of what `data` holds, which `output` names."""
        check_absent(output, list(data))
        self._stores: dict[str, _Store] = {}
        for store, parameters in sorted(output.stores.items()):
            own = {name: data[name] for name in sorted(parameters) if name in data}
            if own:
                made = _Store(Path(output.path, store), own, output.time_units)
                self._stores |= dict.fromkeys(own, made)

    def has(self, name: str) -> bool:
        return name in self._stores

    def write(self, name: str, time: float, values: np.ndarray) -> None:
        """Take the derivative by one record, which nothing will be added to."""
        self._stores[name].take(name, time, values)

    def close(self) -> None:
        for store in {id(store): store for store in self._stores.values()}.values():
            store.close()


class _Store:
    def __init__(self, path: Path, data: Mapping[str, StoredData], time_units: str) -> None:
        self._path, self._data = path, data
        self._changing = [name for name, each in data.items() if not each.is_constant]
        self._expected = Counter(time for name in self._changing for time in data[name].times)
        self._times = sorted(self._expected)
        self._index = {time: i for i, time in enumerate(self._times)}
        self._waiting: dict[float, dict[str, np.ndarray]] = {}
        schema = self._schema(time_units)
        with _reported(path):
            from earthsciio.backends.zarr_write import ZarrWriter

            path.mkdir(parents=True)
            self._writer = ZarrWriter()
            self._handle: Any = self._writer.write_open(str(path), schema)

    def _schema(self, time_units: str) -> Any:
        """Return the store's schema: one record to a shard, and space in chunks of at most 64."""
        from earthsciio.backends.zarr_write import IndexedTime, OutputSchema, OutputVar

        lengths: dict[str, int] = {}
        for each in self._data.values():
            for axis, length in zip(each.axes, each.shape, strict=True):
                if lengths.setdefault(node_name(axis), length) != length:
                    raise ConfigError(
                        f"adjoint.output: the dimension {axis!r} has two lengths among the "
                        f"parameters of the store {self._path}"
                    )
        chunks = {"time": 1} | {name: min(max(n, 1), 64) for name, n in lengths.items()}

        def variable(name: str) -> tuple[str, Any]:
            each = self._data[name]
            attrs = {
                "model_variable": name,
                "per_unit_of": each.units,
                "records_per_sample": each.records_per_sample,
                "absent_record_fill": "NaN",
            }
            axes = [*([] if each.is_constant else ["time"]), *map(node_name, each.axes)]
            return node_name(name), OutputVar(axes, np.float64, attrs)

        return OutputSchema(
            dims=[("time", len(self._times)), *sorted(lengths.items())],
            time_dim="time",
            vars=[variable(name) for name in self._changing],
            statics=[variable(name) for name in self._data if name not in self._changing],
            chunk_shape=chunks,
            shard_shape=chunks,
            coords=[("time", ([], {"units": time_units}))],
            time_mode=IndexedTime(self._times),
        )

    def take(self, name: str, time: float, values: np.ndarray) -> None:
        """Keep a derivative until each parameter that was given the record has its own, and
        then write the record."""
        if self._data[name].is_constant:
            with _reported(self._path):
                self._writer.write_static(self._handle, node_name(name), values)
            return
        waiting = self._waiting.setdefault(time, {})
        waiting[name] = values
        if len(waiting) < self._expected[time]:
            return
        arrays = {
            node_name(each): waiting[each]
            if each in waiting
            else np.full(self._data[each].shape, np.nan)
            for each in self._changing
        }
        with _reported(self._path):
            self._writer.write_record_at(self._handle, self._index[time], time, arrays)
            self._writer.write_flush(self._handle)
        del self._waiting[time]

    def close(self) -> None:
        with _reported(self._path):
            self._writer.write_close(self._handle)


class _reported:
    """Raise what goes wrong with the files of a store as a `RunError` that names it."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def __enter__(self) -> None:
        pass

    def __exit__(self, _: object, error: BaseException | None, __: object) -> None:
        if isinstance(error, Exception):
            raise RunError(f"adjoint.output: the store {self._path}: {error}") from error
