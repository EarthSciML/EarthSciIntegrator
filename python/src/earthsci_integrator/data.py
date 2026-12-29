"""The data that a plan's operators read (spec/operator-interface.md §8.4).

EarthSciAST and EarthSciIO read it, from the sources that the plan's model declares.
"""

import hashlib
import json
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from importlib.util import find_spec
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any

import numpy as np

from .errors import ConfigError, UnsupportedError
from .forcing import DataBuffer
from .problem import DataOptions

if TYPE_CHECKING:
    from .plan import PlanFiles


def plan_data(files: "PlanFiles", options: DataOptions) -> dict[str, DataBuffer]:
    """Return the data of each data-fed parameter of a plan, as its source delivers it.

    The first value is in effect at the start of the run, and there is another from each time in
    the run at which the source has a new record. Read the first value here. Binding the documents
    checks end coverage for parameters used during the run.
    """
    declared: Mapping[str, Any] = files.raw.get("forcing", {})
    if not declared:
        return {}
    if find_spec("earthsciio") is None:
        raise UnsupportedError(
            "reading data without earthsciio: install the 'plan' extra of this package"
        )
    from earthsci_ast import load_path, time_origin, to_json
    from earthsci_ast.data_sources.esio_provider import providers_from_document

    model = json.loads(to_json(load_path(str(_model_path(files, options)))))
    origin = time_origin(model.get("domain"))
    t0, tf = files.tspan
    # Removed with the last reader of a file in it.
    cache = options.cache_dir or tempfile.TemporaryDirectory()
    providers = providers_from_document(
        model,
        cache_root=str(cache if isinstance(cache, Path) else cache.name),
        loaders=sorted({entry["source"] for entry in declared.values()}),
        url_overrides=dict(options.url_overrides),
        # The end is not in the window, and data that changes there is read.
        window=(origin + t0, origin + tf + 1.0),
    )
    data = {}
    lock = Lock()  # a provider keeps the file it read last, and a source serves several
    for name, entry in declared.items():
        provider = providers[name]
        if provider.is_const != (entry["cadence"] == "const"):
            raise ConfigError(
                f"the plan says that the cadence of {name!r} is {entry['cadence']!r}, and its "
                f"source {entry['source']!r} in the model has another"
            )
        made = _buffer(name, entry["source"], provider, origin, files.tspan, lock, cache)
        data[name] = replace(made, units=_units(model, name))
    return data


def _units(model: Mapping[str, Any], name: str) -> str:
    """Return the units that a model gives a parameter, whose name begins with its component's."""
    component, *inner, variable = name.split(".")
    declared = model["models"].get(component, {})
    for part in inner:
        declared = declared.get("subsystems", {}).get(part, {})
    return declared.get("variables", {}).get(variable, {}).get("units") or ""


@dataclass(frozen=True, eq=False)
class _Records:
    """The values that a provider delivers from some instants on, read when they are asked for."""

    provider: Any
    instants: tuple[datetime, ...]
    lock: Lock
    cache: object
    """The directory of the files, which may be removed once nothing refers to it."""

    def __call__(self, number: int) -> np.ndarray:
        with self.lock:
            return np.asarray(self.provider.refresh(self.instants[number]))

    def times(self, zero: datetime, number: int) -> tuple[float, ...]:
        """Return the times of the records that a value holds, in seconds from `zero`.

        Of two, the second is the first again where the source has no record after it.
        """
        if self.provider.is_const:
            return (-np.inf,)
        # The provider of EarthSciAST does not tell the times of its records, and the one of
        # EarthSciIO inside it does.
        inner = self.provider._inner
        temporal = inner.loader.temporal
        record = temporal.record_anchor(self.instants[number])
        records = [record]
        if self.provider.records_per_sample == 2:
            with self.lock:
                sample = inner.refresh(self.instants[number])
            first, second = sample.coords[temporal.time_dim].data.tolist()
            records.append(record if first == second else temporal.next_record_anchor(record))
        return tuple((each - zero).total_seconds() for each in records)


def _buffer(
    name: str,
    source: str,
    provider: Any,
    origin: float,
    tspan: tuple[float, float],
    lock: Lock,
    cache: object,
) -> DataBuffer:
    """Return the data that a provider delivers during a run, after reading its first value."""
    zero = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(seconds=origin)
    t0, tf = tspan
    # The instants are the source's own, so that rounding a time cannot select another record.
    refreshes = [] if provider.is_const else provider.refresh_times()
    inside = {
        time: when
        for when in sorted(refreshes)
        if t0 < (time := (when - zero).total_seconds()) <= tf
    }
    read = _Records(provider, (zero + timedelta(seconds=t0), *inside.values()), lock, cache)
    try:
        first = read(0)
    except Exception as error:
        raise ConfigError(
            f"cannot read the data-fed parameter {name!r} from source {source!r} at "
            f"t = {t0}: {error}"
        ) from error
    return DataBuffer(
        name=name,
        times=np.array([-np.inf if provider.is_const else t0, *inside]),
        read=lambda number: read(number) if number else first,
        shape=first.shape,
        records_per_sample=provider.records_per_sample,
        source=f"source {source!r}",
        read_record_times=lambda number: read.times(zero, number),
    )


def _model_path(files: "PlanFiles", options: DataOptions) -> Path:
    """Return the plan's model file, whose hash is the one the plan records."""
    model = files.raw["inputs"]["model"]
    path = options.model or files.directory / model["path"]
    try:
        found = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError as error:
        raise ConfigError(
            f"cannot read the model {model['path']!r}, which says where the plan's data is: "
            f"{error.strerror}. Give its path as DataOptions.model"
        ) from error
    if found != model["sha256"]:
        raise ConfigError(f"the model {model['path']!r} has changed since the plan was made")
    return Path(path)
