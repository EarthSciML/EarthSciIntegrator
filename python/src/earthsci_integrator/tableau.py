"""The methods' coefficient tables (spec/methods.md §1).

The tables are the JSON files of `data/tableaus`, which `tools/sync-package-data.sh`
copies from `spec/tableaus`. No coefficient is written in this package's code.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from typing import Any, Literal

from .errors import ConfigError

type Vector = tuple[float, ...]
type Matrix = tuple[Vector, ...]
type Family = Literal["explicit_rk", "rosenbrock", "sdirk", "imex", "theta"]
type Form = Literal[
    "butcher",
    "shu_osher",
    "rosenbrock_transformed",
    "rosenbrock23",
    "sdirk",
    "imex_euler",
    "theta",
]
type ErrorEstimate = Literal[
    "none",
    "embedded",
    "shu_osher_embedded",
    "residual_control",
    "rosenbrock23",
    "embedded_smoothed",
    "divided_difference",
]


@dataclass(frozen=True)
class ControllerConstants:
    """The constants of the PI, I and PID step-size controllers (spec/methods.md §8)."""

    beta1: float
    beta2: float
    gamma: float
    qmin: float
    qmax: float
    qmax_first_step: float
    qsteady_min: float
    qsteady_max: float
    failfactor: float
    qoldinit: float
    pid_beta3: float
    pid_accept_safety: float


@dataclass(frozen=True)
class ShuOsherEmbedded:
    """The embedded solution of a Shu–Osher method (spec/methods.md §3.2)."""

    alpha: Vector
    beta: Vector
    scale: float


@dataclass(frozen=True)
class ResidualControl:
    """The constants of RK4's residual estimate (spec/methods.md §3.2)."""

    sigma: Vector
    scale: float


@dataclass(frozen=True)
class KppConstants:
    """What KPP's Rosenbrock methods add (spec/methods.md §4.4 and §8.7)."""

    elo: float
    new_f: tuple[bool, ...]
    fac_min: float
    fac_max: float
    fac_rej: float
    fac_safe: float


@dataclass(frozen=True, kw_only=True)
class Tableau:
    """One method's table. A field the method's form does not use is `None`.

    Matrices are tuples of rows. Row i of `A` and `C` has one entry per stage. Row i of
    `alpha` and `beta`, counted from 0, has i + 1 entries.
    """

    name: str
    family: Family
    form: Form
    stages: int
    order: int
    embedded_order: int | None
    error_estimate: ErrorEstimate
    first_same_as_last: bool
    stiffly_accurate: bool
    explicit_first_stage: bool | None
    A: Matrix | None
    C: Matrix | None
    b: Vector | None
    btilde: Vector | None
    c: Vector | None
    d: Vector | float | None
    """One value per stage, or Rosenbrock23's single diagonal coefficient."""
    gamma: float | None
    c32: float | None
    alpha: Matrix | None
    beta: Matrix | None
    embedded: ShuOsherEmbedded | None
    residual_control: ResidualControl | None
    divided_difference: float | None
    kpp: KppConstants | None
    controller: ControllerConstants | None

    @property
    def has_error_estimate(self) -> bool:
        """Whether the method can choose its own step sizes."""
        return self.error_estimate != "none"

    @property
    def repeated_stages(self) -> tuple[bool, ...]:
        """Which stages take the right-hand side of the stage before instead of evaluating it.

        In a Rosenbrock method in the transformed form, those are the stages with the time
        and the row of `A` of the stage before (spec/methods.md §4.1). Others have none.
        """
        if self.form != "rosenbrock_transformed" or self.A is None or self.c is None:
            return (False,) * self.stages
        return tuple(
            i > 0 and self.c[i] == self.c[i - 1] and self.A[i][:i] == self.A[i - 1][:i]
            for i in range(self.stages)
        )


_REFERENCE_ONLY = {"schema", "source", "notes", "ordinarydiffeq_algorithm", "c_ordinarydiffeq"}
_REQUIRED = {
    "butcher": ("A", "b", "c"),
    "shu_osher": ("alpha", "beta", "c"),
    "rosenbrock_transformed": ("A", "C", "gamma", "c", "d", "b"),
    "rosenbrock23": ("d", "c32"),
    "sdirk": ("A", "b", "c", "explicit_first_stage"),
    "imex_euler": (),
    "theta": (),
}


def tableau_names() -> tuple[str, ...]:
    """Return the name of every method that has a table, sorted."""
    directory = files(__package__) / "data" / "tableaus"
    names = [entry.name for entry in directory.iterdir() if entry.name.endswith(".json")]
    return tuple(sorted(name.removesuffix(".json") for name in names))


@cache
def tableau(name: str) -> Tableau:
    """Return the table of the method a run configuration's `alg` names."""
    if name not in tableau_names():
        raise ConfigError(f"there is no coefficient table for alg {name!r}")
    path = files(__package__) / "data" / "tableaus" / f"{name}.json"
    table = parse_tableau(json.loads(path.read_text(encoding="utf-8")))
    if table.name != name:
        raise ConfigError(f"the coefficient table {name}.json names itself {table.name!r}")
    return table


def parse_tableau(raw: Mapping[str, Any]) -> Tableau:
    """Return the table a JSON object of spec/schemas/tableau.schema.json describes."""
    fields = {key: value for key, value in raw.items() if key not in _REFERENCE_ONLY}
    for key in ("A", "C", "alpha", "beta"):
        if key in fields:
            fields[key] = tuple(_vector(row) for row in fields[key])
    for key in ("b", "btilde", "c"):
        if key in fields:
            fields[key] = _vector(fields[key])
    if isinstance(fields.get("d"), list):
        fields["d"] = _vector(fields["d"])
    if (embedded := fields.get("embedded")) is not None:
        fields["embedded"] = ShuOsherEmbedded(
            _vector(embedded["alpha"]), _vector(embedded["beta"]), embedded["scale"]
        )
    if (residual := fields.get("residual_control")) is not None:
        fields["residual_control"] = ResidualControl(_vector(residual["sigma"]), residual["scale"])
    if (difference := fields.get("divided_difference")) is not None:
        fields["divided_difference"] = difference["constant"]
    if (kpp := fields.get("kpp")) is not None:
        rule = _without_source(kpp["controller"])
        fields["kpp"] = KppConstants(elo=kpp["elo"], new_f=tuple(kpp["new_f"]), **rule)
    if (controller := fields.get("controller")) is not None:
        fields["controller"] = ControllerConstants(**_without_source(controller))
    absent: dict[str, Any] = {
        key: None for key in Tableau.__dataclass_fields__ if key not in fields
    }
    try:
        table = Tableau(**(absent | fields))
    except TypeError as error:
        raise ConfigError(f"coefficient table {raw.get('name')!r}: {error}") from error
    _check_shapes(table)
    return table


def _vector(values: list[float]) -> Vector:
    return tuple(float(value) for value in values)


def _without_source(constants: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in constants.items() if key != "source"}


def _check_shapes(table: Tableau) -> None:
    def fail(problem: str) -> ConfigError:
        return ConfigError(f"coefficient table {table.name!r}: {problem}")

    for key in _REQUIRED[table.form]:
        if getattr(table, key) is None:
            raise fail(f"the form {table.form!r} needs {key!r}")
    stages = table.stages
    for key in ("b", "btilde", "c", "d"):
        vector = getattr(table, key)
        if isinstance(vector, tuple) and len(vector) != stages:
            raise fail(f"{key!r} has {len(vector)} entries for {stages} stages")
    for key in ("A", "C"):
        matrix = getattr(table, key)
        if matrix is not None and [len(row) for row in matrix] != [stages] * stages:
            raise fail(f"{key!r} is not a matrix of {stages} by {stages}")
    for key in ("alpha", "beta"):
        triangle = getattr(table, key)
        if triangle is not None and [len(row) for row in triangle] != list(range(1, stages + 1)):
            raise fail(f"{key!r} is not a triangle of {stages} rows")
    if table.has_error_estimate != (table.controller is not None):
        raise fail("a method has controller constants exactly when it has an error estimate")
