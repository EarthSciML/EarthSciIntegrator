"""The conformance cases, read from a suite's cases.json."""

from collections.abc import Mapping
from dataclasses import dataclass
from os import PathLike
from typing import Any

from ..errors import UnsupportedError
from ..problem import RunOptions, RunSpec


@dataclass(frozen=True, kw_only=True)
class Case:
    """One case (spec/toy-problems.md §2)."""

    id: str
    run_config: Mapping[str, Any]
    tspan: tuple[float, float]
    saveat: tuple[float, ...] | None
    checks: tuple[Mapping[str, Any], ...]
    """Each check as written: its name under `check`, and its options."""


def load_cases(path: str | PathLike[str]) -> tuple[Case, ...]:
    """Return the cases of a cases.json, in its order."""
    raise UnsupportedError("reading conformance cases")


def build_case(case: Case, *, options: RunOptions | None = None) -> RunSpec:
    """Return the run of a case."""
    raise UnsupportedError("building a conformance case")
