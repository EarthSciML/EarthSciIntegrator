"""Reading a plan directory (spec/plan.md §1 to §3)."""

from collections.abc import Mapping
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any

from .errors import UnsupportedError
from .numerics import require_64_bit
from .problem import DataOptions, RunOptions, RunSpec
from .schedule import RunConfig


@dataclass(frozen=True, kw_only=True)
class DerivedDocument:
    """One `.esm` document the planner derived from the model."""

    path: str
    """Its key in the plan, `derived/<name>.esm`."""
    kind: str
    """What it computes: a `derivedKind` of the plan schema."""
    operator: str | None
    """The operator or observed it belongs to. `None` for the kinds that have none."""
    sha256: str
    content: bytes
    """The file's bytes, whose hash has been checked."""


@dataclass(frozen=True, kw_only=True)
class PlanFiles:
    """A plan's files, parsed and checked, before any operator is built."""

    directory: Path
    raw: Mapping[str, Any]
    """`plan.json` as parsed. `config` holds the parts of it that define the run."""
    config: RunConfig
    tspan: tuple[float, float]
    documents: Mapping[str, DerivedDocument]
    """Keyed by path."""


@dataclass(frozen=True, kw_only=True, eq=False)
class LoadedPlan:
    """A plan with its operators built: what `run` takes."""

    files: PlanFiles
    data: DataOptions
    spec: RunSpec


def load_plan_files(directory: str | PathLike[str]) -> PlanFiles:
    """Read a plan directory and check it.

    Raises `ConfigError` when `plan.json` does not fit its schema, when its
    `esm_integrator` is not `SPEC_VERSION`, when a derived document is missing or its
    bytes do not have the recorded hash, or when the directory holds a derived document
    the plan does not list.
    """
    raise UnsupportedError("reading a plan")


def load_plan(
    directory: str | PathLike[str],
    *,
    data: DataOptions | None = None,
    options: RunOptions | None = None,
) -> LoadedPlan:
    """Load a plan: read it, build its operators and refuse what cannot run.

    Both values of the plan's `backend` load, and both run on this runtime's one stepper.

    Raises
    ------
    ConfigError
        The plan is malformed or stale, or JAX's 64-bit mode is off.
    UnsupportedError
        The plan uses a construct this runtime does not implement.
    """
    require_64_bit()
    raise UnsupportedError("loading a plan")
