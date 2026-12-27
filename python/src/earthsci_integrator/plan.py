"""Reading a plan directory (spec/plan.md §1 to §3)."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np

from .data import constant_data
from .errors import ConfigError, UnsupportedError
from .numerics import require_64_bit
from .operators.plan_problem import plan_problem, scheduled_operators
from .parse_schedule import check_version, parse_plan, require_supported, schema_problem
from .problem import DataOptions, RunOptions, RunSpec
from .schedule import RunConfig

KNOWN_ENTRIES = frozenset(
    """
    backend checkpoint_schedule derived esm_integrator forcing gradient_output handed
    initial_condition inputs kept lifts operators output partition precision restart schedule
    step time validation
    """.split()
)
"""The top-level entries of a plan that this runtime knows, whether or not it can run them.

They are written out so that an entry added to the schema has to be decided on here too."""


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

    Raises `ConfigError` when the `esm_integrator` of `plan.json` is not `SPEC_VERSION`, when
    `plan.json` has an entry that is not known or does not fit its schema, when a derived
    document is missing or its bytes do not have the recorded hash, or when the directory
    holds a derived document the plan does not list.

    A plan names the model and the run configuration it was made from by name and hash
    only, and the directory holds neither, so nothing here compares them.
    """
    directory = Path(directory)
    raw = _read_json(_read_bytes(directory / "plan.json"), "plan.json")
    if not isinstance(raw, dict):
        raise ConfigError("plan.json is not a JSON object")
    check_version(raw)
    if unknown := sorted(raw.keys() - KNOWN_ENTRIES):
        raise ConfigError(
            f"plan_entry_unknown: plan.json has the top-level entry {unknown[0]!r}, which this "
            "runtime does not know"
        )
    defect = schema_problem(raw, "plan")
    if defect is not None:
        raise ConfigError(f"plan.json does not fit its schema: {defect}")
    time = raw["time"]
    if not time["start"] < time["end"]:
        raise ConfigError(f"plan.json: the run interval {time} is empty")
    documents = {
        path: _read_document(directory, path, entry) for path, entry in raw["derived"].items()
    }
    for file in sorted((directory / "derived").glob("*.esm")):
        if f"derived/{file.name}" not in documents:
            raise ConfigError(f"derived/{file.name} is not listed in plan.json")
    return PlanFiles(
        directory=directory,
        raw=raw,
        config=parse_plan(raw),
        tspan=(float(time["start"]), float(time["end"])),
        documents=documents,
    )


def _read_document(directory: Path, path: str, entry: Mapping[str, Any]) -> DerivedDocument:
    content = _read_bytes(directory / path)
    found = hashlib.sha256(content).hexdigest()
    if found != entry["sha256"]:
        raise ConfigError(
            f"{path} has changed since the plan was made: its hash is {found}, "
            f"and plan.json records {entry['sha256']}"
        )
    document = _read_json(content, path)
    if not isinstance(document, dict) or not isinstance(document.get("esm"), str):
        raise ConfigError(f"{path} does not name the version of the esm format it is written in")
    return DerivedDocument(
        path=path,
        kind=entry["kind"],
        operator=entry.get("operator"),
        sha256=found,
        content=content,
    )


def _read_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as error:
        raise ConfigError(f"cannot read {path} of the plan: {error.strerror}") from error


def _read_json(content: bytes, name: str) -> Any:
    try:
        return json.loads(content)
    except ValueError as error:
        raise ConfigError(f"{name} is not JSON: {error}") from error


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
    files = load_plan_files(directory)
    if "gradient_output" in files.raw:
        raise UnsupportedError("the plan entry gradient_output")
    require_supported(files.config)
    data = data or DataOptions()
    return LoadedPlan(files=files, data=data, spec=_build_spec(files, data, options))


def _build_spec(files: PlanFiles, data: DataOptions, options: RunOptions | None) -> RunSpec:
    """Return the run of a plan, with an operator built from its derived documents."""
    t0, tf = files.tspan
    scheduled_operators(files)
    problem = plan_problem(files, constant_data(files, data))
    require_supported(files.config, problem.layout)
    output = files.config.output
    return RunSpec(
        problem=problem,
        config=files.config,
        tspan=(t0, tf),
        output_times=np.array(output.times if output is not None else (tf,), dtype=np.float64),
        options=options or RunOptions(),
    )
