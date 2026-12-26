"""The conformance cases, read from a suite's cases.json."""

import copy
import json
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass, replace
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import ConfigError, UnsupportedError
from ..operators.toy import toy_problem
from ..parse_schedule import build_run
from ..plan import load_plan
from ..problem import DataOptions, Rounding, RunOptions, RunSpec

ROUNDING: Rounding = "reproducible"
"""The `RunOptions.rounding` of the conformance cases, unless the command line gives another."""


@dataclass(frozen=True, kw_only=True)
class Case:
    """One case (spec/toy-problems.md §2)."""

    id: str
    run_config: Mapping[str, Any]
    tspan: tuple[float, float]
    saveat: tuple[float, ...] | None
    checks: tuple[Mapping[str, Any], ...]
    """Each check as written: its name under `check`, and its options."""
    layout: tuple[str, ...] | None = None
    """The order of the states in the result file of a case that runs from a plan. `None`
    for a case on a hand-written problem, which has the problem's order."""
    parameters: tuple[str, ...] | None = None
    """The order of the parameters in the gradient of such a result file, named without their
    component. `None` for all of the problem's, in its order."""

    @property
    def toy_case(self) -> str | None:
        """The case on a hand-written problem that this one is compared with, if any."""
        return next((c["against"] for c in self.checks if c["check"] == "toy_equivalence"), None)


@dataclass(frozen=True)
class Suite:
    """The files of a conformance suite in a checkout of the repository.

    They are not part of the installed package.
    """

    name: str
    repository: Path

    @classmethod
    def find(cls, name: str) -> "Suite":
        """Return the suite in the checkout that holds the working directory."""
        here = Path.cwd()
        for directory in (here, *here.parents):
            suite = cls(name, directory)
            if suite.cases.is_file():
                return suite
        raise ConfigError(
            f"no conformance suite {name} here or in a parent directory: "
            "run the conformance suite inside a checkout of the repository"
        )

    @property
    def cases(self) -> Path:
        """The file of the suite's cases. Suite `output` has one, the run configuration itself."""
        name = "zarr.run.json" if self.name == "output" else "cases.json"
        return self.repository / "tests" / "conformance" / self.name / name

    @property
    def references(self) -> Path:
        """The directory of the checked-in reference results."""
        return self.cases.parent / ("" if self.name == "output" else "reference")

    @property
    def result_schema(self) -> Path:
        return self.repository / "spec" / "schemas" / "result.schema.json"

    @property
    def expected(self) -> Path:
        """The list of what this runtime runs and skips."""
        return self.repository / "python" / "tests" / "conformance_expected.json"


@dataclass(frozen=True)
class Plans:
    """The plans of a suite's cases, each in a directory named after its case."""

    suite: Suite
    directory: Path

    def of(self, case: Case) -> Path:
        """Return the plan directory of a case."""
        return self.directory / case.id

    def data(self, case: Case) -> DataOptions:
        """Return where to find the data that a case reads."""
        return DataOptions(model=self._model(case))

    def make(self, case: Case, planner: str | PathLike[str]) -> None:
        """Make the plan of a case.

        `planner` is the compiled example `plan_one` of the Rust planner. Raises
        `ConfigError` with its message when it refuses the case.
        """
        start, end = case.tspan
        config = {
            **case.run_config,
            "model": str(self._model(case)),
            "time": {"start": start, "end": end},
        }
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"{case.id}.run.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        made = subprocess.run(
            [planner, path, self.of(case)], capture_output=True, text=True, check=False
        )
        if made.returncode != 0:
            raise ConfigError(f"case {case.id!r} has no plan: {made.stderr.strip()}")

    def _model(self, case: Case) -> Path:
        return (self.suite.cases.parent / case.run_config["model"]).resolve()


def load_cases(path: str | PathLike[str]) -> tuple[Case, ...]:
    """Return the cases of a cases.json, in its order, or the case of suite `output`."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if "cases" not in document:
        return (_output_case(document, Path(path).parent),)
    return tuple(
        Case(
            id=raw["id"],
            run_config=raw["run_config"],
            tspan=tuple(raw["tspan"]),
            saveat=tuple(raw["saveat"]) if "saveat" in raw else None,
            checks=tuple(raw["checks"]),
            layout=tuple(raw["layout"]) if "layout" in raw else None,
        )
        for raw in document["cases"]
    )


def _output_case(run_config: Mapping[str, Any], directory: Path) -> Case:
    """Return the case of a run configuration with output streams, whose states they hold."""
    model = json.loads((directory / run_config["model"]).read_text(encoding="utf-8"))
    span = model["solver"]["time_span"]
    sinks = run_config["output"]["sinks"]
    return Case(
        id="output.zarr",
        run_config=run_config,
        tspan=(float(span["start"]), float(span["end"])),
        saveat=None,
        checks=({"check": "output_streams"},),
        layout=tuple(name for sink in sinks for name in sink["variables"]),
    )


def load_suite(suite: Suite) -> tuple[Case, ...]:
    """Return the cases of a suite, those that run from plans with their gradients.

    A case that is compared with a hand-written one says nothing of the adjoint of that one. Here
    it gets it, with the checks of its gradient, so that the operators of plans are
    differentiated too.
    """
    cases = load_cases(suite.cases)
    if not any(case.toy_case for case in cases):
        return cases
    toys = {case.id: case for case in load_cases(Suite("m1", suite.repository).cases)}
    return tuple(
        case if case.toy_case is None else _with_gradient(case, toys[case.toy_case])
        for case in cases
    )


def _with_gradient(case: Case, toy: Case) -> Case:
    """Return a planned case with the `adjoint` of the hand-written one it is compared with."""
    if "adjoint" not in toy.run_config:
        return case
    assert case.layout is not None  # it runs from a plan
    adjoint = copy.deepcopy(toy.run_config["adjoint"])
    functional = adjoint["functional"]
    for reduction in {"sum", "mean"} & functional.keys():
        (functional[reduction],) = (
            name for name in case.layout if name.rpartition(".")[2] == functional[reduction]
        )
    checks = {check["check"]: check for check in toy.checks}
    tolerances = {key: value for key, value in checks["cross_language"].items() if key != "check"}
    return replace(
        case,
        run_config={**case.run_config, "adjoint": adjoint},
        checks=(
            *case.checks,
            {"check": "toy_gradient", "against": toy.id, **tolerances},
            *(checks[name] for name in ("dot_product", "fd_gradient") if name in checks),
        ),
        parameters=toy_problem(toy.run_config["model"]).param_names,
    )


def recording(case: Case, rounding: Rounding) -> RunOptions:
    """Return the options of the run of a case whose files are kept.

    The `replay` check compares every accepted state, so a case with that check keeps them.
    """
    checks = {check["check"] for check in case.checks}
    return RunOptions(history=True, accepted_states="replay" in checks, rounding=rounding)


def build_case(
    case: Case, *, options: RunOptions | None = None, plans: Plans | None = None
) -> RunSpec:
    """Return the run of a case. One with a `layout` runs from its plan in `plans`.

    Raises `UnsupportedError` when it uses a construct this runtime cannot run.
    """
    if case.layout is not None:
        if plans is None:
            raise ConfigError(f"case {case.id!r} runs from a plan, and no plans are given")
        spec = load_plan(
            plans.of(case),
            data=plans.data(case),
            options=options,
            adjoint=case.run_config.get("adjoint"),
        ).spec
        return spec if case.saveat is None else replace(spec, output_times=np.array(case.saveat))
    problem = toy_problem(case.run_config["model"])
    return build_run(problem, case.run_config, case.tspan, saveat=case.saveat, options=options)


def skipped_construct(case: Case, plans: Plans | None = None) -> str | None:
    """Return the construct for which this runtime skips a case, or `None` if it runs it."""
    try:
        build_case(case, plans=plans)
    except UnsupportedError as error:
        return error.construct
    return None


def load_expected(path: str | PathLike[str], suite: str) -> dict[str, str | None]:
    """Return what the checked-in list says of each case of a suite.

    `None` stands for a case that runs, and a string is the construct for which a case is
    skipped.
    """
    listed = json.loads(Path(path).read_text(encoding="utf-8"))[suite]
    expected: dict[str, str | None] = dict.fromkeys(listed["runs"])
    for construct, cases in listed["skipped"].items():
        expected |= dict.fromkeys(cases, construct)
    count = len(listed["runs"]) + sum(map(len, listed["skipped"].values()))
    if len(expected) != count:
        raise ConfigError(f"{path} lists a case of suite {suite!r} more than once")
    return expected
