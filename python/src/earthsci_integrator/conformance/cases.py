"""The conformance cases, read from a suite's cases.json."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any

from ..errors import ConfigError, UnsupportedError
from ..operators.toy import toy_problem
from ..parse_schedule import build_run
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
            f"no tests/conformance/{name}/cases.json here or in a parent directory: "
            "run the conformance suite inside a checkout of the repository"
        )

    @property
    def cases(self) -> Path:
        return self.repository / "tests" / "conformance" / self.name / "cases.json"

    @property
    def references(self) -> Path:
        """The directory of the checked-in reference results."""
        return self.cases.parent / "reference"

    @property
    def result_schema(self) -> Path:
        return self.repository / "spec" / "schemas" / "result.schema.json"

    @property
    def expected(self) -> Path:
        """The list of what this runtime runs and skips."""
        return self.repository / "python" / "tests" / "conformance_expected.json"


def load_cases(path: str | PathLike[str]) -> tuple[Case, ...]:
    """Return the cases of a cases.json, in its order."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    return tuple(
        Case(
            id=raw["id"],
            run_config=raw["run_config"],
            tspan=tuple(raw["tspan"]),
            saveat=tuple(raw["saveat"]) if "saveat" in raw else None,
            checks=tuple(raw["checks"]),
        )
        for raw in document["cases"]
    )


def build_case(case: Case, *, options: RunOptions | None = None) -> RunSpec:
    """Return the run of a case.

    Raises `UnsupportedError` when its schedule uses a construct this runtime cannot run.
    """
    problem = toy_problem(case.run_config["model"])
    return build_run(problem, case.run_config, case.tspan, saveat=case.saveat, options=options)


def skipped_construct(case: Case) -> str | None:
    """Return the construct for which this runtime skips a case, or `None` if it runs it."""
    try:
        build_case(case)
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
