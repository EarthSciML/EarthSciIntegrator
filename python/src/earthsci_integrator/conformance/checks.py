"""The checks a conformance case lists (spec/toy-problems.md §2.1)."""

from dataclasses import dataclass
from os import PathLike

from ..errors import UnsupportedError
from .cases import Case


@dataclass(frozen=True, kw_only=True)
class CheckResult:
    """The outcome of one check of one case."""

    case: str
    check: str
    passed: bool
    measured: float | None
    """The quantity compared with `threshold`, when there is one."""
    threshold: float | None
    message: str


def check_case(
    case: Case, results: str | PathLike[str], references: str | PathLike[str]
) -> tuple[CheckResult, ...]:
    """Make every check of a case that this runtime makes.

    `results` is the directory `run_case` wrote to, and `references` holds the suite's
    checked-in reference results. A check that compares runtimes, or that only another
    runtime makes, is left out.
    """
    raise UnsupportedError("conformance checks")
