"""Runs conformance cases and reports their checks."""

from collections.abc import Sequence
from os import PathLike

from ..errors import UnsupportedError
from ..host.results import ForwardRun
from .cases import Case


def run_case(case: Case, out: str | PathLike[str]) -> ForwardRun:
    """Run a case and write `<case id>.json` and its tape to the directory `out`."""
    raise UnsupportedError("running a conformance case")


def main(arguments: Sequence[str] | None = None) -> int:
    """Run the command line and return its exit status.

    `run --suite NAME --out DIR [--only ID ...]` runs cases and writes their files.
    `check --suite NAME --out DIR [--only ID ...]` makes their checks on those files.
    Either returns 1 when a case fails.
    """
    raise UnsupportedError("the conformance runner")
