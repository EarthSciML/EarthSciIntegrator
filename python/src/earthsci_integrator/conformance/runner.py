"""Runs conformance cases and reports their checks."""

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from os import PathLike
from pathlib import Path
from typing import get_args

import numpy as np
from jsonschema import Draft202012Validator

from ..adjoint import Gradient, gradient
from ..adjoint.objective import adjoint_of, differentiated
from ..errors import ConfigError, IntegratorError, RunError, UnsupportedError
from ..host.driver import run
from ..host.results import ForwardRun, write_result
from ..host.streams import discard
from ..host.tape import write_tape
from ..problem import Rounding, RunSpec
from .cases import (
    ROUNDING,
    Case,
    Plans,
    Suite,
    build_case,
    load_cases,
    load_expected,
    load_suite,
    recording,
    skipped_construct,
)
from .checks import check_case, configuration_path, gradient_refusal, reason_not_made


def result_paths(case: Case, out: str | PathLike[str]) -> tuple[Path, Path]:
    """Return the paths of a case's result file and its tape in the directory `out`."""
    return Path(out) / f"{case.id}.json", Path(out) / f"{case.id}.tape.jsonl"


def run_case(
    case: Case,
    out: str | PathLike[str],
    plans: Plans | None = None,
    rounding: Rounding = ROUNDING,
) -> ForwardRun:
    """Run a case and write `<case id>.json` and its tape to the directory `out`.

    The schema of a result file has no place for the device and the `rounding`
    (spec/device.md §14.2), so they are in a file beside it, `configuration_path`.

    The result of a case that asks for a gradient has the functional and its gradient, if this
    runtime implements the adjoint.

    Files that an earlier run left for the case are removed first, so that none is there
    after a case that is skipped or fails. A run that fails raises `RunError`.
    """
    result_path, tape_path = result_paths(case, out)
    configuration = configuration_path(case, out)
    for path in (result_path, tape_path, configuration):
        path.unlink(missing_ok=True)
    spec, made = build_case(case, options=recording(case, rounding), plans=plans), None
    for sink in spec.config.output.sinks if spec.config.output is not None else ():
        discard(sink)
    if spec.config.adjoint is not None and gradient_refusal(spec) is None:
        made = gradient(spec)
    result = run(spec) if made is None else made.run
    if result.failure is not None:
        raise RunError(result.failure.message)
    tape = result.tape
    if tape is None:
        raise RunError("the run kept no tape")
    result_path.parent.mkdir(parents=True, exist_ok=True)
    columns: np.ndarray | slice = slice(None)
    if case.layout is not None:
        columns = np.concatenate([spec.problem.layout.positions(name) for name in case.layout])
        result = replace(result, states=result.states[:, columns])
    derivative = None
    if made is not None:
        u0 = None if made.u0 is None else made.u0[columns]
        derivative = made.functional, {"u0": u0, "p": _matched(made, spec, case)}
    write_result(result, case.id, result_path, derivative=derivative)
    write_tape(tape, tape_path)
    computed = {"case": case.id, "device": result.device, "rounding": result.rounding}
    configuration.write_text(json.dumps(computed) + "\n", encoding="utf-8")
    return result


def _matched(made: Gradient, spec: RunSpec, case: Case) -> np.ndarray | None:
    """Return the derivatives by the parameters that `adjoint.wrt` matches, and no others.

    Those of a plan are in the order of the case's parameters, without those that a
    hand-written problem has not.
    """
    if made.p is None:
        return None
    _, matched = differentiated(adjoint_of(spec), spec.problem)
    order = list(range(made.p.size))
    if case.parameters is not None:
        names = [name.rpartition(".")[2] for name in spec.problem.param_names]
        if any(names.count(name) != 1 for name in case.parameters):
            raise ConfigError(f"the plan of case {case.id!r} has the parameters {names}")
        order = [names.index(name) for name in case.parameters]
    return made.p[[i for i in order if matched[i]]]


def run_cases(
    cases: Sequence[Case], out: Path, plans: Plans | None = None, rounding: Rounding = ROUNDING
) -> int:
    """Run cases, print what became of each, and return the exit status."""
    counts = Counter[str]()
    for case in cases:
        try:
            result = run_case(case, out, plans, rounding)
            outcome, detail = (
                "RAN",
                (
                    f"accepted {result.accepted}, rejected {result.rejected}, "
                    f"on {result.device} with {result.rounding} rounding"
                ),
            )
        except UnsupportedError as error:
            outcome, detail = "SKIPPED", str(error)
        except IntegratorError as error:
            outcome, detail = "FAILED", f"{type(error).__name__}: {error}"
        counts[outcome] += 1
        print(f"{outcome:8} {case.id}: {detail}")
    print(f"\n{counts['RAN']} ran, {counts['SKIPPED']} skipped, {counts['FAILED']} failed")
    return 1 if counts["FAILED"] else 0


def schema_errors(path: Path, schema: Path) -> list[str]:
    """Return what a result file breaks of the result schema."""
    validator = Draft202012Validator(json.loads(schema.read_text(encoding="utf-8")))
    result = json.loads(path.read_text(encoding="utf-8"))
    return [f"{error.json_path}: {error.message}" for error in validator.iter_errors(result)]


def expectation_error(
    case: Case, expected: dict[str, str | None], plans: Plans | None = None
) -> str | None:
    """Return how a case differs from the checked-in list, or `None` if it does not."""

    def described(construct: str | None) -> str:
        return "runs" if construct is None else f"is skipped for {construct}"

    if case.id not in expected:
        return "is not in the list of expected cases"
    now = skipped_construct(case, plans)
    if now == expected[case.id]:
        return None
    return (
        f"{described(now)}, but the list of expected cases says it {described(expected[case.id])}"
    )


def check_cases(suite: Suite, cases: Sequence[Case], out: Path, plans: Plans | None = None) -> int:
    """Check the files of cases, print each check, and return the exit status."""
    expected = load_expected(suite.expected, suite.name)
    failed = 0

    def report(passed: bool, case: Case, message: str) -> None:
        nonlocal failed
        failed += not passed
        print(f"{'pass' if passed else 'FAIL'}  {case.id}: {message}")

    for case in cases:
        if (difference := expectation_error(case, expected, plans)) is not None:
            report(False, case, difference)
            continue
        result_path, tape_path = result_paths(case, out)
        construct = expected[case.id]
        if construct is not None:
            stray = result_path.exists()
            report(not stray, case, f"skipped for {construct}" + ", but has a result file" * stray)
            continue
        files = result_path, tape_path, configuration_path(case, out)
        if missing := [path.name for path in files if not path.exists()]:
            report(False, case, f"no {' and no '.join(missing)} in {out}")
            continue
        if errors := schema_errors(result_path, suite.result_schema):
            report(False, case, "; ".join(errors))
            continue
        report(True, case, "the result file fits its schema")
        try:
            for outcome in check_case(case, out, suite.references, plans):
                report(outcome.passed, case, f"{outcome.check}: {outcome.message}")
        except IntegratorError as error:
            report(False, case, f"{type(error).__name__}: {error}")
        for name in (check["check"] for check in case.checks):
            if (reason := reason_not_made(case, name, plans)) is not None:
                print(f"left  {case.id}: {name}: {reason}")
    print(f"\n{len(cases)} cases, {failed} failures")
    return 1 if failed else 0


def main(arguments: Sequence[str] | None = None) -> int:
    """Run the command line and return its exit status.

    `plan --suite NAME --plans DIR --planner PROGRAM [--only ID ...]` makes the plans of the
    suite whose cases run from plans.
    `run --suite NAME --out DIR [--only ID ...] [--rounding HOW]` runs cases and writes their
    files. `check --suite NAME --out DIR [--only ID ...]` makes their checks on those files, and
    compares what runs and what is skipped with the checked-in list. What it runs again has
    the rounding of the files. For suites m2 and output, both
    take the plans with `--plans DIR`, and `run` also runs the cases of suite m1 that the
    checks compare with. Each command returns 1 when a case fails.
    """
    parser = argparse.ArgumentParser(
        prog="python -m earthsci_integrator.conformance",
        description="Run the conformance cases, inside a checkout of the repository.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("plan", "make the plans that the cases run from, with the Rust planner"),
        ("run", "run cases and write their result files and tapes"),
        ("check", "check the files that `run` wrote"),
    ):
        command = commands.add_parser(name, help=text, description=text)
        with_plans = name == "plan"
        command.add_argument("--suite", choices=["m1", "m2", "output"], required=True)
        command.add_argument("--plans", type=Path, required=with_plans, metavar="DIR")
        if with_plans:
            command.add_argument("--planner", type=Path, required=True, metavar="PROGRAM")
        else:
            command.add_argument("--out", type=Path, required=True, metavar="DIR")
        if name == "run":
            command.add_argument(
                "--rounding",
                choices=get_args(Rounding.__value__),
                default=ROUNDING,
                help="RunOptions.rounding (default: %(default)s)",
            )
            command.add_argument(
                "--with-gradient", action="store_true", help="deprecated, gradients are automatic"
            )
        command.add_argument("--only", nargs="+", metavar="CASE", help="the ids of some cases")
    options = parser.parse_args(arguments)
    suite = Suite.find(options.suite)
    cases = load_suite(suite)
    if options.only is not None:
        if unknown := sorted(set(options.only) - {case.id for case in cases}):
            parser.error(f"suite {suite.name} has no case {', '.join(unknown)}")
        cases = tuple(case for case in cases if case.id in options.only)
    if suite.name != "m1" and options.plans is None:
        parser.error(
            f"the cases of suite {suite.name} run from plans: give their directory with --plans"
        )
    plans = None if options.plans is None else Plans(suite, options.plans)
    if options.command == "plan":
        assert plans is not None
        for case in cases:
            plans.make(case, options.planner)
        return 0
    if options.command == "run":
        toys = {case.toy_case for case in cases}
        compared = load_cases(Suite("m1", suite.repository).cases) if any(toys) else ()
        cases = (*(case for case in compared if case.id in toys), *cases)
        return run_cases(cases, options.out, plans, options.rounding)
    return check_cases(suite, cases, options.out, plans)
