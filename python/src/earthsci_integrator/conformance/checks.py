"""The checks a conformance case lists (spec/toy-problems.md §2.1)."""

import copy
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cache
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np

from ..adjoint import Gradient, gradient, prepare
from ..errors import ReplayMismatchError, RunError, UnsupportedError
from ..host.driver import run
from ..host.replay import Spans, replay
from ..host.results import ForwardRun
from ..host.tape import LeafRecord, read_tape
from ..operators.toy import toy_problem
from ..problem import Rounding, RunOptions, RunSpec
from .adjoint_checks import dot_product_mismatch, finite_difference_error
from .agreement import replay_agreement
from .cases import ROUNDING, Case, Plans, build_case, recording
from .output import ATOL, stream_errors

NOT_MADE = {
    "oracle": "made by the Julia runtime only",
    "reverse_diff": "made by the Julia runtime only",
    "cross_language": "made by tests/conformance/m1/compare_results.py",
}
"""The checks that `check_case` makes for no case, and why."""


def configuration_path(case: Case, out: str | PathLike[str]) -> Path:
    """Return the path of the file that says what computed a case's result file."""
    return Path(out) / f"{case.id}.configuration.jsonl"


def rounding_of(case: Case, results: str | PathLike[str]) -> Rounding:
    """Return the rounding of a case's files, by default that of the conformance cases."""
    path = configuration_path(case, results)
    return json.loads(path.read_text("utf-8"))["rounding"] if path.exists() else ROUNDING


def reason_not_made(case: Case, check: str, plans: Plans | None = None) -> str | None:
    """Return why `check_case` leaves out a check of a case, or `None` if it makes it."""
    if check in ("dot_product", "fd_gradient"):
        return gradient_refusal(build_case(case, plans=plans))
    return NOT_MADE.get(check)


def gradient_refusal(spec: RunSpec) -> str | None:
    """Return what keeps this runtime from the gradient of a run, or `None` if nothing does."""
    try:
        prepare(spec)
    except UnsupportedError as error:
        return str(error)
    return None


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
    case: Case,
    results: str | PathLike[str],
    references: str | PathLike[str],
    plans: Plans | None = None,
) -> tuple[CheckResult, ...]:
    """Make every check of a case that `reason_not_made` gives no reason to leave out.

    `results` is the directory `run_case` wrote to, and `references` holds the suite's
    checked-in reference results. An `order` check runs the case again at each of its step
    sizes, with the rounding of its files, and the `toy_equivalence` and `toy_gradient` checks read the files of the case they
    name from `results`.
    """
    result = read_result(Path(results) / f"{case.id}.json")
    outcomes = []
    rounding = rounding_of(case, results)
    options = RunOptions(rounding=rounding)
    spec = cache(lambda: build_case(case, options=options, plans=plans))
    made = cache(lambda: gradient(spec()))
    for check in case.checks:
        if reason_not_made(case, check["check"], plans) is not None:
            continue
        match check["check"]:
            case "order":
                outcomes.append(_order(case, check, Path(references), options))
            case "invariant":
                outcomes.append(_invariant(case, result, check["rtol"]))
            case "exact_discrete":
                outcomes.append(_exact_discrete(case, result, check["rtol"]))
            case "replay":
                outcomes.append(
                    _replay(case, result, Path(results) / f"{case.id}.tape.jsonl", rounding)
                )
            case "reference":
                reference = read_result(Path(references) / f"{case.id}.json")
                outcomes.append(_reference(case, result, reference, check["rtol"]))
            case "toy_equivalence":
                outcomes.append(_toy_equivalence(case, check, Path(results)))
            case "output_streams":
                assert plans is not None
                plan, expected = plans.of(case) / "plan.json", Path(references) / "expected.json"
                outcomes.append(_output_streams(case, spec(), plan, expected))
            case "toy_gradient":
                outcomes.append(_toy_gradient(case, check, Path(results)))
            case "dot_product":
                outcomes.append(_dot_product(case, spec(), made(), check["rtol"]))
            case "fd_gradient":
                outcomes.append(_fd_gradient(case, spec(), made(), check))
            case name:
                raise ValueError(f"case {case.id!r}: unknown check {name!r}")
    return tuple(outcomes)


@dataclass(frozen=True, eq=False)
class ResultFile:
    """What a result file holds (spec/toy-problems.md §3)."""

    t: np.ndarray
    u: np.ndarray
    derivative: Mapping[str, np.ndarray]
    """The functional, and its gradient with respect to `u0` and `p`. Empty without them."""


def read_result(path: Path) -> ResultFile:
    """Read a result file that any producer wrote."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    derivative = {}
    if "functional" in raw:
        derivative = {"functional": raw["functional"], **raw["gradient"]}
    return ResultFile(
        np.array(raw["t"], dtype=float),
        np.array(raw["u"], dtype=float),
        {name: np.array(value, dtype=float) for name, value in derivative.items()},
    )


def _within(case: Case, check: str, measured: float, rtol: float, what: str) -> CheckResult:
    return CheckResult(
        case=case.id,
        check=check,
        passed=measured <= rtol,  # a NaN fails
        measured=measured,
        threshold=rtol,
        message=f"{what} {measured:.3g} (rtol {rtol:g})",
    )


def forced_decay_exact(u0: float, p: np.ndarray, t: float) -> float:
    """Return the solution of `forced_decay` at `t` from `u0` at 0."""
    k, omega = p

    def particular(t: float) -> float:
        return (k * math.sin(omega * t) - omega * math.cos(omega * t)) / (k**2 + omega**2)

    return (u0 - particular(0.0)) * math.exp(-k * t) + particular(t)


def with_step(run_config: Mapping[str, Any], vary: str, dt: float) -> dict[str, Any]:
    """Return a run configuration with every leaf's step, or the macro step, set to `dt`."""
    config = copy.deepcopy(dict(run_config))
    if vary == "macro":
        config["step"]["dt"] = dt
        return config

    def set_leaves(node: dict[str, Any]) -> None:
        if "leaf" in node:
            node["dt"] = dt
        for kind in ("sequence", "strang"):
            for child in node.get(kind, ()):
                set_leaves(child)
        for kind in ("subcycle", "every"):
            if kind in node:
                set_leaves(node[kind])

    set_leaves(config["schedule"])
    return config


def _order(
    case: Case, check: Mapping[str, Any], references: Path, options: RunOptions
) -> CheckResult:
    if check.get("against", "exact") == "exact":
        problem = toy_problem(case.run_config["model"])
        if problem.name != "forced_decay":
            raise ValueError(f"case {case.id!r}: {problem.name} has no exact solution")
        end = np.array([forced_decay_exact(problem.u0[0], problem.p, case.tspan[1])])
    else:
        end = read_result(references / f"{case.id}.json").u[-1]
    errors = []
    for dt in check["dts"]:
        varied = replace(case, run_config=with_step(case.run_config, check["vary"], dt))
        result = run(build_case(varied, options=options))
        if result.failure is not None:
            raise RunError(f"case {case.id!r} with dt {dt}: {result.failure.message}")
        errors.append(np.max(np.abs(result.final_state - end)))
    slope = float(np.polyfit(np.log(check["dts"]), np.log(errors), 1)[0])
    threshold = check["expected"] - 0.3
    listed = ", ".join(f"{error:.3g}" for error in errors)
    return CheckResult(
        case=case.id,
        check="order",
        passed=slope >= threshold,
        measured=slope,
        threshold=threshold,
        message=f"observed order {slope:.3f} (at least {threshold:.2f}); errors {listed}",
    )


def _invariant(case: Case, result: ResultFile, rtol: float) -> CheckResult:
    problem = toy_problem(case.run_config["model"])
    if not problem.invariants:
        raise ValueError(f"case {case.id!r}: {problem.name} has no invariants")
    values = problem.invariant_values(result.u)
    start = problem.invariant_values(problem.u0)
    drift = float(np.max(np.abs(values - start) / np.abs(start)))
    return _within(case, "invariant", drift, rtol, "largest relative drift")


def _exact_discrete(case: Case, result: ResultFile, rtol: float) -> CheckResult:
    problem = toy_problem(case.run_config["model"])
    if problem.name != "source_decay_map":
        raise ValueError(f"case {case.id!r}: {problem.name} has no exact discrete solution")
    (t0, tf), dt = case.tspan, case.run_config["step"]["dt"]
    (a, r), exact = problem.p, float(problem.u0[0])
    for _ in range(round((tf - t0) / dt)):
        exact = (exact + a * dt) * math.exp(-r * dt)
    error = float(abs(result.u[-1, 0] - exact) / abs(exact))
    return _within(case, "exact_discrete", error, rtol, "relative error of the end state")


def _accepted_steps(tape: Path) -> list[tuple[float, float]]:
    """Return the start and the size of each accepted step of a run, in order."""
    records = read_tape(tape).records
    return [step for record in records if isinstance(record, LeafRecord) for step in record.steps]


def _toy_equivalence(case: Case, check: Mapping[str, Any], results: Path) -> CheckResult:
    """Compare a run from a plan with the run of the same case on hand-written operators."""
    ids = (case.id, check["against"])
    made, toy = (read_result(results / f"{name}.json") for name in ids)
    steps, toy_steps = (_accepted_steps(results / f"{name}.tape.jsonl") for name in ids)
    rtol = check["rtol"] if steps == toy_steps else check.get("rtol_steps_differ")
    problem = None
    if rtol is None:
        problem = f"the steps differ ({len(steps)} from the plan, {len(toy_steps)} without it)"
    elif not np.array_equal(made.t, toy.t) or made.u.shape != toy.u.shape:
        problem = "the output times or the numbers of states differ"
    if problem is not None or rtol is None:
        return CheckResult(
            case=case.id,
            check="toy_equivalence",
            passed=False,
            measured=None,
            threshold=rtol,
            message=str(problem),
        )
    largest = np.maximum(np.max(np.abs(made.u), axis=0), np.max(np.abs(toy.u), axis=0))
    difference = float(np.max(np.abs(made.u - toy.u) / np.where(largest > 0, largest, 1.0)))
    what = "the same steps" if steps == toy_steps else "different steps"
    return _within(case, "toy_equivalence", difference, rtol, f"{what}, largest scaled difference")


def _toy_gradient(case: Case, check: Mapping[str, Any], results: Path) -> CheckResult:
    """Compare the gradient of a planned run with that of the case on hand-written operators.

    Each vector is compared relative to its largest element, as implementations are
    (spec/toy-problems.md §2.1).
    """
    ids = (case.id, check["against"])
    made, toy = (read_result(results / f"{name}.json").derivative for name in ids)
    steps, toy_steps = (_accepted_steps(results / f"{name}.tape.jsonl") for name in ids)
    rtol = check["rtol"] if steps == toy_steps else check.get("rtol_steps_differ", check["rtol"])
    difference = float("inf")
    if made and {k: v.shape for k, v in made.items()} == {k: v.shape for k, v in toy.items()}:
        largest = {name: np.max(np.abs([made[name], toy[name]])) or 1.0 for name in made}
        difference = float(
            np.max([np.max(np.abs(made[name] - toy[name])) / largest[name] for name in made])
        )
    return _within(case, "toy_gradient", difference, rtol, "largest scaled difference")


def _reference(case: Case, result: ResultFile, reference: ResultFile, rtol: float) -> CheckResult:
    if not np.array_equal(result.t, reference.t):
        return CheckResult(
            case=case.id,
            check="reference",
            passed=False,
            measured=None,
            threshold=rtol,
            message=f"output times {result.t.tolist()}, reference {reference.t.tolist()}",
        )
    largest = np.max(np.abs(reference.u), axis=0)
    scale = np.where(largest > 0, largest, 1.0)
    difference = float(np.max(np.abs(result.u - reference.u) / scale))
    return _within(case, "reference", difference, rtol, "largest scaled difference")


def _output_streams(case: Case, spec: RunSpec, plan: Path, expected: Path) -> CheckResult:
    """The stores of the case's streams against the values and names that `expected` has."""
    assert spec.config.output is not None
    errors = stream_errors(spec.config.output.sinks, plan, expected)
    return CheckResult(
        case=case.id,
        check="output_streams",
        passed=not errors,
        measured=None,
        threshold=None,
        message="; ".join(errors) or f"every record is within {ATOL} of its value",
    )


def _dot_product(case: Case, spec: RunSpec, made: Gradient, rtol: float) -> CheckResult:
    found = dot_product_mismatch(spec, made)
    worst = max(found.macro_step, found.whole_run)
    what = (
        f"over {found.macro_steps} macro steps {found.macro_step:.3g} and for the whole run "
        f"{found.whole_run:.3g}; largest relative mismatch"
    )
    return _within(case, "dot_product", worst, rtol, what)


def _fd_gradient(
    case: Case, spec: RunSpec, made: Gradient, check: Mapping[str, Any]
) -> CheckResult:
    found = finite_difference_error(spec, made, check["epsilons"])
    listed = ", ".join(f"{error:.3g}" for error in found.errors)
    what = (
        f"worst of {found.directions} directions {found.direction}, over the epsilons {listed}; "
        "relative error at the best"
    )
    return _within(case, "fd_gradient", found.smallest, check["rtol"], what)


def _replay(case: Case, result: ResultFile, tape_file: Path, rounding: Rounding) -> CheckResult:
    """Compare a run with its replay, and with what follows from its checkpoints.

    The replay of the tape file is another program than the run, so its states are compared at
    the tolerance of spec/device.md §15. The rest is the program of the run once more, and must
    be equal bit for bit: the files and a run made now, and the rest of the run from each of up
    to five checkpoints with the controllers on.
    """
    spec = build_case(case, options=recording(case, rounding))
    forward, tape = run(spec), read_tape(tape_file)
    count = len(forward.checkpoints)
    inner = np.unique(np.linspace(1, count - 2, min(5, count - 2)).round().astype(int))
    differences, found = [], ""
    if not (np.array_equal(forward.states, result.u) and forward.tape == tape):
        differences.append("the files are not those of this run")
    try:
        agreement = replay_agreement(forward, replay(spec, tape))
        differences += [f"in the replay, {problem}" for problem in agreement.problems]
        assert forward.accepted_states is not None
        found = (
            f"{forward.accepted_states.shape[0]} accepted states agree to "
            f"{agreement.largest:.3g} (rtol {agreement.rtol:g})"
        )
    except ReplayMismatchError as error:
        differences.append(str(error))
    if count > 2:
        spans = Spans(spec)
        for start in inner.tolist():
            if not _same_rest(spans.run(forward.checkpoints[start]), forward, start):
                differences.append(f"the run from checkpoint {start} differs")
    return CheckResult(
        case=case.id,
        check="replay",
        passed=not differences,
        measured=None,
        threshold=None,
        message="; ".join(differences)
        or f"{found}, and what follows from {inner.size} checkpoints is equal bit for bit",
    )


def _same_rest(rest: ForwardRun, whole: ForwardRun, start: int) -> bool:
    """Whether `rest` is what `whole` did from its checkpoint `start` on, bit for bit."""
    if rest.tape is None or whole.tape is None or len(rest.tape.records) == 0:
        return False
    records = len(rest.tape.records)
    outputs = rest.states.shape[0] - 1
    return (
        rest.succeeded
        and rest.tape.records == whole.tape.records[-records:]
        and np.array_equal(rest.states[1:], whole.states[whole.states.shape[0] - outputs :])
        and len(rest.checkpoints) == len(whole.checkpoints) - start
        and all(
            (a.macro_index, a.t) == (b.macro_index, b.t)
            and all(
                np.array_equal(getattr(a, name), getattr(b, name))
                for name in ("u", "p", "integrals")
            )
            for a, b in zip(rest.checkpoints, whole.checkpoints[start:], strict=True)
        )
    )
