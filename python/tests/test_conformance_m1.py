"""The m1 conformance suite: what runs, what is skipped and why, and the checks."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from earthsci_integrator import ConfigError, RunError, gradient, parse_schedule
from earthsci_integrator.conformance import adjoint_checks, checks, runner
from earthsci_integrator.conformance.cases import (
    Suite,
    build_case,
    load_cases,
    load_expected,
    skipped_construct,
)
from earthsci_integrator.conformance.checks import check_case, reason_not_made, with_step
from earthsci_integrator.schedule import SubcycleNode

SUITE = Suite("m1", Path(__file__).resolve().parents[2])
CASES = {case.id: case for case in load_cases(SUITE.cases)}
EXPECTED = load_expected(SUITE.expected, SUITE.name)
RUNS = [case for case, construct in EXPECTED.items() if construct is None]


@pytest.fixture
def in_repository(monkeypatch):
    """The command line finds the suite from the working directory."""
    monkeypatch.chdir(SUITE.repository)


@pytest.fixture
def without_subcycles(monkeypatch):
    """A runtime that refuses the subcycle node, and the list that says so."""
    refusal = (SubcycleNode, "the subcycle node", lambda node, _: True)
    monkeypatch.setattr(parse_schedule, "_NOT_SUPPORTED", (refusal, *parse_schedule._NOT_SUPPORTED))
    expected = {**EXPECTED, "advection_reaction.subcycle.fixed": "the subcycle node"}
    monkeypatch.setattr(runner, "load_expected", lambda *_: expected)
    return expected


def test_every_case_is_listed():
    assert EXPECTED.keys() == CASES.keys()


@pytest.mark.parametrize("case", CASES)
def test_what_runs_and_what_is_skipped(case):
    """A failure here means conformance_expected.json needs the case under another heading."""
    assert skipped_construct(CASES[case]) == EXPECTED.get(case, "a case that is not listed")


@pytest.mark.parametrize("case", RUNS)
def test_case(case, tmp_path):
    """The case's own checks, each at the tolerance that cases.json gives."""
    result = runner.run_case(CASES[case], tmp_path)
    path, tape = runner.result_paths(CASES[case], tmp_path)
    assert runner.schema_errors(path, SUITE.result_schema) == []
    steps = [json.loads(line).get("accepted", 0) for line in tape.read_text().splitlines()]
    assert sum(steps) == result.accepted

    outcomes = check_case(CASES[case], tmp_path, SUITE.references)
    listed = [check["check"] for check in CASES[case].checks]
    due = [name for name in listed if reason_not_made(CASES[case], name) is None]
    assert [outcome.check for outcome in outcomes] == due
    for outcome in outcomes:
        assert outcome.passed, outcome.message


GRADIENTS = {
    "advection_reaction.lie.gradient",
    "advection_reaction.strang.gradient",
    "advection_reaction.subcycle.fixed",
    "forced_decay.IMEXEuler.gradient",
    "forced_decay.Kvaerno3.gradient",
    "forced_decay.Rodas4.gradient",
    "forced_decay.Theta.gradient",
    "forced_decay.Tsit5.gradient",
    "photostationary_cells.Rosenbrock23.adaptive",
    "robertson.Rodas4.adaptive",
    "source_decay_map.sequence.fixed",
    "van_der_pol.stiff.Kvaerno4.adaptive",
    "van_der_pol.stiff.Rodas4.adaptive",
    "van_der_pol.stiff.Rodas5P.adaptive",
    "van_der_pol.stiff.Rosenbrock23.adaptive",
    "van_der_pol.stiff.TRBDF2.adaptive",
}
"""The cases that ask for a gradient. All of them get one."""


def test_which_gradients_are_made():
    asked = {name for name, case in CASES.items() if "adjoint" in case.run_config}
    assert asked == GRADIENTS
    for name in GRADIENTS:
        for check in ("dot_product", "fd_gradient"):
            assert reason_not_made(CASES[name], check) is None


@pytest.mark.parametrize("name", ["source_decay_map.sequence.fixed", "forced_decay.Heun.fixed"])
def test_a_result_with_a_gradient(name, tmp_path):
    """A result has one if its case asks for it."""
    path, _ = runner.result_paths(CASES[name], tmp_path)
    runner.run_case(CASES[name], tmp_path)
    result = json.loads(path.read_text())
    assert runner.schema_errors(path, SUITE.result_schema) == []
    assert ("gradient" in result) == ("functional" in result) == (name in GRADIENTS)


@pytest.mark.parametrize(
    ("wrt", "sizes"),
    [
        (["u0"], {"u0": 1}),
        (["params:r"], {"p": 1}),
        (["u0", "params:a"], {"u0": 1, "p": 1}),
    ],
)
def test_a_result_lists_only_the_derivatives_asked_for(wrt, sizes, tmp_path):
    case = CASES["source_decay_map.sequence.fixed"]
    adjoint = {**case.run_config["adjoint"], "wrt": wrt}
    case = replace(case, run_config={**case.run_config, "adjoint": adjoint})
    path, _ = runner.result_paths(case, tmp_path)
    runner.run_case(case, tmp_path)
    found = json.loads(path.read_text())["gradient"]
    assert {name: len(values) for name, values in found.items()} == sizes
    # The checks change the inputs asked for and no others.
    for outcome in check_case(case, tmp_path, ""):
        assert outcome.passed, outcome.message


@pytest.mark.parametrize("name", ["dot_product", "fd_gradient"])
def test_gradient_checks_can_fail(name, tmp_path, monkeypatch):
    """An error of one part in 10^5 in one derivative is found, and a derivative that is NaN."""
    case = CASES["source_decay_map.sequence.fixed"]
    check = next(check for check in case.checks if check["check"] == name)
    runner.run_case(case, tmp_path)

    def times(*factors):
        def changed(spec):
            made = gradient(spec)
            return replace(made, p=made.p * np.array(factors))

        return changed

    wrong = times(1.0, 1.0 + 1e-5), times(np.nan, 1.0), times(1.0, np.nan)
    for function in (gradient, *wrong):
        monkeypatch.setattr(checks, "gradient", function)
        (outcome,) = check_case(replace(case, checks=(check,)), tmp_path, "")
        assert outcome.passed == (function is gradient), outcome.message


@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize("side", ["left", "right"])
def test_no_bound_holds_for_a_sum_that_is_not_finite(side, bad):
    sums = {"left": [1.0, 2.0], "right": [np.array([1.0]), np.array([2.0])]}
    assert adjoint_checks._mismatch(**sums) == 0.0
    sums[side] = [*sums[side][:1], bad if side == "left" else np.array([bad])]
    assert adjoint_checks._mismatch(**sums) == np.inf


@pytest.mark.parametrize("number", [0, 1, -1])
def test_one_macro_step_whose_adjoint_is_nan(number, monkeypatch):
    """The check of the macro steps reports it wherever it is among them."""
    spec = build_case(CASES["source_decay_map.sequence.fixed"])
    made = gradient(spec)
    steps = adjoint_checks.dot_product_mismatch(spec, made).macro_steps
    assert steps > 2
    products, calls = adjoint_checks._times, []

    def with_nan(of, change):
        calls.append(of)
        found = products(of, change)
        # Each step has two, those of the state and of the parameters.
        return found * np.nan if len(calls) - 1 == 2 * (number % steps) else found

    monkeypatch.setattr(adjoint_checks, "_times", with_nan)
    mismatch = adjoint_checks.dot_product_mismatch(spec, made)
    assert mismatch.macro_step == np.inf and mismatch.whole_run <= 1e-12


@pytest.mark.parametrize("errors", [(np.nan, 1e-9), (1e-9, np.nan), (1e-9, np.inf)])
def test_the_best_error_of_differences_that_are_not_all_finite(errors):
    worst = adjoint_checks.DirectionError(direction="u0", errors=errors, directions=1)
    assert worst.smallest == np.inf


def write_states(case, u, directory):
    """Write the parts of a result file that the checks read."""
    reference = json.loads((SUITE.references / f"{case.id}.json").read_text())
    (directory / f"{case.id}.json").write_text(json.dumps({**reference, "u": u.tolist()}))


@pytest.mark.parametrize("name", ["reference", "invariant"])
def test_checks_of_states(name, tmp_path):
    """The reference result passes, and an error of ten times the tolerance does not."""
    case = CASES["robertson.Rodas4.adaptive"]
    check = next(check for check in case.checks if check["check"] == name)
    case = replace(case, checks=(check,))
    u = np.array(json.loads((SUITE.references / f"{case.id}.json").read_text())["u"])
    for error, passed in ((0.0, True), (10 * check["rtol"], False), (np.nan, False)):
        write_states(case, u * (1 + error * (np.arange(len(u)) == 2)[:, None]), tmp_path)
        (outcome,) = check_case(case, tmp_path, SUITE.references)
        assert outcome.passed == passed, outcome.message


def test_order_check_can_fail(tmp_path):
    case = CASES["forced_decay.Heun.fixed"]
    order = next(check for check in case.checks if check["check"] == "order")
    runner.run_case(case, tmp_path)
    (outcome,) = check_case(replace(case, checks=({**order, "expected": 3},)), tmp_path, "")
    assert not outcome.passed
    assert 1.7 < outcome.measured < 2.3


def test_replay_check_can_fail(tmp_path):
    case = CASES["advection_reaction.subcycle.fixed"]
    case = replace(case, checks=({"check": "replay"},))
    runner.run_case(case, tmp_path)

    def outcome():
        (made,) = check_case(case, tmp_path, "")
        return made.passed, made.message

    assert outcome()[0]
    result, tape = (tmp_path / f"{case.id}{end}" for end in (".json", ".tape.jsonl"))
    states, records = result.read_text(), tape.read_text()
    raw = json.loads(states)
    raw["u"][-1][0] = np.nextafter(raw["u"][-1][0], np.inf)  # one bit is enough
    result.write_text(json.dumps(raw))
    assert outcome() == (False, "the files are not those of this run")
    result.write_text(states)
    tape.write_text(records.replace('"path": "0"', '"path": "7"', 1))
    passed, message = outcome()
    assert not passed and "'7'" in message


def test_steps_of_an_order_check():
    config = CASES["advection_reaction.subcycle.fixed"].run_config
    leaves = with_step(config, "leaf", 0.25)["schedule"]["sequence"]
    assert [leaves[0]["subcycle"]["dt"], leaves[1]["dt"]] == [0.25, 0.25]
    macro = with_step(config, "macro", 0.25)
    assert macro["step"]["dt"] == 0.25
    assert macro["schedule"] == config["schedule"]


@pytest.mark.parametrize("flags", [[], ["--with-gradient"]])
def test_command_line(in_repository, without_subcycles, tmp_path, capsys, flags):
    runs, skipped = "forced_decay.Heun.fixed", "advection_reaction.subcycle.fixed"
    arguments = ["--suite", "m1", "--out", str(tmp_path / "out"), "--only", runs, skipped]

    assert runner.main(["check", *arguments]) == 1
    assert f"no {runs}.json and no {runs}.tape.jsonl" in capsys.readouterr().out

    assert runner.main(["run", *flags, *arguments]) == 0
    output = capsys.readouterr().out
    assert f"RAN      {runs}" in output
    assert f"SKIPPED  {skipped}: " in output
    assert "the subcycle node" in output
    assert "1 ran, 1 skipped, 0 failed" in output

    assert runner.main(["check", *arguments]) == 0
    assert "skipped for the subcycle node" in capsys.readouterr().out

    # A file that breaks the schema, and one for a case that is not run.
    result = tmp_path / "out" / f"{runs}.json"
    result.write_text(result.read_text().replace('"python"', '"someone"'))
    (tmp_path / "out" / f"{skipped}.json").write_text("{}")
    assert runner.main(["check", *arguments]) == 1
    output = capsys.readouterr().out
    assert "$.producer" in output
    assert "but has a result file" in output


def test_a_failed_case_leaves_no_files(in_repository, tmp_path, monkeypatch, capsys):
    name = "forced_decay.Heun.fixed"
    runner.run_case(CASES[name], tmp_path)

    def fail(*_):
        raise RunError("the state is not finite")

    monkeypatch.setattr(runner, "run", fail)
    assert runner.main(["run", "--suite", "m1", "--out", str(tmp_path), "--only", name]) == 1
    assert f"FAILED   {name}: RunError: the state is not finite" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []


def test_a_list_that_is_out_of_date(without_subcycles):
    runs, skipped = (
        CASES[name] for name in ("forced_decay.Heun.fixed", "advection_reaction.subcycle.fixed")
    )
    assert runner.expectation_error(runs, without_subcycles) is None
    assert "not in the list" in runner.expectation_error(runs, {})
    assert "runs, but" in runner.expectation_error(runs, {runs.id: "the solve node"})
    assert "is skipped for the subcycle node" in runner.expectation_error(
        skipped, {skipped.id: None}
    )


def test_unknown_case_and_no_checkout(in_repository, tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        runner.main(["run", "--suite", "m1", "--out", str(tmp_path), "--only", "nothing"])
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ConfigError, match="inside a checkout"):
        Suite.find("m1")
