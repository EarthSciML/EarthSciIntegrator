"""The m2 conformance suite: the toy problems again, with operators built from plans.

Each case is planned by the Rust planner when its test runs, and its result is compared with
that of the same case on hand-written operators, at the tolerance that cases.json gives.
"""

import json
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

import pytest

from earthsci_integrator import ConfigError
from earthsci_integrator.conformance import runner
from earthsci_integrator.conformance.cases import (
    Plans,
    Suite,
    build_case,
    load_cases,
    load_expected,
    skipped_construct,
)
from earthsci_integrator.conformance.checks import NOT_MADE, check_case
from planner import PLANNER, needs_compiler, needs_planner

SUITE = Suite("m2", Path(__file__).resolve().parents[2])
CASES = {case.id: case for case in load_cases(SUITE.cases)}
TOYS = {case.id: case for case in load_cases(Suite("m1", SUITE.repository).cases)}
EXPECTED = load_expected(SUITE.expected, SUITE.name)
RUNS = [case for case, construct in EXPECTED.items() if construct is None]
SKIPPED = [case for case, construct in EXPECTED.items() if construct is not None]


@pytest.fixture
def plans(tmp_path):
    return Plans(SUITE, tmp_path / "plans")


def test_every_case_is_listed():
    assert EXPECTED.keys() == CASES.keys()


@needs_compiler
@needs_planner
@pytest.mark.parametrize("name", SKIPPED)
def test_what_is_skipped(name, plans):
    """A failure here means conformance_expected.json needs the case under another heading."""
    plans.make(CASES[name], PLANNER)
    assert skipped_construct(CASES[name], plans) == EXPECTED[name]


@needs_compiler
@needs_planner
@pytest.mark.parametrize("name", RUNS)
def test_case(name, plans, tmp_path):
    case = CASES[name]
    if "data" in name and find_spec("earthsciio") is None:
        pytest.skip("earthsciio, which reads the case's data, is not installed")
    plans.make(case, PLANNER)
    if case.toy_case is not None:
        runner.run_case(TOYS[case.toy_case], tmp_path)
    runner.run_case(case, tmp_path, plans)
    path, _ = runner.result_paths(case, tmp_path)
    assert runner.schema_errors(path, SUITE.result_schema) == []

    outcomes = check_case(case, tmp_path, SUITE.references)
    listed = [check["check"] for check in case.checks]
    assert [outcome.check for outcome in outcomes] == [x for x in listed if x not in NOT_MADE]
    for outcome in outcomes:
        assert outcome.passed, outcome.message


@pytest.mark.parametrize(
    "error, other_steps, passed",
    [(0.0, False, True), (1e-3, False, False), (1e-9, True, True), (1e-3, True, False)],
)
def test_toy_equivalence(error, other_steps, passed, tmp_path):
    """The tolerance depends on whether both runs took the same steps."""
    case = CASES["m2.robertson.Rodas4.adaptive"]
    toy = runner.run_case(TOYS[case.toy_case], tmp_path)
    raw = json.loads((tmp_path / f"{case.toy_case}.json").read_text())
    raw["u"][-1][0] *= 1 + error
    (tmp_path / f"{case.id}.json").write_text(json.dumps(raw))
    tape = (tmp_path / f"{case.toy_case}.tape.jsonl").read_text()
    if other_steps:
        first = json.dumps(toy.tape.records[0].steps[1][1])
        assert first in tape
        tape = tape.replace(first, "0.125", 1)
    (tmp_path / f"{case.id}.tape.jsonl").write_text(tape)

    (outcome,) = check_case(case, tmp_path, SUITE.references)
    assert outcome.passed == passed, outcome.message

    (check,) = case.checks
    strict = replace(case, checks=({k: v for k, v in check.items() if "differ" not in k},))
    (outcome,) = check_case(strict, tmp_path, SUITE.references)
    assert outcome.passed == (passed and not other_steps)


def test_a_case_without_plans_is_refused(tmp_path, monkeypatch, capsys):
    with pytest.raises(ConfigError, match="no plans are given"):
        build_case(CASES[RUNS[0]])
    monkeypatch.chdir(SUITE.repository)
    with pytest.raises(SystemExit):
        runner.main(["run", "--suite", "m2", "--out", str(tmp_path)])
    assert "--plans" in capsys.readouterr().err


@needs_compiler
@needs_planner
def test_command_line(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(SUITE.repository)
    name = "m2.forced_decay.Heun.fixed"
    suite = ["--suite", "m2", "--plans", str(tmp_path / "plans"), "--only", name]
    out = ["--out", str(tmp_path / "out")]
    assert runner.main(["plan", *suite, "--planner", PLANNER]) == 0
    assert runner.main(["run", *suite, *out]) == 0
    assert "2 ran, 0 skipped, 0 failed" in capsys.readouterr().out
    assert runner.main(["check", *suite, *out]) == 0
    assert "toy_equivalence: the same steps" in capsys.readouterr().out
