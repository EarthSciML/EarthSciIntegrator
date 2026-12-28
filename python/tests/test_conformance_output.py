"""The output conformance suite: the plan whose streams every host runtime writes and checks.

Each runtime compares its own stores with `tests/conformance/output/expected.json`, within
the absolute tolerance of `earthsci_integrator.conformance.output.ATOL`.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from earthsci_integrator.conformance import runner
from earthsci_integrator.conformance.cases import Plans, Suite, load_cases, load_expected
from planner import PLANNER, needs_compiler, needs_planner
from run_files import needs_writer

SUITE = Suite("output", Path(__file__).resolve().parents[2])
NAME = "output.zarr"


def test_every_case_is_listed():
    assert load_expected(SUITE.expected, SUITE.name) == {NAME: None}
    assert [case.id for case in load_cases(SUITE.cases)] == [NAME]


@needs_writer
@needs_compiler
@needs_planner
def test_command_line(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(SUITE.repository)
    suite = ["--suite", "output", "--plans", str(tmp_path / "plans")]
    out = ["--out", str(tmp_path / "out")]
    assert runner.main(["plan", *suite, "--planner", PLANNER]) == 0
    # The second time replaces the streams of the first.
    for _ in range(2):
        assert runner.main(["run", *suite, *out]) == 0
        assert "1 ran, 0 skipped, 0 failed" in capsys.readouterr().out
    assert runner.main(["check", *suite, *out]) == 0
    assert "every record is within 1e-12" in capsys.readouterr().out
    # stream_only keeps the first state and the last in memory.
    result = json.loads((tmp_path / "out" / f"{NAME}.json").read_text())
    np.testing.assert_array_equal(result["t"], [0.0, 0.3])

    import zarr

    field = zarr.open_group(tmp_path / "plans" / "results.zarr" / "grids" / "air")["Air.T"]
    field[2, 1, 0] += 1e-6
    assert runner.main(["check", *suite, *out]) == 1
    assert "Air.T at t = 0.2 is off by" in capsys.readouterr().out


def test_plans_are_required(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(SUITE.repository)
    with pytest.raises(SystemExit):
        runner.main(["run", "--suite", "output", "--out", str(tmp_path)])
    assert "--plans" in capsys.readouterr().err


def test_the_directory_of_plans(tmp_path):
    (case,) = load_cases(SUITE.cases)
    assert Plans(SUITE, tmp_path).of(case) == tmp_path / NAME
    assert case.tspan == (0.0, 0.3)
