"""The parts in which CI runs the tests hold every test file once."""

import subprocess
import sys
from itertools import chain

import pytest

import shards
from shards import TESTS, divide, reported_seconds


@pytest.mark.parametrize("count", range(1, 9))
def test_every_file_is_in_one_part(count):
    """The files that the command prints, against those in the directory now."""
    printed = [
        subprocess.run(
            [sys.executable, "tests/shards.py", "files", str(index), str(count)],
            cwd=TESTS.parent,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.split()
        for index in range(count)
    ]
    assert all(printed)
    present = sorted(
        path.relative_to(TESTS.parent).as_posix()
        for path in set(TESTS.rglob("test_*.py")) | set(TESTS.rglob("*_test.py"))
        if path.is_file()
    )
    assert sorted(chain(*printed)) == present


def test_nested_files_matching_either_or_both_patterns(tmp_path, monkeypatch):
    tests = tmp_path / "tests"
    nested = tests / "nested"
    nested.mkdir(parents=True)
    for name in ("planner_test.py", "test_solver.py", "test_both_test.py", "helper.py"):
        (nested / name).touch()
    monkeypatch.setattr(shards, "TESTS", tests)
    assert shards.all_files() == [
        "tests/nested/planner_test.py",
        "tests/nested/test_both_test.py",
        "tests/nested/test_solver.py",
    ]


def test_there_is_no_part_past_the_last():
    command = [sys.executable, str(TESTS / "shards.py"), "files", "3", "3"]
    ran = subprocess.run(command, capture_output=True, text=True)
    assert ran.returncode != 0
    assert "there is no part 3 of 3" in ran.stderr


def test_the_parts_are_about_equal():
    seconds = {"a": 6.0, "b": 5.0, "c": 4.0, "d": 3.0, "e": 2.0}
    assert divide(seconds, seconds, 2) == [["a", "d", "e"], ["b", "c"]]


def test_a_file_without_a_record_counts_as_an_average_one():
    """5 seconds here. A file that is recorded and gone is in no part."""
    seconds = {"long": 9.0, "short": 1.0, "gone": 5.0}
    assert divide(["long", "new", "short"], seconds, 2) == [["long"], ["new", "short"]]


def test_the_durations_of_a_report(tmp_path):
    """The tests of a file are added up."""
    (tmp_path / "report.xml").write_text(
        '<testsuites><testsuite name="pytest">'
        '<testcase classname="tests.test_b" name="x" time="1.5"/>'
        '<testcase classname="tests.test_a" name="x" time="2.0"/>'
        '<testcase classname="tests.test_b" name="y" time="0.25"/>'
        "</testsuite></testsuites>"
    )
    assert reported_seconds([tmp_path / "report.xml"]) == {
        "tests/test_a.py": 2.0,
        "tests/test_b.py": 1.8,
    }
