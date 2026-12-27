"""With `EARTHSCI_SKIPS_FAIL`, a test that is skipped fails."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

SKIPPING = """
import pytest

@pytest.mark.skipif(True, reason="something is not installed")
def test_marked():
    pass

def test_inside():
    pytest.skip("something is not installed")

@pytest.mark.parametrize("case", [])
def test_of_no_cases(case):
    pass

@pytest.mark.xfail(strict=True)
def test_known_to_fail():
    raise ValueError

def test_passing():
    pass
"""


def outcome(directory, setting):
    """The last line that pytest prints for the tests in a directory, and its exit status."""
    environment = {
        **{name: value for name, value in os.environ.items() if not name.startswith("PYTEST_")},
        "EARTHSCI_SKIPS_FAIL": setting,
        "PYTHONPATH": str(Path(__file__).parent),
    }
    command = [sys.executable, "-m", "pytest", "-q", "-p", "conftest", "-p", "no:cacheprovider"]
    ran = subprocess.run(
        [*command, "--rootdir", str(directory), str(directory)],
        env=environment,
        cwd=directory,
        capture_output=True,
        text=True,
    )
    return ran.stdout.splitlines()[-1].split(" in ")[0], ran.returncode


@pytest.mark.parametrize(
    "setting, line, status",
    [
        ("", "1 passed, 3 skipped, 1 xfailed", 0),
        ("1", "1 failed, 1 passed, 1 skipped, 1 xfailed, 1 error", 1),
    ],
)
def test_a_skipped_test(setting, line, status, tmp_path):
    """Each fails but the one parametrized over no cases, which has nothing to run.

    pytest counts a failure before the body of a test, where marks are read, as an error.
    """
    (tmp_path / "test_skipping.py").write_text(SKIPPING)
    assert outcome(tmp_path, setting) == (line, status)


@pytest.mark.parametrize("setting, status", [("", 0), ("1", 2)])
def test_a_skipped_file(setting, status, tmp_path):
    (tmp_path / "test_passing.py").write_text("def test_passing():\n    pass\n")
    (tmp_path / "test_skipping.py").write_text(
        "import pytest\n\npytest.importorskip('a_package_that_does_not_exist')\n"
    )
    assert outcome(tmp_path, setting)[1] == status
