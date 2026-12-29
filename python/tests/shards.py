"""Divide the test files into parts of about equal duration, which CI runs as separate jobs.

`python tests/shards.py files INDEX COUNT` prints the files of one part, from `python/`; parts
are numbered from 0. `python tests/shards.py record REPORT...` replaces the recorded durations
by those of the reports that `pytest --junitxml=REPORT` wrote.

The parts hold every file that is there, whether or not it has a recorded duration, so the
record only has to be made again when the parts have become too unequal.
"""

import argparse
import json
import statistics
import xml.etree.ElementTree as ElementTree
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path

TESTS = Path(__file__).resolve().parent
RECORD = TESTS / "data" / "test_file_seconds.json"


def all_files() -> list[str]:
    """Every test file, as pytest finds them, relative to `python/`."""
    return sorted(
        path.relative_to(TESTS.parent).as_posix()
        for path in TESTS.rglob("*.py")
        if (path.name.startswith("test_") or path.name.endswith("_test.py")) and path.is_file()
    )


def divide(files: Iterable[str], seconds: Mapping[str, float], count: int) -> list[list[str]]:
    """Give each file, the longest first, to the part that is shortest so far.

    A file without a recorded duration counts as an average one.
    """
    average = statistics.fmean(seconds.values()) if seconds else 1.0
    durations = {file: seconds.get(file, average) for file in files}
    parts: list[list[str]] = [[] for _ in range(count)]
    totals = [0.0] * count
    for file in sorted(durations, key=lambda file: (-durations[file], file)):
        shortest = totals.index(min(totals))
        parts[shortest].append(file)
        totals[shortest] += durations[file]
    return parts


def reported_seconds(reports: Iterable[Path]) -> dict[str, float]:
    """The total duration of the tests of each file in some JUnit reports."""
    seconds: Counter[str] = Counter()
    for report in reports:
        for case in ElementTree.parse(report).iter("testcase"):
            file = case.attrib["classname"].replace(".", "/") + ".py"
            seconds[file] += float(case.attrib["time"])
    return {file: round(total, 1) for file, total in sorted(seconds.items())}


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    files = commands.add_parser("files", help="print the files of one part")
    files.add_argument("index", type=int)
    files.add_argument("count", type=int)
    record = commands.add_parser("record", help="record the durations in JUnit reports")
    record.add_argument("reports", nargs="+", type=Path)
    options = parser.parse_args()
    if options.command == "record":
        RECORD.write_text(json.dumps(reported_seconds(options.reports), indent=2) + "\n")
        return
    if not 0 <= options.index < options.count:
        parser.error(f"there is no part {options.index} of {options.count}")
    print(*divide(all_files(), json.loads(RECORD.read_text()), options.count)[options.index])


if __name__ == "__main__":
    main()
