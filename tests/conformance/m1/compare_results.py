#!/usr/bin/env python3
"""The `cross_language` check (spec/toy-problems.md §2.1, conformance tier 3).

Compares the result files (spec/toy-problems.md §3) of every case in cases.json
that has a `cross_language` check, and their tapes (spec/tape.md §5) by path and
count, between every two of the implementations given.

Usage: python tests/conformance/m1/compare_results.py JULIA_DIR RUST_DIR [--require-both] [--cases CASES_JSON]
       python tests/conformance/m1/compare_results.py NAME=DIR NAME=DIR ... [--without-gradient NAME] ...

Two plain directories are Julia's and Rust's.

--cases names another cases file (default: this directory's cases.json), such
as tests/conformance/m3/cases.json.

--without-gradient names an implementation that has no adjoint: its results are
compared by their states alone, and one that has a gradient fails, so that the
option is dropped once the adjoint exists.

A case for which neither implementation of a pair wrote a result is skipped (its
methods are not implemented yet), and a case only one of them wrote is reported;
with --require-both, either fails. A result with a missing field or a value that
is not a finite number fails. Exits 1 if any comparison fails, or if any
directory is absent.
"""

import argparse
import json
import math
import sys
from itertools import combinations
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent


class Results(NamedTuple):
    """An implementation's result files."""

    name: str
    directory: Path
    has_gradient: bool = True


def load(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None


def load_tape(path):
    try:
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    except FileNotFoundError:
        return None


def malformed(res):
    """What makes a result unusable for comparison: a missing field, or a
    value that is not a finite number. Either would otherwise slip through,
    since a comparison with NaN is never greater than rtol."""
    keys = ["t", "u", "stats"] + (["gradient"] if "functional" in res else [])
    missing = [k for k in keys if k not in res]
    if missing:
        return f"missing {', '.join(missing)}"
    values = [("t", res["t"]), ("u", [x for row in res["u"] for x in row])]
    if "functional" in res:
        values += [("functional", [res["functional"]])]
        values += [(f"gradient.{k}", v) for k, v in res["gradient"].items()]
    for name, xs in values:
        bad = [
            x
            for x in xs
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
        ]
        if bad:
            return f"{name} has a value that is not a finite number: {bad[0]!r}"
    return None


def compare_states(a, b, names, rtol):
    """Output states per component, relative to the component's largest
    magnitude over the run in either result, as the `reference` check."""
    errs = []
    if len(a["t"]) != len(b["t"]) or any(x != y for x, y in zip(a["t"], b["t"], strict=False)):
        return [f"output times differ: {names[0]} {a['t']}, {names[1]} {b['t']}"], float("nan")
    ncomp = len(a["u"][0])
    if any(len(x) != ncomp for x in a["u"] + b["u"]):
        return ["state lengths differ"], float("nan")
    worst = (0.0, None)
    for j in range(ncomp):
        scale = max(max(abs(x[j]) for x in a["u"]), max(abs(x[j]) for x in b["u"]))
        for k, (x, y) in enumerate(zip(a["u"], b["u"], strict=False)):
            d = abs(x[j] - y[j]) / scale if scale > 0 else abs(x[j] - y[j])
            if d > worst[0]:
                worst = (d, (k, j))
    if worst[0] > rtol:
        k, j = worst[1]
        errs.append(
            f"state component {j} at t = {a['t'][k]}: relative difference "
            f"{worst[0]:.3g} > rtol {rtol:g}"
        )
    return errs, worst[0]


def compare_gradient(a, b, names, rtol):
    """The functional relative to its magnitude; each gradient vector relative
    to its largest-magnitude entry in either result."""
    errs, worst = [], 0.0
    if ("functional" in a) != ("functional" in b):
        return ["only one result has a functional and gradient"], float("nan")
    if "functional" not in a:
        return errs, worst
    fa, fb = a["functional"], b["functional"]
    scale = max(abs(fa), abs(fb))
    d = abs(fa - fb) / scale if scale > 0 else abs(fa - fb)
    worst = max(worst, d)
    if d > rtol:
        errs.append(
            f"functional: {names[0]} {fa!r}, {names[1]} {fb!r}, "
            f"relative difference {d:.3g} > rtol {rtol:g}"
        )
    for key in sorted(set(a["gradient"]) | set(b["gradient"])):
        ga, gb = a["gradient"].get(key), b["gradient"].get(key)
        if ga is None or gb is None or len(ga) != len(gb):
            errs.append(f"gradient.{key}: present or sized differently")
            continue
        scale = max((abs(x) for x in ga + gb), default=0.0)
        for i, (x, y) in enumerate(zip(ga, gb, strict=False)):
            d = abs(x - y) / scale if scale > 0 else abs(x - y)
            worst = max(worst, d)
            if d > rtol:
                errs.append(
                    f"gradient.{key}[{i}]: {names[0]} {x!r}, {names[1]} {y!r}, relative difference "
                    f"{d:.3g} > rtol {rtol:g}"
                )
    return errs, worst


def compare_tapes(ta, tb, names):
    """By path and count, not by value (spec/tape.md §5).

    Returns the errors, and whether some record's accepted count differs. The
    second is no error by itself: two step sequences that differ can have the
    same total, and the caller holds them to the case's rtol_steps_differ as it
    does when the totals differ.
    """
    if ta is None or tb is None:
        return [f"tape missing from {names[0] if ta is None else names[1]}"], False
    if len(ta) != len(tb):
        return [f"tapes have {len(ta)} ({names[0]}) and {len(tb)} ({names[1]}) records"], False
    counts_differ = False
    for a, b in zip(ta, tb, strict=False):
        if (a["path"], a["node"]) != (b["path"], b["node"]):
            return [
                f"tape record differs: {names[0]} {a['path']} {a['node']}, "
                f"{names[1]} {b['path']} {b['node']}"
            ], False
        if a.get("retcode") != b.get("retcode"):
            return [
                f"tape record {a['path']}: retcode {names[0]} {a.get('retcode')!r}, "
                f"{names[1]} {b.get('retcode')!r}"
            ], False
        counts_differ = counts_differ or a.get("accepted") != b.get("accepted")
    return [], counts_differ


def steps_of(tape):
    """Every leaf record's accepted (t, h), in order."""
    return [r["steps"] for r in tape or [] if "steps" in r]


def compare_case(case_id, chk, first, second):
    pair = (first, second)
    names = [results.name for results in pair]
    a, b = (load(results.directory / f"{case_id}.json") for results in pair)
    if a is None and b is None:
        return "skipped", "neither implementation ran it"
    if a is None or b is None:
        return "one-sided", f"only {names[1] if a is None else names[0]} ran it"
    bad = [
        f"{who} result: {m}"
        for who, res in zip(names, (a, b), strict=True)
        if (m := malformed(res))
    ]
    bad += [
        f"{results.name} result: has a gradient, but --without-gradient names {results.name}"
        for results, res in zip(pair, (a, b), strict=True)
        if "functional" in res and not results.has_gradient
    ]
    if bad:
        return "fail", "; ".join(bad)
    rtol = chk["rtol"]
    errs = []
    ta, tb = (load_tape(results.directory / f"{case_id}.tape.jsonl") for results in pair)
    accepted = [res["stats"]["accepted"] for res in (a, b)]
    same_count = accepted[0] == accepted[1]
    counts_differ = False
    if same_count:
        tape_errs, counts_differ = compare_tapes(ta, tb, names)
        errs += tape_errs
    note = (
        f"accepted {accepted[0]}"
        if same_count
        else f"accepted {names[0]} {accepted[0]}, {names[1]} {accepted[1]}"
    )
    # The step sequences differ when the counts do, or when any step's
    # (t, h) does: libm functions may differ in the last bit (spec/adjoint.md
    # §7.5), and an adaptive controller can turn that into different sizes.
    differ = not same_count or counts_differ or (not errs and steps_of(ta) != steps_of(tb))
    if differ:
        note += ", step sequences differ"
        if "rtol_steps_differ" in chk:
            rtol = chk["rtol_steps_differ"]
        else:
            errs.append("step sequences differ and the case has no rtol_steps_differ")
    s_errs, worst = compare_states(a, b, names, rtol)
    errs += s_errs
    note += f"; states {worst:.2g}"
    if all(results.has_gradient for results in pair):
        g_errs, g_worst = compare_gradient(a, b, names, rtol)
        errs += g_errs
        if "functional" in a:
            note += f", gradient {g_worst:.2g}"
    elif "functional" in a or "functional" in b:
        note += ", gradient not compared"
    note += f" (rtol {rtol:g})"
    return ("fail", "; ".join(errs) + f" [{note}]") if errs else ("pass", note)


def parse_results(ap, arguments, without_gradient):
    """The implementations the positional arguments name, in their order."""
    named = [argument.partition("=") for argument in arguments]
    if len(arguments) == 2 and not any(equals for _, equals, _ in named):
        pairs = [("julia", arguments[0]), ("rust", arguments[1])]
    elif len(arguments) >= 2 and all(name and directory for name, _, directory in named):
        pairs = [(name, directory) for name, _, directory in named]
    else:
        ap.error("give JULIA_DIR RUST_DIR, or two or more NAME=DIR")
    names = [name for name, _ in pairs]
    if len(set(names)) < len(names):
        ap.error("two directories have the same name")
    if unknown := sorted(set(without_gradient) - set(names)):
        ap.error(f"--without-gradient names {', '.join(unknown)}, which has no directory")
    return [Results(name, Path(path), name not in without_gradient) for name, path in pairs]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "results",
        nargs="+",
        metavar="[NAME=]DIR",
        help="the directories of result files: Julia's and Rust's, or two or more NAME=DIR",
    )
    ap.add_argument(
        "--require-both",
        action="store_true",
        help="fail a case that either implementation did not run",
    )
    ap.add_argument(
        "--cases",
        type=Path,
        default=HERE / "cases.json",
        help="the cases file whose cross_language checks to run (default: M1's)",
    )
    ap.add_argument(
        "--without-gradient",
        action="append",
        default=[],
        metavar="NAME",
        help="an implementation without an adjoint, whose states alone are compared",
    )
    args = ap.parse_args()
    results = parse_results(ap, args.results, args.without_gradient)
    # A suite that wrote no result files uploads no artifact, so CI's
    # download leaves the directory absent; say so rather than skip every case.
    absent = [f"{r.name} ({r.directory})" for r in results if not r.directory.is_dir()]
    if absent:
        print(f"no result files from {' or '.join(absent)}: did that test job run?")
        return 1
    cases = json.loads(args.cases.read_text())["cases"]
    counts = {"pass": 0, "fail": 0, "skipped": 0, "one-sided": 0}
    failed = False
    for case in cases:
        chk = next((c for c in case["checks"] if c["check"] == "cross_language"), None)
        if chk is None:
            continue
        for first, second in combinations(results, 2):
            status, msg = compare_case(case["id"], chk, first, second)
            counts[status] += 1
            if status == "fail" or (status != "pass" and args.require_both):
                failed = True
            pair = f" ({first.name}, {second.name})" if len(results) > 2 else ""
            print(f"{status.upper():9} {case['id']}{pair}: {msg}")
    print(
        f"\ncross_language: {counts['pass']} passed, {counts['fail']} failed, "
        f"{counts['one-sided']} run by one implementation only, {counts['skipped']} skipped"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
