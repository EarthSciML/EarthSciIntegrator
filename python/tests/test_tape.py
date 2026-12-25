"""The tape of each construct, against one written in plain Python from spec/tape.md.

What a tape says of times the host computes, of paths, counts and decisions is compared
without a tolerance. The step sizes an error estimate chooses are compared at 1e-8, because
the estimate is a small difference of larger numbers.
"""

import json
from collections import Counter
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from earthsci_integrator import run
from earthsci_integrator.conformance.cases import Suite, build_case, load_cases
from earthsci_integrator.host.tape import (
    EveryRecord,
    LeafRecord,
    MacroRecord,
    MapRecord,
    SubcycleRecord,
    Tape,
    read_tape,
    write_tape,
)
from earthsci_integrator.problem import RunOptions
from earthsci_integrator.schedule import (
    Control,
    Domain,
    LeafNode,
    MacroStep,
    MapNode,
    SequenceNode,
    StrangNode,
    SubcycleNode,
)
from hand_built import Formula, leaf, with_operators
from plain_control import plain_adaptive
from plain_run import _leaf_step, plain_steps, spec_of
from recorded_runs import (
    CELLS,
    CLIPS,
    TIGHT,
    draining,
    draining_problem,
    limited_problem,
    limiter,
    recorded_spec,
    sequence,
    transport,
)

REPOSITORY = Path(__file__).parents[2]
TAPES = Path(__file__).parent / "data" / "tapes"
SIZE_RTOL = 1e-8


class PlainTape:
    """Runs a schedule of fixed steps node by node and writes down what it does."""

    def __init__(self, problem, node, bounds):
        self.problem, self.records = problem, []
        self.u, self.p = problem.u0.copy(), problem.p.copy()
        for k, (t0, t1) in enumerate(pairwise(bounds)):
            self.k, self.seen = k, Counter()
            self.visit(node, t0, t1)
            self.records.append(MacroRecord(path=str(k), t=t0, dt=t1 - t0, reason="step.dt"))

    def common(self, node, t0, t1):
        """Return what the record of a node begins with. An occurrence counts from 0."""
        occurrence = self.seen[node.id]
        self.seen[node.id] += 1
        suffix = f"#{occurrence}" if occurrence else ""
        return {"path": f"{self.k}/{node.id}{suffix}", "t": t0, "dt": t1 - t0}

    def visit(self, node, t0, t1):
        match node:
            case SequenceNode():
                for child in node.children:
                    self.visit(child, t0, t1)
            case StrangNode():
                middle = t0 + (t1 - t0) / 2
                *halves, whole = node.children
                for child in halves:
                    self.visit(child, t0, middle)
                self.visit(whole, t0, t1)
                for child in reversed(halves):
                    self.visit(child, middle, t1)
            case SubcycleNode():
                size = (t1 - t0) / node.n
                for i in range(node.n):
                    end = t1 if i == node.n - 1 else t0 + (i + 1) * size
                    self.visit(node.child, t0 + i * size, end)
                self.records.append(SubcycleRecord(**self.common(node, t0, t1), n=node.n))
            case MapNode():
                operator = self.problem.maps[node.operator]
                value, self.p[0], decided = operator.values(np, self.u, self.p)
                self.u[operator.writes] = value
                mask = tuple(decided.astype(int).tolist())
                self.records.append(MapRecord(**self.common(node, t0, t1), mask=mask))
            case LeafNode():
                steps, _ = plain_steps(node.dt, t0, t1)
                for t, h in steps:
                    self.u = _leaf_step(self.problem, node, self.u, self.p, t, h)
                self.records.append(
                    LeafRecord(
                        **self.common(node, t0, t1),
                        steps=tuple(steps),
                        accepted=len(steps),
                        rejected=0,
                        retcode="Success",
                    )
                )


REACTION = leaf("reaction", "reaction", alg="RK4", dt=0.06)
FIXED = {
    "a leaf": leaf("root", "advection", dt=0.04),
    "a sequence with a map": sequence(transport(), limiter(), REACTION),
    "a map first and last": sequence(limiter("before"), transport(), limiter("after")),
    "a strang node with a map in its halves": StrangNode(
        id="root", children=(transport(), limiter(), REACTION)
    ),
    "a map in a subcycle in a strang node": StrangNode(
        id="root",
        children=(
            SubcycleNode(id="parts", child=sequence(transport(), limiter()), n=3),
            REACTION,
        ),
    ),
}


@pytest.mark.parametrize("name", FIXED)
def test_the_tape_of_fixed_steps(name):
    node = FIXED[name]
    if name == "a map in a subcycle in a strang node":
        inner = SequenceNode(id="both", children=node.children[0].child.children)
        parts = SubcycleNode(id="parts", child=inner, n=3)
        node = StrangNode(id="root", children=(parts, REACTION))
    # A level that some of the states are above, some of the time.
    problem = limited_problem(level=1.1)
    result = run(spec_of(problem, node, (0.0, 0.5), 0.125, history=True))
    expected = PlainTape(problem, node, [0.0, 0.125, 0.25, 0.375, 0.5])
    np.testing.assert_allclose(result.states[-1], expected.u, rtol=1e-12)
    assert result.tape.records == tuple(expected.records)
    if "map" in name:
        decided = [r.mask for r in expected.records if isinstance(r, MapRecord)]
        assert len(set(decided)) > 1 and all(len(mask) == CELLS for mask in decided)


def test_a_split_explicit_node_has_no_record():
    """Its steps follow from the schedule, and spec/tape.md lists nothing for it."""
    records = run(recorded_spec("split_explicit, converged")).tape.records
    assert [r.path for r in records] == [path for k in range(10) for path in (f"{k}/warm", str(k))]


def test_a_run_without_a_history_has_no_tape():
    assert run(recorded_spec("explicit, fixed", history=False)).tape is None


def plain_draining(alg, stops, **options):
    return plain_adaptive(
        alg, lambda u, t: draining(u, t), np.full(11, 0.5), 0.0, stops,
        abstol=TIGHT.abstol, reltol=TIGHT.reltol, **options,
    )  # fmt: skip


def assert_same_sizes(steps, expected):
    np.testing.assert_allclose(
        np.array(steps), np.array([step[:2] for step in expected]), rtol=SIZE_RTOL, atol=1e-12
    )


def test_steps_that_clip_are_listed():
    node = leaf("only", "drain", alg="BS3", dt=None, control=TIGHT, domain=CLIPS)
    result = run(spec_of(draining_problem(), sequence(node), (0.0, 1.0), 1.0, history=True))
    expected = plain_draining("BS3", [1.0], nonnegative=True, clip=True)
    leaf_record, macro = result.tape.records
    assert_same_sizes(leaf_record.steps, expected.steps)
    assert leaf_record.rejected == expected.rejected
    assert leaf_record.clips == tuple(expected.clips) != ()
    assert (macro.path, macro.reason) == ("0", "step.dt")


@pytest.mark.parametrize("clip", [False, True])
def test_each_step_of_a_leaf_alone_is_a_macro_step(clip):
    """Without `step.dt` a single leaf chooses the macro steps, and lands on the outputs."""
    options = {"domain": CLIPS} if clip else {}
    node = leaf("root", "drain", alg="BS3", dt=None, control=TIGHT, **options)
    spec = spec_of(
        draining_problem(), node, (0.0, 1.0), None, [0.3, 1.0], step=MacroStep(), history=True
    )
    result = run(spec)
    expected = plain_draining("BS3", [0.3, 1.0], nonnegative=clip, clip=clip)
    leaves, macros = result.tape.records[::2], result.tape.records[1::2]
    assert len(leaves) == len(macros) == len(expected.steps)
    assert [r.path for r in leaves] == [f"{k}/root" for k in range(len(leaves))]
    assert [r.path for r in macros] == [str(k) for k in range(len(macros))]
    assert_same_sizes([record.steps[0] for record in leaves], expected.steps)
    assert [(r.accepted, r.rejected) for r in leaves] == [(1, r) for _, _, r in expected.steps]
    ends = [record.t for record in macros[1:]] + [1.0]
    for record, macro, end in zip(leaves, macros, ends, strict=True):
        assert (record.t, record.dt) == (macro.t, macro.dt) == (macro.t, end - macro.t)
        assert macro.reason == ("tstop" if end in (0.3, 1.0) else "control")
    clips = [(k, record.clips[0][1]) for k, record in enumerate(leaves) if record.clips]
    assert clips == expected.clips and bool(clips) == clip


def test_a_domain_rejection_is_counted():
    """A first step of 2.5 over the decay rate overshoots zero, whatever the tolerances."""
    decay = Formula("decay", np.arange(3), lambda u, p, t: -5.0 * u)
    problem = with_operators(draining_problem(3), decay)
    control = Control(dt0=0.5, reltol=0.1, abstol=10.0)
    domain = Domain(nonnegative="all")
    node = leaf("only", "decay", alg="BS3", dt=None, control=control, domain=domain)
    record = run(spec_of(problem, sequence(node), (0.0, 1.0), 1.0, history=True)).tape.records[0]
    expected = plain_adaptive(
        "BS3", lambda u, t: -5.0 * u, np.full(3, 0.5), 0.0, [1.0], abstol=10.0, reltol=0.1,
        dt0=0.5, nonnegative=True,
    )  # fmt: skip
    assert record.rejected == expected.rejected > 0
    assert_same_sizes(record.steps, expected.steps)


# The file


def test_numbers_and_optional_fields_in_the_file(tmp_path):
    tape = Tape(
        (
            LeafRecord(
                path="0/a", t=0.1 + 0.2, dt=np.nan, steps=((5e-324, np.inf),), accepted=1,
                rejected=0, retcode="Success", clips=((0, (1, 3)),),
            ),
            MapRecord(path="0/m", t=0.0, dt=1.0, mask=(0, 1), eval_time=0.5),
            MacroRecord(path="0", t=0.0, dt=-np.inf, reason="tstop"),
        )
    )  # fmt: skip
    write_tape(tape, tmp_path / "tape")
    first, second, third = map(json.loads, (tmp_path / "tape").read_text().splitlines())
    assert (first["t"], first["dt"], first["steps"]) == (0.1 + 0.2, "NaN", [[5e-324, "Infinity"]])
    assert first["clips"] == [[0, [1, 3]]]
    assert (second["mask"], second["eval_time"]) == ([0, 1], 0.5)
    assert third["dt"] == "-Infinity"
    again = read_tape(tmp_path / "tape")
    assert repr(again) == repr(tape)


def test_chosen_substeps_and_every_nodes_in_the_file(tmp_path):
    where = {"path": "root/n#0", "t": 0.1, "dt": 0.3}
    records = (
        SubcycleRecord(**where, n=2, substeps=((0.1, 0.2, "max"), (0.1 + 0.2, 0.1, "remaining"))),
        EveryRecord(**where, fired=False),
        EveryRecord(**where, fired=True, interval=0.7),
    )
    path = tmp_path / "tape.jsonl"
    write_tape(Tape(records), path)
    assert read_tape(path).records == records


@pytest.mark.parametrize("language", ["julia", "rust"])
@pytest.mark.parametrize(
    "case_id", ["source_decay_map.sequence.fixed", "forced_decay.Rodas4.fixed"]
)
def test_the_tape_of_another_implementation(language, case_id):
    """All its steps are fixed, so every record is the same."""
    (case,) = (c for c in load_cases(Suite("m1", REPOSITORY).cases) if c.id == case_id)
    result = run(build_case(case, options=RunOptions(history=True)))
    assert read_tape(TAPES / language / f"{case_id}.tape.jsonl") == result.tape
