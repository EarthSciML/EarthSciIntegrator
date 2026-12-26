"""Replay: the states of a run again, from its tape.

A replay is the same arithmetic on the same device, so its states are compared bit for bit.
A tape of another implementation is replayed to that implementation's result, at the
tolerance of its conformance case.
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from earthsci_integrator import ReplayMismatchError, UnsupportedError, replay, run
from earthsci_integrator.conformance.cases import Suite, build_case, load_cases
from earthsci_integrator.host.tape import (
    LeafRecord,
    MacroRecord,
    MapRecord,
    SubcycleRecord,
    Tape,
    read_tape,
    write_tape,
)
from recorded_runs import RUNS, recorded_spec

REPOSITORY = Path(__file__).parents[2]
TAPES = Path(__file__).parent / "data" / "tapes"


@pytest.mark.parametrize("name", RUNS)
def test_a_replay_repeats_the_run(name, tmp_path):
    spec = recorded_spec(name)
    forward = run(spec)
    assert forward.succeeded
    write_tape(forward.tape, tmp_path / "run.tape.jsonl")
    tape = read_tape(tmp_path / "run.tape.jsonl")
    assert tape == forward.tape
    again = replay(spec, tape)
    np.testing.assert_array_equal(again.states, forward.states)
    np.testing.assert_array_equal(again.times, forward.times)
    assert again.tape == tape
    assert (again.accepted, again.rejected) == (forward.accepted, 0)
    assert len(again.checkpoints) == len(forward.checkpoints)
    for a, b in zip(again.checkpoints, forward.checkpoints, strict=True):
        assert (a.macro_index, a.t) == (b.macro_index, b.t)
        np.testing.assert_array_equal(a.u, b.u)
        np.testing.assert_array_equal(a.p, b.p)


@pytest.mark.parametrize("compile_size", ["unrolled", "loop"])
def test_either_form_of_the_program_repeats_its_own_run(compile_size):
    spec = recorded_spec("strang, subcycle and map", compile_size=compile_size)
    forward = run(spec)
    np.testing.assert_array_equal(replay(spec, forward.tape).states, forward.states)


def test_a_replay_from_other_values():
    """`u0` and `p` of a run are given to its replay too."""
    spec = recorded_spec("explicit, chosen")
    u0, p = 1.25 * spec.problem.u0, 0.5 * spec.problem.p
    forward = run(spec, u0=u0, p=p)
    np.testing.assert_array_equal(replay(spec, forward.tape, u0=u0, p=p).states, forward.states)
    # The recorded steps are taken whatever the state is.
    other = replay(spec, forward.tape)
    assert other.tape == forward.tape
    assert not np.array_equal(other.states, forward.states)


# Tapes that do not fit


def edited(tape, position, **changes):
    records = list(tape.records)
    records[position] = replace(records[position], **changes)
    return Tape(tuple(records))


def position_of(tape, kind, start=0):
    return next(i for i, r in enumerate(tape.records) if i >= start and isinstance(r, kind))


@pytest.fixture(scope="module")
def split():
    spec = recorded_spec("strang, subcycle and map")
    return spec, run(spec).tape


def longer(record):
    """Return the record's steps with the first one a rounding larger."""
    (t, h), *rest = record.steps
    return ((t, np.nextafter(h, 1.0)), *rest)


TAMPERED = {
    "a path": (LeafRecord, lambda r: {"path": r.path + "#7"}),
    "a start": (LeafRecord, lambda r: {"t": float(np.nextafter(r.t, 2.0))}),
    "a length": (MapRecord, lambda r: {"dt": float(np.nextafter(r.dt, 2.0))}),
    "a step of a fixed size": (LeafRecord, lambda r: {"steps": longer(r)}),
    "the number of accepted steps": (LeafRecord, lambda r: {"accepted": r.accepted + 1}),
    "a return code": (LeafRecord, lambda r: {"retcode": "MaxIters"}),
    "the number of substeps": (SubcycleRecord, lambda r: {"n": r.n + 1}),
    "the number of decisions": (MapRecord, lambda r: {"mask": r.mask[1:]}),
    "an evaluation time": (MapRecord, lambda r: {"eval_time": r.t + 0.01}),
    "a reason": (MacroRecord, lambda r: {"reason": "limits"}),
}


@pytest.mark.parametrize("what", TAMPERED)
def test_a_changed_record_is_named(split, what):
    spec, tape = split
    kind, change = TAMPERED[what]
    position = position_of(tape, kind)
    changed = edited(tape, position, **change(tape.records[position]))
    with pytest.raises(ReplayMismatchError) as error:
        replay(spec, changed)
    assert repr(changed.records[position].path) in str(error.value)


def test_a_changed_decision_is_named(split):
    spec, tape = split
    position = position_of(tape, MapRecord, start=8)
    record = tape.records[position]
    changed = edited(tape, position, mask=(1 - record.mask[0], *record.mask[1:]))
    with pytest.raises(ReplayMismatchError, match="other decisions") as error:
        replay(spec, changed)
    assert repr(record.path) in str(error.value)


def test_chosen_steps_that_leave_a_gap_are_refused(split):
    spec, tape = split
    position = next(
        i for i, r in enumerate(tape.records) if r.path == "1/chemistry" and len(r.steps) > 1
    )
    record = tape.records[position]
    changed = edited(tape, position, steps=record.steps[1:], accepted=record.accepted - 1)
    with pytest.raises(ReplayMismatchError, match="'1/chemistry'"):
        replay(spec, changed)


def test_a_tape_of_another_length_is_refused(split):
    spec, tape = split
    with pytest.raises(ReplayMismatchError, match="ends before"):
        replay(spec, Tape(tape.records[:-1]))
    more = Tape((*tape.records, replace(tape.records[-1], path="9")))
    with pytest.raises(ReplayMismatchError, match="'9'"):
        replay(spec, more)
    with pytest.raises(ReplayMismatchError):
        replay(spec, Tape(()))


@pytest.mark.parametrize("clips", [((0, (11,)),), ((0, (2, 1)),), ((99, (1,)),), ((0, ()),)])
def test_clips_that_cannot_be_are_refused(clips):
    spec = recorded_spec("clips")
    tape = run(spec).tape
    with pytest.raises(ReplayMismatchError, match="'0/only'"):
        replay(spec, edited(tape, 0, clips=clips))


def test_a_tape_per_cell_is_refused(tmp_path):
    file = tmp_path / "cells.jsonl"
    file.write_text('{"path": "0/a", "node": "leaf", "t": 0.0, "dt": 1.0, "cells": []}\n')
    with pytest.raises(UnsupportedError, match="per cell"):
        read_tape(file)


# Tapes of the other implementations

FOREIGN = {
    # The state at the end of the run, from the result file of the same run.
    "source_decay_map.sequence.fixed": 1.5221608101960868,
    "forced_decay.Rodas4.fixed": -0.24202284744847083,
}


@pytest.mark.parametrize("language", ["julia", "rust"])
@pytest.mark.parametrize("case_id", FOREIGN)
def test_a_tape_of_another_implementation(language, case_id):
    suite = Suite("m1", REPOSITORY)
    (case,) = (case for case in load_cases(suite.cases) if case.id == case_id)
    cases = json.loads(suite.cases.read_text())
    (listed,) = (raw for raw in cases["cases"] if raw["id"] == case_id)
    (rtol,) = (c["rtol"] for c in listed["checks"] if c["check"] == "cross_language")
    result = replay(build_case(case), read_tape(TAPES / language / f"{case_id}.tape.jsonl"))
    np.testing.assert_allclose(result.states[-1], [FOREIGN[case_id]], rtol=rtol)


@pytest.fixture(scope="module")
def alone():
    spec = recorded_spec("alone")
    return spec, run(spec).tape


def test_standalone_records_are_checked_before_combining(alone):
    spec, tape = alone
    for position, changes in [
        (0, {"retcode": "MaxIters"}),
        (1, {"reason": "limits"}),
        (0, {"accepted": 0}),
        (2, {"steps": ((tape.records[2].t, 1.0),)}),
    ]:
        with pytest.raises(ReplayMismatchError) as error:
            replay(spec, edited(tape, position, **changes))
        assert repr(tape.records[position].path) in str(error.value)
    changed = edited(edited(tape, 0, dt=1.0), 1, dt=1.0)
    with pytest.raises(ReplayMismatchError, match="0/root"):
        replay(spec, changed)


def test_standalone_clip_step_is_local():
    spec = recorded_spec("alone, clips")
    with pytest.raises(ReplayMismatchError, match="0/root"):
        replay(spec, edited(run(spec).tape, 0, clips=((1, (0,)),)))


def test_replay_must_land_on_non_output_stops(alone):
    spec, tape = alone
    step = replace(spec.config.step, hit_multiples=0.123)
    with pytest.raises(ReplayMismatchError, match="crosses the stop"):
        replay(replace(spec, config=replace(spec.config, step=step)), tape)


def test_clips_must_be_bounded(alone):
    spec, tape = alone
    node = spec.config.schedule
    domain = replace(node.domain, nonnegative=("x",), on_violation="clip")
    spec = replace(spec, config=replace(spec.config, schedule=replace(node, domain=domain)))
    with pytest.raises(ReplayMismatchError, match="cannot clip"):
        replay(spec, edited(tape, 0, clips=((0, (1,)),)))
