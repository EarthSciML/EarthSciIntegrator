"""Replay: a run whose steps and decisions are those of a tape (spec/tape.md §3)."""

from collections import defaultdict
from dataclasses import replace
from itertools import pairwise

import numpy as np

from ..clock import LeafSteps, RunClock, build_clock, invocations, schedule_visits
from ..errors import ConfigError, ReplayMismatchError
from ..plan import LoadedPlan
from ..problem import RunSpec
from ..program.context import BuildContext, build_context
from ..program.leaf import mask_of
from ..schedule import MapNode, StepOptions, SubcycleNode, walk
from ..time_arithmetic import eps, landing_tolerance
from .driver import Stepper, first_checkpoint, spec_of
from .results import Checkpoint, ForwardRun
from .tape import (
    STEP_CONTROL,
    LeafRecord,
    MacroRecord,
    MapRecord,
    Planned,
    SubcycleRecord,
    Tape,
    TapeIndex,
    TapeRecord,
    chooses_macro_steps,
    index_tape,
    planned_invocations,
)


def replay(
    plan: LoadedPlan | RunSpec,
    tape: Tape,
    *,
    u0: np.ndarray | None = None,
    p: np.ndarray | None = None,
) -> ForwardRun:
    """Repeat a run with the steps its tape records in place of the controllers' choices.

    `u0` and `p` are those the recorded run was given. On the same device the states are those
    of the recorded run, bit for bit. No attempt is rejected, so `rejected` is 0 and
    `rhs_calls` counts the accepted steps alone. A tape that does not fit the schedule raises
    `ReplayMismatchError`, which names the record.
    """
    spans = Spans(plan, tape)
    return spans.run(spans.start(u0, p))


class Spans:
    """Runs parts of a run again, each from a checkpoint.

    With the run's `tape` its steps are taken as recorded, and without it the controllers
    choose them again from what the checkpoint holds of them. Either way the states are those
    of the run, bit for bit. All spans use one compiled program.
    """

    def __init__(self, plan: LoadedPlan | RunSpec, tape: Tape | None = None) -> None:
        spec = spec_of(plan)
        spec = replace(spec, options=replace(spec.options, history=True))
        context = build_context(spec)
        clock = build_clock(spec, context)
        index = index_tape(clock, context)
        self._tape = tape
        if tape is not None:
            clock = _clock_with(tape, clock, context, index)
            context = build_context(spec, replayed=True)
        self._spec, self._context = spec, context
        self._stepper = Stepper(spec, context, clock, index)

    def start(self, u0: np.ndarray | None = None, p: np.ndarray | None = None) -> Checkpoint:
        """Return the start of the run, from the problem's state and parameters by default."""
        return first_checkpoint(self._spec, self._context, u0, p)

    def run(self, checkpoint: Checkpoint, macro_steps: int | None = None) -> ForwardRun:
        """Run from `checkpoint` over some macro steps, by default to the end of the run.

        The result covers those macro steps only: its first state is the checkpoint's, and its
        counts and its tape begin there.
        """
        result = self._stepper.run(checkpoint, macro_steps)
        if self._tape is None or result.tape is None:
            return result
        # The two have the same paths, so the span is as long in both.
        made, given = result.tape.records, self._tape.records
        index = self._stepper.tape_index
        assert index is not None
        first = index.offset(checkpoint.macro_index)
        own = given[first : first + len(made)]
        for now, then in zip(made, own, strict=True):
            if isinstance(now, MapRecord) and isinstance(then, MapRecord) and now.mask != then.mask:
                raise _mismatch(then, "the map takes other decisions now")
        return replace(result, tape=Tape(own))


def clock_of_run(spec: RunSpec, tape: Tape | None) -> RunClock:
    """Return the times of a run with the steps of every leaf, those that it chose included.

    `tape` is the run's, and is read only if a leaf chose its steps.
    """
    context = build_context(spec)
    clock = build_clock(spec, context)
    if not context.adaptive_numbers:
        return clock
    if tape is None:
        raise ConfigError("the run kept no tape, which has the steps that its leaves chose")
    return _clock_with(tape, clock, context, index_tape(clock, context))


def _clock_with(tape: Tape, clock: RunClock, context: BuildContext, index: TapeIndex) -> RunClock:
    """Return a run's times with the steps of its tape."""
    records = _in_one_macro_step(tape, context, clock) if chooses_macro_steps(context) else tape
    return recorded_clock(clock, context, records, index)


def _mismatch(record: TapeRecord | Planned, why: str) -> ReplayMismatchError:
    return ReplayMismatchError(f"the tape does not fit the run at record {record.path!r}: {why}")


def _in_one_macro_step(tape: Tape, context: BuildContext, clock: RunClock) -> Tape:
    """Return the tape of a run whose only leaf chose the macro steps, as one macro step.

    The program takes all the steps in one invocation of the leaf.
    """
    node = context.config.schedule
    leaves, macros = tape.records[::2], tape.records[1::2]
    whole = []
    for k, record in enumerate(tape.records):
        expected = f"{k // 2}" if k % 2 else f"{k // 2}/{node.id}"
        if record.path != expected:
            raise _mismatch(record, f"the schedule has {expected!r} here")
    stops = iter(clock.stops.tolist())
    stop = next(stops, None)
    for i, (leaf, macro) in enumerate(zip(leaves, macros, strict=False)):
        if not isinstance(leaf, LeafRecord) or len(leaf.steps) != 1:
            raise _mismatch(leaf, "the leaf takes one step in each macro step")
        _check_counts(leaf)
        end = leaves[i + 1].t if i + 1 < len(leaves) else float(clock.macro.bounds[-1])
        if leaf.t != leaf.steps[0][0] or leaf.dt != end - leaf.t:
            raise _mismatch(leaf, "the interval does not match the step boundaries")
        _check_step(leaf, 0, end, stop)
        if any(k != 0 for k, _ in leaf.clips):
            raise _mismatch(leaf, "only step 0 can clip")
        if not isinstance(macro, MacroRecord) or (macro.t, macro.dt) != (leaf.t, leaf.dt):
            raise _mismatch(macro, "the macro step is not its leaf's step")
        if macro.reason != ("tstop" if end == stop else STEP_CONTROL):
            raise _mismatch(macro, f"the reason is not {macro.reason!r}")
        if end == stop:
            stop = next(stops, None)
        whole.append(leaf)
    if len(leaves) != len(macros) or not whole:
        raise ReplayMismatchError("the tape does not end with a macro step")
    t = whole[0].t
    dt = float(clock.macro.bounds[-1]) - t
    return Tape(
        (
            LeafRecord(
                path=f"0/{node.id}",
                t=t,
                dt=dt,
                steps=tuple(leaf.steps[0] for leaf in whole),
                accepted=sum(leaf.accepted for leaf in whole),
                rejected=sum(leaf.rejected for leaf in whole),
                retcode=whole[-1].retcode,
                clips=tuple(
                    (k, states) for k, leaf in enumerate(whole) for _, states in leaf.clips
                ),
            ),
            MacroRecord(path="0", t=t, dt=dt, reason="tstop"),
        )
    )


def recorded_clock(
    clock: RunClock, context: BuildContext, tape: Tape, index: TapeIndex
) -> RunClock:
    """Return the times of a run with the steps of every leaf, those of a tape included.

    `clock` and `context` are the run's own. Every record is compared with what the schedule
    makes: its path, its interval, and all of it that does not depend on the state.
    """
    of_leaf: dict[str, list[LeafRecord]] = defaultdict(list)
    fixed = {leaf.node: leaf for leaf in clock.leaves}
    planned = planned_invocations(clock, index, 0, clock.macro.count)
    records = iter(tape.records)
    for expected in planned:
        record = next(records, None)
        if record is None:
            raise _mismatch(expected, "the tape ends before it")
        if record.path != expected.path:
            raise _mismatch(record, f"the schedule has {expected.path!r} here")
        same = (record.t, record.dt) == (expected.t, expected.dt)
        if not same:
            interval = f"starts at {expected.t} and is {expected.dt} long"
            raise _mismatch(record, f"its interval, of {record.dt} from {record.t}, {interval}")
        node = expected.node
        match record:
            case MacroRecord() if node is None:
                if record.reason != clock.macro.reasons[expected.macro]:
                    raise _mismatch(record, f"the reason is not {record.reason!r}")
            case SubcycleRecord() if isinstance(node, SubcycleNode):
                if (record.n, record.groups) != (node.n, None):
                    raise _mismatch(record, f"the node takes {node.n} substeps, not {record.n}")
            case MapRecord() if isinstance(node, MapNode):
                if len(record.mask) != context.decisions.get(node.id, 0):
                    raise _mismatch(record, f"the map does not take {len(record.mask)} decisions")
                if record.eval_time not in (None, record.t):
                    raise _mismatch(record, "the map is applied at the start of its interval")
            case LeafRecord() if isinstance(node, StepOptions):
                _check_counts(record)
                if (leaf := fixed.get(node.id)) is not None:
                    rows = slice(*leaf.first_step[expected.number : expected.number + 2])
                    own = zip(leaf.t[rows].tolist(), leaf.h[rows].tolist(), strict=True)
                    if record.steps != tuple(own):
                        raise _mismatch(record, "the steps are not those of the leaf's dt")
                of_leaf[node.id].append(record)
            case _:
                raise _mismatch(record, "the node is of another kind")
    if (extra := next(records, None)) is not None:
        raise _mismatch(extra, "the run has ended before it")
    leaves = {
        node.id: fixed.get(node.id) or _recorded_steps(node, clock, context, of_leaf[node.id])
        for node in walk(context.config.schedule)
        if isinstance(node, StepOptions)
    }
    # In the order of the replay's tables. A split_explicit node is counted, but has none.
    numbered = (node_id for node_id in context.leaf_numbers if node_id in leaves)
    return replace(clock, leaves=tuple(leaves[node_id] for node_id in numbered))


def _check_counts(record: LeafRecord) -> None:
    if record.retcode != "Success":
        raise _mismatch(record, f"the leaf ended with {record.retcode}")
    if record.accepted != len(record.steps):
        raise _mismatch(
            record, f"it counts {record.accepted} accepted steps and lists {len(record.steps)}"
        )


def _recorded_steps(
    node: StepOptions, clock: RunClock, context: BuildContext, records: list[LeafRecord]
) -> LeafSteps:
    """Return the steps that a leaf chose, after checking that they fill its intervals."""
    visits, _ = schedule_visits(context, clock.macro.bounds)
    macro, t0, t1 = invocations(node.id, visits)
    # Only a leaf that is the whole schedule lands on stops inside its interval.
    stops = clock.stops if node is context.config.schedule else clock.stops[:0]
    ends: list[float] = []
    for record, end in zip(records, t1.tolist(), strict=True):
        if chooses_macro_steps(context):
            # The individual steps were checked against their original records.
            ends.extend(t for t, _ in record.steps[1:])
            ends.append(end)
        else:
            ends += _step_ends(record, end, stops)
    steps = np.array([len(record.steps) for record in records], int)
    first_step = np.concatenate([[0], np.cumsum(steps)])
    t, h = np.array([step for record in records for step in record.steps]).reshape(-1, 2).T
    output = np.full(t.size, -1)
    wanted = np.flatnonzero(clock.output_inside)
    if wanted.size > 0:
        times = clock.output_times[wanted]
        rows = np.searchsorted(ends, times)
        missed = np.append(ends, np.nan)[rows] != times
        if np.any(missed):
            where = np.searchsorted(first_step, rows[missed][0], side="right") - 1
            time = times[missed][0]
            raise _mismatch(records[min(where, len(records) - 1)], f"no step ends at t = {time}")
        output[rows] = wanted
    clip, clipped = _recorded_clips(node, context, records, first_step)
    return LeafSteps(
        node=node.id,
        macro=macro,
        occurrence=np.arange(macro.size) - np.searchsorted(macro, macro),
        t0=t0,
        t1=t1,
        steps=steps,
        first_step=first_step,
        t=t,
        h=h,
        # A stop step this short was accepted without computing it (spec/methods.md §10).
        computed=h >= eps(np, t),
        output=output,
        clip=clip,
        clipped=clipped,
    )


def _step_ends(record: LeafRecord, end: float, stops: np.ndarray) -> list[float]:
    """Return the end of each step of an invocation that ends at `end`.

    A step ends where the next one starts: at its start plus its size, or at a stop within
    the landing tolerance of that.
    """
    starts = [t for t, _ in record.steps]
    if starts[:1] != [record.t]:
        raise _mismatch(record, "the first step does not start with the interval")
    ends = [*starts[1:], end]
    cursor = int(np.searchsorted(stops, record.t, side="right")) if stops.size else 0
    for k, reached in enumerate(ends):
        stop = float(stops[cursor]) if cursor < stops.size else None
        _check_step(record, k, reached, end if stop is None else min(stop, end))
        if reached == stop:
            cursor += 1
    return ends


def _check_step(record: LeafRecord, k: int, reached: float, stop: float | None) -> None:
    """Check the recorded step against its endpoint and the next mandatory stop."""
    t, h = record.steps[k]
    if stop is not None and stop < reached:
        raise _mismatch(record, f"step {k} crosses the stop at {stop}")
    follows = reached == t + h
    if not follows and reached == stop:
        follows = abs(t + h - reached) <= landing_tolerance(np, t, reached)
    if not (h > 0 and follows):
        raise _mismatch(record, f"step {k}, of {h} from {t}, does not end at {reached}")


def _recorded_clips(
    node: StepOptions, context: BuildContext, records: list[LeafRecord], first_step: np.ndarray
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return `LeafSteps.clip` and `LeafSteps.clipped` for the steps of a tape."""
    bounded = mask_of(node.domain.nonnegative, context.positions(node), context)
    states = bounded.size
    clip = np.full(first_step[-1], -1)
    masks: list[np.ndarray] = []
    for record, first in zip(records, first_step.tolist(), strict=False):
        for (k, clipped), before in zip(
            record.clips, [-1, *(k for k, _ in record.clips)], strict=False
        ):
            ascending = all(a < b for a, b in pairwise([-1, *clipped, states]))
            if not (
                node.domain.clips
                and before < k < len(record.steps)
                and clipped
                and ascending
                and bounded[list(clipped)].all()
            ):
                raise _mismatch(record, f"step {k} cannot clip the states {list(clipped)}")
            clip[first + k] = len(masks)
            mask = np.zeros(states, bool)
            mask[list(clipped)] = True
            masks.append(np.packbits(mask))
    if not node.domain.clips:
        return None, None
    return clip, np.array(masks, np.uint8).reshape(len(masks), -1 if masks else (states + 7) // 8)
