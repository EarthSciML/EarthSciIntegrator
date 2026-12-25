"""Replay: a run whose steps and decisions are those of a tape (spec/tape.md §3)."""

from collections import defaultdict
from dataclasses import replace
from itertools import pairwise

import numpy as np

from ..clock import (
    LeafSteps,
    RecordedSolutions,
    RunClock,
    build_clock,
    invocations,
    schedule_visits,
)
from ..errors import ConfigError, ReplayMismatchError
from ..plan import LoadedPlan
from ..problem import RunSpec
from ..program.context import BuildContext, build_context
from ..schedule import MapNode, SolveNode, StepOptions, SubcycleNode, walk
from ..time_arithmetic import eps, landing_tolerance
from .driver import Stepper, first_checkpoint, spec_of
from .results import Checkpoint, ForwardRun
from .tape import (
    LeafRecord,
    MacroRecord,
    MapRecord,
    Planned,
    SolveRecord,
    SubcycleRecord,
    Tape,
    TapeRecord,
    chooses_macro_steps,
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

    `u0` and `p` are those the recorded run was given. A `solve` node takes its solution from the
    tape and solves nothing. On the same device the states are those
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
        self._tape = tape
        if tape is not None:
            clock = _clock_with(tape, clock, context)
            context = build_context(spec, replayed=True)
        self._spec, self._context = spec, context
        self._stepper = Stepper(spec, context, clock)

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
        paths = [record.path for record in given]
        first = paths.index(made[0].path) if made else 0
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
    return _clock_with(tape, clock, context)


def _clock_with(tape: Tape, clock: RunClock, context: BuildContext) -> RunClock:
    """Return a run's times with the steps of its tape."""
    records = _in_one_macro_step(tape, context) if chooses_macro_steps(context) else tape
    return recorded_clock(clock, context, records)


def _mismatch(record: TapeRecord | Planned, why: str) -> ReplayMismatchError:
    return ReplayMismatchError(f"the tape does not fit the run at record {record.path!r}: {why}")


def _in_one_macro_step(tape: Tape, context: BuildContext) -> Tape:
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
    for leaf, macro in zip(leaves, macros, strict=False):
        if not isinstance(leaf, LeafRecord) or len(leaf.steps) != 1:
            raise _mismatch(leaf, "the leaf takes one step in each macro step")
        if not isinstance(macro, MacroRecord) or (macro.t, macro.dt) != (leaf.t, leaf.dt):
            raise _mismatch(macro, "the macro step is not its leaf's step")
        whole.append(leaf)
    if len(leaves) != len(macros) or not whole:
        raise ReplayMismatchError("the tape does not end with a macro step")
    t = whole[0].t
    dt = whole[-1].t + whole[-1].dt - t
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


def recorded_clock(clock: RunClock, context: BuildContext, tape: Tape) -> RunClock:
    """Return the times of a run with the steps of every leaf, those of a tape included.

    `clock` and `context` are the run's own. Every record is compared with what the schedule
    makes: its path, its interval, and all of it that does not depend on the state.
    """
    of_leaf: dict[str, list[LeafRecord]] = defaultdict(list)
    of_solve: dict[str, list[SolveRecord]] = defaultdict(list)
    widths = dict(zip(context.solve_numbers, context.solve_widths, strict=True))
    fixed = {leaf.node: leaf for leaf in clock.leaves}
    planned = planned_invocations(clock, context, 0, clock.macro.count)
    records = iter(tape.records)
    for expected in planned:
        record = next(records, None)
        if record is None:
            raise _mismatch(expected, "the tape ends before it")
        if record.path != expected.path:
            raise _mismatch(record, f"the schedule has {expected.path!r} here")
        if chooses_macro_steps(context):
            # The end of the run is not on such a tape, only the start of each step.
            same = record.t == expected.t
        else:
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
            case SolveRecord() if isinstance(node, SolveNode):
                if (len(record.z), len(record.last_pass)) != widths[node.id]:
                    raise _mismatch(
                        record, "the node has another number of unknowns or of last-pass values"
                    )
                actions = len(record.recover)
                if record.recover != node.recovery_actions[:actions]:
                    raise _mismatch(record, f"the node does not recover by {record.recover}")
                of_solve[node.id].append(record)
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
    visits, _ = schedule_visits(context, clock.macro.bounds)
    return replace(
        clock,
        leaves=tuple(leaves[node_id] for node_id in numbered),
        solutions=tuple(
            RecordedSolutions(
                macro=invocations(node_id, visits)[0],
                z=np.array([record.z for record in of_solve[node_id]]),
                last_pass=np.array([record.last_pass for record in of_solve[node_id]]),
            )
            for node_id in context.solve_numbers
        ),
    )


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
    for k, ((t, h), reached) in enumerate(zip(record.steps, ends, strict=True)):
        follows = reached == t + h
        if not follows and (reached == end or reached in stops):
            follows = abs(t + h - reached) <= landing_tolerance(np, t, reached)
        if not (h > 0 and follows):
            raise _mismatch(record, f"step {k}, of {h} from {t}, does not end at {reached}")
    return ends


def _recorded_clips(
    node: StepOptions, context: BuildContext, records: list[LeafRecord], first_step: np.ndarray
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return `LeafSteps.clip` and `LeafSteps.clipped` for the steps of a tape."""
    states = context.positions(node).size
    clip = np.full(first_step[-1], -1)
    masks: list[np.ndarray] = []
    for record, first in zip(records, first_step.tolist(), strict=False):
        for (k, clipped), before in zip(
            record.clips, [-1, *(k for k, _ in record.clips)], strict=False
        ):
            ascending = all(a < b for a, b in pairwise([-1, *clipped, states]))
            if not (node.domain.clips and before < k < len(record.steps) and clipped and ascending):
                raise _mismatch(record, f"step {k} cannot clip the states {list(clipped)}")
            clip[first + k] = len(masks)
            mask = np.zeros(states, bool)
            mask[list(clipped)] = True
            masks.append(np.packbits(mask))
    if not node.domain.clips:
        return None, None
    return clip, np.array(masks, np.uint8).reshape(len(masks), -1 if masks else (states + 7) // 8)
