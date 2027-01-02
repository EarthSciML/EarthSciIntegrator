"""Replay: a run whose steps and decisions are those of a tape (spec/tape.md §3)."""

from collections import defaultdict
from dataclasses import replace
from itertools import pairwise

import numpy as np

from ..clock import (
    LeafSteps,
    MacroSteps,
    RecordedSolutions,
    RunClock,
    build_clock,
    clock_over,
)
from ..errors import ConfigError, ReplayMismatchError
from ..plan import LoadedPlan
from ..problem import RunSpec
from ..program.context import BuildContext, build_context
from ..program.leaf import mask_of
from ..program.limits import ChosenBy
from ..schedule import EveryNode, MapNode, SolveNode, StepOptions, SubcycleNode, walk
from ..time_arithmetic import eps, landing_tolerance
from .driver import Stepper, first_checkpoint, spec_of
from .results import Checkpoint, ForwardRun
from .tape import (
    STEP_CONTROL,
    EveryRecord,
    LeafRecord,
    MacroRecord,
    MapRecord,
    SolveRecord,
    SubcycleRecord,
    Tape,
    TapeRecord,
    chooses_macro_steps,
)
from .walk import Planned, Substep, Substeps, Walk


def replay(
    plan: LoadedPlan | RunSpec,
    tape: Tape,
    *,
    u0: np.ndarray | None = None,
    p: np.ndarray | None = None,
) -> ForwardRun:
    """Repeat a run with the steps its tape records in place of the controllers' choices.

    `u0` and `p` are those the recorded run was given. A `solve` node takes its
    solution from the tape and solves nothing. A replay is another program than the run, so its
    states are those of the run to the tolerance of spec/device.md §15, and bit for bit on the
    CPU if `RunOptions.rounding` is `"reproducible"` for both. It attempts only the accepted
    steps, so `rhs_calls` counts those alone, and `rejected` is the tape's. A tape that does
    not fit the schedule raises `ReplayMismatchError`, which names the record.
    """
    spans = Spans(plan, tape)
    return spans.run(spans.start(u0, p))


class Spans:
    """Runs parts of a run again, each from a checkpoint.

    With the run's `tape` its steps are taken as recorded, and without it the controllers
    choose them again from what the checkpoint holds of them, in the program of the run itself,
    whose states they then give bit for bit. All spans use one compiled program.
    """

    def __init__(self, plan: LoadedPlan | RunSpec, tape: Tape | None = None) -> None:
        spec = spec_of(plan)
        spec = replace(spec, options=replace(spec.options, history=True))
        context = build_context(spec)
        clock = build_clock(spec, context)
        self._tape = tape
        self._places: dict[str, int] = {}
        if tape is not None:
            replayed = build_context(spec, replayed=True)  # refuses what has no replay
            clock = _clock_with(spec, tape, clock, context)
            self._places = {record.path: i for i, record in enumerate(tape.records)}
            context = replayed
        self._spec, self._context = spec, context
        self._stepper = Stepper(spec, context, clock)

    def start(self, u0: np.ndarray | None = None, p: np.ndarray | None = None) -> Checkpoint:
        """Return the start of the run, from the problem's state and parameters by default."""
        return first_checkpoint(self._spec, self._context, u0, p)

    def read_data_again(self) -> None:
        """Have the next run read its data anew, for data that is not what it was."""
        self._stepper.forget_data()

    def run(self, checkpoint: Checkpoint, macro_steps: int | None = None) -> ForwardRun:
        """Run from `checkpoint` over some macro steps, by default to the end of the run.

        The result covers those macro steps only: its first state is the checkpoint's, and its
        counts and its tape begin there.
        """
        result = self._stepper.run(checkpoint, macro_steps)
        if self._tape is None or result.tape is None:
            return result
        # The two have the same paths, so the span is as long in both.
        # The tape of another runtime has no records of its `every` nodes.
        made = [record for record in result.tape.records if record.path in self._places]
        first = self._places[made[0].path] if made else 0
        own = self._tape.records[first : first + len(made)]
        for now, then in zip(made, own, strict=True):
            if isinstance(now, MapRecord) and isinstance(then, MapRecord) and now.mask != then.mask:
                raise _mismatch(then, "the map takes other decisions now")
        rejected = sum(record.rejected for record in own if isinstance(record, LeafRecord))
        return replace(result, tape=Tape(own), rejected=rejected)


def clock_of_run(spec: RunSpec, tape: Tape | None) -> RunClock:
    """Return the times of a run with what its replay takes from the tape.

    `tape` is the run's, and is read only if it has something that the host cannot compute.
    """
    context = build_context(spec)
    clock = build_clock(spec, context)
    chooses = context.recorded_leaves or context.chosen_subcycles or context.has_limited_steps
    # The states that steps clipped and the solutions of solves are on the tape alone.
    if not (chooses or context.clip_bytes or context.solves):
        return clock
    if tape is None:
        raise ConfigError("the run kept no tape, which has what it chose and solved")
    return _clock_with(spec, tape, clock, context)


def _clock_with(spec: RunSpec, tape: Tape, clock: RunClock, context: BuildContext) -> RunClock:
    """Return a run's times with the steps of its tape."""
    records = _in_one_macro_step(tape, context, clock) if chooses_macro_steps(context) else tape
    return recorded_clock(spec, clock, context, records)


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


def recorded_clock(spec: RunSpec, clock: RunClock, context: BuildContext, tape: Tape) -> RunClock:
    """Return the times of a run with the steps of every leaf, those of a tape included.

    `clock` and `context` are the run's own. Every record is compared with what the schedule
    makes: its path, its interval, and all of it that does not depend on the state.
    """
    if context.has_limited_steps:
        macro = _recorded_macro_steps(clock, context, tape)
        clock = clock_over(spec, context, macro, clock.stops)
    widths = dict(zip(context.solve_numbers, context.solve_widths, strict=True))
    of_node: dict[str, list[tuple[Planned, TapeRecord]]] = defaultdict(list)
    fixed = {leaf.node: leaf for leaf in clock.leaves}
    fired = np.full(len(context.every_numbers), clock.macro.bounds[0])
    planned = Walk(context, 0, clock.macro, _recorded_substeps(tape, context), fired)
    records = iter(tape.records)
    listed = any(isinstance(record, EveryRecord) for record in tape.records)
    for expected in planned:
        node = expected.node
        if isinstance(node, EveryNode) and not listed:
            continue  # a tape of another runtime, which has no records of them
        record = next(records, None)
        if record is None:
            raise _mismatch(expected, "the tape ends before it")
        if record.path != expected.path:
            raise _mismatch(record, f"the schedule has {expected.path!r} here")
        same = (record.t, record.dt) == (expected.t, expected.dt)
        if not same:
            interval = f"starts at {expected.t} and is {expected.dt} long"
            raise _mismatch(record, f"its interval, of {record.dt} from {record.t}, {interval}")
        match record:
            case MacroRecord() if node is None:
                if record.reason != clock.macro.reasons[expected.macro]:
                    raise _mismatch(record, f"the reason is not {record.reason!r}")
            case SubcycleRecord() if isinstance(node, SubcycleNode):
                n = len(expected.substeps)
                # Tapes written before had no `groups` without `group`.
                fits = record.groups is None or record.groups == expected.groups
                if record.n != n or not fits:
                    raise _mismatch(record, f"the node takes {n} substeps, not {record.n}")
            case EveryRecord() if isinstance(node, EveryNode):
                if (record.fired, record.interval) != (
                    expected.interval is not None,
                    expected.interval,
                ):
                    raise _mismatch(record, "the node does not fire so")
            case MapRecord() if isinstance(node, MapNode):
                if len(record.mask) != context.decisions.get(node.id, 0):
                    raise _mismatch(record, f"the map does not take {len(record.mask)} decisions")
                time = record.t if record.eval_time is None else record.eval_time
                if time != (expected.t if expected.eval_time is None else expected.eval_time):
                    raise _mismatch(record, f"the map is not evaluated at {time}")
            case SolveRecord() if isinstance(node, SolveNode):
                if (len(record.z), len(record.last_pass)) != widths[node.id]:
                    raise _mismatch(
                        record, "the node has another number of unknowns or of last-pass values"
                    )
                actions = len(record.recover)
                if record.recover != node.recovery_actions[:actions]:
                    raise _mismatch(record, f"the node does not recover by {record.recover}")
            case LeafRecord() if isinstance(node, StepOptions):
                _check_counts(record)
                if (leaf := fixed.get(node.id)) is not None:
                    rows = slice(*leaf.first_step[expected.number : expected.number + 2])
                    own = zip(leaf.t[rows].tolist(), leaf.h[rows].tolist(), strict=True)
                    if record.steps != tuple(own):
                        raise _mismatch(record, "the steps are not those of the leaf's dt")
            case _:
                raise _mismatch(record, "the node is of another kind")
        if node is not None:
            of_node[node.id].append((expected, record))
    if (extra := next(records, None)) is not None:
        raise _mismatch(extra, "the run has ended before it")
    leaves: dict[str, LeafSteps] = {}
    subcycles: list[LeafSteps] = []
    for node in walk(context.config.schedule):
        made = of_node[node.id]
        if isinstance(node, StepOptions):
            taken = [record for _, record in made if isinstance(record, LeafRecord)]
            if (known := fixed.get(node.id)) is None:
                invocations = [expected for expected, _ in made]
                leaves[node.id] = _recorded_steps(node, clock, context, invocations, taken)
            else:
                clip, clipped = _recorded_clips(node, context, taken, known.first_step)
                leaves[node.id] = replace(known, clip=clip, clipped=clipped)
        elif isinstance(node, SubcycleNode):
            subcycles.append(_substeps_of(node, [expected for expected, _ in made]))
    # In the order of the replay's tables. A split_explicit node is counted, but has none.
    numbered = (node_id for node_id in context.leaf_numbers if node_id in leaves)
    return replace(
        clock,
        leaves=tuple(leaves[node_id] for node_id in numbered),
        subcycles=tuple(subcycles),
        solutions=tuple(_solutions_of(node, context, of_node[node.id]) for node in context.solves),
    )


def _solutions_of(
    node: SolveNode, context: BuildContext, made: list[tuple[Planned, TapeRecord]]
) -> RecordedSolutions:
    """Return the solutions of a node on a tape."""
    records = [record for _, record in made if isinstance(record, SolveRecord)]
    unknowns, elements = context.solve_widths[context.solve_numbers[node.id]]
    active = np.zeros((len(records), 2, unknowns), bool)
    for own, record in zip(active, records, strict=True):
        _mark_active(own, node, context, record)
    return RecordedSolutions(
        macro=np.array([planned.macro for planned, _ in made], int),
        z=np.array([record.z for record in records]).reshape(len(records), unknowns),
        last_pass=np.array([record.last_pass for record in records]).reshape(
            len(records), elements
        ),
        actions=np.array([len(record.recover) for record in records], int),
        active=np.packbits(active, axis=2),
    )


def _mark_active(
    active: np.ndarray, node: SolveNode, context: BuildContext, record: SolveRecord
) -> None:
    """Set the elements of the unknowns that a record has at their lower and upper bounds."""
    bounds = context.problem.algebraic[node.operator].bounds
    states, first = {}, 0
    for state in context.states(node):
        states[state.name] = slice(first, first + state.size)
        first += state.size
    for name, sets in record.active.items():
        for own, bound, elements in zip(
            active, bounds.get(name, (None, None)), (sets.lower, sets.upper), strict=True
        ):
            if not elements:
                continue
            size = own[states[name]].size if name in states else 0
            if bound is None or not 0 <= min(elements) <= max(elements) < size:
                raise _mismatch(record, f"{name!r} has no bound at elements {list(elements)}")
            own[states[name]][list(elements)] = True


def _recorded_macro_steps(clock: RunClock, context: BuildContext, tape: Tape) -> MacroSteps:
    """Return the macro steps of a tape, after checking that they fill the run."""
    records = [record for record in tape.records if isinstance(record, MacroRecord)]
    if not records:
        raise ReplayMismatchError("the tape has no macro steps")
    t0, tf = clock.macro.bounds.tolist()
    names = ChosenBy(context.config.step.limits, "tstop").names
    follows = [*(record.t for record in records[1:]), tf]
    for record, start, end in zip(records, [t0, *follows], follows, strict=False):
        if (record.t, record.dt) != (start, end - start):
            raise _mismatch(record, f"the macro step does not go from {start} to {end}")
        if not record.dt > 0 or record.reason not in names:
            raise _mismatch(record, f"no limit gives a step of {record.dt} ({record.reason!r})")
    return MacroSteps(
        bounds=np.array([t0, *follows]), reasons=tuple(record.reason for record in records)
    )


def _recorded_substeps(tape: Tape, context: BuildContext) -> Substeps:
    """Return the function that finds the substeps of an invocation on a tape."""
    of_node: dict[str, list[SubcycleRecord]] = defaultdict(list)
    for record in tape.records:
        if isinstance(record, SubcycleRecord):
            of_node[record.path.partition("/")[2].partition("#")[0]].append(record)

    def substeps(node: SubcycleNode, number: int, t0: float, t1: float) -> list[Substep]:
        own = of_node[node.id]
        if number >= len(own):
            raise ReplayMismatchError(
                f"the tape does not fit the run: it has {len(own)} invocations of {node.id!r}"
            )
        record = own[number]
        if len(record.substeps) != record.n or record.n == 0:
            raise _mismatch(record, "it does not list the substeps that the node chose")
        if node.tolerance is not None and record.n % 2:
            raise _mismatch(record, "the substeps of a tolerance come in pairs")
        if record.substeps[0][0] != t0:
            raise _mismatch(record, f"the first substep does not start at {t0}")
        ends = [*(t for t, _, _ in record.substeps[1:]), t1]
        for (t, h, _), end in zip(record.substeps, ends, strict=True):
            if not (h > 0 and abs(t + h - end) <= landing_tolerance(np, t, end)):
                raise _mismatch(record, f"the substep of {h} from {t} does not end at {end}")
        return [
            Substep(t, end, why) for (t, _, why), end in zip(record.substeps, ends, strict=True)
        ]

    return substeps


def _substeps_of(node: SubcycleNode, invocations: list[Planned]) -> LeafSteps:
    """Return the substeps of every invocation of a node, as its table has them."""
    substeps = [substep for planned in invocations for substep in planned.substeps]
    t = np.array([substep.t for substep in substeps])
    ends = np.array([substep.end for substep in substeps])
    return _table_of(node.id, invocations, [len(p.substeps) for p in invocations], t, ends - t)


def _table_of(
    node_id: str, invocations: list[Planned], counts: list[int], t: np.ndarray, h: np.ndarray
) -> LeafSteps:
    """Return the table of steps `t` and `h`, of which each invocation has its count."""
    macro = np.array([planned.macro for planned in invocations], int)
    return LeafSteps(
        node=node_id,
        macro=macro,
        occurrence=np.arange(macro.size) - np.searchsorted(macro, macro),
        t0=np.array([planned.t for planned in invocations]),
        t1=np.array([planned.end for planned in invocations]),
        steps=np.array(counts, int),
        first_step=np.concatenate([[0], np.cumsum(np.array(counts, int))]),
        t=t,
        h=h,
        computed=np.ones(t.size, bool),
        output=np.full(t.size, -1),
    )


def _check_counts(record: LeafRecord) -> None:
    if record.retcode != "Success":
        raise _mismatch(record, f"the leaf ended with {record.retcode}")
    if record.accepted != len(record.steps):
        raise _mismatch(
            record, f"it counts {record.accepted} accepted steps and lists {len(record.steps)}"
        )


def _recorded_steps(
    node: StepOptions,
    clock: RunClock,
    context: BuildContext,
    invocations: list[Planned],
    records: list[LeafRecord],
) -> LeafSteps:
    """Return the steps that a leaf took, after checking that they fill its intervals."""
    # Only a leaf that is the whole schedule lands on stops inside its interval.
    stops = clock.stops if node is context.config.schedule else clock.stops[:0]
    ends: list[float] = []
    for record, planned in zip(records, invocations, strict=True):
        if chooses_macro_steps(context):
            # The individual steps were checked against their original records.
            ends.extend(t for t, _ in record.steps[1:])
            ends.append(planned.end)
        else:
            ends += _step_ends(record, planned.end, stops)
    t, h = np.array([step for record in records for step in record.steps]).reshape(-1, 2).T
    table = _table_of(node.id, invocations, [len(record.steps) for record in records], t, h)
    output = table.output
    wanted = np.flatnonzero(clock.output_inside)
    if wanted.size > 0:
        times = clock.output_times[wanted]
        rows = np.searchsorted(ends, times)
        missed = np.append(ends, np.nan)[rows] != times
        if np.any(missed):
            where = np.searchsorted(table.first_step, rows[missed][0], side="right") - 1
            time = times[missed][0]
            raise _mismatch(records[min(where, len(records) - 1)], f"no step ends at t = {time}")
        output[rows] = wanted
    clip, clipped = _recorded_clips(node, context, records, table.first_step)
    return replace(
        table,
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
