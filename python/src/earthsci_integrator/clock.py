"""The host's side of time: macro steps, stops, and the steps of fixed-step leaves.

Everything here is NumPy. Nothing depends on the state, so all of it is known before the
first program call. It applies to runs with a fixed macro step, and to runs of a single
leaf that chooses its own steps, whose one macro step is the whole run. A step is computed for
all the invocations it occurs in at once, so the work is a few array operations per step
of the longest invocation, not per step of the run.
"""

from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any

import numpy as np

from .errors import ConfigError, UnsupportedError
from .output_checks import describe
from .problem import Problem, RunSpec
from .program.carry import SegmentInputs, SolutionTable, StepTable
from .program.context import BuildContext, visits_per_macro_step
from .program.forcing import ForcingEpochs
from .program.step_counts import FixedStepCalls, counted_by_host
from .schedule import (
    CoupledNode,
    EveryNode,
    MaximumLimit,
    ScheduleNode,
    SequenceNode,
    SolveNode,
    SplitExplicitNode,
    StepOptions,
    StrangNode,
    SubcycleNode,
    walk,
)
from .tableau import tableau
from .time_arithmetic import (
    eps,
    landing_tolerance,
    macro_bound,
    midpoint,
    stop_rule,
    substep_bounds,
)


@dataclass(frozen=True, kw_only=True, eq=False)
class MacroSteps:
    """The macro steps of a run."""

    bounds: np.ndarray
    """f64[N + 1]: the boundaries, from t0 to t_f."""
    reasons: tuple[str, ...]
    """Why each step has its size: `"step.dt"`, or `"tstop"` for one that ends at `tf`
    before it reaches that size."""

    @property
    def count(self) -> int:
        return len(self.reasons)


@dataclass(frozen=True, kw_only=True, eq=False)
class Visit:
    """One place in the execution order of a macro step at which a node runs.

    A node runs several times in a macro step, and so has several visits, below a `strang`
    or a `subcycle` node. The arrays have one entry per macro step in which it runs.
    """

    node: ScheduleNode
    macro: np.ndarray
    """int64: the macro steps, ascending."""
    t0: np.ndarray
    """f64: the start of the node's interval in each."""
    t1: np.ndarray
    """f64: its end."""


@dataclass(frozen=True, kw_only=True, eq=False)
class LeafSteps:
    """Every step of one leaf in a run, or every substep of one `subcycle` node.

    They are in execution order.

    The first group of arrays has one entry per invocation, the second one per step.
    """

    node: str
    """The id of the leaf or the `subcycle` node."""
    macro: np.ndarray
    """int64: the macro step of each invocation."""
    occurrence: np.ndarray
    """int64: the invocations of the leaf before it in the same macro step."""
    t0: np.ndarray
    """f64: the start of the invocation's interval."""
    t1: np.ndarray
    """f64: its end."""
    steps: np.ndarray
    """int64: the number of steps in the invocation."""
    first_step: np.ndarray
    """int64[invocations + 1]: the steps before each invocation, and their total."""

    t: np.ndarray
    """f64: the start of each step."""
    h: np.ndarray
    """f64: its size, as recorded on the tape."""
    computed: np.ndarray
    """bool: false for a stop step too short to compute, whose table row has size 0."""
    output: np.ndarray
    """int64: the position in `RunClock.output_times` of the output that falls on the end
    of the step, inside a macro step, or -1."""
    clip: np.ndarray | None = None
    """int64: the row of `clipped` for each step, or -1 for one that clipped nothing. `None`
    for a leaf that does not clip its states, and unless the steps are those of a tape."""
    clipped: np.ndarray | None = None
    """uint8[clipping steps, bytes]: the states each one clipped, as in `ClipRecords`."""

    def within(self, first: int, last: int) -> tuple[slice, slice]:
        """Return the invocations and the steps of macro steps `first` to `last - 1`."""
        start, end = np.searchsorted(self.macro, [first, last])
        return slice(start, end), slice(self.first_step[start], self.first_step[end])


@dataclass(frozen=True, kw_only=True, eq=False)
class RecordedSolutions:
    """The solutions of a `solve` node on a tape, one row for each invocation of the run."""

    macro: np.ndarray
    """The macro step of each invocation, ascending."""
    z: np.ndarray
    last_pass: np.ndarray
    actions: np.ndarray
    active: np.ndarray
    """These are as in `SolutionTable`."""

    def most_within(self, capacity: int) -> int:
        """Return the most invocations that any `capacity` macro steps in a row have, or 1."""
        ends = np.searchsorted(self.macro, self.macro + capacity)
        return int(np.max(ends - np.arange(self.macro.size), initial=1))


@dataclass(frozen=True, kw_only=True, eq=False)
class RunClock:
    """All the times of a run."""

    macro: MacroSteps
    """If limits choose the macro steps, it is the whole run as one."""
    stops: np.ndarray
    """f64: what `stop_times` returns, with each stop that falls on a macro-step boundary
    moved to it. If limits choose the macro steps, the firing times of the `every` nodes are
    among them."""
    stop_is_output: np.ndarray
    """bool: whether an output inside a macro step falls on each stop."""
    leaves: tuple[LeafSteps, ...]
    """Indexed by `BuildContext.table_numbers`."""
    subcycles: tuple[LeafSteps, ...]
    """Indexed by `BuildContext.subcycle_numbers`."""
    output_times: np.ndarray
    """f64: every time at which the state is handed to the host, ascending: those of
    `RunSpec.output_times` and of the output streams."""
    reported: np.ndarray
    """bool: whether each output time is one of `RunSpec.output_times`."""
    stream_outputs: tuple[np.ndarray, ...]
    """For each output stream, the positions in `output_times` of its records after the first."""
    accepted_times: np.ndarray
    """f64: the time that the run reaches at each output time, which is the macro-step boundary
    that it falls on, if any. The records of streams have these."""
    output_steps: np.ndarray
    """int64: for each output time, the macro steps completed when it is reached. An
    output inside a macro step has the number completed at the end of that step. -1 if limits
    choose the macro steps."""
    output_ends: np.ndarray
    """f64: the macro-step boundary at which the host takes each output, its own time or the
    end of the macro step that it falls in."""
    output_inside: np.ndarray
    """bool: whether each output falls inside a macro step."""
    restart_times: np.ndarray
    """f64: the macro-step boundaries at which a restart file is written, ascending."""
    changes: np.ndarray = field(default_factory=lambda: np.empty(0))
    """f64: the times inside macro steps at which data changes, ascending."""
    cuts: np.ndarray = field(default_factory=lambda: np.empty(0))
    """f64: the times inside macro steps at which the host acts, ascending: `changes` and the
    times of the streams' records."""
    solutions: tuple[RecordedSolutions, ...] = ()
    """Those of a replay's tape, indexed by `BuildContext.solve_numbers`."""


def stop_times(spec: RunSpec) -> np.ndarray:
    """Return every tstop of a run, ascending and unique, ending with t_f.

    They are the times at which the host has something to do, which are tstops whether or
    not `step.hit` names their source (spec/device.md §1): the output times, the restart
    times and the times a forcing buffer changes. The multiples of `hit_multiples`, which
    count from time zero, are added (spec/run-config.md §5). A problem has no event times,
    so `events` adds nothing. The record times of output streams are not among them.
    """
    t0, tf = spec.tspan
    config = spec.config
    sources = [spec.output_times, spec.forcing_times, np.array([tf])]
    if config.restart is not None:
        sources.append(np.array(config.restart.times, dtype=float))
    if (multiple := config.step.hit_multiples) is not None:
        if not multiple > 0:
            raise ConfigError(f"step.hit_multiples must be positive, not {multiple}")
        # One more on each side than the division gives, in case it rounded.
        sources.append(
            np.arange(np.floor(t0 / multiple) - 1, np.ceil(tf / multiple) + 2) * multiple
        )
    times = np.unique(np.concatenate(sources))
    return times[(times > t0) & (times <= tf)]


def sample_slots(clock: RunClock) -> np.ndarray:
    """Return the slot of `Records.samples` that holds each output when its macro step ends, or
    -1 for an output on a macro-step boundary."""
    steps = clock.output_steps[clock.output_inside]
    slots = np.full(clock.output_steps.size, -1)
    slots[clock.output_inside] = np.arange(steps.size) - np.searchsorted(steps, steps)
    return slots


def _placed(stops: np.ndarray, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the tstops with `times` among them, and the tstop that each of `times` is.

    One within the landing tolerance of a tstop is that tstop, the nearest one, and any other
    becomes a tstop too (spec/run-config.md §7.3).
    """
    above = np.searchsorted(stops, times)
    near = stops[np.clip([above - 1, above], 0, stops.size - 1)]
    nearest = near[np.argmin(np.abs(near - times), axis=0), np.arange(times.size)]
    falls = np.abs(nearest - times) <= landing_tolerance(np, nearest, times)
    placed = np.where(falls, nearest, times)
    return np.union1d(stops, placed), placed


def _with_streams(
    spec: RunSpec, stops: np.ndarray
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, ...]]:
    """Return the tstops with those of the streams, the output times and each stream's own."""
    streams = []
    for sink in spec.config.output.sinks if spec.config.output is not None else ():
        times = np.array(sink.times, dtype=float)
        stops, placed = _placed(stops, times)
        streams.append(placed)
    outputs = np.unique(np.concatenate([spec.output_times, *streams]))
    return stops, outputs, tuple(streams)


def _stream_outputs(
    spec: RunSpec,
    output_times: np.ndarray,
    stream_times: tuple[np.ndarray, ...],
    accepted_times: np.ndarray,
) -> tuple[np.ndarray, ...]:
    """Return `RunClock.stream_outputs`, after checking that no two records share a time."""
    positions = tuple(np.searchsorted(output_times, times) for times in stream_times)
    for number, own in enumerate(positions):
        shared = np.flatnonzero(np.diff(accepted_times[own]) <= 0)
        if shared.size > 0:
            assert spec.config.output is not None
            raise ConfigError(
                f"the stream {describe(spec.config.output.sinks[number])}: successive records "
                f"share the stop at t = {accepted_times[own][shared[0]]}"
            )
    return positions


def _restart_times(spec: RunSpec, bounds: np.ndarray) -> np.ndarray:
    """Return the macro-step boundary at which each restart file is written."""
    times = np.array(spec.config.restart.times if spec.config.restart is not None else (), float)
    steps = boundary_of(times, bounds)
    if np.any(steps < 0):
        raise ConfigError(
            f"the restart time {times[steps < 0][0]} is not on a boundary of the macro steps of "
            f"step.dt = {spec.config.step.dt}"
        )
    return bounds[steps]


def macro_steps(t0: float, tf: float, dt: float, stops: np.ndarray) -> MacroSteps:
    """Return the macro steps of a fixed `step.dt` (spec/run-config.md §5).

    Boundary k is `t0 + k * dt`, or the stop within the landing tolerance of it. The stop
    rule decides which step is the last, and that one ends at `tf`.
    """
    if not dt > 0:
        raise ConfigError(f"step.dt must be positive, not {dt}")
    # The division only says how many candidates are enough.
    candidates = int(np.ceil((tf - t0) / dt)) + 2
    bounds = np.asarray(macro_bound(np, t0, dt, np.arange(candidates)), dtype=float)
    bounds[1:] = _snapped(bounds[1:], stops)
    size, last = stop_rule(np, bounds, dt, tf)
    # A boundary that falls on t_f ends the run too.
    last[:-1] |= bounds[1:] == tf
    final = int(np.argmax(last))
    shortened = size[final] < dt - landing_tolerance(np, bounds[final], tf)
    return MacroSteps(
        bounds=np.append(bounds[: final + 1], tf),
        reasons=("step.dt",) * final + ("tstop" if shortened else "step.dt",),
    )


def _snapped(bounds: np.ndarray, stops: np.ndarray) -> np.ndarray:
    """Return each boundary, or the earliest stop within the landing tolerance of it."""
    if stops.size == 0:
        return bounds
    earliest = np.searchsorted(stops, bounds - landing_tolerance(np, bounds, bounds))
    stop = stops[np.minimum(earliest, stops.size - 1)]
    return np.where(np.abs(stop - bounds) <= landing_tolerance(np, stop, bounds), stop, bounds)


def boundary_of(times: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    """Return the number of the boundary after t0 that each time falls on, or -1."""
    above = np.clip(np.searchsorted(bounds, times), 1, bounds.size - 1)
    result = np.full(times.size, -1)
    for candidate in (above, np.maximum(above - 1, 1)):
        bound = bounds[candidate]
        falls = np.abs(times - bound) <= landing_tolerance(np, times, bound)
        result = np.where((result < 0) & falls, candidate, result)
    return result


def next_firing(period: float, phase: float, t: np.ndarray) -> np.ndarray:
    """Return the first `phase + k * period`, with `k >= 0`, at or after each time `t`."""
    # One less than the division gives, in case it rounded up.
    k = np.maximum(np.floor((t - phase) / period) - 1, 0)
    while np.any(early := phase + k * period < t):
        k = k + early
    return phase + k * period


def firing_times(node: EveryNode, t0: float, tf: float) -> np.ndarray:
    """Return the firing times of an `every` node in (t0, tf], ascending."""
    first = max(np.floor((t0 - node.phase) / node.period) - 1, 0)
    last = max(np.ceil((tf - node.phase) / node.period) + 1, 0)
    times = node.phase + np.arange(first, last + 1) * node.period
    return times[(times > t0) & (times <= tf)]


def schedule_visits(context: BuildContext, bounds: np.ndarray) -> tuple[Visit, ...]:
    """Walk the schedule once, over all the macro steps between `bounds`.

    Returns the visits of the nodes that do something, in the order they finish within a
    macro step. `sequence`, `strang` and `every` nodes have none, nor do `split_explicit` nodes,
    whose steps follow from their intervals. Nothing has any whose intervals the host cannot
    know before the run: what is below a `subcycle` that chooses its substeps, or below an
    `every` node that can fire twice in a macro step.
    """
    macro = np.arange(bounds.size - 1)
    visits: list[Visit] = []
    often = visits_per_macro_step(context.config.schedule)

    def enter(node: ScheduleNode, macro: np.ndarray, t0: np.ndarray, t1: np.ndarray) -> None:
        match node:
            case SequenceNode():
                for child in node.children:
                    enter(child, macro, t0, t1)
                return
            case SplitExplicitNode():
                return
            case StrangNode():
                middle = midpoint(np, t0, t1)
                *halves, whole = node.children
                for child in halves:
                    enter(child, macro, t0, middle)
                enter(whole, macro, t0, t1)
                for child in reversed(halves):
                    enter(child, macro, middle, t1)
                return
            case EveryNode():
                if often[node.id] > 1:
                    return
                fired = next_firing(node.period, node.phase, t0) < t1
                ends = t1[fired]
                # The child's interval starts at the end of the firing before.
                starts = np.concatenate([bounds[:1], ends])[: ends.size]
                enter(node.child, macro[fired], starts, ends)
                return
            case SubcycleNode() if node.n is not None:
                for i in range(node.n):
                    enter(node.child, macro, *substep_bounds(np, t0, t1, node.n, i))
        visits.append(Visit(node=node, macro=macro, t0=t0, t1=t1))

    enter(context.config.schedule, macro, bounds[:-1], bounds[1:])
    return tuple(visits)


def build_clock(spec: RunSpec, context: BuildContext) -> RunClock:
    """Walk the schedule over the whole run and return its times.

    Inside an invocation each step ends at its start plus its size, added up as the host
    runtimes do, and the steps that reach a stop end at the stop. The macro-step
    boundaries are products instead (`macro_steps`).

    Raises `ConfigError` when a stop falls inside a macro step, unless the schedule is a
    single leaf with a `dt` of its own, which lands on it. Raises `UnsupportedError` for an
    `every` node whose interval begins in an epoch of the data before that of the macro step.
    """
    catches_up = spec.forcing_times.size > 0 and len(context.every_numbers) > 0
    if context.has_limited_steps:
        if catches_up:
            _refuse_older_data(spec, (), np.empty(0))
        return _limited_clock(spec)
    stops, *_ = _with_streams(spec, stop_times(spec))
    macro = _macro_steps(spec, stops)
    clock = clock_over(spec, context, macro, stops)
    if catches_up:
        _refuse_older_data(spec, schedule_visits(context, macro.bounds), macro.bounds)
    return clock


def _limited_clock(spec: RunSpec) -> RunClock:
    """Return the times of a run whose macro steps are chosen as it goes.

    The host then knows the stops only. All of them end a macro step.
    """
    config, t0 = spec.config, spec.tspan[0]
    firings = [
        firing_times(node, *spec.tspan)
        for node in walk(config.schedule)
        if isinstance(node, EveryNode)
    ]
    others = stop_times(replace(spec, config=replace(config, restart=None)))
    stops = np.unique(np.concatenate([others, *firings]))
    restarts = np.array(config.restart.times if config.restart is not None else (), float)
    stops, restarts = _placed(stops, restarts)
    stops, output_times, stream_times = _with_streams(spec, stops)
    outputs = output_times.size
    return RunClock(
        macro=MacroSteps(bounds=np.array(spec.tspan), reasons=("tstop",)),
        stops=stops,
        stop_is_output=np.zeros(stops.size, bool),
        leaves=(),
        subcycles=(),
        output_times=output_times,
        reported=np.isin(output_times, spec.output_times),
        stream_outputs=_stream_outputs(spec, output_times, stream_times, output_times),
        accepted_times=output_times,
        output_steps=np.full(outputs, -1),
        output_ends=output_times,
        output_inside=np.zeros(outputs, bool),
        restart_times=restarts[restarts > t0],
    )


def clock_over(
    spec: RunSpec, context: BuildContext, macro: MacroSteps, stops: np.ndarray
) -> RunClock:
    """Return the times of a run over given macro steps.

    The steps of a leaf and the substeps of a node that the host cannot know are left out.
    """
    stops, output_times, stream_times = _with_streams(spec, stops)
    root = spec.config.schedule
    boundary = boundary_of(stops, macro.bounds)
    inside = stops[boundary < 0]
    if inside.size > 0 and not (isinstance(root, StepOptions) and not root.takes_one_step):
        raise ConfigError(
            f"the stop at {inside[0]} is not on a boundary of the macro steps of step.dt = "
            f"{spec.config.step.dt}, and the schedule is not a single leaf that lands on it"
        )
    on_boundary = boundary_of(output_times, macro.bounds)
    output_inside = on_boundary < 0
    outputs = np.where(output_inside, output_times, np.nan)
    accepted_times = np.where(output_inside, output_times, macro.bounds[on_boundary])
    output_steps = np.where(output_inside, np.searchsorted(macro.bounds, output_times), on_boundary)
    visits = schedule_visits(context, macro.bounds)
    leaves = {
        node.id: _leaf_steps(node, visits, inside, outputs)
        for node in walk(root)
        if isinstance(node, StepOptions) and node.id in context.table_numbers
    }
    subcycles = {
        node.id: _substeps(node, visits)
        for node in walk(root)
        if isinstance(node, SubcycleNode) and node.id in context.subcycle_numbers
    }
    changes = np.intersect1d(inside, spec.forcing_times)
    return RunClock(
        macro=macro,
        stops=np.where(boundary < 0, stops, macro.bounds[boundary]),
        stop_is_output=(boundary < 0) & np.isin(stops, output_times),
        leaves=tuple(leaves[node_id] for node_id in context.table_numbers),
        subcycles=tuple(subcycles[node_id] for node_id in context.subcycle_numbers),
        output_times=output_times,
        reported=np.isin(output_times, spec.output_times),
        stream_outputs=_stream_outputs(spec, output_times, stream_times, accepted_times),
        accepted_times=accepted_times,
        output_steps=output_steps,
        output_ends=macro.bounds[output_steps],
        output_inside=output_inside,
        restart_times=_restart_times(spec, macro.bounds),
        changes=changes,
        cuts=np.union1d(changes, np.intersect1d(inside, np.concatenate([[], *stream_times]))),
    )


def _refuse_older_data(spec: RunSpec, visits: tuple[Visit, ...], bounds: np.ndarray) -> None:
    """Refuse a node that an `every` node runs from an epoch before that of the macro step.

    A step from there would cross the start of an epoch. The specification has no step do so
    (spec/methods.md §10), but lets only a leaf that is the whole schedule land on such a time
    (§3.3), and does not say what a step that crosses it reads. A solve is evaluated at the start
    of its interval (§15.1), whose data the device no longer has. Maps are evaluated in the macro
    step, so they are not concerned.

    Without visits of a node, it is refused if its `every` node fires after a change at all,
    because the firing before has most likely ended earlier than the change.
    """
    for every in walk(spec.config.schedule):
        if not isinstance(every, EveryNode):
            continue
        fires = firing_times(every, *spec.tspan)
        for node in walk(every.child):
            changes = _snapped(_changes_of(node, spec), bounds)
            if changes.size == 0:
                continue
            own = [visit for visit in visits if visit.node.id == node.id]
            crosses = not own and np.any((fires >= changes[0]) & (fires < spec.tspan[1]))
            for visit in own:
                begins, runs = (
                    np.searchsorted(changes, times, side="right")
                    for times in (visit.t0, bounds[visit.macro])
                )
                crosses |= np.any(begins < runs)
            if crosses:
                raise UnsupportedError(
                    "data that changes in the interval of an every node", node.id
                )


def _changes_of(node: ScheduleNode, spec: RunSpec) -> np.ndarray:
    """Return the times after the start of a run at which data changes that a node reads.

    It is data that the node reads in steps from the start of its interval, or there. What does
    not say which buffers it reads is taken to read all of them.
    """
    buffers, (t0, tf) = spec.problem.forcing, spec.tspan
    reads: set[int] = set()
    for each in _evaluated_from_the_start(node, spec.problem):
        reads.update(getattr(each, "buffers", range(len(buffers))))
    times = [buffer.times for number, buffer in enumerate(buffers) if number in reads]
    changes = np.unique(np.concatenate([np.empty(0), *times]))
    return changes[(changes > t0) & (changes <= tf)]


def _evaluated_from_the_start(node: ScheduleNode, problem: Problem) -> list[Any]:
    """Return what a node itself evaluates at the start of its interval or in steps from there.

    What the problem does not have is `None`.
    """
    match node:
        case CoupledNode() if (solve := node.initialization) is not None:
            more = [x for name in solve.operators for x in problem.algebraic[name].evaluated]
            return [*(problem.operators.get(name) for name in node.evaluated), *more]
        case StepOptions():
            return [problem.operators.get(name) for name in node.evaluated]
        case SplitExplicitNode():
            maps = [problem.maps.get(name) for name in node.stage_map]
            return [*(problem.operators.get(name) for name in node.operators), *maps]
        case SolveNode():
            equations = problem.algebraic.get(node.operator)
            others = equations.evaluated if equations is not None else ()
            return [problem.operators.get(node.operator), *others]
        case SubcycleNode():
            limits = [limit for limit in node.limits if not isinstance(limit, MaximumLimit)]
            own: list[Any] = [problem.limits.get(limit.source) for limit in limits]
            if node.tolerance is not None and node.tolerance.locate:
                own.append(problem.switching.get(node.id))
            return own
        case SequenceNode():
            return [handed.sample for handed in problem.handed if handed.node == node.id]
    return []


def _macro_steps(spec: RunSpec, stops: np.ndarray) -> MacroSteps:
    """Return the macro steps of a run: one, when a single leaf chooses all of its steps."""
    (t0, tf), step, root = spec.tspan, spec.config.step, spec.config.schedule
    if step.dt is not None:
        return macro_steps(t0, tf, step.dt, stops)
    if not (isinstance(root, StepOptions) and root.is_adaptive):
        raise ConfigError(
            "only a single node that chooses its own steps runs without step.dt or step.limits"
        )
    return MacroSteps(bounds=np.array([t0, tf]), reasons=("tstop",))


def invocations(
    node_id: str, visits: tuple[Visit, ...]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the macro step, the start and the end of each invocation of a node, in order."""
    own = [visit for visit in visits if visit.node.id == node_id]
    macro = np.concatenate([visit.macro for visit in own])
    order = np.argsort(macro, kind="stable")
    t0 = np.concatenate([visit.t0 for visit in own])[order]
    t1 = np.concatenate([visit.t1 for visit in own])[order]
    return macro[order], t0, t1


def _substeps(node: SubcycleNode, visits: tuple[Visit, ...]) -> LeafSteps:
    """Return the substeps of a `subcycle` node of `n` equal ones."""
    assert node.n is not None
    macro, t0, t1 = invocations(node.id, visits)
    start, end = substep_bounds(np, t0[:, None], t1[:, None], node.n, np.arange(node.n))
    t = start.ravel()
    return LeafSteps(
        node=node.id,
        macro=macro,
        occurrence=_occurrences(macro),
        t0=t0,
        t1=t1,
        steps=np.full(macro.size, node.n),
        first_step=node.n * np.arange(macro.size + 1),
        t=t,
        h=(end - start).ravel(),
        computed=np.ones(t.size, bool),
        output=np.full(t.size, -1),
    )


def _occurrences(macro: np.ndarray) -> np.ndarray:
    """Return how many invocations come before each one in the same macro step."""
    return np.arange(macro.size) - np.searchsorted(macro, macro)


def _leaf_steps(
    node: StepOptions, visits: tuple[Visit, ...], inside: np.ndarray, outputs: np.ndarray
) -> LeafSteps:
    """Return the steps of a leaf.

    `inside` holds the stops inside macro steps, and `outputs` the output times there,
    with NaN in place of the others.
    """
    macro, t0, t1 = invocations(node.id, visits)
    size = np.full(t0.size, node.dt) if isinstance(node.dt, int | float) else t1 - t0

    # Each round takes the next step of every invocation that has not reached its end.
    reached = t0.copy()
    active = np.flatnonzero(t0 < t1)
    following = np.append(inside, np.inf)
    rounds = [(active[:0], t0[:0], t0[:0], t0[:0], t0[:0] < 0)]
    while active.size > 0:
        t = reached[active]
        stop = np.minimum(following[np.searchsorted(inside, t, side="right")], t1[active])
        h, lands = stop_rule(np, t, size[active], stop)
        end = np.where(lands, stop, t + h)
        if np.any(end <= t):
            raise ConfigError(f"leaf {node.id!r}: a step of dt = {node.dt} does not advance time")
        rounds.append((active, t, h, end, ~lands | (h >= eps(np, t))))
        reached[active] = end
        active = active[end < t1[active]]
    invocation, t, h, end, computed = map(np.concatenate, zip(*rounds, strict=True))
    order = np.argsort(invocation, kind="stable")
    invocation, t, h, end, computed = (x[order] for x in (invocation, t, h, end, computed))

    output = np.full(t.size, -1)
    wanted = np.flatnonzero(np.isfinite(outputs))
    if wanted.size > 0:
        # The step that lands on a stop ends at the stop's own bits, and only a leaf that
        # is the whole schedule gets here, so its ends increase over the run.
        output[np.searchsorted(end, outputs[wanted])] = wanted
    steps = np.bincount(invocation, minlength=t0.size)
    return LeafSteps(
        node=node.id,
        macro=macro,
        occurrence=_occurrences(macro),
        t0=t0,
        t1=t1,
        steps=steps,
        first_step=np.concatenate([[0], np.cumsum(steps)]),
        t=t,
        h=h,
        computed=computed,
        output=output,
    )


@lru_cache(maxsize=1)
def table_sizes(
    clock: RunClock, capacity: int
) -> tuple[tuple[tuple[int, int, int], ...], int, tuple[int, ...]]:
    """Return the most entries that any `capacity` macro steps in a row need.

    They are the invocations, the steps and the clipping steps of each table, the number
    of stops and the invocations of each solve node.
    """
    first = np.arange(clock.macro.count)
    last = np.minimum(first + capacity, clock.macro.count)
    tables = []
    for leaf in (*clock.leaves, *clock.subcycles):
        start, end = (np.searchsorted(leaf.macro, k) for k in (first, last))
        first_step, end_step = leaf.first_step[start], leaf.first_step[end]
        clips = 0
        if leaf.clip is not None:
            before = np.concatenate([[0], np.cumsum(leaf.clip >= 0)])
            clips = int((before[end_step] - before[first_step]).max())
        tables.append((int((end - start).max()), int((end_step - first_step).max()), clips))
    start, end = (
        np.searchsorted(clock.stops, clock.macro.bounds[k], side="right") for k in (first, last)
    )
    solutions = tuple(node.most_within(capacity) for node in clock.solutions)
    return tuple(tables), int((end - start).max()), solutions


def segment_inputs(
    clock: RunClock,
    context: BuildContext,
    first: int,
    count: int,
    *,
    capacity: int,
    forcing: ForcingEpochs | None = None,
    kept: np.ndarray | None = None,
) -> SegmentInputs:
    """Return the inputs for `count` macro steps from number `first`, padded.

    `kept` says of each macro-step boundary of the run whether the program is to store a
    checkpoint there. Without it the program has no place for one.

    The result has the same shapes for every segment of a run, so one program serves all.
    A table holds the most rows that any `capacity` macro steps need and one more, so a
    leaf never reads past its end, not even when it looks at the row after its last step.
    The arrays are NumPy's.
    """
    if not (0 < count <= capacity and 0 <= first <= clock.macro.count - count):
        raise ValueError(f"{count} macro steps from number {first}, at most {capacity}")
    last = first + count
    sizes_of_tables, stop_size, solution_sizes = table_sizes(clock, capacity)
    bounds = clock.macro.bounds
    start, end = np.searchsorted(clock.stops, bounds[[first, last]], side="right")
    in_segment = slice(start, end)
    stops = clock.stops[in_segment]

    def table(leaf: LeafSteps, invocations: int, rows: int, clips: int) -> StepTable:
        calls, steps = leaf.within(first, last)
        clip = clipped = None
        if leaf.clip is not None and leaf.clipped is not None:
            own = leaf.clip[steps]
            clip = _padded(_slots(own >= 0), rows + 1, -1, np.int32)
            clipped = _padded(leaf.clipped[own[own >= 0]], clips + 1, 0, np.uint8)
        return StepTable(
            steps=_padded(leaf.steps[calls], invocations + 1, 0, np.int32),
            t=_padded(leaf.t[steps], rows + 1, bounds[last]),
            h=_padded(np.where(leaf.computed[steps], leaf.h[steps], 0.0), rows + 1, 0.0),
            sample=_padded(_slots(leaf.output[steps] >= 0), rows + 1, -1, np.int32),
            clip=clip,
            clipped=clipped,
        )

    def solutions(node: RecordedSolutions, length: int) -> SolutionTable:
        rows = slice(*np.searchsorted(node.macro, [first, last]))
        return SolutionTable(
            z=_padded(node.z[rows], length, 0.0),
            last_pass=_padded(node.last_pass[rows], length, 0.0),
            actions=_padded(node.actions[rows], length, 0, np.int32),
            active=_padded(node.active[rows], length, 0, np.uint8),
        )

    as_array: Any = np.asarray
    return SegmentInputs(
        macro_count=as_array(count, np.int32),
        macro_t0=_padded(bounds[first:last], capacity, bounds[last]),
        macro_t1=_padded(bounds[first + 1 : last + 1], capacity, bounds[last]),
        tables=tuple(
            table(leaf, *sizes)
            for leaf, sizes in zip((*clock.leaves, *clock.subcycles), sizes_of_tables, strict=True)
        ),
        stops=_padded(stops, stop_size + 1, bounds[last]),
        stop_count=as_array(stops.size, np.int32),
        stop_sample=_padded(_slots(clock.stop_is_output[in_segment]), stop_size + 1, -1, np.int32),
        forcing=ForcingEpochs(()) if forcing is None else forcing,
        initial_floor=as_array(eps(np, bounds[0])),
        checkpoint_slot=(
            None
            if kept is None
            else _padded(_slots(kept[first + 1 : last + 1]), capacity, -1, np.int32)
        ),
        solutions=tuple(map(solutions, clock.solutions, solution_sizes)),
    )


def limited_inputs(
    clock: RunClock,
    first: int,
    t: float,
    until: float,
    count: int,
    *,
    capacity: int,
    forcing: ForcingEpochs | None = None,
    kept: np.ndarray | None = None,
) -> SegmentInputs:
    """Return the inputs for at most `count` macro steps from number `first`, at `t`.

    Limits choose the macro steps, and the call ends when they reach the stop `until`. `kept`
    says of the end of each of the `count` whether the program is to store a checkpoint there.
    """
    if not 0 < count <= capacity:
        raise ValueError(f"{count} macro steps from number {first}, at most {capacity}")
    # A macro step passes no stop, so it needs one for each and one to look at.
    most = min(capacity, clock.stops.size)
    stops = clock.stops[np.searchsorted(clock.stops, t, side="right") :][:most]
    as_array: Any = np.asarray
    unused = np.zeros(0)
    return SegmentInputs(
        macro_count=as_array(count, np.int32),
        macro_t0=as_array(unused),
        macro_t1=as_array(unused),
        tables=(),
        stops=_padded(stops, most + 1, np.inf),
        stop_count=as_array(stops.size, np.int32),
        stop_sample=as_array(np.full(most + 1, -1, np.int32)),
        forcing=ForcingEpochs(()) if forcing is None else forcing,
        initial_floor=as_array(eps(np, clock.macro.bounds[0])),
        until=as_array(until, np.float64),
        checkpoint_slot=(None if kept is None else _padded(_slots(kept), capacity, -1, np.int32)),
    )


def _slots(sampled: np.ndarray) -> np.ndarray:
    """Return the slot of each sample, numbered in order, and -1 where there is none."""
    return np.where(sampled, np.cumsum(sampled) - 1, -1)


def _padded(rows: np.ndarray, length: int, value: float, dtype: Any = np.float64) -> Any:
    """Return `rows` with rows of `value` added up to `length`."""
    result = np.full((length, *rows.shape[1:]), value, dtype)
    result[: rows.shape[0]] = rows
    return result


def fixed_step_rhs_calls(clock: RunClock, context: BuildContext, last: int, first: int = 0) -> int:
    """Return the right-hand-side calls that macro steps `first` to `last - 1` count.

    Only the leaves that `counted_by_host` names are counted.
    """
    nodes = {n.id: n for n in walk(context.config.schedule) if isinstance(n, StepOptions)}
    total = 0
    for leaf in clock.leaves:
        node = nodes[leaf.node]
        calls = FixedStepCalls.of(node, context)
        if calls is None or not counted_by_host(node, context):
            continue
        visits, steps = leaf.within(first, last)
        computed, h = leaf.computed[steps], leaf.h[steps]
        total += calls.each * int(np.count_nonzero(computed))
        if calls.reuses:
            follows = np.ones(computed.size, bool)
            starts = leaf.first_step[visits][leaf.steps[visits] > 0]
            follows[starts - steps.start] = False
            if clock.changes.size:
                times = leaf.t[steps]
                indices = np.searchsorted(clock.changes, times)
                follows &= times != clock.changes.take(indices, mode="clip")
            reused = follows[1:] & computed[1:] & computed[:-1]
            if calls.same_size:
                reused &= h[1:] == h[:-1]
            total -= int(np.count_nonzero(reused))
    return total


def fixed_step_factorizations(
    clock: RunClock, context: BuildContext, last: int, first: int = 0
) -> int:
    """Return the matrices that fixed-step leaves factor in macro steps `first` to `last - 1`.

    A Rosenbrock method factors one in each step it computes, from a Jacobian formed for it,
    so this is the number of Jacobians too. An explicit method factors none, and the program
    counts those of the implicit methods.
    """
    methods = {
        node.id: tableau(node.alg).family
        for node in walk(context.config.schedule)
        if isinstance(node, StepOptions) and counted_by_host(node, context)
    }
    return sum(
        int(np.count_nonzero(leaf.computed[leaf.within(first, last)[1]]))
        for leaf in clock.leaves
        if methods.get(leaf.node) == "rosenbrock"
    )
