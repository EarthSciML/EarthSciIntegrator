"""The run loop: compile once, call the program, and act at the stops."""

import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..clock import (
    RunClock,
    build_clock,
    fixed_step_factorizations,
    fixed_step_rhs_calls,
    limited_inputs,
    sample_slots,
    segment_inputs,
)
from ..errors import ConfigError, ForcingReadError, RunError, UnsupportedError
from ..numerics import require_64_bit
from ..operators.interface import DocumentFault, Forcing
from ..parts import cut_into_parts
from ..plan import LoadedPlan
from ..problem import Problem, RunSpec
from ..program.carry import Carry, SegmentProgram, initial_carry, record_buffers
from ..program.composite import build_program
from ..program.context import BuildContext, build_context, visits_per_macro_step
from ..program.forcing import ForcingEpochs
from ..program.leaf import paused_leaf
from ..program.records import (
    CLIPS,
    INTERVALS,
    MASKS,
    RECOVERIES,
    SAMPLES,
    STATES,
    STEPS,
    ClipRecords,
    IntervalRecords,
    Records,
    RecoveryRecords,
    SolutionRecords,
    StepRecords,
)
from ..program.segment import compile_program, compile_segment
from ..program.solve_node import describe_invalid
from ..program.status import ReturnCode, Status
from ..program.switching import Obstacle, describe_obstacle
from ..schedule import walk
from .checkpoints import (
    Checkpoints,
    boundary_now,
    carry_from,
    checkpoint_capacity,
    checkpoint_interval,
    drain_checkpoints,
    drain_rows,
    kept_boundaries,
)
from .forcing import DeviceForcing
from .restart import Counts
from .results import Checkpoint, Failure, ForwardRun, Recovery
from .run_files import RunFiles
from .tape import Recorded, make_tape
from .walk import walk_of

_ROWS_PER_GROUP = 16
"""The least rows of a record buffer for each group of a `subcycle` node."""

_MOST_MACRO_STEPS = 1024
"""The macro steps one call takes at most, when `Capacities.macro_steps` does not say. It
bounds the memory of the step tables. A call costs little beside so many macro steps."""

_UNLIMITED = np.iinfo(np.int32).max
"""The macro steps of a call that ends at its stop however many it takes."""

_LEAST_STEP_RECORDS = 4096
_STEP_RECORDS_PER_MACRO_STEP = 16
"""The step records one call keeps, when `Capacities.accepted_steps` does not say: the first
number, or the second for each macro step if that is more. A buffer that fills up costs one
more call, and only a macro step that needs more than the whole buffer a compilation."""

_MOST_STATE_BYTES = 2**26
"""The memory for the states after accepted steps that one call keeps, at first, in a run with
`RunOptions.accepted_states`. There is always room for one."""

_CLIP_RECORDS = 256
"""The steps that clip their state one call records, at first."""

_RECOVERY_RECORDS = 4096
"""The recovered solves one call records, at first, or fewer if it cannot make as many."""


def run(
    plan: LoadedPlan | RunSpec,
    *,
    u0: np.ndarray | None = None,
    p: np.ndarray | None = None,
    saveat: Sequence[float] | None = None,
) -> ForwardRun:
    """Integrate a plan, or a run made by `build_run`, over its interval.

    Parameters
    ----------
    plan:
        What `load_plan` or `build_run` returns.
    u0, p:
        The initial state and the parameters. By default the problem's.
    saveat:
        The times at which to report the state, in place of the run's own.

    Returns
    -------
    ForwardRun
        The result. A run that fails returns too: `retcode` and `failure` say why, and the
        state is the one after the last completed macro step. The outputs reached inside the
        macro step that failed are kept.

    Raises
    ------
    UnsupportedError
        The run uses a construct that this runtime does not implement, or its trajectory
        needs one, as a sliding mode of a method that cannot slide.
    """
    spec = spec_of(plan)
    if saveat is not None:
        t0, tf = spec.tspan
        times = np.unique(np.asarray(saveat, dtype=float))
        spec = replace(spec, output_times=times[(times > t0) & (times <= tf)])
    context = build_context(spec)
    clock = build_clock(spec, context)
    stepper = Stepper(spec, context, clock)
    start = first_checkpoint(spec, context, u0, p)
    _refuse_fixed_parameters(spec.problem, start.p)  # before a file is made
    with RunFiles(spec, context, clock, start, stepper.work) as files:
        result = stepper.run(files.start, files=files)
    own = Counts(**{name: getattr(result, name) for name in vars(files.before)})
    return replace(result, **vars(files.before + own))


def spec_of(plan: LoadedPlan | RunSpec) -> RunSpec:
    """Return the run that a caller gave, after checking that this runtime can run it."""
    require_64_bit()
    spec = plan.spec if isinstance(plan, LoadedPlan) else plan
    _refuse_unsupported(spec)
    return spec


def first_checkpoint(
    spec: RunSpec, context: BuildContext, u0: np.ndarray | None, p: np.ndarray | None
) -> Checkpoint:
    """Return the start of a run from a state and parameters, by default the problem's."""
    start = _vector("u0", u0, spec.problem.u0), _vector("p", p, spec.problem.p)
    return Checkpoints([boundary_now(initial_carry(context, *start, spec.tspan[0]))])[0]


class Stepper:
    """A run made ready: its program, compiled when it is first needed, and its times.

    It can run the whole interval or any part of it that starts at a checkpoint, and uses the
    same program for all of them.
    """

    def __init__(self, spec: RunSpec, context: BuildContext, clock: RunClock) -> None:
        self.spec, self.context, self.clock = spec, context, clock
        self._segment = build_program(context)
        self._program: Program | None = None

    def forget_data(self) -> None:
        """Have the next run read its data anew."""
        if self._program is not None:
            self._program.forget_data()

    def work(self, first: int, last: int) -> Counts:
        """Return the work counted by the host for macro steps first through last - 1."""
        clock, context = self.clock, self.context
        factored = fixed_step_factorizations(clock, context, last, first)
        rhs_calls = fixed_step_rhs_calls(clock, context, last, first)
        steps = [leaf.within(first, last)[1] for leaf in clock.leaves]
        return Counts(
            accepted=int(sum(s.stop - s.start for s in steps)),
            rhs_calls=rhs_calls,
            jacobians=factored,
            factorizations=factored,
        )

    def run(
        self,
        start: Checkpoint,
        macro_steps: int | None = None,
        files: RunFiles | None = None,
    ) -> ForwardRun:
        """Run from `start` over some macro steps, by default to the end of the interval.

        `files` are those to write at the stops, if any.
        """
        clock, context, spec = self.clock, self.context, self.spec
        first = start.macro_index
        last = self._last(start, macro_steps)
        _refuse_fixed_parameters(spec.problem, start.p)
        if self._program is None:
            self._program = Program(self._segment, spec, context, clock)
        before = self._program.compilations
        trajectory = self._program.advance(start, last, files)
        done, carry = trajectory.macro_steps, trajectory.carry
        status = jax.device_get(carry.status)
        failure = trajectory.failure
        if status.code != ReturnCode.Success:
            failure = describe_failure(status, context)
        end = trajectory.checkpoints[-1]
        recorded = trajectory.recorded
        return ForwardRun(
            times=np.concatenate([[start.t], clock.output_times[trajectory.outputs]]),
            states=np.concatenate([start.u[None], trajectory.states]),
            retcode="Success" if failure is None else failure.code,
            failure=failure,
            final_time=end.t,
            final_state=end.u,
            **vars(self.work(first, done) + Counts.from_carry(jax.device_get(carry.counts))),
            tape=(
                make_tape(clock, context, recorded, start, done) if spec.options.history else None
            ),
            checkpoints=trajectory.checkpoints,
            recoveries=_recoveries(clock, context, trajectory, start),
            integral=float(end.integrals[0]) if end.integrals.size else None,
            compilations=self._program.compilations - before,
            device=(spec.options.device or jax.devices()[0]).platform,
            rounding=spec.options.rounding,
            accepted_states=(trajectory.accepted_states if spec.options.accepted_states else None),
        )

    def _last(self, start: Checkpoint, macro_steps: int | None) -> int | None:
        """Return the number of the macro step before which a run from `start` ends.

        It is `None` for the end of the interval when limits choose the macro steps.
        """
        first, macro = start.macro_index, self.clock.macro
        if self.context.has_limited_steps:
            t0, tf = macro.bounds
            if t0 <= start.t <= tf and first >= 0 and (macro_steps is None or macro_steps >= 0):
                return None if macro_steps is None else first + macro_steps
        else:
            last = macro.count if macro_steps is None else first + macro_steps
            if 0 <= first <= last <= macro.count and start.t == macro.bounds[first]:
                return last
        has = "" if self.context.has_limited_steps else f", which has {macro.count}"
        raise ConfigError(
            f"the checkpoint before macro step {first} at t = {start.t}, or {macro_steps} macro "
            f"steps from it, are not in this run{has}"
        )


def _recoveries(
    clock: RunClock, context: BuildContext, trajectory: "Trajectory", start: Checkpoint
) -> tuple[Recovery, ...]:
    """Return the solves since `start` that recovered, with the paths that a tape has."""
    records = trajectory.recoveries
    if records.t.size == 0:
        return ()
    walk, _ = walk_of(
        clock,
        context,
        trajectory.recorded.intervals,
        start.macro_index,
        trajectory.macro_steps,
        start.t,
        start.fired,
    )
    # A node's intervals do not overlap, so each has a start of its own.
    paths = {
        (planned.node.id, planned.t): planned.path
        for planned in walk
        if planned.node is not None and planned.node.id in context.solve_numbers
    }
    return tuple(
        Recovery(
            path=paths[(node := context.solves[solve]).id, t],
            t=t,
            iterations=iterations,
            actions=node.recovery_actions[:actions],
        )
        for solve, t, iterations, actions in zip(*(x.tolist() for x in records), strict=True)
    )


def _refuse_unsupported(spec: RunSpec) -> None:
    """Raise `UnsupportedError` for the first setting that the run loop does not serve."""
    config = spec.config
    refused = {
        "restart files of a run without step.dt or step.limits": config.restart is not None
        and not (config.step.dt or config.step.limits),
        "checkpoints in a directory": spec.options.checkpoint_dir is not None,
    }
    if spec.config.adjoint is not None and spec.options.history:
        schedule = spec.config.adjoint.checkpoint.schedule
        refused[f"adjoint.checkpoint.schedule {schedule!r}"] = schedule != "all"
    for construct, present in refused.items():
        if present:
            raise UnsupportedError(construct)
    if spec.forcing_times.size > 0 and "forcing_refresh" not in spec.config.step.hit:
        changing = [buffer.name for buffer in spec.problem.forcing if buffer.times.size > 1]
        raise ConfigError(
            f"step.hit must name 'forcing_refresh', because data changes during the run "
            f"({', '.join(changing)})"
        )


def _vector(name: str, given: np.ndarray | None, default: np.ndarray) -> np.ndarray:
    """Return the caller's vector, or its default, with the shape checked."""
    dtype = np.float64 if name == "p" else default.dtype
    vector = np.array(default if given is None else given, dtype=dtype)
    if vector.shape != default.shape:
        raise ConfigError(f"{name} has shape {vector.shape}, and the problem's has {default.shape}")
    return vector


def _refuse_fixed_parameters(problem: Problem, p: np.ndarray) -> None:
    """Raise `ConfigError` for a value other than the one the operators were built with."""
    for name, value in problem.fixed_parameters.items():
        given = p[problem.param_names.index(name)]
        if given != value:
            raise ConfigError(
                f"the parameter {name!r} is {given}, and it cannot change from the {value} "
                "that the operators of the plan were built with"
            )


@dataclass(frozen=True, kw_only=True, eq=False)
class Trajectory:
    """What the run loop collected."""

    macro_steps: int
    """The macro steps completed since the start of the run."""
    outputs: np.ndarray
    """The positions in `RunClock.output_times` of the outputs reached, ascending. Those inside a
    macro step that failed later are among them."""
    states: np.ndarray
    """[outputs reached, degrees of freedom]: the state at each."""
    checkpoints: Checkpoints
    recorded: Recorded
    recoveries: RecoveryRecords
    """Every record of a recovered solve, in execution order."""
    accepted_states: np.ndarray
    """[accepted steps, degrees of freedom]: `ForwardRun.accepted_states`, or no rows."""
    carry: Carry
    """What the last call returned, or for a run that failed in the middle of a macro step, the
    carry at the start of it with the status of that call."""
    failure: Failure | None
    """Why data could not be read, if that ended the run."""


class _Begun(NamedTuple):
    """The start of a macro step of several parts, to which a fault in any of them returns."""

    records: int
    """The entries that the list of records had."""
    carry: Carry


class Program:
    """The segment program of a run, and the loop that calls it.

    A macro step inside which data changes or a stream has a record is taken in parts, one call
    or more for each. Below, a macro step is such a part, except where the other is said to be
    the run's.

    It is compiled at the first call. When a macro step does not fit empty record buffers,
    the program is compiled once more, with buffers of the size it asked for. Only a run that
    keeps its history has any records, so no other is held up by a buffer (spec/device.md §9).
    """

    def __init__(
        self, segment: SegmentProgram, spec: RunSpec, context: BuildContext, clock: RunClock
    ) -> None:
        self.context, self._parts = context, cut_into_parts(clock, context)
        self.clock = clock = self._parts.clock
        self.compilations = 0
        self._segment = segment
        bounds = clock.macro.bounds
        if context.has_limited_steps:
            bounds = np.append(bounds[0], clock.stops)
        self._forcing = DeviceForcing(spec, bounds)
        self._evaluate_kept: Callable[[jax.Array], tuple[Forcing, DocumentFault]] | None = None
        self._kept_values: Forcing = ()
        self._kept_for: bytes | None = None
        self._compiled: SegmentProgram | None = None
        self.forget_data = self._forcing.forget
        capacities = context.options.capacities
        total = clock.macro.count
        # The run has fewer macro steps than parts if the host acts inside some of them.
        first = self._parts.first
        self._kept = np.zeros(total + 1, bool)
        self._kept[first] = kept_boundaries(context.config, context.options.history, first.size - 1)
        self._slots = sample_slots(clock)
        # A call that enters a macro step of several parts begins with it, so that the state to
        # which a fault in a later part returns is at hand.
        cut = first[:-1][np.diff(first) > 1]
        self._stop_times = np.unique(
            np.concatenate([clock.output_ends, clock.restart_times, clock.macro.bounds[-1:]])
        )
        stops = np.searchsorted(clock.macro.bounds, self._stop_times)
        ends = np.concatenate([stops, self._forcing.rows, cut])
        self._stops = np.unique(ends[ends > 0])
        longest = _MOST_MACRO_STEPS
        if not context.has_limited_steps:
            longest = int(np.diff(self._stops, prepend=0).max())
        self._most_steps = capacities.macro_steps or min(longest, _MOST_MACRO_STEPS)
        self._checkpoints = 0  # until the size of one is known
        # A stop ends every macro step that has samples, so one macro step's are enough.
        samples = np.bincount(clock.output_steps[clock.output_inside], minlength=1).max()
        self._rows = np.zeros(MASKS + len(context.decisions) + len(context.solves), int)
        self._rows[SAMPLES] = samples
        if context.options.history:
            self._size_records()

    def _size_records(self) -> None:
        """Give the buffer of each kind of record its first size."""
        context, clock = self.context, self.clock
        capacities = context.options.capacities
        many = max(_LEAST_STEP_RECORDS, _STEP_RECORDS_PER_MACRO_STEP * self._most_steps)
        groups = max((own.frame.count for own in context.groups.values()), default=0)
        many = max(many, _ROWS_PER_GROUP * groups)
        steps = many if context.recorded_leaves else 0
        clips = _CLIP_RECORDS if context.clip_bytes else 0
        intervals = self._most_steps if context.has_limited_steps else 0
        repeated = {node.id for each in context.chosen_subcycles for node in walk(each.child)}
        if repeated:
            intervals += many
        # A replay has the substeps that the run chose.
        most = {each.node: int(each.steps.max(initial=1)) for each in clock.subcycles}
        visits = visits_per_macro_step(context.config.schedule, most)

        def invocations(node_id: str) -> int:
            """Return the invocations of a node in one call, or a guess where the run decides."""
            return many if node_id in repeated else visits[node_id] * self._most_steps

        recoveries = sum(invocations(node.id) for node in context.solves if node.method.recover)
        states = 0
        if context.keeps_states:
            states = min(many, max(1, _MOST_STATE_BYTES // context.problem.u0.nbytes))
        self._rows[[STEPS, RECOVERIES, CLIPS, INTERVALS, STATES]] = (
            capacities.accepted_steps or steps,
            capacities.recoveries or min(recoveries, _RECOVERY_RECORDS),
            clips,
            capacities.intervals or intervals,
            states,
        )
        # What a node records at each invocation: the decisions of a map, then solutions.
        self._rows[MASKS:] = [
            *map(invocations, context.decisions),
            *(invocations(node.id) for node in context.solves),
        ]

    def _sizes(self) -> dict[str, Any]:
        """Return the rows of each record buffer, for `record_buffers`."""
        steps, recoveries, samples, clips, intervals, states, *recorded = self._rows.tolist()
        maps = len(self.context.decisions)
        return {
            "steps": steps,
            "recoveries": recoveries,
            "samples": samples,
            "clips": clips,
            "intervals": intervals,
            "states": states,
            "masks": tuple(recorded[:maps]),
            "solutions": tuple(recorded[maps:]),
            "checkpoints": self._checkpoints,
        }

    def _with_buffers(self, carry: Carry) -> Carry:
        """Return a carry with empty record buffers, on the run's device."""
        # Copied, because a program that reuses memory accepts no two arrays that share it.
        return carry._replace(
            records=jax.tree.map(
                lambda x: jax.device_put(jnp.array(x, copy=True), self.context.options.device),
                record_buffers(self.context, carry, **self._sizes()),
            )
        )

    def _keep(self, p: np.ndarray) -> None:
        """Evaluate the kept observeds, unless they were last evaluated at these parameters.

        Raises `RunError` when a check of their document fails.
        """
        problem = self.context.problem
        if problem.kept is None or self._kept_for == p.tobytes():
            return
        options = self.context.options
        parameters = jax.device_put(p, options.device)
        if self._evaluate_kept is None:
            self._evaluate_kept = compile_program(
                problem.kept.evaluate,
                parameters,
                device=options.device,
                rounding=options.rounding,
                disable_jit=options.disable_jit,
            )
        values, fault = self._evaluate_kept(parameters)
        if (check := int(fault.check)) >= 0:
            document = int(fault.document)
            what = f"check {check} of document {_document_name(problem, document)!r} failed"
            if problem.explain_check is not None:
                what += ": " + problem.explain_check(document, check, np.asarray(fault.details))
            raise RunError(f"{what}, before the first step")
        self._kept_values, self._kept_for = values, p.tobytes()

    def _ahead(self, done: int, t: float, last: int | None) -> tuple[int, float] | None:
        """Return the macro steps of the next call and the time it goes to, if there is one.

        It may end before that time when limits choose the macro steps. The time is a stop then.
        """
        clock, most, until = self.clock, self._most_steps, math.nan
        history = self.context.options.history
        if self.context.has_limited_steps:
            tf = float(clock.macro.bounds[-1])
            if t >= tf or done == last:
                return None
            stop = float(self._stop_times[np.searchsorted(self._stop_times, t, side="right")])
            until = min(stop, self._forcing.next_change(t))
            if not history:
                # Nothing that a call takes or gives grows with the macro steps, so only the
                # stop ends it.
                most = _UNLIMITED
            count = most if last is None else min(most, last - done)
        else:
            assert last is not None  # the host knows how many macro steps there are
            if done >= last:
                return None
            stop = min(last, int(self._stops[np.searchsorted(self._stops, done, side="right")]))
            count = min(stop - done, most)
        if history:
            kept = np.flatnonzero(self._keeps(done, count))
            if kept.size > self._checkpoints:
                count = int(kept[self._checkpoints - 1]) + 1
        if not self.context.has_limited_steps:
            until = float(clock.macro.bounds[done + count])
        return count, until

    def _keeps(self, done: int, count: int) -> np.ndarray:
        """Return whether each of the next `count` macro steps ends at a checkpoint."""
        if self.context.has_limited_steps:
            # The host adds the run's last boundary.
            every = checkpoint_interval(self.context.config)
            return np.arange(done + 1, done + count + 1) % every == 0
        return self._kept[done + 1 : done + count + 1]

    def _within_reach(
        self, first: int, t: float, count: int, until: float
    ) -> tuple[int, float, ForcingEpochs]:
        """Return the step count, end and data for the longest call from `t` whose data can be read.

        It is one macro step shorter than asked for when only the end of the last one needs
        data that cannot be read. The host cannot leave out the last of the macro steps that
        limits choose, so there it raises `ForcingReadError`, as it does when the first macro
        step alone needs such data.
        """
        try:
            forcing = self._forcing.of_call(t, until)
        except ForcingReadError:
            if count == 1 or self.context.has_limited_steps:
                raise
            count -= 1
            until = float(self.clock.macro.bounds[first + count])
            forcing = self._forcing.of_call(t, until)
        return count, until, forcing

    def _call(
        self, carry: Carry, first: int, t: float, count: int, until: float, forcing: ForcingEpochs
    ) -> Carry:
        """Take `count` macro steps from number `first`, or fewer if something ends the call."""
        options = self.context.options
        if self.context.has_limited_steps:
            numbers = limited_inputs(
                self.clock,
                first,
                t,
                until,
                count,
                capacity=self._most_steps if options.history else _UNLIMITED,
                kept=self._keeps(first, count) if options.history else None,
                forcing=forcing,
            )
        else:
            numbers = segment_inputs(
                self.clock,
                self.context,
                first,
                count,
                capacity=self._most_steps,
                kept=self._kept if options.history else None,
                forcing=forcing,
            )
        parts = self._parts.of_call(first, count, self._most_steps)
        inputs = jax.device_put(
            numbers._replace(kept=self._kept_values, parts=parts), options.device
        )
        if self._compiled is None:
            self._compiled = compile_segment(
                self._segment,
                carry,
                inputs,
                device=options.device,
                rounding=options.rounding,
                disable_jit=options.disable_jit,
            )
            self.compilations += not options.disable_jit
        return self._compiled(carry, inputs)

    def advance(
        self, start: Checkpoint, last: int | None, files: RunFiles | None = None
    ) -> Trajectory:
        """Take the run's macro steps from `start` to `last - 1`, or until a fault.

        Without `last` they are those to the end of a run whose macro steps limits choose.

        A call of the program ends at the latest at the next stop, which is a macro step at
        whose end an output or a restart file is due or data changes, and when it has as many
        checkpoints as it can keep. A call that ends early because another buffer is full loses
        nothing: the next one starts at the first macro step not completed, with empty buffers.
        """
        try:
            return self._advance(start, None if last is None else self._parts.before(last), files)
        finally:
            self._forcing.close()

    def _advance(self, start: Checkpoint, last: int | None, files: RunFiles | None) -> Trajectory:
        context, clock = self.context, self.clock
        history = context.options.history
        self._keep(start.p)
        carry = carry_from(context, start)._replace(paused=paused_leaf(context))
        checkpoints = [boundary_now(carry)]
        if history and self._checkpoints == 0:
            self._checkpoints = context.options.capacities.checkpoints or checkpoint_capacity(
                checkpoints[0], self._most_steps
            )
        carry = self._with_buffers(
            jax.tree.map(
                lambda x: jax.device_put(jnp.array(x, copy=True), context.options.device), carry
            )
        )
        done, t = self._parts.before(start.macro_index), start.t
        outputs = [np.empty(0, int)]
        states = [np.empty((0, start.u.size), start.u.dtype)]

        def take(positions: np.ndarray, carry: Carry) -> None:
            """Copy to the host the states of those of some outputs that the run reports."""
            if (positions := positions[clock.reported[positions]]).size > 0:
                slots = self._slots[positions]
                outputs.append(positions)
                states.append(np.asarray(_due_states(carry.records.samples, carry.u, slots)))

        drained = [_drain(carry.records, np.zeros(self._rows.size, int))]
        invocations = np.zeros(len(context.leaf_numbers), np.int64)  # of each leaf, before a call
        rows_before = 0
        failure = begun = None
        while (ahead := self._ahead(done, t, last)) is not None:
            macro_step = self._parts.completed(done)
            if self._parts.begins_several(done):
                begun = _Begun(len(drained), _without_buffers(carry))
            try:
                count, until, forcing = self._within_reach(done, t, *ahead)
            except ForcingReadError as error:
                failure = self._read_failure(error, done, t)
                break
            carry = self._call(carry, done, t, count, until, forcing)
            # Copied, because the next call reuses the memory these could be views of.
            code, reached, completed, full, fill, needed = jax.tree.map(
                np.array,
                jax.device_get(
                    (
                        carry.status.code,
                        carry.clock.t,
                        carry.clock.done_in_segment,
                        carry.records.full,
                        carry.records.fill,
                        carry.records.needed,
                    )
                ),
            )
            completed, t = int(completed), float(reached)
            if history:
                made = _drain(carry.records, fill)
                steps, clips = made.steps, made.clips
                # Numbered from the first of the calls on, not from this one.
                if invocations.size:
                    before = np.full(invocations.size, rows_before)
                    for leaf in clock.leaves:
                        before[context.leaf_numbers[leaf.node]] = leaf.within(done, done)[1].start
                    made = made._replace(
                        steps=steps._replace(invocation=steps.invocation + invocations[steps.leaf]),
                        clips=clips._replace(step=clips.step + before[clips.leaf]),
                    )
                    invocations += np.asarray(carry.invocations)
                rows_before += steps.t.size
                drained.append(made)
                stored = int(np.count_nonzero(self._keeps(done, completed)))
                checkpoints.append(drain_checkpoints(carry.records, stored))
            done += completed
            if code != ReturnCode.Success:
                # The leaf accepted its steps up to this time, and stored the samples there.
                accepted = clock.output_times <= float(carry.status.node_t)
                inside = clock.output_inside & (clock.output_steps == done + 1)
                take(np.flatnonzero(inside & accepted), carry)
                break
            if full and completed == 0:
                self._grow(needed, macro_step)
                carry = self._with_buffers(carry)
            if completed and t == until:
                if files is not None:
                    whole = self._parts.before(self._parts.completed(done)) == done
                    files.at_stop(t, carry, completed=whole)
                first = np.searchsorted(clock.output_ends, t, side="left")
                take(np.arange(first, np.searchsorted(clock.output_ends, t, side="right")), carry)
        completed = self._parts.completed(done)
        if self._parts.before(completed) != done:
            # The run's macro step did not happen, nor what its parts recorded. The outputs that
            # they reached stay, as the records of the streams do.
            assert begun is not None  # made at the start of every macro step of several parts
            del drained[begun.records :]
            carry = begun.carry._replace(status=carry.status)
        if completed > Checkpoints(checkpoints)[-1].macro_index:
            checkpoints.append(boundary_now(carry))
        whole = jax.tree.map(lambda *parts: np.concatenate(parts), *drained)
        return Trajectory(
            macro_steps=completed,
            outputs=np.concatenate(outputs),
            states=np.concatenate(states),
            checkpoints=Checkpoints(checkpoints),
            recorded=Recorded(
                whole.steps, whole.clips, whole.intervals, whole.masks, whole.solutions
            ),
            recoveries=whole.recoveries,
            accepted_states=whole.states,
            carry=carry,
            failure=failure,
        )

    def _read_failure(self, error: ForcingReadError, done: int, time: float) -> Failure:
        """Return why a run ends before the macro steps whose data cannot be read."""
        macro_step = self._parts.completed(done)
        return Failure(
            code="Failure",
            node=self.context.config.schedule.id,
            macro_step=macro_step,
            time=time,
            message=f"{error}, in macro step {macro_step}, after t = {time}",
        )

    def _grow(self, needed: np.ndarray, macro_step: int) -> None:
        """Enlarge the buffers that were too small for one macro step."""
        rows = self._rows
        self._rows = np.where(needed > rows, np.maximum(needed, 2 * rows), rows)
        self._compiled = None
        warnings.warn(
            f"macro step {macro_step} needs larger record buffers, so the program is compiled "
            f"again with {self._sizes()}. Set RunOptions.capacities to avoid this.",
            RuntimeWarning,
            stacklevel=5,
        )


def _without_buffers(carry: Carry) -> Carry:
    """Return a copy of a carry that the next call leaves alone, with record buffers of no rows."""
    records = jax.tree.map(lambda x: x[:0] if x.ndim else x, carry.records)
    return jax.tree.map(lambda x: jnp.array(x, copy=True), carry._replace(records=records))


@jax.jit
def _due_states(samples: jax.Array, u: jax.Array, slots: np.ndarray) -> jax.Array:
    """Return the states a stop's outputs ask for: the samples in `slots`, and `u` for slot -1.

    They are new arrays, so the next call may reuse the memory of the arguments. Nothing
    else leaves the device for an output.
    """
    now = jnp.broadcast_to(u, (slots.size, u.size))
    if samples.shape[0] == 0:
        return now
    return jnp.where(slots[:, None] < 0, now, samples[jnp.maximum(slots, 0)])


class _Drained(NamedTuple):
    """What a call recorded, as NumPy arrays: the rows in use of the buffers of `Records`."""

    steps: StepRecords
    recoveries: RecoveryRecords
    clips: ClipRecords
    intervals: IntervalRecords
    masks: tuple[jax.Array, ...]
    solutions: tuple[SolutionRecords, ...]
    states: jax.Array


def _drain(records: Records, fill: np.ndarray) -> _Drained:
    """Return what a call recorded, copied to the host."""

    recorded, maps = fill[MASKS:].tolist(), len(records.masks)
    drained = _Drained(
        steps=drain_rows(records.steps, fill[STEPS]),
        recoveries=drain_rows(records.recoveries, fill[RECOVERIES]),
        clips=drain_rows(records.clips, fill[CLIPS]),
        intervals=drain_rows(records.intervals, fill[INTERVALS]),
        masks=tuple(map(drain_rows, records.masks, recorded[:maps])),
        solutions=tuple(map(drain_rows, records.solutions, recorded[maps:])),
        states=drain_rows(records.states, fill[STATES]),
    )
    if records.groups is None:
        return drained
    return _in_group_order(
        drained,
        [np.asarray(drain_rows(*each)) for each in zip(records.groups, fill.tolist(), strict=True)],
    )


def _in_group_order(drained: _Drained, groups: Sequence[np.ndarray]) -> _Drained:
    """Return the records in the order of a run that advances the groups of each `subcycle`
    node one after another. `groups` is `Records.groups`."""

    def order(position: int) -> np.ndarray:
        first, group = groups[position].T
        return np.lexsort((group, np.where(first < 0, np.arange(first.size), first)))

    def ordered[T](position: int, rows: T) -> T:
        own = order(position)
        return jax.tree.map(lambda x: x[own], rows)

    steps, tags = ordered(STEPS, drained.steps), groups[STEPS][order(STEPS)]
    invocation = np.array(steps.invocation)
    for leaf in np.unique(steps.leaf[tags[:, 1] >= 0]):
        # Each group counted its own from 0.
        own = np.flatnonzero(steps.leaf == leaf)
        keys = np.column_stack([tags[own], invocation[own]])
        begins = np.any(keys[1:] != keys[:-1], axis=1)
        invocation[own] = np.concatenate([[0], np.cumsum(begins)])
    clips, of_group = ordered(CLIPS, drained.clips), groups[CLIPS][order(CLIPS)][:, 1] >= 0
    step = np.array(clips.step)
    step[of_group] = np.argsort(order(STEPS))[step[of_group]]
    solutions = MASKS + len(drained.masks)
    return _Drained(
        steps=steps._replace(invocation=invocation),  # type: ignore[arg-type]
        recoveries=ordered(RECOVERIES, drained.recoveries),
        clips=clips._replace(step=step),  # type: ignore[arg-type]
        intervals=ordered(INTERVALS, drained.intervals),
        masks=tuple(ordered(MASKS + k, each) for k, each in enumerate(drained.masks)),
        solutions=tuple(ordered(solutions + k, each) for k, each in enumerate(drained.solutions)),
        states=ordered(STATES, drained.states),
    )


def describe_failure(status: Status, context: BuildContext) -> Failure:
    """Return a status word that holds a fault with names in place of numbers.

    Raises `UnsupportedError` when the fault is that the trajectory needs what this runtime does
    not implement.
    """
    code = ReturnCode(int(status.code)).name
    node = list(context.node_numbers)[int(status.node)]
    if status.code == ReturnCode.Unsupported:
        obstacle, first, second, _ = status.details.tolist()
        explain = context.problem.explain_surface or "number {}".format
        what = describe_obstacle(
            Obstacle(obstacle), first, second, explain, for_adjoint=context.for_adjoint
        )
        raise UnsupportedError(f"{what}, met at t = {float(status.node_t)}", node)
    macro_step, time = int(status.macro_index), float(status.node_t)
    unit = int(status.unit) if status.unit >= 0 else None
    document = check = None
    what = code
    if status.check >= 0:
        check = int(status.check)
        problem, number = context.problem, int(status.document)
        document = _document_name(problem, number)
        details = np.asarray(status.details)
        what = (
            f"check {check} of document {document!r} failed at element "
            f"{int(status.element)} (subscripts {details.tolist()})"
        )
        if problem.explain_check is not None:
            what += ": " + problem.explain_check(number, check, details)
    elif code == ReturnCode.LocationFailure.name:
        low, high = np.asarray(status.details)[:2].view(np.float64).tolist()
        what += f" (the regime switch is in ({low}, {high}], wider than the location tolerance)"
    elif code in (ReturnCode.SolveFailure.name, ReturnCode.InitialFailure.name):
        what += describe_invalid(status, context)
    where = f"schedule node {node!r}" + ("" if unit is None else f", unit {unit}")
    return Failure(
        code=code,
        node=node,
        macro_step=macro_step,
        time=time,
        message=f"{what} in {where}, in macro step {macro_step}, after t = {time}",
        document=document,
        check=check,
        unit=unit,
    )


def _document_name(problem: Problem, number: int) -> str:
    known = 0 <= number < len(problem.documents)
    return problem.documents[number] if known else f"number {number}"
