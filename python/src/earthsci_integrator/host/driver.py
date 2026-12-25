"""The run loop: compile once, call the program, and act at the stops."""

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from ..clock import (
    RunClock,
    build_clock,
    fixed_step_factorizations,
    fixed_step_rhs_calls,
    segment_inputs,
)
from ..errors import ConfigError, UnsupportedError
from ..numerics import require_64_bit
from ..plan import LoadedPlan
from ..problem import Problem, RunSpec
from ..program.carry import Carry, NodeFunction, initial_carry
from ..program.context import BuildContext, build_context
from ..program.nodes import build_node
from ..program.records import (
    RECOVERIES,
    SAMPLES,
    STEPS,
    RecoveryRecords,
    StepRecords,
    empty_records,
)
from ..program.segment import build_segment, compile_segment
from ..program.status import ReturnCode, Status
from .results import Checkpoint, Failure, ForwardRun, LeafCheckpoint
from .tape import Tape, make_tape, require_tape

_MOST_MACRO_STEPS = 1024
"""The macro steps one call takes at most, when `Capacities.macro_steps` does not say. It
bounds the memory of the step tables. A call costs little beside so many macro steps."""

_LEAST_STEP_RECORDS = 4096
_STEP_RECORDS_PER_MACRO_STEP = 16
"""The step records one call keeps, when `Capacities.accepted_steps` does not say: the first
number, or the second for each macro step if that is more. A buffer that fills up costs one
more call, and only a macro step that needs more than the whole buffer a compilation."""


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
        state is the one after the last completed macro step.
    """
    require_64_bit()
    spec = plan.spec if isinstance(plan, LoadedPlan) else plan
    if saveat is not None:
        t0, tf = spec.tspan
        times = np.unique(np.asarray(saveat, dtype=float))
        spec = replace(spec, output_times=times[(times > t0) & (times <= tf)])
    _refuse_unsupported(spec)
    problem = spec.problem
    start = _vector("u0", u0, problem.u0)
    parameters = _vector("p", p, problem.p)
    _refuse_fixed_parameters(problem, parameters)
    context = build_context(spec)
    root = build_node(spec.config.schedule, context)
    if spec.options.history:
        require_tape(context)
    clock = build_clock(spec, context)
    trajectory = advance(root, context, clock, start, parameters)

    done, carry = trajectory.macro_steps, trajectory.carry
    status = jax.device_get(carry.status)
    failure = None if status.code == ReturnCode.Success else describe_failure(status, context)
    reached = trajectory.states.shape[0]
    # The host counts the steps from tables, and the program the steps it chooses.
    factored = fixed_step_factorizations(clock, context, done)
    work = carry.counts.work
    tables = sum(leaf.within(0, done)[1].stop for leaf in clock.leaves)
    return ForwardRun(
        times=np.concatenate([[spec.tspan[0]], spec.output_times[:reached]]),
        states=np.concatenate([start[None], trajectory.states]),
        retcode="Success" if failure is None else failure.code,
        failure=failure,
        final_time=trajectory.checkpoints[-1].t,
        final_state=trajectory.checkpoints[-1].u,
        accepted=int(tables + np.sum(carry.counts.accepted)),
        rejected=int(np.sum(carry.counts.rejected)),
        rhs_calls=int(fixed_step_rhs_calls(clock, context, done) + np.sum(work.rhs)),
        jacobians=int(factored + np.sum(work.jacobians)),
        factorizations=int(factored + np.sum(work.factorizations)),
        tape=(make_tape(clock, context, done, trajectory.steps) if spec.options.history else None),
        checkpoints=trajectory.checkpoints,
        recoveries=(),
        integral=None,
        compilations=trajectory.compilations,
    )


def replay(plan: LoadedPlan | RunSpec, tape: Tape) -> ForwardRun:
    """Repeat a run with the steps its tape records in place of the controllers' choices.

    A tape that does not fit the schedule raises `ReplayMismatchError`.
    """
    require_64_bit()
    raise UnsupportedError("replaying a tape")


def _refuse_unsupported(spec: RunSpec) -> None:
    """Raise `UnsupportedError` for the first setting that the run loop does not serve."""
    output = spec.config.output
    refused = {
        "restart files": spec.config.restart is not None,
        "output streams": output is not None and bool(output.sinks),
        "data that changes during a run": spec.forcing_times.size > 0,
        "checkpoints in a directory": spec.options.checkpoint_dir is not None,
    }
    for construct, present in refused.items():
        if present:
            raise UnsupportedError(construct)


def _vector(name: str, given: np.ndarray | None, default: np.ndarray) -> np.ndarray:
    """Return the caller's vector, or a default of the same shape and element type."""
    vector = np.array(default if given is None else given, dtype=default.dtype)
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
    """The macro steps completed."""
    states: np.ndarray
    """[outputs reached, degrees of freedom]: the state at each output time reached."""
    checkpoints: tuple[Checkpoint, ...]
    steps: StepRecords
    """Every step record of the run, in execution order, as NumPy arrays. `invocation`
    counts from the start of the run."""
    recoveries: RecoveryRecords
    """Every record of a recovered solve, in execution order."""
    carry: Carry
    """What the last call returned."""
    compilations: int


def advance(
    root: NodeFunction, context: BuildContext, clock: RunClock, u0: np.ndarray, p: np.ndarray
) -> Trajectory:
    """Take the macro steps of a run, until its end or a fault.

    A call of the program ends at the latest at the next stop: a macro step at whose end
    an output is due, or, for a run that keeps its history, every macro step. A call that
    ends early because a buffer is full loses nothing: the next one starts at the first
    macro step not completed, with empty buffers. When that macro step does not fit empty
    buffers, the program is compiled once more, with buffers of the size it asked for.
    """
    options, capacities = context.options, context.options.capacities
    total = clock.macro.count
    stops = np.arange(1, total + 1) if options.history else np.append(clock.output_steps, total)
    stops = np.unique(stops)
    longest = int(np.diff(stops, prepend=0).max())
    macro_steps = capacities.macro_steps or min(longest, _MOST_MACRO_STEPS)
    # A stop ends every macro step that has samples, so one macro step's are enough.
    samples = np.bincount(clock.output_steps[clock.output_inside], minlength=1).max()
    sizes = np.array([0, 0, samples])
    if context.adaptive_numbers:
        sizes[STEPS] = max(_LEAST_STEP_RECORDS, _STEP_RECORDS_PER_MACRO_STEP * macro_steps)
    sizes[STEPS] = capacities.accepted_steps or sizes[STEPS]
    sizes[RECOVERIES] = capacities.recoveries or 0

    def buffers() -> dict[str, int]:
        return {
            "steps": int(sizes[STEPS]),
            "recoveries": int(sizes[RECOVERIES]),
            "samples": int(sizes[SAMPLES]),
        }

    # Copied, because a program that reuses memory accepts no two arrays that share it.
    carry = jax.tree.map(
        lambda x: jax.device_put(jnp.array(x, copy=True), options.device),
        initial_carry(context, u0, p, clock.macro.bounds[0], **buffers()),
    )
    segment = build_segment(root)
    program = None
    compilations = 0
    done = 0
    forcing = jax.device_put(context.problem.forcing, options.device)
    states = [np.empty((0, u0.size), u0.dtype)]
    checkpoints = [_checkpoint(carry)]
    drained = [_drain(carry, np.zeros(3, int))]
    invocations = np.zeros(len(context.leaf_numbers), np.int64)  # of each leaf, before a call
    while done < total:
        stop = int(stops[np.searchsorted(stops, done, side="right")])
        count = min(stop - done, macro_steps)
        inputs = jax.device_put(
            segment_inputs(
                clock,
                context,
                done,
                count,
                capacity=macro_steps,
                forcing=(forcing, forcing),
            ),
            options.device,
        )
        if program is None:
            program = compile_segment(
                segment, carry, inputs, device=options.device, disable_jit=options.disable_jit
            )
            compilations += not options.disable_jit
        carry = program(carry, inputs)
        # Copied, because the next call reuses the memory these could be views of.
        code, completed, full, fill, needed = jax.tree.map(
            np.array,
            jax.device_get(
                (
                    carry.status.code,
                    carry.clock.done_in_segment,
                    carry.records.full,
                    carry.records.fill,
                    carry.records.needed,
                )
            ),
        )
        done += int(completed)
        steps, recoveries = _drain(carry, fill)
        if context.adaptive_numbers:
            steps = steps._replace(invocation=steps.invocation + invocations[steps.leaf])
            invocations += np.asarray(carry.invocations)
        drained.append((steps, recoveries))
        if code != ReturnCode.Success:
            break
        if full and completed == 0:
            sizes = np.where(needed > sizes, np.maximum(needed, 2 * sizes), sizes)
            warnings.warn(
                f"macro step {done} needs larger record buffers, so the program is compiled "
                f"again with {buffers()}. Set RunOptions.capacities to avoid this.",
                RuntimeWarning,
                stacklevel=3,
            )
            larger = empty_records(**buffers(), state_size=carry.u.size, dtype=carry.u.dtype)
            carry = carry._replace(records=jax.device_put(larger, options.device))
            program = None
        if completed and done == stop:
            due = clock.output_steps == stop
            if np.any(due):
                inside = int(np.count_nonzero(due & clock.output_inside))
                at_end = int(np.count_nonzero(due)) - inside
                states.append(
                    np.asarray(_due_states(carry.records.samples, carry.u, inside, at_end))
                )
            if options.history or done == total:
                checkpoints.append(_checkpoint(carry))
    if done > checkpoints[-1].macro_index:
        checkpoints.append(_checkpoint(carry))
    steps, recoveries = (
        jax.tree.map(lambda *parts: np.concatenate(parts), *buffer)
        for buffer in zip(*drained, strict=True)
    )
    return Trajectory(
        macro_steps=done,
        states=np.concatenate(states),
        checkpoints=tuple(checkpoints),
        steps=steps,
        recoveries=recoveries,
        carry=carry,
        compilations=compilations,
    )


@partial(jax.jit, static_argnums=(2, 3))
def _due_states(samples: jax.Array, u: jax.Array, inside: int, at_end: int) -> jax.Array:
    """Return the states a stop's outputs ask for: the first samples, then `u`.

    They are new arrays, so the next call may reuse the memory of the arguments. Nothing
    else leaves the device for an output. `at_end` is more than 1 only when several output
    times fall on one boundary.
    """
    return jnp.concatenate([samples[:inside], jnp.broadcast_to(u, (at_end, u.size))])


def _drain(carry: Carry, fill: np.ndarray) -> tuple[StepRecords, RecoveryRecords]:
    """Return the records of a call, copied to the host. The buffers stay as they are."""

    def rows[T: tuple](buffer: T, count: int) -> T:
        return jax.tree.map(
            lambda x: np.array(x)[:count] if count else np.empty(0, x.dtype), buffer
        )

    records = carry.records
    return rows(records.steps, int(fill[STEPS])), rows(records.recoveries, int(fill[RECOVERIES]))


def _checkpoint(carry: Carry) -> Checkpoint:
    """Return the checkpoint of the macro-step boundary a carry stands at."""
    fields = (carry.u, carry.p, carry.leaves, carry.held, carry.fired, carry.warm, carry.integrals)
    u, p, leaves, held, fired, warm, integrals = jax.tree.map(np.array, fields)
    return Checkpoint(
        macro_index=int(carry.clock.macro_index),
        t=float(carry.clock.t),
        u=u,
        p=p,
        leaves=tuple(
            LeafCheckpoint(
                dt=float(leaf.dt),
                eold=float(leaf.controller.eold),
                pid_history=tuple(leaf.controller.pid_history.tolist()),
                accepted_any=bool(leaf.controller.accepted_any),
                reject_last=bool(leaf.controller.reject_last),
                reject_more=bool(leaf.controller.reject_more),
            )
            for leaf in leaves
        ),
        held=held,
        fired=fired,
        warm=warm,
        integrals=integrals,
    )


def describe_failure(status: Status, context: BuildContext) -> Failure:
    """Return a status word that holds a fault with names in place of numbers."""
    code = ReturnCode(int(status.code)).name
    node = list(context.node_numbers)[int(status.node)]
    macro_step, time = int(status.macro_index), float(status.node_t)
    unit = int(status.unit) if status.unit >= 0 else None
    document = None
    what = code
    if status.check >= 0:
        problem, number = context.problem, int(status.document)
        document = _document_name(problem, number)
        details = np.asarray(status.details)
        what = (
            f"check {int(status.check)} of document {document!r} failed at element "
            f"{int(status.element)} (subscripts {details.tolist()})"
        )
        if problem.explain_check is not None:
            what += ": " + problem.explain_check(number, int(status.check), details)
    where = f"schedule node {node!r}" + ("" if unit is None else f", unit {unit}")
    return Failure(
        code=code,
        node=node,
        macro_step=macro_step,
        time=time,
        message=f"{what} in {where}, in macro step {macro_step}, after t = {time}",
        document=document,
        unit=unit,
    )


def _document_name(problem: Problem, number: int) -> str:
    known = 0 <= number < len(problem.documents)
    return problem.documents[number] if known else f"number {number}"
