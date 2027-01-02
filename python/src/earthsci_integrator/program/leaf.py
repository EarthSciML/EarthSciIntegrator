"""The invocation of a leaf: its states, its steps and their records.

A leaf takes its steps from a table the host made, computes them from its `dt` where its
interval depends on the state, or chooses them from an error estimate. In a replay, the table
holds the steps of the recorded run. All kinds share the gathering of the leaf's states and its
right-hand side.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import partial, reduce
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.core import eval_jaxpr

from ..errors import UnsupportedError
from ..kernels.controllers import (
    Controller,
    ControllerState,
    Failure,
    decide,
    first_step,
    proposal_base,
    propose,
)
from ..kernels.explicit import first_failed
from ..kernels.linearized import Work, no_work
from ..kernels.norms import Tolerances, error_norm
from ..numerics import maximum_with_nan
from ..operators.interface import DocumentFault, Operator, no_document_fault
from ..schedule import Control, CoupledNode, LeafNode, StepOptions, SubcycleTolerance, names_a_value
from ..tableau import tableau
from ..time_arithmetic import clamp_step, eps, stop_rule
from .bindings import ParameterBinding, as_index, bind_parameters
from .carry import (
    Carry,
    Interval,
    LeafCarry,
    Local,
    MacroParts,
    NodeFunction,
    Paused,
    SegmentInputs,
)
from .context import BuildContext
from .initialization import (
    FROZEN_OF_COUPLED,
    GMRES_OF_COUPLED,
    UNKNOWNS_WITHOUT_MACRO_STEP,
    build_initialization,
    solved_by_gmres,
    takes_the_macro_steps,
)
from .integrands import Integrand
from .linearization import UNSUPPORTED_PRECISIONS
from .method import (
    Carried,
    Equations,
    ExplicitMethod,
    RosenbrockMethod,
    SdirkMethod,
    StepMethod,
    StepResult,
    step_method,
)
from .records import (
    STEPS,
    Records,
    StepRecords,
    append_clip,
    append_state,
    append_step,
    write_sample,
)
from .status import ReturnCode, Status, first_document_fault, first_fault
from .step_counts import FixedStepCalls, counted_by_host
from .step_start import Lasting, StepConstants, StepStart, held_observeds
from .switching import Hindrance, KeptInMode, Located, Switching, Watch, Watcher

_MOST_ATTEMPTS = 1_000_000
"""The step attempts an invocation may make when `control.maxiters` does not say
(spec/methods.md §12)."""


def build_leaf(node: LeafNode | CoupledNode, context: BuildContext) -> NodeFunction:
    """Return the function of a `leaf` or a `coupled` node.

    It gathers the states the leaf's operators write, takes the steps of the invocation
    and scatters the result into the model state. A `coupled` node with algebraic unknowns
    makes these consistent first, where the invocation starts.

    After a fault the leaf's states are those of the step that failed. They mean nothing,
    because the macro step is discarded.
    """
    _refuse_unsupported(node, context)
    system = LeafSystem.of(node, context)
    build = _with_chosen_steps if node.id in context.adaptive_numbers else _with_given_steps
    steps = build(node, context, system)
    initialize = build_initialization(node, context) if isinstance(node, CoupledNode) else None
    if initialize is None:
        return steps

    def advance(
        carry: Carry, local: Local, interval: Interval, inputs: SegmentInputs
    ) -> tuple[Carry, Local]:
        if (part := _part_of(carry, inputs)) is None:
            carry = initialize(carry, local, interval, inputs)
        else:
            carry = lax.cond(
                part.continues,
                lambda carry: carry,
                lambda carry: initialize(carry, local, interval, inputs),
                carry,
            )
        return steps(carry, local, interval, inputs)

    return advance


# What all of them share


@dataclass(frozen=True, eq=False)
class LeafSystem:
    """The states and the operators of a leaf."""

    node: str
    positions: np.ndarray
    """The canonical positions of its states, ascending."""
    operators: tuple[Operator, ...]
    bind: ParameterBinding
    integrand: Integrand | None
    start: StepStart
    switching: Switching | None
    """The surfaces that it steps to, and not across."""
    decides_by_size: bool
    """Whether its mode at the start of an invocation depends on the size of its first step, as
    its frozen tendencies do. Each attempt at that step then decides the mode
    (spec/methods.md §16.3)."""

    @classmethod
    def of(cls, node: StepOptions, context: BuildContext) -> "LeafSystem":
        operators = tuple(context.problem.operators[name] for name in node.operators)
        positions = context.positions(node)
        switching = Switching.of(node, context)
        sized = "leaf" in node.bind_dt.values() or any(
            entry.period is not None for entry in node.frozen
        )
        return cls(
            node.id,
            positions,
            operators,
            bind_parameters(node, context),
            context.integrand,
            StepStart.of(node, context, positions),
            switching,
            switching is not None and bool(node.frozen) and sized,
        )

    def equations(
        self, carry: Carry, local: Local, interval: Interval, inputs: SegmentInputs
    ) -> Equations:
        """Return the leaf's equations during one invocation."""
        return Equations(
            operators=self.operators,
            parts=tuple(
                as_index(np.searchsorted(self.positions, operator.writes))
                for operator in self.operators
            ),
            states=as_index(self.positions),
            model=carry.u,
            parameters=lambda h: self.bind(carry.p, local, interval, h),
            forcing=inputs.stage_forcing,
            integrand=None if self.integrand is None else self.integrand.over(self.positions),
        )

    def watcher(
        self, equations: Equations, carry: Carry, local: Local, interval: Interval
    ) -> Watcher | None:
        """Return what follows the leaf's surfaces during one invocation, if it has any."""
        if self.switching is None:
            return None
        p = self.bind(carry.p, local, interval, None)
        return Watcher(Located(self.switching, p, interval.dt), equations)

    def constants(
        self, equations: Equations, u: jax.Array, t: jax.Array, h: jax.Array, held: Lasting
    ) -> Callable[[], tuple[StepConstants, DocumentFault]] | None:
        """Return what evaluates the constants of a step of size `h` from `t`, if it has any."""
        if not self.start.frozen and not self.start.held:
            return None

        def evaluated() -> tuple[StepConstants, DocumentFault]:
            own, _, fault = self.start.equations(equations, u, t, h, held)
            return own.constants, fault

        return evaluated

    def integrals(
        self, carry: Carry, interval: Interval, own: jax.Array, part: MacroParts | None
    ) -> jax.Array:
        """Return the run's integrals after an invocation whose steps gave the integral `own`.

        It is added at the end of the last `part`, so that the sum does not depend on the parts.
        `carry` is from before the invocation or its part. The states that the leaf does not
        advance are constant, and so is what they add to the integrand.
        """
        if self.integrand is None:
            return carry.integrals
        rest = self.integrand.outside(self.positions)(carry.u)
        if part is None or carry.paused is None:
            return carry.integrals + (own + rest * (interval.t1 - interval.t0))
        after = carry.integrals + (own + rest * interval.dt)
        return jnp.where(part.ends, after, carry.integrals)


def mask_of(
    names: str | tuple[str, ...], positions: np.ndarray, context: BuildContext
) -> np.ndarray:
    """Return which of a leaf's states belong to the named variables, or to any if `"all"`."""
    if names == "all":
        return np.ones(positions.size, bool)
    layout = context.problem.layout
    return np.isin(positions, [i for name in names for i in layout.positions(name)])


def _any_negative(states: jax.Array, bounded: np.ndarray) -> jax.Array:
    """Whether a `bounded` state is negative in one state vector or in a stack of them."""
    return jnp.any(states[..., bounded] < 0.0)


def _in_mode(equations: Equations, watcher: Watcher | None, watch: Watch | None) -> Equations:
    """Return a leaf's equations as its next step evaluates them."""
    if watcher is None or watch is None:
        return equations
    return watcher.in_mode(watch)


def _part_of(carry: Carry, inputs: SegmentInputs) -> MacroParts | None:
    """Return the entries of `SegmentInputs.parts` for the invocation that begins."""
    if inputs.parts is None:
        return None
    return MacroParts(*(entry[carry.clock.done_in_segment] for entry in inputs.parts))


def paused_leaf(context: BuildContext) -> Paused | None:
    """Return `Carry.paused` at the start of a run, or `None` if its program reads none."""
    root = context.config.schedule
    if not context.in_parts or not isinstance(root, StepOptions):
        return None
    positions = context.positions(root)
    method = step_method(root, context, positions, tolerances_of(root.control, positions, context))
    u = jnp.zeros(positions.size, context.problem.u0.dtype)
    surfaces = Switching.of(root, context)
    watch = None if surfaces is None else Watch.unset(surfaces)
    return Paused(jnp.int64(0), method.start(u), jnp.float64(jnp.nan), jnp.float64(0.0), watch)


def _watch(
    carry: Carry,
    part: MacroParts | None,
    begin: Callable[[], tuple[Watch, Hindrance]],
) -> tuple[Watch, Hindrance]:
    """Return a leaf's mode and monitors when an invocation begins, or goes on in a part."""
    kept = carry.watch if carry.paused is None else carry.paused.watch
    if part is None or kept is None:
        return begin()
    return lax.cond(part.keeps_mode, lambda: (kept, Hindrance.none()), begin)


def _step_if(
    taken: jax.Array,
    method: StepMethod,
    start: StepStart,
    equations: Equations,
    u: jax.Array,
    t: jax.Array,
    h: jax.Array,
    carried: Carried,
    held: Lasting,
    searching: jax.Array | None = None,
    prepared: tuple[Equations, Lasting, DocumentFault] | None = None,
) -> tuple[StepResult, Lasting, StepConstants | None]:
    """Return a method's step if `taken` holds, and otherwise one that leaves `u` as it is.

    With it comes what the leaf holds after the step if it accepts it. It holds `held` before.
    The last value is the constants of the step, for a leaf with switching surfaces.

    Every step of every leaf is made here, as a branch that the compiler does not merge with
    what is around it. A step that a leaf chose and the same step read from a table are then
    compiled to the same operations, which gives them the same bits. Written into the loop
    itself, a Jacobian that does not change would be moved out of one loop and not out of the
    other, and what is left would be rounded differently.
    """

    def whole(using: StepMethod) -> tuple[StepResult, Lasting, StepConstants | None]:
        if prepared is None:
            own, now, fault = start.equations(equations, u, t, h, held)
        else:
            own, now, fault = prepared
            own = replace(own, mode=equations.mode)
        made = using.step(own, u, t, h, carried)
        constants = None if own.mode is None else own.constants
        return made._replace(fault=first_failed(fault, made.fault)), now, constants

    # Traced once, because the other branch needs the shapes and an operator can be large.
    traced, shapes = jax.make_jaxpr(lambda: whole(method), return_shape=True)()

    def step() -> tuple[StepResult, Lasting, StepConstants | None]:
        values = eval_jaxpr(traced.jaxpr, traced.consts)
        return jax.tree.unflatten(jax.tree.structure(shapes), values)

    def stay() -> tuple[StepResult, Lasting, StepConstants | None]:
        nothing, _, constants = jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), shapes)
        stays = nothing._replace(u=u, fault=no_document_fault(), carried=method.start(u))
        return stays, held, constants

    if searching is None:
        return lax.cond(taken, step, stay)

    assert isinstance(method, ExplicitMethod | RosenbrockMethod | SdirkMethod)
    locator = replace(method, settings=replace(method.settings, estimates=False, locating=True))

    def locate() -> tuple[StepResult, Lasting, StepConstants | None]:
        made, now, constants = whole(locator)
        # The controller result is discarded. Match the ordinary branch's shapes.
        empty = jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), shapes[0])
        return made._replace(error=empty.error, least_error=empty.least_error), now, constants

    return lax.cond(taken, lambda: lax.cond(searching, locate, step), stay)


# Steps of a given size


class _Row(NamedTuple):
    """A step that a leaf is to take, from its table or from its `dt`."""

    t: jax.Array
    h: jax.Array
    end: jax.Array
    """f64: the time after it, if the program computes the steps or decides something there."""
    taken: jax.Array
    """bool: false for a stop step that the leaf accepts without computing it."""


class _Progress(NamedTuple):
    """What the loop over an invocation's steps carries."""

    done: jax.Array
    """int32: the steps taken."""
    t: jax.Array
    """f64: where the next one starts, if the program computes the steps."""
    u: jax.Array
    """The leaf's states."""
    carried: Carried
    held: Lasting
    reusable: jax.Array
    """f64: the size of the step before, if its last evaluation is one of the next step's, or
    else NaN."""
    work: Work
    integral: jax.Array
    """f64: that of the functional over the steps taken."""
    records: Records
    status: Status
    watch: Watch | None
    """In a replay of a leaf that located switching surfaces."""


def _with_given_steps(node: StepOptions, context: BuildContext, system: LeafSystem) -> NodeFunction:
    """Return the function of a leaf that chooses no steps.

    A leaf in `context.table_numbers` takes its steps from its table, advances its cursors
    and stores the samples the table asks for. Any other computes them from its `dt` and
    records them.

    It reports a state that is not finite, or a matrix that cannot be factored, as
    `ReturnCode.Unstable`, a stage that did not converge as `ReturnCode.ConvergenceFailure`
    and a state outside the domain as `ReturnCode.DomainViolation`.

    In a replay of a leaf that chose its steps, the method makes its error estimate as it did
    then, and passes the same values from step to step, so that both programs do the same
    arithmetic. The leaf clips the states that the tape says, whatever their sign. The modes
    that it was in between its switching surfaces are decided again.
    """
    tolerances = tolerances_of(node.control, system.positions, context)
    method = step_method(node, context, system.positions, tolerances)
    table_number = context.table_numbers.get(node.id)
    leaf_number = context.leaf_numbers[node.id]
    node_number = context.node_numbers[node.id]
    calls = None if counted_by_host(node, context) else FixedStepCalls.of(node, context)
    # An invocation that was recorded kept to its limit, which counts rejected attempts too.
    max_steps = None if node.is_adaptive else node.control.maxiters
    if table_number is None and max_steps is None:
        max_steps = _MOST_ATTEMPTS
    bounded = mask_of(node.domain.nonnegative, system.positions, context)

    def advance(
        carry: Carry, local: Local, interval: Interval, inputs: SegmentInputs
    ) -> tuple[Carry, Local]:
        equations = system.equations(carry, local, interval, inputs)
        watcher = system.watcher(equations, carry, local, interval)
        size = jnp.float64(node.dt) if isinstance(node.dt, int | float) else interval.dt
        part = _part_of(carry, inputs)
        # What is left of the invocation's limit, after the steps of its earlier parts.
        left = max_steps if max_steps is None or part is None else max_steps - part.taken
        table = steps = None
        first_row = jnp.int32(0)
        if table_number is not None:
            table = inputs.tables[table_number]
            invocation, first_row = carry.cursors[table_number]
            steps = table.steps[invocation]

        def remain(progress: _Progress) -> jax.Array:
            if steps is None:
                return progress.t < interval.t1
            return progress.done < steps

        def keep_going(progress: _Progress) -> jax.Array:
            more = remain(progress) & (progress.status.code == ReturnCode.Success)
            return more if left is None else more & (progress.done < left)

        def upcoming(progress: _Progress) -> _Row:
            if table is not None:
                row = first_row + progress.done
                h, end = table.h[row], progress.t
                if watcher is not None:
                    assert steps is not None  # they come with the table
                    end = jnp.where(progress.done + 1 < steps, table.t[row + 1], interval.t1)
                # A stop step too short to compute has no size in the table.
                return _Row(table.t[row], h, end, h != 0.0)
            t = progress.t
            h, lands = stop_rule(jnp, t, size, interval.t1)
            return _Row(t, h, jnp.where(lands, interval.t1, t + h), ~lands | (h >= eps(jnp, t)))

        def clip(row: jax.Array, made: StepResult) -> tuple[jax.Array, jax.Array]:
            """Return the states that a step clips, as bool, and whether it clips any."""
            if table is None or table.clip is None:
                states = jnp.logical_and(bounded, made.u < 0.0)
                return states, jnp.any(states)
            assert table.clipped is not None
            entry = table.clip[row]
            states = jnp.unpackbits(table.clipped[entry], count=made.u.size).astype(bool)
            return states, entry >= 0

        def step(progress: _Progress) -> _Progress:
            t, h, end, taken = upcoming(progress)
            row = first_row + progress.done
            watch = progress.watch
            made, held, constants = _step_if(
                taken,
                method,
                system.start,
                _in_mode(equations, watcher, watch),
                progress.u,
                t,
                h,
                progress.carried,
                progress.held,
            )
            u, carried, clipped = made.u, made.carried, jnp.bool_(False)
            # No step is accepted with an estimate that is not finite.
            finite = jnp.all(jnp.isfinite(made.u)) & jnp.all(jnp.isfinite(made.error))
            records = progress.records
            if node.domain.clips:
                states, clipped = clip(row, made)
                clipped = clipped & taken
                u = jnp.where(clipped & states, 0.0, u)
                carried = _select(clipped, _after_clip(made, method.start(u)), carried)
                if context.clip_bytes:
                    numbered = row if table is not None else records.fill[STEPS]
                    records = lax.cond(
                        clipped,
                        lambda records: append_clip(records, leaf_number, numbered, states),
                        lambda records: records,
                        records,
                    )
            violation = _any_negative(u, bounded)
            if node.domain.check_stages and made.stages is not None:
                violation = violation | _any_negative(made.stages, bounded)
            where: dict[str, Any] = {
                "node": node_number,
                "macro_index": carry.clock.macro_index,
                "macro_t": carry.clock.t,
                "node_t": t,
            }
            # A failed check comes before the code of the step it happened in.
            status = first_document_fault(progress.status, made.fault, **where)
            diverged = made.failure == Failure.NO_CONVERGENCE
            status = first_fault(status, diverged, code=ReturnCode.ConvergenceFailure, **where)
            unstable = ~finite | (made.failure == Failure.SINGULAR_MATRIX)
            status = first_fault(status, unstable, code=ReturnCode.Unstable, **where)
            if bounded.any():
                status = first_fault(
                    status, taken & violation, code=ReturnCode.DomainViolation, **where
                )
            if table is None:
                stuck = end <= t
                status = first_fault(status, stuck, code=ReturnCode.DtLessThanMin, **where)
                if context.options.history:
                    records = append_step(
                        records,
                        StepRecords(
                            leaf=jnp.int32(leaf_number),
                            invocation=carry.invocations[leaf_number],
                            t=t,
                            h=h,
                            rejected=jnp.int32(0),
                        ),
                    )
            else:
                slot = table.sample[row]
                records = lax.cond(
                    slot >= 0,
                    lambda records: write_sample(records, slot, equations.place(u)),
                    lambda records: records,
                    records,
                )
            if context.keeps_states:
                records = append_state(records, equations.place(u))
            if records.kept is not None:
                assert table_number is not None  # every leaf of a replay has a table
                own = made.kept if watch is None else KeptInMode(made.kept, watch.mode.side)
                kept = records.kept.with_step(table_number, row, own)
                records = records._replace(kept=kept)
            if watcher is not None:
                assert watch is not None and constants is not None
                watch, changed, hindrance = watcher.repeat(watch, u, end, constants, taken)
                carried = _select(changed, _after_clip(made, method.start(u)), carried)
                status = watcher.recorded(status, hindrance, **where)
            work, reusable = made.work, progress.reusable
            if calls is not None:
                saved = ~jnp.isnan(reusable) & (not calls.same_size or reusable == h)
                counted = jnp.where(taken, calls.each - (calls.reuses & saved), 0)
                work = work._replace(rhs=counted.astype(jnp.int64))
                reusable = jnp.where(taken & ~clipped, h, jnp.nan)
            return _Progress(
                done=progress.done + 1,
                t=end,
                u=u,
                carried=carried,
                held=held,
                reusable=reusable,
                work=jax.tree.map(jnp.add, progress.work, work),
                integral=_with_step(progress.integral, made, taken),
                records=records,
                status=status,
                watch=watch,
            )

        u = carry.u[equations.states]
        before = _paused_at(carry, part, method.start(u))
        start = _Progress(
            done=jnp.int32(0),
            t=interval.t0,
            u=u,
            carried=before.carried,
            held=system.start.lasting(carry),
            reusable=before.reusable,
            work=no_work(),
            integral=before.integral,
            records=carry.records,
            status=carry.status,
            watch=None,
        )
        if watcher is not None:
            first = upcoming(start)
            extent = jnp.where(first.taken, first.h, first.end - first.t)
            constants = system.constants(equations, u, interval.t0, extent, start.held)
            watch, hindrance = _watch(
                carry, part, partial(watcher.begin, u, interval.t0, constants)
            )
            status = watcher.recorded(
                start.status,
                hindrance,
                node=node_number,
                macro_index=carry.clock.macro_index,
                macro_t=carry.clock.t,
                node_t=interval.t0,
            )
            start = start._replace(status=status, watch=watch)
        end = lax.while_loop(keep_going, step, start)
        status, counts, cursors = end.status, carry.counts, carry.cursors
        if left is not None:
            reached = end.t if table is None else table.t[first_row + end.done]
            status = first_fault(
                status,
                remain(end) & (end.done >= left),
                code=ReturnCode.MaxIters,
                node=node_number,
                macro_index=carry.clock.macro_index,
                macro_t=carry.clock.t,
                node_t=reached,
            )
        if not counted_by_host(node, context):
            counts = counts.with_work(leaf_number, end.work)
        invocations = carry.invocations
        if table_number is None:
            counts = counts._replace(accepted=counts.accepted.at[leaf_number].add(end.done))
            invocations = invocations.at[leaf_number].add(1)
        else:
            cursors = cursors.at[table_number].add(jnp.stack([jnp.int32(1), end.done]))
        advanced = system.start.stored(carry, end.held)._replace(
            u=equations.place(end.u),
            integrals=system.integrals(carry, interval, end.integral, part),
            counts=counts,
            cursors=cursors,
            invocations=invocations,
            records=end.records,
            status=status,
            watch=None if carry.watch is None else end.watch,
            paused=_paused(
                carry,
                part,
                method,
                before.attempts,
                end.carried,
                end.reusable,
                end.integral,
                end.watch,
            ),
        )
        return advanced, local

    return advance


def _paused_at(carry: Carry, part: MacroParts | None, carried: Carried) -> Paused:
    """Return what an invocation begins with, or what the part before left if it goes on.

    `carried` is what its method keeps at the start of an invocation. The mode between switching
    surfaces is that of `_watch`.
    """
    afresh = Paused(jnp.int64(0), carried, jnp.float64(jnp.nan), jnp.float64(0.0))
    if part is None or carry.paused is None:
        return afresh
    return _select(part.continues, carry.paused._replace(watch=None), afresh)


def _paused(
    carry: Carry,
    part: MacroParts | None,
    method: StepMethod,
    attempts: jax.Array,
    carried: Carried,
    reusable: jax.Array,
    integral: jax.Array,
    watch: Watch | None,
) -> Paused | None:
    """Return what the next part begins with. A slope from before a change of data is not kept."""
    if part is None or carry.paused is None:
        return None
    return Paused(
        attempts,
        _select(part.changes, method.after_change(carried), carried),
        jnp.where(part.changes, jnp.nan, reusable),
        integral,
        watch,
    )


# Steps chosen from an error estimate


class _Lane(NamedTuple):
    """What the loop over step attempts carries, all of it one unit's own."""

    t: jax.Array
    u: jax.Array
    """The leaf's states."""
    size: jax.Array
    """f64: the controller's size for the next attempt."""
    controller: ControllerState
    previous_accepted: jax.Array
    """bool: whether the attempt before was accepted, false before the first of the run."""
    carried: Carried
    held: Lasting
    next_stop: jax.Array
    """int32: the entry of `SegmentInputs.stops` that the leaf reaches next."""
    attempts: jax.Array
    """int64: the attempts of this invocation."""
    rejected_since: jax.Array
    """int32: those rejected since the last accepted step."""
    accepted: jax.Array
    rejected: jax.Array
    """int64: the steps and the rejected attempts of this invocation."""
    work: Work
    integral: jax.Array
    """f64: that of the functional over the accepted steps."""
    done: jax.Array
    """bool: whether the leaf has reached the end of its interval."""
    records: Records
    status: Status
    watch: Watch | None
    """`None` for a leaf without switching surfaces."""
    undecided: jax.Array
    """bool: whether each attempt decides the mode, which the next accepted step then keeps."""


def _with_chosen_steps(
    node: StepOptions, context: BuildContext, system: LeafSystem
) -> NodeFunction:
    """Return the function of a leaf that chooses its own steps (spec/methods.md §8 to §12).

    Each iteration of its loop is one step attempt, and accepting it is a selection. The
    leaf lands on the end of its interval and, when it is the whole schedule, on every stop
    of the segment. With history enabled it records each accepted step.

    An attempt that crosses a switching surface is not accepted. The iterations after it search
    for the size with which a step just crosses, and then an attempt of that size is.
    """
    control, domain = node.control, node.domain
    controller = Controller.of(control.controller, tableau(node.alg))
    tolerances = tolerances_of(node.control, system.positions, context)
    method = step_method(node, context, system.positions, tolerances)
    bounded = mask_of(domain.nonnegative, system.positions, context)
    clips = domain.clips and bool(bounded.any())
    is_root = node is context.config.schedule
    number = context.adaptive_numbers[node.id]
    leaf_number = context.leaf_numbers[node.id]
    node_number = context.node_numbers[node.id]
    most_attempts = _MOST_ATTEMPTS if control.maxiters is None else control.maxiters
    dtmin = jnp.float64(control.dtmin)

    def advance(
        carry: Carry, local: Local, interval: Interval, inputs: SegmentInputs
    ) -> tuple[Carry, Local]:
        equations = system.equations(carry, local, interval, inputs)
        watcher = system.watcher(equations, carry, local, interval)
        part = _part_of(carry, inputs)
        continues = jnp.bool_(False) if part is None else part.continues
        dtmax = interval.dt if control.dtmax is None else jnp.float64(control.dtmax)
        where: dict[str, Any] = {
            "node": node_number,
            "macro_index": carry.clock.macro_index,
            "macro_t": carry.clock.t,
        }

        def upcoming(next_stop: jax.Array) -> tuple[jax.Array, jax.Array]:
            """Return the next stop, and whether it is inside the interval."""
            if not is_root:
                return interval.t1, jnp.bool_(False)
            stop = inputs.stops[next_stop]
            inside = (next_stop < inputs.stop_count) & (stop < interval.t1)
            return jnp.where(inside, stop, interval.t1), inside

        def begin() -> _Lane:
            """Return the start of the invocation, with the size of its first attempt."""
            u = carry.u[equations.states]
            t = interval.t0
            held = system.start.lasting(carry)
            before = _paused_at(carry, part, method.start(u))
            memory = carry.leaves[number]
            if controller.starts_afresh:
                afresh = LeafCarry(jnp.float64(jnp.nan), controller.initial_state())
                memory = _select(continues, memory, afresh)
            # Both times are the host's, and the padding lies past the segment.
            next_stop = jnp.searchsorted(inputs.stops, t, side="right") if is_root else 0
            next_stop = jnp.asarray(next_stop, jnp.int32)
            size, status = memory.dt, carry.status
            calls, now, watch = jnp.int64(0), equations, None
            estimates = control.dt0 is None and not controller.starts_afresh
            farthest = jnp.minimum(dtmax, upcoming(next_stop)[0] - t)
            undecided = jnp.bool_(False)
            if watcher is not None:
                constants = system.constants(equations, u, t, farthest, held)
                decided = partial(watcher.begin, u, t, constants)
                decide: Callable[[], tuple[Watch, Hindrance]] = decided
                if system.decides_by_size:
                    # Before the first attempt, only the estimate of its size reads a mode.
                    nothing = Watch.unset(watcher.located.surfaces), Hindrance.none()
                    decide = (
                        partial(lax.cond, jnp.isnan(size), decided, lambda: nothing)
                        if estimates
                        else lambda: nothing
                    )
                    undecided = jnp.bool_(True)
                    if part is not None and carry.paused is not None:
                        undecided = ~part.keeps_mode
                watch, hindrance = _watch(carry, part, decide)
                status = watcher.recorded(status, hindrance, **where, node_t=t)
                now = watcher.in_mode(watch)
            unset = jnp.isnan(size) & (status.code == ReturnCode.Success)
            if not estimates:
                given = max(control.dtmin, 1e-5) if control.dt0 is None else control.dt0
                size = jnp.where(unset, clamp_step(jnp, t, given, dtmin, dtmax), size)
            else:

                def estimated() -> tuple[jax.Array, jax.Array, DocumentFault]:
                    none = jnp.float64(0.0)
                    own, _, failed = system.start.equations(now, u, t, none, held, extent=farthest)
                    found = first_step(
                        own.rhs(none), u, t, controller.order, tolerances, dtmin, farthest
                    )
                    return found[0], found[1], first_failed(failed, found[2])

                size, calls, fault = lax.cond(
                    unset,
                    estimated,
                    lambda: (size, calls, no_document_fault()),
                )
                status = first_document_fault(status, fault, **where, node_t=t)
            return _Lane(
                t=t,
                u=u,
                size=size,
                controller=memory.controller,
                previous_accepted=memory.controller.accepted_any | continues,
                carried=before.carried,
                held=held,
                next_stop=next_stop,
                attempts=before.attempts,
                rejected_since=jnp.int32(0),
                accepted=jnp.int64(0),
                rejected=jnp.int64(0),
                work=no_work()._replace(rhs=calls),
                integral=before.integral,
                done=jnp.bool_(False),
                records=carry.records,
                status=status,
                watch=watch,
                undecided=undecided,
            )

        def refusal(
            lane: _Lane, h: jax.Array, lands: jax.Array, bounded: jax.Array | None
        ) -> jax.Array:
            """Return the code that ends the leaf before an attempt of size `h`.

            `bounded` is whether a switching surface gave it, and not the controller.
            """
            first = lane.attempts == 0
            exempt = (lane.previous_accepted & lands) | (
                controller.starts_afresh & first & (h == dtmin)
            )
            exempt = exempt if bounded is None else exempt | bounded
            stuck = ~lane.previous_accepted & (h <= eps(jnp, lane.t))
            return jnp.select(
                [
                    jnp.isnan(h),
                    lane.attempts >= most_attempts,
                    (dtmin > 0.0) & (h <= dtmin) & ~exempt,
                    stuck,
                ],
                [
                    jnp.int32(code)
                    for code in (
                        ReturnCode.DtNaN,
                        ReturnCode.MaxIters,
                        ReturnCode.DtLessThanMin,
                        ReturnCode.Unstable,
                    )
                ],
                jnp.int32(ReturnCode.Success),
            )

        def attempt(lane: _Lane) -> _Lane:
            stop, inside = upcoming(lane.next_stop)
            size = clamp_step(jnp, lane.t, lane.size, dtmin, dtmax)
            watch, sizes = lane.watch, None
            if watcher is None or watch is None:
                h, lands = stop_rule(jnp, lane.t, size, stop)
                code = refusal(lane, h, lands, None)
            else:
                sizes = watcher.size(watch, lane.t, size, stop)
                h, lands = sizes.h, sizes.lands
                code = refusal(lane, h, lands, sizes.bounded)
                code = jnp.where(sizes.searching, ReturnCode.Success, code)
            allowed = code == ReturnCode.Success
            status = first_fault(lane.status, ~allowed, code=code, **where, node_t=lane.t)
            short = lands & (h < eps(jnp, lane.t))
            prepared = None
            if system.decides_by_size:
                assert watcher is not None and watch is not None and sizes is not None
                # The steps that locate a crossing are taken in the mode of the one that crossed.
                deciding = lane.undecided & allowed & ~sizes.searching
                prepared = system.start.equations(
                    equations, lane.u, lane.t, h, lane.held, needed=deciding | (allowed & ~short)
                )
                own, _, failed = prepared

                def constants_of_attempt() -> tuple[StepConstants, DocumentFault]:
                    return own.constants, failed

                watch, hindrance = lax.cond(
                    deciding,
                    partial(watcher.decide_again, watch, lane.u, lane.t, constants_of_attempt),
                    lambda watch=watch: (watch, Hindrance.none()),
                )
                status = watcher.recorded(status, hindrance, **where, node_t=lane.t)
                allowed = status.code == ReturnCode.Success
            # A stop step this short is accepted without computing it.
            skipped = allowed & short
            computed = allowed & ~skipped

            made, held, constants = _step_if(
                computed,
                method,
                system.start,
                _in_mode(equations, watcher, watch),
                lane.u,
                lane.t,
                h,
                lane.carried,
                lane.held,
                None if sizes is None else sizes.searching,
                prepared,
            )
            status = first_document_fault(status, made.fault, **where, node_t=lane.t)
            computed = computed & (status.code == ReturnCode.Success)

            violation = jnp.bool_(False)
            if bounded.any() and not clips:
                violation = _any_negative(made.u, bounded)
            if domain.check_stages and made.stages is not None:
                violation = violation | _any_negative(made.stages, bounded)
            norms = [error_norm(error, lane.u, made.u, tolerances) for error in made.error]
            if made.least_error is not None:
                norms.append(made.least_error)
            error = reduce(maximum_with_nan, norms)
            base = proposal_base(lane.t, h, size, lands, lane.previous_accepted, dtmin, dtmax)
            if sizes is not None:
                base = jnp.where(sizes.crosses, size, base)
            decision = decide(
                controller,
                lane.controller,
                error,
                h,
                base,
                violation,
                made.failure,
            )
            accepted = computed & decision.accepted
            rejected = computed & ~decision.accepted
            advances = accepted | skipped
            reached = jnp.where(lands, stop, lane.t + h)
            # Whether the controller judged the step, and whether the next one starts here too.
            judged, again, ending = computed, rejected, None
            if watcher is not None:
                assert watch is not None and sizes is not None and constants is not None
                ending = watcher.ending(
                    watch, sizes, lane.t, reached, made, constants, computed, skipped, accepted
                )
                status = first_document_fault(status, ending.fault, **where, node_t=lane.t)
                accepted, rejected = accepted & ~ending.retried, rejected & ~ending.retried
                judged, again = computed & ~ending.retried, rejected | ending.retried
                advances = accepted | skipped
            u, clipped, states_clipped = made.u, jnp.bool_(False), None
            if clips:
                states_clipped = jnp.logical_and(bounded, u < 0.0)
                clipped = jnp.any(states_clipped)
                u = jnp.where(states_clipped, 0.0, u)
            u = jnp.where(accepted, u, lane.u)
            changed = clipped
            if watcher is not None:
                assert watch is not None and ending is not None
                watch, changed, hindrance = watcher.settle(
                    watch, ending, u, reached, advances, clipped if clips else None
                )
                status = watcher.recorded(status, hindrance, **where, node_t=reached)
                changed = changed | clipped

            records = lane.records
            if context.options.history:
                row = StepRecords(
                    leaf=jnp.int32(leaf_number),
                    invocation=carry.invocations[leaf_number],
                    t=lane.t,
                    h=h,
                    rejected=lane.rejected_since,
                )
                if states_clipped is not None:
                    records = lax.cond(
                        accepted & clipped,
                        lambda records: append_clip(
                            records, leaf_number, records.fill[STEPS], states_clipped
                        ),
                        lambda records: records,
                        records,
                    )
                records = lax.cond(
                    advances,
                    lambda records: append_step(records, row),
                    lambda records: records,
                    records,
                )
            if context.keeps_states:
                records = lax.cond(
                    advances,
                    lambda records: append_state(records, equations.place(u)),
                    lambda records: records,
                    records,
                )
            if is_root:
                slot = inputs.stop_sample[lane.next_stop]
                records = lax.cond(
                    advances & lands & inside & (slot >= 0),
                    lambda records: write_sample(records, slot, equations.place(u)),
                    lambda records: records,
                    records,
                )
            proposal = jnp.where(
                accepted, propose(reached, decision.size, dtmin, dtmax), decision.size
            )
            # A clipped state, one in a new mode, and the time after a step that was not
            # computed are not where the method left off.
            afresh = method.start(u)
            if_accepted = _select(changed, _after_clip(made, afresh), made.carried)
            carried = _select(again, made.if_rejected, _select(accepted, if_accepted, afresh))
            return _Lane(
                t=jnp.where(advances, reached, lane.t),
                u=u,
                size=jnp.where(judged, proposal, lane.size),
                controller=_select(judged, decision.state, lane.controller),
                previous_accepted=advances
                if ending is None
                else advances | (ending.retried & lane.previous_accepted),
                carried=carried,
                held=_select(accepted, held, lane.held),
                next_stop=lane.next_stop + (advances & lands & inside),
                attempts=lane.attempts + (1 if sizes is None else ~sizes.searching),
                rejected_since=jnp.where(advances, 0, lane.rejected_since + rejected),
                accepted=lane.accepted + advances,
                rejected=lane.rejected + rejected,
                work=jax.tree.map(
                    lambda total, more: total + jnp.where(computed, more, 0), lane.work, made.work
                ),
                integral=_with_step(lane.integral, made, accepted),
                done=advances & lands & ~inside,
                records=records,
                status=status,
                watch=watch,
                undecided=lane.undecided & ~advances,
            )

        def keep_going(lane: _Lane) -> jax.Array:
            return ~lane.done & (lane.status.code == ReturnCode.Success)

        end = lax.while_loop(keep_going, attempt, begin())
        leaves = list(carry.leaves)
        leaves[number] = LeafCarry(end.size, end.controller)
        counts = carry.counts
        advanced = system.start.stored(carry, end.held)._replace(
            u=equations.place(end.u),
            integrals=system.integrals(carry, interval, end.integral, part),
            leaves=tuple(leaves),
            invocations=carry.invocations.at[leaf_number].add(1 if part is None else part.ends),
            counts=counts._replace(
                accepted=counts.accepted.at[leaf_number].add(end.accepted),
                rejected=counts.rejected.at[leaf_number].add(end.rejected),
            ).with_work(leaf_number, end.work),
            records=end.records,
            status=end.status,
            paused=_paused(
                carry,
                part,
                method,
                end.attempts,
                end.carried,
                jnp.float64(jnp.nan),
                end.integral,
                end.watch,
            ),
        )
        return advanced, local

    return advance


def _with_step(integral: jax.Array, made: StepResult, accepted: jax.Array) -> jax.Array:
    """Return an invocation's integral with that of a step, if the step is accepted."""
    if made.integral is None:
        return integral
    return jnp.where(accepted, integral + made.integral, integral)


def _after_clip(made: StepResult, afresh: Carried) -> Carried:
    """Return what the step after one that clipped is given. `afresh` is a fresh start."""
    return afresh if made.if_clipped is None else made.if_clipped


def _select[T](take: jax.Array, new: T, old: T) -> T:
    """Return `new` where `take` holds and `old` elsewhere, for whole structures."""
    return jax.tree.map(lambda x, y: jnp.where(take, x, y), new, old)


def tolerances_of(
    control: Control | SubcycleTolerance, positions: np.ndarray, context: BuildContext
) -> Tolerances:
    """Return the tolerances of the states at `positions`. One that `abstol` leaves out has 1e-6."""
    given = control.abstol
    if isinstance(given, Mapping):
        abstol = np.full(positions.size, 1e-6)
        for name, value in given.items():
            abstol[mask_of((name,), positions, context)] = value
    else:
        abstol = np.full(positions.size, given, float)
    left_out = mask_of(control.uncontrolled, positions, context)
    return Tolerances(
        abstol=jnp.asarray(abstol),
        reltol=jnp.float64(control.reltol),
        counted=jnp.asarray(~left_out),
        watched=jnp.asarray(left_out),
    )


def _refuse_unsupported(node: StepOptions, context: BuildContext) -> None:
    """Raise `UnsupportedError` for the first option of a leaf that is not implemented.

    A `dt_scope` is no such option at a fixed step: with steps from a table, every cell
    takes the same.
    """
    scope = node.control.dt_scope
    family = tableau(node.alg).family
    refused = {
        f"dt_scope {scope!r} of a leaf that chooses its own steps": (
            node.is_adaptive and scope != "global"
        ),
        "an abstol that names a model value": names_a_value(node.control.abstol),
        "domain.check_stages of a method that is not a Rosenbrock method": (
            bool(node.domain.nonnegative) and node.domain.check_stages and family != "rosenbrock"
        ),
        FROZEN_OF_COUPLED: isinstance(node, CoupledNode) and bool(node.frozen),
        UNKNOWNS_WITHOUT_MACRO_STEP: (
            isinstance(node, CoupledNode) and takes_the_macro_steps(node, context.config.step)
        ),
        # The held values can then decide another mode at each attempt at the first step. Rust
        # decides it at each (`leaf.rs:2775`), and Julia at the first alone (`leaf.jl:397`).
        "held inputs beside switching surfaces and a parameter bound to the leaf's step": (
            "leaf" in node.bind_dt.values()
            and not node.frozen
            and bool(held_observeds(node, context))
            and Switching.of(node, context) is not None
        ),
        GMRES_OF_COUPLED: isinstance(node, CoupledNode) and solved_by_gmres(node),
    }
    for construct, applies in UNSUPPORTED_PRECISIONS:
        if applies(node, context.config.precision):
            raise UnsupportedError(construct.format(node), node.id)
    for construct, present in refused.items():
        if present:
            raise UnsupportedError(construct, node.id)
