"""The invocation of a leaf: its states, its steps and their records.

A leaf takes its steps from a table the host made, or chooses them from an error estimate. In
a replay, the table holds the steps that the leaf chose in the recorded run.
Both kinds share the gathering of the leaf's states and its right-hand side.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import reduce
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
from ..kernels.linearized import Work, no_work
from ..kernels.norms import Tolerances, error_norm
from ..numerics import maximum_with_nan
from ..operators.interface import Operator, no_document_fault
from ..schedule import LeafNode, PrecisionRoles
from ..tableau import tableau
from ..time_arithmetic import clamp_step, eps, stop_rule
from .bindings import ParameterBinding, as_index, bind_parameters
from .carry import (
    COUNTED_BY_HOST,
    Carry,
    Interval,
    LeafCarry,
    Local,
    MacroParts,
    NodeFunction,
    Paused,
    SegmentInputs,
    StepTable,
)
from .context import BuildContext
from .integrands import Integrand
from .method import Carried, Equations, StepMethod, StepResult, step_method
from .records import Records, StepRecords, append_clip, append_step, write_sample
from .status import ReturnCode, Status, first_document_fault, first_fault

_MOST_ATTEMPTS = 1_000_000
"""The step attempts an invocation may make when `control.maxiters` does not say
(spec/methods.md §12)."""


def build_leaf(node: LeafNode, context: BuildContext) -> NodeFunction:
    """Return the function of a `leaf` node.

    It gathers the states the leaf's operators write, takes the steps of the invocation
    and scatters the result into the model state.

    After a fault the leaf's states are those of the step that failed. They mean nothing,
    because the macro step is discarded.
    """
    _refuse_unsupported(node, context)
    system = _System.of(node, context)
    if node.id in context.adaptive_numbers:
        return _with_chosen_steps(node, context, system)
    return _with_table_steps(node, context, system)


# What the two kinds share


@dataclass(frozen=True, eq=False)
class _System:
    """The states and the operators of a leaf."""

    node: str
    positions: np.ndarray
    """The canonical positions of its states, ascending."""
    operators: tuple[Operator, ...]
    bind: ParameterBinding
    integrand: Integrand | None

    @classmethod
    def of(cls, node: LeafNode, context: BuildContext) -> "_System":
        operators = tuple(context.problem.operators[name] for name in node.operators)
        return cls(
            node.id,
            context.positions(node),
            operators,
            bind_parameters(node, context),
            context.integrand,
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

    def integrals(self, carry: Carry, interval: Interval, own: jax.Array) -> jax.Array:
        """Return the run's integrals after an invocation whose steps gave the integral `own`.

        `carry` is from before the invocation. The states that the leaf does not advance are
        constant, and so is what they add to the integrand.
        """
        if self.integrand is None:
            return carry.integrals
        rest = self.integrand.outside(self.positions)(carry.u) * (interval.t1 - interval.t0)
        return carry.integrals + (own + rest)


def _mask_of(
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


def _part_of(carry: Carry, inputs: SegmentInputs) -> MacroParts | None:
    """Return the entries of `SegmentInputs.parts` for the invocation that begins."""
    if inputs.parts is None:
        return None
    return MacroParts(*(entry[carry.clock.done_in_segment] for entry in inputs.parts))


def paused_leaf(context: BuildContext) -> Paused | None:
    """Return `Carry.paused` at the start of a run, or `None` if its program reads none."""
    root = context.config.schedule
    if not context.in_parts or not isinstance(root, LeafNode):
        return None
    positions = context.positions(root)
    method = step_method(root, context, positions, tolerances_of(root, positions, context))
    u = jnp.zeros(positions.size, context.problem.u0.dtype)
    return Paused(jnp.int64(0), method.start(u))


def _step_if(
    taken: jax.Array,
    method: StepMethod,
    equations: Equations,
    u: jax.Array,
    t: jax.Array,
    h: jax.Array,
    carried: Carried,
) -> StepResult:
    """Return a method's step if `taken` holds, and otherwise one that leaves `u` as it is.

    Every step of every leaf is made here, as a branch that the compiler does not merge with
    what is around it. A step that a leaf chose and the same step read from a table are then
    compiled to the same operations, which gives them the same bits. Written into the loop
    itself, a Jacobian that does not change would be moved out of one loop and not out of the
    other, and what is left would be rounded differently.
    """

    # Traced once, because the other branch needs the shapes and an operator can be large.
    traced, shapes = jax.make_jaxpr(
        lambda: method.step(equations, u, t, h, carried), return_shape=True
    )()

    def step() -> StepResult:
        values = eval_jaxpr(traced.jaxpr, traced.consts)
        return jax.tree.unflatten(jax.tree.structure(shapes), values)

    def stay() -> StepResult:
        nothing = jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), shapes)
        return nothing._replace(u=u, fault=no_document_fault(), carried=method.start(u))

    return lax.cond(taken, step, stay)


# Steps from a table


class _Progress(NamedTuple):
    """What the loop over an invocation's rows carries."""

    done: jax.Array
    """int32: the steps taken."""
    u: jax.Array
    """The leaf's states."""
    carried: Carried
    work: Work
    integral: jax.Array
    """f64: that of the functional over the steps taken."""
    records: Records
    status: Status


def _with_table_steps(node: LeafNode, context: BuildContext, system: _System) -> NodeFunction:
    """Return the function of a leaf in `context.table_numbers`.

    It takes its steps from its table and advances its cursors, stores the samples the
    table asks for, and reports a state that is not finite, or a matrix that cannot
    be factored, as `ReturnCode.Unstable`, a stage that did not converge as
    `ReturnCode.ConvergenceFailure` and a state outside the domain as
    `ReturnCode.DomainViolation`.

    In a replay of a leaf that chose its steps, the method makes its error estimate as it did
    then, and passes the same values from step to step, so that both programs do the same
    arithmetic. The leaf clips the states that the tape says, whatever their sign.
    """
    tolerances = tolerances_of(node, system.positions, context)
    method = step_method(node, context, system.positions, tolerances)
    counted_here = node.is_adaptive or tableau(node.alg).family not in COUNTED_BY_HOST
    table_number = context.table_numbers[node.id]
    node_number = context.node_numbers[node.id]
    # An invocation that was recorded kept to its limit, which counts rejected attempts too.
    max_steps = None if node.is_adaptive else node.control.maxiters
    bounded = _mask_of(node.domain.nonnegative, system.positions, context)

    def advance(
        carry: Carry, local: Local, interval: Interval, inputs: SegmentInputs
    ) -> tuple[Carry, Local]:
        equations = system.equations(carry, local, interval, inputs)
        table = inputs.tables[table_number]
        invocation, first_row = carry.cursors[table_number]
        steps = table.steps[invocation]
        part = _part_of(carry, inputs)
        # What is left of the invocation's limit, after the steps of its earlier parts.
        left = max_steps if max_steps is None or part is None else max_steps - part.taken
        allowed = steps if left is None else jnp.minimum(steps, left)

        def keep_going(progress: _Progress) -> jax.Array:
            return (progress.done < allowed) & (progress.status.code == ReturnCode.Success)

        def step(progress: _Progress) -> _Progress:
            row = first_row + progress.done
            t, h = table.t[row], table.h[row]

            taken = h != 0.0  # a stop step too short to compute has no size in the table
            made = _step_if(taken, method, equations, progress.u, t, h, progress.carried)
            u, carried = made.u, made.carried
            if table.clip is not None:
                u, carried = _clip_as_recorded(table, row, made, method.start(u))
            # No step is accepted with an estimate that is not finite.
            finite = jnp.all(jnp.isfinite(made.u)) & jnp.all(jnp.isfinite(made.error))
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
            slot = table.sample[row]
            records = lax.cond(
                slot >= 0,
                lambda records: write_sample(records, slot, equations.place(u)),
                lambda records: records,
                progress.records,
            )
            if records.kept is not None:
                kept = records.kept.with_step(table_number, row, made.kept)
                records = records._replace(kept=kept)
            work = jax.tree.map(jnp.add, progress.work, made.work)
            return _Progress(
                done=progress.done + 1,
                u=u,
                carried=carried,
                work=work,
                integral=_with_step(progress.integral, made, taken),
                records=records,
                status=status,
            )

        u = carry.u[equations.states]
        start = _Progress(
            done=jnp.int32(0),
            u=u,
            carried=_carried_on(carry, part, method.start(u)),
            work=no_work(),
            integral=jnp.float64(0.0),
            records=carry.records,
            status=carry.status,
        )
        end = lax.while_loop(keep_going, step, start)
        status = end.status
        if left is not None:
            status = first_fault(
                status,
                steps > left,
                code=ReturnCode.MaxIters,
                node=node_number,
                macro_index=carry.clock.macro_index,
                macro_t=carry.clock.t,
                node_t=table.t[first_row + end.done],
            )
        advanced = carry._replace(
            u=equations.place(end.u),
            integrals=system.integrals(carry, interval, end.integral),
            counts=(
                carry.counts.with_work(context.leaf_numbers[node.id], end.work)
                if counted_here
                else carry.counts
            ),
            cursors=carry.cursors.at[table_number].add(jnp.stack([jnp.int32(1), steps])),
            records=end.records,
            status=status,
            paused=None if part is None else Paused(jnp.int64(0), method.after_change(end.carried)),
        )
        return advanced, local

    return advance


def _carried_on(carry: Carry, part: MacroParts | None, afresh: Carried) -> Carried:
    """Return what an invocation's first step is given: what the part before it left, if any."""
    if part is None or carry.paused is None:
        return afresh
    return _select(part.continues, carry.paused.carried, afresh)


def _clip_as_recorded(
    table: StepTable, row: jax.Array, made: StepResult, afresh: Carried
) -> tuple[jax.Array, Carried]:
    """Return a step's state with what its row says clipped, and what the next step is given."""
    assert table.clip is not None and table.clipped is not None
    entry = table.clip[row]
    clips = entry >= 0
    states = jnp.unpackbits(table.clipped[entry], count=made.u.size).astype(bool)
    return (
        jnp.where(clips & states, 0.0, made.u),
        _select(clips, _after_clip(made, afresh), made.carried),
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


def _with_chosen_steps(node: LeafNode, context: BuildContext, system: _System) -> NodeFunction:
    """Return the function of a leaf that chooses its own steps (spec/methods.md §8 to §12).

    Each iteration of its loop is one step attempt, and accepting it is a selection. The
    leaf lands on the end of its interval and, when it is the whole schedule, on every stop
    of the segment. It records each accepted step.
    """
    control, domain = node.control, node.domain
    controller = Controller.of(control.controller, tableau(node.alg))
    tolerances = tolerances_of(node, system.positions, context)
    method = step_method(node, context, system.positions, tolerances)
    bounded = _mask_of(domain.nonnegative, system.positions, context)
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
            memory = carry.leaves[number]
            if controller.starts_afresh:
                afresh = LeafCarry(jnp.float64(jnp.nan), controller.initial_state())
                memory = _select(continues, memory, afresh)
            # Both times are the host's, and the padding lies past the segment.
            next_stop = jnp.searchsorted(inputs.stops, t, side="right") if is_root else 0
            next_stop = jnp.asarray(next_stop, jnp.int32)
            size, status = memory.dt, carry.status
            calls = jnp.int64(0)
            unset = jnp.isnan(size) & (status.code == ReturnCode.Success)
            if control.dt0 is not None or controller.starts_afresh:
                given = max(control.dtmin, 1e-5) if control.dt0 is None else control.dt0
                size = jnp.where(unset, clamp_step(jnp, t, given, dtmin, dtmax), size)
            else:
                farthest = jnp.minimum(dtmax, upcoming(next_stop)[0] - t)
                size, calls, fault = lax.cond(
                    unset,
                    lambda: tuple(
                        first_step(
                            equations.rhs(jnp.float64(0.0)),
                            u,
                            t,
                            controller.order,
                            tolerances,
                            dtmin,
                            farthest,
                        )
                    ),
                    lambda: (size, calls, no_document_fault()),
                )
                status = first_document_fault(status, fault, **where, node_t=t)
            return _Lane(
                t=t,
                u=u,
                size=size,
                controller=memory.controller,
                previous_accepted=memory.controller.accepted_any | continues,
                carried=_carried_on(carry, part, method.start(u)),
                next_stop=next_stop,
                attempts=(
                    jnp.int64(0)
                    if carry.paused is None
                    else jnp.where(continues, carry.paused.attempts, 0)
                ),
                rejected_since=jnp.int32(0),
                accepted=jnp.int64(0),
                rejected=jnp.int64(0),
                work=no_work()._replace(rhs=calls),
                integral=jnp.float64(0.0),
                done=jnp.bool_(False),
                records=carry.records,
                status=status,
            )

        def refusal(lane: _Lane, h: jax.Array, lands: jax.Array) -> jax.Array:
            """Return the code that ends the leaf before an attempt of size `h`."""
            first = lane.attempts == 0
            exempt = (lane.previous_accepted & lands) | (
                controller.starts_afresh & first & (h == dtmin)
            )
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
            h, lands = stop_rule(jnp, lane.t, size, stop)
            code = refusal(lane, h, lands)
            allowed = code == ReturnCode.Success
            # A stop step this short is accepted without computing it.
            skipped = allowed & lands & (h < eps(jnp, lane.t))
            computed = allowed & ~skipped

            made = _step_if(computed, method, equations, lane.u, lane.t, h, lane.carried)
            status = first_fault(lane.status, ~allowed, code=code, **where, node_t=lane.t)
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
            decision = decide(
                controller,
                lane.controller,
                error,
                h,
                proposal_base(lane.t, h, size, lands, lane.previous_accepted, dtmin, dtmax),
                violation,
                made.failure,
            )
            accepted = computed & decision.accepted
            rejected = computed & ~decision.accepted
            advances = accepted | skipped
            reached = jnp.where(lands, stop, lane.t + h)
            u, clipped, states_clipped = made.u, jnp.bool_(False), None
            if clips:
                states_clipped = bounded & (u < 0.0)
                clipped = jnp.any(states_clipped)
                u = jnp.where(states_clipped, 0.0, u)
            u = jnp.where(accepted, u, lane.u)

            row = StepRecords(
                leaf=jnp.int32(leaf_number),
                invocation=carry.invocations[leaf_number],
                t=lane.t,
                h=h,
                rejected=lane.rejected_since,
            )
            records = lane.records
            if states_clipped is not None and context.options.history:
                records = lax.cond(
                    accepted & clipped,
                    lambda records: append_clip(records, states_clipped),
                    lambda records: records,
                    records,
                )
            records = lax.cond(
                advances,
                lambda records: append_step(records, row),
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
            # A clipped state, and the time after a step that was not computed, are not where
            # the method left off.
            afresh = method.start(u)
            if_accepted = _select(clipped, _after_clip(made, afresh), made.carried)
            carried = _select(rejected, made.if_rejected, _select(accepted, if_accepted, afresh))
            return _Lane(
                t=jnp.where(advances, reached, lane.t),
                u=u,
                size=jnp.where(computed, proposal, lane.size),
                controller=_select(computed, decision.state, lane.controller),
                previous_accepted=advances,
                carried=carried,
                next_stop=lane.next_stop + (advances & lands & inside),
                attempts=lane.attempts + 1,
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
            )

        def keep_going(lane: _Lane) -> jax.Array:
            return ~lane.done & (lane.status.code == ReturnCode.Success)

        end = lax.while_loop(keep_going, attempt, begin())
        leaves = list(carry.leaves)
        leaves[number] = LeafCarry(end.size, end.controller)
        counts = carry.counts
        advanced = carry._replace(
            u=equations.place(end.u),
            integrals=system.integrals(carry, interval, end.integral),
            leaves=tuple(leaves),
            invocations=carry.invocations.at[leaf_number].add(1 if part is None else part.ends),
            counts=counts._replace(
                accepted=counts.accepted.at[leaf_number].add(end.accepted),
                rejected=counts.rejected.at[leaf_number].add(end.rejected),
            ).with_work(leaf_number, end.work),
            records=end.records,
            status=end.status,
            paused=(
                None if part is None else Paused(end.attempts, method.after_change(end.carried))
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


def tolerances_of(node: LeafNode, positions: np.ndarray, context: BuildContext) -> Tolerances:
    """Return the tolerances of a leaf's states. A state that `abstol` leaves out has 1e-6."""
    given = node.control.abstol
    if isinstance(given, Mapping):
        abstol = np.full(positions.size, 1e-6)
        for name, value in given.items():
            abstol[_mask_of((name,), positions, context)] = value
    else:
        abstol = np.full(positions.size, given, float)
    left_out = _mask_of(node.control.uncontrolled, positions, context)
    return Tolerances(
        abstol=jnp.asarray(abstol),
        reltol=jnp.float64(node.control.reltol),
        counted=jnp.asarray(~left_out),
        watched=jnp.asarray(left_out),
    )


def _refuse_unsupported(node: LeafNode, context: BuildContext) -> None:
    """Raise `UnsupportedError` for the first option of a leaf that is not implemented.

    A `dt_scope` is no such option at a fixed step: with steps from a table, every cell
    takes the same.
    """
    precision, scope = context.config.precision, node.control.dt_scope
    family = tableau(node.alg).family
    refused = {
        f"dt_scope {scope!r} of a leaf that chooses its own steps": (
            node.is_adaptive and scope != "global"
        ),
        "a leaf whose interval depends on the state": (
            not node.is_adaptive and node.id not in context.table_numbers
        ),
        "the leaf option frozen": bool(node.frozen),
        "the leaf option freeze": bool(node.freeze),
        "domain.check_stages of a method that is not a Rosenbrock method": (
            bool(node.domain.nonnegative) and node.domain.check_stages and family != "rosenbrock"
        ),
        "clipping to the domain at a fixed step": node.domain.clips and not node.is_adaptive,
        "a precision other than f64": any(
            precision.get(name, PrecisionRoles()) != PrecisionRoles()
            for name in ("default", node.id, *node.operators)
        ),
    }
    for construct, present in refused.items():
        if present:
            raise UnsupportedError(construct, node.id)
