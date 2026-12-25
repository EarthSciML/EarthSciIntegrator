"""The invocation of a leaf: its states, its steps and their records.

A leaf takes its steps from a table the host made, or chooses them from an error estimate.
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
from ..operators.interface import DocumentFault, Operator, no_document_fault
from ..schedule import LeafNode, PrecisionRoles
from ..tableau import tableau
from ..time_arithmetic import clamp_step, eps, stop_rule
from .bindings import ParameterBinding, as_index, bind_parameters
from .carry import COUNTED_BY_HOST, Carry, Interval, LeafCarry, Local, NodeFunction, SegmentInputs
from .context import BuildContext
from .method import Carried, Equations, step_method
from .records import Records, StepRecords, append_step, write_sample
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
    if node.is_adaptive:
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

    @classmethod
    def of(cls, node: LeafNode, context: BuildContext) -> "_System":
        operators = tuple(context.problem.operators[name] for name in node.operators)
        positions = np.unique(np.concatenate([operator.writes for operator in operators]))
        return cls(node.id, positions, operators, bind_parameters(node, context))

    def equations(
        self, carry: Carry, local: Local, interval: Interval, inputs: SegmentInputs
    ) -> Equations:
        """Return the leaf's equations during one invocation."""
        forcing = inputs.forcing.current
        if forcing:
            raise UnsupportedError("operators that read data", self.node)
        return Equations(
            operators=self.operators,
            parts=tuple(
                as_index(np.searchsorted(self.positions, operator.writes))
                for operator in self.operators
            ),
            states=as_index(self.positions),
            model=carry.u,
            parameters=lambda h: self.bind(carry.p, local, interval, h),
            forcing=forcing,
        )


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


# Steps from a table


class _Progress(NamedTuple):
    """What the loop over an invocation's rows carries."""

    done: jax.Array
    """int32: the steps taken."""
    u: jax.Array
    """The leaf's states."""
    carried: Carried
    work: Work
    records: Records
    status: Status


class _Taken(NamedTuple):
    """What one row of the table made of the leaf's states."""

    u: jax.Array
    carried: Carried
    fault: DocumentFault
    failure: jax.Array
    """int32: a `Failure`."""
    finite: jax.Array
    """bool: whether every state is finite."""
    violation: jax.Array
    """bool: whether a state, or a checked stage, is outside the domain."""
    work: Work
    """The invocation's work, with this row's."""


def _with_table_steps(node: LeafNode, context: BuildContext, system: _System) -> NodeFunction:
    """Return the function of a leaf in `context.table_numbers`.

    It takes its steps from its table and advances its cursors, stores the samples the
    table asks for, and reports a state that is not finite, or a matrix that cannot
    be factored, as `ReturnCode.Unstable`, a stage that did not converge as
    `ReturnCode.ConvergenceFailure` and a state outside the domain as
    `ReturnCode.DomainViolation`.
    """
    tolerances = _tolerances(node, system.positions, context)
    method = step_method(node, context, system.positions, tolerances)
    counted_here = tableau(node.alg).family not in COUNTED_BY_HOST
    table_number = context.table_numbers[node.id]
    node_number = context.node_numbers[node.id]
    max_steps = node.control.maxiters
    bounded = _mask_of(node.domain.nonnegative, system.positions, context)

    def advance(
        carry: Carry, local: Local, interval: Interval, inputs: SegmentInputs
    ) -> tuple[Carry, Local]:
        equations = system.equations(carry, local, interval, inputs)
        table = inputs.tables[table_number]
        invocation, first_row = carry.cursors[table_number]
        steps = table.steps[invocation]
        allowed = steps if max_steps is None else jnp.minimum(steps, max_steps)

        def keep_going(progress: _Progress) -> jax.Array:
            return (progress.done < allowed) & (progress.status.code == ReturnCode.Success)

        def step(progress: _Progress) -> _Progress:
            row = first_row + progress.done
            t, h = table.t[row], table.h[row]

            def computed(u: jax.Array) -> _Taken:
                made = method.step(equations, u, t, h, progress.carried)
                finite = jnp.all(jnp.isfinite(made.u))
                violation = _any_negative(made.u, bounded)
                if node.domain.check_stages and made.stages is not None:
                    violation = violation | _any_negative(made.stages, bounded)
                work = jax.tree.map(jnp.add, progress.work, made.work)
                return _Taken(
                    made.u, made.carried, made.fault, made.failure, finite, violation, work
                )

            def too_short(u: jax.Array) -> _Taken:
                no, yes, none = jnp.bool_(False), jnp.bool_(True), jnp.int32(Failure.NONE)
                return _Taken(u, method.start(u), no_document_fault(), none, yes, no, progress.work)

            taken = lax.cond(h == 0.0, too_short, computed, progress.u)
            u = taken.u
            where: dict[str, Any] = {
                "node": node_number,
                "macro_index": carry.clock.macro_index,
                "macro_t": carry.clock.t,
                "node_t": t,
            }
            # A failed check comes before the code of the step it happened in.
            status = first_document_fault(progress.status, taken.fault, **where)
            diverged = taken.failure == Failure.NO_CONVERGENCE
            status = first_fault(status, diverged, code=ReturnCode.ConvergenceFailure, **where)
            unstable = ~taken.finite | (taken.failure == Failure.SINGULAR_MATRIX)
            status = first_fault(status, unstable, code=ReturnCode.Unstable, **where)
            if bounded.any():
                status = first_fault(
                    status, taken.violation, code=ReturnCode.DomainViolation, **where
                )
            slot = table.sample[row]
            records = lax.cond(
                slot >= 0,
                lambda records: write_sample(records, slot, equations.place(u)),
                lambda records: records,
                progress.records,
            )
            return _Progress(progress.done + 1, u, taken.carried, taken.work, records, status)

        u = carry.u[equations.states]
        start = _Progress(jnp.int32(0), u, method.start(u), no_work(), carry.records, carry.status)
        end = lax.while_loop(keep_going, step, start)
        status = end.status
        if max_steps is not None:
            status = first_fault(
                status,
                steps > max_steps,
                code=ReturnCode.MaxIters,
                node=node_number,
                macro_index=carry.clock.macro_index,
                macro_t=carry.clock.t,
                node_t=table.t[first_row + end.done],
            )
        advanced = carry._replace(
            u=equations.place(end.u),
            counts=(
                carry.counts.with_work(context.leaf_numbers[node.id], end.work)
                if counted_here
                else carry.counts
            ),
            cursors=carry.cursors.at[table_number].add(jnp.stack([jnp.int32(1), steps])),
            records=end.records,
            status=status,
        )
        return advanced, local

    return advance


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
    done: jax.Array
    """bool: whether the leaf has reached the end of its interval."""
    records: Records
    status: Status


def _with_chosen_steps(node: LeafNode, context: BuildContext, system: _System) -> NodeFunction:
    """Return the function of a leaf that chooses its own steps (spec/methods.md §8 to §12).

    Each iteration of its loop is one step attempt, and accepting it is a selection. The
    leaf lands on the end of its interval and, when it is the whole schedule, on every stop
    of the segment. With history enabled it records each accepted step.
    """
    control, domain = node.control, node.domain
    controller = Controller.of(control.controller, tableau(node.alg))
    tolerances = _tolerances(node, system.positions, context)
    method = step_method(node, context, system.positions, tolerances)
    bounded = _mask_of(domain.nonnegative, system.positions, context)
    clips = domain.on_violation == "clip" and bool(bounded.any())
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
                memory = LeafCarry(jnp.float64(jnp.nan), controller.initial_state())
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
                previous_accepted=memory.controller.accepted_any,
                carried=method.start(u),
                next_stop=next_stop,
                attempts=jnp.int64(0),
                rejected_since=jnp.int32(0),
                accepted=jnp.int64(0),
                rejected=jnp.int64(0),
                work=no_work()._replace(rhs=calls),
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

            # The one attempt that may not be computed is computed all the same, and nothing
            # of it is used.
            made = method.step(equations, lane.u, lane.t, h, lane.carried)
            failed = made.fault._replace(check=jnp.where(computed, made.fault.check, -1))
            status = first_fault(lane.status, ~allowed, code=code, **where, node_t=lane.t)
            status = first_document_fault(status, failed, **where, node_t=lane.t)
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
            u, clipped = made.u, jnp.bool_(False)
            if clips:
                clipped = _any_negative(u, bounded)
                u = jnp.where(bounded & (u < 0.0), 0.0, u)
            u = jnp.where(accepted, u, lane.u)

            records = lane.records
            if context.options.history:
                row = StepRecords(
                    leaf=jnp.int32(leaf_number),
                    invocation=carry.invocations[leaf_number],
                    t=lane.t,
                    h=h,
                    rejected=lane.rejected_since,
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
            if_clipped = afresh if made.if_clipped is None else made.if_clipped
            if_accepted = _select(clipped, if_clipped, made.carried)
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
            leaves=tuple(leaves),
            invocations=carry.invocations.at[leaf_number].add(1),
            counts=counts._replace(
                accepted=counts.accepted.at[leaf_number].add(end.accepted),
                rejected=counts.rejected.at[leaf_number].add(end.rejected),
            ).with_work(leaf_number, end.work),
            records=end.records,
            status=end.status,
        )
        return advanced, local

    return advance


def _select[T](take: jax.Array, new: T, old: T) -> T:
    """Return `new` where `take` holds and `old` elsewhere, for whole structures."""
    return jax.tree.map(lambda x, y: jnp.where(take, x, y), new, old)


def _tolerances(node: LeafNode, positions: np.ndarray, context: BuildContext) -> Tolerances:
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
        "clipping to the domain at a fixed step": (
            bool(node.domain.nonnegative)
            and node.domain.on_violation == "clip"
            and not node.is_adaptive
        ),
        "a precision other than f64": any(
            precision.get(name, PrecisionRoles()) != PrecisionRoles()
            for name in ("default", node.id, *node.operators)
        ),
    }
    for construct, present in refused.items():
        if present:
            raise UnsupportedError(construct, node.id)
