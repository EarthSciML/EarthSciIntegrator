"""The `solve` node, which brings algebraic unknowns to a root (spec/methods.md §15)."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import lax

from ..kernels.algebraic import ActiveSet
from ..kernels.newton import Stage
from ..schedule import ScaleParameter, SolveNode
from .bindings import as_index, bind_parameters
from .carry import Carry, Interval, Local, NodeFunction, SegmentInputs, with_kept_state
from .context import BuildContext
from .records import RecoveryRecords, SolutionRecords, append_recovery, append_solution
from .solve_attempts import Invocation
from .status import ReturnCode, Status, first_document_fault, first_fault

_INVALID = (
    "",
    ": the scale of {} is not positive and finite",
    ": the lower bound of {} exceeds its upper bound",
    ": {} has no finite lower bound to snap to",
)
"""Why a solve can fail before its first attempt, by the first of `Status.details`."""


def describe_invalid(status: Status, context: BuildContext) -> str:
    """Return why no attempt of a failed `solve` node was made, or nothing if some were."""
    position = int(status.element)
    for state in context.problem.layout.variables:
        if state.offset <= position < state.offset + state.size:
            element = f"{state.name!r} at element {position - state.offset}"
            return _INVALID[int(status.details[0])].format(element)
    return ""


def recovery_scaling(
    node: SolveNode, context: BuildContext
) -> Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    """Return what gives, for the parameters of an invocation and the number of recovery actions
    that it took, the parameters that its last attempt solved with and the factor of each."""
    names = context.problem.param_names
    actions: list[ScaleParameter | None] = []
    for action in node.method.recover:
        actions += [action] * action.max if isinstance(action, ScaleParameter) else [None]

    def scaled(p: jax.Array, taken: jax.Array) -> tuple[jax.Array, jax.Array]:
        factors = jnp.ones_like(p)
        for number, action in enumerate(actions):
            if action is not None:
                position = names.index(action.name)
                by = jnp.where(number < taken, action.by, 1.0)
                p, factors = p.at[position].multiply(by), factors.at[position].multiply(by)
        return p, factors

    return scaled


def active_sets(packed: jax.Array, size: int) -> tuple[jax.Array, jax.Array]:
    """Return which unknowns are at their lower and at their upper bound, as bool, from
    `SolutionTable.active`."""
    lower, upper = jnp.unpackbits(packed, axis=-1, count=size).astype(bool)
    return lower, upper


def build_solve(node: SolveNode, context: BuildContext) -> NodeFunction:
    """Return the function of a `solve` node.

    The unknowns, and the states of a `relax` method's `last_pass`, are assigned when an
    attempt converged. Otherwise nothing is, and the node ends the run. In a replay it takes
    its solution from the tape. `RunOptions.correct_stages` then gets the equations of that
    solution, with the unknowns that the tape has at a bound held there.
    """
    invocation = context.kept_solves.get(node.id) or Invocation.of(node, context)
    unknowns = as_index(context.positions(node))
    reported = as_index(context.last_pass_positions(node))
    bind = bind_parameters(node, context)
    number, node_number = context.solve_numbers[node.id], context.node_numbers[node.id]
    cursor = context.solve_cursors + number, 0
    history = context.options.history
    kept, scaling = context.map_numbers.get(node.id), recovery_scaling(node, context)

    def assigned(carry: Carry, usable: jax.Array, z: jax.Array, last_pass: jax.Array) -> Carry:
        u = carry.u
        for where, value in ((unknowns, z), (reported, last_pass)):
            u = u.at[where].set(jnp.where(usable, value.astype(u.dtype), u[where]))
        return carry._replace(u=u)

    def recorded(carry: Carry, row: SolutionRecords) -> Carry:
        if not history or context.for_adjoint:
            return carry
        return carry._replace(records=append_solution(carry.records, number, row))

    def replay(
        carry: Carry, local: Local, interval: Interval, inputs: SegmentInputs
    ) -> tuple[Carry, Local]:
        given = jax.tree.map(lambda x: x[carry.cursors[cursor]], inputs.solutions[number])
        carry = carry._replace(cursors=carry.cursors.at[cursor].add(1))
        z = given.z
        if (correct := context.options.correct_stages) is not None:
            p, _ = scaling(bind(carry.p, local, interval, interval.dt), given.actions)
            f = invocation.on_active_set(
                carry.u, p, interval.t0, inputs.buffers, *active_sets(given.active, z.size)
            )
            # The equations 0 = f(z), written as those of a stage.
            one, nothing = jnp.float64(1.0), jnp.zeros(z.size)
            z = correct(f, None, Stage(nothing, 1.0, interval.t0, one, one, jnp.zeros_like), z)
        if kept is not None:
            carry = with_kept_state(carry, kept, context)
        carry = assigned(carry, carry.status.code == ReturnCode.Success, z, given.last_pass)
        none = jnp.zeros(z.size, bool)
        row = _solution(z, 0, 0, ActiveSet(none, none, none), given.last_pass)
        return recorded(carry, row), local

    def advance(
        carry: Carry, local: Local, interval: Interval, inputs: SegmentInputs
    ) -> tuple[Carry, Local]:
        p = bind(carry.p, local, interval, interval.dt)
        ready = carry.status.code == ReturnCode.Success
        kept = carry.jacobians.get(node.id)
        # Everything a solve evaluates is at the start of its interval, so no part of it reads
        # the data of an epoch that starts at the end (spec/methods.md §15.1).
        solved = invocation.solve(
            carry.u, p, interval.t0, inputs.buffers, carry.warm[number], ready, kept
        )
        if kept is not None:
            assert solved.latest is not None
            own = {node.id: kept._replace(latest=solved.latest)}
            carry = carry._replace(jacobians={**carry.jacobians, **own})
        status = first_document_fault(
            carry.status,
            solved.fault,
            node=node_number,
            macro_index=carry.clock.macro_index,
            macro_t=carry.clock.t,
            node_t=interval.t0,
        )
        status = first_fault(
            status,
            ~solved.converged,
            code=ReturnCode.SolveFailure,
            node=node_number,
            macro_index=carry.clock.macro_index,
            macro_t=carry.clock.t,
            node_t=interval.t0,
            element=solved.element,
            details=jnp.zeros(4, jnp.int64).at[0].set(solved.invalid),
        )
        carry = carry._replace(status=status, counts=carry.counts.with_solve(number, solved.work))
        usable = status.code == ReturnCode.Success
        carry = assigned(carry, usable, solved.z, solved.last_pass)
        if history and node.method.recover:
            row = RecoveryRecords(jnp.int32(number), interval.t0, solved.iterations, solved.actions)
            carry = carry._replace(
                records=lax.cond(
                    usable & (solved.actions > 0),
                    lambda records: append_recovery(records, row),
                    lambda records: records,
                    carry.records,
                )
            )
        solution = _solution(
            solved.z, solved.iterations, solved.actions, solved.active, solved.last_pass
        )
        return recorded(carry, solution), local

    return replay if context.replayed else advance


def _solution(
    z: jax.Array,
    iterations: jax.Array | int,
    actions: jax.Array | int,
    active: ActiveSet,
    last_pass: jax.Array,
) -> SolutionRecords:
    return SolutionRecords(
        z=z,
        iterations=jnp.asarray(iterations, jnp.int32),
        actions=jnp.asarray(actions, jnp.int32),
        active=jnp.packbits(jnp.stack(active), axis=1),
        last_pass=last_pass,
    )
