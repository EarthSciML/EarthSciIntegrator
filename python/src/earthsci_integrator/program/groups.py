"""The `subcycle` node with `group`: a sequence of substeps for each group (spec/methods.md §18).

The groups are advanced some at a time, in the lanes of a batch. In each round of the loop every
lane takes one substep of its group, or finds one accepted pair of them, and a lane whose group
has reached the end of the interval takes the next group that has not begun. A group depends on
no other, so which lane it gets, and when, changes nothing that it computes. Neither does the
program grow with the groups, nor does it need the host between them.

What a lane takes from a group is only the group's own: its elements of the states that the node
advances, and what its leaves keep between invocations. The rest of the model state is the same
for all lanes.
"""

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from .carry import (
    Carry,
    Interval,
    LeafCarry,
    Local,
    NodeFunction,
    SegmentInputs,
    initial_carry,
    initial_cursors,
)
from .context import GroupContext
from .kept_jacobians import KeptJacobians
from .records import Records, append_lanes
from .status import ReturnCode, Status, no_fault
from .substeps import SubstepRule, Substeps

CPU_LANES, LANES = 16, 256
"""The groups advanced together on a CPU and on another device, unless `Capacities.lanes` says
otherwise. Every round costs a step of all lanes, also of those that have no group left to take. A
CPU computes the lanes one after another, so there many of them cost much where a few groups need
many more substeps than the others. An accelerator computes them at once."""


class _Lanes(NamedTuple):
    """The groups that are being advanced. Every array has a leading axis of lanes."""

    group: jax.Array
    """int32: the group that the lane has, or had last."""
    active: jax.Array
    """bool: whether the group has substeps left to take."""
    state: Substeps
    """Of the carry, `_shared` is left out. The counts are those of all groups of the lane."""


class _State(NamedTuple):
    """What the loop over rounds carries."""

    lanes: _Lanes
    begun: jax.Array
    """int32: the groups that have begun, which are the first ones."""
    failed: jax.Array
    """int32: the first group with a fault, or the number of groups."""
    status: Status
    """Its fault."""
    u: jax.Array
    """The model state with the results of the groups so far."""
    leaves: tuple[LeafCarry, ...]
    held: tuple[jax.Array, ...]
    """What the leaves of all groups keep, as `Carry` has it, but of this node only."""
    invocations: jax.Array
    """int32[leaves]: those of the groups that have ended."""
    records: Records


def build_groups(groups: GroupContext) -> NodeFunction:
    """Return the function of a `subcycle` node with `group`."""
    context, frame = groups.context, groups.frame
    root = context.config.schedule
    kept = KeptJacobians.of(root, context)  # type: ignore[arg-type]
    context = kept.shared(context)
    rule = SubstepRule.of(root, context)  # type: ignore[arg-type]
    count = frame.count
    on_cpu = (context.options.device or jax.devices()[0]).platform == "cpu"
    usual = CPU_LANES if on_cpu else LANES
    width = min(context.options.capacities.lanes or usual, count)
    first = groups.first_adaptive, groups.first_held, groups.first_solve

    def own[T](values: tuple[T, ...], start: int, size: int) -> tuple[T, ...]:
        return values[start : start + size]

    def replaced[T](values: tuple[T, ...], start: int, new: tuple[T, ...]) -> tuple[T, ...]:
        return (*values[:start], *new, *values[start + len(new) :])

    def advance(
        carry: Carry, local: Local, interval: Interval, inputs: SegmentInputs
    ) -> tuple[Carry, Local]:
        base, before = carry.u, carry.records
        shared: dict[str, Any] = {
            "p": carry.p,
            "clock": carry.clock,
            "fired": jnp.zeros(0),
            "integrals": jnp.zeros(0),
            "cursors": initial_cursors(context),
        }
        left_out: dict[str, Any] = dict.fromkeys(shared, ())
        inside = Local(not_before=local.not_before)
        warm = own(carry.warm, first[2], len(context.solves))
        empty = initial_carry(
            context, jnp.zeros(frame.layout.size, base.dtype), carry.p, 0.0, **_rows(groups, before)
        )

        def at(cell: jax.Array) -> SegmentInputs:
            return inputs._replace(kept=(*inputs.kept, base, cell))

        def stripped(state: Substeps) -> Substeps:
            return state._replace(carry=state.carry._replace(**left_out))

        def begin(
            group: jax.Array, leaves: tuple[LeafCarry, ...], held: tuple[jax.Array, ...]
        ) -> Substeps:
            """Return what the substeps of a group start from."""
            cell = frame.cell(group)
            start = empty._replace(
                u=frame.elements.take(base, cell),
                leaves=jax.tree.map(lambda x: x[group], leaves),
                held=jax.tree.map(lambda x: x[group], held),
                warm=jax.tree.map(lambda x: x[group], warm),
                **shared,
            )
            return stripped(rule.begin(kept.enter(start), inside, interval, at(cell)))

        def take(
            state: Substeps, group: jax.Array, active: jax.Array, starting: jax.Array
        ) -> Substeps:
            """Take a substep in a lane that is active, and leave another as it is."""
            whole = state._replace(carry=state.carry._replace(**shared))
            active &= rule.goes_on(whole, interval)
            # A fault ends the loops inside at once, so that no active lane waits for this one.
            status = whole.carry.status
            code = jnp.where(active, status.code, jnp.int32(ReturnCode.MaxIters))
            ready = whole._replace(carry=whole.carry._replace(status=status._replace(code=code)))
            made = rule.take(ready, inside, interval, at(frame.cell(group)), starting)
            made = made._replace(carry=rule.end(made, interval))
            return _chosen(active, stripped(made), state)

        def start(state: _State) -> tuple[_State, jax.Array]:
            """Give the lanes without a group the next ones, and return whether any got one."""
            lanes = state.lanes
            free = ~lanes.active
            next_group = state.begun + jnp.cumsum(free, dtype=jnp.int32) - 1
            fresh = free & (next_group < state.failed)
            group = jnp.where(fresh, next_group, lanes.group)

            def given(old: Substeps) -> Substeps:
                new = jax.vmap(begin, (0, None, None))(group, state.leaves, state.held)
                counts = jax.tree.map(jnp.add, new.carry.counts, old.carry.counts)
                new = new._replace(carry=new.carry._replace(counts=counts))
                return jax.vmap(_chosen)(fresh, new, old)

            starting = jnp.any(fresh)
            states = lax.cond(starting, given, lambda old: old, lanes.state)
            lanes = _Lanes(group, lanes.active | fresh, states)
            begun = state.begun + jnp.sum(fresh, dtype=jnp.int32)
            return state._replace(lanes=lanes, begun=begun), starting

        def round_of_lanes(state: _State) -> _State:
            state, starting = start(state)
            group, active, states = state.lanes
            states = jax.vmap(take, (0, 0, 0, None))(states, group, active, starting)
            made = states.carry
            # The records of a group may not fit, which ends the loop with all it has done.
            records = append_lanes(
                state.records,
                _renumbered(groups, made.records, base, group),
                group,
                first=before.fill,
                share=count,
                masks=_maps(groups).start,
                solutions=groups.first_solve,
            )
            failing = active & (made.status.code != ReturnCode.Success)
            failed = jnp.min(jnp.where(failing, group, count))
            earlier = failed < state.failed
            lane = jnp.argmin(jnp.where(failing, group, count))
            fault = jax.tree.map(lambda x: x[lane], made.status)
            goes_on = jax.vmap(
                lambda each: rule.goes_on(
                    each._replace(carry=each.carry._replace(**shared)), interval
                )
            )(states)
            ended = active & ~goes_on & ~failing

            def stored[T](all_groups: T, lanes: T) -> T:
                return jax.tree.map(lambda x, y: x.at[group].set(y), all_groups, lanes)

            positions = jax.vmap(lambda g: frame.elements.positions(frame.cell(g)))(group)
            failed = jnp.minimum(failed, state.failed)
            emptied = made._replace(records=jax.vmap(_emptied)(made.records))
            return _State(
                lanes=_Lanes(
                    group, active & goes_on & (group < failed), states._replace(carry=emptied)
                ),
                begun=state.begun,
                failed=failed,
                status=_chosen(earlier, _of_group(groups, fault, failed), state.status),
                u=state.u.at[positions].set(made.u, unique_indices=True),
                leaves=stored(state.leaves, made.leaves),
                held=stored(state.held, made.held),
                invocations=state.invocations
                + jnp.sum(jnp.where(ended[:, None], made.invocations, 0), axis=0, dtype=jnp.int32),
                records=records,
            )

        def more(state: _State) -> jax.Array:
            left = jnp.any(state.lanes.active) | (state.begun < state.failed)
            return left & ~state.records.full

        leaves = own(carry.leaves, first[0], len(context.adaptive_numbers))
        held = own(carry.held, first[1], len(context.held_numbers))
        # Nothing has begun, so what these hold is never read.
        shapes = jax.eval_shape(jax.vmap(begin, (0, None, None)), jnp.arange(width), leaves, held)
        blank = jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), shapes)
        usable = (carry.status.code == ReturnCode.Success) & ~carry.records.full
        first_state = _State(
            lanes=_Lanes(jnp.arange(width, dtype=jnp.int32), jnp.zeros(width, bool), blank),
            begun=jnp.int32(0),
            failed=jnp.where(usable, jnp.int32(count), jnp.int32(0)),
            status=no_fault(),
            u=base,
            leaves=leaves,
            held=held,
            invocations=jnp.zeros(len(context.leaf_numbers), jnp.int32),
            records=before,
        )
        last = lax.while_loop(more, round_of_lanes, first_state)
        # If a record did not fit, an earlier group may still have had a fault to come.
        faulty = usable & (last.failed < count) & ~last.records.full
        return carry._replace(
            u=last.u,
            leaves=replaced(carry.leaves, first[0], last.leaves),
            held=replaced(carry.held, first[1], last.held),
            invocations=_added(carry.invocations, groups.first_leaf, last.invocations),
            counts=_counted(groups, carry, last.lanes.state.carry),
            records=last.records,
            status=_chosen(faulty, last.status, carry.status),
        ), local

    return advance


def _chosen[T](which: jax.Array, new: T, old: T) -> T:
    return jax.tree.map(lambda x, y: x if x is y else jnp.where(which, x, y), new, old)


def _emptied(records: Records) -> Records:
    return records._replace(
        fill=jnp.zeros_like(records.fill),
        needed=jnp.zeros_like(records.needed),
        full=jnp.zeros_like(records.full),
    )


def _added(total: jax.Array, first: int, more: jax.Array) -> jax.Array:
    return total.at[first : first + more.shape[0]].add(more) if more.shape[0] else total


def _counted(groups: GroupContext, carry: Carry, lanes: Carry) -> Any:
    """Return the counts of a carry with those of all lanes."""
    total, more = carry.counts, jax.tree.map(lambda x: jnp.sum(x, axis=0), lanes.counts)

    def leaf(x: jax.Array, y: jax.Array) -> jax.Array:
        return _added(x, groups.first_leaf, y)

    def solve(x: jax.Array, y: jax.Array) -> jax.Array:
        return _added(x, groups.first_solve, y)

    return total._replace(
        accepted=leaf(total.accepted, more.accepted),
        rejected=leaf(total.rejected, more.rejected),
        work=jax.tree.map(leaf, total.work, more.work),
        solves=jax.tree.map(solve, total.solves, more.solves),
        locations=jax.tree.map(jnp.add, total.locations, more.locations),
    )


def _of_group(groups: GroupContext, status: Status, group: jax.Array) -> Status:
    """Return the fault of a group by the numbers of the whole run."""
    positions = groups.frame.elements.positions(groups.frame.cell(group))
    element = positions[jnp.clip(status.element, 0, positions.size - 1)]
    of_state = (status.element >= 0) & (status.check < 0)
    details, surfaces = status.details, groups.context.problem.own_surfaces
    if surfaces is not None and surfaces.size:
        # The code says that these are an obstacle and the two surfaces that meet there.
        met = surfaces.positions(groups.frame.cell(group))[details[1:3]]
        unsupported = status.code == ReturnCode.Unsupported
        details = jnp.where(unsupported, details.at[1:3].set(met), details)
    return status._replace(
        details=details,
        node=jnp.where(status.node >= 0, status.node + groups.first_node, status.node),
        unit=group.astype(jnp.int64),
        element=jnp.where(of_state, element, status.element),
    )


def _renumbered(groups: GroupContext, lanes: Records, base: jax.Array, group: jax.Array) -> Records:
    """Return the records of lanes by the numbers of the whole run, with states of the whole model.

    Those have the other groups' elements as they were at the start of the node's interval.
    """
    steps, recoveries, clips = lanes.steps, lanes.recoveries, lanes.clips
    wider = groups.whole.clip_bytes - clips.states.shape[-1]
    states = lanes.states
    if states.shape[1]:
        frame = groups.frame
        places = jax.vmap(lambda g: frame.elements.positions(frame.cell(g)))(group)
        states = jax.vmap(
            lambda at, rows: jax.vmap(lambda own: base.at[at].set(own, unique_indices=True))(rows)
        )(places, states)
    else:
        states = jnp.zeros((*states.shape[:2], base.size), base.dtype)
    return lanes._replace(
        steps=steps._replace(leaf=steps.leaf + groups.first_leaf),
        recoveries=recoveries._replace(solve=recoveries.solve + groups.first_solve),
        clips=clips._replace(
            leaf=clips.leaf + groups.first_leaf,
            states=jnp.pad(clips.states, ((0, 0), (0, 0), (0, wider))),
        ),
        intervals=lanes.intervals._replace(node=lanes.intervals.node + groups.first_node),
        states=states,
    )


def _rows(groups: GroupContext, records: Records) -> dict[str, Any]:
    """Return the rows of a lane's buffers, which are emptied after every round: those that a group
    has of the run's.

    So the run's are large enough for a macro step of average groups before a lane's are too small
    for a round of one.
    """
    masks, solves = _maps(groups), len(groups.context.solves)

    def share(rows: int) -> int:
        return -(-rows // groups.frame.count)

    first = groups.first_solve
    return {
        "steps": share(records.steps.t.shape[0]),
        "recoveries": share(records.recoveries.t.shape[0]),
        "clips": share(records.clips.step.shape[0]),
        "intervals": share(records.intervals.t.shape[0]),
        "states": share(records.states.shape[0]),
        "masks": tuple(share(mask.shape[0]) for mask in records.masks[masks]),
        "solutions": tuple(
            share(each.z.shape[0]) for each in records.solutions[first : first + solves]
        ),
    }


def _maps(groups: GroupContext) -> slice:
    """Return which of `Records.masks` are those of the maps in the groups."""
    names, own = list(groups.whole.decisions), len(groups.context.decisions)
    start = names.index(next(iter(groups.context.decisions))) if own else 0
    return slice(start, start + own)
