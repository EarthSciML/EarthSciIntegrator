"""The `subcycle` node, which runs its child over several substeps of its interval.

The substeps are the iterations of one device loop, so the program does not grow with their
number.
"""

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from ..errors import UnsupportedError
from ..schedule import StepOptions, SubcycleNode, walk
from ..time_arithmetic import substep_bounds
from . import composite
from .carry import Carry, Interval, Local, NodeFunction, SegmentInputs, make_interval
from .context import BuildContext
from .doubling import StepDoubling
from .kept_jacobians import KeptJacobians, hand_on
from .limits import StepLimits
from .locating import Begin, Locating
from .split_rules import observeds_of
from .status import ReturnCode

if TYPE_CHECKING:
    from .composite import Staged

MOST_SUBSTEPS = 1_000_000
"""The substeps an invocation of a `subcycle` node may choose. The specification sets no bound,
and this one is that of the step attempts of a leaf (spec/methods.md §12)."""


def build_subcycle(node: SubcycleNode, context: BuildContext) -> NodeFunction:
    """Return the function of a `subcycle` node.

    The substeps are the iterations of one device loop, so the program does not grow with
    their number. Each ends where the next one starts, and the last at the end of the node's
    interval.
    """
    if node.group:
        raise UnsupportedError("a subcycle with group", node.id)
    kept = KeptJacobians.of(node, context)
    if kept.solves:
        context = replace(context, kept_solves=kept.solves)
    staged = composite.Staged.of(node.child, node.after, context)
    if node.id in context.subcycle_numbers:
        function = _with_table_substeps(node, context, staged)
    elif node.tolerance is not None:
        function = _with_doubled_substeps(node, context, staged)
    elif node.n is None:
        function = _with_limited_substeps(node, context, staged)
    else:
        function = _with_equal_substeps(node.n, staged)

    def advance(
        carry: Carry, local: Local, interval: Interval, inputs: SegmentInputs
    ) -> tuple[Carry, Local]:
        after, local = function(kept.enter(carry), local, interval, inputs)
        return kept.leave(after, carry), local

    return advance


def _with_table_substeps(
    node: SubcycleNode, context: BuildContext, staged: "Staged"
) -> NodeFunction:
    """Return the function of a `subcycle` node whose substeps the host has."""
    tolerance = node.tolerance
    if tolerance is not None and tolerance.locate:
        # The run held the regimes at each trial's start, which a tape does not have.
        raise UnsupportedError("the replay of a subcycle with tolerance.locate", node.id)
    earlier = False
    for leaf in walk(node.child) if tolerance is not None and tolerance.hold else ():
        if isinstance(leaf, StepOptions) and {"leaf", "node"} & set(leaf.bind_dt.values()):
            # The run held values from the whole substep, whose sizes a tape does not have.
            raise UnsupportedError(
                "the replay of a subcycle with tolerance.hold whose leaf binds its step size",
                node.id,
            )
        if isinstance(leaf, StepOptions):
            held = {name for owner, name in context.trial_observeds if owner == leaf.id}
            if earlier and held:
                # The tape omits the whole leg that supplied this leaf's starting state.
                raise UnsupportedError(
                    "replay of tolerance.hold sampled after another leaf", node.id
                )
            periodic = {entry.operator for entry in leaf.frozen if entry.period is not None}
            if held and periodic:
                # Only unconditional readers sample at the start when a cached tendency
                # fires in the second half. Replay skips the whole leg that sampled it.
                for name in set(leaf.evaluated) - periodic:
                    held.difference_update(observeds_of(context.problem.operators[name]))
                if held:
                    raise UnsupportedError(
                        "replay of tolerance.hold read only by periodic frozen operators", node.id
                    )
            earlier = True
    table_number = len(context.table_numbers) + context.subcycle_numbers[node.id]

    def advance(
        carry: Carry, local: Local, interval: Interval, inputs: SegmentInputs
    ) -> tuple[Carry, Local]:
        table = inputs.tables[table_number]
        starts, (invocation, first) = table.t, carry.cursors[table_number]
        n = table.steps[invocation] if node.n is None else jnp.int32(node.n)

        def substep(i: jax.Array, carry: Carry) -> Carry:
            if node.tolerance is not None:
                # The two halves of a trial follow each other.
                known = tuple(each & (i % 2 == 1) for each in carry.trial.known)
                carry = carry._replace(trial=carry.trial._replace(known=known))
            row = first + i
            end = jnp.where(i == n - 1, interval.t1, starts[row + 1])
            carry, passed = staged.lead(carry, local, starts[row], inputs)
            part = make_interval(starts[row], end, interval.macro_dt)
            return hand_on(staged.rest(carry, local, passed, part, inputs))

        used = jnp.stack([jnp.int32(1), n])
        carry = carry._replace(cursors=carry.cursors.at[table_number].add(used))
        return lax.fori_loop(0, node.n or n, substep, carry), local

    return advance


def _with_equal_substeps(n: int, staged: "Staged") -> NodeFunction:
    """Return the function of a `subcycle` node of `n` substeps, which the program computes."""

    def advance(
        carry: Carry, local: Local, interval: Interval, inputs: SegmentInputs
    ) -> tuple[Carry, Local]:
        def substep(i: jax.Array, carry: Carry) -> Carry:
            start, end = substep_bounds(jnp, interval.t0, interval.t1, n, i)
            carry, passed = staged.lead(carry, local, start, inputs)
            part = make_interval(start, end, interval.macro_dt)
            return hand_on(staged.rest(carry, local, passed, part, inputs))

        return lax.fori_loop(0, n, substep, carry), local

    return advance


class Substeps(NamedTuple):
    """What the loop over substeps that the program chooses carries."""

    carry: Carry
    t: jax.Array
    """f64: the start of the next one."""
    taken: jax.Array
    """int32"""
    proposal: jax.Array | float = jnp.nan
    """f64: the size that the last pair of halves proposes for the next, NaN before the first."""
    begin: Begin | None = None
    """What the next starts from in a node that locates regime switches."""


def run_substeps(
    take: Callable[[Substeps], Substeps],
    start: Substeps,
    end: jax.Array,
    limits: StepLimits,
) -> Carry:
    """Take substeps until one reaches `end`, and return the carry after the last.

    The loop also ends at a fault, when a record does not fit, and after `MOST_SUBSTEPS`, which
    is the failure `ReturnCode.MaxIters`.
    """

    def keep_going(state: Substeps) -> jax.Array:
        carry = state.carry
        usable = (carry.status.code == ReturnCode.Success) & ~carry.records.full
        return (state.t < end) & usable & (state.taken < MOST_SUBSTEPS)

    state = lax.while_loop(keep_going, take, start)
    unfinished = (state.t < end) & (state.taken >= MOST_SUBSTEPS)
    return limits.fault(state.carry, state.t, unfinished, ReturnCode.MaxIters)


def _with_limited_substeps(
    node: SubcycleNode, context: BuildContext, staged: "Staged"
) -> NodeFunction:
    """Return the function of a `subcycle` node whose substeps its limits choose."""
    limits = StepLimits.of(node.limits, node.resolution, node.id, context)

    def advance(
        carry: Carry, local: Local, interval: Interval, inputs: SegmentInputs
    ) -> tuple[Carry, Local]:
        def substep(state: Substeps) -> Substeps:
            carry, t, taken, *_ = state
            carry, passed = staged.lead(carry, local, t, inputs)
            carry, passed, handed = staged.before_limits(carry, passed, t, inputs)
            carry, end = limits.next_end(carry, t, interval.t1, inputs, handed)
            part = make_interval(t, end, interval.macro_dt)
            carry = hand_on(staged.rest(carry, local, passed, part, inputs))
            return Substeps(carry, end, taken + 1)

        start = Substeps(carry, interval.t0, jnp.int32(0))
        return run_substeps(substep, start, interval.t1, limits), local

    return advance


def _with_doubled_substeps(
    node: SubcycleNode, context: BuildContext, staged: "Staged"
) -> NodeFunction:
    """Return the function of a `subcycle` node whose tolerance chooses its substeps, in pairs."""
    limits = StepLimits.of(node.limits, node.resolution, node.id, context)
    doubling = StepDoubling.of(node, context, staged, limits)
    assert node.tolerance is not None
    locating = Locating.of(node, doubling) if node.tolerance.locate else None
    first = node.tolerance.first_step

    def advance(
        carry: Carry, local: Local, interval: Interval, inputs: SegmentInputs
    ) -> tuple[Carry, Local]:
        def pair(state: Substeps) -> Substeps:
            carry, t, taken, proposal, begin = state
            if locating is None:
                carry, passed = staged.lead(carry, local, t, inputs)
            # Every run of a trial starts with those of the trial's start.
            carry = hand_on(carry)
            carry, least, _ = limits.smallest(carry, t, inputs, {})
            most = jnp.minimum(least, interval.t1 - t)
            carry, size = lax.cond(
                jnp.isnan(proposal),
                lambda carry: doubling.first_size(carry, local, t, most, interval, inputs),
                lambda carry: (carry, jnp.asarray(proposal)),
                carry,
            )
            is_first = taken == 0
            size = jnp.where(is_first, doubling.usable_first_size(size, t, most), size)
            left = MOST_SUBSTEPS - taken
            if locating is None:
                made = doubling.accepted_pair(
                    carry, size, local, passed, t, most, interval, inputs, left
                )
            else:
                assert begin is not None
                made, begin = locating.accepted_pair(
                    carry,
                    size,
                    local,
                    begin,
                    t,
                    most,
                    interval,
                    inputs,
                    left,
                    is_first=is_first,
                )
            reached = jnp.where(made.accepted, made.end, t)
            # After a rejection they are those of the start again.
            after = hand_on(made.carry)
            return Substeps(after, reached, taken + made.trials, made.proposal, begin)

        proposal = jnp.float64(jnp.nan if first is None else first)
        begin = None
        if locating is not None:
            carry, begin = locating.begin(carry, local, interval.t0, inputs)
        start = Substeps(carry, interval.t0, jnp.int32(0), proposal, begin)
        return run_substeps(pair, start, interval.t1, limits), local

    return advance
