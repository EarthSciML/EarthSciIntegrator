"""The `subcycle` node, which runs its child over several substeps of its interval.

The substeps are the iterations of one device loop, so the program does not grow with their
number.
"""

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from jax import lax

from ..errors import UnsupportedError
from ..schedule import StepOptions, SubcycleNode, walk
from ..time_arithmetic import substep_bounds
from . import composite
from .carry import Carry, Interval, Local, NodeFunction, SegmentInputs, make_interval
from .context import BuildContext
from .groups import build_groups
from .kept_jacobians import KeptJacobians, hand_on
from .split_rules import observeds_of
from .substeps import SubstepRule

if TYPE_CHECKING:
    from .composite import Staged


def build_subcycle(node: SubcycleNode, context: BuildContext) -> NodeFunction:
    """Return the function of a `subcycle` node.

    The substeps are the iterations of one device loop, so the program does not grow with
    their number. Each ends where the next one starts, and the last at the end of the node's
    interval.
    """
    if node.group:
        return build_groups(context.groups[node.id])
    kept = KeptJacobians.of(node, context)
    context = kept.shared(context)
    if node.n is None and node.id not in context.subcycle_numbers:
        function = _over_interval(SubstepRule.of(node, context))
    else:
        staged = composite.Staged.of(node.child, node.after, context)
        if node.id in context.subcycle_numbers:
            function = _with_table_substeps(node, context, staged)
        else:
            assert node.n is not None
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


def _over_interval(rule: SubstepRule) -> NodeFunction:
    """Return the function of a `subcycle` node whose substeps the program chooses."""

    def advance(
        carry: Carry, local: Local, interval: Interval, inputs: SegmentInputs
    ) -> tuple[Carry, Local]:
        state = lax.while_loop(
            lambda state: rule.goes_on(state, interval),
            lambda state: rule.take(state, local, interval, inputs, True),
            rule.begin(carry, local, interval, inputs),
        )
        return rule.end(state, interval), local

    return advance
