"""The substeps that a `subcycle` node chooses, one after another or one pair after another."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from ..schedule import SubcycleNode
from . import composite
from .carry import Carry, Interval, Local, SegmentInputs, make_interval
from .context import BuildContext
from .doubling import StepDoubling
from .kept_jacobians import hand_on
from .limits import StepLimits
from .locating import Begin, Locating
from .status import ReturnCode

MOST_SUBSTEPS = 1_000_000
"""The substeps an invocation of a `subcycle` node may choose, and with groups each of them. The
specification sets no bound, and this one is that of the step attempts of a leaf
(spec/methods.md §12)."""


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


@dataclass(frozen=True, eq=False)
class SubstepRule:
    """How a `subcycle` node with limits or a tolerance goes through its interval.

    The loop over `take` ends where the interval does, at a fault, when a record does not fit,
    and after `MOST_SUBSTEPS`, which is the failure `ReturnCode.MaxIters`.
    """

    limits: StepLimits
    begin: Callable[[Carry, Local, Interval, SegmentInputs], Substeps]
    """Returns what the first substep starts from."""
    take: Callable[[Substeps, Local, Interval, SegmentInputs, jax.Array | bool], Substeps]
    """Takes a substep, or the trials up to an accepted pair of them. The last argument says
    whether it can be the first of the interval. In a batch that is one value for all lanes, so
    the work that only a first one needs is skipped where no lane has it."""

    @classmethod
    def of(cls, node: SubcycleNode, context: BuildContext) -> "SubstepRule":
        staged = composite.Staged.of(node.child, node.after, context)
        limits = StepLimits.of(node.limits, node.resolution, node.id, context)
        if node.tolerance is None:
            return _limited(staged, limits)
        return _doubled(node, StepDoubling.of(node, context, staged, limits))

    def goes_on(self, state: Substeps, interval: Interval) -> jax.Array:
        """Return whether there is another substep to take."""
        carry = state.carry
        usable = (carry.status.code == ReturnCode.Success) & ~carry.records.full
        return (state.t < interval.t1) & usable & (state.taken < MOST_SUBSTEPS)

    def end(self, state: Substeps, interval: Interval) -> Carry:
        """Return the carry after the last substep."""
        unfinished = (state.t < interval.t1) & (state.taken >= MOST_SUBSTEPS)
        return self.limits.fault(state.carry, state.t, unfinished, ReturnCode.MaxIters)


def _limited(staged: "composite.Staged", limits: StepLimits) -> SubstepRule:
    """Return the rule of a node whose limits choose its substeps."""

    def begin(carry: Carry, local: Local, interval: Interval, inputs: SegmentInputs) -> Substeps:
        return Substeps(carry, interval.t0, jnp.int32(0))

    def take(
        state: Substeps,
        local: Local,
        interval: Interval,
        inputs: SegmentInputs,
        starting: jax.Array | bool,
    ) -> Substeps:
        carry, t, taken, *_ = state
        carry, passed = staged.lead(carry, local, t, inputs)
        carry, passed, handed = staged.before_limits(carry, passed, t, inputs)
        carry, end = limits.next_end(carry, t, interval.t1, inputs, handed)
        part = make_interval(t, end, interval.macro_dt)
        carry = hand_on(staged.rest(carry, local, passed, part, inputs))
        return Substeps(carry, end, taken + 1)

    return SubstepRule(limits, begin, take)


def _doubled(node: SubcycleNode, doubling: StepDoubling) -> SubstepRule:
    """Return the rule of a node whose tolerance chooses its substeps, in pairs."""
    assert node.tolerance is not None
    staged, limits = doubling.staged, doubling.limits
    locating = Locating.of(node, doubling) if node.tolerance.locate else None
    first = node.tolerance.first_step

    def begin(carry: Carry, local: Local, interval: Interval, inputs: SegmentInputs) -> Substeps:
        proposal = jnp.float64(jnp.nan if first is None else first)
        begin = None
        if locating is not None:
            carry, begin = locating.begin(carry, local, interval.t0, inputs)
        return Substeps(carry, interval.t0, jnp.int32(0), proposal, begin)

    def take(
        state: Substeps,
        local: Local,
        interval: Interval,
        inputs: SegmentInputs,
        starting: jax.Array | bool,
    ) -> Substeps:
        carry, t, taken, proposal, begin = state
        if locating is None:
            carry, passed = staged.lead(carry, local, t, inputs)
        # Every run of a trial starts with those of the trial's start.
        carry = hand_on(carry)
        carry, least, _ = limits.smallest(carry, t, inputs, {})
        most = jnp.minimum(least, interval.t1 - t)

        def estimated(carry: Carry) -> tuple[Carry, jax.Array]:
            return lax.cond(
                jnp.isnan(proposal),
                lambda carry: doubling.first_size(carry, local, t, most, interval, inputs),
                lambda carry: (carry, jnp.asarray(proposal)),
                carry,
            )

        carry, size = lax.cond(
            starting, estimated, lambda carry: (carry, jnp.asarray(proposal)), carry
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
                carry, size, local, begin, t, most, interval, inputs, left, is_first=is_first
            )
        reached = jnp.where(made.accepted, made.end, t)
        # After a rejection they are those of the start again.
        after = hand_on(made.carry)
        return Substeps(after, reached, taken + made.trials, made.proposal, begin)

    return SubstepRule(limits, begin, take)
