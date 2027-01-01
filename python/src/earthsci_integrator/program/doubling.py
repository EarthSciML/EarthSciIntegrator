"""Pairs of substeps whose error step doubling estimates (spec/methods.md §18.3).

A trial advances the child of a `subcycle` node over an interval in one substep and, from the
same start, in two halves. The difference is the error of the interval. Of an accepted trial the
two halves remain, and of a rejected one nothing but the work it took.
"""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..errors import ConfigError, UnsupportedError
from ..kernels.controllers import first_step
from ..kernels.explicit import first_failed
from ..kernels.linearized import no_work
from ..kernels.norms import Tolerances, error_norm
from ..operators.interface import Evaluation, no_document_fault
from ..schedule import (
    CoupledNode,
    LeafNode,
    ScheduleNode,
    SequenceNode,
    SubcycleNode,
    names_a_value,
    walk,
)
from ..tableau import tableau
from ..time_arithmetic import midpoint, stop_rule
from .carry import Carry, Interval, Local, SegmentInputs, make_interval
from .context import BuildContext
from .leaf import LeafSystem, tolerances_of
from .limits import StepLimits
from .records import IntervalRecords, Records, append_interval
from .status import ReturnCode, Status, first_document_fault, no_fault

if TYPE_CHECKING:
    from .composite import Passed, Staged

_SAFETY = 0.9
_LEAST_DIVISOR, _LARGEST_DIVISOR = 1 / 10, 1 / 0.2
"""The bounds of what the size of a trial is divided by for the next one."""

_REJECTED_BY_NAN = 0.2
"""What the size of a trial is multiplied by if its error is not a finite number."""


class Pair(NamedTuple):
    """The search for the next pair of substeps, and its result."""

    carry: Carry
    """That after the accepted trial, or else that before any."""
    end: jax.Array
    """f64: the end of the last trial."""
    proposal: jax.Array
    """f64: the size for the next one."""
    trials: jax.Array
    """int32"""
    accepted: jax.Array
    """bool: whether the last trial was."""
    failure: Status
    """The fault that ended the last trial, if a leaf could not take its step."""


@dataclass(frozen=True, eq=False)
class StepDoubling:
    """The trials of one `subcycle` node."""

    staged: "Staged"
    limits: StepLimits
    context: BuildContext
    leaves: tuple[LeafSystem, ...]
    """The leaves of its child."""
    positions: np.ndarray
    """The canonical positions of the states that they advance."""
    tolerances: Tolerances
    order: int
    """That of the error of a substep, less one."""
    fixed: tuple[int, ...]
    """The node numbers of the leaves that cannot shorten their own steps."""

    @classmethod
    def of(
        cls, node: SubcycleNode, context: BuildContext, staged: "Staged", limits: StepLimits
    ) -> "StepDoubling":
        """Return the trials of a node. Raises `ConfigError` for one that the specification
        does not allow, and `UnsupportedError` for one that is not implemented."""
        assert node.tolerance is not None
        parts = _after_the_first(node)
        leaves = [each for part in parts for each in walk(part) if isinstance(each, LeafNode)]
        _check(node, leaves, context)
        positions = np.unique(np.concatenate([context.positions(leaf) for leaf in leaves]))
        return cls(
            staged=staged,
            limits=limits,
            context=context,
            leaves=tuple(LeafSystem.of(leaf, context) for leaf in leaves),
            positions=positions,
            tolerances=tolerances_of(node.tolerance, positions, context),
            order=_order(parts, node.tolerance.hold),
            fixed=tuple(context.node_numbers[leaf.id] for leaf in leaves if not leaf.is_adaptive),
        )

    def first_size(
        self,
        carry: Carry,
        local: Local,
        t: jax.Array,
        most: jax.Array,
        interval: Interval,
        inputs: SegmentInputs,
    ) -> tuple[Carry, jax.Array]:
        """Return the size of the first trial from `t`, at most `most`, with the work of finding
        it in the carry.

        It is that of the first step of a method that advances the sum of all leaves, each with
        what it holds at the start of a step of size `most`.
        """
        whole = Interval(t, t + most, most, interval.macro_dt)
        fault = no_document_fault()
        fresh = carry._replace(trial=carry.trial.forgotten())
        ready = []
        for leaf in self.leaves:
            equations = leaf.equations(carry, local, whole, inputs)
            equations, _, failed = leaf.start.equations(
                equations, carry.u[equations.states], t, most, leaf.start.lasting(fresh)
            )
            fault = first_failed(fault, failed)
            ready.append(equations)

        def rate(u: jax.Array, t: jax.Array) -> Evaluation:
            """Return the sum of the leaves' rates, zero for a state without an error."""
            model = carry.u.at[self.positions].set(u)
            total, fault = jnp.zeros_like(model), no_document_fault()
            for equations in ready:
                made = replace(equations, model=model).rhs(most)(model[equations.states], t)
                total = total.at[equations.states].add(made.value)
                fault = first_failed(fault, made.fault)
            return Evaluation(jnp.where(self.tolerances.counted, total[self.positions], 0.0), fault)

        found = first_step(
            rate,
            carry.u[self.positions],
            t,
            self.order,
            self.tolerances,
            jnp.float64(0.0),
            most,
            1e-6 * most,
        )
        counts = carry.counts
        for leaf in self.leaves:
            number = self.context.leaf_numbers[leaf.node]
            counts = counts.with_work(number, no_work()._replace(rhs=found.rhs))
        status = first_document_fault(
            carry.status,
            first_failed(fault, found.fault),
            node=self.limits.node,
            macro_index=carry.clock.macro_index,
            macro_t=carry.clock.t,
            node_t=t,
        )
        return carry._replace(counts=counts, status=status), found.h

    def usable_first_size(self, size: jax.Array, t: jax.Array, most: jax.Array) -> jax.Array:
        """Return the size for the first trial from `t`: `most` in place of one that cannot be
        halved."""
        end = t + jnp.minimum(size, most)
        middle = midpoint(jnp, t, end)
        return jnp.where(jnp.isfinite(size) & (t < middle) & (middle < end), size, most)

    def accepted_pair(
        self,
        carry: Carry,
        proposal: jax.Array,
        local: Local,
        passed: "Passed",
        t: jax.Array,
        most: jax.Array,
        interval: Interval,
        inputs: SegmentInputs,
        most_trials: jax.Array,
    ) -> Pair:
        """Make trials from `t` until one is accepted, and return it.

        `carry` and `passed` are those after the leading children. The search also ends at a
        fault, when a record does not fit, and after `most_trials`.
        """

        def keep_going(pair: Pair) -> jax.Array:
            usable = (pair.carry.status.code == ReturnCode.Success) & ~pair.carry.records.full
            return ~pair.accepted & usable & (pair.trials < most_trials)

        def attempt(pair: Pair) -> Pair:
            again = pair.trials > 0
            h = jnp.minimum(pair.proposal, most)
            _, lands = stop_rule(jnp, t, h, interval.t1)
            # The landing tolerance could take a shorter trial back to the end of the last.
            end = jnp.where(lands & ~again, interval.t1, t + h)
            middle = midpoint(jnp, t, end)
            stuck = ~((t < middle) & (middle < end)) | (again & (end >= pair.end))
            before = self.stopped(pair.carry, t, stuck, pair.failure)
            after, error = self._trial(
                before, local, passed, (t, middle, end), interval.macro_dt, inputs
            )
            after, failure = self.without_unstable_step(after, before)
            error = jnp.where(failure.code == ReturnCode.Success, error, jnp.nan)
            accepted = error <= 1.0
            last = end >= interval.t1
            records = lax.cond(
                accepted,
                lambda records: self.recorded(records, (t, middle, end), last),
                lambda records: records,
                after.records,
            )
            return Pair(
                restored(after._replace(records=records), before, ~accepted),
                end,
                self.next_size(end - t, error),
                pair.trials + 1,
                accepted,
                failure,
            )

        start = Pair(carry, t, proposal, jnp.int32(0), jnp.bool_(False), no_fault())
        return lax.while_loop(keep_going, attempt, start)

    def without_unstable_step(self, carry: Carry, before: Carry) -> tuple[Carry, Status]:
        """Return the carry after a trial from `before` without the fault of a leaf whose step gave a state
        that is not finite, and that fault.

        The leaf cannot shorten its step, but a shorter trial does.
        """
        status = carry.status
        unstable = before.status.code == ReturnCode.Success
        unstable &= status.code == ReturnCode.Unstable
        unstable &= jnp.any(status.node == jnp.array(self.fixed, jnp.int32))

        def where(which: jax.Array) -> Status:
            return jax.tree.map(lambda x, y: jnp.where(which, x, y), status, no_fault())

        return carry._replace(status=where(~unstable)), where(unstable)

    def stopped(self, carry: Carry, t: jax.Array, stuck: jax.Array, failure: Status) -> Carry:
        """Return the carry with a fault if the search is `stuck` because no shorter trial can
        be made: the `failure` of the last trial, if it had one."""
        shown = stuck & (carry.status.code == ReturnCode.Success)
        status = jax.tree.map(lambda x, y: jnp.where(shown, x, y), failure, carry.status)
        return self.limits.fault(carry._replace(status=status), t, stuck, ReturnCode.DtLessThanMin)

    def next_size(self, size: jax.Array, error: jax.Array) -> jax.Array:
        """Return the size to try after a trial of a `size` with an `error`."""
        divisor = jnp.clip(
            error ** (1 / (self.order + 1)) / _SAFETY, _LEAST_DIVISOR, _LARGEST_DIVISOR
        )
        return jnp.where(jnp.isfinite(error), size / divisor, size * _REJECTED_BY_NAN)

    def _trial(
        self,
        start: Carry,
        local: Local,
        passed: "Passed",
        times: tuple[jax.Array, jax.Array, jax.Array],
        macro_dt: jax.Array,
        inputs: SegmentInputs,
    ) -> tuple[Carry, jax.Array]:
        """Return the carry after the two halves of a trial, and the trial's error.

        The child is traced once, for the whole interval and for each half.
        """
        t, middle, end = times

        def leg(
            carry: Carry, which: tuple[jax.Array, jax.Array, jax.Array]
        ) -> tuple[Carry, jax.Array]:
            number, begin, end = which
            carry = restored(carry, start, number == 1)
            carry, own = lax.cond(
                number == 2,
                lambda carry: self.staged.lead(carry, local, begin, inputs),
                lambda carry: (carry, passed),
                carry,
            )
            part = make_interval(begin, end, macro_dt)
            carry = self.staged.rest(carry, local, own, part, inputs)
            return carry, carry.u[self.positions]

        legs = jnp.arange(3), jnp.stack([t, t, middle]), jnp.stack([end, middle, end])
        fresh = start._replace(trial=start.trial.forgotten())
        after, ends = lax.scan(leg, fresh, legs)
        whole, _, halves = ends
        error = error_norm(halves - whole, start.u[self.positions], halves, self.tolerances)
        return after, error

    def recorded(
        self, records: Records, times: tuple[jax.Array, jax.Array, jax.Array], last: jax.Array
    ) -> Records:
        """Return the records with the two halves of an accepted trial, if the run keeps its
        history."""
        if not self.context.options.history:
            return records
        t, middle, end = times
        for begin, stop, ends in ((t, middle, jnp.bool_(False)), (middle, end, last)):
            row = IntervalRecords(
                node=jnp.int32(self.limits.number),
                t=begin,
                end=stop,
                reason=jnp.int32(len(self.limits.limits)),
                last=ends,
            )
            records = append_interval(records, row)
        return records


def restored(carry: Carry, start: Carry, which: jax.Array) -> Carry:
    """Return `carry` with all that a trial changes as it is in `start`, if `which` holds.

    The work done remains, and so do the values that leaves hold over the trial, the first fault
    and the count of records that did not fit.
    """

    def back[T](new: T, old: T) -> T:
        return jax.tree.map(lambda x, y: jnp.where(which, y, x), new, old)

    names = ("u", "p", "leaves", "held", "warm", "integrals", "cursors", "invocations", "jacobians")
    records, full = carry.records, carry.records.full
    counts = carry.counts
    return carry._replace(
        **{name: back(getattr(carry, name), getattr(start, name)) for name in names},
        counts=counts._replace(
            accepted=back(counts.accepted, start.counts.accepted),
            rejected=back(counts.rejected, start.counts.rejected),
        ),
        records=records._replace(
            fill=back(records.fill, start.records.fill),
            needed=jnp.where(full, records.needed, back(records.needed, start.records.needed)),
        ),
    )


def _after_the_first(node: SubcycleNode) -> tuple[ScheduleNode, ...]:
    """Return what a substep runs after the children that lead it."""
    if not isinstance(node.child, SequenceNode):
        return (node.child,)
    if node.after is None:
        return node.child.children
    ids = [child.id for child in node.child.children]
    return node.child.children[ids.index(node.after) + 1 :]


def _order(parts: tuple[ScheduleNode, ...], hold: tuple[str, ...]) -> int:
    """Return the order at which a substep converges: 1 unless a leaf alone follows the leading
    children, and holds nothing over a step that is not held over the whole trial."""
    match parts:
        case (LeafNode() as leaf,) if not leaf.frozen and not set(leaf.freeze) - set(hold):
            return tableau(leaf.alg).order
        case _:
            return 1


def _check(node: SubcycleNode, leaves: list[LeafNode], context: BuildContext) -> None:
    """Raise the error of a node whose trials cannot be made."""
    tolerance = node.tolerance
    assert tolerance is not None
    for construct, present in {
        "a subcycle with tolerance.reuse_jacobian 'trial'": tolerance.reuse_jacobian == "trial",
        "an abstol that names a model value": names_a_value(tolerance.abstol),
        "uses_increment of a leaf in a subcycle with tolerance": any(
            leaf.uses_increment for leaf in leaves
        ),
    }.items():
        if present:
            raise UnsupportedError(construct, node.id)
    for child in walk(node.child):
        if isinstance(child, CoupledNode):
            raise ConfigError(
                f"schedule node {child.id!r}: subcycle_group_invalid: the child of a subcycle with "
                "tolerance holds no coupled node"
            )
    if not leaves:
        raise ConfigError(f"schedule node {node.id!r}: a tolerance needs a leaf in the child")
    for leaf in leaves if tolerance.reuse_jacobian else ():
        if tableau(leaf.alg).family == "rosenbrock" and leaf.alg != "ROS2":
            raise ConfigError(
                f"schedule node {node.id!r}: reuse_jacobian needs ROS2, and leaf {leaf.id!r} "
                f"uses {leaf.alg}"
            )
    if tolerance.reuse_jacobian and any(leaf.alg == "ROS2" for leaf in leaves):
        raise UnsupportedError("a subcycle with tolerance.reuse_jacobian", node.id)
    read = {name for leaf, name in context.trial_observeds if leaf in {x.id for x in leaves}}
    if unread := sorted(set(tolerance.hold) - read):
        raise ConfigError(
            f"schedule node {node.id!r}: tolerance.hold names {unread}, which no leaf of its "
            "child reads as an observed"
        )
