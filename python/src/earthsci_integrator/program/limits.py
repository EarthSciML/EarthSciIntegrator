"""Intervals that step limits choose: macro steps and the substeps of a `subcycle` node.

The rule is that of spec/run-config.md §5: the smallest limit, floored to the resolution, or
the distance to the next stop if that is less.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import jax
import jax.numpy as jnp

from ..errors import ConfigError
from ..numerics import call_operator
from ..operators.interface import DocumentFault, ReadingLimit
from ..schedule import MaximumLimit, StepLimit
from ..time_arithmetic import stop_rule
from .carry import Carry, SegmentInputs
from .context import BuildContext
from .records import IntervalRecords, append_interval
from .status import ReturnCode, first_document_fault, first_fault

if TYPE_CHECKING:
    from .composite import HandedToLimits

MACRO_STEP = -1
"""The number of the macro step in `IntervalRecords.node`, which has no node of its own."""


@dataclass(frozen=True)
class ChosenBy:
    """What gives an interval its size, by the numbers of `IntervalRecords.reason`."""

    limits: tuple[StepLimit, ...]
    otherwise: str
    """What it is when no limit is: the last number."""

    @property
    def names(self) -> tuple[str, ...]:
        return (*(limit.source for limit in self.limits), self.otherwise)


@dataclass(frozen=True, eq=False)
class StepLimits:
    """The limits of a macro step, or of the substeps of one node."""

    limits: tuple[StepLimit, ...]
    resolution: float | None
    number: int
    """`IntervalRecords.node`."""
    node: int
    """`Status.node`."""
    context: BuildContext

    @classmethod
    def of(
        cls,
        limits: tuple[StepLimit, ...],
        resolution: float | None,
        node: str,
        context: BuildContext,
        *,
        of_macro_step: bool = False,
    ) -> "StepLimits":
        """Return the limits of a `subcycle` node, or of the macro step with the root as `node`."""
        for limit in limits:
            if not isinstance(limit, MaximumLimit) and limit.source not in context.problem.limits:
                raise ConfigError(f"the problem has no step limit {limit.source!r}")
        number = context.node_numbers[node]
        record = MACRO_STEP if of_macro_step else number
        return cls(limits, resolution, record, number, context)

    def fault(
        self,
        carry: Carry,
        t: jax.Array,
        tripped: jax.Array,
        code: ReturnCode,
        details: jax.Array | None = None,
    ) -> Carry:
        """Return `carry` with a fault recorded, if `tripped` and it has none yet."""
        where = self._where(carry, t)
        return carry._replace(
            status=first_fault(carry.status, tripped, code=code, details=details, **where)
        )

    def checked(self, carry: Carry, t: jax.Array, fault: DocumentFault) -> Carry:
        """Return `carry` with a failed check of a document that was evaluated at `t`."""
        return carry._replace(
            status=first_document_fault(carry.status, fault, **self._where(carry, t))
        )

    def _where(self, carry: Carry, t: jax.Array) -> dict[str, Any]:
        return {
            "node": self.node,
            "macro_index": carry.clock.macro_index,
            "macro_t": carry.clock.t,
            "node_t": t,
        }

    def smallest(
        self, carry: Carry, t: jax.Array, inputs: SegmentInputs, handed: "HandedToLimits"
    ) -> tuple[Carry, jax.Array, jax.Array]:
        """Return the smallest limit at the state of `carry`, and which one it is.

        The carry has a fault if a limit is not a positive number.
        """
        least, reason = jnp.float64(jnp.inf), jnp.int32(len(self.limits))
        for k, limit in enumerate(self.limits):
            if isinstance(limit, MaximumLimit):
                value = jnp.float64(limit.seconds)
            else:
                own = self.context.problem.limits[limit.source]
                if limit.source in handed:
                    own = cast(ReadingLimit, own).given(handed[limit.source])
                made = call_operator(own.value, carry.u, carry.p, t, inputs.buffers)
                value = jnp.reshape(made.value, ()).astype(jnp.float64)
                carry = self.checked(carry, t, made.fault)
            carry = self.fault(carry, t, jnp.isnan(value), ReturnCode.DtNaN)
            carry = self.fault(carry, t, value <= 0.0, ReturnCode.DtLessThanMin)
            smaller = value < least
            least = jnp.where(smaller, value, least)
            reason = jnp.where(smaller, jnp.int32(k), reason)
        if self.resolution is not None:
            floored = self.resolution * jnp.floor(least / self.resolution)
            least = jnp.where(jnp.isfinite(least), jnp.maximum(self.resolution, floored), least)
        return carry, least, reason

    def next_end(
        self,
        carry: Carry,
        t: jax.Array,
        stop: jax.Array,
        inputs: SegmentInputs,
        handed: "HandedToLimits",
    ) -> tuple[Carry, jax.Array]:
        """Return the end of the interval from `t`, at most `stop`.

        A run that keeps its history records the interval.
        """
        carry, least, reason = self.smallest(carry, t, inputs, handed)
        limited = least <= stop - t
        _, lands = stop_rule(jnp, t, jnp.where(limited, least, stop - t), stop)
        carry = self.fault(carry, t, ~lands & (t + least <= t), ReturnCode.DtLessThanMin)
        end = jnp.where(lands, stop, t + least)
        if not self.context.options.history:
            return carry, end
        row = IntervalRecords(
            node=jnp.int32(self.number),
            t=t,
            end=end,
            reason=jnp.where(limited, reason, jnp.int32(len(self.limits))),
            last=lands | (self.number == MACRO_STEP),
        )
        return carry._replace(records=append_interval(carry.records, row)), end
