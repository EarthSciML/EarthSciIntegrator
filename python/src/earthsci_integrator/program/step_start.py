"""What a leaf evaluates once at the start of each of its steps.

These are the observeds that it holds during the step (spec/operator-interface.md §8.6) and the
tendencies of its frozen operators (spec/run-config.md §4.6). Every stage of the step reads the
same values, so they have no part in the leaf's Jacobian.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..errors import ConfigError
from ..kernels.explicit import first_failed
from ..numerics import call_operator
from ..operators.interface import (
    DocumentFault,
    Operator,
    SamplingOperator,
    no_document_fault,
)
from ..schedule import FrozenOperator, StepOptions
from ..time_arithmetic import fires_in
from .bindings import as_index
from .context import BuildContext
from .split_rules import observeds_of

if TYPE_CHECKING:
    from .method import Equations

type Tendencies = tuple[jax.Array, ...]
"""The held tendency of each frozen operator with a period, in the leaf's order. One that has
not been evaluated yet is NaN."""


def held_observeds(node: StepOptions, context: BuildContext) -> dict[str, tuple[str, ...]]:
    """Return the observeds that a leaf holds for each of its operators that has any.

    They are those that the operator names itself, and those of the leaf's `freeze`.
    """
    found = {}
    for name in node.evaluated:
        operator = context.problem.operators[name]
        own = getattr(operator, "held", ())
        names = [each for each in observeds_of(operator) if each in own or each in node.freeze]
        if names:
            found[name] = tuple(names)
    if unknown := set(node.freeze) - {name for names in found.values() for name in names}:
        raise ConfigError(
            f"schedule node {node.id!r}: freeze names {sorted(unknown)}, which none of its "
            "operators reads as an observed"
        )
    return found


def changes_every_step(node: StepOptions, context: BuildContext) -> bool:
    """Whether a leaf's right-hand side is another function in each step.

    The last evaluation of a step is then not the first of the next.
    """
    return bool(node.frozen) or bool(held_observeds(node, context))


class _Frozen(NamedTuple):
    """A frozen operator of a leaf."""

    entry: FrozenOperator
    operator: Operator
    part: slice | np.ndarray
    """The places among the leaf's states that it writes."""


@dataclass(frozen=True, eq=False)
class StepStart:
    """What a leaf holds, and how it evaluates it."""

    held: Mapping[str, tuple[str, ...]]
    frozen: tuple[_Frozen, ...]
    numbers: tuple[int, ...]
    """The entries of `Carry.held` for the frozen operators with a period."""

    @classmethod
    def of(cls, node: StepOptions, context: BuildContext, positions: np.ndarray) -> "StepStart":
        operators = context.problem.operators
        return cls(
            held_observeds(node, context),
            tuple(
                _Frozen(
                    entry,
                    operators[entry.operator],
                    as_index(np.searchsorted(positions, operators[entry.operator].writes)),
                )
                for entry in node.frozen
            ),
            tuple(
                context.held_numbers[node.id, entry.operator]
                for entry in node.frozen
                if entry.period is not None
            ),
        )

    def tendencies(self, held: Tendencies) -> Tendencies:
        """Return the leaf's own entries of `Carry.held`."""
        return tuple(held[number] for number in self.numbers)

    def stored(self, held: Tendencies, own: Tendencies) -> Tendencies:
        """Return `Carry.held` with the leaf's own entries replaced."""
        values = list(held)
        for number, value in zip(self.numbers, own, strict=True):
            values[number] = value
        return tuple(values)

    def equations(
        self,
        equations: "Equations",
        u: jax.Array,
        t: jax.Array,
        h: jax.Array,
        last: Tendencies,
        *,
        extent: jax.Array | None = None,
    ) -> tuple["Equations", Tendencies, DocumentFault]:
        """Return the leaf's equations in a step of size `h` from the state `u` at `t`.

        With them come the tendencies to hold after the step if it is accepted, which start as
        `last`, and the first failed document check. A frozen operator with a period is
        evaluated if it fires within `extent` from `t`, by default the step.
        """
        fault = no_document_fault()
        if not self.held and not self.frozen:
            return equations, last, fault
        model, p, forcing = equations.place(u), equations.parameters(h), equations.forcing
        end = t + (h if extent is None else extent)

        given: dict[str, Mapping[str, jax.Array]] = {}

        def ready(operator: Operator) -> Operator:
            """Return the operator with the observeds that the leaf holds for it."""
            nonlocal fault
            if operator.name not in self.held:
                return operator
            sampling = cast(SamplingOperator, operator)
            made = call_operator(sampling.sample, self.held[operator.name], model, p, t, forcing)
            fault = first_failed(fault, made.fault)
            given[operator.name] = made.values
            return sampling.given(made.values)

        operators = tuple(map(ready, equations.operators))
        if not self.frozen:
            return replace(equations, operators=operators, given=given), last, fault

        added = jnp.zeros_like(u)
        kept = iter(last)
        now: list[jax.Array] = []
        for entry, operator, part in self.frozen:
            operator = ready(operator)

            def evaluated(operator: Operator = operator) -> tuple[jax.Array, DocumentFault]:
                made = call_operator(operator.rhs, model, p, t, forcing)
                return made.value, made.fault

            if entry.period is None:
                value, failed = evaluated()
            else:
                before = next(kept)
                fires = jnp.any(jnp.isnan(before)) | fires_in(
                    jnp, entry.period, entry.phase, t, end
                )
                value, failed = lax.cond(
                    fires, evaluated, lambda before=before: (before, no_document_fault())
                )
                now.append(value)
            added = added.at[part].add(value)
            fault = first_failed(fault, failed)
        return (
            replace(equations, operators=operators, given=given, added=added),
            tuple(now),
            fault,
        )
