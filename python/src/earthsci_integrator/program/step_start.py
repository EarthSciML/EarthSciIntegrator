"""What a leaf evaluates once at the start of each of its steps.

These are the observeds that it holds during the step (spec/operator-interface.md §8.6) and the
tendencies of its frozen operators (spec/run-config.md §4.6). Every stage of the step reads the
same values, so they have no part in the leaf's Jacobian.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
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
    Samples,
    SamplingOperator,
    no_document_fault,
)
from ..schedule import FrozenOperator, StepOptions
from ..time_arithmetic import fires_in
from .bindings import as_index
from .carry import Carry, TrialHolds
from .context import BuildContext
from .split_rules import observeds_of

if TYPE_CHECKING:
    from .method import Equations


class Lasting(NamedTuple):
    """What a leaf holds for longer than a step."""

    tendencies: tuple[jax.Array, ...]
    """The held tendency of each frozen operator with a period, in the leaf's order. One that
    has not been evaluated yet is NaN."""
    trial: TrialHolds
    """The observeds it holds over a trial of step doubling, in the order of `StepStart.trial`."""


class StepConstants(NamedTuple):
    """What every evaluation in a step takes as it is where the step starts."""

    given: dict[str, dict[str, jax.Array]]
    """The observeds that each of the leaf's operators holds, by its name. Those that hold none
    are left out."""
    added: jax.Array | None
    """The sum of the frozen tendencies, for a leaf with any."""


def held_observeds(node: StepOptions, context: BuildContext) -> dict[str, tuple[str, ...]]:
    """Return the observeds that a leaf holds for each of its operators that has any.

    They are those that the operator names itself, those of the leaf's `freeze`, and those of
    `tolerance.hold` of a `subcycle` node around it.
    """
    found = {}
    for name in node.evaluated:
        operator = context.problem.operators[name]
        own = getattr(operator, "held", ())
        names = [
            each
            for each in observeds_of(operator)
            if each in own or each in node.freeze or (node.id, each) in context.trial_observeds
        ]
        if names:
            found[name] = tuple(names)
    if unknown := set(node.freeze) - {name for names in found.values() for name in names}:
        raise ConfigError(
            f"schedule node {node.id!r}: freeze names {sorted(unknown)}, which none of its "
            "operators reads as an observed"
        )
    return found


def unset_constants(node: StepOptions, context: BuildContext) -> StepConstants:
    """Return zeros like the constants of a leaf's steps."""
    held = held_observeds(node, context)
    return StepConstants(
        given={
            name: {
                each: jnp.zeros(shape.shape, shape.dtype)
                for each, shape in context.sample_shapes(name, held[name]).items()
            }
            for name in node.operators
            if name in held
        },
        added=jnp.zeros(context.positions(node).size, context.problem.u0.dtype)
        if node.frozen
        else None,
    )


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
    trial: Mapping[str, int]
    """The entries of `Carry.trial` for the observeds held over a trial, by name."""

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
            {
                name: number
                for number, (leaf, name) in enumerate(context.trial_observeds)
                if leaf == node.id
            },
        )

    def lasting(self, carry: Carry) -> Lasting:
        """Return the leaf's own entries of `Carry.held` and `Carry.trial`."""
        values, known = carry.trial
        return Lasting(
            tuple(carry.held[number] for number in self.numbers),
            TrialHolds(
                tuple(values[number] for number in self.trial.values()),
                tuple(known[number] for number in self.trial.values()),
            ),
        )

    def stored(self, carry: Carry, own: Lasting) -> Carry:
        """Return the carry with the leaf's own entries replaced."""
        trial = self.trial.values()
        return carry._replace(
            held=_replaced(carry.held, self.numbers, own.tendencies),
            trial=TrialHolds(
                _replaced(carry.trial.values, trial, own.trial.values),
                _replaced(carry.trial.known, trial, own.trial.known),
            ),
        )

    def equations(
        self,
        equations: "Equations",
        u: jax.Array,
        t: jax.Array,
        h: jax.Array,
        last: Lasting,
        *,
        extent: jax.Array | None = None,
        needed: jax.Array | None = None,
    ) -> tuple["Equations", Lasting, DocumentFault]:
        """Return the leaf's equations in a step of size `h` from the state `u` at `t`.

        With them comes what to hold after the step if it is accepted, which starts as
        `last`, and the first failed document check. A frozen operator with a period is
        evaluated if it fires within `extent` from `t`, by default the step.
        """
        fault = no_document_fault()
        if not self.held and not self.frozen:
            return equations, last, fault
        model, p, forcing = equations.place(u), equations.parameters(h), equations.forcing.at_start
        end = t + (h if extent is None else extent)

        given: dict[str, dict[str, jax.Array]] = {}
        holds = last.trial

        def ready(
            operator: Operator, holds: TrialHolds, fault: DocumentFault, *, frozen: bool = False
        ) -> tuple[Operator, TrialHolds, DocumentFault]:
            """Sample held observeds. Bind frozen operators here and active ones in holding()."""
            if operator.name not in self.held:
                return operator, holds, fault
            trial, known = list(holds.values), list(holds.known)
            sampling = cast(SamplingOperator, operator)

            def sample(*names: str) -> Samples:
                return call_operator(sampling.sample, names, model, p, t, forcing)

            values: dict[str, jax.Array] = {}
            names = self.held[operator.name]
            if of_step := [name for name in names if name not in self.trial]:
                made = sample(*of_step)
                values |= made.values
                fault = first_failed(fault, made.fault)
            for name in names:
                if name not in self.trial:
                    continue
                place = list(self.trial).index(name)

                def fresh(name: str = name) -> tuple[jax.Array, DocumentFault]:
                    made = sample(name)
                    return made.values[name], made.fault

                values[name], failed = lax.cond(
                    known[place], lambda place=place: (trial[place], no_document_fault()), fresh
                )
                trial[place], known[place] = values[name], jnp.bool_(True)
                fault = first_failed(fault, failed)
            if frozen:
                operator = sampling.given(values)
            else:
                given[operator.name] = values
            return operator, TrialHolds(tuple(trial), tuple(known)), fault

        for op in equations.operators:
            _, holds, fault = ready(op, holds, fault)
        if not self.frozen:
            constants = StepConstants(given, None)
            return equations.holding(constants), last._replace(trial=holds), fault

        def tendencies(
            holds: TrialHolds, fault: DocumentFault
        ) -> tuple[jax.Array, Lasting, DocumentFault]:
            added = jnp.zeros_like(u)
            kept = iter(last.tendencies)
            now: list[jax.Array] = []
            for entry, operator, part in self.frozen:

                def evaluated(
                    holds: TrialHolds, fault: DocumentFault, operator: Operator = operator
                ) -> tuple[jax.Array, TrialHolds, DocumentFault]:
                    bound, holds, fault = ready(operator, holds, fault, frozen=True)
                    made = call_operator(bound.rhs, model, p, t, forcing)
                    return made.value, holds, first_failed(fault, made.fault)

                if entry.period is None:
                    value, holds, fault = evaluated(holds, fault)
                else:
                    before = next(kept)
                    fires = jnp.any(jnp.isnan(before)) | fires_in(
                        jnp, entry.period, entry.phase, t, end
                    )
                    value, holds, fault = lax.cond(
                        fires, evaluated, lambda h, f, before=before: (before, h, f), holds, fault
                    )
                    now.append(value)
                added = added.at[part].add(value)
            return added, Lasting(tuple(now), holds), fault

        if needed is None:
            added, lasting, fault = tendencies(holds, fault)
        else:
            added, lasting, fault = lax.cond(
                needed, tendencies, lambda h, f: (jnp.zeros_like(u), last, f), holds, fault
            )
        return equations.holding(StepConstants(given, added)), lasting, fault


def _replaced(
    entries: tuple[jax.Array, ...], numbers: Iterable[int], own: Iterable[jax.Array]
) -> tuple[jax.Array, ...]:
    changed = dict(zip(numbers, own, strict=True))
    return tuple(changed.get(number, entry) for number, entry in enumerate(entries))
