"""The right-hand-side calls that the steps of a leaf at a fixed step count."""

from dataclasses import dataclass

from ..schedule import StepOptions
from ..tableau import tableau
from .context import BuildContext
from .step_start import changes_every_step

_FAMILIES = ("explicit_rk", "rosenbrock")
"""The families of methods whose work at fixed steps follows from the steps alone. The program
counts that of the others, whose Newton iterations depend on the state."""


@dataclass(frozen=True)
class FixedStepCalls:
    """What a host runtime reports for a method of the families above (spec/methods.md §3.3).

    A first stage that may reuse the last evaluation of the step before is not counted,
    although the program evaluates it again.
    """

    each: int
    """The calls of a step that reuses nothing."""
    reuses: bool
    """Whether a step can reuse the last evaluation of the step before in its invocation."""
    same_size: bool
    """Whether it can do so only after a step of its own size."""

    @classmethod
    def of(cls, node: StepOptions, context: BuildContext) -> "FixedStepCalls | None":
        """Return the calls of a leaf, or `None` if its steps alone do not give them."""
        tab = tableau(node.alg)
        if node.is_adaptive or tab.family not in _FAMILIES:
            return None
        each = tab.stages - sum(tab.repeated_stages)
        if tab.first_same_as_last and (tab.A is None or tab.A[-1] != tab.b):
            # The end of the step is no stage, so its evaluation is one more. A leaf that
            # never takes a second step does without it.
            each += node is context.config.schedule or not node.takes_one_step
        return cls(
            each=each,
            reuses=tab.first_same_as_last and not changes_every_step(node, context),
            same_size="leaf" in node.bind_dt.values(),
        )


def counted_by_host(node: StepOptions, context: BuildContext) -> bool:
    """Whether the host counts the work of a leaf, from its step table.

    The program counts that of a leaf that clips its states, because a clipped state cannot be
    where the step before evaluated the right-hand side.
    """
    return (
        node.id in context.table_numbers
        and not node.domain.clips
        and FixedStepCalls.of(node, context) is not None
    )
