"""The Jacobians that `solve` nodes keep over an invocation of the subcycle around them.

`newton.chord: "subcycle"` lets the formed Jacobian of a `solve` node outlive the solve
(spec/methods.md §15.3). The innermost `subcycle` around the node has it, for one invocation: it
starts with none and gives up all of them at its end, so nothing is left of them at the end of a
macro step.
"""

from dataclasses import dataclass, replace

import jax

from ..kernels.algebraic import KeptRows
from ..schedule import ScheduleNode, SolveNode, SubcycleNode, children
from .carry import Carry, KeptJacobian
from .context import BuildContext, keeps_jacobian
from .solve_attempts import Invocation


@dataclass(frozen=True, eq=False)
class KeptJacobians:
    """Those of the `solve` nodes below one `subcycle` node."""

    solves: dict[str, Invocation]
    """What the invocations of each node have in common, by its id."""

    @classmethod
    def of(cls, node: SubcycleNode, context: BuildContext) -> "KeptJacobians":
        """A replay has none, because its solves take their solutions from the tape."""
        solves = [] if context.replayed else _keeping(node.child)
        return cls({solve.id: Invocation.of(solve, context) for solve in solves})

    def shared(self, context: BuildContext) -> BuildContext:
        """Return the context in which the solves are built, which use the same invocations."""
        return replace(context, kept_solves=self.solves) if self.solves else context

    def enter(self, carry: Carry) -> Carry:
        """Return the carry at the start of an invocation."""
        none = {name: solve.no_jacobian() for name, solve in self.solves.items()}
        return carry._replace(
            jacobians={name: KeptJacobian(kept, kept) for name, kept in none.items()}
        )

    def leave(self, carry: Carry, before: Carry) -> Carry:
        """Return the carry at the end of an invocation that began with `before`."""
        return carry._replace(jacobians=before.jacobians)


def hand_on(carry: Carry) -> Carry:
    """Return the carry in which each solve starts with what the solves so far have formed."""
    return carry._replace(
        jacobians={
            name: KeptJacobian(kept.latest, kept.latest) for name, kept in carry.jacobians.items()
        }
    )


def given_up(carry: Carry, which: jax.Array) -> Carry:
    """Return the carry in which each solve forms its own Jacobian again, if `which` holds: the
    regime has switched, and the equations with it."""

    def own(kept: KeptRows) -> KeptRows:
        return kept._replace(has=kept.has & ~which)

    return carry._replace(
        jacobians={
            name: KeptJacobian(own(kept.start), own(kept.latest))
            for name, kept in carry.jacobians.items()
        }
    )


def _keeping(node: ScheduleNode) -> list[SolveNode]:
    """Return the solves that keep their Jacobian for the subcycle around `node`."""
    if isinstance(node, SubcycleNode):
        return []
    if isinstance(node, SolveNode):
        return [node] if keeps_jacobian(node.method) else []
    return [solve for child in children(node) for solve in _keeping(child)]
