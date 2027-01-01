"""The Jacobians that `solve` nodes keep over an invocation of the subcycle around them.

`newton.chord: "subcycle"` lets the formed Jacobian of a `solve` node outlive the solve
(spec/methods.md §15.3). The innermost `subcycle` around the node has it, for one invocation: it
starts with none and gives up all of them at its end, so nothing is left of them at the end of a
macro step.
"""

from dataclasses import dataclass

import jax

from ..kernels.algebraic import KeptRows
from ..schedule import Newton, ScheduleNode, SolveNode, SubcycleNode, children
from .carry import Carry, KeptJacobian
from .context import BuildContext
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
        iteration = node.method.iteration
        return [node] if isinstance(iteration, Newton) and iteration.chord == "subcycle" else []
    return [solve for child in children(node) for solve in _keeping(child)]
