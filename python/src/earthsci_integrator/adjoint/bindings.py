"""The parameters that a node sets for its operators, in the reverse sweep."""

from dataclasses import dataclass

import jax
import numpy as np

from ..program.bindings import ParameterBinding, as_index, bind_parameters
from ..program.carry import Interval, Local
from ..program.context import BuildContext
from ..schedule import MapNode, SolveNode, StepOptions


@dataclass(frozen=True, eq=False)
class ReverseBinding:
    """The parameters that `bind_dt` sets to the size of a step or of an interval.

    The sizes are the tape's, so they are constants of the sweep, and what the operators send to
    such a parameter reaches no parameter of the run (spec/adjoint.md §5.8).
    """

    bind: ParameterBinding
    bound: slice | np.ndarray
    """The positions of the parameters that are set."""

    @classmethod
    def of(cls, node: StepOptions | MapNode | SolveNode, context: BuildContext) -> "ReverseBinding":
        names = context.problem.param_names
        bound = np.array(sorted(names.index(name) for name in node.bind_dt), np.int64)
        return cls(bind_parameters(node, context), as_index(bound))

    def parameters(self, p: jax.Array, interval: Interval, step: jax.Array | None) -> jax.Array:
        """Return the parameters that the node's operators read, in a step of the size `step`."""
        return self.bind(p, Local(), interval, step)

    def of_run(self, of_parameters: jax.Array) -> jax.Array:
        """Return the cotangents of the run's parameters from those of the operators'."""
        if isinstance(self.bound, np.ndarray) and self.bound.size == 0:
            return of_parameters
        return of_parameters.at[self.bound].set(0.0)
