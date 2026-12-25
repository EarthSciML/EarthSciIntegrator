"""What the leaf and map nodes share: their states' positions and their parameters."""

from collections.abc import Callable, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from ..errors import UnsupportedError
from ..schedule import MapNode, SolveNode, StepOptions
from .carry import Interval, Local
from .context import BuildContext

type ParameterBinding = Callable[[jax.Array, Local, Interval, jax.Array | None], jax.Array]
"""From the run's parameters, the shared values, the interval and the size of the step
being taken to the parameters a node's operators read. Without a step, those that a node binds
to its size keep the run's values."""


def as_index(positions: np.ndarray) -> slice | np.ndarray:
    """Return an index for ascending `positions`: a slice when they are consecutive.

    A program copies a slice faster than a list of positions, and need not hold the list.
    """
    if positions.size > 0 and np.array_equal(
        positions, np.arange(positions[0], positions[0] + positions.size)
    ):
        return slice(int(positions[0]), int(positions[0]) + positions.size)
    return positions


def bind_parameters(
    node: StepOptions | MapNode | SolveNode, context: BuildContext
) -> ParameterBinding:
    """Return the function that sets the parameters of `bind_dt` and `uses_increment`.

    The result holds inside the node only (spec/run-config.md §4.4 and §4.12).
    `Local.increments` must hold the arrays that `increment_positions` describes. The run's
    own parameters are returned unchanged when the node binds none.
    """
    index = {name: i for i, name in enumerate(context.problem.param_names)}
    sizes = {index[name]: kind for name, kind in node.bind_dt.items()}
    targets = [
        np.array([index[name] for name in binding.states]) for binding in node.uses_increment
    ]

    def bind(p: jax.Array, local: Local, interval: Interval, step: jax.Array | None) -> jax.Array:
        values = {"leaf": step, "node": interval.dt, "macro": interval.macro_dt}
        for position, kind in sizes.items():
            if (value := values[kind]) is not None:
                p = p.at[position].set(value)
        for positions, increment in zip(targets, local.increments, strict=True):
            p = p.at[positions].set(increment)
        return p

    return bind


def increment_positions(
    states: Mapping[str, str], node_id: str, context: BuildContext
) -> np.ndarray:
    """Return the position of the state each parameter takes its increment from.

    `states` is `IncrementBinding.states`, and the positions are in its order.
    """
    positions = [context.problem.layout.positions(state) for state in states.values()]
    if any(p.size != 1 for p in positions):
        raise UnsupportedError("uses_increment of a state that is an array", node_id)
    return np.concatenate(positions)


def state_changes(before: jax.Array, after: jax.Array, positions: np.ndarray) -> jax.Array:
    """Return the change of the states at `positions`, in binary64."""
    return after[positions].astype(jnp.float64) - before[positions].astype(jnp.float64)
