"""What the reverse of the schedule nodes passes along and reads."""

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..program.carry import Interval, SegmentInputs
from ..program.records import Kept
from .equations import Cotangents, Unsolved


class ReverseCarry(NamedTuple):
    """What the reverse sweep passes from one macro step to the one before."""

    cotangents: Cotangents
    """Those of the model state and of the parameters."""
    cursors: jax.Array
    """`Carry.cursors` at the end of the macro steps not reversed yet."""
    unsolved_in: "LeafStep"
    """The step in which `Cotangents.unsolved` was found. It means nothing without one."""


class LeafStep(NamedTuple):
    """One step of a leaf, or the solve at the start of an invocation of a `coupled` node."""

    node: jax.Array
    """int32: `BuildContext.node_numbers`."""
    t: jax.Array
    h: jax.Array
    """The size of the step. That of the solve is zero."""


def first_unsolved_in(
    before: jax.Array | np.int32, after: jax.Array | np.int32, here: LeafStep, there: LeafStep
) -> LeafStep:
    """Return `here` if an `Unsolved` that was `NONE` before it no longer is, and else `there`."""
    found = (jnp.asarray(before) == Unsolved.NONE) & (jnp.asarray(after) != Unsolved.NONE)
    return jax.tree.map(lambda new, old: jnp.where(found, new, old), here, there)


class ReverseInputs(NamedTuple):
    """What the reverse of one span reads."""

    segment: SegmentInputs
    """The inputs of the span's replay."""
    p: jax.Array
    """The parameters, which no covered node changes."""
    cursors: jax.Array
    """Those the replay ended with."""
    kept: Kept
    masks: tuple[jax.Array, ...]
    """`Records.masks` of the replay."""
    outputs: jax.Array
    """f64[M]: how often the functional reads the state at the end of each macro step."""


type ReverseFunction = Callable[[ReverseCarry, Interval, ReverseInputs], ReverseCarry]
"""Takes the cotangents back over an interval. Every covered node becomes one."""
