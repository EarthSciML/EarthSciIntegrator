"""The stages of a step in reverse, written out or as the iterations of one device loop.

An adjoint step is written once for both forms. In it the number of a stage is an integer or a
traced one, and the values of the stages are a tuple or an array with a leading axis of stages.
`kernels.sums.terms` takes the weights and the values of either. Written out, terms of zero
weight are left out. The loop compiles a stage's products and its solve once, whatever the
number of stages, and reads the zero values of the stages that it has not reached.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..kernels.sums import add_up, terms
from ..tableau import Matrix, Vector

type Number = int | jax.Array
type Values = tuple[jax.Array | None, ...] | jax.Array
"""One array per stage. `None`, or zeros, for a stage not reached yet."""


@dataclass(frozen=True)
class Stages:
    """The stages of a method whose slopes the step's result depends on.

    The others are left out of the reverse step. They are those that serve an error estimate.
    """

    count: int
    """All stages of the method, those that are left out included."""
    used: tuple[int, ...]
    """Ascending."""
    loop: bool

    @classmethod
    def of(cls, weights: Vector, *matrices: Matrix, loop: bool) -> "Stages":
        """Return the stages of a method.

        `weights` are those of the slopes in the step's result, and row j of each of `matrices`
        those with which stage j reads the slopes before it.
        """
        used: list[int] = []
        for i in reversed(range(len(weights))):
            if weights[i] != 0.0 or any(matrix[j][i] != 0.0 for matrix in matrices for j in used):
                used.insert(0, i)
        return cls(len(weights), tuple(used), loop)

    def readers(self, matrix: Matrix) -> Matrix:
        """Return for each stage the weights with which every later one reads its slope."""
        count = range(self.count)
        return tuple(
            tuple(matrix[j][i] if j > i and j in self.used else 0.0 for j in count) for i in count
        )

    def none(self, like: jax.Array) -> Values:
        """Return the values of no stage, each an array like `like`."""
        return (
            jnp.zeros((self.count, *like.shape), like.dtype) if self.loop else (None,) * self.count
        )

    def put(self, values: Values, i: Number, value: jax.Array) -> Values:
        """Return `values` with that of stage `i`."""
        if isinstance(values, tuple):
            assert isinstance(i, int)
            return (*values[:i], value, *values[i + 1 :])
        return values.at[i].set(value)

    def weighted(
        self, matrix: Matrix, i: Number, scale: jax.Array | float | Callable, values: Values
    ) -> list[jax.Array]:
        """Return the terms of `kernels.sums.terms` with row `i` of `matrix` as the weights."""
        weights = matrix[i] if isinstance(i, int) else jnp.asarray(matrix)[i]
        return terms(weights, scale, list(values))  # type: ignore[arg-type]

    def scaled(
        self, weights: Vector, i: Number, scale: jax.Array | float, value: jax.Array | None
    ) -> list[jax.Array]:
        """Return `value` times `scale` and weight `i`, as a list that is empty without one."""
        if value is None:
            return []
        return self.weighted(tuple((w,) for w in weights), i, scale, (value,))

    def backwards[T](
        self, stage: Callable[[Number, T], T], start: T, stages: Sequence[int] | None = None
    ) -> T:
        """Apply `stage` to each of `stages`, the last first. By default these are `used`."""
        order = sorted(self.used if stages is None else stages, reverse=True)
        if self.loop:
            numbers = np.array(order, np.int32)
            return lax.fori_loop(
                0, len(order), lambda k, state: stage(jnp.asarray(numbers)[k], state), start
            )
        for i in order:
            start = stage(i, start)
        return start

    def stacked(self, values: Values) -> jax.Array:
        """Return the values of the stages in `used`, in ascending order."""
        if isinstance(values, tuple):
            return jnp.stack([value for value in values if value is not None])
        return values[np.array(self.used)]

    def total(self, values: Values) -> jax.Array:
        """Return the sum over the stages in `used`, in ascending order."""
        return add_up(list(self.stacked(values)))
