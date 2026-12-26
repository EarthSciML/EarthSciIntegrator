"""The weighted sums of stage values that every one-step method is made of."""

from collections.abc import Callable, Sequence
from functools import reduce
from operator import add

import jax
import jax.numpy as jnp

from ..tableau import Vector


def terms(
    weights: Vector | jax.Array,
    scale: jax.Array | float | Callable[[jax.Array | float], jax.Array | float],
    values: Sequence[jax.Array],
) -> list[jax.Array]:
    """Return `(scale * w) * value` for each weight that is not zero.

    `scale` is a factor, or a function that makes the coefficient of a term from its
    weight. A weight of zero contributes nothing even where its value is not finite.
    Weights known now are left out. Weights a loop indexes select between the term and
    zero. The weights or the values past the shorter of the two belong to later stages.
    """

    def term(w: jax.Array | float, value: jax.Array) -> jax.Array:
        coefficient = scale(w) if callable(scale) else scale * w
        return jnp.asarray(coefficient, value.dtype) * value

    if isinstance(weights, tuple):
        return [term(w, v) for w, v in zip(weights, values, strict=False) if w != 0.0]
    return [
        jnp.where(w != 0.0, term(w, v), 0.0) for w, v in zip(list(weights), values, strict=False)
    ]


def add_up(summands: list[jax.Array]) -> jax.Array:
    """Return the sum of at least one term, from left to right."""
    return reduce(add, summands)
