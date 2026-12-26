"""The weighted norm that error control uses (spec/methods.md §7).

Everything is computed in binary64, whatever the precision of the state. The arrays run
over the states of one unit: a leaf, or one cell or shard of it. With a leading axis over
units, call the functions under `jax.vmap`.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..numerics import total


class Tolerances(NamedTuple):
    """The tolerances of a unit's states, and which of them the norm counts."""

    abstol: jax.Array
    """f64[N]."""
    reltol: jax.Array
    """f64 scalar."""
    counted: jax.Array
    """bool[N]: the states in the norm. It is false for the ones that error control leaves
    out and for padding."""
    watched: jax.Array
    """bool[N]: the states left out whose error and new value must be finite all the same.
    It is false for padding."""


def rms_norm(ratios: jax.Array, counted: jax.Array) -> jax.Array:
    """Return the root mean square of the counted `ratios`, and 0 when none is counted."""
    squares = jnp.where(counted, ratios * ratios, 0.0)
    return jnp.sqrt(total(squares) / jnp.maximum(jnp.count_nonzero(counted), 1))


def error_norm(
    error: jax.Array, u: jax.Array, u_new: jax.Array, tolerances: Tolerances
) -> jax.Array:
    """Return the scaled norm of an error estimate of the step from `u` to `u_new`.

    A value that is not finite makes the norm NaN or infinite, also in a state that is left
    out of the sum, so that no controller accepts the step.
    """
    error, u, u_new = (x.astype(jnp.float64) for x in (error, u, u_new))
    size = jnp.maximum(jnp.abs(u), jnp.abs(u_new))
    norm = rms_norm(error / (tolerances.abstol + tolerances.reltol * size), tolerances.counted)
    finite = jnp.isfinite(error) & jnp.isfinite(u_new)
    return jnp.where(jnp.any((tolerances.counted | tolerances.watched) & ~finite), jnp.nan, norm)
