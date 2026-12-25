"""Arithmetic that every kernel shares: operator calls, sums and maxima."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import lax

from .errors import ConfigError


def require_64_bit() -> None:
    """Raise `ConfigError` unless JAX's 64-bit mode is on.

    Times, parameters and error norms are binary64 (spec/operator-interface.md §1).
    The setting belongs to the caller's process, so it is checked and never changed.
    """
    if not jax.config.jax_enable_x64:
        raise ConfigError(
            "JAX's 64-bit mode is off, and time integration needs it. Set the environment "
            'variable JAX_ENABLE_X64=1, or call jax.config.update("jax_enable_x64", True) '
            "before creating any JAX array."
        )


def protected[T](x: T) -> T:
    """Return `x`, an array or a pytree of arrays, as a value computed once.

    The compiler neither fuses the operations that produce `x` into those that read it
    nor repeats them for each reader. This is about speed only: it promises nothing
    about rounding.
    """
    return lax.optimization_barrier(x)


def call_operator[**P, T](f: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
    """Call an operator, or any other expensive function, and protect its result.

    Kernels call operators only through this function. A stage reads the results of all
    the stages before it, so without the protection the compiler may evaluate an early
    stage again inside every later one, and the work grows with the square of the number
    of stages.
    """
    return protected(f(*args, **kwargs))


def total(x: jax.Array, axis: int = 0) -> jax.Array:
    """Return the sum of `x` over `axis`, adding adjacent pairs level by level.

    Element 2i is added to element 2i + 1, an odd last element is carried up unchanged,
    and the halved list is summed the same way. The order depends only on the number of
    elements, and elements of zero after the last one do not change it. The error grows
    with the logarithm of the number of elements. The sum of no elements is zero.
    """
    x = jnp.moveaxis(jnp.asarray(x), axis, 0)
    if x.shape[0] == 0:
        return jnp.zeros(x.shape[1:], x.dtype)
    while (n := x.shape[0]) > 1:
        pairs = x[0 : n - n % 2 : 2] + x[1::2]
        x = pairs if n % 2 == 0 else jnp.concatenate([pairs, x[n - 1 :]])
    return x[0]


def maximum_with_nan(x: jax.Array, y: jax.Array) -> jax.Array:
    """Return the elementwise maximum, which is NaN where either argument is NaN.

    An error estimate that is not finite must reject its step, so a NaN may not be lost
    in a comparison.
    """
    return jnp.maximum(x, y)
