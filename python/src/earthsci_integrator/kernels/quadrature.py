"""The integral of a linear function of the state over one step (spec/adjoint.md §2.1).

The integral is that of the step's own method, as if it were one more state. `values` holds
the function at the state of each stage, and `slopes` the function of each stage's increment
in a Rosenbrock method. Everything is f64.
"""

import jax
import jax.numpy as jnp

from ..tableau import Tableau
from .sums import add_up, terms


def explicit_integral(tab: Tableau, values: list[jax.Array], h: jax.Array) -> jax.Array:
    """Return the integral over a step of an explicit Runge-Kutta method."""
    if tab.b is not None:
        return add_up(terms(tab.b, h, values))
    assert tab.alpha is not None and tab.beta is not None  # the other form has them
    integrals = [jnp.float64(0.0)]
    for alpha, beta in zip(tab.alpha, tab.beta, strict=True):
        integrals.append(add_up([*terms(alpha, 1.0, integrals), *terms(beta, h, values)]))
    return integrals[-1]


def rosenbrock_integral(
    tab: Tableau, values: list[jax.Array], slopes: list[jax.Array], h: jax.Array
) -> jax.Array:
    """Return the integral over a step of a Rosenbrock method."""
    if tab.form == "rosenbrock23":
        assert isinstance(tab.d, float)
        size = h * tab.d
        first = values[0] + size * slopes[0]
        return h * (((values[1] - first) + size * (slopes[1] - slopes[0])) + first)
    assert tab.C and tab.b and tab.gamma is not None  # the transformed form has them
    sigma = 1.0 / (h * tab.gamma)
    integrals: list[jax.Array] = []
    for coupling, value, slope in zip(tab.C, values, slopes, strict=True):
        before = terms(coupling, lambda w: w / h, integrals)
        integrals.append((add_up([value, *before]) + slope) / sigma)
    return add_up(terms(tab.b, 1.0, integrals))


def sdirk_integral(tab: Tableau, values: list[jax.Array], h: jax.Array) -> jax.Array:
    """Return the integral over a step of a singly diagonally implicit method."""
    assert tab.b is not None  # the family has it
    return add_up(terms(tab.b, 1.0, [h * value for value in values]))
