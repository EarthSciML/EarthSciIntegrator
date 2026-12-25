"""One step of the explicit methods (spec/methods.md §3).

`f(u, t)` is the leaf's right-hand side: the sum of its operators at the leaf's states,
with parameters and forcing already bound. It protects its own result, because it calls
operators through `numerics.call_operator`. `u` and every stage are arrays over the
leaf's states.
"""

from collections.abc import Callable
from typing import NamedTuple

import jax

from ..errors import UnsupportedError
from ..tableau import Tableau

type RightHandSide = Callable[[jax.Array, jax.Array], jax.Array]


class ExplicitResult(NamedTuple):
    """The result of one step."""

    u: jax.Array
    """The new state."""
    error: jax.Array | None
    """The error estimate per state. `None` unless it was asked for and the method has an
    embedded one. RK4's estimate is made by `rk4_residuals`."""
    last_f: jax.Array | None
    """The right-hand side at the new state, when it is one of the method's stages, for
    the next step to reuse. `None` otherwise."""
    finite: jax.Array
    """bool scalar: whether every element of the new state is finite."""


def butcher_step(
    tab: Tableau,
    f: RightHandSide,
    u: jax.Array,
    stage_t: jax.Array,
    h: jax.Array,
    *,
    first: jax.Array | None = None,
    want_error: bool = False,
) -> ExplicitResult:
    """Take one step of a method in Butcher form.

    `stage_t` holds the time of each stage. `first` is the first stage's right-hand side
    when it is already known. Sums run from `u` over ascending stages, each term formed
    as `(h * a) * k`, and a zero coefficient contributes nothing.
    """
    raise UnsupportedError(f"alg {tab.name!r}")


def shu_osher_step(
    tab: Tableau,
    f: RightHandSide,
    u: jax.Array,
    stage_t: jax.Array,
    h: jax.Array,
    *,
    first: jax.Array | None = None,
    want_error: bool = False,
) -> ExplicitResult:
    """Take one step of a method in Shu–Osher form. The arguments are `butcher_step`'s."""
    raise UnsupportedError(f"alg {tab.name!r}")


def rk4_residuals(
    tab: Tableau,
    f: RightHandSide,
    u: jax.Array,
    u_new: jax.Array,
    k1: jax.Array,
    t: jax.Array,
    h: jax.Array,
) -> jax.Array:
    """Return the residual at each point of `tab.residual_control.sigma`.

    The result has a leading axis over the points. The error of the step is the largest
    norm of the residuals times `tab.residual_control.scale` (spec/methods.md §3.2).
    """
    raise UnsupportedError(f"the error estimate of alg {tab.name!r}")
