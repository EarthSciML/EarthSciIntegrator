"""Times, step sizes and the rule for landing on a stop (spec/methods.md §8.6 and §10).

Every function takes the array namespace `xp` first: `numpy` where the host computes the
times of a fixed-step schedule, `jax.numpy` where a program computes the times of an
adaptive one. The formulas are those of the Julia and Rust runtimes. All times are
binary64 seconds, scalars or arrays that broadcast together.

The two namespaces agree to rounding, not bit for bit. So no decision may test a time
computed on the host for equality with one computed in a program: use the flags of the
step tables, counters, or `stop_rule`, which has a tolerance of its own.
"""

from types import ModuleType
from typing import Any

type Time = Any
"""A binary64 scalar or array of the namespace in use."""


def next_up(xp: ModuleType, t: Time) -> Time:
    """Return the next binary64 number above `t`."""
    return xp.nextafter(t, xp.inf)


def eps(xp: ModuleType, t: Time) -> Time:
    """Return the distance from `|t|` to the next larger binary64 number.

    At zero this is the smallest subnormal number on the host. A program may flush
    subnormal numbers, and then gives zero.
    """
    size = xp.abs(t)
    return next_up(xp, size) - size


def landing_tolerance(xp: ModuleType, a: Time, b: Time) -> Time:
    """Return the distance within which times `a` and `b` count as the same stop."""
    return 100.0 * eps(xp, xp.maximum(xp.abs(a), xp.abs(b)))


def stop_rule(xp: ModuleType, t: Time, h: Time, t_stop: Time) -> tuple[Time, Time]:
    """Return the size of a step from `t`, and whether it lands on `t_stop`.

    `h` is the size asked for and `t_stop` the next stop after `t`. A step that would end
    within the landing tolerance of the stop, or beyond it, is a stop step of size
    `min(h, t_stop - t)`. Its end time is `t_stop` itself, not `t` plus the size returned.
    A NaN size stays NaN.
    """
    distance = t_stop - t
    ordinary = h + landing_tolerance(xp, t, t_stop) < distance
    return xp.where(ordinary, h, xp.minimum(h, distance)), xp.logical_not(ordinary)


def round_proposal(xp: ModuleType, t: Time, h: Time) -> Time:
    """Return the magnitude of `h` as it survives being added to `t` and subtracted again.

    This is the first part of forming a controller's next step size, and `t` is the end of
    the step just accepted. `clamp_step` applies the bounds afterwards.
    """
    return (t + xp.abs(h)) - t


def clamp_step(xp: ModuleType, t: Time, h: Time, dtmin: Time, dtmax: Time) -> Time:
    """Return `h` limited to between `max(dtmin, eps(t))` and `dtmax`.

    The lower bound wins when the two conflict. A NaN size stays NaN.
    """
    return xp.maximum(xp.minimum(h, dtmax), xp.maximum(eps(xp, t), dtmin))


def midpoint(xp: ModuleType, t0: Time, t1: Time) -> Time:
    """Return the time at which a `strang` node's first half ends."""
    return t0 + (t1 - t0) / 2.0


def substep_bounds(xp: ModuleType, t0: Time, t1: Time, n: int, i: int | Time) -> tuple[Time, Time]:
    """Return the start and end of substep `i`, counted from 0, of `n` equal ones.

    The last substep ends at `t1` exactly.
    """
    size = (t1 - t0) / n
    return t0 + _unfused(xp, i * size), xp.where(i == n - 1, t1, t0 + _unfused(xp, (i + 1) * size))


def fires_in(xp: ModuleType, period: float, phase: float, t0: Time, t1: Time) -> Time:
    """Return whether a time `phase + k * period`, with `k >= 0`, lies in [t0, t1)."""
    # The division can be off by one, so the times around the one it gives are tried too.
    k = xp.maximum(xp.floor((t0 - phase) / period) + xp.arange(-1, 3), 0.0)
    times = phase + _unfused(xp, k * period)
    return xp.any((times >= t0) & (times < t1))


def _unfused(xp: ModuleType, product: Time) -> Time:
    """Return `product`, or infinity if it is not finite.

    The choice changes nothing, but it keeps a compiler from fusing a product and the sum it is
    a term of into one rounding, which would move some times by one unit in the last place. The
    host and the program compute these times each for itself, and must agree on them.
    """
    return xp.where(xp.isfinite(product), product, xp.inf)


def macro_bound(xp: ModuleType, t0: Time, dt: Time, k: int | Time) -> Time:
    """Return the nominal boundary before macro step `k` of a fixed-step run.

    It is a product, not a running sum (spec/run-config.md §5). The steps a leaf takes
    inside its interval are the opposite case: each ends at its start plus its size.
    """
    return t0 + k * dt


def stage_time(xp: ModuleType, t: Time, c: Time, h: Time) -> Time:
    """Return the time of the stage at fraction `c` of a step of size `h` from `t`."""
    return t + c * h
