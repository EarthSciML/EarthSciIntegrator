"""The substeps of a group, as spec/methods.md §18.1 to §18.4 says them, without JAX.

It is written from the text alone, and runs one group after another. A group's state is a list
of floats, and its child a function of a state and an interval.
"""

import math
from collections.abc import Callable
from itertools import pairwise
from typing import NamedTuple

type State = list[float]
type Child = Callable[[State, float, float, object], State]
"""Advances a state over an interval. The last argument is what is held over the trial."""


class Group(NamedTuple):
    """What one group integrates."""

    child: Child
    """What follows the leading nodes."""
    rate: Callable[[State, float, object], State]
    """The sum of the right-hand sides of its leaves."""
    counted: tuple[int, ...]
    """The elements that its leaves write, over which the error is measured."""
    lead: Callable[[State, float], State] = lambda u, t: u
    limit: Callable[[State, float], float] = lambda u, t: math.inf
    hold: Callable[[State], object] = lambda u: None
    """What the leaves hold over a trial, at the state where it starts."""
    order: int = 1


class Tolerance(NamedTuple):
    reltol: float
    abstol: float


def spacing(t: float) -> float:
    return math.ulp(t)


def lands(t: float, h: float, stop: float) -> bool:
    """Return whether a step of `h` ends at the stop (§10)."""
    return not h + 100 * spacing(max(abs(t), abs(stop))) < stop - t


def limited(group: Group, u: State, t: float, t1: float) -> tuple[State, list[float]]:
    """Return the state at `t1` and the sizes of the substeps under `limits` (§18.2)."""
    sizes = []
    while t < t1:
        u = group.lead(u, t)
        h = min(group.limit(u, t), t1 - t)
        end = t1 if lands(t, h, t1) else t + h
        u = group.child(u, t, end, None)
        sizes.append(end - t)
        t = end
    return u, sizes


def norm(values: list[float]) -> float:
    return math.sqrt(sum(x * x for x in values) / len(values))


def first_size(group: Group, tol: Tolerance, u: State, t: float, most: float) -> float:
    """Return the size of the first pair (§9, as §18.3 changes it)."""
    held, own = group.hold(u), group.counted
    scale = [tol.abstol + abs(u[i]) * tol.reltol for i in own]

    def rate(states: list[float], t: float) -> list[float]:
        whole = list(u)
        for i, x in zip(own, states, strict=True):
            whole[i] = x
        made = group.rate(whole, t, held)
        return [made[i] for i in own]

    u0 = [u[i] for i in own]
    f0 = rate(u0, t)
    d0 = norm([x / s for x, s in zip(u0, scale, strict=True)])
    d1 = norm([x / s for x, s in zip(f0, scale, strict=True)])
    least = math.nextafter(spacing(t), math.inf)
    small = max(least, 1e-6 * most)
    if math.isnan(d1):
        return least
    h0 = min(small if d0 < 1e-5 or d1 < 1e-5 else d0 / d1 / 100, most)
    f1 = rate([x + h0 * f for x, f in zip(u0, f0, strict=True)], t + h0)
    if f1 == f0:
        return max(least, min(100 * h0, most)) if 100 * h0 > most else max(least, 100 * h0)
    d2 = norm([(a - b) / s for a, b, s in zip(f1, f0, scale, strict=True)]) / h0
    worst = max(d1, d2)
    if worst <= 1e-15:
        h1 = max(small, 1e-3 * h0)
    else:
        h1 = 10 ** (-(2 + math.log10(worst)) / group.order)
    return max(least, min(100 * h0, h1, most))


def doubled(
    group: Group, tol: Tolerance, u: State, t: float, t1: float
) -> tuple[State, list[float], int]:
    """Return the state at `t1`, the sizes of the accepted substeps and the number of trials
    (§18.3). The group has no failure to report."""
    sizes, trials, proposal = [], 0, None
    u = group.lead(u, t)
    while t < t1:
        most = min(group.limit(u, t), t1 - t)
        if proposal is None:
            proposal = first_size(group, tol, u, t, most)
        again = False
        while True:
            trials += 1
            h = min(proposal, most)
            end = t1 if not again and lands(t, h, t1) else t + h
            middle = t + (end - t) / 2
            assert t < middle < end
            held = group.hold(u)
            one = group.child(u, t, end, held)
            half = group.child(u, t, middle, held)
            two = group.child(group.lead(half, middle), middle, end, held)
            error = norm(
                [
                    (two[i] - one[i]) / (tol.abstol + tol.reltol * max(abs(u[i]), abs(two[i])))
                    for i in group.counted
                ]
            )
            factor = min(max(error ** (1 / (group.order + 1)) / 0.9, 1 / 10), 1 / 0.2)
            proposal = (end - t) / factor
            if error <= 1:
                break
            again = True
        sizes += [middle - t, end - middle]
        u, t = two, end
        if t < t1:
            u = group.lead(u, t)
    return u, sizes, trials


# The boxes of spec/toy-problems.md §1.16: u = (x, z), z + z^3 = c and x' = -s z x


def box(s: float, c: float) -> Group:
    def solve(u: State, t: float) -> State:
        z = u[1]
        for _ in range(50):
            residual = z + z**3 - c
            if abs(residual) <= 1e-12:
                break
            z -= residual / (1 + 3 * z * z)
        return [u[0], z]

    def euler(u: State, t: float, end: float, held: object) -> State:
        return [u[0] + (end - t) * (-(s * u[1]) * u[0]), u[1]]

    return Group(
        child=euler,
        rate=lambda u, t, held: [-(s * u[1]) * u[0], 0.0],
        counted=(0,),
        lead=solve,
        limit=lambda u, t: 0.1 / (s * u[1]),
    )


# §1.18: u = (x, y), x' = 1 + 3 on, on = 1 where x > 1, and y' = -k y


def switch(k: float, *, hold: bool, most: float = 0.5) -> Group:
    """One step of ROS2 advances both states. `on` is held, or else evaluated at every stage."""
    gamma = 1 + 1 / math.sqrt(2)

    def on(u: State) -> float:
        return 1.0 if u[0] > 1 else 0.0

    def rate(u: State, t: float, held: object) -> State:
        return [1 + 3 * (on(u) if held is None else held), -k * u[1]]

    def ros2(u: State, t: float, end: float, held: object) -> State:
        h, made = end - t, []
        for i, slope in enumerate((0.0, -k)):
            w = 1 / (h * gamma) - slope
            first = rate(u, t, held)[i] / w
            stage = list(u)
            stage[i] = u[i] + first / gamma
            second = (rate(stage, end, held)[i] - 2 / (gamma * h) * first) / w
            made.append(u[i] + 1.5 / gamma * first + 0.5 / gamma * second)
        return made

    return Group(
        child=ros2,
        rate=rate,
        counted=(0, 1),
        limit=lambda u, t: most,
        hold=on if hold else lambda u: None,
        order=2,
    )


def macro_steps(group: Group, u: State, bounds: list[float], tol: Tolerance | None = None):
    """Return the final state and, for each macro step, the sizes of the group's substeps."""
    every = []
    for t, end in pairwise(bounds):
        made = limited(group, u, t, end) if tol is None else doubled(group, tol, u, t, end)
        u = made[0]
        every.append(made[1])
    return u, every
