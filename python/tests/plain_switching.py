"""Switching surfaces in plain Python: the oracle for a leaf that locates them.

It follows spec/methods.md §16.3 to §16.6 word for word, with sets and loops in place of masks,
and shares nothing with the runtime but the coefficient tables. The right-hand side is a function
`f(u, t, side)`, where `side` holds each surface on -1 or 1, and `g(u, t)` returns the switching
functions.
"""

import math
from dataclasses import dataclass, field
from functools import partial

import numpy as np

from earthsci_integrator.tableau import tableau
from hand_built import plain_step
from plain_control import PlainController, plain_first_step, plain_norm


class CannotGoOn(Exception):
    """The trajectory needs what §16.7 leaves out. The arguments are why, and the surfaces."""


@dataclass
class PlainSurfaces:
    f: object
    g: object
    zero_side: tuple
    span: float
    """The length of the invocation's interval."""
    can_slide: bool = True
    side: list = field(default_factory=list)
    sliding: list = field(default_factory=list)

    def rate(self, i, v, u, t):
        eps = 6.055454452393343e-06 * max(self.span, 2.0**-26 * max(abs(t), 1.0))
        return (self.g(u + eps * v, t + eps)[i] - self.g(u - eps * v, t - eps)[i]) / (2 * eps)

    def slide(self, side, sliding, u, t):
        """Return the field with every sliding surface on -1, and for each its number, the field
        with it on 1, both rates and the weight of side 1."""
        base = [-1 if i in sliding else s for i, s in enumerate(side)]
        f0, each = self.f(u, t, base), []
        for i in sorted(sliding):
            fi = self.f(u, t, [1 if j == i else s for j, s in enumerate(base)])
            below, above = self.rate(i, f0, u, t), self.rate(i, fi, u, t)
            if below - above > 0:
                weight = min(max(below / (below - above), 0.0), 1.0)
            else:
                weight = 0.0 if below <= 0 else 1.0
            each.append((i, fi, below, above, weight))
        return f0, each

    def field(self, side, sliding, u, t):
        f0, each = self.slide(side, sliding, u, t)
        return f0 + sum(weight * (fi - f0) for _, fi, _, _, weight in each)

    def rhs(self, u, t):
        return self.field(self.side, self.sliding, u, t)

    def monitors(self, u, t):
        g, n = self.g(u, t), len(self.side)
        found = [math.inf if i in self.sliding else self.side[i] * g[i] for i in range(n)]
        found += [math.inf] * (2 * n)
        for i, _, below, above, _ in self.slide(self.side, self.sliding, u, t)[1]:
            found[n + 2 * i], found[n + 2 * i + 1] = below, -above
        return found

    def decide(self, i, otherwise, u, t):
        others = [j for j in self.sliding if j != i]

        def held(side):
            return [side if j == i else s for j, s in enumerate(self.side)]

        below = self.rate(i, self.field(held(-1), others, u, t), u, t)
        above = self.rate(i, self.field(held(1), others, u, t), u, t)
        if below > 0 and above < 0:
            self.sliding = sorted([*others, i])
            return
        self.sliding = others
        self.side[i] = 1 if below > 0 else -1 if above < 0 else otherwise

    def check(self, joined, u, t):
        if self.sliding and not self.can_slide:
            raise CannotGoOn("slides", joined[0])
        _, each = self.slide(self.side, self.sliding, u, t)
        for j, fj, _, _, _ in each:
            for k, _, below, above, _ in each:
                if j == k or not {j, k} & set(joined):
                    continue
                if abs(self.rate(k, fj, u, t) - below) > 1e-6 * (abs(below) + abs(above)):
                    raise CannotGoOn("coupled", j, k)

    def start(self, u, t):
        g = self.g(u, t)
        self.side = [
            z if x == 0 else -1 if x < 0 else 1 for x, z in zip(g, self.zero_side, strict=True)
        ]
        self.sliding = []
        on, seen = [i for i, x in enumerate(g) if x == 0], []
        while on:
            before = [*self.side], [*self.sliding]
            for i in on:
                self.decide(i, self.zero_side[i], u, t)
            if (self.side, self.sliding) == before:
                break
            if before in seen:
                raise CannotGoOn("cycle")
            seen.append(before)
        self.check(self.sliding, u, t)

    def after(self, start, u, t):
        """Decide after a step whose monitors were `start` where it started."""
        end, n = self.monitors(u, t), len(self.side)
        crossed = [a >= 0 > b for a, b in zip(start, end, strict=True)]
        for i in [*self.sliding]:
            if crossed[n + 2 * i] or crossed[n + 2 * i + 1]:
                self.sliding.remove(i)
                self.side[i] = 1 if crossed[n + 2 * i + 1] else -1
        g = self.g(u, t)
        for i in range(n):
            if crossed[i]:
                self.decide(i, 1 if g[i] > 0 else -1 if g[i] < 0 else self.side[i], u, t)
                if i in self.sliding:
                    self.check([i], u, t)


def locate(surfaces, start, step, t, h):
    """Return the sizes between which a step from `t` first crosses: the bracket of §16.6."""

    def least(size):
        end = surfaces.monitors(step(size), t + size) if size else start
        tested = [b for a, b in zip(start, end, strict=True) if a >= 0]
        return math.nan if any(math.isnan(b) for b in tested) else min(tested)

    tol = 100 * math.ulp(max(abs(t), abs(t + h)))
    low, high, at_low, at_high, last = 0.0, h, least(0.0), least(h), None
    for _ in range(200):
        if high - low <= tol:
            break
        size = low + (high - low) * at_low / (at_low - at_high)
        if not low < size < high:
            size = (low + high) / 2
        size = min(max(size, low + tol / 4), high - tol / 4)
        value = least(size)
        if value >= 0:
            low, at_low = size, value
            at_high *= 0.5 if last == "low" else 1.0
            last = "low"
        else:
            high, at_high = size, value
            at_low *= 0.5 if last == "high" else 1.0
            last = "high"
    return low, high


@dataclass
class PlainPath:
    steps: list = field(default_factory=list)
    states: list = field(default_factory=list)
    modes: list = field(default_factory=list)
    """The sides and the sliding surfaces at the start and after each step."""
    rejected: int = 0
    located: int = 0


def plain_path(alg, surfaces, u, t0, stops, *, reltol, abstol, dt0=None, change=None):
    """Integrate one invocation of an explicit method with the PI controller, `dtmin` 0.

    `change(t)` changes the data that the functions read if some of it does at the stop `t`, and
    returns whether the mode is then to be decided again.
    """
    tab, path = tableau(alg), PlainPath()
    control, abstol = PlainController("PI", tab), np.broadcast_to(abstol, u.shape)
    dtmax, t, pending = stops[-1] - t0, t0, list(stops)
    surfaces.start(u, t0)
    path.modes.append(([*surfaces.side], [*surfaces.sliding]))
    monitors = surfaces.monitors(u, t0)
    farthest = min(dtmax, stops[0] - t0)
    size = dt0
    if size is None:
        size, _ = plain_first_step(surfaces.rhs, u, t0, tab.order, abstol, reltol, 0.0, farthest)
    event, previous_accepted = None, False

    def end_of(u, t, h):
        return plain_step(tab, surfaces.rhs, u, t, h)[0]

    while pending:
        size = max(min(size, dtmax), math.ulp(abs(t)))
        asked = event[1] if event and event[1] <= size else size
        distance = pending[0] - t
        lands = asked + 100 * math.ulp(max(abs(t), abs(pending[0]))) >= distance
        h = min(asked, distance) if lands else asked
        crosses = event is not None and asked == event[1] and h > event[0]
        new, estimate, _ = plain_step(tab, surfaces.rhs, u, t, h)
        error = plain_norm(estimate, u, new, abstol, reltol)
        end = pending[0] if lands else t + h
        if not control.accepts(error):
            size, previous_accepted = control.reject(error, h), False
            path.rejected += 1
            continue
        if not crosses:
            after = surfaces.monitors(new, end)
            if any(a >= 0 > b for a, b in zip(monitors, after, strict=True)):
                path.located += 1
                event = locate(surfaces, monitors, partial(end_of, u, t), t, h)
                continue
        base = size if crosses else h if lands and previous_accepted else asked
        size = control.accept(error, base)
        size = (end + size) - end
        path.steps.append((t, h))
        u, t, event, previous_accepted = new, end, None, True
        if lands:
            pending.pop(0)
        surfaces.after(monitors, u, t)
        monitors = surfaces.monitors(u, t)
        path.states.append(u)
        path.modes.append(([*surfaces.side], [*surfaces.sliding]))
        if lands and pending and change is not None and change(t):
            surfaces.start(u, t)
            path.modes.append(([*surfaces.side], [*surfaces.sliding]))
            monitors = surfaces.monitors(u, t)
    return path
