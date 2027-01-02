"""The methods of a `solve` node in plain NumPy, written from spec/methods.md §15.

Every matrix is dense, every loop is Python's and nothing is shared with the package, so the
two agree only if both follow the text. The counts are those of §15.10.
"""

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

LADDER = [0.5**j for j in range(11)]


class Failed(Exception):
    """The attempt failed, after this many iterations."""


def mid(lower, x, upper):
    return np.minimum(np.maximum(x, lower), upper)


@dataclass
class Equations:
    """A residual with its derivative, its bounds and its blocks."""

    residual: object
    jacobian: object
    size: int
    lower: np.ndarray = None
    upper: np.ndarray = None
    scale: np.ndarray = None
    blocks: list = None
    """The unknowns of each block of the linear solve. By default one block of all."""
    independent: bool = False
    counts: Counter = field(default_factory=Counter)

    def __post_init__(self):
        self.lower = np.full(self.size, -np.inf) if self.lower is None else self.lower
        self.upper = np.full(self.size, np.inf) if self.upper is None else self.upper
        self.scale = np.ones(self.size) if self.scale is None else self.scale
        self.blocks = [np.arange(self.size)] if self.blocks is None else self.blocks

    def g(self, z):
        self.counts["residuals"] += 1
        return np.asarray(self.residual(z), float)

    def r(self, z, g):
        # z - mid(l, z + G, u), which is -G between the bounds.
        with np.errstate(invalid="ignore"):
            below, above = z - self.lower, z - self.upper
        r = np.where(z + g <= self.lower, below, np.where(z + g >= self.upper, above, -g))
        return np.where(np.isnan(g), np.inf, r)

    def solve(self, matrix, held, b, on, yields=None):
        """Solve the blocks `on`. The rows of the held unknowns are the identity's.

        A singular block of finite entries that `yields` takes the step zero, or the whole system
        does if there is but one entry in `yields`.
        """
        matrix = np.where(held[:, None], np.eye(self.size), matrix)
        s = np.zeros(self.size)
        self.counts["factorizations"] += 1
        for k, (block, active) in enumerate(zip(self.blocks, on, strict=True)):
            if active:
                own = matrix[np.ix_(block, block)]
                try:
                    s[block] = np.linalg.solve(own, b[block])
                except np.linalg.LinAlgError:
                    if yields is None or not np.all(np.isfinite(own)):
                        raise Failed from None
                    if not yields[k if len(yields) > 1 else 0]:
                        raise Failed from None
                    if len(yields) == 1:
                        return np.zeros(self.size)
        if not np.all(np.isfinite(s)):
            raise Failed
        return s


def attempt(equations, z0, step, *, tolerance, maxiter, by_block=False, change=None):
    """Return the root, G there and the iterations. `step(state)` makes one iteration."""
    e = equations
    e.counts["attempts"] += 1
    z = mid(e.lower, z0, e.upper)
    alone = by_block and e.independent and len(e.blocks) > 1 and change is None
    stops = e.blocks if alone else [np.arange(e.size)]
    state = {
        "z": z,
        "g": e.g(z),
        "on": [True] * len(stops),
        "stops": stops,
        "groups": e.blocks if by_block else [np.arange(e.size)],
        "alone": alone,
    }
    observed = None

    def unconverged(block):
        r = np.abs(e.r(state["z"], state["g"]))[block]
        return not np.max(r) <= tolerance

    def check():
        if not np.all(np.isfinite(e.r(state["z"], e.scale * state["g"]))):
            raise Failed

    try:
        check()
        if change is None:
            state["on"] = [unconverged(block) for block in stops]
        else:
            observed = change.observe(state["z"])
            e.counts["observeds"] += 1
        state["values"] = observed
        for k in range(maxiter + 1):
            if not any(state["on"]):
                return state["z"], state["g"], k
            if k == maxiter:
                break
            e.counts["iterations"] += 1
            step(e, state)
            check()
            on = [
                active and unconverged(block)
                for active, block in zip(state["on"], stops, strict=True)
            ]
            if change is not None:
                new = change.observe(state["z"])
                e.counts["observeds"] += 1
                on = [on[0] or not change.met(new, observed)]
                state["values"] = observed = new
            state["on"] = on
    except Failed:
        pass
    raise Failed


@dataclass
class Change:
    """The test on the relative change of an observed."""

    observe: object
    tolerance: float
    slices: tuple = None

    def norm(self, x):
        if self.slices is None:
            return np.sqrt(np.sum(x * x))
        stride, count = self.slices
        sums = [np.sum(np.abs(x)[(np.arange(x.size) // stride) % count == b]) for b in range(count)]
        return np.sqrt(np.sum(np.square(sums)))

    def met(self, new, old):
        return self.norm(new - old) <= self.tolerance * self.norm(new)


def newton(*, backtracking=False, chord=False, omega=1.0, jacobian=None, start=None, formed=None):
    """Return the step of Newton's method, or of `picard` with the `jacobian` it freezes.

    With `chord` the Jacobian is kept from one iteration to the next. `start` has the rows that
    blocks start with, by the number of the block, and `formed` is given those that they form.
    """
    kept = {}

    def step(e, state):
        z, g, on = state["z"], state["g"], state["on"]
        size = e.size
        moving = np.zeros(size, bool)
        for block, active in zip(state["stops"], on, strict=True):
            moving[block] = active
        if start and "J" not in kept:
            kept["J"] = np.zeros((size, size))
            for b, rows in start.items():
                kept["J"][state["stops"][b]] = rows
            kept["renew"] = [b not in start for b in range(len(on))]
        renew = kept.get("renew", [True] * len(on))
        renew = [new and active for new, active in zip(renew, on, strict=True)]
        if jacobian is not None:
            kept["J"] = jacobian(z, state)
            e.counts["jacobians"] += 1
        elif not chord or any(renew):
            made = np.asarray(e.jacobian(z), float)
            e.counts["jacobians"] += 1
            old = kept.get("J", made)
            rows = np.zeros(size, bool)
            for block, new in zip(state["stops"], renew, strict=True):
                rows[block] = new or not chord
            kept["J"] = np.where(rows[:, None], made, old)
            for b, (block, new) in enumerate(zip(state["stops"], renew, strict=True)):
                if new and formed is not None:
                    formed[b] = made[block]
        scaled = e.scale * g
        held = (z + scaled <= e.lower) | (z + scaled >= e.upper)
        r = e.r(z, scaled)
        linear_on = [bool(np.any(moving[block])) for block in e.blocks]
        s = e.solve(-e.scale[:, None] * kept["J"], held, -r, linear_on)
        s = omega * np.where(held, -r, s)

        def moved(lengths):
            to = z.copy()
            for group, length in zip(state["groups"], lengths, strict=True):
                to[group] = mid(e.lower[group], z[group] + length * s[group], e.upper[group])
            return np.where(moving, to, z)

        groups = state["groups"]
        lengths = [1.0] * len(groups)
        if not backtracking:
            new = moved(lengths)
            g_new = np.where(moving, e.g(new), g)
        else:
            new, g_new, lengths = search(e, state, moved, s, held, moving)
        if chord:
            r_new = e.r(new, e.scale * g_new)
            held_new = (new + e.scale * g_new <= e.lower) | (new + e.scale * g_new >= e.upper)
            cut = np.zeros(size, bool)
            for group, length in zip(groups, lengths, strict=True):
                cut[group] = length != 1.0
            kept["renew"] = [
                active
                and bool(
                    np.any(cut[block] & moving[block])
                    or np.max(np.abs(r_new[block])) > 0.5 * np.max(np.abs(r[block]))
                    or np.any(held[block] != held_new[block])
                )
                for block, active in zip(state["stops"], on, strict=True)
            ]
        state["z"], state["g"] = new, g_new

    return step


def search(e, state, moved, s, held, moving):
    """Return the iterate that the line search accepts, G there and the lengths."""
    z, groups = state["z"], state["groups"]

    def merits(at, g):
        r = e.r(at, e.scale * g)
        return [0.5 * np.sum(r[group] ** 2) for group in groups]

    before = merits(z, state["g"])
    lengths = [None if np.any(moving[group]) else 0.0 for group in groups]
    seen = []

    def trial(own):
        """Try the length `own[b]` for each undecided group b, or leave it out with `None`."""
        tried = [
            length if length is not None else (mine or 0.0)
            for length, mine in zip(lengths, own, strict=True)
        ]
        at = moved(tried)
        g = e.g(at)
        seen.append((at, g))
        for b, merit in enumerate(merits(at, g)):
            if lengths[b] is None and own[b] is not None:
                if merit <= (1.0 - 1e-4 * own[b]) * before[b]:
                    lengths[b] = own[b]

    for length in LADDER:
        if None in lengths:
            trial([length] * len(groups))
    ladder = len(seen)
    breakpoints = []
    for b, group in enumerate(groups):
        bound = np.where(s > 0, e.upper, e.lower)
        found = set()
        for j in group:
            if lengths[b] is None and moving[j] and not held[j] and s[j] != 0:
                length = (bound[j] - z[j]) / s[j]
                if LADDER[-1] < length < 1:
                    found.add(float(length))
        breakpoints.append(sorted(found)[:11])
    for m in range(11):
        own = [
            points[m] if lengths[b] is None and m < len(points) else None
            for b, points in enumerate(breakpoints)
        ]
        if any(length is not None for length in own):
            trial(own)
    lengths = [LADDER[-1] if length is None else length for length in lengths]
    at = moved(lengths)
    if state["alone"] or len(groups) == 1:
        # Every group's value comes from the trial that it takes.
        count = e.counts.copy()
        g = np.where(moving, e.g(at), state["g"])
        e.counts.clear()
        e.counts.update(count)
        return at, g, lengths
    for tried, g in (seen[-1], seen[ladder - 1]):
        if np.array_equal(tried, at):
            return at, g, lengths
    return at, e.g(at), lengths


def pseudo_time(*, dt0=1e-3, growth=2.0, dt_min=0.0, omega=1.0, step_limit=None):
    """Return the step of pseudo-transient continuation."""
    kept = {}

    def step(e, state):
        z, g, groups = state["z"], state["g"], state["groups"]
        delta = kept.setdefault("delta", np.full(len(groups), dt0))
        moving = np.zeros(e.size, bool)
        for block, active in zip(state["stops"], state["on"], strict=True):
            moving[block] = active
        scaled = e.scale * g
        held = ((z <= e.lower) & (scaled <= 0)) | ((z >= e.upper) & (scaled >= 0))
        shift = np.zeros(e.size)
        for b, group in enumerate(groups):
            shift[group] = 1.0 / delta[b]
        if step_limit is not None:
            share = kept.setdefault("share", np.full(len(groups), step_limit))
            width = e.upper - e.lower
            width = np.where(width > 0, width, np.inf)
            sigma = np.zeros(len(groups))
            for b, group in enumerate(groups):
                for i in group:
                    if moving[i] and not held[i]:
                        sigma[b] = max(sigma[b], abs(scaled[i]) / (share[b] * width[i]))
                if sigma[b] > 0:
                    shift[group] = sigma[b]
        jacobian = np.asarray(e.jacobian(z), float)
        e.counts["jacobians"] += 1
        linear_on = [bool(np.any(moving[block])) for block in e.blocks]
        s = e.solve(
            np.diag(shift) - e.scale[:, None] * jacobian,
            held,
            np.where(held, 0.0, scaled),
            linear_on,
            **({} if step_limit is None else {"yields": sigma > 0}),
        )
        s = np.where(held, 0.0, s)
        if step_limit is not None:
            for b, group in enumerate(groups):
                if sigma[b] > 0 and np.sum(s[group] * g[group]) <= 0:
                    s[group] = np.where(held[group], 0.0, scaled[group] / sigma[b])
                longest = np.max(np.abs(s[group]) / (share[b] * width[group]))
                s[group] /= max(1.0, longest)
        new = np.where(moving, mid(e.lower, z + omega * s, e.upper), z)
        g_new = np.where(moving, e.g(new), g)
        if step_limit is not None:
            for b, group in enumerate(groups):
                if np.sum((new - z)[group] * g_new[group]) < 0:
                    share[b] /= 2
        old_r, new_r = np.abs(e.r(z, scaled)), np.abs(e.r(new, e.scale * g_new))
        for b, group in enumerate(groups):
            if not np.any(moving[group]):
                continue
            before, after = np.max(old_r[group]), np.max(new_r[group])
            if after == 0 and np.isinf(growth) and len(groups) > 1:
                continue
            delta[b] = max(
                delta[b] * (growth if after == 0 else min(growth, before / after)), dt_min
            )
        state["z"], state["g"] = new, g_new

    return step


def relax(e, z0, observeds, blocks, *, tolerance, maxiter, accept=False):
    """Return the iterate of `relax`, where each block's last pass began, and the passes.

    `observeds(z)` returns the capacity and, or `None`, the measure, the snaps and the stops.
    """
    e.counts["attempts"] += 1
    z = mid(e.lower, z0, e.upper)
    began, stopped = z.copy(), np.zeros(len(blocks), bool)
    old, fraction = np.zeros(e.size), np.zeros(e.size)
    for k in range(1, maxiter + 1):
        e.counts["iterations"] += 1
        g = e.g(z)
        capacity, measure, snap, stop = observeds(z)
        e.counts["observeds"] += 1
        on = np.zeros(e.size, bool)
        for b, block in enumerate(blocks):
            on[block] = not stopped[b]
        rate = np.where(((z <= e.lower) & (g < 0)) | ((z >= e.upper) & (g > 0)), 0.0, g)
        phi = rate.copy() if measure is None else np.array(measure, float)
        if not np.all(np.isfinite(rate[on]) & np.isfinite(phi[on])):
            raise Failed
        began[on] = z[on]
        if snap is not None:
            snaps = on & (snap != 0) & (z > e.lower)
            if np.any(snaps):
                z = np.where(snaps, e.lower, z)
                rate[snaps] = phi[snaps] = 0.0
                capacity, _, _, stop = observeds(z)
                e.counts["observeds"] += 1
        for b, block in enumerate(blocks):
            halts = stop is not None and np.any(stop[block] != 0)
            if halts or np.all(np.abs(phi[block]) <= tolerance):
                stopped[b] = True
        if np.all(stopped):
            return z, began, k
        for b, block in enumerate(blocks):
            for i in block if not stopped[b] else ():
                change = 0.0
                if k > 1 and phi[i] * old[i] > 0:
                    change = (abs(phi[i]) - abs(old[i])) / fraction[i]
                if change < 0:
                    alpha = min(3 * np.exp(max(change, -10)) * abs(phi[i]), 0.9)
                elif change > 0:
                    alpha = min(abs(phi[i]), 0.5)
                else:
                    alpha = min(abs(phi[i]) / 3, 0.5)
                old[i], fraction[i] = phi[i], alpha
                f, s = rate[i], 0.0
                if f > 0:
                    s = alpha * (capacity[i] / f) * f
                elif f < 0:
                    fills, empties = -capacity[i] / f, -(z[i] - e.lower[i]) / f
                    s = alpha * (empties if fills == 0 else min(fills, empties)) * f
                z[i] = mid(e.lower[i], z[i] + s, e.upper[i])
    if not accept:
        raise Failed
    return z, began, maxiter


def solved(equations, *args, **options):
    """Return what `attempt` does, with the unknowns at a bound set to it exactly."""
    z, g, iterations = attempt(equations, *args, **options)
    e, eps = equations, options["tolerance"]
    small = np.abs(g) <= eps
    lower = np.isfinite(e.lower) & ((z + g <= e.lower) | ((z - e.lower <= eps) & small))
    upper = ~lower & np.isfinite(e.upper) & ((z + g >= e.upper) | ((e.upper - z <= eps) & small))
    z = np.where(lower, e.lower, np.where(upper, e.upper, z))
    return z, iterations, (lower, upper, (lower | upper) & small)
