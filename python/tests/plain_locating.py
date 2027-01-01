"""Located regime switches in plain Python, written from spec/methods.md §18.6 alone.

`PlainLocating` is a `PlainSchedule` whose subcycles with `tolerance.locate` end their substeps at
the switches of the regimes. It keeps no state of a search but the sizes tried.
"""

import math
from itertools import pairwise

import numpy as np

from earthsci_integrator.schedule import LeafNode, SequenceNode
from earthsci_integrator.tableau import tableau
from plain_control import plain_norm
from plain_schedule import (
    PlainFailure,
    PlainSchedule,
    PlainUnstable,
    _copied_rows,
    _walk,
    lands_on,
)

SHARE = 1e-8


def spacing(a, h):
    return math.ulp(max(abs(a), abs(a + h)))


def usable(phi, switched):
    return math.isfinite(phi) and (phi < 0 if switched else phi > 0)


def tolerances(a, h, reltol):
    """Return the location tolerance and the fine one."""
    least = 4 * spacing(a, h)
    coarse = max(least, reltol * h)
    return coarse, min(coarse, max(least, min(100 * spacing(a, h), SHARE * h)))


def plain_location(h, coarse, fine, attempt, past, phi_start, phi_end, monitored, several):
    """Return the bracket of the smallest size that has switched, and the sizes tried.

    `attempt(x)` returns whether a run of size x has switched, its phi, and whether it shows
    `several` switches. `past(hi)` returns whether a run a margin past `hi` does, with that of
    size `hi`.
    """
    unswitched, switched = [(0.0, phi_start)], [(h, phi_end)]
    widths, misled, tried = [h], False, []
    tol, starts, near = coarse, not monitored, False
    while True:
        lo, hi = unswitched[-1][0], switched[-1][0]
        if hi - lo <= (tol if several or near else coarse):
            if hi - lo <= fine:
                break
            if not several:
                near = past(hi)
                if not near:
                    break
            tol, starts = fine, lo == 0
        if len(tried) == 200:
            break
        halved = len(tried) < 2 or widths[-1] <= widths[-3] / 2
        x = None
        if starts:
            x = tol
        elif not monitored and len(tried) == 1 and lo > 0:
            x = h - tol
        elif monitored and not misled and halved:
            x = secant(unswitched, switched, tol)
        if x is None:
            x = math.sqrt(lo * hi) if lo > 0 and hi > 4 * lo else (lo + hi) / 2
        x = min(max(x, lo + tol / 4), hi - tol / 4)
        has_switched, phi, more = attempt(x)
        tried.append(x)
        starts, several = False, more if has_switched else several
        misled |= monitored and math.isfinite(phi) and (phi > 0 if has_switched else phi < 0)
        (switched if has_switched else unswitched).append((x, phi))
        widths.append(switched[-1][0] - unswitched[-1][0])
    return unswitched[-1][0], switched[-1][0], tried


def secant(unswitched, switched, tol):
    ends = [(side, other, side is switched) for side, other in ((unswitched, switched), (switched, unswitched))]  # fmt: skip
    ends = [end for end in ends if usable(end[0][-1][1], end[2])]
    if not ends:
        return None
    side, other, is_switched = min(ends, key=lambda end: abs(end[0][-1][1]))
    (b, phi_b), (c, phi_c) = side[-1], other[-1]
    earlier = [point for point in side[:-1] if usable(point[1], is_switched)]
    if earlier:
        a, phi_a = earlier[-1]
    elif usable(phi_c, not is_switched):
        a, phi_a = c, phi_c
    else:
        return None
    if phi_b == phi_a:
        return None
    x = b - phi_b * (b - a) / (phi_b - phi_a)
    toward = math.copysign(1.0, c - b)
    if not (toward * (x - b) > 0 and toward * (c - x) >= 0):
        return None
    if abs(x - b) < tol / 2:
        x = b + toward * tol / 2
    if toward * (c - x) < tol / 2:
        x = c - toward * tol / 2
    return x


def differ(a, b):
    """Return which elements are not the same, bit for bit."""
    return np.asarray(a, float).view(np.int64) != np.asarray(b, float).view(np.int64)


class PlainLocating(PlainSchedule):
    """A run. `switching` has the function `(u, p, t)` of each node's switching document, which
    returns its entries: the regimes, then the switching functions."""

    def __init__(self, *args, switching, **options):
        super().__init__(*args, **options)
        self.switching = switching
        self.events, self.sizes = [], []
        """The start, the end and the regimes left and entered of each event, and the sizes
        tried to locate it."""
        self.slides = self.margins = self.quartered = 0
        self.iterate_rhs = set()
        """The evaluations of the right-hand side that a size tried has taken."""

    def doubled(self, node, t0, t1):
        if not node.tolerance.locate:
            return super().doubled(node, t0, t1)
        return _Invocation(self, node, t1).run(t0)


class _Invocation:
    def __init__(self, run, node, t1):
        self.all, self.node, self.t1 = run, node, t1
        self.tolerance = tolerance = node.tolerance
        child = node.child
        body = child.children if isinstance(child, SequenceNode) else (child,)
        if node.after is not None:
            body = body[1 + [each.id for each in body].index(node.after) :]
        self.leaves = [e for part in body for e in _walk(part) if isinstance(e, LeafNode)]
        self.order = 1
        if list(body) == self.leaves and len(self.leaves) == 1:
            (leaf,) = self.leaves
            if not leaf.frozen and not set(leaf.freeze) - set(tolerance.hold):
                self.order = tableau(leaf.alg).order
        self.writes = np.unique(np.concatenate([run.positions(leaf) for leaf in self.leaves]))
        names = run.variables()
        self.counted = np.array([names[j] not in tolerance.uncontrolled for j in self.writes])
        self.abstol = np.broadcast_to(tolerance.abstol, self.writes.shape)
        self.live = self.unstable = None

    # The regimes

    def regimes_at(self, t):
        entries = self.all.switching[self.node.id](self.all.u.copy(), self.all.p, t)
        return [np.atleast_1d(np.asarray(entry, float)) for entry in entries]

    def changes(self, a, b):
        """Return the numbers of the regimes that differ at a compared element."""
        count = len(self.tolerance.locate)
        return {k for k in range(count) if np.any(differ(a[k], b[k]) & self.live[k])}

    def functions_of(self, k):
        count, name = len(self.tolerance.locate), self.tolerance.locate[k]
        return [count + j for j, own in enumerate(self.tolerance.switching) if own == name]

    def leave_out_repeats(self, event, start, now):
        for k in range(len(self.tolerance.locate)):
            repeated = differ(start[k], now[k]) & differ(event[0][k], event[1][k]) & self.live[k]
            for entry in (k, *self.functions_of(k)):
                if self.live[entry].size == repeated.size:
                    self.live[entry] = self.live[entry] & ~repeated

    # The runs

    def back(self):
        self.all._restored(self.start)

    def lead(self, t):
        return self.all.lead(self.node.child, self.node.after, t)

    def rest(self, states, a, b):
        self.all.rest(self.node.child, self.node.after, list(states), a, b)

    def held(self):
        """Return the holds at the start of a run: the leaves have the regimes."""
        return {
            (leaf.id, name): self.regimes[k]
            for leaf in self.leaves
            for k, name in enumerate(self.tolerance.locate)
        }

    def halves(self, b, m):
        """Advance over [a, b] in two halves, and return the regimes in the middle."""
        self.rest(self.states, self.a, m)
        first = len(self.all.records)
        between = self.lead(m)
        self.all.stamp(first, b - m)
        middle = self.regimes_at(m)
        self.rest(between, m, b)
        return middle

    def looked_at(self, x):
        """Return the regimes at the middle and the end of a run of size `x`."""
        self.all.trial = self.held()
        middle = self.halves(self.a + x, self.a + x / 2)
        self.all.trial = None
        self.lead(self.a + x)
        end = self.regimes_at(self.a + x)
        self.back()
        return middle, end

    def error_of(self, difference, halves):
        error = plain_norm(
            difference, self.start[0][self.writes], halves, self.abstol, self.tolerance.reltol,
            self.counted,
        )  # fmt: skip
        if math.isfinite(error):
            self.all.errors.append(error)
        return error

    def shorter(self, size, error):
        if not math.isfinite(error):
            return size * 0.2
        q = error ** (1 / (self.order + 1)) / 0.9
        return size / max(1 / 10, min(1 / 0.2, q))

    def run(self, t0):
        run, node, substeps = self.all, self.node, []
        self.a, proposal, event = t0, self.tolerance.first_step, None
        while self.a != self.t1:
            a, before = self.a, len(run.records)
            self.states = self.lead(a)
            stamped = len(run.records)
            self.regimes = self.regimes_at(a) if event is None else event[1]
            if self.live is None:
                self.live = [np.ones(each.shape, bool) for each in self.regimes]
            most = self.t1 - a
            if node.limits:
                most = min(most, run.limit(node.limits, node.resolution, a)[0])
            # What the nodes at the end of the last trial formed is handed on with the rest.
            run.hand_on()
            self.start = run._saved()
            is_first = a == t0
            if proposal is None:
                counted = self.writes[self.counted], self.abstol[self.counted]
                proposal = run.first_pair(
                    self.leaves, *counted, self.tolerance.reltol, self.order, a, most
                )
            h = min(proposal, most)
            if is_first:
                self.enter(h)
            m, b, proposal, event = self.pair(h, most, event)
            for record in run.records[before:stamped]:
                record.dt = b - a
            substeps += [(a, m - a, "tolerance"), (m, b - m, "tolerance")]
            self.a = b
        return substeps

    def enter(self, h):
        a, count = self.a, len(self.tolerance.locate)
        delta = max(SHARE * h, 4 * spacing(a, h))
        zero = any(np.any((g == 0) & live) for g, live in zip(self.regimes[count:], self.live[count:], strict=True))  # fmt: skip
        if not zero or not a + delta < a + h:
            return
        self.all.trial = self.held()
        self.rest(self.states, a, a + delta)
        self.all.trial = None
        self.lead(a + delta)
        entered = self.regimes_at(a + delta)
        self.back()
        if self.changes(self.regimes, entered):
            self.regimes = entered
            self.give_up()

    def give_up(self):
        """Let each solve form its own Jacobian: the equations have switched."""
        self.all.start_rows, self.all.latest_rows = {}, {}

    def trial(self, b, rejected_end):
        """Return the error of a trial to `b`, its middle and the regimes there, and what the
        test before a switch needs. The two halves remain."""
        run, a = self.all, self.a
        m = a + (b - a) / 2
        if not a < m < b or (rejected_end is not None and b >= rejected_end):
            raise self.unstable or PlainFailure("DtLessThanMin")
        run.trial = self.held()
        self.rest(self.states, a, b)
        one, whole = run.u[self.writes], (run.u.copy(), run.p.copy())
        self.back()
        middle = self.halves(b, m)
        run.trial = None
        halves = run.u[self.writes]
        error = self.error_of(halves - one, halves)
        run.trials.append((a, b, error))
        return error, m, middle, whole

    def crosses_several(self, *states):
        """Return whether more than one threshold is between the start and any of the states."""
        start = self.regimes
        changed = [
            (k, i)
            for k in range(len(self.tolerance.locate))
            for i in np.flatnonzero(self.live[k])
            if any(differ(start[k], state[k])[i] for state in states)
        ]
        if len(changed) != 1:
            return len(changed) > 1
        ((k, i),) = changed

        def passed(j, e):
            before, after = start[j][e], [state[j][e] for state in states]
            return self.live[j][e] and any(
                (x > 0, x < 0) != (before > 0, before < 0) for x in after
            )

        def crossed(j):
            same = start[j].size == start[k].size
            return any(passed(j, e) for e in ([i] if same else range(start[j].size)))

        return sum(map(crossed, self.functions_of(k))) > 1

    def pair(self, h, most, event):
        """Return the middle and the end of the next pair, the size proposed after it, and the
        regimes left and entered if it ends at a switch."""
        run, a, rejected_end = self.all, self.a, None
        while True:
            b = self.t1 if rejected_end is None and lands_on(a, h, self.t1) else a + h
            unstable = None
            try:
                error, m, middle, _ = self.trial(b, rejected_end)
            except PlainUnstable as failure:
                unstable, error = failure, math.nan
            if error <= 1:
                after, formed = run._saved(), _copied_rows(run.latest_rows)
                self.lead(b)
                end = self.regimes_at(b)
                run._restored(after)
                run.latest_rows = formed
                both = self.changes(self.regimes, middle) | self.changes(self.regimes, end)
                if event is not None:
                    self.leave_out_repeats(event, self.regimes, end)
                    self.leave_out_repeats(event, self.regimes, middle)
                changed = self.changes(self.regimes, middle) | self.changes(self.regimes, end)
                if not changed:
                    self.all.slides += bool(both)
                    return m, b, self.shorter(b - a, error), None
                self.back()
                lo, stop, entered = self.locate(b, changed, middle, end)
                b = a + lo
                try:
                    error = self.error_before(b, rejected_end) if a < a + lo / 2 < b else 0.0
                    if error <= 1:
                        b = stop
                        m = a + (b - a) / 2
                        run.trial = self.held()
                        self.halves(b, m)
                        run.trial = None
                except PlainUnstable as failure:
                    unstable, error = failure, math.nan
                if error <= 1:
                    halves = run.u[self.writes]
                    error = 0.0 if np.all(np.isfinite(halves)) else math.nan
                    if error == 0.0:
                        run.events.append((a, b, self.regimes, entered))
                        self.give_up()
                        return m, b, self.crossed_size, (self.regimes, entered)
            self.back()
            run.trial, self.unstable = None, unstable
            run.rejected_trials += 1
            rejected_end, h = b, min(self.shorter(b - a, error), most)

    def locate(self, b, changed, middle, end):
        """Return the size before the switch, where the event ends, and the regimes there."""
        a, h, run, start = self.a, b - self.a, self.all, self.regimes
        self.crossed_size = h
        monitors = []
        for k in sorted(changed):
            for j in self.functions_of(k):
                for i, g in enumerate(start[j]):
                    sign = 0.0 if math.isnan(g) else float(np.sign(g))
                    crosses = sign * middle[j][i] < 0 or sign * end[j][i] < 0
                    if self.live[j][i] and sign and crosses:
                        monitors.append((j, i, sign))

        def phi(*states):
            values = [sign * state[j][i] for state in states for j, i, sign in monitors]
            return math.nan if any(map(math.isnan, values)) else min(values, default=math.inf)

        seen, beyond = {h: (middle, end)}, {}

        def attempt(x):
            before = run.rhs
            middle, end = seen[x] = self.looked_at(x)
            run.iterate_rhs.add(run.rhs - before)
            switched = bool(self.changes(start, middle) or self.changes(start, end))
            return switched, phi(middle, end), self.crosses_several(middle, end)

        coarse, fine = tolerances(a, h, self.tolerance.reltol)

        def past(hi):
            """Return whether the regimes a margin past `hi` show several switches."""
            x = min(h, hi + max(SHARE * h, fine))
            beyond[hi] = x, self.looked_at(x)[1] if x < h else end
            return self.crosses_several(*seen[hi], beyond[hi][1])

        lo, hi, tried = plain_location(
            h, coarse, fine, attempt, past, phi(start), phi(middle, end), bool(monitors),
            self.crosses_several(middle, end),
        )  # fmt: skip
        if hi not in beyond:
            past(hi)
        if hi - lo > coarse:
            raise PlainFailure("LocationFailure")
        x, there = beyond.pop(hi)
        run.margins += x < h
        # A run past a switch after which the search went on is one of its sizes.
        run.sizes.append(tried + [x for x, _ in beyond.values() if x < h])
        if not self.changes(start, there):
            x, there = hi, seen[hi][1]
        return lo, b if x == h else a + x, there

    def error_before(self, b, rejected_end):
        """Return the error of a trial that ends just before a switch, which is discarded."""
        run, a = self.all, self.a
        error, m, _, whole = self.trial(b, rejected_end)
        halves = run.u[self.writes]
        self.back()
        if math.isfinite(error) and error > 1:
            quarters, rhs = None, run.rhs
            try:
                run.u, run.p = whole
                self.lead(b)
                if self.changes(self.regimes, self.regimes_at(b)):
                    quarters = self.quarters([a, a + (m - a) / 2, m, m + (b - m) / 2, b])
            except PlainFailure:
                pass
            run.trial, run.rhs = None, rhs
            self.back()
            if quarters is not None:
                run.quartered += 1
                error = 2 * self.error_of(halves - quarters, halves)
        return error

    def quarters(self, times):
        """Return the states after four steps, or `None` if one ends past a switch."""
        self.back()
        states = self.states
        self.all.trial = self.held()
        for a, b in pairwise(times):
            if not a < b:
                return None
            self.rest(states, a, b)
            after = self.all.u[self.writes]
            states = self.lead(b)
            if self.changes(self.regimes, self.regimes_at(b)):
                return None
        return after
