"""A whole run in plain Python, for schedules whose steps depend on the state.

It walks the schedule node by node and step by step over NumPy vectors, written from
spec/run-config.md §3.4 to §5 and spec/methods.md §3 to §12 and §18.3. It shares nothing with
the runtime but the node descriptions, the coefficient tables and the plain steps of the other
oracles.
"""

import math
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from earthsci_integrator.operators.interface import DenseLayout, ok
from earthsci_integrator.schedule import (
    LeafNode,
    MaximumLimit,
    SequenceNode,
    SubcycleNode,
    children,
)
from earthsci_integrator.tableau import tableau
from hand_built import plain_step
from plain_control import PlainController, plain_adaptive, plain_first_step, plain_norm
from plain_implicit import plain_one_stage, plain_sdirk_step
from plain_rosenbrock import plain_step as plain_rosenbrock_step
from plain_run import plain_steps
from plain_split import Term, slopes


class PlainFailure(Exception):
    """The run ends with a return code."""


class PlainUnstable(PlainFailure):
    """A step of a given size ended in a state that is not finite."""


@dataclass(frozen=True, eq=False)
class HeldTerm(Term):
    """An operator that lists observeds a leaf must hold for it."""

    held: tuple[str, ...] = ()
    states: int = 3
    """Those of the model, by all of which it has a derivative."""

    @property
    def layout(self):
        return DenseLayout(np.arange(self.states))

    def jac(self, u, p, t, forcing):
        rows = jax.jacfwd(lambda u: self(jnp, u, p, t, self.now_given))(u)
        return ok(jnp.zeros((u.size, u.size)).at[self.writes].set(rows))

    def ft(self, u, p, t, forcing):
        return ok(jax.jacfwd(lambda t: self(jnp, u, p, t, self.now_given))(t))


@dataclass(frozen=True)
class PlainMap:
    """A map in NumPy: `value(u, p, t, dt)` returns the new values of the states `writes`."""

    writes: np.ndarray
    value: object


@dataclass
class PlainRecord:
    """An invocation: its node, its interval, and what the tape says of it."""

    node: str
    t: float
    dt: float
    detail: dict = field(default_factory=dict)


def lands_on(t, h, stop):
    return h + 100 * math.ulp(max(abs(t), abs(stop))) >= stop - t


def fires(period, phase, t0, t1):
    """Return whether a firing `phase + k period`, k >= 0, lies in [t0, t1)."""
    k = max(math.floor((t0 - phase) / period) - 2, 0)
    while phase + k * period < t0:
        k += 1
    return phase + k * period < t1


class PlainSchedule:
    """A run. `limits` has the function `(u, p, t)` of each named step limit, and `solves` that
    of each algebraic operator, which returns its unknowns and the iterations it took."""

    def __init__(self, problem, config, *, maps=None, limits=None, solves=None):
        self.problem, self.config = problem, config
        self.maps, self.limits, self.solves = maps or {}, limits or {}, solves or {}
        self.u, self.p = np.array(problem.u0, dtype=float), np.array(problem.p, dtype=float)
        self.held, self.memory, self.fired = {}, {}, {}
        self.rejected_trials = 0
        self.records, self.errors = [], []
        self.accepted = self.rejected = self.rhs = 0
        self.floor = -math.inf  # the earliest time at which a map is evaluated
        self.macro = math.nan  # the size of the macro step, once it is known
        self.trial = None  # the values that each leaf holds over a trial
        self.start_rows, self.latest_rows = {}, {}
        """By the id of a solve that keeps its Jacobian, the rows that it starts with and those
        with the ones formed since (spec/methods.md §15.3)."""
        self.trials = []
        """The start, the end and the error of each trial of a subcycle."""

    def reads_at(self, t):
        """Called with the start of each step, and the time of each map, solve and limit, before
        what it evaluates. A problem with data that changes takes the data of that time."""

    # The run

    def run(self, t0, tf, outputs=(), stops=None):
        """Return the state at each output, which must be on macro-step boundaries."""
        self.start, step = t0, self.config.step
        stops = sorted({*(stops or ()), *outputs, tf})
        states, t, k = [], t0, 0
        while t < tf:
            if step.limits:
                before = len(self.records)
                lead = self.lead(self.config.schedule, step.after, t)
                stop = min(s for s in stops if s > t)
                h, reason, lands = self.limited(step.limits, step.resolution, t, stop, "tstop")
                end = stop if lands else t + h
                self.stamp(before, end - t)
                self.macro = end - t
                self.rest(self.config.schedule, step.after, lead, t, end)
            else:
                end, reason = t0 + (k + 1) * step.dt, "step.dt"
                if lands_on(t, step.dt, tf):
                    short = min(step.dt, tf - t) < step.dt - 100 * math.ulp(max(abs(t), abs(tf)))
                    end, reason = tf, "tstop" if short else "step.dt"
                # A boundary next to an output is the output.
                end = next((s for s in outputs if abs(s - end) <= 100 * math.ulp(s)), end)
                self.macro = end - t
                self.advance(self.config.schedule, t, end)
            self.records.append(PlainRecord("macro", t, end - t, {"reason": reason}))
            t, k = end, k + 1
            if t in outputs or t == tf:
                states.append(self.u.copy())
        return np.array(states)

    def limited(self, limits, resolution, a, stop, otherwise):
        """Return the step from `a` that the limits allow, its reason, and whether it lands."""
        least, name = self.limit(limits, resolution, a)
        distance = stop - a
        h, reason = (least, name) if least <= distance else (distance, otherwise)
        lands = lands_on(a, h, stop)
        if not lands and a + h == a:
            raise PlainFailure("DtLessThanMin")
        return (min(h, distance) if lands else h), reason, lands

    def limit(self, limits, resolution, a):
        self.reads_at(a)
        least, name = math.inf, None
        for entry in limits:
            if isinstance(entry, MaximumLimit):
                value, source = entry.seconds, "max"
            else:
                source = getattr(entry, "observed", None) or entry.name
                value = float(self.limits[source](self.u, self.p, a))
            if math.isnan(value):
                raise PlainFailure("DtNaN")
            if value <= 0:
                raise PlainFailure("DtLessThanMin")
            if value < least:
                least, name = value, source
        if resolution is not None and math.isfinite(least):
            least = max(resolution, resolution * math.floor(least / resolution))
        return least, name

    def stamp(self, first, dt):
        for record in self.records[first:]:
            record.dt = dt

    # The nodes

    def advance(self, node, a, b):
        getattr(self, "_" + type(node).__name__)(node, a, b)

    def lead(self, node, after, t):
        """Run the leading children up to `after` at `t`, and return the states between them."""
        states = [self.u.copy()]
        if after is not None:
            for child in node.children:
                self.advance(child, t, t)
                states.append(self.u.copy())
                if child.id == after:
                    break
        return states

    def rest(self, node, after, states, a, b):
        """Run what follows the leading children over [a, b]."""
        if after is None:
            self.advance(node, a, b)
            return
        for child in node.children[len(states) - 1 :]:
            self._child(node, child, states, a, b)

    def _child(self, node, child, states, a, b):
        ids = [each.id for each in node.children]
        for binding in getattr(child, "uses_increment", ()):
            source = ids.index(binding.source)
            for name, state in binding.states.items():
                (position,) = self.problem.layout.positions(state)
                self.p[self.problem.param_names.index(name)] = (
                    states[source + 1][position] - states[source][position]
                )
        self.advance(child, a, b)
        states.append(self.u.copy())

    def _SequenceNode(self, node, a, b):
        states = [self.u.copy()]
        for child in node.children:
            self._child(node, child, states, a, b)

    def _StrangNode(self, node, a, b):
        middle = a + (b - a) / 2
        for child in node.children[:-1]:
            self.advance(child, a, middle)
        self.advance(node.children[-1], a, b)
        for child in reversed(node.children[:-1]):
            self.advance(child, middle, b)

    def _EveryNode(self, node, a, b):
        fired = fires(node.period, node.phase, a, b)
        detail = {"fired": fired}
        if fired:
            start, before = self.fired.get(node.id, self.start), self.floor
            self.floor = max(before, a)
            self.advance(node.child, start, b)
            self.floor, self.fired[node.id] = before, b
            detail["interval"] = b - start
        self.records.append(PlainRecord(node.id, a, b - a, detail))

    def _MapNode(self, node, a, b):
        operator, t = self.maps[node.operator], max(a, self.floor)
        p = self.bound(node, b - a, b - a)
        self.reads_at(t)
        self.u[operator.writes] = operator.value(self.u.copy(), p, t, b - a)
        self.records.append(PlainRecord(node.id, a, b - a, {"eval_time": t}))

    def _SolveNode(self, node, a, b):
        self.reads_at(a)
        solve, kept = self.solves[node.operator], {}
        if getattr(node.method.iteration, "chord", None) == "subcycle":
            kept = {
                "start": self.start_rows.get(node.id, {}),
                "formed": self.latest_rows.setdefault(node.id, {}),
            }
        z, iterations = solve(self.u.copy(), self.p, a, **kept)
        self.u[self.problem.operators[node.operator].writes] = z
        self.records.append(PlainRecord(node.id, a, b - a, {"z": z, "iterations": iterations}))

    def _SubcycleNode(self, node, a, b):
        outer = self.start_rows, self.latest_rows
        self.start_rows, self.latest_rows = {}, {}
        self.substeps(node, a, b)
        self.start_rows, self.latest_rows = outer

    def hand_on(self):
        """Let the solves that follow start with what those before them formed."""
        self.start_rows = _copied_rows(self.latest_rows)

    def substeps(self, node, a, b):
        substeps, t = [], a
        if node.tolerance is not None:
            substeps = self.doubled(node, a, b)
        elif node.n is not None:
            size = (b - a) / node.n
            for i in range(node.n):
                end = b if i == node.n - 1 else a + (i + 1) * size
                self.advance(node.child, a + i * size, end)
                self.hand_on()
        else:
            while t != b:
                before = len(self.records)
                states = self.lead(node.child, node.after, t)
                h, reason, lands = self.limited(node.limits, node.resolution, t, b, "remaining")
                end = b if lands else t + h
                self.stamp(before, end - t)
                self.rest(node.child, node.after, states, t, end)
                self.hand_on()
                substeps.append((t, end - t, reason))
                t = end
        n = len(substeps) or node.n
        self.records.append(PlainRecord(node.id, a, b - a, {"n": n, "substeps": substeps}))

    # Step doubling

    def doubled(self, node, t0, t1):
        """Take substep pairs over [t0, t1] whose error `node.tolerance` bounds."""
        tolerance, child, after = node.tolerance, node.child, node.after
        body = child.children if isinstance(child, SequenceNode) else (child,)
        if after is not None:
            body = body[1 + [each.id for each in body].index(after) :]
        leaves = [each for part in body for each in _walk(part) if isinstance(each, LeafNode)]
        order = 1
        if list(body) == leaves and len(leaves) == 1:
            (leaf,) = leaves
            if not leaf.frozen and not set(leaf.freeze) - set(tolerance.hold):
                order = tableau(leaf.alg).order
        writes = np.unique(np.concatenate([self.positions(leaf) for leaf in leaves]))
        names = self.variables()
        counted = np.array([names[j] not in tolerance.uncontrolled for j in writes])
        abstol = np.broadcast_to(tolerance.abstol, writes.shape)
        a, proposal, substeps = t0, tolerance.first_step, []
        while a != t1:
            before = len(self.records)
            states = self.lead(child, after, a)
            self.hand_on()
            stamped = len(self.records)
            most = t1 - a
            if node.limits:
                most = min(most, self.limit(node.limits, node.resolution, a)[0])
            start = self._saved()
            if proposal is None:
                proposal = self.first_pair(leaves, writes[counted], abstol[counted], tolerance.reltol, order, a, most)  # fmt: skip
            if a == t0 and not a < a + (a + min(proposal, most) - a) / 2 < a + min(proposal, most):
                proposal = most
            h, rejected_end, unstable = min(proposal, most), None, None
            while True:
                b = t1 if rejected_end is None and lands_on(a, h, t1) else a + h
                m = a + (b - a) / 2
                if not a < m < b or (rejected_end is not None and b >= rejected_end):
                    raise unstable or PlainFailure("DtLessThanMin")
                self.trial, unstable = {}, None
                try:
                    self.rest(child, after, list(states), a, b)
                    whole = self.u[writes]
                    self._restored(start)
                    self.rest(child, after, list(states), a, m)
                    middle = len(self.records)
                    between = self.lead(child, after, m)
                    self.stamp(middle, b - m)
                    self.rest(child, after, between, m, b)
                    halves = self.u[writes]
                    error = plain_norm(
                        halves - whole, start[0][writes], halves, abstol, tolerance.reltol, counted
                    )
                except PlainUnstable as failure:
                    unstable, error = failure, math.nan
                self.trial = None
                self.trials.append((a, b, error))
                if math.isfinite(error):
                    self.errors.append(error)
                    q = max(1 / 10, min(1 / 0.2, error ** (1 / (order + 1)) / 0.9))
                    q = 1 / 10 if error == 0 else q
                    proposal = (b - a) / q
                else:
                    proposal = (b - a) * 0.2
                if error <= 1:
                    break
                self._restored(start)
                self.rejected_trials += 1
                rejected_end, h = b, min(proposal, most)
            self.hand_on()
            for record in self.records[before:stamped]:
                record.dt = b - a
            substeps += [(a, m - a, "tolerance"), (m, b - m, "tolerance")]
            a = b
        return substeps

    def first_pair(self, leaves, elements, abstol, reltol, order, a, most):
        """Return the size of the first pair of a subcycle (spec/methods.md §18.3)."""
        base = self.u.copy()
        self.trial = {}
        steps = [_Step(self, leaf, most, most) for leaf in leaves]
        for step in steps:
            step.begin(base, a, most)
        self.trial = None

        def f(x, t):
            u = base.copy()
            u[elements] = x
            total = np.zeros_like(u)
            for step in steps:
                total += step.rhs(u, t)
            return total[elements]

        size, calls = plain_first_step(
            f, base[elements], a, order, abstol, reltol, 0.0, most, small=1e-6 * most
        )
        self.rhs += calls * len(leaves)
        b = a + size
        return size if a < a + (b - a) / 2 < b else most

    def _saved(self):
        counts = self.accepted, self.rejected
        return (self.u.copy(), self.p.copy(), len(self.records), dict(self.held),
                {k: (s, _copied(c)) for k, (s, c) in self.memory.items()}, counts)  # fmt: skip

    def _restored(self, saved):
        u, p, records, held, memory, counts = saved
        self.u, self.p, self.held = u.copy(), p.copy(), dict(held)
        self.memory = {k: (s, _copied(c)) for k, (s, c) in memory.items()}
        self.accepted, self.rejected = counts
        self.latest_rows = _copied_rows(self.start_rows)
        del self.records[records:]

    # The leaves

    def positions(self, leaf):
        return np.unique(np.concatenate([self.problem.operators[n].writes for n in leaf.evaluated]))

    def variables(self):
        """Return the name of the variable of each degree of freedom."""
        names = {}
        for variable in self.problem.layout.variables:
            names |= dict.fromkeys(
                self.problem.layout.positions(variable.name).tolist(), variable.name
            )
        return names

    def bound(self, node, h, dt):
        p, sizes = self.p.copy(), {"leaf": h, "node": dt, "macro": self.macro}
        for name, kind in node.bind_dt.items():
            p[self.problem.param_names.index(name)] = sizes[kind]
        return p

    def _LeafNode(self, leaf, a, b):
        step = _Step(self, leaf, None, b - a)
        own = self.positions(leaf)
        if leaf.dt is None:
            steps, rejected, clips = self._chosen(leaf, step, own, a, b)
        else:
            steps, rejected, clips = plain_steps(leaf.dt, a, b)[0], 0, []
            previous, last = None, None
            for k, (t, h) in enumerate(steps):
                step.begin(self.u, t, h)
                reusable = (
                    last is not None
                    and not step.changes
                    and ("leaf" not in leaf.bind_dt.values() or last == h)
                )
                new = step.take(self.u[own], t, h, previous)
                self.rhs += new.rhs - (reusable and tableau(leaf.alg).first_same_as_last)
                step.accept()
                previous, last = (self.u[own].copy(), t), h
                values = new.u
                if not np.all(np.isfinite(values)):
                    raise PlainUnstable("Unstable")
                negative = np.flatnonzero((values < 0) & self._bounded(leaf, own))
                if negative.size:
                    if leaf.domain.on_violation == "reject":
                        raise PlainFailure("DomainViolation")
                    values, last = values.copy(), None
                    values[negative] = 0.0
                    clips.append((k, tuple(negative.tolist())))
                self.u[own] = values
        self.accepted += len(steps)
        self.rejected += rejected
        self.records.append(
            PlainRecord(leaf.id, a, b - a, {"steps": steps, "rejected": rejected, "clips": clips})
        )

    def _bounded(self, leaf, own):
        names = self.variables()
        wanted = leaf.domain.nonnegative
        return np.array([wanted == "all" or names[j] in wanted for j in own])

    def _chosen(self, leaf, step, own, a, b):
        size, control = self.memory.get(leaf.id, (None, None))
        options, family = leaf.control, tableau(leaf.alg).family
        implicit = None
        if family not in ("explicit_rk", "rosenbrock"):

            def implicit(u, t, h, previous):
                return step.take(u, t, h, previous, adaptive=True)

        run = plain_adaptive(
            leaf.alg, step.f, self.u[own], a, [b], controller=options.controller,
            abstol=options.abstol, reltol=options.reltol, dt0=options.dt0, dtmax=options.dtmax,
            clip=leaf.domain.on_violation == "clip", nonnegative=bool(leaf.domain.nonnegative),
            jac=step.jac, ft=step.ft, implicit=implicit, size=size, control=control,
            begin=lambda u, t, h: step.begin(step.whole(u), t, h), accept=step.accept,
            afresh=step.changes,
        )  # fmt: skip
        if run.code != "Success":
            raise PlainFailure(run.code)
        self.memory[leaf.id] = run.size, run.control
        self.errors += run.errors
        self.rhs += run.rhs
        self.u[own] = run.states[-1]
        return [step[:2] for step in run.steps], run.rejected, run.clips


def _copied_rows(kept):
    return {name: dict(rows) for name, rows in kept.items()}


def _copied(control):
    copy = PlainController(control.kind, control.table)
    copy.__dict__.update(control.__dict__)
    return copy


def _walk(node):
    yield node
    for child in children(node):
        yield from _walk(child)


@dataclass
class _Taken:
    u: np.ndarray
    rhs: int


class _Step:
    """What a leaf evaluates at the start of a step, and its right-hand side in the step."""

    def __init__(self, run, leaf, h, dt):
        self.run, self.leaf, self.dt = run, leaf, dt
        self.own = run.positions(leaf)
        self.names = {
            name: [
                o
                for o in run.problem.operators[name].observeds
                if o in leaf.freeze or o in run.problem.operators[name].held or self._in_trial(o)
            ]
            for name in leaf.evaluated
        }
        self.changes = bool(leaf.frozen) or any(self.names.values())

    def _in_trial(self, name):
        if self.run.trial is None:
            return False
        return any(
            isinstance(node, SubcycleNode)
            and node.tolerance is not None
            and name in node.tolerance.hold
            for node in _walk(self.run.config.schedule)
        )

    def whole(self, x):
        u = self.run.u.copy() if x.dtype != complex else self.run.u.astype(complex)
        u[self.own] = x
        return u

    def begin(self, u, t, h):
        """Evaluate what is held in a step of size `h` from the model state `u` at `t`."""
        run = self.run
        run.reads_at(t)
        self.p = run.bound(self.leaf, h, self.dt)
        self.given, self.pending = {}, {}
        for name, observeds in self.names.items():
            sampled = run.problem.operators[name].sample(observeds, u, self.p, t, ()).values
            given = {o: np.asarray(value) for o, value in sampled.items()}
            for o in observeds:
                if self._in_trial(o):
                    given[o] = run.trial.setdefault((self.leaf.id, o), given[o])
            self.given[name] = given
        self.added = np.zeros(u.size)
        for entry in self.leaf.frozen:
            operator, key = run.problem.operators[entry.operator], (self.leaf.id, entry.operator)
            value = run.held.get(key)
            if entry.period is None or value is None or fires(entry.period, entry.phase, t, t + h):
                value = np.asarray(operator(np, u, self.p, t, self.given[entry.operator]))
            if entry.period is not None:
                self.pending[key] = value
            self.added[operator.writes] += value

    def accept(self):
        self.run.held.update(self.pending)

    def sum(self, u, t, names, added=True):
        total = np.zeros(u.size, u.dtype)
        for name in names:
            operator = self.run.problem.operators[name]
            total[operator.writes] += operator(np, u, self.p, t, self.given[name])
        return total + self.added if added else total

    def rhs(self, u, t):
        return self.sum(u, t, self.leaf.operators)

    def f(self, x, t):
        return self.rhs(self.whole(x), t)[self.own]

    def jac(self, x, t, names=None):
        names = names or self.leaf.operators
        return slopes(lambda x: self.sum(self.whole(x), t, names)[self.own], x)

    def ft(self, x, t):
        return np.imag(self.rhs(self.whole(x.astype(complex)), t + 1e-30j)[self.own]) / 1e-30

    def take(self, x, t, h, previous, adaptive=False):
        """Return the step from the leaf's states `x`."""
        leaf, own, tab = self.leaf, self.own, tableau(self.leaf.alg)
        control = leaf.control
        tolerances = np.broadcast_to(control.abstol, x.shape), control.reltol
        if tab.family == "explicit_rk":
            ends = leaf.alg in ("ForwardEuler", "Heun", "RK4") and not leaf.takes_one_step
            return _Taken(plain_step(tab, self.f, x, t, h)[0], tab.stages + ends)
        if tab.family == "rosenbrock":
            ends = tab.first_same_as_last and not leaf.takes_one_step
            calls = tab.stages - sum(tab.repeated_stages) + ends
            return _Taken(plain_rosenbrock_step(tab, self.f, self.jac, self.ft, x, t, h).u, calls)
        if leaf.alg in ("Theta", "IMEXEuler"):
            names, theta = leaf.operators, 1.0 if leaf.theta is None else leaf.theta
            explicit = (lambda x, t: h * (1 - theta) * self.f(x, t)) if theta < 1 else None
            added = True
            if leaf.imex is not None:
                names, added = leaf.imex.implicit, False

                def explicit(x, t):
                    return h * self.sum(self.whole(x), t, leaf.imex.explicit)[own]

            def implicit(x, t):
                return self.sum(self.whole(x), t, names, added)[own]

            return plain_one_stage(
                explicit, implicit, lambda x, t: self.jac(x, t, names), x, t, h, tolerances, theta
            )
        return plain_sdirk_step(tab, self.f, self.jac, x, t, h, tolerances, adaptive, previous)


def assert_same_run(result, plain, *, state_rtol, time_rtol=1e-12):
    """Compare a run's counts and tape with those of the plain one, record by record."""
    from earthsci_integrator.host.tape import (
        EveryRecord,
        LeafRecord,
        MacroRecord,
        MapRecord,
        SolveRecord,
        SubcycleRecord,
    )

    # No decision is one of the last bits. The first step of BackwardEuler has the error 1.
    assert all(abs(error - 1.0) > 1e-6 for error in plain.errors if error != 1.0)
    assert (result.accepted, result.rejected) == (plain.accepted, plain.rejected)
    assert result.rhs_calls == plain.rhs
    largest = max(abs(record.t) + record.dt for record in plain.records)
    close = {"rtol": time_rtol, "atol": time_rtol * largest}
    records = result.tape.records
    assert len(records) == len(plain.records)
    for made, expected in zip(records, plain.records, strict=True):
        name = "macro" if isinstance(made, MacroRecord) else made.path.split("/")[1].split("#")[0]
        assert name == expected.node
        np.testing.assert_allclose((made.t, made.dt), (expected.t, expected.dt), **close)
        detail = expected.detail
        match made:
            case LeafRecord():
                np.testing.assert_allclose(made.steps, detail["steps"], **close)
                assert (made.rejected, made.clips) == (detail["rejected"], tuple(detail["clips"]))
            case MacroRecord():
                assert made.reason == detail["reason"]
            case MapRecord():
                time = made.t if made.eval_time is None else made.eval_time
                np.testing.assert_allclose(time, detail["eval_time"], **close)
            case EveryRecord():
                assert made.fired == detail["fired"]
                if made.fired:
                    np.testing.assert_allclose(made.interval, detail["interval"], **close)
            case SolveRecord():
                np.testing.assert_allclose(made.z, detail["z"], rtol=state_rtol)
                assert made.iterations == detail["iterations"]
            case SubcycleRecord():
                assert made.n == detail["n"]
                if detail["substeps"]:
                    *numbers, reasons = zip(*detail["substeps"], strict=True)
                    t, h, made_reasons = zip(*made.substeps, strict=True)
                    np.testing.assert_allclose([t, h], numbers, **close)
                    assert made_reasons == reasons
    np.testing.assert_allclose(result.final_state, plain.u, rtol=state_rtol)
