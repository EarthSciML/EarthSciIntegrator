"""The `split_explicit` step in plain Python, written from spec/methods.md §17.

It goes stage by stage and substep by substep over NumPy vectors, and shares nothing with
the runtime but the node's description and the plain steps of the implicit methods.

A `Term` here is an operator given as one formula for both sides: `value(xp, u, p, t, o)`,
where `o(name)` is the value of an observed, either one that was given to the operator or the
one at `u`. Observeds are formulas of the same kind.
"""

from dataclasses import dataclass, field, replace

import jax
import jax.numpy as jnp
import numpy as np

from earthsci_integrator.operators.interface import DenseLayout, Samples, no_document_fault, ok
from plain_implicit import plain_one_stage


def look_up(xp, observeds, given, u, p, t):
    """Return the function `o` of a formula."""

    def value(name):
        if name in given:
            return given[name]
        return observeds[name](xp, u, p, t, value)

    return value


@dataclass(frozen=True, eq=False)
class Term:
    """An operator of the tests, with dense Jacobians by automatic differentiation."""

    name: str
    writes: np.ndarray
    value: object
    reads: np.ndarray | None = None
    formulas: dict = field(default_factory=dict)
    """Every observed of the model."""
    observeds: tuple[str, ...] = ()
    """Those the operator reads."""
    now_given: dict = field(default_factory=dict)
    depends_on_t = True
    linear_in_u = False

    @property
    def layout(self):
        return DenseLayout(self.writes)

    def __call__(self, xp, u, p, t, given):
        return self.value(xp, u, p, t, look_up(xp, self.formulas, given, u, p, t))

    def rhs(self, u, p, t, forcing):
        return ok(self(jnp, u, p, t, self.now_given))

    def jac(self, u, p, t, forcing):
        whole = jax.jacfwd(lambda u: self(jnp, u, p, t, self.now_given))(u)
        return ok(whole[:, self.writes])

    def sample(self, names, u, p, t, forcing):
        o = look_up(jnp, self.formulas, self.now_given, u, p, t)
        return Samples({name: o(name) for name in names}, no_document_fault())

    def given(self, values):
        return replace(self, now_given={**self.now_given, **values})


def slopes(function, u, step=1e-30):
    """Return the Jacobian of a polynomial formula, exact to rounding (a complex step)."""
    columns = []
    for j in range(u.size):
        shifted = u.astype(complex)
        shifted[j] += 1j * step
        columns.append(np.imag(function(shifted)) / step)
    return np.stack(columns, axis=1)


@dataclass
class PlainWork:
    rhs: int = 0
    jacobians: int = 0
    newton_solves: int = 0
    newton_iterations: int = 0


class PlainSplit:
    """The steps of one node over a problem whose operators are `Term`s."""

    def __init__(self, node, problem):
        self.node, self.problem = node, problem
        self.held = {}  # the tendencies of frozen operators with a period
        self.work = PlainWork()
        self.substeps = []
        """The start and the end of every substep."""

    def parameters(self, bindings, h):
        p = np.array(self.problem.p)
        for name, kind in bindings.items():
            p[self.problem.param_names.index(name)] = self.macro if kind == "macro" else h
        return p

    def total(self, names, u, t, h=0.0, bindings=None, given=None):
        """Return the sum of operators over the whole state."""
        result = np.zeros_like(u)
        for name in names:
            operator = self.problem.operators[name]
            p = self.parameters((bindings or {}).get(name, {}), h)
            result[operator.writes] += operator(np, u, p, t, (given or {}).get(name, {}))
        self.work.rhs += bool(names)
        return result

    def sample(self, name, listed, u, t, h, bindings=None, given=None):
        """Return the observeds of a list that one operator reads."""
        operator = self.problem.operators[name]
        p = self.parameters((bindings or {}).get(name, {}), h)
        o = look_up(np, operator.formulas, given or {}, u, p, t)
        return {key: np.array(o(key)) for key in listed if key in operator.observeds}

    def frozen(self, y0, t0, t1):
        result = np.zeros_like(y0)
        for entry in self.node.frozen:
            operator = self.problem.operators[entry.operator]
            fires = True
            if entry.period is not None and entry.operator in self.held:
                k, times = 0, []
                while (time := entry.phase + k * entry.period) < t1:
                    times.append(time)
                    k += 1
                fires = any(time >= t0 for time in times)
            if fires:
                self.held[entry.operator] = operator(np, y0, self.problem.p, t0, {})
            result[operator.writes] += self.held[entry.operator]
        return result

    def step(self, y0, t0, t1, macro=None):
        node, problem = self.node, self.problem
        whole = t1 - t0
        self.macro = whole if macro is None else macro
        scalar_bindings = {
            name: {**node.bind_dt, **node.scalar_bind_dt.get(name, {})}
            for name in node.scalar + node.scalar_last
        }
        after = {entry.operator: entry for entry in node.implicit_after}
        samplers = (*node.fast, *after)
        c = self.frozen(y0, t0, t1)
        c1 = self.total(node.frozen_first, y0, t0)
        starts = {
            name: self.sample(name, node.step_start, y0, t0, whole, scalar_bindings)
            for name in scalar_bindings
        }
        carried = {
            name: {k: 0.0 * v for k, v in self.sample(name, node.carry, y0, t0, whole).items()}
            for name in samplers
        }
        fast_states = sorted({i for name in node.fast for i in problem.operators[name].writes})
        written = {
            i
            for part in ("slow", "scalar", "frozen", "frozen_first")
            for name in node.roles[part]
            for i in problem.operators[name].writes
        }
        others = sorted(written - set(fast_states))
        ns, star = node.substeps, y0
        for k, (size, m, tau, offset) in enumerate(
            [
                (whole / 3, 1, whole / 3, 0.0),
                (0.5 * whole, ns // 2, whole / ns, whole / 3),
                (whole, ns, whole / ns, 0.5 * whole),
            ]
        ):
            t = t0 + offset
            tendency = self.total(node.slow, star, t) + c + (c1 if k == 0 else 0.0)
            bindings = node.implicit_after_bind_dt
            held = {name: self.sample(name, node.hold, star, t, tau, bindings) for name in samplers}
            for values in held.values():
                for key in values:
                    if k > 0 and key in node.hold_first:
                        values[key] = 0.0 * values[key]
            names = node.scalar_last if k == 2 and node.scalar_last else node.scalar
            sums = {name: {} for name in names}
            y, last, matrices = np.array(y0), {}, {}
            for s in range(m):
                a = t0 + s * tau
                b = t0 + size if s == m - 1 else t0 + (s + 1) * tau
                self.substeps.append((a, b))
                now = {
                    name: self.sample(name, node.lag, y, a, b - a, bindings, held[name])
                    for name in samplers
                }
                given = {
                    name: {**held[name], **(last or now)[name], **carried[name]}
                    for name in samplers
                }
                last = now
                for name in node.fast:
                    y = self.advance(name, after, y, a, b, tendency, given, matrices)
                carried = {
                    name: self.sample(name, node.carry, y, b, b - a, bindings, held[name])
                    for name in samplers
                }
                mixed = np.array(star)
                mixed[fast_states] = y[fast_states]
                for name in names:
                    for key, value in self.sample(
                        name, node.average, mixed, b, size, scalar_bindings
                    ).items():
                        sums[name][key] = sums[name].get(key, 0.0) + value
            means = {
                name: {**starts[name], **{key: value / m for key, value in sums[name].items()}}
                for name in names
            }
            tendency = tendency + self.total(names, star, t, size, scalar_bindings, means)
            y[others] = y0[others] + size * tendency[others]
            if k == 2:
                y = y + size * self.total(node.finish_last, star, t, size, node.finish_bind_dt)
            for name in node.stage_map:
                p = self.parameters(node.stage_map_bind_dt.get(name, {}), size)
                made = problem.maps[name].apply(y, p, t0 + size, size, ())
                y[problem.maps[name].writes] = made.value
            star = y
        return star

    def advance(self, name, after, y, a, b, tendency, given, matrices):
        """Take the step of a fast operator from `a` to `b`, and of those that follow it."""
        node, fast_alg = self.node, self.node.fast_alg
        operator, h = self.problem.operators[name], b - a
        own, p = operator.writes, self.problem.p
        coupled = operator.reads is None or set(operator.reads) & set(own)
        theta = (1 + fast_alg.epssm) / 2 if coupled and fast_alg.vertical == "implicit" else 0.0

        def alone(x, t):
            u = y.astype(x.dtype)
            u[own] = x
            return operator(np, u, p, t, given[name])

        def f(x, t):
            return alone(x, t) + tendency[own]

        def jacobian(x, t):
            return slopes(lambda x: f(x, t), x)

        before = y[own]
        if theta == 0.0:
            self.work.rhs += 1
            formed = before + h * f(before, a)
        elif fast_alg.implicit_solve == "linearized":
            self.work.rhs += 1
            if fast_alg.jacobian == "substep" or name not in matrices:
                self.work.jacobians += 1
                matrices[name] = np.eye(own.size) - h * theta * jacobian(before, a)
            formed = before + np.linalg.solve(matrices[name], h * f(before, a))
        else:
            explicit = None if theta == 1.0 else lambda x, t: h * (1 - theta) * f(x, t)
            formed = self.implicit(explicit, f, jacobian, before, a, h, theta)
        y = np.array(y)
        y[own] = formed
        for entry in after.values():
            if entry.after != name:
                continue
            follower = self.problem.operators[entry.operator]
            bound = self.parameters(node.implicit_after_bind_dt.get(entry.operator, {}), h)
            rest = np.array(y)

            def g(x, t, rest=rest, follower=follower, bound=bound):
                u = rest.astype(x.dtype)
                u[follower.writes] = x
                return follower(np, u, bound, t, given[follower.name])

            def slope(x, t, g=g):
                return slopes(lambda x: g(x, t), x)

            y[follower.writes] = self.implicit(None, g, slope, y[follower.writes], a, h, 1.0)
            states = [i for key in entry.reform for i in self.problem.layout.positions(key)]
            if not states:
                continue
            if theta != 0.0:
                self.work.rhs += 1 if theta == 1.0 else 2
                end = theta * alone(y[own], b) + (1 - theta) * alone(before, a)
                again = np.array(y)
                again[own] = before + h * (end + tendency[own])
            else:
                again = np.array(y)
                again[own] = formed
            y[states] = again[states]
        return y

    def implicit(self, explicit, f, jacobian, x, t, h, gamma):
        tolerances = np.full(x.size, 1e-6), 1e-3
        made = plain_one_stage(explicit, f, jacobian, x, t, h, tolerances, gamma)
        assert not made.failure
        self.work.rhs += made.rhs
        self.work.jacobians += 1
        self.work.newton_solves += made.solves
        self.work.newton_iterations += made.iterations
        return made.u
