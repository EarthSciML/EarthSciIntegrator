"""Error control in plain Python, one unit and one step at a time.

This is the oracle for the norm, the controllers, the first step and the leaves that choose
their own steps. It follows spec/methods.md §7 to §12 directly and shares nothing with the
runtime but the coefficient tables.
"""

import math
from dataclasses import dataclass, field

import numpy as np

from earthsci_integrator.tableau import tableau
from hand_built import plain_step
from plain_rosenbrock import plain_step as plain_rosenbrock_step


def plain_norm(e, u, new, abstol, reltol, counted=None):
    """Return the scaled norm, and NaN if a state left out of it is not finite."""
    total, n = 0.0, 0
    for j in range(len(e)):
        if counted is not None and not counted[j]:
            if not (math.isfinite(e[j]) and math.isfinite(new[j])):
                return math.nan
            continue
        size = max(abs(float(u[j])), abs(float(new[j])))
        total += (float(e[j]) / (abstol[j] + reltol * size)) ** 2
        n += 1
    return math.sqrt(total / n)


@dataclass
class PlainController:
    """A controller and its memory. `accept` and `reject` return the next size."""

    kind: str
    table: object
    eold: float = field(init=False)
    history: tuple = (1.0, 1.0)
    accepted_any: bool = False
    reject_last: bool = False
    reject_more: bool = False

    def __post_init__(self):
        self.eold = self.table.controller.qoldinit

    def divisor(self, error):
        c = self.table.controller
        least = 1 / (c.qmax if self.accepted_any else c.qmax_first_step)
        if error == 0:
            return least
        if self.kind == "PI":
            q = error**c.beta1 / self.eold**c.beta2 / c.gamma
        else:
            q = error ** (1 / (self.table.embedded_order + 1)) / c.gamma
        return max(least, min(1 / c.qmin, q))

    def multiplier(self, error):
        c = self.table.controller
        if self.kind == "KPP":
            kpp = self.table.kpp
            if error == 0:
                return kpp.fac_max
            return min(kpp.fac_max, max(kpp.fac_min, kpp.fac_safe / error ** (1 / kpp.elo)))
        k = min(self.table.order, self.table.embedded_order) + 1
        inverse = 1 / max(error, 2.0**-52)
        phi = (
            inverse ** (c.beta1 / k)
            * self.history[0] ** (c.beta2 / k)
            * self.history[1] ** (c.pid_beta3 / k)
        )
        return 1 + math.atan(phi - 1)

    def accepts(self, error):
        if self.kind == "PID":
            return self.multiplier(error) >= self.table.controller.pid_accept_safety
        return error <= 1

    def accept(self, error, h):
        c = self.table.controller
        if self.kind in ("PI", "I"):
            q = self.divisor(error)
            self.eold = max(error, c.qoldinit) if self.kind == "PI" else self.eold
            size = h if c.qsteady_min <= q <= c.qsteady_max else h / q
        elif self.kind == "PID":
            phi = self.multiplier(error)
            self.history = (1 / max(error, 2.0**-52), self.history[0])
            size = h if c.qsteady_min <= 1 / phi <= c.qsteady_max else h * phi
        else:
            size = h * self.multiplier(error)
            size = min(size, h) if self.reject_last else size
            self.reject_last = self.reject_more = False
        self.accepted_any = True
        return size

    def reject(self, error, h):
        c = self.table.controller
        if self.kind == "PI":
            return h / min(1 / c.qmin, error**c.beta1 / c.gamma)
        if self.kind == "I":
            return h / self.divisor(error)
        if self.kind == "PID":
            return h * self.multiplier(error)
        size = h * (self.table.kpp.fac_rej if self.reject_more else self.multiplier(error))
        self.reject_more, self.reject_last = self.reject_last, True
        return size

    def memory(self):
        return (self.eold, *self.history, self.accepted_any, self.reject_last, self.reject_more)


def plain_first_step(f, u, t, order, abstol, reltol, dtmin, dtmax, small=1e-6):
    """Return the first step's size and the number of evaluations."""
    scale = [a + abs(float(x)) * reltol for a, x in zip(abstol, u, strict=True)]

    def norm(x):
        return math.sqrt(sum((float(a) / s) ** 2 for a, s in zip(x, scale, strict=True)) / len(x))

    f0 = f(u, t)
    d0, d1 = norm(u), norm(f0)
    least = math.nextafter(max(dtmin, math.ulp(t)), math.inf)
    small = max(least, small)
    if math.isnan(d1):
        return least, 1
    h0 = min(small if d0 < 1e-5 or d1 < 1e-5 else d0 / d1 / 100, dtmax)
    f1 = f(u + h0 * f0, t + h0)
    if (f1 == f0).all():
        return max(least, 100 * h0), 2
    d2 = norm(f1 - f0) / h0
    if math.isnan(d2):
        return math.nan, 2
    largest = max(d1, d2)
    h1 = max(small, h0 * 1e-3) if largest <= 1e-15 else 10 ** (-(2 + math.log10(largest)) / order)
    return max(least, min(100 * h0, h1, dtmax)), 2


@dataclass
class PlainRun:
    """What `plain_adaptive` did. A step is `(t, h, rejected before it)`."""

    steps: list
    states: list
    """The state after each accepted step."""
    errors: list
    """The error of every attempt."""
    rhs: int
    code: str = "Success"
    clips: list = field(default_factory=list)
    """For each step that clipped, its number and the states it clipped."""
    size: float | None = None
    control: PlainController | None = None
    """What the leaf keeps for its next invocation."""

    @property
    def rejected(self):
        return sum(rejected for _, _, rejected in self.steps)


def plain_adaptive(
    alg, f, u, t0, stops, *, controller="PI", abstol=1e-6, reltol=1e-3, dt0=None, dtmax=None,
    clip=False, nonnegative=False, jac=None, ft=None, implicit=None, size=None, control=None,
    begin=lambda u, t, h: None, accept=lambda: None, afresh=False,
):  # fmt: skip
    """Integrate from `t0` to the last of `stops`, landing on each, with `dtmin` 0.

    A Rosenbrock method reads the derivatives `jac(u, t)` and `ft(u, t)`. An implicit method
    is given as its step `implicit(u, t, h, previous)`, which returns a `PlainStep`. There
    `previous` is the state and the time at the start of the step before.

    `begin(u, t, h)` is called before each attempt, and before the first step's estimate with
    the farthest that step can go, and `accept()` after each accepted step. With `afresh` no
    step uses the last slope of the one before. `size` and `control` are those that an earlier
    invocation of the leaf left.
    """
    tab = tableau(alg)
    abstol = np.broadcast_to(abstol, u.shape)
    control = PlainController(controller, tab) if control is None else control
    dtmax = stops[-1] - t0 if dtmax is None else dtmax
    run = PlainRun([], [], [], 0)

    def bounded(t, h):
        return max(min(h, dtmax), math.ulp(abs(t)))

    if size is not None:
        pass
    elif dt0 is None:
        farthest = min(dtmax, stops[0] - t0)
        begin(u, t0, farthest)
        size, run.rhs = plain_first_step(f, u, t0, tab.order, abstol, reltol, 0.0, farthest)
    else:
        size = bounded(t0, dt0)
    t, previous_accepted, first, rejected = t0, control.accepted_any, None, 0
    pending, previous = list(stops), None
    while pending:
        size = bounded(t, size)
        distance = pending[0] - t
        lands = size + 100 * math.ulp(max(abs(t), abs(pending[0]))) >= distance
        h = min(size, distance) if lands else size
        if not previous_accepted and h <= math.ulp(abs(t)):
            run.code = "Unstable"
            return run
        begin(u, t, h)
        if tab.family == "rosenbrock":
            try:
                step = plain_rosenbrock_step(tab, f, jac, ft, u, t, h)
            except np.linalg.LinAlgError:  # no factors, so no stage is evaluated
                size, previous_accepted, rejected = control.reject(2.0, h), False, rejected + 1
                continue
            new, error, last = step.u, step.error, step.last_f
            run.rhs += tab.stages - sum(tab.repeated_stages)
            run.rhs += tab.first_same_as_last - (first is not None)
        elif implicit is not None:
            step, last = implicit(u, t, h, previous), None
            run.rhs += step.rhs
            if step.failure:
                size = control.reject(2.0, h) if step.failure == "singular" else h / 2
                previous_accepted, rejected = False, rejected + 1
                continue
            new, error = step.u, step.error
        else:
            new, error, k = plain_step(tab, f, u, t, h)
            run.rhs += tab.stages - (first is not None)
            last = k[-1]
        if tab.first_same_as_last and alg in ("Heun", "RK4"):
            last = f(new, t + h)
            run.rhs += 1
        if tab.residual_control is not None:
            errors = _rk4_residuals(tab, f, u, new, k[0], last, t, h)
            run.rhs += len(errors)
            error = tab.residual_control.scale * max(
                plain_norm(r, u, new, abstol, reltol) for r in errors
            )
        elif error is None:
            error = 1.0  # the first step of BackwardEuler
        else:
            error = plain_norm(error, u, new, abstol, reltol)
        run.errors.append(error)
        negative = nonnegative and (new < 0).any()
        if (negative and not clip) or not math.isfinite(error):
            size, accepted = h * tab.controller.qmin, False
        else:
            accepted = control.accepts(error)
            if accepted:
                size = control.accept(error, bounded(t, h) if lands and previous_accepted else size)
            else:
                size = control.reject(error, h)
        previous_accepted = accepted
        if not accepted:
            rejected += 1
            continue
        accept()
        run.steps.append((t, h, rejected))
        if clip and negative:
            run.clips.append((len(run.steps) - 1, tuple(np.flatnonzero(new < 0).tolist())))
        rejected, previous = 0, (u, t)
        t = pending[0] if lands else t + h
        if lands:
            pending.pop(0)
        u = np.maximum(new, 0.0) if clip else new
        run.states.append(u)
        reusable = tab.first_same_as_last and not (afresh or (clip and negative))
        first = last if reusable else None
        size = bounded(t, (t + size) - t)
    run.size, run.control = size, control
    return run


def _rk4_residuals(tab, f, u, new, k1, end, t, h):
    """Return the residual of the cubic interpolant at each point (spec/methods.md §3.2)."""
    residuals = []
    for s in tab.residual_control.sigma:
        value = (1 - s) * u + s * new
        value = value + (s * (s - 1)) * (
            (1 - 2 * s) * (new - u) + ((s - 1) * h) * k1 + (s * h) * end
        )
        slope = k1 + s * (
            (
                -4 * h * k1
                - 2 * h * end
                - 6 * u
                + s * (3 * h * k1 + 3 * h * end + 6 * u - 6 * new)
                + 6 * new
            )
            / h
        )
        residuals.append(h * (slope - f(value, t + s * h)))
    return residuals
