"""One step of the implicit methods in plain Python.

This is the oracle for the Newton iteration and the methods that use it. It follows
spec/methods.md §5 and §6 directly, solves with NumPy, and shares nothing with the runtime
but the coefficient tables.
"""

import math
from dataclasses import dataclass, field

import numpy as np

from plain_control import plain_norm


@dataclass
class PlainNewton:
    """What `plain_newton` did."""

    z: np.ndarray
    outcome: str
    """Why it ended: `first`, `rate` or `limit` for a stage that converged, and
    `rounding`, `diverged`, `not finite` or `iterations` for one that did not."""
    rate: float
    iterates: list = field(default_factory=list)
    """z after each iteration."""

    @property
    def converged(self):
        return self.outcome in ("first", "rate", "limit")


def plain_newton(
    f, matrix, known, gamma, t, h, u, guess, rate, tolerances, adaptive, most=10, mass=1.0
):  # fmt: skip
    """Solve M z = h f(known + gamma z, t), with `matrix` for sigma M - J (§5.2, §14.3). `mass` is
    the diagonal of M."""
    sigma = 1.0 / (h * gamma)
    z, before, iterates = np.array(guess, dtype=float), None, []

    def ended(outcome):
        return PlainNewton(z, outcome, rate, iterates)

    for m in range(1, most + 1):
        at = known + gamma * z
        increment = np.linalg.solve(matrix, (h * f(at, t) - mass * z) * sigma)
        size = plain_norm(increment, u, at, *tolerances)
        iterates.append(z)
        if not math.isfinite(size):
            return ended("not finite")
        new_rate = rate
        if m > 1:
            new_rate = max(0.3 * rate, size / before)
            if abs(new_rate - 1.0) <= 100.0 * math.sqrt(2.0**-52):
                return ended("limit" if size <= 1.0 else "rounding")
            if new_rate > 2.0:
                return ended("diverged")
        rate, before = new_rate, size
        z = z + increment
        iterates[-1] = z
        if m == 1 and size < 1e-5:
            return ended("first")
        remaining = math.inf if rate == 1.0 else rate / (1.0 - rate)
        if (m > 1 or adaptive) and remaining >= 0.0 and remaining * size < 0.01:
            return ended("rate")
    return ended("iterations")


@dataclass
class PlainStep:
    """What one step did."""

    u: np.ndarray | None
    error: np.ndarray | None = None
    failure: str = ""
    """Empty, `singular` or `newton`."""
    rhs: int = 0
    iterations: int = 0
    solves: int = 0
    z: list = field(default_factory=list)
    """The unknown of each implicit stage that was solved."""


class _Step:
    def __init__(self, jacobian, u, t, h, gamma, tolerances, adaptive, mass=1.0):
        self.u, self.t, self.h, self.gamma = u, t, h, gamma
        self.tolerances, self.adaptive = tolerances, adaptive
        self.mass = mass
        self.matrix = mass * np.eye(u.size) / (h * gamma) - jacobian(u, t)
        self.rate, self.made = 1.0, PlainStep(None)

    def stage(self, f, known, t, guess):
        """Return the stage's unknown, or `None` if Newton's method fails."""
        solved = plain_newton(
            f, self.matrix, known, self.gamma, t, self.h, self.u, guess, self.rate,
            self.tolerances, self.adaptive, mass=self.mass,
        )  # fmt: skip
        self.rate = solved.rate
        self.made.rhs += len(solved.iterates)
        self.made.iterations += len(solved.iterates)
        self.made.solves += 1
        if solved.converged:
            self.made.z.append(solved.z)
            return solved.z
        self.made.failure = "newton"
        return None


def plain_sdirk_step(
    tab, f, jacobian, u, t, h, tolerances, adaptive=False, previous=None, mass=1.0
):  # fmt: skip
    """Take one step of a method of §5, with its error estimate if it is adaptive.

    `previous` is the state and the time at the start of the last accepted step.
    """
    step = _Step(jacobian, u, t, h, tab.A[-1][-1], tolerances, adaptive, mass)
    made, z, guess = step.made, [], np.zeros_like(u)
    if np.linalg.matrix_rank(step.matrix) < u.size:
        made.failure = "singular"
        return made
    for i in range(tab.stages):
        if i == 0 and tab.explicit_first_stage:
            z.append(h * f(u, t))
            made.rhs += 1
            continue
        known = u + sum((tab.A[i][j] * z[j] for j in range(i)), np.zeros_like(u))
        guess = step.stage(f, known, t + tab.c[i] * h, guess)
        if guess is None:
            return made
        z.append(guess)
    made.u = u + sum(b * value for b, value in zip(tab.b, z, strict=True))
    if adaptive and tab.btilde is not None:
        raw = sum(b * value for b, value in zip(tab.btilde, z, strict=True))
        made.error = np.linalg.solve(
            mass * np.eye(u.size) - h * step.gamma * jacobian(u, t), mass * raw
        )
    elif adaptive and previous is not None:
        u0, t0 = previous
        slope = (made.u - u) / (h * (t + h - t0)) - (u - u0) / ((t - t0) * (t + h - t0))
        made.error = tab.divided_difference * h**2 * abs(slope)
    return made


def plain_one_stage(explicit, implicit, jacobian, u, t, h, tolerances, gamma=1.0):
    """Take a step of §6: u + `explicit`(u, t), and then gamma z from `implicit`."""
    step = _Step(jacobian, u, t, h, gamma, tolerances, adaptive=False)
    known = u
    if explicit is not None:
        known = u + explicit(u, t)
        step.made.rhs += 1
    z = step.stage(implicit, known, t + h, np.zeros_like(u))
    if z is not None:
        step.made.u = known + gamma * z
    return step.made
