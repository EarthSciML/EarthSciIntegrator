"""One step of a Rosenbrock method in NumPy, from the formulas of spec/methods.md §4."""

from types import SimpleNamespace

import numpy as np

from plain_linear import rounding


def plain_step(tab, f, jac, ft, u, t, h, mass=1.0):
    """Take one step. `jac` returns a whole matrix, and `ft` is `None` for no such term. `mass` is
    the diagonal of M (§14.2).

    Returns the new state, the error estimate, the stage states, the tolerance to compare
    them at, and the right-hand side at the new state for Rosenbrock23.
    """
    identity, zero = np.eye(u.size), np.zeros(u.size)
    slope_t = zero if ft is None else ft(u, t)
    if tab.form == "rosenbrock23":
        d = tab.d
        w = identity - h * d * jac(u, t)
        f0 = f(u, t)
        k1 = np.linalg.solve(w, f0 + h * d * slope_t)
        middle = u + h / 2 * k1
        f1 = f(middle, t + h / 2)
        k2 = np.linalg.solve(w, f1 - k1) + k1
        new = u + h * k2
        f2 = f(new, t + h)
        k3 = np.linalg.solve(w, f2 - tab.c32 * (k2 - f1) - 2 * (k1 - f0) + h * d * slope_t)
        error = h / 6 * (k1 - 2 * k2 + k3)
        return SimpleNamespace(
            u=new,
            error=error,
            stages=[u, middle],
            last_f=f2,
            atol=step_tolerance(tab, w, u, h * k1, h * k2, h * tab.c32 * k2),
        )
    w = mass * identity / (h * tab.gamma) - jac(u, t)
    stages, k = [], []
    for i in range(tab.stages):
        state = u + sum((tab.A[i][j] * k[j] for j in range(i)), zero)
        coupled = sum((tab.C[i][j] / h * k[j] for j in range(i)), zero)
        slope = f(state, t + tab.c[i] * h)
        stages.append(state)
        k.append(np.linalg.solve(w, slope + h * tab.d[i] * slope_t + mass * coupled))
    return SimpleNamespace(
        u=u + sum(b * x for b, x in zip(tab.b, k, strict=True)),
        error=sum(b * x for b, x in zip(tab.btilde, k, strict=True)),
        stages=stages,
        last_f=None,
        atol=step_tolerance(tab, w, u, *k),
    )


def step_tolerance(tab, w, *values):
    return tab.stages * rounding(w) * max(np.max(np.abs(value)) for value in values)
