"""The direct solvers of spec/methods.md §4.2 for one matrix, in plain Python loops."""

from typing import NamedTuple

import numpy as np


class PlainFactors(NamedTuple):
    lu: np.ndarray
    rows: list[int]
    scales: np.ndarray
    usable: bool


def plain_scales(matrix):
    """Scale each row's largest magnitude into [1, 2). For numbers far from the limits."""
    largest = np.max(np.abs(matrix), axis=1)
    return np.array([2.0 ** -np.floor(np.log2(x)) if x > 0 else 1.0 for x in largest])


def plain_factor(matrix, *, pivot=True, scale=True) -> PlainFactors:
    size = len(matrix)
    scales = plain_scales(matrix) if scale else np.ones(size)
    a = scales[:, None] * np.array(matrix)
    rows = list(range(size))
    for k in range(size):
        if pivot:
            best = k
            for i in range(k + 1, size):
                if abs(a[i, k]) > abs(a[best, k]):
                    best = i
            a[[k, best]] = a[[best, k]]
            rows[k], rows[best] = rows[best], rows[k]
        if a[k, k] == 0:
            return PlainFactors(a, rows, scales, False)
        for i in range(k + 1, size):
            a[i, k] = a[i, k] * (1.0 / a[k, k])
            for j in range(k + 1, size):
                a[i, j] = a[i, j] - a[i, k] * a[k, j]
    return PlainFactors(a, rows, scales, bool(np.all(np.isfinite(a))))


def plain_solve(factors: PlainFactors, b):
    a, size = factors.lu, len(b)
    x = (factors.scales * b)[factors.rows]
    for j in range(size):
        for i in range(j + 1, size):
            x[i] = x[i] - a[i, j] * x[j]
    for j in reversed(range(size)):
        x[j] = x[j] / a[j, j]
        for i in range(j):
            x[i] = x[i] - a[i, j] * x[j]
    return x


def plain_solve_transposed(factors: PlainFactors, b):
    a, size = factors.lu, len(b)
    y = np.array(b)
    for j in range(size):
        y[j] = y[j] / a[j, j]
        for i in range(j + 1, size):
            y[i] = y[i] - a[j, i] * y[j]
    for j in reversed(range(size)):
        for i in range(j):
            y[i] = y[i] - a[j, i] * y[j]
    x = np.empty(size)
    x[factors.rows] = y
    return factors.scales * x


def rounding(matrix) -> float:
    """Return the relative error to allow in a solution, in the largest norm.

    Partial pivoting solves a system within a small multiple of the size, the condition
    number and the spacing of the numbers. The factor 10 is that multiple.
    """
    size = len(matrix)
    return 10 * size * np.linalg.cond(matrix, np.inf) * np.finfo(np.float64).eps
