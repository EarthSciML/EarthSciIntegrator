"""The iterative solver of spec/methods.md §15.3 for one matrix, in plain Python loops."""

from itertools import pairwise
from typing import NamedTuple

import numpy as np


class PlainSolution(NamedTuple):
    x: np.ndarray
    iterations: int
    converged: bool


def plain_ilu0(matrix, entries=None):
    """Return the factors of ILU(0) in one array, or None at a pivot that cannot be used.

    `entries` says which elements the storage holds, by default those that are not zero.
    """
    a = np.array(matrix, float)
    size = len(a)
    if entries is None:
        entries = _stored(a)
    for i in range(size):
        for k in range(i):
            if entries[i, k]:
                a[i, k] = a[i, k] * (1 / a[k, k])
                for j in range(k + 1, size):
                    if entries[i, j] and entries[k, j]:
                        a[i, j] = a[i, j] - a[i, k] * a[k, j]
        if a[i, i] == 0 or not np.isfinite(a[i, i]):
            return None
    return a


def plain_ilu0_solve(factors, b, *, transposed=False):
    lower, upper = np.tril(factors, -1) + np.eye(len(b)), np.triu(factors)
    first, second = (upper.T, lower.T) if transposed else (lower, upper)
    return np.linalg.solve(second, np.linalg.solve(first, b))


def plain_total(terms):
    """Return the sum as a balanced tree: each term of even number is added to the one after it,
    a last one without a partner is kept, and the sums are added in the same way."""
    terms = list(terms)
    while len(terms) > 1:
        paired = [terms[i] + terms[i + 1] for i in range(0, len(terms) - 1, 2)]
        terms = paired + terms[2 * len(paired) :]
    return terms[0] if terms else 0.0


def _dot(x, y):
    return plain_total(a * b for a, b in zip(x, y, strict=True))


def plain_product(matrix, x, entries=None):
    """Return the matrix times `x`, each row the sum of the terms that the storage holds.

    `entries` is as in `plain_ilu0`.
    """
    if entries is None:
        entries = _stored(matrix)
    return np.array([_dot(row[own], x[own]) for row, own in zip(matrix, entries, strict=True)])


def _stored(matrix):
    return (matrix != 0) | np.eye(len(matrix), dtype=bool)


def plain_gmres(
    matrix, b, precondition, tolerance, *, restart=None, maxiter=None, by_residual=False
):
    """Solve A x = b to a residual of 2-norm `tolerance`, from zero.

    With `by_residual`, the rule of a leaf (§4.5), only the residual itself is tested, and not the
    estimate that ends a cycle.
    """
    size = len(b)
    maxiter = maxiter or size
    restart = min(restart or size, maxiter)
    x, total = np.zeros(size), 0
    while True:
        r = b - plain_product(matrix, x)
        norm = np.sqrt(_dot(r, r))
        if norm <= tolerance:
            return PlainSolution(x, total, True)
        if total >= maxiter:
            return PlainSolution(x, total, False)
        basis, columns, turns, g = [r / norm], [], [], [norm]
        while True:
            w = plain_product(matrix, precondition(basis[-1]))
            h = []
            for v in basis:
                h.append(_dot(w, v))
                w = w - h[-1] * v
            beyond = np.sqrt(_dot(w, w))
            for i, (c, s) in enumerate(turns):
                h[i], h[i + 1] = c * h[i] + s * h[i + 1], c * h[i + 1] - s * h[i]
            radius = np.sqrt(h[-1] ** 2 + beyond**2)
            c, s = (h[-1] / radius, beyond / radius) if radius else (1.0, 0.0)
            turns.append((c, s))
            h[-1] = radius
            columns.append(h)
            g[-1:] = [c * g[-1], -s * g[-1]]
            total += 1
            ended = abs(g[-1]) <= tolerance or beyond == 0
            if ended or len(columns) == restart or total == maxiter:
                break
            basis.append(w / beyond)
        count = len(columns)
        upper = np.zeros((count, count))
        for j, column in enumerate(columns):
            upper[: j + 1, j] = column
        right, correction = np.array(g[:count]), np.zeros(size)
        y = np.zeros(count)
        for i in reversed(range(count)):
            if upper[i, i] != 0:
                y[i] = right[i] / upper[i, i]
            right = right - y[i] * upper[:, i]
        for weight, v in zip(y, basis, strict=True):
            correction = correction + weight * v
        x = x + precondition(correction)
        if by_residual and radius == 0:
            return PlainSolution(x, total, False)
        if ended and not by_residual:
            return PlainSolution(x, total, abs(g[-1]) <= tolerance)


def plain_forcing(norms):
    """Return the forcing term of each iteration from the 2-norms of the residuals."""
    terms = [0.5]
    for before, now in pairwise(norms):
        term, slowest = 0.9 * (now / before) ** 2, 0.9 * terms[-1] ** 2
        terms.append(min(max(term, slowest) if slowest > 0.1 else term, 0.9))
    return terms
