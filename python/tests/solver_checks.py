"""Checks that every direct solver for a structured matrix must pass.

`whole` holds one dense matrix for each cell or column, indexed (row, column, cell). `store`
puts it into the solver's storage. A right-hand side is indexed (row, cell).
"""

import time

import jax
import numpy as np
from jax import lax

from plain_linear import rounding


def solve_both(solver, matrix, b):
    factors, usable = solver.factor(matrix)
    return solver.solve(factors, b), solver.solve_transposed(factors, b), usable


def solutions(solver, matrix, b):
    """Return the solutions of A x = b and Aᵀ y = b, and the flags."""
    x, y, usable = jax.jit(solve_both, static_argnums=0)(solver, matrix, b.reshape(-1))
    assert x.shape == y.shape == (b.size,)
    return np.reshape(x, b.shape), np.reshape(y, b.shape), np.asarray(usable)


def agree_with_numpy(whole, b, x, y, cells=None, growth=1.0):
    """Compare each cell with NumPy's solver, within `growth` times `plain_linear.rounding`:
    10 roundings times the size and the condition number, relative to the largest element."""
    for c in range(whole.shape[2]) if cells is None else cells:
        for matrix, found in ((whole[..., c], x[:, c]), (whole[..., c].T, y[:, c])):
            expected = np.linalg.solve(matrix, b[:, c])
            allowed = min(1e-12 * np.linalg.cond(matrix, np.inf), growth * rounding(matrix))
            assert np.max(np.abs(found - expected)) <= allowed * np.max(np.abs(expected))


def same_in_lanes_and_loops(solver, matrices, b):
    """Solve several lanes at once, and repeatedly in a device loop, and compare with one solve
    of each lane alone. `matrices` and `b` have the lanes first."""
    traces = 0

    @jax.jit
    @jax.vmap
    def repeated(matrix, b, count):
        def body(state):
            nonlocal traces
            traces += 1
            i, x = state
            factors, _ = solver.factor(matrix)
            return i + 1, solver.solve_transposed(factors, solver.solve(factors, x))

        return lax.while_loop(lambda state: state[0] < count, body, (0, b))[1]

    together = jax.jit(jax.vmap(lambda matrix, b: solve_both(solver, matrix, b)))(matrices, b)
    ends = repeated(matrices, b, np.arange(len(b)))
    # A compiler may round two programs differently, and a second solve multiplies what the
    # first one rounded by at most the condition number, which is below 100 here.
    for lane in range(len(b)):
        x, y, usable = solutions(solver, matrices[lane], b[lane])
        assert np.all(usable) and np.all(together[2][lane])
        for several, alone in zip(together[:2], (x, y), strict=True):
            np.testing.assert_allclose(
                several[lane], alone, rtol=0, atol=1e-12 * np.max(abs(alone))
            )
        expected = b[lane]
        for _ in range(lane):
            once, _, _ = solutions(solver, matrices[lane], expected)
            _, expected, _ = solutions(solver, matrices[lane], once)
        np.testing.assert_allclose(
            ends[lane], expected, rtol=0, atol=1e-10 * np.max(np.abs(expected))
        )
    assert traces == 1


def operations(solver, shape, size):
    """Return how many operations the program of a factorization and two solves has."""
    matrix, b = (jax.ShapeDtypeStruct(s, np.float64) for s in (shape, (size,)))
    program = jax.jit(solve_both, static_argnums=0).lower(solver, matrix, b)
    return program.as_text().count(" = ")


def seconds(solver, matrix, b):
    """Return the shortest of a few times to factor and solve, without the compilation."""
    program = jax.jit(solve_both, static_argnums=0)
    jax.block_until_ready(program(solver, matrix, b))
    times = []
    for _ in range(7):
        start = time.perf_counter()
        jax.block_until_ready(program(solver, matrix, b))
        times.append(time.perf_counter() - start)
    return min(times)
