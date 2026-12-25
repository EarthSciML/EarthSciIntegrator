"""The test operators' derivatives, against forward-mode differentiation."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exact_operators import cell_problem, small_problem

CASES = [
    (problem, name) for problem in (small_problem(), cell_problem(5)) for name in problem.operators
]


@pytest.mark.parametrize(("problem", "name"), CASES, ids=[name for _, name in CASES])
def test_derivatives(problem, name):
    operator = problem.operators[name]
    u, p, t = jnp.asarray(problem.u0), jnp.asarray(problem.p), jnp.float64(0.4)
    positions = operator.layout.positions
    expected = jax.jacfwd(lambda u: operator.rhs(u, p, t, ()).value)(u)[:, positions]

    stored = np.asarray(operator.jac(u, p, t, ()).value)
    assert stored.shape == operator.layout.shape
    if operator.layout.structure == "block_diagonal":
        cells, size = operator.layout.cells, operator.layout.block_size
        dense = np.zeros((cells * size, cells * size))
        for (row, column, cell), value in np.ndenumerate(stored):
            dense[row * cells + cell, column * cells + cell] = value
        stored = dense
    # One product and one sum per entry, on numbers near 1.
    np.testing.assert_allclose(stored, expected, atol=1e-15, rtol=1e-15)

    time_derivative = jax.jacfwd(lambda t: operator.rhs(u, p, t, ()).value)(t)
    np.testing.assert_allclose(operator.ft(u, p, t, ()).value, time_derivative, rtol=1e-15)
