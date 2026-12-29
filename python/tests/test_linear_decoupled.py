"""Systems with states that have only a diagonal element in their rows, against NumPy.

The matrices have condition numbers of about 10 and 8 unknowns, so a solution agrees within the
bound of `plain_linear.rounding`.
"""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator import ConfigError
from earthsci_integrator.kernels.linear import BlockLU, make_solver, shifted
from earthsci_integrator.kernels.linear.rows import meets_transposed, product, product_transposed
from earthsci_integrator.operators.interface import BlockDiagonalLayout, DecoupledLayout
from earthsci_integrator.program.storage import with_decoupled
from earthsci_integrator.schedule import LinsolveSpec
from plain_linear import rounding

COUPLED = np.array([0, 1, 3, 4, 5, 7])
ROWS, COLUMNS = np.array([0, 4, 7]), np.array([2, 2, 6])


def layout():
    inner = BlockDiagonalLayout(10 + COUPLED, cells=3, block_size=2)
    return DecoupledLayout(10 + np.arange(8), COUPLED, inner, ROWS, COLUMNS)


@pytest.mark.parametrize("algebraic", [None, np.arange(8) == 3])
def test_a_system_and_its_transpose(algebraic, rng):
    storage, whole = layout(), np.zeros((8, 8))
    blocks = rng.normal(size=(2, 2, 3)) + 4.0 * np.eye(2)[:, :, None]
    row, column, cell = np.indices(blocks.shape)
    rows = np.append(COUPLED[(row * 3 + cell).ravel()], ROWS)
    columns = np.append(COUPLED[(column * 3 + cell).ravel()], COLUMNS)
    values = np.append(blocks.ravel(), rng.normal(size=3))
    whole[rows, columns] = values
    stored = np.zeros(storage.shape)
    stored[storage.places(rows, columns)] = values
    solver = make_solver(LinsolveSpec(kind="block_lu"), storage)
    assert isinstance(solver.solver, BlockLU)
    system = shifted(storage, jnp.asarray(stored), 20.0, algebraic)
    factors, usable = solver.factor(system)
    assert np.all(usable)
    mass = np.eye(8) if algebraic is None else np.diag(~algebraic * 1.0)
    matrix, b = 20.0 * mass - whole, rng.normal(size=8)
    for solve, own in ((solver.solve, matrix), (solver.solve_transposed, matrix.T)):
        expected = np.linalg.solve(own, b)
        allowed = rounding(own) * np.max(np.abs(expected))
        np.testing.assert_allclose(solve(factors, jnp.asarray(b)), expected, rtol=0, atol=allowed)
    np.testing.assert_allclose(product(storage, system, b), matrix @ b, rtol=1e-13)
    np.testing.assert_allclose(product_transposed(storage, system, b), matrix.T @ b, rtol=1e-13)
    # The decoupled states and their couplings do not count.
    x = solver.solve_transposed(factors, jnp.asarray(b)).at[jnp.array([2, 5, 6])].add(1.0)
    met = meets_transposed(storage, system, x, jnp.asarray(b), 1e-10)
    assert met.tolist() == [cell != np.flatnonzero(COUPLED == 5)[0] % 3 for cell in range(3)]


def test_no_entry_is_in_the_row_of_a_decoupled_state():
    with pytest.raises(ConfigError, match="decoupled"):
        layout().places(np.array([2]), np.array([0]))


def test_repeated_couplings_need_no_grid_search(monkeypatch):
    cells = 1024
    positions = np.arange(2 * cells)
    rows = positions[:cells]
    inner = BlockDiagonalLayout(rows, cells=cells, block_size=1)
    operator = SimpleNamespace(entries=(rows[::-1], rows[::-1] + cells))

    def unexpected(*args, **kwargs):
        pytest.fail("sorting unique keys or searching grid-sized arrays")

    with monkeypatch.context() as patch:
        patch.setattr(np, "unique", unexpected)
        patch.setattr(np, "searchsorted", unexpected)
        storage = with_decoupled(inner, positions, [operator, operator])
        places = storage.places(rows, rows + cells)
    np.testing.assert_array_equal(places, 2 * cells + rows)
