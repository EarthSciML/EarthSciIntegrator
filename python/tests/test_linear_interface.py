"""Forming the matrix of a method, and choosing its solver."""

import jax
import numpy as np
import pytest

from earthsci_integrator.errors import ConfigError, UnsupportedError
from earthsci_integrator.kernels.linear import BlockLU, DenseLU, make_solver, shifted
from earthsci_integrator.operators.interface import BlockDiagonalLayout, DenseLayout
from earthsci_integrator.schedule import LinsolveSpec
from exact_operators import cell_problem

DENSE = DenseLayout(np.arange(6))
BLOCKS = BlockDiagonalLayout(np.arange(6), cells=3, block_size=2)


class OtherLayout:
    positions = np.arange(6)
    shape = (6,)

    def __init__(self, structure):
        self.structure = structure


def test_shifted_dense(rng):
    jacobian, sigma = rng.normal(size=DENSE.shape), 3.7
    # Each element takes at most one operation: 1e-15 allows for its rounding.
    np.testing.assert_allclose(
        jax.jit(lambda j, s: shifted(DENSE, j, s))(jacobian, sigma),
        sigma * np.eye(6) - jacobian,
        rtol=1e-15,
    )


def test_shifted_blocks(rng):
    jacobian, sigma = rng.normal(size=BLOCKS.shape), 3.7
    result = np.asarray(jax.jit(lambda j, s: shifted(BLOCKS, j, s))(jacobian, sigma))
    assert result.shape == BLOCKS.shape
    for cell in range(BLOCKS.cells):
        # One operation at most, as above.
        np.testing.assert_allclose(
            result[..., cell], sigma * np.eye(2) - jacobian[..., cell], rtol=1e-15
        )


def test_an_infinite_element_stays_where_it_is():
    jacobian = np.zeros((2, 2))
    jacobian[0, 1] = np.inf
    np.testing.assert_array_equal(
        shifted(DenseLayout(np.arange(2)), jacobian, 2.0), [[2.0, -np.inf], [0.0, 2.0]]
    )


def test_an_operators_matrix_is_solved_in_the_order_of_its_positions():
    problem = cell_problem()
    operator, u, p = problem.operators["reaction"], problem.u0, problem.p
    solver = make_solver(LinsolveSpec(kind="block_lu", pivot=True, refine=0), operator.layout)
    factors, usable = solver.factor(shifted(operator.layout, operator.jac(u, p, 0.0, ()).value, 4))
    assert np.all(usable)
    b = np.linspace(1.0, 2.0, u.size)
    x = np.asarray(solver.solve(factors, b))
    cells = operator.layout.cells
    a_state, b_state = u[:cells], u[cells:]
    slope = p[0] * (b_state * x[:cells] + a_state * x[cells:])
    # The Jacobian times x, written out for the two species. The matrices are well
    # conditioned, so the residual is a few roundings.
    product = np.concatenate([-slope, slope - p[1] * x[cells:]])
    np.testing.assert_allclose(4 * x - product, b, rtol=1e-14)


@pytest.mark.parametrize(
    ("spec", "layout", "expected"),
    [
        (LinsolveSpec(kind="dense_lu"), DENSE, DenseLU()),
        (LinsolveSpec(kind="block_lu", pivot=True, refine=0), BLOCKS, BlockLU(pivot=True)),
        (LinsolveSpec(kind="block_lu", pivot=False, refine=0), BLOCKS, BlockLU(pivot=False)),
        (LinsolveSpec(kind="block_lu"), BLOCKS, BlockLU(pivot=True)),
    ],
)
def test_the_solver_of_each_supported_combination(spec, layout, expected):
    assert make_solver(spec, layout) == expected


@pytest.mark.parametrize(
    ("spec", "layout", "named"),
    [
        (LinsolveSpec(kind="block_tridiagonal"), DENSE, "block_tridiagonal"),
        (LinsolveSpec(kind="gmres", precond="asm_lu"), DENSE, "asm_lu"),
        (LinsolveSpec(kind="gmres", precond="column_bjacobi"), DENSE, "column_bjacobi"),
        (LinsolveSpec(kind="gmres", fallback="asm_lu"), DENSE, "fallback 'asm_lu'"),
        (LinsolveSpec(kind="bicgstab"), DENSE, "bicgstab"),
        (LinsolveSpec(kind="matrix_free"), DENSE, "matrix_free"),
        (LinsolveSpec(kind="block_lu"), OtherLayout("matrix_free"), "matrix_free"),
        (LinsolveSpec(kind="dense_lu"), OtherLayout("column"), "column"),
        (LinsolveSpec(kind="dense_lu"), BLOCKS, "dense_lu.*block_diagonal"),
        (LinsolveSpec(kind="sparse_block_lu", refine=2), BLOCKS, "refinement"),
        (
            LinsolveSpec(kind="block_lu", refine=2),
            BLOCKS,
            "refine above 0.*'block_lu'.*factors in f64",
        ),
    ],
)
def test_what_is_not_supported_is_named(spec, layout, named):
    with pytest.raises(UnsupportedError, match=named) as raised:
        make_solver(spec, layout, node="chemistry")
    assert raised.value.node == "chemistry"


@pytest.mark.parametrize("kind", ["block_lu", "sparse_block_lu", "static_block_lu", "banded"])
def test_other_solvers_do_not_take_one_dense_matrix(kind):
    with pytest.raises(ConfigError, match=rf"{kind}.*chemistry"):
        make_solver(LinsolveSpec(kind=kind), DENSE, node="chemistry")


def test_shifted_names_a_storage_it_does_not_have():
    with pytest.raises(UnsupportedError, match="matrix_free"):
        shifted(OtherLayout("matrix_free"), np.ones(6), 1.0)
