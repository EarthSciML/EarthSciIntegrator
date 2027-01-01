"""Gradients of runs with the methods of one implicit stage, against three oracles.

`plain_adjoint.assert_gradient_is_right` states the oracles, and `implicit_gradients.SOLVED` the
tolerance for the first of them.
"""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator import UnsupportedError, gradient
from earthsci_integrator.adjoint.equations import Wanted
from earthsci_integrator.adjoint.steps import adjoint_method
from earthsci_integrator.conformance import adjoint_checks
from earthsci_integrator.kernels.linear.block import BlockLU
from earthsci_integrator.kernels.linear.block_reduction import ReducedBlockLU
from earthsci_integrator.kernels.linearized import Linearized
from earthsci_integrator.kernels.newton import Stage
from earthsci_integrator.operators.interface import BlockDiagonalLayout, ok
from earthsci_integrator.program.context import build_context
from earthsci_integrator.schedule import ImexPartition, MacroStep
from exact_operators import small_problem
from hand_built import Formula, leaf, with_operators
from implicit_gradients import (
    BLOCK_SOLVERS,
    EXACT,
    SOLVED,
    assert_solver_agrees_with_dense,
    cells,
    one_leaf,
)
from plain_adjoint import assert_gradient_is_right, differentiating, with_products
from plain_run import spec_of
from recorded_runs import DENSE

THETA = {
    "ForwardEuler": ("Theta", {"theta": 0.0}),
    "Theta": ("Theta", {"theta": 0.7}),
    "CrankNicolson": ("Theta", {"theta": 0.5}),
    "whole Theta": ("Theta", {"theta": 1.0}),
    "BackwardEuler": ("BackwardEuler", {}),
}


@pytest.mark.parametrize("over", ["final", "time"])
@pytest.mark.parametrize(
    ("problem", "method"),
    [
        (problem, method)
        for problem in ("nonstiff", "stiff")
        for method in THETA
        # An explicit step is unstable on the stiff problem.
        if (problem, method) != ("stiff", "ForwardEuler")
    ],
)
def test_the_theta_methods(problem, method, over):
    alg, options = THETA[method]
    assert_gradient_is_right(one_leaf(problem, alg, over, **options), SOLVED)


@pytest.mark.parametrize("problem", ["nonstiff", "stiff"])
def test_steps_that_backward_euler_chose(problem):
    assert_gradient_is_right(one_leaf(problem, "BackwardEuler", "time", chosen=True), SOLVED)


@pytest.mark.parametrize("problem", ["nonstiff", "stiff"])
@pytest.mark.parametrize("over", ["final", "time"])
def test_linearized_steps(problem, over):
    spec = one_leaf(problem, "BackwardEuler", over, implicit_solve="linearized")
    assert_gradient_is_right(spec, SOLVED)


def test_a_linearized_theta_step_is_refused():
    """The specification does not say what its adjoint is."""
    spec = one_leaf("nonstiff", "Theta", "final", theta=0.5, implicit_solve="linearized")
    with pytest.raises(UnsupportedError) as error:
        gradient(spec)
    assert error.value.construct == "the adjoint of a linearized step of alg 'Theta'"
    assert error.value.node == "root"


def pull(u, p, t):
    """A nonlinear pull of both states towards values that move in time."""
    return p[2] * jnp.stack([jnp.cos(t) - u[0] - 0.2 * u[0] * u[0], u[0] - u[1]])


def split(rate, partition, **options):
    """Return a run of `quadratic` and of `pull`, whose rate makes it stiff or not."""
    operator = Formula("pull", [0, 1], pull)
    operator.jac = lambda u, p, t, forcing: ok(
        p[2] * jnp.array([[-1.0 - 0.4 * u[0], 0.0], [1.0, -1.0]])
    )
    problem = with_operators(small_problem(), operator)
    problem = replace(problem, param_names=("p0", "p1", "p2"), p=np.append(problem.p, rate))
    for each in problem.operators.values():
        with_products(each)
    node = leaf(
        "root", "quadratic", "pull", alg="IMEXEuler", dt=0.1, control=EXACT,
        linsolve=DENSE, imex=partition,
        **options,
    )  # fmt: skip
    spec = spec_of(problem, node, (0.0, 1.0), None, (0.35, 1.0), step=MacroStep(dt=0.25))
    return differentiating(spec, "x")


PARTITIONS = {
    "split": ImexPartition(("quadratic",), ("pull",)),
    "whole": ImexPartition((), ("quadratic", "pull")),
}


@pytest.mark.parametrize("implicit_solve", ["converged", "linearized"])
@pytest.mark.parametrize("partition", PARTITIONS)
@pytest.mark.parametrize("rate", [1.0, 1000.0], ids=["nonstiff", "stiff"])
def test_implicit_explicit_euler(rate, partition, implicit_solve):
    spec = split(rate, PARTITIONS[partition], implicit_solve=implicit_solve)
    assert_gradient_is_right(spec, SOLVED)


def test_only_the_implicit_part_needs_the_products_of_its_jacobian():
    spec = split(1.0, PARTITIONS["split"], implicit_solve="linearized")
    del spec.problem.operators["quadratic"].hess_u
    gradient(spec)
    del spec.problem.operators["pull"].hess_u
    with pytest.raises(UnsupportedError, match="'pull', which has no hess_u"):
        gradient(spec)
    # A converged stage needs no such product.
    gradient(split(1.0, PARTITIONS["split"]))


@pytest.mark.parametrize("solver", [*BLOCK_SOLVERS, "chosen by the runtime"])
@pytest.mark.parametrize(
    ("alg", "options"),
    [
        ("Theta", {"theta": 0.5}),
        ("BackwardEuler", {"implicit_solve": "linearized"}),
        ("IMEXEuler", {"imex": ImexPartition((), ("chain",))}),
    ],
    ids=["Theta", "linearized BackwardEuler", "IMEXEuler"],
)
def test_every_solver_agrees_with_dense(alg, options, solver):
    """For the theta method the runtime chooses a sparse elimination in each cell."""
    assert_solver_agrees_with_dense(BLOCK_SOLVERS.get(solver), alg, **options)


def test_the_runtime_chooses_the_sparse_elimination():
    """The comparison above covers it."""
    spec = cells("Theta", None, theta=0.5)
    wanted = Wanted(spec.problem.p.size, True)
    method = adjoint_method(spec.config.schedule, build_context(spec), np.arange(16), wanted)
    assert isinstance(method.linearization.solver, ReducedBlockLU)


@pytest.mark.parametrize("count", [8, 1024])
def test_gradient_checks_factor_one_small_matrix_per_cell(count):
    """Independent decay rates require only linear storage in both stage corrections."""
    shapes = []

    class Solver(BlockLU):
        def factor(self, matrix):
            shapes.append(matrix.shape)
            return super().factor(matrix)

    layout = BlockDiagonalLayout(np.arange(count), cells=count, block_size=1)
    rates = jnp.linspace(1.0, 2.0, count)
    linear = Linearized(lambda u, t: ok(-rates[None, None, :]), None, layout, Solver())

    def decay(u, t):
        return ok(-rates * u)

    def tangent(known):
        return adjoint_checks._with_exact_tangent(decay, linear, stage._replace(known=known), z)

    z = jnp.zeros(count)
    stage = Stage(jnp.ones(count), 0.5, jnp.float64(0), jnp.float64(1), jnp.float64(2))
    expected = -rates / (1 + 0.5 * rates)
    _, change = jax.jvp(tangent, (stage.known,), (stage.known,))
    np.testing.assert_allclose(change, expected)
    assert shapes == [(1, 1, count)]
    shapes.clear()
    solved = adjoint_checks._solved_to_rounding(decay, linear, stage, z)
    np.testing.assert_allclose(solved, expected)
    assert shapes and all(shape == (1, 1, count) for shape in shapes)
