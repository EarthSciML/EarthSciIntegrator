"""Gradients of runs with the Rosenbrock methods, against three oracles.

`plain_adjoint.assert_gradient_is_right` states the oracles, and `implicit_gradients.SOLVED` the
tolerance for the first of them.
"""

import numpy as np
import pytest

from earthsci_integrator import UnsupportedError, gradient
from implicit_gradients import (
    BLOCK_SOLVERS,
    OVER,
    SOLVED,
    assert_solver_agrees_with_dense,
    assert_the_loop_agrees,
    one_leaf,
)
from plain_adjoint import assert_gradient_is_right
from test_rosenbrock import METHODS


@pytest.mark.parametrize("over", OVER)
@pytest.mark.parametrize("problem", ["nonstiff", "stiff"])
@pytest.mark.parametrize("alg", METHODS)
def test_fixed_steps(alg, problem, over):
    assert_gradient_is_right(one_leaf(problem, alg, over), SOLVED)


@pytest.mark.parametrize(("problem", "over"), [("nonstiff", "final"), ("stiff", "time")])
@pytest.mark.parametrize("alg", METHODS)
def test_steps_that_the_leaf_chose(alg, problem, over):
    assert_gradient_is_right(one_leaf(problem, alg, over, chosen=True), SOLVED)


@pytest.mark.parametrize("solver", BLOCK_SOLVERS)
@pytest.mark.parametrize("alg", ["Rosenbrock23", "Rodas4"])
def test_every_solver_agrees_with_dense(alg, solver):
    assert_solver_agrees_with_dense(BLOCK_SOLVERS[solver], alg)


@pytest.mark.parametrize("alg", ["Rosenbrock23", "KPP_Ros4", "Rodas5P"])
def test_stages_in_a_loop(alg):
    assert_the_loop_agrees(one_leaf("nonstiff", alg, "time"))


def test_the_products_that_are_needed():
    """A gradient of the state alone needs none of the parameters."""
    spec = one_leaf("nonstiff", "Rodas4", "final")
    operator = spec.problem.operators["quadratic"]
    expected = gradient(spec)
    needed = {
        ("u0", "params:numeric"): ("ft_vjp_p", "hess_p", "vjp_p"),
        ("u0",): ("ft_vjp_u", "hess_u", "vjp_u"),
    }
    for wrt, products in needed.items():
        object.__setattr__(spec.config.adjoint, "wrt", wrt)
        np.testing.assert_array_equal(gradient(spec).u0, expected.u0)
        for product in products:
            delattr(operator, product)
            with pytest.raises(UnsupportedError, match=f"'quadratic', which has no {product}"):
                gradient(spec)
