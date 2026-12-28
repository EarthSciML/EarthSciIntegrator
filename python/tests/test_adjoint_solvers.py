"""Gradients of runs whose matrices are stored by columns or cells, against a dense matrix.

The tests of each family compare the solvers of block-diagonal matrices in the same way.
"""

from functools import cache

import numpy as np
import pytest

from earthsci_integrator import gradient
from implicit_gradients import SOLVED
from plain_adjoint import differentiating, differs, with_products
from plain_run import spec_of
from test_structured_runs import KINDS, PROBLEMS, node_of

OBSERVED = {"column": "b", "column with a pool": "pool", "cells": "free", "scalars": "d"}


@cache
def gradient_of(name, kind, alg):
    problem, node = PROBLEMS[name](), node_of(name, kind, alg)
    for operator in problem.operators.values():
        with_products(operator)
    end = 4 * node.dt
    spec = differentiating(spec_of(problem, node, (0.0, end), end), OBSERVED[name], wrt=("u0",))
    return gradient(spec).u0


@pytest.mark.parametrize("alg", ["Rosenbrock23", "Rodas4", "TRBDF2", "Theta", "IMEXEuler"])
@pytest.mark.parametrize(("name", "kind"), KINDS, ids=lambda value: str(value).replace(" ", "_"))
def test_a_gradient_agrees_with_that_of_a_dense_run(name, kind, alg):
    found, dense = gradient_of(name, kind, alg), gradient_of(name, "dense_lu", alg)
    assert np.count_nonzero(dense) > dense.size / 2
    assert differs(found, dense) <= SOLVED
