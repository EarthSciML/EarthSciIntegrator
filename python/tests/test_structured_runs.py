"""Stiff runs whose matrices are stored by columns or cells, against runs with a dense matrix.

The two solve the same systems, whose condition numbers are below 1e4, so their states differ
by about 1e-12 of their size in a step. They are compared at 1e-10 after four steps.
"""

from functools import cache

import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator import run
from earthsci_integrator.errors import ConfigError
from earthsci_integrator.kernels.linear import (
    BandedLU,
    BlockLU,
    ReducedBlockLU,
    Reordered,
    StaticBlockLU,
)
from earthsci_integrator.program.forcing import ForcingEpochs
from earthsci_integrator.program.linearization import build_linearization
from earthsci_integrator.schedule import Control, ImexPartition, LinsolveSpec
from earthsci_integrator.tableau import tableau, tableau_names
from hand_built import context_of, leaf
from plain_linear import rounding
from plain_run import spec_of
from structured_operators import LEVELS, cell_problem, column_problem, scalar_problem

PROBLEMS = {
    "column": lambda: column_problem(border=False),
    "column with a pool": lambda: column_problem(border=True),
    "cells": cell_problem,
    "scalars": scalar_problem,
}
made = cache(lambda name: PROBLEMS[name]())
KINDS = [
    ("column", "banded"),
    ("column with a pool", "banded"),
    ("cells", "block_lu"),
    ("cells", "sparse_block_lu"),
    ("scalars", "static_block_lu"),
]
METHODS = [name for name in tableau_names() if tableau(name).family != "explicit_rk"]


def node_of(name, kind, alg, **options):
    problem = made(name)
    if alg == "IMEXEuler":
        *explicit, implicit = sorted(problem.operators, reverse=True)
        options["imex"] = ImexPartition(tuple(explicit), (implicit,))
        # The explicit part is stiff too, so its steps must be short.
        options["dt"] = 0.0005
    if alg == "Theta":
        options["theta"] = 0.55
    options = {"control": Control(abstol=1e-10, reltol=1e-10), "dt": 0.005, **options}
    return leaf("root", *problem.operators, alg=alg, linsolve=LinsolveSpec(kind=kind), **options)


@cache
def result_of(name, kind, alg):
    node = node_of(name, kind, alg)
    end = 4 * node.dt
    return run(spec_of(made(name), node, (0.0, end), end))


def linearization_of(name, kind, alg="Rodas4"):
    node, problem = node_of(name, kind, alg), made(name)
    positions = np.arange(problem.u0.size)
    return build_linearization(node, context_of(problem, node), positions)


@pytest.mark.parametrize("alg", METHODS)
@pytest.mark.parametrize(("name", "kind"), KINDS, ids=lambda value: str(value).replace(" ", "_"))
def test_a_stiff_run_agrees_with_a_dense_one(name, kind, alg):
    found, dense = result_of(name, kind, alg), result_of(name, "dense_lu", alg)
    assert found.succeeded and dense.succeeded
    np.testing.assert_allclose(found.states[-1], dense.states[-1], rtol=1e-10)
    for count in ("accepted", "rejected", "rhs_calls", "jacobians", "factorizations"):
        assert getattr(found, count) == getattr(dense, count)
    assert found.accepted == 4


@pytest.mark.parametrize(("name", "kind"), KINDS, ids=lambda value: str(value).replace(" ", "_"))
def test_one_factorization_solves_a_system_and_its_transpose(name, kind, rng):
    """As a leaf's step and its reverse do, in the order of the leaf's states."""
    problem, sigma = made(name), 400.0
    u, b = jnp.asarray(problem.u0), rng.normal(size=problem.u0.size)
    place = lambda states: states  # noqa: E731
    linear = linearization_of(name, kind).at_step(place, jnp.zeros(0), ForcingEpochs(()))
    dense = linearization_of(name, "dense_lu").at_step(place, jnp.zeros(0), ForcingEpochs(()))
    factors, usable = linear.factor(linear.jac(u, 0.1).value, sigma)
    assert np.all(usable)
    matrix = sigma * np.eye(u.size) - np.asarray(dense.jac(u, 0.1).value)
    for found, whole in (
        (linear.solve(factors, b), matrix),
        (linear.solver.solve_transposed(factors, b), matrix.T),
    ):
        expected = np.linalg.solve(whole, b)
        # Forming the matrix rounds each element once more.
        allowed = 2 * rounding(whole) * np.max(np.abs(expected))
        np.testing.assert_allclose(found, expected, rtol=0, atol=allowed)


def test_the_solver_and_the_storage_of_each_kind():
    column = linearization_of("column", "banded")
    # Level by level, a level's two species reach those of the next level.
    assert column.solver.solver == BandedLU(2 * LEVELS, 0, 2, 2)
    # The states come one after the other, and in each the levels of a column.
    assert column.layout.order[:: column.layout.columns].tolist() == [
        level + state * LEVELS * 3 for level in range(LEVELS) for state in range(2)
    ]
    bordered = linearization_of("column with a pool", "banded")
    assert bordered.solver.solver == BandedLU(2 * LEVELS, 1, 2, 2)

    for kind, solver in (("block_lu", BlockLU), ("sparse_block_lu", ReducedBlockLU)):
        cells = linearization_of("cells", kind)
        assert cells.layout.structure == "cell_block"
        assert isinstance(cells.solver, Reordered)
        assert isinstance(cells.solver.solver, solver)
    scalars = linearization_of("scalars", "static_block_lu")
    assert isinstance(scalars.solver, StaticBlockLU)
    assert [pivot.row for pivot in scalars.solver.reduction.pivots] == [3, 0, 2, 1]


def test_a_leaf_that_does_not_fit_its_solver_is_refused():
    for name, kind, reason in (
        ("cells", "banded", "operator 'exchange' has the locality 'stencil'"),
        ("scalars", "banded", "none of its operators has a vertical axis"),
        ("column", "block_lu", "operator 'mixing' joins cells"),
        ("cells", "static_block_lu", "block-diagonal over the same cells"),
    ):
        with pytest.raises(ConfigError, match=rf"'root'.*{kind}.*{reason}"):
            linearization_of(name, kind)
