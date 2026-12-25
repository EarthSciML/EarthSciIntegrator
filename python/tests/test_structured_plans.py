"""Plans whose matrices are stored by columns or cells, against a dense matrix.

Each case is a golden plan of the conformance suite, perhaps with another `linsolve`. The
solutions of one system are compared with NumPy's within `plain_linear.rounding`, twice, since
forming the matrix rounds too. The systems of the runs have condition numbers below 100 and the
runs take a few hundred steps, so their ends are compared at 1e-10.
"""

import json
import shutil
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator import load_plan, run
from earthsci_integrator.kernels.linear import (
    BandedLU,
    DecoupledSolver,
    ReducedBlockLU,
    StaticBlockLU,
    make_solver,
    shifted,
)
from earthsci_integrator.problem import StateVariable
from earthsci_integrator.program.context import build_context
from earthsci_integrator.program.forcing import ForcingEpochs
from earthsci_integrator.program.linearization import build_linearization
from earthsci_integrator.program.storage import _number_along, in_cells
from earthsci_integrator.schedule import LeafNode, LinsolveSpec, walk
from plain_linear import rounding
from planner import needs_compiler
from test_plan_files import PLANS

pytestmark = needs_compiler


def objects(value):
    """Yield every JSON object inside a value."""
    if isinstance(value, dict):
        yield value
        value = list(value.values())
    for each in value if isinstance(value, list) else ():
        yield from objects(each)


def loaded(directory, name, kind=None):
    """Load a golden plan, with another `linsolve` if `kind` is given.

    Leaves choose one step for all cells, whatever the plan says, because this runtime has no
    other scope.
    """
    copied = directory / f"{name.replace('/', '-')}-{kind}"
    shutil.copytree(PLANS / "fixtures" / f"{name}.golden", copied)
    raw = json.loads((copied / "plan.json").read_text())
    for each in objects(raw["schedule"]):
        if "dt_scope" in each:
            each["dt_scope"] = "global"
        if "linsolve" in each and kind is not None:
            each["linsolve"] = {kind: {}}
    (copied / "plan.json").write_text(json.dumps(raw))
    return load_plan(copied).spec


def implicit_leaf(spec):
    (node,) = (
        node
        for node in walk(spec.config.schedule)
        if isinstance(node, LeafNode) and node.linsolve is not None
    )
    context = build_context(spec)
    names = node.operators if node.imex is None else node.imex.implicit
    return build_linearization(node, context, context.positions(node), names)


def solve(linearization, problem, b, sigma=20.0):
    """Return the leaf's Jacobian, and the solutions of its system and of the transposed one."""
    positions = linearization.layout.positions
    u = jnp.asarray(problem.u0 * (1.0 + 0.1 * np.sin(np.arange(problem.u0.size))))

    @jax.jit
    def program(b):
        linear = linearization.at_step(
            lambda x: u.at[positions].set(x), jnp.asarray(problem.p), ForcingEpochs(())
        )
        jacobian = linear.jac(u[positions], jnp.float64(problem.tspan[0])).value
        factors, usable = linear.factor(jacobian, sigma)
        x, y = linear.solve(factors, b), linear.solver.solve_transposed(factors, b)
        return jacobian, usable, x, y

    jacobian, usable, x, y = program(b)
    assert np.all(usable)
    return np.asarray(jacobian), x, y


def agree(jacobian, b, x, y, sigma=20.0):
    matrix = sigma * np.eye(b.size) - jacobian
    for found, whole in ((x, matrix), (y, matrix.T)):
        expected = np.linalg.solve(whole, b)
        allowed = 2 * rounding(whole) * np.max(np.abs(expected))
        np.testing.assert_allclose(found, expected, rtol=0, atol=allowed)


CASES = [
    ("toy_column_imex/rodas4", None, BandedLU(12, 0, 2, 2)),
    ("toy_column_imex/imex", None, BandedLU(12, 0, 2, 2)),
    ("toy_column_mixed/bordered", None, BandedLU(22, 3, 13, 13)),
    ("toy_column_mixed/single", None, BandedLU(44, 6, 26, 26)),
    ("toy_column_staggered/rodas4", None, BandedLU(9, 0, 3, 3)),
    ("column_contraction/auto", None, BandedLU(5, 0, 4, 4)),
    ("cell_block_wide/rodas4", None, ReducedBlockLU),
    ("cell_block_leaf/rodas4", "sparse_block_lu", ReducedBlockLU),
    ("pointwise_chemistry/named", "static_block_lu", StaticBlockLU),
]


@pytest.mark.parametrize(("name", "kind", "solver"), CASES, ids=lambda value: str(value))
def test_the_solutions_of_a_plans_systems(name, kind, solver, tmp_path, rng):
    spec, dense = loaded(tmp_path, name, kind), loaded(tmp_path, name, "dense_lu")
    linearization = implicit_leaf(spec)
    own = linearization.solver
    if isinstance(own, DecoupledSolver):  # some states are advanced by frozen operators alone
        own = own.solver
    if isinstance(solver, BandedLU):
        assert own.solver == solver
    else:
        assert isinstance(own, solver)
    b = rng.normal(size=linearization.layout.positions.size)
    _, x, y = solve(linearization, spec.problem, b)
    jacobian, _, _ = solve(implicit_leaf(dense), spec.problem, b)
    agree(jacobian, b, x, y)


@pytest.mark.parametrize("kind", ["block_lu", "sparse_block_lu"])
def test_a_planned_operator_stores_its_jacobian_by_cells(kind, tmp_path, rng):
    spec = loaded(tmp_path, "cell_block_wide/rodas4")
    dense = implicit_leaf(loaded(tmp_path, "cell_block_wide/rodas4", "dense_lu"))
    problem, linsolve = spec.problem, LinsolveSpec(kind=kind)
    (operator,) = (entry.operator for entry in dense.entries)
    layout = in_cells(problem.layout, dense.layout.positions, [operator], "root", kind)
    stored = operator.stored_as(layout)
    linearization = replace(
        dense,
        layout=layout,
        solver=make_solver(linsolve, layout),
        entries=(dense.entries[0]._replace(operator=stored, add=lambda whole, part: whole + part),),
    )
    b = rng.normal(size=layout.positions.size)
    _, x, y = solve(linearization, problem, b)
    jacobian, _, _ = solve(dense, problem, b)
    agree(jacobian, b, x, y)
    assert shifted(layout, stored.jac(problem.u0, problem.p, 0.0, ()).value, 1.0).shape == (
        layout.shape
    )


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("toy_column_imex/trbdf2", None),
        ("toy_column_imex/imex", None),
        ("toy_column_staggered/rodas4", None),
        ("cell_block_wide/rodas4", None),
        ("pointwise_chemistry/named", "static_block_lu"),
    ],
)
def test_a_run_of_a_plan_agrees_with_a_dense_one(name, kind, tmp_path):
    found, dense = (run(loaded(tmp_path, name, each)) for each in (kind, "dense_lu"))
    assert found.succeeded and dense.succeeded
    assert (found.accepted, found.rejected) == (dense.accepted, dense.rejected)
    largest = np.max(np.abs(dense.states[-1]))
    np.testing.assert_allclose(found.states[-1], dense.states[-1], rtol=0, atol=1e-10 * largest)


def test_a_scalar_state_has_one_element_along_no_dimension():
    """A leaf stored by columns can have one, as a state of the border or to be refused."""
    state = StateVariable(name="pool", offset=3, shape=(), index_sets=())
    assert _number_along(state, []).tolist() == [0]
