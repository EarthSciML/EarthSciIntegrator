"""Runs of a `solve` node, and the same solves in plain NumPy."""

import numpy as np

import plain_solve as plain
from earthsci_integrator.host.driver import run
from earthsci_integrator.operators.interface import AlgebraicEquations, DenseLayout
from earthsci_integrator.operators.toy_algebraic import ToyResidual
from earthsci_integrator.problem import Problem, RunOptions, RunSpec, StateLayout
from earthsci_integrator.schedule import (
    Converged,
    LinsolveSpec,
    MacroStep,
    NonlinearMethod,
    RunConfig,
    SolveNode,
)

TOLERANCE = 1e-12
RESIDUAL = Converged(residual=TOLERANCE)
DENSE = LinsolveSpec(kind="dense_lu")
BLOCK = LinsolveSpec(kind="block_lu", pivot=True)
SPARSE = LinsolveSpec(kind="sparse_block_lu")


def algebraic(value, derivative, u0, *, layout=None, p=(), names=None, **equations) -> Problem:
    """Return a model whose only states are the unknowns z of one algebraic operator."""
    u0 = np.asarray(u0, float)
    operator = ToyResidual(
        name="g",
        layout=DenseLayout(np.arange(u0.size)) if layout is None else layout,
        value=lambda z, p, _: value(z, p),
        derivative=lambda z, p, _: derivative(z, p),
    )
    return Problem(
        name="algebraic",
        layout=StateLayout.of({"z": (u0.size,)}),
        u0=u0,
        param_names=tuple(names or (f"p{i}" for i in range(len(p)))),
        p=np.asarray(p, float),
        tspan=(0.0, 1.0),
        operators={"g": operator},
        algebraic={"g": AlgebraicEquations(**equations)},
    )


def solve_node(problem, node_id="root", *, warm_start="previous", **method) -> SolveNode:
    """Return a node that solves the problem's one algebraic operator."""
    (name,) = problem.algebraic
    positions = problem.operators[name].writes
    return SolveNode(
        id=node_id,
        operator=name,
        unknowns=tuple(v.name for v in problem.layout.variables if v.offset in positions),
        method=NonlinearMethod(**{"converged": RESIDUAL, "linsolve": DENSE, **method}),
        warm_start=warm_start,
    )


def spec_of(problem, node, *, dt=1.0, tf=1.0, history=True) -> RunSpec:
    return RunSpec(
        problem=problem,
        config=RunConfig(model=problem.name, schedule=node, step=MacroStep(dt=dt)),
        tspan=(0.0, tf),
        output_times=np.array([tf]),
        options=RunOptions(history=history),
    )


def solve(problem, *, warm_start="previous", **method):
    """Return the run of one macro step that solves the problem's equations."""
    return run(spec_of(problem, solve_node(problem, warm_start=warm_start, **method)))


def equations_of(problem, *, by_cell=False, independent=True, lower=None, upper=None, scale=None):
    """Return the equations of a problem all of whose states are unknowns, for `plain_solve`."""
    (operator,) = problem.operators.values()
    p, layout, size = problem.p, operator.layout, problem.u0.size
    blocks = None
    if by_cell:
        blocks = list(np.arange(size).reshape(-1, layout.cells).T)

    def dense(z):
        matrix = np.asarray(operator.jac(z, p, 0.0, ()).value)
        if matrix.ndim == 2:
            return matrix
        whole = np.zeros((size, size))
        for cell in range(layout.cells):
            own = np.arange(cell, size, layout.cells)
            whole[np.ix_(own, own)] = matrix[:, :, cell]
        return whole

    return plain.Equations(
        residual=lambda z: np.asarray(operator.rhs(z, p, 0.0, ()).value),
        jacobian=dense,
        size=size,
        lower=lower,
        upper=upper,
        scale=scale,
        blocks=blocks,
        independent=by_cell and independent,
    )


def assert_same_work(result, counts):
    """Assert that a run made the evaluations that a plain solve counted."""
    made = {name: value for name, value in result.solves._asdict().items() if value}
    assert made == {name: value for name, value in counts.items() if value}
