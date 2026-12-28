"""The runs whose gradients the tests of the implicit adjoints check, and how they do it."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from earthsci_integrator import gradient, toy_problem
from earthsci_integrator.operators.interface import BlockDiagonalLayout, DenseLayout, ok
from earthsci_integrator.problem import Problem, StateLayout
from earthsci_integrator.schedule import LinsolveSpec, MacroStep
from exact_operators import small_problem
from hand_built import Formula, leaf
from plain_adjoint import differentiating, differs, with_products
from plain_run import spec_of
from recorded_runs import BLOCKS, DENSE, TIGHT

SOLVED = 1e-10
"""Between two gradients that solve the same systems in another way.

Each solution has a relative error of rounding times the condition number of the step's matrix,
which is at most a few thousand in these runs, and a run has at most a few hundred solutions.
"""

OVER = ("final", "time")
CHOSEN = replace(TIGHT, reltol=1e-4, abstol=1e-6)
EXACT = replace(TIGHT, reltol=1e-9, abstol=1e-11)
"""For fixed steps, whose stages are then solved well enough to compare the derivatives there with
differences of runs that solve them to rounding."""
CELLS = 4


def _quadratic():
    """Two states with a slope that depends on time."""
    problem = small_problem()
    with_products(problem.operators["quadratic"])
    return problem, "quadratic", "x", 1.0


def _oscillator():
    """The toy problem with a rate of 3000 per unit of time, with its own products."""
    return toy_problem("van_der_pol/stiff"), "oscillator", "y", 0.5


PROBLEMS = {"nonstiff": _quadratic, "stiff": _oscillator}


def one_leaf(name, alg, over, *, chosen=False, linsolve=DENSE, **options):
    """Return a run of a leaf that is the whole schedule. Its fixed steps differ in size."""
    problem, operator, variable, end = PROBLEMS[name]()
    if chosen:
        options = {"dt": None, "control": CHOSEN, **options}
    else:
        options = {"dt": 0.1 * end, "control": EXACT, **options}
    node = leaf("root", operator, alg=alg, linsolve=linsolve, **options)
    step = MacroStep(dt=None if chosen else 0.25 * end)
    spec = spec_of(problem, node, (0.0, end), None, (0.35 * end, end), step=step)
    return differentiating(spec, variable, over)


def chain(u, p, t):
    """Four species in each cell. Every one turns into the next, and the last pair back."""
    a, b, c, d = u.reshape(4, CELLS)
    first, second, third = p[0] * a * b, p[1] * b, p[0] * c * d
    return jnp.concatenate([-first, first - second, second - third + p[2] * d, third - p[2] * d])


def cells(alg, linsolve, **options):
    """Return a run of a stiff nonlinear chain of reactions in independent cells.

    The operator is dense, with known zeros, if `linsolve` is `None` or `DENSE`, and has a block
    for each cell otherwise. With `None` the runtime chooses the solver.
    """
    operator = with_products(Formula("chain", np.arange(4 * CELLS), chain))
    operator.depends_on_t = False
    entries = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 1), (2, 2), (2, 3), (3, 2), (3, 3)]
    rows, columns = np.array(
        [(CELLS * i + c, CELLS * j + c) for i, j in entries for c in range(4)]
    ).T
    whole = jax.jacfwd(lambda u, p, t: chain(u, p, t))
    if linsolve is None or linsolve.kind == "dense_lu":
        operator.layout = DenseLayout(operator.writes, pattern=(rows, columns))
        operator.jac = lambda u, p, t, forcing: ok(whole(u, p, t))
    else:
        operator.layout = BlockDiagonalLayout(operator.writes, cells=CELLS, block_size=4)
        operator.jac = lambda u, p, t, forcing: ok(
            jnp.einsum("icjc->ijc", whole(u, p, t).reshape(4, CELLS, 4, CELLS))
        )
    problem = Problem(
        name="chain",
        layout=StateLayout.of({name: (CELLS,) for name in "abcd"}),
        u0=np.linspace(0.2, 1.5, 4 * CELLS),
        param_names=("fast", "middle", "back"),
        p=np.array([50.0, 20.0, 3.0]),
        tspan=(0.0, 1.0),
        operators={"chain": operator},
    )
    linsolve = linsolve or LinsolveSpec(kind="dense_lu", automatic=True)
    node = leaf("root", "chain", alg=alg, linsolve=linsolve, **{"dt": 0.005, **options})
    return differentiating(spec_of(problem, node, (0.0, 0.1), None, step=MacroStep(dt=0.05)), "c")


BLOCK_SOLVERS = {
    "blocks": BLOCKS,
    "blocks without pivoting": LinsolveSpec(kind="block_lu", pivot=False),
}


def assert_solver_agrees_with_dense(linsolve, alg, **options):
    expected = gradient(cells(alg, DENSE, **options))
    made = gradient(cells(alg, linsolve, **options))
    assert differs(made.u0, expected.u0) <= SOLVED
    assert differs(made.p, expected.p) <= SOLVED


def assert_the_loop_agrees(spec):
    """Compare the reverse of the stages as the iterations of a loop with that written out.

    Both take the same solutions of the same systems, and only sums differ in their grouping.
    """
    expected = gradient(replace(spec, options=replace(spec.options, compile_size="unrolled")))
    made = gradient(replace(spec, options=replace(spec.options, compile_size="loop")))
    assert differs(made.u0, expected.u0) <= 1e-12
    assert differs(made.p, expected.p) <= 1e-12
