"""The cases of spec/toy-problems.md §6: leaves whose linear systems are solved by GMRES or with
factors in single precision.

Each test has the name of its case, and the tolerances are those that the specification gives. A
state is compared relative to the largest magnitude that its component has over the run.
"""

from dataclasses import replace
from functools import cache

import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator import gradient, run, toy_problem
from earthsci_integrator.adjoint import prepare
from earthsci_integrator.conformance.adjoint_checks import dot_product_mismatch
from earthsci_integrator.errors import RunError, UnsupportedError
from earthsci_integrator.host.replay import clock_of_run
from earthsci_integrator.kernels.linear import LeafGMRES, make_solver, shifted
from earthsci_integrator.operators.interface import (
    BlockDiagonalLayout,
    DenseLayout,
    SparseBlockLayout,
    ok,
)
from earthsci_integrator.parse_schedule import build_run
from earthsci_integrator.problem import Problem, StateLayout
from earthsci_integrator.program.linearization import build_linearization
from earthsci_integrator.schedule import Control, LinsolveSpec, PrecisionRoles
from earthsci_integrator.tableau import tableau
from hand_built import Formula, context_of, leaf
from plain_adjoint import with_products
from plain_run import spec_of

DENSE = {"dense_lu": {}}
METHODS = {
    "Rodas4": {},
    "Rosenbrock23": {},
    "TRBDF2": {},
    "BackwardEuler linearized": {"implicit_solve": "linearized"},
    "IMEXEuler converged": {"imex": {"explicit": ["reaction"], "implicit": ["transport"]}},
    "IMEXEuler linearized": {
        "imex": {"explicit": ["reaction"], "implicit": ["transport"]},
        "implicit_solve": "linearized",
    },
}
OBSERVED = {"advection_reaction": "B", "photostationary_cells": "O3"}


def config_of(model, operators, method, linsolve, dt, factors="f64"):
    alg = method.split()[0]
    leaf = {"leaf": operators, "id": "implicit", "alg": alg, "linsolve": linsolve, "dt": "step"}
    raw = {
        "esm_integrator": "0.1.0",
        "model": f"toy:{model}",
        "schedule": {**leaf, **METHODS[method]},
        "step": {"dt": dt},
        "adjoint": {
            "functional": {"sum": OBSERVED[model], "over": "final"},
            "wrt": ["u0", "params:numeric"],
        },
    }
    if factors != "f64":
        raw["precision"] = {"implicit": {"factors": factors}}
    return raw


def advection(method, linsolve):
    """`advection_reaction` as one leaf, whose 128 unknowns are all coupled."""
    dt = 0.01 if "IMEX" in method else 0.05
    raw = config_of("advection_reaction", ["transport", "reaction"], method, linsolve, dt)
    problem = toy_problem("advection_reaction")
    return build_run(problem, raw, (0.0, 0.5), saveat=[0.1, 0.2, 0.3, 0.4, 0.5])


def photochemistry(method, refine=0, factors="f32"):
    linsolve = {"block_lu": {"pivot": False, "refine": refine}}
    raw = config_of("photostationary_cells", "photochemistry", method, linsolve, 60, factors)
    problem = toy_problem("photostationary_cells")
    return build_run(problem, raw, (0.0, 3600.0), saveat=[1200, 2400, 3600])


@cache
def direct(method):
    return run(advection(method, DENSE))


@cache
def double(method):
    return run(photochemistry(method, factors="f64"))


def difference(found, expected):
    """Return what the check `linsolve_agreement` bounds."""
    assert found.succeeded and expected.succeeded
    assert (found.accepted, found.rejected) == (expected.accepted, 0)
    largest = np.max(np.abs([found.states, expected.states]), axis=(0, 1))
    return np.max(np.abs(found.states - expected.states) / np.where(largest > 0, largest, 1.0))


def mismatch(spec):
    found = dot_product_mismatch(spec, gradient(spec))
    return max(found.macro_step, found.whole_run)


def drift(found, model):
    problem = toy_problem(model)
    start = problem.invariant_values(problem.u0)
    return np.max(np.abs(problem.invariant_values(found.states) - start) / np.abs(start))


@pytest.mark.parametrize(
    ("method", "options"),
    [
        *((method, {}) for method in METHODS),
        *((m, {"precond": "none", "restart": 20, "maxiter": 500}) for m in ("Rodas4", "TRBDF2")),
    ],
    ids=[*(f"ilu0 {m}" for m in METHODS), "restarted Rodas4", "restarted TRBDF2"],
)
def test_gmres_ilu0_and_gmres_restarted(method, options):
    spec = advection(method, {"gmres": options})
    found = run(spec)
    assert difference(found, direct(method)) <= 1e-10
    assert drift(found, "advection_reaction") <= 1e-10
    assert mismatch(spec) <= 1e-10


@pytest.mark.parametrize("method", ["Rodas4", "TRBDF2"])
def test_gmres_loose(method):
    spec = advection(method, {"gmres": {"rtol": 1e-8}})
    assert difference(run(spec), direct(method)) <= 1e-6
    assert mismatch(spec) <= 1e-6


CODES = {"Rodas4": "Unstable", "TRBDF2": "ConvergenceFailure"}


def fails(method, options):
    found = run(advection(method, {"gmres": options}))
    assert (found.retcode, found.failure.node) == (CODES[method], "implicit")
    return found


@pytest.mark.parametrize("method", CODES)
def test_gmres_missed(method):
    found = fails(method, {"precond": "none", "maxiter": 3})
    assert (found.accepted, found.failure.time) == (0, 0.0)


GAMMA = {"Rodas4": tableau("Rodas4").gamma, "TRBDF2": tableau("TRBDF2").A[-1][-1]}
FAILED_FACTOR = {"Rodas4": tableau("Rodas4").controller.qmin, "TRBDF2": 0.5}


@pytest.mark.parametrize("alg", FAILED_FACTOR)
@pytest.mark.parametrize("checked", [False, True])
def test_an_attempt_whose_solve_misses_is_tried_again_with_a_smaller_step(alg, checked):
    """A symmetric matrix with the condition number c leaves after n iterations a relative residual
    of at most 2 ((sqrt(c) - 1) / (sqrt(c) + 1))^n. `rtol` is this bound for the shorter step, and
    the first one, with a larger condition number, misses it. The tolerances of the leaf are so
    loose that no error rejects a step. A check of a document that a NaN fails does not end the
    run."""
    rates, iterations = np.linspace(1.0, 30.0, 40), 8
    whole, first, factor = np.arange(rates.size), 1.0, FAILED_FACTOR[alg]
    operator = Formula("a", whole, lambda u, p, t: -rates * u, lambda u, t: jnp.all(u == u))
    operator.depends_on_t = False
    operator.jac = lambda u, p, t, forcing: ok(jnp.diag(-rates))
    if not checked:
        operator.check = None
    problem = Problem(
        name="decay",
        layout=StateLayout.of({"x": rates.shape}),
        u0=1.0 / rates,
        param_names=(),
        p=np.zeros(0),
        tspan=(0.0, 1.0),
        operators={"a": operator},
    )
    diagonal = 1.0 / (factor * first * GAMMA[alg]) + rates
    root = np.sqrt(diagonal[-1] / diagonal[0])
    rtol = 2 * ((root - 1) / (root + 1)) ** iterations
    kinds = {
        "missed": LinsolveSpec(kind="gmres", precond="none", maxiter=iterations, rtol=rtol),
        "direct": LinsolveSpec(kind="dense_lu"),
    }
    found = {}
    for name, linsolve in kinds.items():
        control = Control(abstol=1e3, reltol=1e3, dt0=first)
        node = leaf("root", "a", alg=alg, dt=None, linsolve=linsolve, control=control)
        result = run(spec_of(problem, node, (0.0, 1.0), 1.0, history=True))
        assert result.succeeded
        found[name] = result.tape.records[0].steps[0][1], result.rejected
    assert found["direct"] == (first, 0)
    # The later steps grow again until a solve misses.
    step, rejected = found["missed"]
    assert step == factor * first and rejected >= 1


@pytest.mark.parametrize(("method", "maxiter"), [("Rodas4", 9), ("TRBDF2", 16)])
def test_gmres_fallback(method, maxiter):
    """ILU(0) needs 9 iterations, and without a preconditioner the systems of Rodas4 need 10."""
    options, fallback = {"precond": "none"}, {"fallback": "bjacobi_ilu0"}
    fails(method, {**options, "maxiter": maxiter})
    fails(method, {**options, "maxiter": 8, **fallback})
    found = run(advection(method, {"gmres": {**options, "maxiter": maxiter, **fallback}}))
    expected = direct(method)
    assert difference(found, expected) <= 1e-10
    assert found.factorizations == expected.factorizations


def test_gmres_defaults():
    """The matrix takes each unknown to the next, in a circle. No iteration but the last of as many
    as there are unknowns makes the residual smaller."""
    size = 1024
    unknowns = np.arange(size)
    after = (unknowns + 1) % size
    rows, columns = np.concatenate([unknowns] * 2), np.concatenate([unknowns, after])
    layout = SparseBlockLayout(unknowns, 1, rows, columns)
    matrix = np.concatenate([np.zeros(size), np.ones(size)])[:, None]
    b = np.zeros(size)
    b[0] = 1.0

    def solved(**options):
        solver = make_solver(LinsolveSpec(kind="gmres", precond="none", **options), layout)
        factors, usable = solver.factor(jnp.asarray(matrix))
        assert np.all(usable)
        return solver, solver.attempt(factors, jnp.asarray(b))

    solver, found = solved()
    (own,) = solver.solvers
    assert (own.restart, own.maxiter, own.rtol) == (30, 300, 1e-12)
    assert not found.converged[0] and found.iterations[0] == 300
    assert np.all(np.isnan(found.x))
    _, found = solved(restart=size, maxiter=size)
    assert found.converged[0] and found.iterations[0] == size
    np.testing.assert_allclose(found.x, np.eye(size)[1], atol=1e-12)


def test_the_preconditioner_of_a_leaf_is_ilu0_by_default():
    layout = SparseBlockLayout(np.arange(1), 1, np.zeros(1, int), np.zeros(1, int))
    default, named = (
        make_solver(LinsolveSpec(kind="gmres", precond=name), layout).solvers[0].preconditioner
        for name in (None, "bjacobi_ilu0")
    )
    assert type(default) is type(named)


def linear_problem(matrix, u0, *, by_cell=True):
    """Return u' = J u, with a state per cell if `by_cell`, or in one block."""
    matrix, size = np.asarray(matrix, float), len(u0)
    operator = with_products(Formula("linear", np.arange(size), lambda u, p, t: matrix @ u))
    operator.depends_on_t = False
    if by_cell:
        operator.layout = BlockDiagonalLayout(np.arange(size), cells=size, block_size=1)
        value = np.diag(matrix)[None, None]
    else:
        operator.layout = DenseLayout(np.arange(size))
        value = matrix
    operator.jac = lambda u, p, t, forcing: ok(jnp.asarray(value))
    return Problem(
        name="linear",
        layout=StateLayout.of({"x": (size,)}),
        u0=np.asarray(u0, float),
        param_names=(),
        p=np.zeros(0),
        tspan=(0.0, 1.0),
        operators={"linear": operator},
    )


def one_step(problem, linsolve, alg="BackwardEuler", **options):
    """Return a run of one step of length 1, with a gradient by the initial state."""
    leaf = {"leaf": "linear", "id": "implicit", "alg": alg, "dt": 1, "linsolve": linsolve}
    raw = {
        "esm_integrator": "0.1.0",
        "model": "toy:linear",
        "schedule": {**leaf, **options},
        "step": {"dt": 1},
        "adjoint": {"functional": {"sum": "x", "over": "final"}, "wrt": ["u0"]},
    }
    return build_run(problem, raw, (0.0, 1.0))


SCOPED = {"gmres": {"precond": "none", "maxiter": 1}}


@pytest.mark.parametrize("scope", ["cell", "shard", "global"])
def test_gmres_scope(scope):
    problem = linear_problem(np.diag([-1.0, -2.0]), [1.0, 1.0])
    options = {"implicit_solve": "linearized", "control": {"dt_scope": scope}}
    if scope == "shard":
        options["partition"] = {"shards": 1}
    found = run(one_step(problem, SCOPED, **options))
    np.testing.assert_allclose(found.final_state, [1 / 2, 1 / 3], rtol=1e-12)


def test_unknowns_in_one_system_need_more_iterations_than_cells():
    problem = linear_problem(np.diag([-1.0, -2.0]), [1.0, 1.0], by_cell=False)
    assert run(one_step(problem, SCOPED, implicit_solve="linearized")).retcode == "Unstable"


def test_gmres_zero():
    spec = advection("Rodas4", {"gmres": {}})
    node, problem = spec.config.schedule, spec.problem
    made = build_linearization(node, context_of(problem, node), np.arange(problem.u0.size))
    assert isinstance(made.solver, LeafGMRES) and made.layout.cells == 1
    jacobian = made.jacobian(jnp.asarray(problem.u0), jnp.asarray(problem.p), 0.0, ()).value
    factors, usable = made.solver.factor(shifted(made.layout, jacobian, 1.0 / (0.05 * 0.25)))
    assert np.all(usable)
    for transposed in (False, True):
        found = made.solver.attempt(factors, jnp.zeros(problem.u0.size), transposed=transposed)
        assert found.converged[0] and found.iterations[0] == 0
        assert not np.any(found.x)


def test_gmres_residual():
    """The system has no solution, and the second component of its residual is always 9. With a
    second rotated diagonal element of the size of rounding, the estimate of the residual can be
    anything, even zero, so nothing is said of it here."""
    matrix, b = np.array([[1.0, 2.0], [0.0, 0.0]]), np.array([6.0, 9.0])
    rows, columns = np.array([0, 0, 1]), np.array([0, 1, 1])
    layout = SparseBlockLayout(np.arange(2), 1, rows, columns)
    spec = LinsolveSpec(kind="gmres", precond="none", restart=2, maxiter=2)
    solver = make_solver(spec, layout)
    factors, usable = solver.factor(jnp.asarray(matrix[rows, columns][:, None]))
    assert np.all(usable)
    found = solver.attempt(factors, jnp.asarray(b))
    assert not found.converged[0] and found.iterations[0] == 2
    assert np.all(np.isnan(found.x))


def test_gmres_transpose():
    """The stage starts at rest, so its own systems are zero. One iteration leaves a relative
    residual of 1/sqrt(10) in the transposed system: enough for `rtol`, and too much for the
    adjoint of a converged stage."""
    problem = linear_problem(np.diag([0.0, -1.0]), [0.0, 0.0], by_cell=False)
    options = {"precond": "none", "rtol": 0.5, "maxiter": 1}
    layout = SparseBlockLayout(np.arange(2), 1, np.arange(2), np.arange(2))
    solver = make_solver(LinsolveSpec(kind="gmres", **options), layout)
    factors, _ = solver.factor(jnp.array([[1.0], [2.0]]))
    x, b = solver.solve(factors, jnp.ones(2)), np.ones(2)
    rest = np.linalg.norm(b - np.diag([1.0, 2.0]) @ x) / np.linalg.norm(b)
    np.testing.assert_allclose(rest, 1 / np.sqrt(10), rtol=1e-14)

    spec = one_step(problem, {"gmres": options})
    assert run(spec).succeeded
    with pytest.raises(RunError, match=r"not solved.*'implicit'.*step from t = 0\.0 of size 1\.0"):
        gradient(spec)
    enough = one_step(problem, {"gmres": {**options, "maxiter": 2}})
    np.testing.assert_allclose(gradient(enough).u0, [1.0, 0.5], rtol=1e-14)


@pytest.mark.parametrize("method", ["Rosenbrock23", "TRBDF2"])
def test_single_unrefined(method):
    spec = photochemistry(method)
    found = difference(run(spec), double(method))
    assert found <= 1e-6
    if method == "Rosenbrock23":
        assert found > 1e-12
    assert mismatch(spec) <= 1e-6


@pytest.mark.parametrize("method", ["Rosenbrock23", "TRBDF2"])
def test_single_one(method):
    assert mismatch(photochemistry(method, refine=1)) <= 1e-10


@pytest.mark.parametrize("method", ["Rosenbrock23", "TRBDF2"])
def test_single_refined(method):
    spec = photochemistry(method, refine=2)
    found = run(spec)
    assert difference(found, double(method)) <= 1e-12
    assert drift(found, "photostationary_cells") <= 1e-12
    assert mismatch(spec) <= 1e-12


ILL = np.array([[1.0, 1.0], [1.0, 1.0 + 3 * 2.0**-25]])


def reversed_step(blocks, seed, refine=0):
    """Return the adjoint of one BackwardEuler step of length 1 from rest, whose transposed systems
    have these blocks as their matrices and `seed` as the right-hand side."""
    blocks = np.asarray(blocks)
    cells = len(blocks)
    jacobian = np.eye(2)[..., None] - np.moveaxis(blocks, 0, -1)

    def value(u, p, t):
        return jnp.einsum("ijc,jc->ic", jacobian, u.reshape(2, cells)).ravel()

    operator = with_products(Formula("linear", np.arange(2 * cells), value))
    operator.depends_on_t = False
    operator.layout = BlockDiagonalLayout(np.arange(2 * cells), cells=cells, block_size=2)
    operator.jac = lambda u, p, t, forcing: ok(jnp.asarray(jacobian))
    problem = Problem(
        name="linear",
        layout=StateLayout.of({"x": (cells,), "y": (cells,)}),
        u0=np.zeros(2 * cells),
        param_names=(),
        p=np.zeros(0),
        tspan=(0.0, 1.0),
        operators={"linear": operator},
    )
    spec = one_step(problem, {"block_lu": {"refine": refine}})
    precision = {"implicit": PrecisionRoles(factors="f32")}
    spec = replace(spec, config=replace(spec.config, precision=precision))
    spec, sweep, *_ = prepare(spec)
    forward = run(spec)
    assert forward.succeeded
    sweep.begin(clock_of_run(spec, forward.tape), forward.checkpoints)
    carry = sweep.take_back(
        sweep.cotangents(np.asarray(seed, float).T.ravel()),
        next(sweep.backwards()),
        with_outputs=False,
    )
    return sweep.on_host(carry).u.reshape(2, cells).T


MISSED = r"not solved to its tolerance in schedule node 'implicit', in the step from t = 0\.0"


def test_single_missed():
    """The residual is taken for each block. Over both together it would be small enough, since
    the second block is solved exactly and has a large right-hand side."""
    seed = np.array([[1.0, -1.0], [1024.0, 0.0]])
    single = ILL.astype(np.float32)
    x = np.linalg.solve(single.T.astype(float), seed[0])
    rest = np.linalg.norm(seed[0] - ILL.T @ x)
    assert rest > 0.01 * np.linalg.norm(seed[0])
    assert rest < 0.01 * np.linalg.norm(seed)
    with pytest.raises(RunError, match=MISSED):
        reversed_step([ILL, np.eye(2)], seed)
    # Beside a block that is not ill-conditioned, the second one is no miss.
    np.testing.assert_allclose(
        reversed_step([2 * np.eye(2), np.eye(2)], seed), [[0.5, -0.5], [1024.0, 0.0]]
    )


@pytest.mark.parametrize(
    ("linsolve", "factors", "named"),
    [
        ({"block_lu": {"refine": 2}}, "f64", r"refine above 0.*'block_lu'.*factors in f64"),
        ({"gmres": {}}, "f32", r"factors in f32.*'gmres'"),
        ({"gmres": {"fallback": "asm_lu"}}, "f64", r"'gmres'.*fallback 'asm_lu'"),
    ],
)
def test_the_refusals(linsolve, factors, named):
    model = "photostationary_cells"
    raw = config_of(model, "photochemistry", "TRBDF2", linsolve, 60, factors)
    with pytest.raises(UnsupportedError, match=named):
        build_run(toy_problem(model), raw, (0.0, 3600.0))
