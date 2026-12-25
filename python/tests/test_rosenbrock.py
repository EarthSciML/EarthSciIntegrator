"""The Rosenbrock methods, one step at a time, and the fixed-step leaf that takes them.

The expected steps are written in NumPy from the formulas of spec/methods.md §4, with
`numpy.linalg.solve` in place of the runtime's own factorization. The two solve the same
systems by different arithmetic, so they agree to the rounding of a solution, which grows
with the condition number of the matrix sigma I - J. `step_tolerance` allows that for each
stage, relative to the largest number in the step.
"""

from functools import partial
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator import build_run, toy_problem
from earthsci_integrator import run as run_whole
from earthsci_integrator.errors import UnsupportedError
from earthsci_integrator.kernels.linear import make_solver
from earthsci_integrator.kernels.linearized import Linearized
from earthsci_integrator.kernels.rosenbrock import rosenbrock_step
from earthsci_integrator.numerics import call_operator
from earthsci_integrator.operators.interface import DenseLayout, Evaluation, ok
from earthsci_integrator.program.carry import initial_carry, make_interval
from earthsci_integrator.program.status import ReturnCode
from earthsci_integrator.schedule import LinsolveSpec
from earthsci_integrator.tableau import tableau, tableau_names
from exact_operators import cell_problem, small_problem
from hand_built import (
    FORMS,
    Formula,
    compiled,
    context_of,
    equal_steps,
    failing,
    inputs_of,
    leaf,
    run,
    step_table,
    with_operators,
)
from plain_linear import rounding

METHODS = tuple(name for name in tableau_names() if tableau(name).family == "rosenbrock")
DENSE, BLOCK = LinsolveSpec(kind="dense_lu"), LinsolveSpec(kind="block_lu")

methods = pytest.mark.parametrize("alg", METHODS)
forms = pytest.mark.parametrize("form", FORMS)


# The step in plain NumPy


def plain_step(tab, f, jac, ft, u, t, h):
    """Take one step. `jac` returns a whole matrix, and `ft` is `None` for no such term.

    Returns the new state, the error estimate, the stage states, the tolerance to compare
    them at, and the right-hand side at the new state for Rosenbrock23.
    """
    identity, zero = np.eye(u.size), np.zeros(u.size)
    slope_t = zero if ft is None else ft(u, t)
    if tab.form == "rosenbrock23":
        d = tab.d
        w = identity - h * d * jac(u, t)
        f0 = f(u, t)
        k1 = np.linalg.solve(w, f0 + h * d * slope_t)
        middle = u + h / 2 * k1
        f1 = f(middle, t + h / 2)
        k2 = np.linalg.solve(w, f1 - k1) + k1
        new = u + h * k2
        f2 = f(new, t + h)
        k3 = np.linalg.solve(w, f2 - tab.c32 * (k2 - f1) - 2 * (k1 - f0) + h * d * slope_t)
        error = h / 6 * (k1 - 2 * k2 + k3)
        return SimpleNamespace(
            u=new,
            error=error,
            stages=[u, middle],
            last_f=f2,
            atol=step_tolerance(tab, w, u, h * k1, h * k2, h * tab.c32 * k2),
        )
    w = identity / (h * tab.gamma) - jac(u, t)
    stages, k = [], []
    for i in range(tab.stages):
        state = u + sum((tab.A[i][j] * k[j] for j in range(i)), zero)
        coupled = sum((tab.C[i][j] / h * k[j] for j in range(i)), zero)
        slope = f(state, t + tab.c[i] * h)
        stages.append(state)
        k.append(np.linalg.solve(w, slope + h * tab.d[i] * slope_t + coupled))
    return SimpleNamespace(
        u=u + sum(b * x for b, x in zip(tab.b, k, strict=True)),
        error=sum(b * x for b, x in zip(tab.btilde, k, strict=True)),
        stages=stages,
        last_f=None,
        atol=step_tolerance(tab, w, u, *k),
    )


def step_tolerance(tab, w, *values):
    return tab.stages * rounding(w) * max(np.max(np.abs(value)) for value in values)


def whole_jacobian(operator, p):
    """Return the Jacobian of an operator over the whole state as one matrix."""

    def jac(u, t):
        stored = np.asarray(operator.jac(u, p, t, ()).value)
        if stored.ndim == 2:
            return stored
        size, _, cells = stored.shape
        whole = np.zeros((size * cells,) * 2)
        for c in range(cells):
            rows = np.arange(size) * cells + c
            whole[np.ix_(rows, rows)] = stored[..., c]
        return whole

    return jac


def of_operator(operator, p):
    """Return the right-hand side, its Jacobian and its time derivative for `plain_step`."""
    ft = None
    if operator.depends_on_t:

        def ft(u, t):
            return np.asarray(operator.ft(u, p, t, ()).value)

    return lambda u, t: operator.values(np, u, p, t), whole_jacobian(operator, p), ft


# The kernel


def linearized(jac, ft, layout, linsolve=DENSE):
    return Linearized(
        jac=lambda u, t: call_operator(lambda: ok(jac(u, t))),
        ft=None if ft is None else lambda u, t: call_operator(lambda: ok(ft(u, t))),
        layout=layout,
        solver=make_solver(linsolve, layout),
    )


def kernel_of(operator, p, linsolve):
    """Return the right-hand side and the linearization of an operator over the state."""

    def bound(function):
        return lambda u, t: call_operator(function, u, p, t, ())

    return bound(operator.rhs), Linearized(
        jac=bound(operator.jac),
        ft=bound(operator.ft) if operator.depends_on_t else None,
        layout=operator.layout,
        solver=make_solver(linsolve, operator.layout),
    )


def take_step(alg, f, linear, u, t, h, form="unrolled", **options):
    step = partial(rosenbrock_step, tableau(alg), f, linear, stage_loop=form == "loop", **options)
    return jax.jit(step)(jnp.asarray(u), jnp.float64(t), jnp.float64(h))


PROBLEMS = {"quadratic": (small_problem(), DENSE), "reaction": (cell_problem(), BLOCK)}


def test_every_table_is_here():
    named = {"Rosenbrock23", "ROS2", "ROS3P", "Rodas3", "Rodas4", "Rodas5P"}
    kpp = {"KPP_Ros2", "KPP_Ros3", "KPP_Ros4", "KPP_Rodas3", "KPP_Rodas4"}
    assert set(METHODS) == named | kpp


@methods
@forms
@pytest.mark.parametrize("name", PROBLEMS)
def test_a_step_is_the_specifications(alg, form, name):
    problem, linsolve = PROBLEMS[name]
    operator, p, u = problem.operators[name], problem.p, problem.u0
    tab, t, h = tableau(alg), 0.4, 0.1
    f, linear = kernel_of(operator, p, linsolve)
    result = take_step(alg, f, linear, u, t, h, form, want_error=True)
    expected = plain_step(tab, *of_operator(operator, p), u, t, h)
    compare = partial(np.testing.assert_allclose, rtol=0, atol=expected.atol)
    compare(result.u, expected.u)
    compare(result.error, expected.error)
    compare(result.stages, expected.stages)
    # The comparison means something: a step changes far more than the tolerance.
    assert expected.atol < 1e-10
    assert np.max(np.abs(expected.error)) > 1e3 * expected.atol
    assert result.usable
    assert result.finite
    assert result.fault.check == -1
    if alg == "Rosenbrock23":
        compare(result.last_f, expected.last_f)
    else:
        assert result.last_f is None

    without = take_step(alg, f, linear, u, t, h, form)
    assert without.error is None
    assert without.last_f is None
    compare(without.u, expected.u)


@methods
def test_what_a_step_evaluates(alg):
    """In the unrolled form each evaluation is one call while the step is traced."""
    tab, calls = tableau(alg), {"f": 0, "jac": 0, "ft": 0}

    def counted(name, value):
        def function(u, t):
            calls[name] += 1
            return value(u)

        return function

    f = counted("f", lambda u: ok(-u))
    linear = linearized(
        counted("jac", lambda u: -jnp.eye(1)), counted("ft", jnp.zeros_like), DenseLayout(np.r_[0])
    )
    take_step(alg, f, linear, [1.0], 0.0, 0.1)
    evaluations = tab.stages - sum(tab.repeated_stages)
    assert calls == {"f": evaluations, "jac": 1, "ft": 1}
    if tab.kpp is not None:  # KPP's own flags say which stages it evaluates
        assert tab.repeated_stages == tuple(not new for new in tab.kpp.new_f)

    calls.update(f=0)
    take_step(alg, f, linear, [1.0], 0.0, 0.1, want_error=True)
    assert calls["f"] == evaluations + (alg == "Rosenbrock23")


def test_repeated_stages():
    repeated = {
        alg: [i for i, repeats in enumerate(tableau(alg).repeated_stages, 1) if repeats]
        for alg in METHODS
    }
    assert {alg: stages for alg, stages in repeated.items() if stages} == {
        "Rodas3": [2],
        "KPP_Rodas3": [2],
        "ROS3P": [3],
        "KPP_Ros3": [3],
        "KPP_Ros4": [4],
    }


def test_a_known_first_stage_is_not_evaluated_again():
    problem, _ = PROBLEMS["quadratic"]
    operator, p, u, t, h = problem.operators["quadratic"], problem.p, problem.u0, 0.4, 0.1
    f, linear = kernel_of(operator, p, DENSE)
    known = operator.values(np, u, p, t)

    def not_at_the_start(u, time):
        evaluation = f(u, time)
        return evaluation._replace(value=jnp.where(time == t, jnp.nan, evaluation.value))

    result = take_step(
        "Rosenbrock23", not_at_the_start, linear, u, t, h, first=jnp.asarray(known), want_error=True
    )
    expected = plain_step(tableau("Rosenbrock23"), *of_operator(operator, p), u, t, h)
    np.testing.assert_allclose(result.u, expected.u, rtol=0, atol=expected.atol)
    np.testing.assert_allclose(result.error, expected.error, rtol=0, atol=expected.atol)


# Order of accuracy


def end_errors(alg, f, linear, u0, exact, counts):
    """Return the largest error at time 1 for each number of steps. It compiles once."""
    tab = tableau(alg)

    @jax.jit
    def end(n):
        h = 1.0 / n

        def step(i, u):
            return rosenbrock_step(tab, f, linear, u, i * h, h).u

        return jax.lax.fori_loop(0, n, step, jnp.asarray(u0))

    return [np.max(np.abs(end(n) - exact)) for n in counts]


@methods
def test_order_on_a_problem_that_is_not_stiff(alg):
    """u' = -2 t u^2 from 1 has the solution 1 / (1 + t^2).

    The next term of the error is not yet negligible, so the observed order is within 0.15
    of the method's, the margin of spec/methods.md §2. That section gives 1.75 for ROS2 and
    KPP_Ros2 at such step sizes, and the two methods of order 3 with a stage in common with
    Rodas3 are above their order here.
    """
    f = lambda u, t: ok(-2.0 * t * u * u)  # noqa: E731
    linear = linearized(
        lambda u, t: (-4.0 * t * u)[None], lambda u, t: -2.0 * u * u, DenseLayout(np.arange(1))
    )
    coarse, fine = end_errors(alg, f, linear, [1.0], 0.5, (32, 64))
    order = tableau(alg).order
    low = 1.75 if alg in ("ROS2", "KPP_Ros2") else order - 0.15
    high = order + (0.3 if alg in ("Rodas3", "KPP_Rodas3") else 0.15)
    assert low <= np.log2(coarse / fine) <= high


STIFF = {
    # Method: its order on a stiff problem, and the steps to measure it with.
    "KPP_Ros3": (2, (16, 32)),
    "KPP_Ros4": (2, (16, 32)),
    "Rodas5P": (5, (2, 4)),
}


@methods
def test_order_on_a_stiff_problem(alg):
    """Kaps' problem, whose solution exp(-2t), exp(-t) does not depend on its stiffness.

    An explicit method would need steps of the size of `epsilon` for it. Here the steps
    are 1e4 times as large and more, and the error still falls with the method's order. KPP's
    Ros3 and Ros4 fall to order 2, because they are not made for the algebraic equation
    that the problem becomes as `epsilon` goes to 0. The steps are few enough that the
    error stays above the rounding of the solutions, which is about 1e-16 / epsilon.
    """
    epsilon = 1e-6
    order, counts = STIFF.get(alg, (tableau(alg).order, (16, 32)))

    def f(u, t):
        y, z = u
        return ok(jnp.stack([(z * z - y) / epsilon - 2.0 * y, y - z - z * z]))

    def jac(u, t):
        one, z = jnp.ones(()), u[1]
        return jnp.stack(
            [
                jnp.stack([-(1.0 / epsilon + 2.0) * one, 2.0 * z / epsilon]),
                jnp.stack([one, -1.0 - 2.0 * z]),
            ]
        )

    linear = linearized(jac, None, DenseLayout(np.arange(2)))
    exact = np.exp([-2.0, -1.0])
    coarse, fine = end_errors(alg, f, linear, [1.0, 1.0], exact, counts)
    assert fine > 1e-16 / epsilon
    assert np.log2(coarse / fine) >= order - 0.2


# Matrices that cannot be factored


@methods
@forms
def test_a_singular_matrix_is_reported(alg, form):
    """One of three cells has the Jacobian element 1 / (h gamma), which leaves a zero row."""
    problem = cell_problem(3)
    tab, h = tableau(alg), 0.25
    gamma = tab.d if alg == "Rosenbrock23" else tab.gamma
    operator, u = problem.operators["reaction"], problem.u0

    def jac(singular):
        def function(u, t):
            blocks = jnp.zeros((2, 2, 3))
            return blocks.at[0, 0, 1].set(jnp.where(singular, 1.0 / (h * gamma), 0.0))

        return function

    def f(u, t):
        # A check fails in every stage, which means nothing without factors.
        return Evaluation(-u, failing(jnp.bool_(True)))

    for singular in (True, False):
        linear = linearized(jac(singular), None, operator.layout, BLOCK)
        result = take_step(alg, f, linear, u, 0.0, h, form, want_error=True)
        assert result.usable == (not singular)
        assert result.fault.check == (-1 if singular else 4)
        assert result.finite
        if singular:
            np.testing.assert_array_equal(result.u, u)
            assert np.isnan(result.error).all()


def growth(rate):
    """Return an operator for u' = rate(t) u in two states, with its Jacobian."""
    operator = Formula("growth", [0, 1], lambda u, p, t: rate(t) * u)
    operator.jac = lambda u, p, t, forcing: ok(rate(t) * jnp.eye(2))
    operator.ft = lambda u, p, t, forcing: ok(jnp.zeros(2))
    return operator


@pytest.mark.parametrize("alg", ["Rosenbrock23", "Rodas4"])
def test_a_singular_matrix_ends_a_fixed_step_leaf(alg):
    """The third of four steps meets it, so the last accepted step ends at 0.5."""
    tab = tableau(alg)
    gamma = tab.d if alg == "Rosenbrock23" else tab.gamma
    operator = growth(lambda t: jnp.where(t == 0.5, 1.0 / (0.25 * gamma), 0.0))
    problem = with_operators(small_problem(), operator)
    node = leaf("only", "growth", alg=alg, linsolve=DENSE)
    carry = run(problem, node, [table(alg, [equal_steps(0.0, 1.0, 4)])])
    assert (carry.status.code, carry.status.node_t) == (ReturnCode.Unstable, 0.5)
    assert np.isfinite(carry.u).all()


def test_the_first_failed_check_is_carried():
    """The Jacobian's comes before the time derivative's, and both before the stages'."""

    def at(element, fails):
        fault = failing(jnp.bool_(fails))
        return fault._replace(element=jnp.int64(element))

    layout = DenseLayout(np.arange(1))
    for failed, element in (((1, 1, 1), 1), ((0, 1, 1), 2), ((0, 0, 1), 3)):
        linear = Linearized(
            jac=lambda u, t, fails=failed[0]: Evaluation(-jnp.eye(1), at(1, fails)),
            ft=lambda u, t, fails=failed[1]: Evaluation(0.0 * u, at(2, fails)),
            layout=layout,
            solver=make_solver(DENSE, layout),
        )
        for form in FORMS:
            result = take_step(
                "Rodas3", lambda u, t: Evaluation(-u, at(3, True)), linear, [1.0], 0.0, 0.1, form
            )
            assert result.fault.element == element


def test_a_method_of_another_family_is_refused():
    with pytest.raises(UnsupportedError, match="Tsit5"):
        rosenbrock_step(tableau("Tsit5"), None, None, None, None, None)


# The fixed-step leaf


def table(alg, invocations):
    """Return a step table. Rosenbrock23 has no `c`, and no method here reads stage times."""
    return step_table("ForwardEuler", invocations)


@methods
@forms
def test_many_steps_of_a_leaf_follow_the_plain_steps(alg, form):
    """The operators have different storage, so the leaf's matrix is one dense sum of them.

    Each step adds its own rounding, and these problems damp what is there already.
    """
    problem, tab = cell_problem(5), tableau(alg)
    advection, reaction = (problem.operators[name] for name in ("advection", "reaction"))
    steps = equal_steps(0.0, 1.0, 5)
    node = leaf("only", "advection", "reaction", alg=alg, linsolve=DENSE)
    carry = run(problem, node, [table(alg, [steps])], compile_size=form)

    def f(u, t):
        value = reaction.values(np, u, problem.p, t)
        value[:5] += advection.values(np, u, problem.p, t)
        return value

    def jac(u, t):
        whole = whole_jacobian(reaction, problem.p)(u, t)
        whole[:5, :5] += advection.jac(u, problem.p, t, ()).value
        return whole

    u, atol = problem.u0, 0.0
    for t, h in steps:
        step = plain_step(tab, f, jac, None, u, t, h)
        u, atol = step.u, atol + step.atol
    assert atol < 1e-10
    np.testing.assert_allclose(carry.u, u, rtol=0, atol=atol)
    assert carry.status.code == ReturnCode.Success


@pytest.mark.parametrize("alg", ["Rosenbrock23", "Rodas5P"])
def test_program_size_does_not_depend_on_steps_or_cells(alg):
    def lines(cells, steps):
        problem = cell_problem(cells)
        context = context_of(problem, leaf("only", "reaction", alg=alg, linsolve=BLOCK))
        carry = initial_carry(context, problem.u0, problem.p, 0.0)
        inputs = inputs_of([table(alg, [equal_steps(0.0, 1.0, steps)])])
        whole = make_interval(jnp.float64(0.0), jnp.float64(1.0))
        return compiled(context).lower(carry, inputs, whole).as_text().count("\n")

    assert lines(4, 2) == lines(400, 2) == lines(4, 300)


CALLS = {  # per step, with the reuse of Rosenbrock23's last evaluation in the next one
    "Rosenbrock23": 2,
    "ROS2": 2,
    "ROS3P": 2,
    "Rodas3": 3,
    "Rodas4": 6,
    "Rodas5P": 8,
    "KPP_Ros2": 2,
    "KPP_Ros3": 2,
    "KPP_Ros4": 3,
    "KPP_Rodas3": 3,
    "KPP_Rodas4": 6,
}


@methods
def test_the_work_of_a_run(alg):
    """Twenty steps of one leaf, then the same steps as invocations of one step each."""
    problem = toy_problem("forced_decay")
    node = {"leaf": "decay", "alg": alg, "linsolve": "dense_lu"}
    config = {"esm_integrator": "0.1.0", "model": "toy:forced_decay"}
    long = {**config, "schedule": {**node, "dt": 0.1}, "step": {"dt": 2}}
    result = run_whole(build_run(problem, long))
    assert (result.retcode, result.accepted, result.compilations) == ("Success", 20, 1)
    # The end of Rosenbrock23's last step is evaluated too, as Julia and Rust do.
    assert result.rhs_calls == 20 * CALLS[alg] + (alg == "Rosenbrock23")
    assert (result.jacobians, result.factorizations) == (20, 20)

    short = {
        **config,
        "schedule": {"sequence": [{"id": "only", **node, "dt": "step"}]},
        "step": {"dt": 0.1},
    }
    parts = run_whole(build_run(problem, short))
    assert (parts.accepted, parts.compilations) == (20, 1)
    # Such a leaf never takes a second step, so it does without the evaluation at the end.
    assert parts.rhs_calls == 20 * CALLS[alg]
    assert (parts.jacobians, parts.factorizations) == (20, 20)
    # The same steps up to the rounding of their times: 1e-13 for each of the twenty.
    np.testing.assert_allclose(parts.final_state, result.final_state, rtol=20 * 1e-13)


def test_an_explicit_method_factors_nothing():
    config = {
        "esm_integrator": "0.1.0",
        "model": "toy:forced_decay",
        "schedule": {"leaf": "decay", "alg": "RK4", "dt": 0.1},
        "step": {"dt": 2},
    }
    result = run_whole(build_run(toy_problem("forced_decay"), config))
    assert (result.jacobians, result.factorizations) == (0, 0)
