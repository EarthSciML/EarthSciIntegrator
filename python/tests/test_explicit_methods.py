"""The explicit methods, one step at a time.

Unless a test says otherwise, it compares at a relative tolerance of 1e-13 per step. A step
of these methods adds and multiplies some tens of numbers of similar size, so rounding
alone accounts for a few times 1e-16 of the state per operation, and a wrong coefficient or
stage time for far more than the tolerance.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator.errors import UnsupportedError
from earthsci_integrator.kernels.explicit import butcher_step, rk4_residuals, shu_osher_step
from earthsci_integrator.numerics import call_operator
from earthsci_integrator.operators.interface import Evaluation, ok
from earthsci_integrator.program.status import ReturnCode
from earthsci_integrator.tableau import tableau, tableau_names
from exact_operators import cell_problem, small_problem
from hand_built import (
    EXPLICIT_METHODS,
    FORMS,
    Formula,
    equal_steps,
    failing,
    leaf,
    plain_step,
    run,
    step_table,
    with_operators,
)

RTOL = 1e-13

methods = pytest.mark.parametrize("alg", EXPLICIT_METHODS)
forms = pytest.mark.parametrize("form", FORMS)
PROBLEMS = {"quadratic": small_problem(), "reaction": cell_problem()}


def take_step(tab, f, u, t, h, form="unrolled", **options):
    kernel = butcher_step if tab.form == "butcher" else shu_osher_step

    @jax.jit
    def step(u, stage_t, h):
        return kernel(tab, f, u, stage_t, h, stage_loop=form == "loop", **options)

    return step(jnp.asarray(u), jnp.asarray(t + np.array(tab.c) * h), jnp.float64(h))


def right_hand_side(value):
    return lambda u, t: call_operator(lambda: ok(value(u, t)))


def test_the_list_of_methods_is_complete():
    explicit = {name for name in tableau_names() if tableau(name).family == "explicit_rk"}
    assert explicit == set(EXPLICIT_METHODS)


@methods
@forms
@pytest.mark.parametrize("name", PROBLEMS)
def test_a_step_is_the_specifications(alg, form, name):
    problem = PROBLEMS[name]
    operator, p, u = problem.operators[name], problem.p, problem.u0
    tab = tableau(alg)
    t, h = 0.4, 0.1
    result = take_step(
        tab, lambda u, t: call_operator(operator.rhs, u, p, t, ()), u, t, h, form, want_error=True
    )
    new, error, k = plain_step(tab, lambda u, t: operator.values(np, u, p, t), u, t, h)
    np.testing.assert_allclose(result.u, new, rtol=RTOL)
    assert result.finite
    assert result.fault.check == -1
    if error is None:
        assert result.error is None
    else:
        # The terms cancel, so the rounding is relative to the state and not to their sum.
        np.testing.assert_allclose(result.error, error, rtol=0, atol=RTOL * np.max(np.abs(u)))
        assert np.max(np.abs(error)) > 1e3 * RTOL
    if alg in ("BS3", "Tsit5"):
        np.testing.assert_allclose(result.last_f, k[-1], rtol=RTOL)
    else:
        assert result.last_f is None


@methods
def test_the_two_forms_agree(alg):
    problem = PROBLEMS["reaction"]
    operator = problem.operators["reaction"]
    unrolled, loop = (
        take_step(
            tableau(alg),
            lambda u, t: call_operator(operator.rhs, u, problem.p, t, ()),
            problem.u0,
            0.0,
            0.2,
            form,
        ).u
        for form in FORMS
    )
    np.testing.assert_allclose(unrolled, loop, rtol=RTOL)


@methods
@forms
def test_a_known_first_stage_is_not_evaluated_again(alg, form):
    def f(u, t):
        # The first stage is the only one evaluated at the time 0.5 from the state u0, so
        # evaluating it again would give NaN.
        again = (t == 0.5) & jnp.all(u == u0)
        return ok(jnp.where(again, jnp.nan, -u * u))

    u0 = np.array([1.0, 2.0])
    result = take_step(tableau(alg), f, u0, 0.5, 0.1, form, first=jnp.asarray(-u0 * u0))
    new, _, _ = plain_step(tableau(alg), lambda u, t: -u * u, u0, 0.5, 0.1)
    np.testing.assert_allclose(result.u, new, rtol=RTOL)


@methods
def test_order_of_accuracy(alg):
    """u' = -2 t u^2 from 1 has the solution 1 / (1 + t^2).

    It is nonlinear and depends on time, so it shows the order in general: WRF_RK3 is of
    third order only for linear autonomous problems. The next term of the error is not yet
    negligible at these step sizes, so the observed order is within 0.15 of the method's,
    the margin that spec/methods.md §2 gives.
    """
    f = right_hand_side(lambda u, t: -2.0 * t * u * u)
    tab = tableau(alg)
    kernel = butcher_step if tab.form == "butcher" else shu_osher_step

    def error(n):
        h = 1.0 / n

        def step(i, u):
            return kernel(tab, f, u, i * h + jnp.array(tab.c) * h, jnp.float64(h)).u

        end = jax.lax.fori_loop(0, n, step, jnp.array([1.0]))
        return abs(float(end[0]) - 0.5)

    observed = np.log2(error(32) / error(64))
    assert observed == pytest.approx(tab.order, abs=0.15)


@forms
def test_a_stage_is_not_read_through_a_zero_coefficient(form):
    """BS3's last stage is evaluated at the new state, so only the error reads it."""
    tab = tableau("BS3")
    f = right_hand_side(lambda u, t: jnp.where(t >= 1.0, jnp.inf, -u))
    result = take_step(tab, f, np.array([1.0]), 0.0, 1.0, form, want_error=True)
    new, _, _ = plain_step(tab, lambda u, t: -u, np.array([1.0]), 0.0, 1.0)
    np.testing.assert_allclose(result.u, new, rtol=RTOL)
    assert result.finite
    assert not np.isfinite(result.error).any()


@methods
@forms
def test_a_right_hand_side_that_is_not_finite_is_a_fault(alg, form):
    blow_up = Formula("blow_up", [0, 1], lambda u, p, t: u / (0.0 * u))
    problem = with_operators(small_problem(), blow_up)
    node = leaf("only", "blow_up", alg=alg)
    carry = run(problem, node, [step_table(alg, [[(0.0, 1.0)]])], compile_size=form)
    assert carry.status.code == ReturnCode.Unstable
    assert carry.status.node == 0


@methods
@forms
def test_the_first_failed_check_is_carried(alg, form):
    """The check fails in every evaluation, with the stage's time as its element."""
    tab = tableau(alg)

    def f(u, t):
        failed = failing(jnp.bool_(True))
        return Evaluation(-u, failed._replace(element=jnp.round(1000 * t).astype(jnp.int64)))

    result = take_step(tab, f, np.array([1.0]), 0.25, 0.5, form)
    assert (result.fault.document, result.fault.check) == (1, 4)
    assert result.fault.element == 250


def test_rk4_residuals():
    """The formulas of spec/methods.md §3.2 for the quadratic operator.

    The residual is a small difference of terms of the size of the state, divided by the
    step size and multiplied by it again, so its rounding is relative to the state.
    """
    problem = small_problem()
    operator, p, u = problem.operators["quadratic"], problem.p, problem.u0
    tab, t, h = tableau("RK4"), 0.3, 0.2

    def value(u, t):
        return operator.values(np, u, p, t)

    new, _, k = plain_step(tab, value, u, t, h)
    k1, k5 = k[0], value(new, t + h)
    expected = []
    for s in (0.5 - np.sqrt(3) / 6, 0.5 + np.sqrt(3) / 6):
        point = (1 - s) * u + s * new
        point = point + s * (s - 1) * ((1 - 2 * s) * (new - u) + (s - 1) * h * k1 + s * h * k5)
        slope = 3 * h * k1 + 3 * h * k5 + 6 * u - 6 * new
        slope = k1 + s / h * (-4 * h * k1 - 2 * h * k5 - 6 * u + s * slope + 6 * new)
        expected.append(h * (value(point, t + s * h) - slope))
    result = rk4_residuals(
        tab,
        lambda u, t: call_operator(operator.rhs, u, p, t, ()),
        jnp.asarray(u),
        jnp.asarray(new),
        jnp.asarray(k1),
        jnp.float64(t),
        jnp.float64(h),
    )
    np.testing.assert_allclose(result.value, expected, rtol=0, atol=RTOL)
    assert np.min(np.max(np.abs(expected), axis=1)) > 1e3 * RTOL
    assert result.fault.check == -1


def test_a_method_of_another_form_is_refused():
    with pytest.raises(UnsupportedError, match="Rodas4"):
        butcher_step(tableau("Rodas4"), None, None, None, None)
    with pytest.raises(UnsupportedError, match="RK4"):
        shu_osher_step(tableau("RK4"), None, None, None, None)
    with pytest.raises(UnsupportedError, match="Tsit5"):
        rk4_residuals(tableau("Tsit5"), None, None, None, None, None, None)


@methods
@forms
def test_many_steps_of_a_leaf_follow_the_plain_steps(alg, form):
    """Ten steps, so ten times the tolerance of one."""
    problem = small_problem()
    operator, tab = problem.operators["quadratic"], tableau(alg)
    steps = equal_steps(0.0, 1.0, 10)
    carry = run(
        problem, leaf("only", "quadratic", alg=alg), [step_table(alg, [steps])], compile_size=form
    )
    u = problem.u0
    for t, h in steps:
        u, _, _ = plain_step(tab, lambda u, t: operator.values(np, u, problem.p, t), u, t, h)
    np.testing.assert_allclose(carry.u, u, rtol=10 * RTOL)
