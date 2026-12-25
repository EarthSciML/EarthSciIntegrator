"""The step-size controllers and the first step, compared with plain Python.

The relative tolerance is 1e-12. The formulas use `pow`, `atan` and `log10`, for which XLA
and the C library are each accurate to a few units of 1e-16 but do not agree on the last
bits, and a run of attempts feeds each result into the next power. No error lies where the
last bits could change a decision.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator import ConfigError, toy_problem
from earthsci_integrator.kernels.controllers import (
    Controller,
    Failure,
    decide,
    first_step,
    proposal_base,
    propose,
)
from earthsci_integrator.kernels.norms import Tolerances
from earthsci_integrator.numerics import call_operator
from earthsci_integrator.operators.interface import ok
from earthsci_integrator.tableau import tableau
from hand_built import failing
from plain_control import PlainController, plain_first_step

RTOL = 1e-12

CONTROLLERS = [
    ("PI", "Tsit5"),
    ("PI", "SSPRK43"),
    ("PI", "Rodas4"),  # it has a dead band
    ("I", "BS3"),
    ("I", "Rodas4"),
    ("PID", "Tsit5"),
    ("PID", "Rodas4"),
    ("KPP", "KPP_Rodas3"),
]
ERRORS = [3e3, 40.0, 1.7, 0.0, 0.3, 2.5, 0.6, 0.55, 1e-9, 5.0, 6.0, 7.0, 8.0, 0.2, 0.4, 1e-30, 0.7]
controllers = pytest.mark.parametrize(("kind", "alg"), CONTROLLERS)


def attempt(controller, state, error, h, *, violation=False, failure=Failure.NONE):
    h = jnp.float64(h)
    return decide(
        controller, state, jnp.float64(error), h, h, jnp.bool_(violation), jnp.int32(failure)
    )


def memory(state):
    return [float(x) for leaf in state for x in np.ravel(leaf)]


@controllers
def test_a_run_of_attempts(kind, alg):
    controller, plain = Controller.of(kind, tableau(alg)), PlainController(kind, tableau(alg))
    state, h, decisions = controller.initial_state(), 0.1, []
    np.testing.assert_array_equal(memory(state), plain.memory())
    for error in ERRORS:
        decision = attempt(controller, state, error, h)
        accepted = plain.accepts(error)
        size = plain.accept(error, h) if accepted else plain.reject(error, h)
        assert decision.accepted == accepted
        np.testing.assert_allclose(decision.size, size, rtol=RTOL)
        np.testing.assert_allclose(memory(decision.state), plain.memory(), rtol=RTOL)
        state, h = decision.state, size
        decisions.append(accepted)
    assert set(decisions) == {True, False}


@controllers
@pytest.mark.parametrize("error", [np.nan, np.inf, 0.5])
def test_an_attempt_without_a_usable_error(kind, alg, error):
    """A domain violation rejects even a step whose error would pass."""
    controller = Controller.of(kind, tableau(alg))
    state = attempt(controller, controller.initial_state(), 0.5, 0.1).state
    decision = attempt(controller, state, error, 0.1, violation=math.isfinite(error))
    assert not decision.accepted
    np.testing.assert_allclose(decision.size, 0.1 * 0.2, rtol=RTOL)
    np.testing.assert_array_equal(memory(decision.state), memory(state))


@controllers
def test_a_failed_attempt(kind, alg):
    controller, plain = Controller.of(kind, tableau(alg)), PlainController(kind, tableau(alg))
    state = controller.initial_state()
    for error in (np.nan, 0.1):  # it is not read
        singular = attempt(controller, state, error, 0.1, failure=Failure.SINGULAR_MATRIX)
        diverged = attempt(controller, state, error, 0.1, failure=Failure.NO_CONVERGENCE)
        np.testing.assert_allclose(singular.size, plain.reject(2.0, 0.1), rtol=RTOL)
        plain.reject_last = plain.reject_more = False
        np.testing.assert_allclose(diverged.size, 0.1 / 2, rtol=RTOL)
        for decision in (singular, diverged):
            assert not decision.accepted
            np.testing.assert_array_equal(memory(decision.state), memory(state))


@controllers
def test_each_lane_has_the_decision_it_has_alone(kind, alg):
    controller = Controller.of(kind, tableau(alg))
    fresh = controller.initial_state()
    used = attempt(controller, fresh, 0.5, 0.1).state
    used = attempt(controller, used, 40.0, 0.1).state
    lanes = [
        (s, e, v) for s in (fresh, used) for e in (0.2, 3.0, np.nan, 0.0) for v in (False, True)
    ]
    states = jax.tree.map(lambda *x: jnp.stack(x), *[s for s, _, _ in lanes])
    h = jnp.linspace(0.1, 0.2, len(lanes))
    together = jax.vmap(
        lambda s, e, h, v: decide(controller, s, e, h, 0.9 * h, v, jnp.int32(Failure.NONE))
    )(states, jnp.array([e for _, e, _ in lanes]), h, jnp.array([v for _, _, v in lanes]))
    for i, (state, error, violation) in enumerate(lanes):
        alone = decide(
            controller,
            state,
            jnp.float64(error),
            h[i],
            0.9 * h[i],
            jnp.bool_(violation),
            jnp.int32(0),
        )
        lane = jax.tree.map(lambda x, i=i: x[i], together)
        # Compiled for many lanes, `pow` may take another code path than for one.
        jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-13), lane, alone)


def test_what_a_method_cannot_have():
    with pytest.raises(ConfigError, match="SSPRK33"):
        Controller.of("PI", tableau("SSPRK33"))
    with pytest.raises(ConfigError, match="KPP"):
        Controller.of("KPP", tableau("Rodas4"))
    assert Controller.of("KPP", tableau("KPP_Ros2")).starts_afresh
    assert not Controller.of("PI", tableau("KPP_Ros2")).starts_afresh


def test_the_size_a_proposal_is_formed_from():
    def base(h, lands, previous_accepted, dtmin=0.0):
        given = (jnp.float64(x) for x in (1.0, h, 0.5))
        flags = jnp.bool_(lands), jnp.bool_(previous_accepted)
        return float(proposal_base(*given, *flags, jnp.float64(dtmin), jnp.float64(1.0)))

    assert base(0.5, False, True) == 0.5
    assert base(0.01, True, True) == 0.01
    assert base(0.01, True, True, dtmin=0.1) == 0.1
    assert base(0.01, True, False) == 0.5


def test_a_proposal_is_rounded_and_bounded():
    t, dtmin, dtmax = jnp.float64(1.0), jnp.float64(0.01), jnp.float64(0.5)
    assert float(propose(t, jnp.float64(0.1), dtmin, dtmax)) == (1.0 + 0.1) - 1.0 != 0.1
    assert float(propose(t, jnp.float64(0.001), dtmin, dtmax)) == 0.01
    assert float(propose(t, jnp.float64(9.0), dtmin, dtmax)) == 0.5


# The first step


def weights(n, abstol, reltol):
    none = jnp.zeros(n, bool)
    return Tolerances(jnp.full(n, abstol), jnp.float64(reltol), ~none, none)


def begin(f, u, t=0.0, order=5, abstol=1e-6, reltol=1e-3, dtmin=0.0, dtmax=1e3):
    return first_step(
        f,
        jnp.asarray(u),
        jnp.float64(t),
        order,
        weights(len(u), abstol, reltol),
        jnp.float64(dtmin),
        jnp.float64(dtmax),
    )


@pytest.mark.parametrize("name", ["toy:forced_decay", "toy:van_der_pol/nonstiff", "toy:robertson"])
@pytest.mark.parametrize("alg", ["Tsit5", "BS3"])
def test_the_first_step_of_the_toy_problems(name, alg):
    problem = toy_problem(name)
    operators = list(problem.operators.values())

    def f(u, t):
        value = jnp.zeros_like(u)
        for operator in operators:
            evaluation = call_operator(operator.rhs, u, jnp.asarray(problem.p), t, ())
            value = value.at[operator.writes].add(evaluation.value)
        return ok(value)

    def plain(u, t):
        return np.asarray(f(jnp.asarray(u), jnp.float64(t)).value)

    order = tableau(alg).order
    for reltol, abstol, dtmax in ((1e-3, 1e-6, 10.0), (1e-8, 1e-10, 10.0), (1e-3, 1e-6, 1e-5)):
        expected, calls = plain_first_step(
            plain, problem.u0, 0.0, order, np.full(problem.u0.size, abstol), reltol, 0.0, dtmax
        )
        result = begin(f, problem.u0, 0.0, order, abstol, reltol, dtmax=dtmax)
        # The second derivative is a difference of nearby slopes, which loses digits.
        np.testing.assert_allclose(result.h, expected, rtol=1e-9)
        assert result.rhs == calls == 2


def test_the_special_cases_of_the_first_step():
    one = np.ones(2)
    same = begin(lambda u, t: ok(jnp.full(2, 0.5)), one)
    np.testing.assert_allclose(same.h, 100 * (1 / 0.5) / 100, rtol=RTOL)  # f does not change
    at_rest = begin(lambda u, t: ok(jnp.zeros(2)), one)
    np.testing.assert_allclose(at_rest.h, 100 * 1e-6, rtol=RTOL)
    bad = begin(lambda u, t: ok(jnp.array([jnp.nan, 1.0])), one, t=1.0)
    assert float(bad.h) == math.nextafter(math.ulp(1.0), 1)
    assert bad.rhs == 1
    later = begin(lambda u, t: ok(jnp.where(t > 1.0, jnp.nan, 1.0) * jnp.ones(2)), one, t=1.0)
    assert math.isnan(later.h)
    assert later.rhs == 2
    bounded = begin(lambda u, t: ok(-u), one, dtmin=0.7)
    assert float(bounded.h) == math.nextafter(0.7, 1)


def test_the_checks_of_the_first_step():
    def f(u, t):
        return ok(jnp.ones(2))._replace(fault=failing(t > 1.0))

    assert begin(f, np.ones(2), t=2.0).fault.check == 4  # at the start
    assert begin(f, np.ones(2), t=1.0).fault.check == 4  # at the end of the trial step
    assert begin(f, np.ones(2), t=0.0, dtmax=0.5).fault.check == -1


def test_each_lane_has_the_first_step_it_has_alone():
    u = jnp.array([[1.0, 2.0], [0.0, 1e-9], [jnp.nan, 1.0], [30.0, -4.0]])
    rate = jnp.array([1.0, 0.0, 2.0, 50.0])

    def size(u, rate):
        return first_step(
            lambda x, t: ok(-rate * x * x),
            u,
            jnp.float64(0.0),
            3,
            weights(2, 1e-6, 1e-3),
            jnp.float64(0.0),
            jnp.float64(10.0),
        )

    together = jax.vmap(size)(u, rate)
    alone = [size(*lane) for lane in zip(u, rate, strict=True)]
    # The powers differ in their last bits between one lane and many.
    np.testing.assert_allclose(together.h, [a.h for a in alone], rtol=1e-13)
    np.testing.assert_array_equal(together.rhs, [a.rhs for a in alone])
    assert together.rhs.tolist() == [2, 2, 1, 2]
