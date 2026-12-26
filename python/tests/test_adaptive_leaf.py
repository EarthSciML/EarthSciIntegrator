"""A leaf that chooses its own steps, compared step by step with plain Python.

States are compared at a relative tolerance of 1e-12 per step taken. The sizes of the steps
have 5e-11 per step: a size follows from an error estimate, a sum of slopes that almost
cancel, so the rounding of the slopes grows by their size over the estimate's, and the next
size starts from it. The plain integration changes its own sizes by as much when its initial
state changes by one unit in the last place. The tests check that no error lies within 1e-6
of a controller's limit, where the last bits would decide whether a step is accepted.

A step cut short to land on a stop is followed by one whose error estimate can be almost all
rounding, and a cut step has the error of its start, which is absolute. There the sizes also
have `ROUNDINGS` times what the plain integration's own sizes change by when its initial state
does by a few units in the last place.
"""

from dataclasses import replace
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agree import assert_agree, assert_same_choices
from earthsci_integrator import Capacities, ConfigError, UnsupportedError, run
from earthsci_integrator.clock import build_clock, segment_inputs
from earthsci_integrator.host.tape import LeafRecord
from earthsci_integrator.operators.interface import ok
from earthsci_integrator.program import leaf as leaf_module
from earthsci_integrator.program import method
from earthsci_integrator.program.carry import initial_carry
from earthsci_integrator.program.context import build_context
from earthsci_integrator.program.nodes import build_node
from earthsci_integrator.program.segment import build_segment, compile_segment
from earthsci_integrator.program.status import ReturnCode
from earthsci_integrator.schedule import (
    Control,
    Domain,
    LinsolveSpec,
    MacroStep,
    SequenceNode,
    StrangNode,
)
from earthsci_integrator.tableau import tableau, tableau_names
from exact_operators import small_problem
from hand_built import Formula, leaf, plain_step, with_operators
from plain_control import plain_adaptive
from plain_rosenbrock import plain_step as plain_step_of_rosenbrock
from plain_run import spec_of

STATE_RTOL = 1e-12
SIZE_RTOL = 5e-11
ROUNDINGS = 10
START = np.array([2.0, 0.5])
ALONE = MacroStep()
"""No macro step but the run itself."""


def oscillator(xp, u, t):
    """Van der Pol's equation with a push that depends on time."""
    return xp.stack([u[1], 8.0 * (1.0 - u[0] * u[0]) * u[1] - u[0] + t * 0.25])


def draining(xp, u, t):
    """Two states that go below zero unless something stops them."""
    return xp.stack([-xp.ones_like(u[0]), 0.5 * u[0] - 3.0 * u[1]])


def adaptive(formula, alg="Tsit5", *, u0=START, check=None, node_options=None, **control):
    """Return a problem and a leaf over `formula` that chooses its own steps."""
    operator = Formula("f", [0, 1], lambda u, p, t: formula(jnp, u, t), check)
    problem = replace(with_operators(small_problem(), operator), u0=np.array(u0))
    options = {"control": Control(**control), **(node_options or {})}
    return problem, leaf("root", "f", alg=alg, dt=None, **options)


def solve(problem, node, tspan=(0.0, 2.0), outputs=None, *, dt=None, **options):
    step = ALONE if dt is None else None
    return run(spec_of(problem, node, tspan, dt, outputs, step=step, **options))


def plain(formula, alg="Tsit5", stops=(2.0,), *, u0=START, t0=0.0, **options):
    return plain_adaptive(
        alg, lambda u, t: formula(np, u, t), np.array(u0), t0, list(stops), **options
    )


def leaf_steps(result):
    """Return the `(t, h)` of each step on the tape, and the leaf's records."""
    records = [record for record in result.tape.records if isinstance(record, LeafRecord)]
    return np.array([step for record in records for step in record.steps]), records


def own_change(integrate):
    """Return the largest change of each step's `(t, h)` that rounding of `START` causes.

    `integrate(u0)` is a plain integration. Each state moves by 3 units in the last place.
    """
    steps = [
        np.array([step[:2] for step in integrate(START * (1.0 + np.array(units) * 2.0**-52)).steps])
        for units in product((0, -3, 3), repeat=2)
    ]
    return np.max([np.abs(moved - steps[0]) for moved in steps], axis=0)


def assert_follows(result, expected, change=0.0):
    """The run took the steps of the plain one. `change` is what `own_change` returned."""
    assert result.succeeded
    assert min(abs(error - 1.0) for error in expected.errors) > 1e-6
    steps, _ = leaf_steps(result)
    assert result.accepted == len(expected.steps) == len(steps)
    assert result.rejected == expected.rejected
    assert result.rhs_calls == expected.rhs
    rtol = SIZE_RTOL * np.arange(1, len(steps) + 1)
    taken = np.array([step[:2] for step in expected.steps])
    t, h = taken.T
    # A step cut short to land on a stop has the absolute error of the ones before it.
    allowed = rtol[:, None] * np.stack([np.abs(t), np.maximum(h, np.median(h))], axis=1)
    assert (np.abs(steps - taken) <= allowed + ROUNDINGS * change).all()
    np.testing.assert_allclose(result.states[-1], expected.states[-1], rtol=STATE_RTOL * len(steps))


# The steps


@pytest.mark.parametrize("form", ["unrolled", "loop"])
@pytest.mark.parametrize("alg", ["Heun", "RK4", "BS3", "Tsit5", "SSPRK43"])
def test_every_method_follows_the_plain_integration(alg, form):
    control = {"reltol": 1e-3, "abstol": 1e-5, "dt0": 0.3}
    problem, node = adaptive(oscillator, alg, **control)
    result = solve(problem, node, history=True, compile_size=form)
    expected = plain(oscillator, alg, **control)
    assert expected.rejected > 0
    assert_follows(result, expected)


@pytest.mark.parametrize("controller", ["I", "PID"])
def test_every_controller_follows_the_plain_integration(controller):
    control = {"reltol": 1e-4, "abstol": 1e-6, "dt0": 0.3, "controller": controller}
    problem, node = adaptive(oscillator, **control)
    expected = plain(oscillator, **control)
    assert expected.rejected > 0
    assert_follows(solve(problem, node, history=True), expected)


def test_a_first_size_that_is_far_too_large():
    problem, node = adaptive(oscillator, dt0=1.5, dtmax=1.8)
    expected = plain(oscillator, dt0=1.5, dtmax=1.8)
    assert expected.steps[0][2] > 1  # rejected at once, more than once
    assert_follows(solve(problem, node, history=True), expected)


def test_the_records_of_the_rejected_attempts():
    problem, node = adaptive(oscillator, dt0=1.5)
    result = solve(problem, node, history=True)
    expected = plain(oscillator, dt0=1.5)
    _, records = leaf_steps(result)
    assert sum(record.rejected for record in records) == expected.rejected == result.rejected > 0
    # Each accepted step of a leaf without a macro step is a macro step.
    assert [record.accepted for record in records] == [1] * result.accepted


# Landing


def test_outputs_between_the_steps_are_landed_on():
    outputs = [0.3, 0.30001, 1.1, 2.0]
    problem, node = adaptive(oscillator)
    result = solve(problem, node, outputs=outputs, history=True)
    expected = plain(oscillator, stops=outputs)
    change = own_change(lambda u0: plain(oscillator, stops=outputs, u0=u0))
    assert_follows(result, expected, change)
    np.testing.assert_array_equal(result.times[-4:], outputs)
    steps, _ = leaf_steps(result)
    starts = steps[:, 0].tolist()
    ends = [*(t for t, _, _ in expected.steps[1:]), 2.0]
    for time, state in zip(outputs, result.states[-4:], strict=True):
        assert time == 2.0 or time in starts  # the next step starts there, bit for bit
        np.testing.assert_allclose(state, expected.states[ends.index(time)], rtol=1e-10)
    # Without the outputs no step ends there.
    alone, _ = leaf_steps(solve(problem, node, history=True))
    assert not set(outputs[:-1]) & set(alone[:, 0])


def test_outputs_do_not_depend_on_how_the_run_is_cut():
    """Macro steps end on the outputs or not: the leaf lands on both all the same."""
    problem, node = adaptive(oscillator, dtmax=0.4)
    inside = solve(problem, node, outputs=[0.5, 1.0, 2.0], dt=1.0, history=True)
    whole = solve(problem, node, outputs=[0.5, 1.0, 2.0])
    # A new invocation evaluates its first stage again, which changes nothing but the count.
    np.testing.assert_allclose(inside.states, whole.states, rtol=1e-11)
    assert (inside.accepted, inside.rejected) == (whole.accepted, whole.rejected)
    assert inside.rhs_calls == whole.rhs_calls + 1


def test_a_stop_closer_than_the_spacing_of_times():
    """A step shorter than the spacing at its start is accepted without computing it."""
    near = np.nextafter(-1.0, 0.0)  # numbers of a smaller magnitude are closer together
    assert near + 1.0 < np.spacing(1.0)
    problem, node = adaptive(oscillator)
    outputs = [-1.0, near, 0.0]
    result = solve(problem, node, (-2.0, 0.0), outputs, history=True)
    np.testing.assert_array_equal(result.times[1:], outputs)
    np.testing.assert_array_equal(result.states[1], result.states[2])
    steps, _ = leaf_steps(result)
    (skipped,) = np.flatnonzero(steps[:, 0] == -1.0)
    assert steps[skipped + 1].tolist()[0] == near
    # The size proposed before it is still the next one, but the first stage is not reused.
    alone = solve(problem, node, (-2.0, 0.0), [-1.0, 0.0], history=True)
    np.testing.assert_allclose(steps[skipped + 1, 1], leaf_steps(alone)[0][skipped, 1], rtol=1e-12)
    assert (result.accepted, result.rhs_calls) == (alone.accepted + 1, alone.rhs_calls + 1)


# Several invocations


def split(alg="Tsit5", **control):
    problem, first = adaptive(oscillator, alg, **control)
    problem = with_operators(
        problem, Formula("g", [0, 1], lambda u, p, t: jnp.stack([-u[0], 0.1 * u[1]]))
    )
    first = replace(first, id="first")
    second = leaf("second", "g", alg="BS3", dt=None, control=Control(dt0=0.01))
    return problem, StrangNode(id="root", children=(first, second))


def test_the_memory_of_a_leaf_lasts_from_one_invocation_to_the_next():
    problem, node = split()
    result = solve(problem, node, (0.0, 1.0), dt=0.25, history=True)

    def g(u, t):
        return np.array([-u[0], 0.1 * u[1]])

    # The plain integration is of one invocation, so it follows only the first of each leaf.
    _, records = leaf_steps(result)
    first = [record for record in records if "first" in record.path]
    assert len(first) == 8
    middle = plain(oscillator, stops=[0.125])
    change = own_change(lambda u0: plain(oscillator, stops=[0.125], u0=u0))
    taken = np.array([step[:2] for step in middle.steps])
    assert (np.abs(first[0].steps - taken) <= 1e-11 * taken + ROUNDINGS * change).all()
    second = [record for record in records if "second" in record.path]
    begun = plain_adaptive("BS3", g, middle.states[-1], 0.0, [0.25], dt0=0.01)
    np.testing.assert_allclose(second[0].steps, [s[:2] for s in begun.steps], rtol=1e-11)
    # Later ones go on with the size that was proposed.
    assert all(record.steps[0][1] > 0.02 for record in second[1:])
    assert sum(record.accepted for record in records) == result.accepted
    assert sum(record.rejected for record in records) == result.rejected


def test_records_of_several_calls_keep_their_invocations():
    problem, node = split()
    many = solve(problem, node, (0.0, 1.0), dt=0.125, history=True)
    few = solve(
        problem, node, (0.0, 1.0), dt=0.125, history=True, capacities=Capacities(macro_steps=3)
    )
    assert_same_choices(few, many)


def test_a_stored_slope_does_not_outlive_an_invocation():
    """Another node changes the state in between, so the first stage is evaluated anew."""
    problem, node = split("BS3")
    result = solve(problem, node, (0.0, 0.5), dt=0.25, history=True)
    _, records = leaf_steps(result)
    attempts = result.accepted + result.rejected
    first_attempts_rejected = result.rhs_calls - (3 * attempts + len(records) + 2)
    assert 0 <= first_attempts_rejected <= result.rejected


def test_a_slope_that_depends_on_the_step_size_is_used_at_that_size_only():
    problem = with_operators(
        small_problem(), Formula("sized", [0, 1], lambda u, p, t: -p[0] * u + 0.0 * t)
    )
    control = Control(dt0=0.1, dtmax=0.1, reltol=1e-2, abstol=1e-2)
    node = leaf("root", "sized", alg="BS3", dt=None, control=control, bind_dt={"p0": "leaf"})
    result = solve(problem, node, (0.0, 0.35), history=True)
    steps, _ = leaf_steps(result)
    assert result.rejected == 0
    same = np.count_nonzero(steps[1:, 1] == steps[:-1, 1])
    assert 0 < same < len(steps) - 1
    assert result.rhs_calls == 4 * len(steps) - same
    u = problem.u0
    for t, h in steps:
        u = plain_step(tableau("BS3"), lambda x, _, h=h: -h * x, u, t, h)[0]
    np.testing.assert_allclose(result.states[-1], u, rtol=1e-12)


# The Rosenbrock methods

ROSENBROCK = [name for name in tableau_names() if tableau(name).family == "rosenbrock"]


def oscillator_jac(xp, u, t):
    rows = [[0.0 * t, 1.0 + 0.0 * t], [-16.0 * u[0] * u[1] - 1.0, 8.0 * (1.0 - u[0] * u[0])]]
    return xp.stack([xp.stack(row) for row in rows])


def oscillator_ft(xp, u, t):
    return xp.stack([0.0 * t, 0.25 + 0.0 * t])


OSCILLATOR = {
    "jac": lambda u, t: oscillator_jac(np, u, t),
    "ft": lambda u, t: oscillator_ft(np, u, t),
}


def linearly_implicit(formula, jac, ft, alg, **options):
    """Return a problem and a leaf as `adaptive` does, with the derivatives of `formula`."""
    problem, node = adaptive(formula, alg, **options)
    operator = problem.operators["f"]
    operator.jac = lambda u, p, t, forcing: ok(jac(jnp, u, t))
    operator.ft = lambda u, p, t, forcing: ok(ft(jnp, u, t))
    return problem, replace(node, linsolve=LinsolveSpec(kind="dense_lu"))


@pytest.mark.parametrize("form", ["unrolled", "loop"])
@pytest.mark.parametrize("alg", ROSENBROCK)
def test_every_rosenbrock_method_follows_the_plain_integration(alg, form):
    control = {"reltol": 1e-3, "abstol": 1e-5, "dt0": 0.3}
    problem, node = linearly_implicit(oscillator, oscillator_jac, oscillator_ft, alg, **control)
    result = solve(problem, node, history=True, compile_size=form)
    expected = plain(oscillator, alg, **OSCILLATOR, **control)
    assert expected.rejected > 0
    assert_follows(result, expected)
    attempts = result.accepted + result.rejected
    assert (result.jacobians, result.factorizations) == (attempts, attempts)


@pytest.mark.parametrize("controller", ["I", "PID", "KPP"])
def test_every_controller_serves_a_rosenbrock_method(controller):
    control = {"reltol": 1e-4, "abstol": 1e-6, "dt0": 0.3, "controller": controller}
    alg = "KPP_Rodas3"
    problem, node = linearly_implicit(oscillator, oscillator_jac, oscillator_ft, alg, **control)
    expected = plain(oscillator, alg, **OSCILLATOR, **control)
    assert expected.rejected > 0
    assert_follows(solve(problem, node, history=True), expected)


@pytest.mark.parametrize("alg", ["Rosenbrock23", "Rodas4"])
@pytest.mark.parametrize("controller", ["PI", "I", "PID"])
def test_a_singular_matrix_rejects_the_step(alg, controller):
    """The first attempt meets one, and the next size is that of an error of 2."""
    tab = tableau(alg)
    rate = 1.0 / (0.25 * (tab.d if alg == "Rosenbrock23" else tab.gamma))

    def growing(xp, u, t):
        return rate * u

    def jac(xp, u, t):
        return rate * xp.eye(2)

    def ft(xp, u, t):
        return xp.zeros(2)

    control = {"dt0": 0.25, "dtmax": 0.25, "controller": controller}
    problem, node = linearly_implicit(growing, jac, ft, alg, **control)
    result = solve(problem, node, (0.0, 0.25), history=True)
    derivatives = {"jac": lambda u, t: jac(np, u, t), "ft": lambda u, t: ft(np, u, t)}
    expected = plain(growing, alg, [0.25], **derivatives, **control)
    attempts = result.accepted + result.rejected
    assert expected.rejected == attempts - len(expected.steps)
    assert len(expected.errors) < attempts  # the singular attempt has no error
    assert_follows(result, expected)
    assert result.factorizations == attempts


@pytest.mark.parametrize("dt", [None, 1.0])
def test_the_stages_of_a_rosenbrock_method_are_checked_on_request(dt):
    """Rodas4 decays a state to a small positive value through a negative stage."""

    def decaying(xp, u, t):
        return -6.0 * u

    def jac(xp, u, t):
        return -6.0 * xp.eye(2)

    def ft(xp, u, t):
        return xp.zeros(2)

    step = plain_step_of_rosenbrock(
        tableau("Rodas4"),
        lambda u, t: decaying(np, u, t),
        lambda u, t: jac(np, u, t),
        None,
        np.ones(2),
        0.0,
        1.0,
    )
    assert (step.u > 0.0).all()
    assert np.min(step.stages) < 0.0

    loose = {"dt0": 1.0, "reltol": 10.0, "abstol": 10.0} if dt is None else {}
    problem, node = linearly_implicit(decaying, jac, ft, "Rodas4", u0=[1.0, 1.0], **loose)
    codes = {}
    for check in (False, True):
        domain = Domain(nonnegative="all", check_stages=check)
        result = solve(problem, replace(node, dt=dt, domain=domain), (0.0, 1.0), dt=1.0)
        codes[check] = (result.retcode, result.rejected > 0)
    assert codes[False] == ("Success", False)
    assert codes[True] == (("Success", True) if dt is None else ("DomainViolation", False))


def test_rosenbrock_checks_the_initial_stage():
    # Only the first stage is negative. The midpoint and endpoint are positive.
    problem, node = linearly_implicit(
        lambda xp, u, t: xp.ones_like(u),
        lambda xp, u, t: xp.zeros((2, 2)),
        lambda xp, u, t: xp.zeros_like(u),
        "Rosenbrock23",
        u0=[-0.25, 1.0],
    )
    domain = Domain(nonnegative="all", check_stages=True)
    result = solve(problem, replace(node, dt=1.0, domain=domain), (0.0, 1.0), dt=1.0)
    assert result.retcode == "DomainViolation"


# KPP's rule


def test_kpps_rule_starts_every_invocation_afresh(monkeypatch):
    """No explicit method has KPP's constants, so one is given them."""
    lent = replace(tableau("BS3"), kpp=tableau("KPP_Rodas3").kpp)
    monkeypatch.setattr(leaf_module, "tableau", lambda alg: lent)
    monkeypatch.setattr("earthsci_integrator.program.carry.tableau", lambda alg: lent)
    monkeypatch.setattr("plain_control.tableau", lambda alg: lent)
    problem, node = adaptive(oscillator, "BS3", controller="KPP", dt0=0.05)
    result = solve(problem, node, (0.0, 2.0), dt=1.0, history=True)
    one = plain(oscillator, "BS3", [1.0], controller="KPP", dt0=0.05)
    two = plain(oscillator, "BS3", [2.0], t0=1.0, u0=one.states[-1], controller="KPP", dt0=0.05)
    steps, records = leaf_steps(result)
    np.testing.assert_allclose(steps, [s[:2] for s in one.steps + two.steps], rtol=1e-10)
    assert [record.rejected for record in records] == [one.rejected, two.rejected]
    assert records[1].steps[0][1] == 0.05
    assert one.rejected + two.rejected > 0


# States that are left out, tolerances and the domain


def test_tolerances_per_variable():
    problem, node = adaptive(oscillator)
    first, second = "x", "y"
    control = Control(abstol={first: 1e-3, second: 1e-6})
    result = solve(problem, replace(node, control=control), history=True)
    assert_follows(result, plain(oscillator, abstol=np.array([1e-3, 1e-6])))
    listed = Control(abstol={first: 1e-3})  # the other has the default of 1e-6
    again = solve(problem, replace(node, control=listed), history=True)
    assert leaf_steps(again)[1] == leaf_steps(result)[1]


def test_a_state_that_error_control_leaves_out():
    """It follows the steps of the others, but it must stay finite."""

    def integral(rate):
        return lambda xp, u, t: xp.stack([-u[0] * u[0], rate(xp, t)])

    steps = {}
    for name, rate in (("flat", lambda xp, t: 0.0 * t), ("wild", lambda xp, t: xp.sin(1e3 * t))):
        problem, node = adaptive(integral(rate), uncontrolled=("y",))
        steps[name] = leaf_steps(solve(problem, node, history=True))[1]
    assert steps["flat"] == steps["wild"]
    problem, node = adaptive(
        integral(lambda xp, t: xp.where(t > 1.0, xp.nan, 1.0)), uncontrolled=("y",)
    )
    assert solve(problem, node).failure.code == "Unstable"


@pytest.mark.parametrize("clip", [False, True])
def test_states_that_must_stay_nonnegative(clip):
    options = {"domain": Domain(nonnegative="all", on_violation="clip" if clip else "reject")}
    u0 = [1.0, 0.2]
    if clip:
        problem, node = adaptive(draining, u0=u0, node_options=options)
        result = solve(problem, node, (0.0, 1.5))
        expected = plain(draining, stops=[1.5], u0=u0, nonnegative=True, clip=True)
        assert (result.accepted, result.rejected) == (len(expected.steps), expected.rejected)
        assert result.rhs_calls == expected.rhs
        np.testing.assert_allclose(result.states[-1], expected.states[-1], rtol=1e-10)
        assert result.states[-1][0] == 0.0
        return
    # Near zero the steps shrink until they cannot.
    problem, node = adaptive(draining, u0=u0, node_options=options)
    failure = solve(problem, node, (0.0, 1.5)).failure
    assert failure.code == "Unstable"
    # Before that, a step that goes too far is taken again with a fifth of its size.
    result = solve(problem, node, (0.0, 0.999), history=True)
    assert_follows(result, plain(draining, stops=[0.999], u0=u0, nonnegative=True))


def test_a_step_with_an_estimate_that_is_not_finite_is_taken_again():
    """The slope has no value past 1.3, so steps that reach it are rejected."""

    def singular(xp, u, t):
        return xp.stack([xp.where(t > 1.3, xp.nan, -u[0]), 0.0 * u[1] + 1.0])

    problem, node = adaptive(singular, dt0=1.0, dtmax=1.0)
    result = solve(problem, node, (1.0, 1.25), history=True)
    assert result.rejected == 0  # the step to 1.25 never reads the slope past 1.3
    failure = solve(problem, node, (1.0, 1.5)).failure
    assert failure.code == "Unstable"
    # At a size of 0.5 the first attempt fails, and the next one has a fifth of it.
    control = replace(node.control, dt0=0.5, maxiters=2)
    failure = solve(problem, replace(node, control=control), (1.0, 1.5)).failure
    assert failure.code == "MaxIters"
    assert failure.time == pytest.approx(1.1, rel=1e-15)


# The return codes


def blowing_up(xp, u, t):
    return u * u * 10.0


def nan_after_start(xp, u, t):
    return xp.where(t > 0.0, xp.nan, 1.0) * xp.ones_like(u)


@pytest.mark.parametrize(
    ("code", "formula", "control"),
    [
        (ReturnCode.DtNaN, nan_after_start, {}),
        (ReturnCode.MaxIters, oscillator, {"maxiters": 3}),
        (ReturnCode.DtLessThanMin, blowing_up, {"dtmin": 1e-3}),
        (ReturnCode.Unstable, blowing_up, {}),
    ],
    ids=lambda value: value.name if isinstance(value, ReturnCode) else "",
)
def test_every_code_that_ends_a_leaf(code, formula, control):
    problem, node = adaptive(formula, **control)
    failure = solve(problem, node).failure
    assert failure.code == code.name
    assert failure.node == "root"


def test_as_many_attempts_as_are_allowed():
    problem, node = adaptive(oscillator, dt0=1.5)
    needed = solve(problem, node)
    attempts = needed.accepted + needed.rejected
    enough = replace(node, control=replace(node.control, maxiters=attempts))
    assert_agree(solve(problem, enough).states, needed.states)
    short = replace(node, control=replace(node.control, maxiters=attempts - 1))
    failure = solve(problem, short).failure
    assert failure.code == "MaxIters"


def test_the_last_step_may_be_shorter_than_the_least_size():
    problem, node = adaptive(oscillator, dtmin=1e-4, dt0=0.01)
    result = solve(problem, node, outputs=[0.5, 0.50001, 2.0])
    np.testing.assert_array_equal(result.times[-3:], [0.5, 0.50001, 2.0])


def test_a_failed_check_ends_the_leaf():
    problem, node = adaptive(oscillator, check=lambda u, t: t <= 0.7)
    failure = solve(problem, node).failure
    assert failure.code == "Failure"


def test_a_violation_at_a_fixed_step_ends_the_leaf():
    problem, node = adaptive(draining, u0=[1.0, 0.2])
    fixed = replace(node, dt=0.3, domain=Domain(nonnegative="all"))
    failure = solve(problem, fixed, (0.0, 1.5), dt=1.5).failure
    assert failure.code == "DomainViolation"
    assert solve(problem, fixed, (0.0, 0.9), dt=0.9).accepted == 3


# Buffers, compilation and repetition


def test_without_history_step_capacity_does_not_limit_the_run():
    problem, node = adaptive(oscillator)
    outputs = [0.3, 1.1, 2.0]
    recorded = solve(problem, node, outputs=outputs, history=True)
    result = solve(problem, node, outputs=outputs, capacities=Capacities(accepted_steps=1))
    assert result.compilations == 1
    assert result.accepted == recorded.accepted > 1
    assert (result.rejected, result.rhs_calls) == (recorded.rejected, recorded.rhs_calls)
    np.testing.assert_allclose(result.states, recorded.states, rtol=1e-13)


def test_a_buffer_too_small_for_one_macro_step():
    problem, node = adaptive(oscillator)
    outputs = [0.3, 1.1, 2.0]
    whole = solve(problem, node, outputs=outputs, history=True)
    assert whole.compilations == 1
    assert whole.accepted > 4
    small = solve(
        problem, node, outputs=outputs, history=True, capacities=Capacities(accepted_steps=4)
    )
    # One more program, large enough for all of the macro step at once.
    assert small.compilations == 2
    np.testing.assert_allclose(small.states, whole.states, rtol=1e-13)
    assert (small.accepted, small.rejected) == (whole.accepted, whole.rejected)
    assert small.rhs_calls == whole.rhs_calls
    np.testing.assert_allclose(leaf_steps(small)[0], leaf_steps(whole)[0], rtol=1e-13)


def test_a_buffer_that_holds_some_macro_steps_needs_no_other_program():
    problem, node = adaptive(oscillator, dtmax=0.1)
    whole = solve(problem, node, dt=0.5, history=True)
    per_step = max(record.accepted for record in leaf_steps(whole)[1])
    small = solve(
        problem, node, dt=0.5, history=True, capacities=Capacities(accepted_steps=per_step)
    )
    assert small.compilations == 1
    assert_agree(small.states, whole.states)
    assert (small.accepted, small.rhs_calls) == (whole.accepted, whole.rhs_calls)


def test_a_run_compiles_once_however_many_steps_it_takes():
    sizes = []
    for reltol in (1e-3, 1e-9):
        problem, node = adaptive(oscillator, reltol=reltol, abstol=1e-9)
        spec = spec_of(problem, node, (0.0, 2.0), None, step=ALONE)
        result = run(spec)
        assert result.compilations == 1
        sizes.append((result.accepted, program_size(spec)))
    (few, small), (many, large) = sizes
    assert many > 3 * few
    assert small == large


def program_size(spec):
    context = build_context(spec)
    clock = build_clock(spec, context)
    program = build_segment(build_node(spec.config.schedule, context))
    carry = initial_carry(context, spec.problem.u0, spec.problem.p, 0.0, steps=64, samples=1)
    return len(
        str(jax.make_jaxpr(program)(carry, segment_inputs(clock, context, 0, 1, capacity=1)))
    )


def test_the_same_program_gives_the_same_bits():
    problem, node = adaptive(oscillator)
    spec = spec_of(problem, node, (0.0, 2.0), None, [0.3, 2.0], step=ALONE)
    context = build_context(spec)
    clock = build_clock(spec, context)
    inputs = segment_inputs(clock, context, 0, 1, capacity=1)

    def carry():
        start = initial_carry(context, problem.u0, problem.p, 0.0, steps=512, samples=1)
        # A program that reuses memory accepts no two arrays that share it.
        return jax.tree.map(lambda x: jnp.array(x, copy=True), start)

    program = compile_segment(build_segment(build_node(node, context)), carry(), inputs)
    first, second = program(carry(), inputs), program(carry(), inputs)
    assert first.counts.accepted > 0
    jax.tree.map(np.testing.assert_array_equal, first, second)


# The method behind the loop


class Halving:
    """A method that carries a count, fails at large steps, and reports what it costs."""

    def start(self, u):
        return jnp.int32(0)

    def step(self, equations, u, t, h, carried):
        value = equations.rhs(h)(u, t)
        return method.StepResult(
            u=u + h * value.value,
            error=jnp.zeros((1, u.size)),
            failure=jnp.where(h > 0.1, method.Failure.NO_CONVERGENCE, method.Failure.NONE),
            fault=value.fault,
            carried=carried + 1,
            if_rejected=carried + 100,
            work=method.Work(rhs=10 + carried.astype(jnp.int64)),
        )


def test_the_loop_serves_any_method(monkeypatch):
    monkeypatch.setattr(leaf_module, "step_method", lambda *_: Halving())
    problem, node = adaptive(draining, dt0=0.3, dtmax=0.3)
    result = solve(problem, node, (0.0, 0.375), history=True)
    steps, _ = leaf_steps(result)
    # 0.3 and 0.15 fail, 0.075 passes; an error of 0 lets the size grow as far as it may.
    assert result.rejected >= 2
    assert steps[0].tolist() == [0.0, 0.075]
    assert (steps[:, 1] <= 0.1).all()
    # The first three attempts carry 0, 100 and 200.
    assert result.rhs_calls >= 10 + 110 + 210


# What is refused


def test_what_an_adaptive_leaf_does_not_support():
    problem, node = adaptive(oscillator, dt_scope="cell")
    with pytest.raises(UnsupportedError, match="dt_scope 'cell'"):
        solve(problem, node)
    checked = replace(node, control=Control(), domain=Domain(nonnegative="all", check_stages=True))
    with pytest.raises(UnsupportedError, match="check_stages"):
        solve(problem, checked)
    with pytest.raises(ConfigError, match="no error estimate"):
        solve(problem, replace(node, alg="SSPRK33", control=Control()))
    several = SequenceNode(id="top", children=(replace(node, control=Control()),))
    with pytest.raises(ConfigError, match="single node"):
        solve(problem, several)
