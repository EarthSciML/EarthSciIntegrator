"""The integral of a functional over a run, against plain Python.

The integral is defined as one more state q with q' = psi(u), advanced by the leaf's own
method. So the plain run takes the steps on the tape with that state added. It is compared
at 1e-12 per step taken for the explicit and the Rosenbrock methods, and at 1e-9 for the
implicit ones, whose stages are known to the tolerance of Newton's method.
"""

from dataclasses import replace
from itertools import pairwise

import jax.numpy as jnp
import numpy as np
import pytest

from agree import assert_agree
from earthsci_integrator import ConfigError, Spans, UnsupportedError, replay, run
from earthsci_integrator.host.tape import LeafRecord
from earthsci_integrator.problem import StateLayout, StateVariable
from earthsci_integrator.schedule import Adjoint, Control, Functional, LinsolveSpec, MacroStep
from earthsci_integrator.tableau import tableau
from exact_operators import cell_problem, small_problem
from hand_built import EXPLICIT_METHODS, Formula, leaf, plain_step, with_operators
from plain_implicit import plain_sdirk_step
from plain_rosenbrock import plain_step as plain_rosenbrock_step
from plain_run import spec_of
from recorded_runs import sequence

DENSE = LinsolveSpec(kind="dense_lu")
ROSENBROCK = ("KPP_Ros3", "Rodas3", "Rodas4", "Rodas5P", "Rosenbrock23")
SDIRK = ("BackwardEuler", "TRBDF2", "Kvaerno3", "Kvaerno4")


def integrating(spec, reduction="sum", variable="x", **options):
    """Return a run that integrates a functional of `variable`."""
    functional = Functional(reduction=reduction, variable=variable, over="time", **options)
    adjoint = Adjoint(functional=functional, wrt=("u0",))
    return replace(spec, config=replace(spec.config, adjoint=adjoint))


def small_run(alg, *, dt=None, tspan=(0.0, 1.0), outputs=None, step=None, **options):
    """Return a run of one leaf over the operator `quadratic`."""
    if dt is None:
        options.setdefault("control", Control(reltol=1e-6, abstol=1e-8))
    if tableau(alg).family != "explicit_rk":
        options.setdefault("linsolve", DENSE)
    node = leaf("root", "quadratic", alg=alg, dt=dt, **options)
    step = step or MacroStep(dt=0.25)
    return spec_of(small_problem(), node, tspan, None, outputs, step=step, history=True)


def steps_of(result):
    records = [record for record in result.tape.records if isinstance(record, LeafRecord)]
    return [step for record in records for step in record.steps]


def augmented(problem, weights):
    """Return the operator `quadratic` with the integral of `weights @ u` as a last state."""
    operator, p = problem.operators["quadratic"], problem.p

    def f(y, t):
        return np.append(operator.values(np, y[:2], p, t), weights @ y[:2])

    def jacobian(y, t):
        x, z = y[:2]
        return np.array([[0.0, p[0], 0.0], [-p[0] - p[1] * z, -p[1] * x, 0.0], [*weights, 0.0]])

    def slope_t(y, t):
        return np.array([2.0 * p[1] * t, 0.0, 0.0])

    return f, jacobian, slope_t


def plain_integral(spec, steps, weights):
    """Return the integral over some steps, and the state after them."""
    f, jacobian, slope_t = augmented(spec.problem, np.array(weights))
    tab = tableau(spec.config.schedule.alg)
    y = np.append(spec.problem.u0, 0.0)
    for t, h in steps:
        if tab.family == "explicit_rk":
            y = plain_step(tab, f, y, t, h)[0]
        elif tab.family == "rosenbrock":
            y = plain_rosenbrock_step(tab, f, jacobian, slope_t, y, t, h).u
        else:
            y = plain_sdirk_step(tab, f, jacobian, y, t, h, (np.full(3, 1e-13), 1e-13)).u
    return y[-1], y[:2]


@pytest.mark.parametrize("compile_size", ["unrolled", "loop"])
@pytest.mark.parametrize("alg", [*EXPLICIT_METHODS, *ROSENBROCK])
def test_the_integral_of_fixed_steps(alg, compile_size):
    spec = integrating(small_run(alg, dt=0.1))
    spec = replace(spec, options=replace(spec.options, compile_size=compile_size))
    result = run(spec)
    steps = steps_of(result)
    expected, u = plain_integral(spec, steps, [1.0, 0.0])
    np.testing.assert_allclose(result.states[-1], u, rtol=1e-12 * len(steps))
    np.testing.assert_allclose(result.integral, expected, rtol=1e-12 * len(steps))


@pytest.mark.parametrize("alg", SDIRK)
def test_the_integral_of_implicit_steps(alg):
    spec = integrating(small_run(alg, dt=0.1, control=Control(reltol=1e-13, abstol=1e-13)))
    result = run(spec)
    expected, u = plain_integral(spec, steps_of(result), [1.0, 0.0])
    np.testing.assert_allclose(result.states[-1], u, rtol=1e-9)
    np.testing.assert_allclose(result.integral, expected, rtol=1e-9)


@pytest.mark.parametrize("theta", [0.0, 0.5, 0.7, 1.0])
def test_the_integral_of_theta_steps(theta):
    """Each step adds (h (1 - theta)) psi(u_n) + theta (h psi(u_{n+1}))."""
    options = {"control": Control(reltol=1e-12, abstol=1e-12), "theta": theta}
    result = run(integrating(small_run("Theta", dt=0.25, **options)))
    x = [checkpoint.u[0] for checkpoint in result.checkpoints]
    assert len(x) == 5
    expected = sum(0.25 * ((1 - theta) * a + theta * b) for a, b in pairwise(x))
    np.testing.assert_allclose(result.integral, expected, rtol=1e-13)


def test_the_integral_of_linearized_steps():
    """The state is linear in the functional, so each step adds h psi(u_{n+1})."""
    options = {"control": Control(), "implicit_solve": "linearized"}
    result = run(integrating(small_run("BackwardEuler", dt=0.25, **options)))
    x = [checkpoint.u[0] for checkpoint in result.checkpoints]
    np.testing.assert_allclose(result.integral, 0.25 * sum(x[1:]), rtol=1e-13)


@pytest.mark.parametrize("alone", [False, True])
@pytest.mark.parametrize("alg", ["Tsit5", "SSPRK43", "Rodas4", "TRBDF2"])
def test_only_accepted_steps_count(alg, alone):
    options = {"control": Control(reltol=1e-6, abstol=1e-8, dt0=0.9)}
    step = MacroStep() if alone else MacroStep(dt=1.0)
    spec = integrating(small_run(alg, step=step, **options))
    result = run(spec)
    assert result.rejected > 0
    steps = steps_of(result)
    expected, _ = plain_integral(spec, steps, [1.0, 0.0])
    # The stages of an implicit method are only as good as the leaf's tolerance.
    rtol = 1e-6 if alg == "TRBDF2" else 1e-12 * len(steps)
    np.testing.assert_allclose(result.integral, expected, rtol=rtol)
    # The functional does not take part in the choice of the steps.
    without = run(small_run(alg, step=step, **options))
    np.testing.assert_allclose(steps_of(without), steps, rtol=1e-9)


# What is integrated


def cells(cells=7):
    """Return `cell_problem` with a leaf that writes only its first state."""
    problem = cell_problem(cells)
    layout = StateLayout(
        (
            StateVariable("a", 0, (cells,), ("cell",)),
            StateVariable("b", cells, (cells,), ("cell",)),
        )
    )
    return replace(problem, layout=layout)


def cell_run(**options):
    node = leaf("root", "advection", alg="SSPRK33", dt=0.05)
    return integrating(spec_of(cells(), node, (0.0, 1.0), 0.25, history=True), **options)


@pytest.mark.parametrize(
    ("where", "chosen"),
    [({}, slice(0, 7)), ({"cell": 3}, slice(2, 3)), ({"cell": (2, 5)}, slice(1, 5))],
)
def test_the_elements_that_are_chosen(where, chosen):
    total = run(cell_run(variable="b", where=where)).integral
    mean = run(cell_run(variable="b", where=where, reduction="mean")).integral
    # The leaf leaves `b` as it is.
    b = cells().u0[7:][chosen]
    np.testing.assert_allclose([total, mean], [b.sum(), b.mean()], rtol=1e-13)
    # Advection moves `a` around and keeps its sum.
    if not where:
        everything = run(cell_run(variable="a")).integral
        np.testing.assert_allclose(everything, cells().u0[:7].sum(), rtol=1e-13)


@pytest.mark.parametrize(
    "options",
    [
        {"variable": "c"},
        {"variable": "a", "where": {"level": 1}},
        {"variable": "a", "where": {"cell": 8}},
        {"variable": "a", "where": {"cell": (3, 2)}},
        {"variable": "a", "integrate_in": "other"},
    ],
)
def test_a_functional_that_does_not_fit_the_problem(options):
    with pytest.raises(ConfigError):
        run(cell_run(**options))


def test_the_functionals_that_are_not_supported():
    several = spec_of(cells(), sequence(leaf("only", "advection")), (0.0, 1.0), 0.25)
    with pytest.raises(UnsupportedError, match="not a single leaf") as error:
        run(integrating(several, variable="a"))
    assert error.value.node == "root"
    linearized = small_run("Theta", dt=0.25, theta=0.5, implicit_solve="linearized")
    with pytest.raises(UnsupportedError, match="linearized theta"):
        run(integrating(linearized))


def test_a_run_without_a_functional_over_time_has_no_integral():
    assert run(small_run("RK4", dt=0.1)).integral is None


# Along a run


@pytest.mark.parametrize("alg", ["Tsit5", "Rosenbrock23", "TRBDF2"])
def test_the_integral_in_replays_and_checkpoints(alg):
    """The same program on the same device gives the same bits, and a replay is another one."""
    spec = integrating(small_run(alg))
    result = run(spec)
    assert_agree(replay(spec, result.tape).integral, result.integral)
    kept = [float(checkpoint.integrals[0]) for checkpoint in result.checkpoints]
    assert kept[0] == 0.0 and kept[-1] == result.integral
    spans, taped = Spans(spec), Spans(spec, result.tape)
    for start in range(len(kept) - 1):
        assert spans.run(result.checkpoints[start], 1).integral == kept[start + 1]
        assert_agree(taped.run(result.checkpoints[start], 1).integral, kept[start + 1])


def test_a_fault_leaves_the_integral_of_the_completed_macro_steps():
    """The third macro step fails in its second half, after steps that add to the integral."""
    slope = Formula(
        "until", [0, 1], lambda u, p, t: jnp.where(t > 0.6, jnp.nan, 1.0) * jnp.stack([u[1], u[0]])
    )
    problem = with_operators(small_problem(), slope)

    def until(end):
        node = leaf("root", "until", alg="RK4", dt=0.05)
        return integrating(spec_of(problem, node, (0.0, end), 0.25, history=True))

    failed, whole = run(until(1.0)), run(until(0.5))
    assert failed.failure.code == "Unstable" and failed.failure.macro_step == 2
    assert failed.final_time == 0.5
    np.testing.assert_allclose(failed.integral, whole.integral, rtol=1e-13)
    assert failed.checkpoints[-1].integrals[0] == failed.integral
