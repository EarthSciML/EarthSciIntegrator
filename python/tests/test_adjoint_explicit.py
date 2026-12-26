"""Gradients of runs of one leaf with an explicit method, against three oracles.

`plain_adjoint.assert_gradient_is_right` states the oracles and their tolerances.
"""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agree import assert_agree
from earthsci_integrator import (
    ConfigError,
    RunError,
    UnsupportedError,
    adjoint,
    gradient,
    run,
    toy_problem,
)
from earthsci_integrator.adjoint import prepare
from earthsci_integrator.host.replay import clock_of_run
from earthsci_integrator.host.tape import LeafRecord, Tape
from earthsci_integrator.operators.interface import DenseLayout
from earthsci_integrator.problem import Problem, StateLayout
from earthsci_integrator.schedule import (
    EveryNode,
    MacroStep,
    MapNode,
    SequenceNode,
)
from exact_operators import SwapAndCount, cell_problem, small_problem
from hand_built import EXPLICIT_METHODS, Formula, failing, leaf, with_operators
from plain_adjoint import (
    assert_gradient_is_right,
    differentiating,
    differs,
    plain_functional,
    with_products,
)
from plain_run import spec_of
from recorded_runs import CLIPS, TIGHT, draining


def one_leaf(alg, over, *, dt=0.1, outputs=(0.35, 0.5, 1.0), step=0.25, every=1, **options):
    """Return a run over [0, 1] of the operator `quadratic`, which depends on time."""
    problem = small_problem()
    with_products(problem.operators["quadratic"])
    node = leaf("root", "quadratic", alg=alg, dt=dt, **options)
    spec = spec_of(problem, node, (0.0, 1.0), None, outputs, step=MacroStep(dt=step))
    return differentiating(spec, "x", over, every=every)


@pytest.mark.parametrize("over", ["final", "time", "saveat"])
@pytest.mark.parametrize("alg", EXPLICIT_METHODS)
def test_fixed_steps(alg, over):
    """The steps are 0.1 long, except those that end at a macro step or an output."""
    assert_gradient_is_right(one_leaf(alg, over))


@pytest.mark.parametrize("over", ["final", "time", "saveat"])
@pytest.mark.parametrize("alg", ["Heun", "BS3", "Tsit5", "RK4", "SSPRK43"])
def test_steps_that_the_leaf_chose(alg, over):
    """The gradient holds the recorded steps fixed. The run is one macro step of the program."""
    control = replace(TIGHT, reltol=1e-4, abstol=1e-6)
    made = assert_gradient_is_right(one_leaf(alg, over, dt=None, step=None, control=control))
    assert made.run.accepted > 5


def draining_run(over, *, alone):
    problem = Problem(
        name="draining",
        layout=StateLayout.of({"u": (5,)}),
        u0=np.array([0.5, 0.6, 0.7, 0.8, 5.0]),
        param_names=("rate",),
        p=np.array([1.3]),
        tspan=(0.0, 1.0),
        operators={
            "drain": with_products(
                Formula(
                    "drain",
                    np.arange(5),
                    lambda u, p, t: p[0] * draining(u, t, jnp) * (1.0 + 0.1 * u[::-1]),
                )
            )
        },
    )
    node = leaf("root", "drain", alg="BS3", dt=None, control=TIGHT, domain=CLIPS)
    step = None if alone else 0.25
    return differentiating(
        spec_of(problem, node, (0.0, 1.0), None, step=MacroStep(dt=step)), "u", over
    )


@pytest.mark.parametrize("alone", [True, False])
@pytest.mark.parametrize("over", ["final", "time"])
def test_steps_that_clip(over, alone):
    """A clipped state passes no derivative through, and the clips are those of the tape."""
    made = assert_gradient_is_right(draining_run(over, alone=alone))
    clips = [clip for record in made.run.tape.records for clip in getattr(record, "clips", ())]
    assert len({states for _, states in clips}) > 1


def test_a_step_that_was_not_computed():
    """A step too short to compute leaves the state and the cotangent as they are."""
    spec, sweep, *_ = prepare(one_leaf("BS3", "final", every=100))
    made = gradient(spec)
    clock = clock_of_run(spec, made.run.tape)
    (steps,) = clock.leaves
    computed = steps.computed.copy()
    computed[4] = False
    clock = replace(clock, leaves=(replace(steps, computed=computed),))
    result = sweep.run(clock, made.run.checkpoints)

    records, row = [], 0
    for record in made.run.tape.records:
        if isinstance(record, LeafRecord):
            rows = range(row, row + len(record.steps))
            kept = tuple(x for i, x in zip(rows, record.steps, strict=True) if i != 4)
            row, record = rows.stop, replace(record, steps=kept)
        records.append(record)
    by_u, by_p = jax.grad(plain_functional(spec, Tape(tuple(records))), (0, 1))(
        spec.problem.u0, spec.problem.p
    )
    assert differs(result.u, by_u) <= 1e-12
    assert differs(result.p, by_p) <= 1e-12


def test_states_outside_the_leaf():
    """The integral counts them for the whole run, and the leaf leaves them alone."""
    # "mixed" is half in the leaf and half outside it.
    layout = StateLayout.of({"first": (2,), "mixed": (4,), "last": (2,)})
    problem = replace(cell_problem(4), layout=layout)
    with_products(problem.operators["advection"])
    node = leaf("root", "advection", alg="SSPRK43", dt=0.1)
    spec = spec_of(problem, node, (0.0, 1.0), None, step=MacroStep(dt=0.25))
    assert_gradient_is_right(differentiating(spec, "mixed", "time", "mean"))
    made = gradient(differentiating(spec, "last", "time", "mean"))
    assert differs(made.u0, [0.0] * 6 + [0.5] * 2) <= 1e-15
    assert not np.any(made.p)


def test_where_and_mean():
    problem = toy_problem("advection_reaction")
    node = leaf("root", "reaction", alg="Tsit5", dt=0.01)
    spec = spec_of(problem, node, (0.0, 0.05), None, step=MacroStep(dt=0.05))
    made = gradient(differentiating(spec, "B", reduction="mean", where={"cell": (3, 4)}))
    touched = np.flatnonzero(made.u0)
    np.testing.assert_array_equal(touched, [2, 3, 66, 67])
    assert made.functional == pytest.approx(np.mean(made.run.final_state[66:68]), rel=1e-15)


def test_other_initial_values():
    spec = one_leaf("BS3", "final")
    u0, p = np.array([0.3, 0.9]), np.array([1.1, -0.4])
    made = gradient(spec, u0=u0, p=p)
    other = replace(spec, problem=replace(spec.problem, u0=u0, p=p))
    expected = gradient(other)
    assert made.functional == expected.functional
    np.testing.assert_array_equal(made.u0, expected.u0)
    np.testing.assert_array_equal(made.p, expected.p)


@pytest.mark.parametrize(
    ("wrt", "state", "parameters"),
    [
        (("u0",), True, None),
        (("params:numeric",), False, [True, True]),
        (("params:p1",), False, [False, True]),
        (("u0", "params:p*"), True, [True, True]),
        (("params:*0",), False, [True, False]),
    ],
)
def test_what_wrt_asks_for(wrt, state, parameters):
    spec = one_leaf("Heun", "final")
    whole = gradient(spec)
    adjoint_ = replace(spec.config.adjoint, wrt=wrt)
    made = gradient(replace(spec, config=replace(spec.config, adjoint=adjoint_)))
    if state:
        assert_agree(made.u0, whole.u0)
    else:
        assert made.u0 is None
    if parameters is None:
        assert made.p is None
    else:
        assert np.isnan(made.p).tolist() == [not wanted for wanted in parameters]
        assert_agree(made.p[parameters], whole.p[parameters])


def test_a_state_gradient_needs_no_product_of_the_parameters():
    spec = one_leaf("Heun", "final")
    expected = gradient(spec).u0
    del spec.problem.operators["quadratic"].vjp_p
    with pytest.raises(UnsupportedError, match="'quadratic', which has no vjp_p"):
        gradient(spec)
    adjoint_ = replace(spec.config.adjoint, wrt=("u0",))
    made = gradient(replace(spec, config=replace(spec.config, adjoint=adjoint_)))
    assert_agree(made.u0, expected)


def test_without_compiling():
    spec = one_leaf("Heun", "time", outputs=(1.0,))
    expected = gradient(spec)
    made = gradient(replace(spec, options=replace(spec.options, disable_jit=True)))
    assert differs(made.u0, expected.u0) <= 1e-14
    assert differs(made.p, expected.p) <= 1e-14


def with_node(node, problem=None):
    problem = problem or with_operators(small_problem(), maps=(SwapAndCount(),))
    with_products(problem.operators["quadratic"])
    return differentiating(spec_of(problem, node, (0.0, 1.0), None, step=MacroStep(dt=0.25)), "x")


def in_sequence(*children):
    return SequenceNode(id="root", children=children)


QUADRATIC = leaf("child", "quadratic")
REFUSED = {
    "the adjoint of the every node": EveryNode(id="part", child=QUADRATIC, period=0.5),
    "the adjoint of the option bind_dt": leaf("part", "quadratic", bind_dt={"p0": "leaf"}),
    "the adjoint of a map that sets parameters": MapNode(id="part", operator="swap"),
}


@pytest.fixture
def nothing_runs(monkeypatch):
    def fail(*_, **__):
        raise AssertionError("the run was started")

    monkeypatch.setattr(adjoint, "run", fail)


@pytest.mark.parametrize("construct", REFUSED)
def test_what_is_refused(construct, nothing_runs):
    with pytest.raises(UnsupportedError) as error:
        gradient(with_node(in_sequence(leaf("first", "quadratic"), REFUSED[construct])))
    assert (error.value.construct, error.value.node) == (construct, "part")


def test_an_operator_that_may_read_other_states_is_refused(nothing_runs):
    problem = cell_problem(4)
    advection = with_products(problem.operators["advection"])
    spec = differentiating(spec_of(problem, leaf("root", "advection"), (0.0, 1.0), 0.25), "a")
    for reads in (None, np.arange(8)):
        advection.reads = reads
        with pytest.raises(UnsupportedError, match="'advection' may read states that the leaf"):
            gradient(spec)


def test_configurations_that_are_refused(nothing_runs):
    spec = one_leaf("Heun", "final")

    def with_adjoint(**changes):
        config = replace(spec.config, adjoint=replace(spec.config.adjoint, **changes))
        return replace(spec, config=config)

    with pytest.raises(ConfigError, match="no adjoint"):
        gradient(replace(spec, config=replace(spec.config, adjoint=None)))
    with pytest.raises(ConfigError, match="'params:q' matches no parameter"):
        gradient(with_adjoint(wrt=("params:q",)))
    for entry in ("fields:x", "forcing:x"):
        with pytest.raises(UnsupportedError, match=entry):
            gradient(with_adjoint(wrt=(entry,)))
    with pytest.raises(ConfigError, match="no state 'z'"):
        functional = replace(spec.config.adjoint.functional, variable="z")
        gradient(with_adjoint(functional=functional))


def test_a_run_that_fails():
    problem = toy_problem("van_der_pol/stiff")
    spec = differentiating(
        spec_of(problem, leaf("root", "oscillator", alg="Heun"), (0.0, 20.0), 0.5), "y"
    )
    with pytest.raises(RunError, match="Unstable"):
        gradient(spec)


def test_a_run_that_fails_after_an_output_inside_a_macro_step():
    """The run keeps the output, and has no functional and no gradient."""
    spec = one_leaf("Tsit5", "saveat", step=1.0, outputs=(0.35, 0.5, 1.0))
    late = Formula("late", [0], lambda u, p, t: 0.0 * u[:1], check=lambda u, t: t <= 0.45)
    root = replace(spec.config.schedule, operators=("quadratic", "late"))
    problem = with_operators(spec.problem, with_products(late))
    spec = replace(spec, problem=problem, config=replace(spec.config, schedule=root))
    np.testing.assert_array_equal(run(spec).times, [0.0, 0.35])
    with pytest.raises(RunError, match=r"check 4 .* in macro step 0"):
        gradient(spec)


def test_a_check_that_fails_in_a_product():
    operator = with_products(Formula("checked", [0], lambda u, p, t: -p[0] * u))
    exact = operator.vjp_u
    operator.vjp_u = lambda u, p, t, forcing, w: exact(u, p, t, forcing, w)._replace(
        fault=failing(t < 0.5)
    )
    operator.layout = DenseLayout(np.arange(1))
    problem = Problem(
        name="checked",
        layout=StateLayout.of({"x": ()}),
        u0=np.ones(1),
        param_names=("k",),
        p=np.ones(1),
        tspan=(0.0, 1.0),
        operators={"checked": operator},
        documents=("first", "second"),
    )
    spec = differentiating(spec_of(problem, leaf("root", "checked"), (0.0, 1.0), 0.25), "x")
    with pytest.raises(RunError, match="check 4 of document 'second' failed in the adjoint"):
        gradient(spec)
