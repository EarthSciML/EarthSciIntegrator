"""Operators built from the derived documents of a plan.

They are compared with the hand-written operators of the toy problems, with the automatic
derivatives of their own right-hand side, and with formulas. Tolerances are relative to the
largest magnitude of what is compared: 1e-13 where both sides do a few additions and
multiplications, and 1e-12 where they also evaluate a sine or an exponential.
"""

import json
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import made_plans
from earthsci_integrator import ConfigError, UnsupportedError, load_plan, replay, run
from earthsci_integrator.clock import build_clock, segment_inputs
from earthsci_integrator.conformance.cases import Case, Plans, Suite, load_cases
from earthsci_integrator.operators.bands import read_band
from earthsci_integrator.operators.interface import DenseLayout, SparseBlockLayout
from earthsci_integrator.operators.plan_problem import plan_problem
from earthsci_integrator.operators.toy import toy_problem
from earthsci_integrator.plan import load_plan_files
from earthsci_integrator.problem import RunSpec, StateLayout
from earthsci_integrator.program.carry import initial_carry
from earthsci_integrator.program.context import build_context
from earthsci_integrator.program.nodes import build_node
from earthsci_integrator.program.segment import build_segment
from planner import PLANNER, needs_compiler, needs_planner

SUITE = Suite("m2", Path(__file__).resolve().parents[2])
CASES = {case.id: case for case in load_cases(SUITE.cases)}
FIXTURES = SUITE.repository / "tests" / "conformance" / "plans" / "fixtures"

EXPLICIT = {"alg": "RK4", "dt": 0.1}
ROSENBROCK = {"alg": "Rodas4", "jacobian": "symbolic", "linsolve": {"dense_lu": {}}}


def assert_close(value, expected, rtol):
    value, expected = np.asarray(value), np.asarray(expected)
    assert value.shape == expected.shape
    largest = np.max(np.abs(expected), initial=0.0)
    assert np.max(np.abs(value - expected), initial=0.0) <= rtol * largest


def dense(operator, u, p, t, forcing=()):
    """Return an operator's Jacobian as one matrix over `operator.layout.positions`."""
    value, layout = np.asarray(operator.jac(u, p, t, forcing).value), operator.layout
    if isinstance(layout, DenseLayout):
        if layout.pattern is not None:
            outside = value - np.diag(np.diag(value))
            outside[layout.pattern] = 0.0
            assert not outside.any()
        return value
    if isinstance(layout, SparseBlockLayout):
        blocks = np.zeros((layout.block_size, layout.block_size, layout.cells))
        blocks[layout.rows, layout.columns] = value
        value = blocks
    return np.block([[np.diag(entry) for entry in row] for row in value])


def over_the_model(operator, call, arguments):
    """Return what a call returns as a vector, or a matrix, over the whole model state."""
    size = arguments[0].size
    if call == "jac":
        at = operator.layout.positions
        whole = np.zeros((size, size))
        whole[np.ix_(at, at)] = dense(operator, *arguments)
        return whole
    evaluation = getattr(operator, call)(*arguments)
    assert int(evaluation.fault.check) == -1
    whole = np.zeros(size)
    whole[operator.writes] = evaluation.value
    return whole


def states(rng, u0, count=3):
    """Return some states of the magnitude of `u0`, and one with zeros."""
    scale = np.where(np.nan_to_num(u0) == 0, 1e-3, np.nan_to_num(u0))
    made = [scale * rng.uniform(0.3, 1.7, u0.size) for _ in range(count)]
    return [*made, np.where(np.arange(u0.size) % 3 == 0, 0.0, made[0])]


# Against the hand-written operators

_ONE_LEAF = {
    "forced_decay": ("m2.forced_decay.Tsit5.fixed", "decay", 1e-12),
    "van_der_pol/nonstiff": ("m2.van_der_pol.nonstiff.RK4.fixed", "oscillator", 1e-13),
    "van_der_pol/stiff": ("m2.van_der_pol.stiff.Rodas4.adaptive", "oscillator", 1e-13),
    "robertson": ("m2.robertson.Rodas4.adaptive", "kinetics", 1e-13),
    "photostationary_cells": (
        "m2.photostationary_cells.Kvaerno4.adaptive",
        "photochemistry",
        1e-12,
    ),
    "advection_reaction": (
        "m2.advection_reaction.lie.order",
        ["transport", "reaction"],
        1e-13,
    ),
}
"""For each toy problem: a case on it, the operators of one leaf, and the tolerance."""


def rosenbrock_case(toy) -> Case:
    """Return a case whose plan has every document of the toy problem's operators."""
    name, operators, _ = _ONE_LEAF[toy]
    case = CASES[name]
    leaf = {**ROSENBROCK, "leaf": operators, "control": {"dt_scope": "global"}}
    return replace(case, id="rosenbrock", run_config={**case.run_config, "schedule": leaf})


@needs_compiler
@needs_planner
@pytest.mark.parametrize("name", _ONE_LEAF)
def test_planned_and_hand_written_operators_agree(name, tmp_path, rng):
    case, rtol = rosenbrock_case(name), _ONE_LEAF[name][2]
    plans = Plans(SUITE, tmp_path)
    plans.make(case, PLANNER)
    planned, toy = load_plan(plans.of(case)).spec.problem, toy_problem(name)
    order = np.concatenate([planned.layout.positions(state) for state in case.layout])
    to_plan = np.argsort(order)
    assert_close(planned.u0[order], toy.u0, rtol)
    # A plan has the parameters of the whole model, and names them after their component.
    values = dict(zip(planned.param_names, planned.p, strict=True))
    short = {parameter.split(".")[-1]: parameter for parameter in values}
    assert [values[short[parameter]] for parameter in toy.param_names] == list(toy.p)

    assert planned.operators.keys() == toy.operators.keys()
    for t in (0.0, 0.7, 1234.5):
        for u in states(rng, toy.u0):
            q = toy.p * rng.uniform(0.5, 1.5, toy.p.size)
            p = planned.p.copy()
            for parameter, value in zip(toy.param_names, q, strict=True):
                p[planned.param_names.index(short[parameter])] = value
            here = (jnp.asarray(u[to_plan]), jnp.asarray(p), jnp.float64(t), ())
            there = (jnp.asarray(u), jnp.asarray(q), jnp.float64(t), ())
            for name in planned.operators:
                made, written = planned.operators[name], toy.operators[name]
                assert made.depends_on_t == written.depends_on_t
                assert made.linear_in_u == written.linear_in_u
                for call in ("rhs", "ft"):
                    value = over_the_model(made, call, here)[order]
                    assert_close(value, over_the_model(written, call, there), rtol)
                matrix = over_the_model(made, "jac", here)[np.ix_(order, order)]
                assert_close(matrix, over_the_model(written, "jac", there), rtol)


# Against the derivatives of their own right-hand side


def assert_derivatives(problem, rng, rtol, times=(0.3, 2.0)):
    """Compare each operator's `jac` and `ft` with derivatives of its `rhs`."""
    checked = 0
    for operator in problem.operators.values():
        if operator.jacobian is None:
            continue
        columns = operator.layout.positions
        rows = np.searchsorted(columns, operator.writes)
        for t in times:
            for u in states(rng, problem.u0):

                def rhs(u, t, operator=operator):
                    return operator.rhs(u, jnp.asarray(problem.p), t, ()).value

                arguments = (jnp.asarray(u), jnp.asarray(problem.p), jnp.float64(t), ())
                expected = np.zeros((columns.size, columns.size))
                expected[rows] = jax.jacfwd(rhs)(arguments[0], arguments[2])[:, columns]
                assert_close(dense(operator, *arguments), expected, rtol)
                if operator.time_derivative is not None:
                    by_time = jax.jacfwd(rhs, argnums=1)(arguments[0], arguments[2])
                    assert_close(operator.ft(*arguments).value, by_time, rtol)
                checked += 1
    return checked


@needs_compiler
@pytest.mark.parametrize(
    "golden",
    [
        "toy_photostationary_cells/kvaerno4",
        "toy_robertson/rodas4",
        "toy_advection_reaction/strang",
        "cell_block_leaf/rodas4_dense",
        "cell_block_wide/rodas4_dense",
        "assembly_inline/by-process",
        "cross_component_term/by-owner",
        "held_inputs/together",
    ],
)
def test_jacobians_are_derivatives_of_the_right_hand_side(golden, rng):
    """These are plans the planner wrote, with blocks per cell and with other structures."""
    problem = load_plan(FIXTURES / f"{golden}.golden").spec.problem
    assert assert_derivatives(problem, rng, 1e-12) > 0


@needs_compiler
def test_states_in_another_order_and_every_kind_of_band(tmp_path, rng):
    """The documents put the scalar first, and the Jacobian has offsets, a sum over a
    subscript, constant subscripts and two bands in one place."""
    problem = load_plan(made_plans.mixed_plan(tmp_path / "plan", ROSENBROCK)).spec.problem
    assert [variable.name for variable in problem.layout.variables] == ["M.a", "M.z", "M.zz"]
    (operator,) = problem.operators.values()
    assert operator.right_hand_side.written != ((0, problem.u0.size),)
    k, c = problem.p[[problem.param_names.index(name) for name in ("M.k", "M.c")]]
    for u in states(rng, problem.u0):
        a, z, zz = u[:4], u[4], u[5:]
        rate = -k * a * z + np.array([0, *a[:3]]) + zz[::-1] * 9.0
        expected = np.concatenate([rate, [zz[2] - c * z + a.sum()], a * zz])
        value = operator.rhs(jnp.asarray(u), jnp.asarray(problem.p), jnp.float64(3.0), ()).value
        assert_close(value, expected, 1e-13)
    assert assert_derivatives(problem, rng, 1e-13) > 0


@needs_compiler
def test_no_permutation_when_the_orders_agree():
    problem = load_plan(FIXTURES / "toy_robertson/rodas4.golden").spec.problem
    (operator,) = problem.operators.values()
    arguments = (jnp.asarray(problem.u0), jnp.asarray(problem.p), jnp.float64(0.0), ())
    document = operator.right_hand_side
    fragment = document.program.fragment
    alone = jax.make_jaxpr(fragment)(arguments[0], jnp.zeros(0), *arguments[1:])
    whole = jax.make_jaxpr(lambda *x: operator.rhs(*x).value)(*arguments)

    def count(jaxpr):
        return sum(1 for equation in jaxpr.eqns if equation.primitive.name != "broadcast_in_dim")

    # The fragment is called once, and nothing gathers or joins states around it.
    assert count(whole.jaxpr) <= count(alone.jaxpr) + 1


def test_bands_outside_a_state_and_repeated_names():
    layout = StateLayout.of({"x": (3, 3), "y": (3,)})
    every = [[1, 3], [1, 3]]
    band = read_band(
        {"row": "x", "col": "y", "rows": every, "row_idx": ["i", "j"],
         "col_idx": [{"op": "+", "args": ["i", 1]}]},
        layout,
    )  # fmt: skip
    # Column-major: the rows with i = 3 have no column.
    assert band.rows.tolist() == band.elements.tolist() == [0, 1, 3, 4, 6, 7]
    assert band.columns.tolist() == [1, 2, 1, 2, 1, 2]
    table = {"op": "const", "value": [3, 1, 2], "args": []}
    diagonal = {"row": "x", "col": "y", "rows": every, "row_idx": ["i", "i"]}
    band = read_band({**diagonal, "col_idx": [{"op": "index", "args": [table, "i"]}]}, layout)
    # The name stands for the second of the two axes.
    assert band.columns.tolist() == [2, 2, 2, 0, 0, 0, 1, 1, 1]
    with pytest.raises(UnsupportedError, match="'mod' in a column subscript"):
        read_band({**diagonal, "col_idx": [{"op": "mod", "args": ["i", 2]}]}, layout)


# In a run


@needs_compiler
def test_a_planned_run_is_repeated_from_its_tape():
    plan = load_plan(FIXTURES / "toy_robertson/rodas4.golden")
    spec = replace(plan.spec, options=replace(plan.spec.options, history=True))
    result = run(spec)
    again = replay(spec, result.tape)
    assert result.retcode == again.retcode == "Success"
    assert again.accepted == result.accepted
    # The same program takes the same steps. The states of the kinetics are at most 1, and
    # rounding may differ where the controllers' choices no longer enter.
    np.testing.assert_allclose(again.states, result.states, rtol=0, atol=1e-13)


@needs_compiler
@pytest.mark.parametrize("disable_jit", [False, True])
def test_a_failed_check_ends_the_run(disable_jit, tmp_path):
    """The second of three cells reads past the end of a table once its state reaches 5."""
    plan = load_plan(made_plans.gather_plan(tmp_path / "plan", EXPLICIT))
    spec = replace(plan.spec, options=replace(plan.spec.options, disable_jit=disable_jit))
    result = run(spec)
    assert result.retcode == "Failure"
    failure = result.failure
    assert failure.document == "derived/gather.rhs.esm"
    assert failure.node == "root"
    assert "E_TREEWALK_CONSTARRAY_OOB" in failure.message
    assert "failed at element 1 " in failure.message
    assert "index 6, outside 1..5" in failure.message
    # The state is that of the last macro step completed: every table entry is 1.
    assert failure.macro_step * 0.1 == pytest.approx(result.final_time)
    exact = 0.5 + np.array([1.0, 3.0, 2.0]) * result.final_time
    assert_close(result.final_state, exact, 1e-13)
    assert result.final_state[1] <= 5.0


@needs_compiler
def test_a_parameter_the_document_was_built_with_cannot_change(tmp_path):
    plan = load_plan(made_plans.shaped_plan(tmp_path / "plan", EXPLICIT))
    problem = plan.spec.problem
    assert problem.fixed_parameters == {"M.k": 0.5}
    p = problem.p.copy()
    p[problem.param_names.index("M.r")] = 2.0
    assert run(plan, p=p).succeeded
    p[problem.param_names.index("M.k")] = 0.25
    with pytest.raises(ConfigError, match=r"'M\.k' is 0\.25, and it cannot change from the 0\.5"):
        run(plan, p=p)


@needs_compiler
def test_a_node_cannot_set_such_a_parameter(tmp_path):
    leaf = {**EXPLICIT, "bind_dt": {"M.k": "leaf"}}
    with pytest.raises(UnsupportedError, match=r"setting 'M\.k'.*'root'"):
        load_plan(made_plans.shaped_plan(tmp_path / "plan", leaf))


def with_data(directory, data):
    files = load_plan_files(made_plans.data_plan(directory, EXPLICIT))
    return RunSpec(
        problem=plan_problem(files, {"M.s": data}),
        config=files.config,
        tspan=files.tspan,
        output_times=np.array([1.0]),
    )


@needs_compiler
def test_one_trace_serves_other_parameters_and_data(tmp_path):
    first = with_data(tmp_path / "plan", np.array([1.0, 2.0, 3.0, 4.0]))
    context = build_context(first)
    segment = build_segment(build_node(first.config.schedule, context))
    traces = 0

    @jax.jit
    def program(carry, inputs):
        nonlocal traces
        traces += 1
        return segment(carry, inputs)

    clock = build_clock(first, context)
    for k, data in ((0.5, first.problem.forcing[0]), (2.0, np.array([0.0, -1.0, 5.0, 0.5]))):
        carry = initial_carry(context, first.problem.u0, np.array([k]), 0.0)
        forcing = ((data,), (data,))
        end = program(carry, segment_inputs(clock, context, 0, 1, capacity=1, forcing=forcing))
        # RK4 multiplies the distance to the steady state by a polynomial at each step.
        x = -k * 0.1
        factor = (1 + x + x**2 / 2 + x**3 / 6 + x**4 / 24) ** 10
        assert_close(end.u, data / k + (1.0 - data / k) * factor, 1e-13)
    assert traces == 1

    # The run loop gives the same data to the same program.
    result = run(first)
    assert result.compilations == 1
    data = first.problem.forcing[0]
    factor = (1 - 0.05 + 0.05**2 / 2 - 0.05**3 / 6 + 0.05**4 / 24) ** 10
    assert_close(result.final_state, 2 * data + (1 - 2 * data) * factor, 1e-13)


@needs_compiler
def test_the_program_does_not_grow_with_the_number_of_cells(tmp_path, monkeypatch):
    def operations(cells):
        monkeypatch.setattr(made_plans, "CELLS", cells)
        plan = made_plans.mixed_plan(tmp_path / str(cells), ROSENBROCK)
        problem = load_plan(plan).spec.problem
        (operator,) = problem.operators.values()
        arguments = (jnp.asarray(problem.u0), jnp.asarray(problem.p), jnp.float64(0.0), ())
        calls = (operator.rhs, operator.jac, operator.ft)
        return [str(jax.make_jaxpr(call)(*arguments)).count(" = ") for call in calls]

    assert operations(40) == operations(160)


# What is refused


def edited(directory, change):
    path = directory / "plan.json"
    raw = json.loads(path.read_text())
    change(raw)
    path.write_text(json.dumps(raw))
    return directory


@pytest.mark.parametrize(
    "change, message",
    [
        (
            lambda raw: raw["operators"]["all"].update(held=["M.a"]),
            "observeds held during a step.*'root'",
        ),
        (lambda raw: raw["operators"]["all"].update(kind="condition"), "kind 'condition'"),
        (lambda raw: raw.update(kept=["M.a"]), "kept observeds"),
    ],
)
def test_refusals_name_the_construct(change, message, tmp_path):
    plan = edited(made_plans.mixed_plan(tmp_path / "plan", EXPLICIT), change)
    with pytest.raises(UnsupportedError, match=message):
        load_plan(plan)


def test_data_that_changes_is_refused(tmp_path):
    def change(raw):
        raw["forcing"]["M.s"]["cadence"] = "discrete"

    plan = edited(made_plans.data_plan(tmp_path / "plan", EXPLICIT), change)
    with pytest.raises(UnsupportedError, match=r"data that changes during a run \(M\.s\)"):
        load_plan(plan)


@needs_compiler
def test_an_operator_without_the_derivatives_its_method_needs(tmp_path):
    def without(kind):
        directory = made_plans.mixed_plan(tmp_path / kind, ROSENBROCK)
        (directory / "derived" / f"all.{kind}.esm").unlink()
        return edited(directory, lambda raw: raw["derived"].pop(f"derived/all.{kind}.esm"))

    with pytest.raises(UnsupportedError, match="a Jacobian of operator 'all'"):
        run(load_plan(without("jacobian")))
    with pytest.raises(UnsupportedError, match="a time derivative of operator 'all'"):
        run(load_plan(without("time_derivative")))
