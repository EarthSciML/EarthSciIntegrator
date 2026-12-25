"""A leaf that takes its steps from a table.

States are compared with plain NumPy steps at a relative tolerance of 1e-13 per step, which
is far above the rounding of one step and far below the effect of a wrong step.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator.errors import UnsupportedError
from earthsci_integrator.program.carry import initial_carry, make_interval
from earthsci_integrator.program.leaf import build_leaf
from earthsci_integrator.program.records import SAMPLES
from earthsci_integrator.program.status import ReturnCode
from earthsci_integrator.schedule import (
    Control,
    Domain,
    FrozenOperator,
    MaximumLimit,
    PrecisionRoles,
    SubcycleNode,
)
from earthsci_integrator.tableau import tableau
from exact_operators import cell_problem, small_problem
from hand_built import (
    Formula,
    compiled,
    context_of,
    equal_steps,
    inputs_of,
    leaf,
    plain_step,
    run,
    step_table,
    with_operators,
)

RTOL = 1e-13
WHOLE = make_interval(jnp.float64(0.0), jnp.float64(1.0))


def plain_steps(alg, f, u, rows):
    for t, h in rows:
        u, _, _ = plain_step(tableau(alg), f, u, t, h)
    return u


def test_each_invocation_takes_its_own_steps():
    problem = small_problem()
    values = problem.operators["quadratic"].values
    invocations = [equal_steps(0.0, 0.5, 3), equal_steps(0.5, 0.75, 1), equal_steps(0.75, 2.0, 4)]
    context = context_of(problem, leaf("only", "quadratic", alg="BS3"))
    advance = compiled(context)
    inputs = inputs_of([step_table("BS3", invocations)])
    carry = initial_carry(context, problem.u0, problem.p, 0.0)
    u, rows = problem.u0, 0
    for i, steps in enumerate(invocations):
        carry = advance(carry, inputs, WHOLE)
        u = plain_steps("BS3", lambda u, t: values(np, u, problem.p, t), u, steps)
        rows += len(steps)
        np.testing.assert_allclose(carry.u, u, rtol=rows * RTOL)
        np.testing.assert_array_equal(carry.cursors, [[i + 1, rows]])
    assert carry.status.code == ReturnCode.Success
    assert not carry.counts.accepted.any()


def test_a_leaf_adds_its_operators_and_leaves_other_states_alone():
    problem = cell_problem(5)
    advection, reaction = (problem.operators[name] for name in ("advection", "reaction"))
    steps = equal_steps(0.0, 1.0, 4)
    p = problem.p

    carry = run(problem, leaf("only", "advection"), [step_table("SSPRK33", [steps])])
    alone = plain_steps(
        "SSPRK33", lambda a, t: advection.values(np, a, p, t), problem.u0[:5], steps
    )
    np.testing.assert_allclose(carry.u[:5], alone, rtol=4 * RTOL)
    np.testing.assert_array_equal(carry.u[5:], problem.u0[5:])

    def both(u, t):
        value = reaction.values(np, u, p, t)
        value[:5] += advection.values(np, u, p, t)
        return value

    carry = run(problem, leaf("only", "advection", "reaction"), [step_table("SSPRK33", [steps])])
    np.testing.assert_allclose(
        carry.u, plain_steps("SSPRK33", both, problem.u0, steps), rtol=4 * RTOL
    )


def test_a_leaf_can_write_states_that_are_apart():
    decay = Formula("decay", [0, 2], lambda u, p, t: -u[jnp.array([0, 2])] * u[1])
    problem = with_operators(cell_problem(2), decay)
    carry = run(problem, leaf("only", "decay"), [step_table("SSPRK33", [[(0.0, 0.5)]])])
    u = problem.u0
    expected = plain_step(tableau("SSPRK33"), lambda x, t: -x * u[1], u[[0, 2]], 0.0, 0.5)[0]
    np.testing.assert_allclose(carry.u[jnp.array([0, 2])], expected, rtol=RTOL)
    np.testing.assert_array_equal(carry.u[jnp.array([1, 3])], u[[1, 3]])


def test_a_row_of_size_zero_is_taken_without_computing():
    # At size zero this right-hand side gives NaN times zero, so computing the step shows.
    broken_late = Formula(
        "broken_late", [0, 1], lambda u, p, t: jnp.where(t >= 1.0, jnp.nan, -u * u)
    )
    problem = with_operators(small_problem(), broken_late)
    node = leaf("only", "broken_late", alg="ForwardEuler")
    rows = [(0.0, 0.5), (0.5, 0.5), (1.0, 0.0)]
    with_it = run(problem, node, [step_table("ForwardEuler", [rows], [-1, -1, 0])], samples=1)
    without = run(problem, node, [step_table("ForwardEuler", [rows[:2]])], samples=1)
    assert with_it.status.code == ReturnCode.Success
    np.testing.assert_allclose(with_it.u, without.u, rtol=RTOL)
    np.testing.assert_array_equal(with_it.cursors, [[1, 3]])
    # It is a step like any other for the records.
    np.testing.assert_array_equal(with_it.records.samples[0], with_it.u)


def test_samples_go_to_the_slots_the_table_names():
    problem = cell_problem(3)
    advection = problem.operators["advection"]
    steps = equal_steps(0.0, 1.0, 5)
    table = step_table("Heun", [steps], [-1, 0, -1, 1, -1])
    carry = run(problem, leaf("only", "advection", alg="Heun"), [table], samples=3)

    def after(n):
        a = plain_steps(
            "Heun", lambda a, t: advection.values(np, a, problem.p, t), problem.u0[:3], steps[:n]
        )
        return np.concatenate([a, problem.u0[3:]])

    np.testing.assert_allclose(carry.records.samples[0], after(2), rtol=2 * RTOL)
    np.testing.assert_allclose(carry.records.samples[1], after(4), rtol=4 * RTOL)
    assert (carry.records.fill[SAMPLES], bool(carry.records.full)) == (2, False)

    full = run(problem, leaf("only", "advection", alg="Heun"), [table], samples=1)
    assert full.records.full


@pytest.mark.parametrize("compile_size", ["unrolled", "loop"])
def test_an_infinite_state_ends_the_leaf_at_its_step(compile_size):
    blow_up = Formula("blow_up", [0, 1], lambda u, p, t: jnp.where(t >= 0.5, jnp.inf, -u))
    problem = with_operators(small_problem(), blow_up)
    node = leaf("only", "blow_up", alg="ForwardEuler")
    context = context_of(problem, node, compile_size)
    carry = initial_carry(context, problem.u0, problem.p, 0.0, samples=4)
    carry = carry._replace(clock=carry.clock._replace(macro_index=jnp.int64(6)))
    table = step_table("ForwardEuler", [equal_steps(0.0, 1.0, 4)], [0, 1, 2, 3])
    carry = compiled(context)(carry, inputs_of([table]), WHOLE)
    status = carry.status
    assert (status.code, status.node) == (ReturnCode.Unstable, 0)
    assert (status.macro_index, status.macro_t) == (6, 0.0)
    assert status.node_t == 0.5  # the end of the last accepted step, a binary fraction
    assert carry.records.fill[SAMPLES] == 3  # the fourth step was not taken


def test_a_failed_check_comes_before_the_state_it_spoils():
    checked = Formula(
        "checked",
        [0, 1],
        lambda u, p, t: jnp.where(t >= 0.5, jnp.nan, -u),
        check=lambda u, t: t < 0.5,
    )
    problem = with_operators(small_problem(), checked)
    node = leaf("only", "quadratic", "checked", alg="ForwardEuler")
    carry = run(problem, node, [step_table("ForwardEuler", [equal_steps(0.0, 1.0, 4)])])
    status = carry.status
    assert (status.code, status.node_t) == (ReturnCode.Failure, 0.5)
    assert (status.document, status.check, status.element) == (1, 4, 7)


def test_more_steps_than_maxiters():
    problem = small_problem()
    table = step_table("Heun", [equal_steps(0.0, 1.0, 4)])

    def status(maxiters):
        control = Control(maxiters=maxiters)
        return run(problem, leaf("only", "quadratic", alg="Heun", control=control), [table]).status

    assert status(4).code == ReturnCode.Success
    assert (status(3).code, status(3).node_t) == (ReturnCode.MaxIters, 0.75)


def test_a_leaf_after_a_fault_takes_no_steps():
    problem = small_problem()
    context = context_of(problem, leaf("only", "quadratic", alg="Heun"))
    carry = initial_carry(context, problem.u0, problem.p, 0.0)
    failed = carry.status._replace(code=jnp.int32(ReturnCode.DtNaN), node=jnp.int32(5))
    inputs = inputs_of([step_table("Heun", [equal_steps(0.0, 1.0, 4)])])
    carry = compiled(context)(carry._replace(status=failed), inputs, WHOLE)
    np.testing.assert_array_equal(carry.u, problem.u0)
    assert (carry.status.code, carry.status.node) == (ReturnCode.DtNaN, 5)


def test_one_program_serves_tables_of_one_shape():
    counted = Formula("counted", [0, 1], lambda u, p, t: -u * u)
    problem = with_operators(small_problem(), counted)
    context = context_of(problem, leaf("only", "counted", alg="ForwardEuler"))
    advance = compiled(context)
    rows = equal_steps(0.0, 1.0, 4)
    ends = []
    for invocations in ([rows[:1], rows[1:]], [rows[:3], rows[3:]]):
        carry = initial_carry(context, problem.u0, problem.p, 0.0)
        inputs = inputs_of([step_table("ForwardEuler", invocations)])
        ends.append((invocations[0], advance(carry, inputs, WHOLE).u))
    assert counted.traces == 1
    for steps, u in ends:
        expected = plain_steps("ForwardEuler", lambda u, t: -u * u, problem.u0, steps)
        np.testing.assert_allclose(u, expected, rtol=len(steps) * RTOL)


def test_program_size_does_not_depend_on_steps_or_cells():
    def lines(cells, steps):
        problem = cell_problem(cells)
        context = context_of(problem, leaf("only", "advection", "reaction"))
        carry = initial_carry(context, problem.u0, problem.p, 0.0)
        inputs = inputs_of([step_table("SSPRK33", [equal_steps(0.0, 1.0, steps)])])
        return compiled(context).lower(carry, inputs, WHOLE).as_text().count("\n")

    assert lines(4, 2) == lines(400, 2) == lines(4, 300)


def test_parameters_bound_to_a_step_size():
    """u0' takes the leaf's step size, u1' the node's or the macro step's length."""
    sizes = Formula("sizes", [0, 1], lambda u, p, t: jnp.stack([p[0], p[1]]))
    problem = with_operators(small_problem(), sizes)
    rows = [(1.0, 0.25), (1.25, 0.5)]
    interval = make_interval(jnp.float64(1.0), jnp.float64(1.75), jnp.float64(3.0))
    for kind, size in (("node", 0.75), ("macro", 3.0)):
        node = leaf("only", "sizes", alg="ForwardEuler", bind_dt={"p0": "leaf", "p1": kind})
        context = context_of(problem, node)
        carry = initial_carry(context, np.zeros(2), problem.p, 1.0)
        carry = compiled(context)(carry, inputs_of([step_table("ForwardEuler", [rows])]), interval)
        np.testing.assert_allclose(carry.u, [0.25**2 + 0.5**2, size * 0.75], rtol=2 * RTOL)
        np.testing.assert_array_equal(carry.p, problem.p)


@pytest.mark.parametrize(
    ("options", "construct"),
    [
        ({"alg": "Rodas4"}, "Rodas4"),
        ({"alg": "Theta"}, "Theta"),
        ({"alg": "Tsit5", "dt": None, "control": Control(dt_scope="cell")}, "dt_scope 'cell'"),
        ({"frozen": (FrozenOperator("quadratic"),)}, "frozen"),
        ({"freeze": ("rate",)}, "freeze"),
        ({"domain": Domain(nonnegative="all", on_violation="clip")}, "clipping"),
        ({"domain": Domain(nonnegative="all", check_stages=True)}, "check_stages"),
    ],
)
def test_what_a_leaf_does_not_support(options, construct):
    context = context_of(small_problem(), leaf("only", "quadratic", **options))
    with pytest.raises(UnsupportedError, match=construct) as error:
        compiled(context)
    assert error.value.node == "only"


def test_other_precisions_and_data_are_refused():
    node = leaf("only", "quadratic")
    problem = small_problem()
    single = context_of(problem, node, precision={"quadratic": PrecisionRoles(rhs="f32")})
    with pytest.raises(UnsupportedError, match="f64"):
        compiled(single)
    compiled(context_of(problem, node, precision={"default": PrecisionRoles()}))

    context = context_of(problem, node)
    inputs = inputs_of([step_table("SSPRK33", [[(0.0, 1.0)]])])
    data = (jnp.zeros(3),)
    inputs = inputs._replace(forcing=inputs.forcing._replace(current=data, following=data))
    with pytest.raises(UnsupportedError, match="data"):
        compiled(context)(initial_carry(context, problem.u0, problem.p, 0.0), inputs, WHOLE)


def test_a_leaf_without_a_table_is_refused():
    inner = leaf("inner", "quadratic")
    outer = SubcycleNode(id="limited", child=inner, limits=(MaximumLimit(0.1),))
    with pytest.raises(UnsupportedError, match="interval depends"):
        build_leaf(inner, context_of(small_problem(), outer))
