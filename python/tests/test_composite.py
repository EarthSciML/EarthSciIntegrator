"""The nodes that run other nodes, the map node, and the cost of their programs.

States are compared with the same steps composed in NumPy at a relative tolerance of 1e-13
per step, as in the tests of one step. Where a value is a sum of binary fractions, or was
only moved, the comparison is exact.
"""

import re

import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator.errors import UnsupportedError
from earthsci_integrator.operators.interface import MapEvaluation, no_document_fault
from earthsci_integrator.program import composite
from earthsci_integrator.program.carry import initial_carry, make_interval
from earthsci_integrator.program.status import ReturnCode
from earthsci_integrator.schedule import (
    EveryNode,
    IncrementBinding,
    MapNode,
    Newton,
    NonlinearMethod,
    SequenceNode,
    SolveNode,
    SplitExplicitNode,
    StrangNode,
    SubcycleNode,
)
from earthsci_integrator.tableau import tableau
from exact_operators import cell_problem, small_problem
from hand_built import (
    FORMS,
    Formula,
    compiled,
    context_of,
    failing,
    inputs_of,
    leaf,
    plain_step,
    run,
    step_table,
    with_operators,
)

RTOL = 1e-13
forms = pytest.mark.parametrize("form", FORMS)


def one_step_each(alg, *intervals):
    """Return the table of invocations that take one step over each interval."""
    return step_table(alg, [[(t0, t1 - t0)] for t0, t1 in intervals])


def plain_leaf(problem, name, u, t0, t1, alg="SSPRK33"):
    operator = problem.operators[name]
    part, _, _ = plain_step(
        tableau(alg),
        lambda x, t: operator.values(np, np.concatenate([x, u[x.size :]]), problem.p, t),
        u[operator.writes],
        t0,
        t1 - t0,
    )
    return np.concatenate([part, u[part.size :]])


def test_a_sequence_runs_its_children_in_order():
    problem = cell_problem(6)
    node = SequenceNode(id="root", children=(leaf("a", "advection"), leaf("r", "reaction")))
    tables = [one_step_each("SSPRK33", (0.0, 0.5))] * 2
    carry = run(problem, node, tables, 0.0, 0.5)
    u = plain_leaf(problem, "advection", problem.u0, 0.0, 0.5)
    u = plain_leaf(problem, "reaction", u, 0.0, 0.5)
    np.testing.assert_allclose(carry.u, u, rtol=2 * RTOL)
    np.testing.assert_array_equal(carry.cursors, [[1, 1], [1, 1]])
    other = plain_leaf(problem, "reaction", problem.u0, 0.0, 0.5)
    other = plain_leaf(problem, "advection", other, 0.0, 0.5)
    assert np.max(np.abs(other - u)) > 1e-3  # the order matters here


def test_an_empty_sequence_changes_nothing():
    problem = small_problem()
    carry = run(problem, SequenceNode(id="root", children=()))
    np.testing.assert_array_equal(carry.u, problem.u0)


@forms
def test_a_strang_node_is_symmetric_in_its_children(form):
    """Three children, so that the order of the second half shows."""
    problem = small_problem()
    shear = {
        "x": Formula("x", [0], lambda u, p, t: (u[1] * t)[None]),
        "y": Formula("y", [1], lambda u, p, t: -u[:1]),
    }
    problem = with_operators(problem, *shear.values())
    node = StrangNode(
        id="root",
        children=(
            MapNode(id="swap", operator="swap"),
            leaf("x", "x", alg="ForwardEuler"),
            leaf("y", "y", alg="ForwardEuler"),
        ),
    )
    halves = one_step_each("ForwardEuler", (1.0, 1.5), (1.5, 2.0))
    whole = one_step_each("ForwardEuler", (1.0, 2.0))
    carry = run(problem, node, [halves, whole], 1.0, 2.0, compile_size=form)
    x, y = problem.u0
    x, y = y, x
    x = x + 0.5 * y * 1.0
    y = y - 1.0 * x
    x = x + 0.5 * y * 1.5
    x, y = y, x
    np.testing.assert_allclose(carry.u, [x, y], rtol=4 * RTOL)
    # The map adds the length of each of its intervals to parameter 0.
    np.testing.assert_allclose(carry.p[0], problem.p[0] + 0.5 + 0.5, rtol=RTOL)
    np.testing.assert_array_equal(carry.cursors, [[2, 2], [1, 1]])


def rotation():
    """x' = y and y' = -x, one operator each.

    One forward Euler step solves each alone exactly, so what is left is the splitting.
    """
    problem = with_operators(
        small_problem(),
        Formula("x", [0], lambda u, p, t: u[1:2]),
        Formula("y", [1], lambda u, p, t: -u[0:1]),
    )
    return problem, (leaf("x", "x", alg="ForwardEuler"), leaf("y", "y", alg="ForwardEuler"))


@forms
def test_strang_splitting_is_of_second_order_and_reversible(form):
    problem, children = rotation()
    strang = StrangNode(id="root", children=children)
    context = context_of(problem, strang, form)
    advance = compiled(context)

    def step(carry, t0, t1):
        middle = t0 + (t1 - t0) / 2
        tables = [
            one_step_each("ForwardEuler", (t0, middle), (middle, t1)),
            one_step_each("ForwardEuler", (t0, t1)),
        ]
        carry = carry._replace(cursors=jnp.zeros_like(carry.cursors))
        interval = make_interval(jnp.float64(t0), jnp.float64(t1))
        return advance(carry, inputs_of(tables), interval)

    def error(n):
        carry = initial_carry(context, problem.u0, problem.p, 0.0)
        for i in range(n):
            carry = step(carry, i / n, (i + 1) / n)
        (x, y), c, s = problem.u0, np.cos(1.0), np.sin(1.0)
        return np.max(np.abs(carry.u - np.array([c * x + s * y, c * y - s * x])))

    # The next term of the error is two orders smaller, so 0.02 is ample at these sizes.
    assert np.log2(error(8) / error(16)) == pytest.approx(2.0, abs=0.02)

    # The same step backwards undoes a symmetric composition of exact parts.
    start = initial_carry(context, problem.u0, problem.p, 0.0)
    back = step(step(start, 0.0, 0.5), 0.5, 0.0)
    np.testing.assert_allclose(back.u, problem.u0, rtol=6 * RTOL)


def test_a_map_assigns_all_targets_at_once():
    problem = small_problem()
    carry = run(problem, MapNode(id="swap", operator="swap"), t0=0.25, t1=1.0)
    np.testing.assert_array_equal(carry.u, problem.u0[::-1])
    np.testing.assert_allclose(carry.p, [problem.p[0] + 0.75, problem.p[1]], rtol=RTOL)
    assert carry.status.code == ReturnCode.Success


class Report:
    """A map that writes what it is given into the two states."""

    name = "report"
    writes = np.array([0, 1])
    param_writes = np.array([], dtype=int)

    def __init__(self, value, failed=False):
        self.value = value
        self.failed = failed

    def apply(self, u, p, t, dt, forcing):
        fault = failing(jnp.bool_(True)) if self.failed else no_document_fault()
        return MapEvaluation(
            jnp.stack(self.value(u, p, t, dt)), jnp.zeros(0), jnp.zeros(0, jnp.uint8), fault
        )


def test_a_map_is_evaluated_at_the_start_with_its_parameters_bound():
    problem = with_operators(small_problem(), maps=[Report(lambda u, p, t, dt: [t, p[0] + p[1]])])
    node = MapNode(id="root", operator="report", bind_dt={"p0": "node", "p1": "macro"})
    context = context_of(problem, node)
    interval = make_interval(jnp.float64(1.0), jnp.float64(1.5), jnp.float64(4.0))
    carry = initial_carry(context, problem.u0, problem.p, 1.0)
    carry = compiled(context)(carry, inputs_of(), interval)
    np.testing.assert_array_equal(carry.u, [1.0, 4.5])
    np.testing.assert_array_equal(carry.p, problem.p)  # bound inside the node only


def test_a_map_whose_check_fails_assigns_nothing():
    report = Report(lambda u, p, t, dt: [t, dt], failed=True)
    problem = with_operators(small_problem(), maps=[report])
    carry = run(problem, MapNode(id="root", operator="report"), t0=0.25)
    np.testing.assert_array_equal(carry.u, problem.u0)
    status = carry.status
    assert (status.code, status.document, status.check) == (ReturnCode.Failure, 1, 4)
    assert (status.node, status.node_t) == (0, 0.25)


@pytest.mark.parametrize("kind", [SequenceNode, StrangNode])
@forms
def test_a_fault_stops_the_work_after_it(kind, form):
    blow_up = Formula("blow_up", [0], lambda u, p, t: jnp.full(1, jnp.inf))
    worse = Formula("worse", [1], lambda u, p, t: jnp.full(1, jnp.nan))
    problem = with_operators(small_problem(), blow_up, worse)
    node = kind(
        id="root",
        children=(
            leaf("first", "blow_up", alg="ForwardEuler"),
            MapNode(id="swap", operator="swap"),
            leaf("last", "worse", alg="ForwardEuler"),
        ),
    )
    tables = [one_step_each("ForwardEuler", (0.0, 0.5), (0.5, 1.0))] * 2
    carry = run(problem, node, tables, compile_size=form)
    assert (carry.status.code, carry.status.node) == (ReturnCode.Unstable, 1)
    assert carry.status.node_t == 0.0
    assert carry.u[1] == problem.u0[1]  # neither swapped nor advanced
    np.testing.assert_array_equal(carry.p, problem.p)


@forms
def test_a_strang_node_inside_a_sequence(form):
    problem = cell_problem(4)
    split = StrangNode(id="split", children=(leaf("a", "advection"), leaf("r", "reaction")))
    node = SequenceNode(id="root", children=(leaf("before", "reaction"), split))
    whole = one_step_each("SSPRK33", (0.0, 0.5))
    halves = one_step_each("SSPRK33", (0.0, 0.25), (0.25, 0.5))
    carry = run(problem, node, [whole, halves, whole], 0.0, 0.5, compile_size=form)
    u = plain_leaf(problem, "reaction", problem.u0, 0.0, 0.5)
    u = plain_leaf(problem, "advection", u, 0.0, 0.25)
    u = plain_leaf(problem, "reaction", u, 0.0, 0.5)
    u = plain_leaf(problem, "advection", u, 0.25, 0.5)
    np.testing.assert_allclose(carry.u, u, rtol=4 * RTOL)


def test_a_child_reads_the_increment_of_an_earlier_one():
    """The map in between changes both states, which the increment must not include."""
    steady = Formula("steady", [0, 1], lambda u, p, t: jnp.array([2.0, -4.0]))
    reader = Formula("reader", [0, 1], lambda u, p, t: jnp.stack([p[0], p[1]]))
    problem = with_operators(small_problem(), steady, reader)
    binding = IncrementBinding(source="source", states={"p0": "y", "p1": "x"})
    node = SequenceNode(
        id="root",
        children=(
            leaf("source", "steady", alg="ForwardEuler"),
            MapNode(id="swap", operator="swap"),
            leaf("reader", "reader", alg="ForwardEuler", uses_increment=(binding,)),
        ),
    )
    tables = [one_step_each("ForwardEuler", (0.0, 0.5))] * 2
    carry = run(problem, node, tables, 0.0, 0.5)
    x, y = problem.u0 + 0.5 * np.array([2.0, -4.0])
    # The increments are 1 for x and -2 for y, and the reader steps over 0.5.
    np.testing.assert_allclose(carry.u, [y - 2.0 * 0.5, x + 1.0 * 0.5], rtol=3 * RTOL)
    np.testing.assert_allclose(carry.p[0], problem.p[0] + 0.5, rtol=RTOL)


def test_an_increment_of_an_array_is_refused():
    binding = IncrementBinding(source="a", states={"p0": "a"})
    reader = leaf("r", "reaction", uses_increment=(binding,))
    node = SequenceNode(id="root", children=(leaf("a", "advection"), reader))
    with pytest.raises(UnsupportedError, match="uses_increment"):
        compiled(context_of(cell_problem(3), node))


def test_compile_size_decides_how_often_a_strang_node_traces_a_child(monkeypatch):
    def traces(compile_size):
        counted = Formula("counted", [0, 1], lambda u, p, t: -u)
        problem = with_operators(small_problem(), counted)
        node = StrangNode(
            id="root",
            children=(leaf("c", "counted", alg="ForwardEuler"), leaf("q", "quadratic")),
        )
        tables = [
            one_step_each("ForwardEuler", (0.0, 0.5), (0.5, 1.0)),
            one_step_each("SSPRK33", (0.0, 1.0)),
        ]
        run(problem, node, tables, compile_size=compile_size)
        return counted.traces

    assert traces("unrolled") == 2
    assert traces("loop") == 1
    # `auto` traces each operator once more, to count its operations.
    assert traces("auto") == 1 + 2
    monkeypatch.setattr(composite, "_LARGE_OPERATOR", 0)
    assert traces("auto") == 1 + 1


@pytest.mark.parametrize(
    ("node", "construct"),
    [
        (SubcycleNode(id="node", child=leaf("x", "quadratic"), n=2), "subcycle"),
        (EveryNode(id="node", child=leaf("x", "quadratic"), period=2.0), "every"),
        (
            SolveNode(
                id="node", operator="z", unknowns=(), method=NonlinearMethod(iteration=Newton())
            ),
            "solve",
        ),
        (SplitExplicitNode(id="node", slow=(), fast=(), substeps=2), "split_explicit"),
    ],
)
def test_a_node_that_is_not_implemented_is_named(node, construct):
    root = SequenceNode(id="root", children=(node,))
    with pytest.raises(UnsupportedError, match=construct) as error:
        compiled(context_of(small_problem(), root))
    assert error.value.node == "node"


def multiplications(alg):
    """Return the number of multiplications in the compiled program of a `strang` step.

    Both operators make about 100 operations on differences of neighbours. The optimized
    program lists the body of every fusion, so work that the compiler repeats in several
    fusions is counted once for each.
    """

    def polynomial(u, p, t):
        value = jnp.roll(u, 1) - u
        for i in range(50):
            value = value * u + (0.5 + i)
        return value

    everything = np.arange(32)
    problem = with_operators(
        cell_problem(16),
        Formula("one", everything, polynomial),
        Formula("two", everything, polynomial),
    )
    node = StrangNode(id="root", children=(leaf("a", "one", alg=alg), leaf("b", "two", alg=alg)))
    context = context_of(problem, node)
    tables = [one_step_each(alg, (0.0, 0.5), (0.5, 1.0)), one_step_each(alg, (0.0, 1.0))]
    program = compiled(context).lower(
        initial_carry(context, problem.u0, problem.p, 0.0),
        inputs_of(tables),
        make_interval(jnp.float64(0.0), jnp.float64(1.0)),
    )
    return len(re.findall(r" multiply\(", program.compile().as_text()))


def test_work_grows_in_proportion_to_the_stages():
    """An operator's result is computed once, however many later stages read it.

    The bound leaves 20 % for the stage sums, whose terms do grow with the square of the
    number of stages. Without the protection of `numerics.call_operator` this test fails
    for every method listed, by the most for SSPRK104: the compiler then evaluates early
    stages again inside later ones.
    """
    one_stage = multiplications("ForwardEuler")
    assert one_stage >= 3 * 50  # three invocations of an operator with 50 of them
    for alg in ("SSPRK33", "RK4", "SSPRK104"):
        assert multiplications(alg) <= 1.2 * tableau(alg).stages * one_stage, alg
