"""A `subcycle` node with a fixed number of substeps, against plain Python.

The states of a compiled run differ from the plain ones by the rounding of each step, so
they are compared at a relative tolerance of 1e-13 per step taken. The times of substeps
are the host's on both sides, and are compared without a tolerance.
"""

from itertools import pairwise

import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator import run
from earthsci_integrator.clock import build_clock
from earthsci_integrator.host.tape import LeafRecord, MapRecord, SubcycleRecord
from earthsci_integrator.operators.interface import MapEvaluation, no_document_fault
from earthsci_integrator.program.context import build_context
from earthsci_integrator.schedule import (
    Control,
    MapNode,
    SequenceNode,
    StrangNode,
    SubcycleNode,
)
from exact_operators import cell_problem, small_problem
from hand_built import Formula, leaf, with_operators
from plain_run import plain_run, plain_walk, spec_of

RTOL = 1e-13


def subcycled(child, n, node_id="part"):
    return SubcycleNode(id=node_id, child=child, n=n)


FINE = leaf("fine", "advection", alg="SSPRK43", dt="step")
SCHEDULES = {
    "root": subcycled(FINE, 3),
    "in a sequence": SequenceNode(
        id="root",
        children=(subcycled(FINE, 4), leaf("coarse", "reaction", alg="RK4", dt=0.04)),
    ),
    "around a sequence and in a strang node": StrangNode(
        id="root",
        children=(
            leaf("half", "advection"),
            subcycled(
                SequenceNode(
                    id="both",
                    children=(FINE, leaf("other", "reaction", bind_dt={"p1": "node"})),
                ),
                3,
            ),
        ),
    ),
    "in the halves of a strang node and in another": StrangNode(
        id="root",
        children=(
            subcycled(subcycled(FINE, 2, "inner"), 3, "outer"),
            leaf("whole", "reaction", alg="BS3"),
        ),
    ),
    "once": subcycled(FINE, 1),
}


@pytest.mark.parametrize("compile_size", ["unrolled", "loop"])
@pytest.mark.parametrize("name", SCHEDULES)
def test_against_a_plain_integration(name, compile_size):
    problem, node = cell_problem(5), SCHEDULES[name]
    spec = spec_of(problem, node, (0.0, 0.75), 0.1, [0.3, 0.75], compile_size=compile_size)
    result = run(spec)
    states, steps = plain_run(problem, node, [*(0.1 * np.arange(8)), 0.75])
    np.testing.assert_allclose(result.states[1:], states[[3, 8]], rtol=steps[-1] * RTOL)
    assert result.accepted == steps[-1]
    assert result.compilations == 1


def test_the_times_of_substeps_are_the_specifications():
    """Substep i starts at `t0 + i * (dt / n)`, and the last ends at `t1` bit for bit."""
    n = 11
    root = SequenceNode(id="root", children=(subcycled(FINE, n),))
    spec = spec_of(cell_problem(2), root, (0.0, 1.0), 0.1)
    clock = build_clock(spec, build_context(spec))
    (table,) = clock.subcycles
    (fine,) = clock.leaves
    bounds = clock.macro.bounds.tolist()
    starts = [t0 + i * ((t1 - t0) / n) for t0, t1 in pairwise(bounds) for i in range(n)]
    ends = [
        t1 if i == n - 1 else t0 + (i + 1) * ((t1 - t0) / n)
        for t0, t1 in pairwise(bounds)
        for i in range(n)
    ]
    assert table.t.tolist() == fine.t0.tolist() == starts
    assert fine.t1.tolist() == ends
    # The size of the last one is what is left, which is not always dt / n.
    assert any(t0 + n * ((t1 - t0) / n) != t1 for t0, t1 in pairwise(bounds))


class Recorder:
    """A map that appends its interval to the state: a row of times, then a row of sizes."""

    name = "recorder"
    param_writes = np.zeros(0, int)

    def __init__(self, count):
        self.count = count
        self.writes = np.arange(2 * count + 1)

    def apply(self, u, p, t, dt, forcing):
        k = u[-1].astype(jnp.int32)
        value = u.at[k].set(t).at[self.count + k].set(dt).at[-1].add(1.0)
        return MapEvaluation(value, jnp.zeros(0), jnp.zeros(0, jnp.uint8), no_document_fault())


def test_a_child_is_given_the_intervals_of_the_specification():
    """The program reads the times from the host, so they are the plain ones exactly."""
    count = 3 * 2 * 11
    problem = small_problem()
    problem = type(problem)(
        name="recorded",
        layout=type(problem.layout).of({"x": (2 * count + 1,)}),
        u0=np.zeros(2 * count + 1),
        param_names=(),
        p=np.zeros(0),
        tspan=(0.0, 0.3),
        operators={},
        maps={"recorder": Recorder(count)},
    )
    node = subcycled(subcycled(MapNode(id="m", operator="recorder"), 2, "inner"), 11, "outer")
    result = run(spec_of(problem, node, (0.0, 0.3), 0.1, history=True))
    bounds = [0.0, 0.1, 0.2, 0.3]
    expected = [
        (t0, t1 - t0)
        for start, end in pairwise(bounds)
        for _, t0, t1 in plain_walk(node, start, end)
    ]
    recorded = result.final_state[:-1].reshape(2, count)
    np.testing.assert_array_equal(recorded.T, expected)
    maps = [r for r in result.tape.records if isinstance(r, MapRecord)]
    assert [(record.t, record.dt) for record in maps] == expected


def test_a_leaf_that_chooses_its_steps_in_each_substep():
    problem = cell_problem(3)
    adaptive = leaf(
        "fine", "reaction", alg="Tsit5", dt=None, control=Control(reltol=1e-9, abstol=1e-12)
    )
    result = run(spec_of(problem, subcycled(adaptive, 4), (0.0, 1.0), 0.5, history=True))
    tight = leaf("fine", "reaction", alg="RK4", dt=1 / 512)
    states, _ = plain_run(problem, tight, [0.0, 0.5, 1.0])
    # Both are far more accurate than 1e-8, whatever steps they take.
    np.testing.assert_allclose(result.final_state, states[-1], rtol=1e-8)
    leaves = [r for r in result.tape.records if isinstance(r, LeafRecord)]
    assert [(r.t, r.dt) for r in leaves] == [(i / 8, 1 / 8) for i in range(8)]


def test_the_tape_of_substeps():
    node = SequenceNode(
        id="root",
        children=(subcycled(leaf("fine", "quadratic", dt=0.125), 2), leaf("last", "quadratic")),
    )
    result = run(spec_of(small_problem(), node, (0.0, 1.0), 0.5, history=True))
    of_step = [record for record in result.tape.records if record.path.startswith("1/")]
    assert [record.path for record in of_step] == ["1/fine", "1/fine#1", "1/part", "1/last"]
    assert of_step[1].steps == ((0.75, 0.125), (0.875, 0.125))
    assert of_step[2] == SubcycleRecord(path="1/part", t=0.5, dt=0.5, n=2)


def test_a_fault_in_a_substep_discards_the_macro_step():
    blow_up = Formula("blow_up", [0, 1], lambda u, p, t: jnp.where(t >= 1.3, jnp.inf, -u))
    problem = with_operators(small_problem(), blow_up)
    node = subcycled(leaf("fails", "blow_up", alg="ForwardEuler"), 4)
    result = run(spec_of(problem, node, (0.0, 2.0), 0.5))
    assert (result.retcode, result.failure.node, result.failure.time) == (
        "Unstable",
        "fails",
        1.375,
    )
    assert (result.final_time, result.accepted) == (1.0, 8)
    before = run(spec_of(problem, node, (0.0, 1.0), 0.5))
    np.testing.assert_allclose(result.final_state, before.final_state, rtol=8 * RTOL)


def test_the_program_does_not_grow_with_the_substeps():
    counted = Formula("counted", [0, 1], lambda u, p, t: -u)

    def traces(n):
        counted.traces = 0
        problem = with_operators(small_problem(), counted)
        node = subcycled(leaf("fine", "counted", alg="ForwardEuler"), n)
        run(spec_of(problem, node, (0.0, 1.0), 0.5))
        return counted.traces

    assert traces(2) == traces(50)
