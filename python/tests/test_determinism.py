"""The same compiled program run twice on the same inputs gives the same bits.

This is the one place where bits are compared. Programs compiled for other shapes, or from
another form of the schedule, agree to rounding only and are compared elsewhere.
"""

import jax
import jax.numpy as jnp
import numpy as np

from earthsci_integrator.clock import build_clock, segment_inputs
from earthsci_integrator.program.carry import initial_carry
from earthsci_integrator.program.context import build_context
from earthsci_integrator.program.nodes import build_node
from earthsci_integrator.program.records import SAMPLES
from earthsci_integrator.program.segment import build_segment, compile_segment
from earthsci_integrator.schedule import SequenceNode, StrangNode
from exact_operators import cell_problem
from hand_built import leaf
from plain_run import spec_of
from stub_node import StubNode

SPLIT = SequenceNode(
    id="root",
    children=(
        StrangNode(
            id="split",
            children=(leaf("half", "advection"), leaf("fine", "reaction", alg="Tsit5", dt=0.03)),
        ),
        leaf("both", "advection", "reaction", alg="SSPRK104"),
    ),
)
LANDING = leaf("root", "advection", "reaction", alg="BS3", dt=0.03)


def bits(tree):
    """Return the bytes of every array, so that NaN and the sign of zero count too."""
    return [np.asarray(x).tobytes() for x in jax.tree.leaves(tree)]


def twice(node, outputs, root=None, **sizes):
    """Run ten macro steps twice with one program, and return both carries."""
    problem = cell_problem(1000)
    spec = spec_of(problem, node, (0.0, 1.0), 0.1, outputs)
    context = build_context(spec)
    clock = build_clock(spec, context)
    inputs = jax.device_put(segment_inputs(clock, context, 0, 10, capacity=10))

    def start():
        carry = initial_carry(context, problem.u0, problem.p, 0.0, **sizes)
        return jax.tree.map(lambda x: jnp.array(x, copy=True), carry)

    program = compile_segment(build_segment(root or build_node(node, context)), start(), inputs)
    first, second = program(start(), inputs), program(start(), inputs)
    assert first.clock.done_in_segment == 10
    return first, second


def test_states_of_a_split_schedule():
    first, second = twice(SPLIT, [1.0])
    assert bits(first) == bits(second)


def test_samples_inside_macro_steps():
    first, second = twice(LANDING, [0.25, 0.55, 1.0], samples=2)
    assert first.records.fill[SAMPLES] == 2
    assert bits(first) == bits(second)


def test_step_records():
    first, second = twice(
        SequenceNode(id="root", children=()), [1.0], StubNode(records=lambda k: k), steps=60
    )
    assert first.records.needed.max() == 45
    assert bits(first) == bits(second)
