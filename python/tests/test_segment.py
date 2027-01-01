"""The segment program: its loop over macro steps and the rollback of one of them.

The programs here add binary fractions, whose sums are exact, so states are compared
without a tolerance.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator.clock import build_clock, segment_inputs
from earthsci_integrator.program.carry import initial_carry
from earthsci_integrator.program.context import build_context
from earthsci_integrator.program.nodes import build_node
from earthsci_integrator.program.records import STEPS
from earthsci_integrator.program.segment import (
    begin_segment,
    build_segment,
    commit,
    compile_segment,
    end_macro,
    macro_interval,
)
from earthsci_integrator.program.status import ReturnCode
from earthsci_integrator.schedule import SequenceNode
from exact_operators import small_problem
from hand_built import leaf
from plain_run import spec_of
from stub_node import StubNode


def setup(macro_steps=8, steps=0, node=None):
    """Return the context, clock and first carry of a run with macro steps of 0.5."""
    problem = small_problem()
    node = node or SequenceNode(id="root", children=())
    spec = spec_of(problem, node, (0.0, 0.5 * macro_steps), 0.5)
    context = build_context(spec)
    clock = build_clock(spec, context)
    carry = initial_carry(context, problem.u0, problem.p, 0.0, steps=steps)
    # No two arrays of a carry whose memory is reused may be the same one.
    return context, clock, jax.tree.map(lambda x: jnp.array(x, copy=True), carry)


def call(root, *, first=0, count=8, steps=0, macro_steps=8):
    """Run one segment with a stub in place of the schedule."""
    context, clock, carry = setup(macro_steps, steps)
    inputs = segment_inputs(clock, context, first, count, capacity=macro_steps)
    return compile_segment(build_segment(root), carry, inputs)(carry, inputs)


def attempt(steps=4, **changes):
    """Return a carry with two records, and what a macro step made of it."""
    context, clock, carry = setup(steps=steps)
    inputs = segment_inputs(clock, context, 0, 8, capacity=8)
    first = macro_interval(inputs, carry.clock.done_in_segment)
    old, _ = StubNode(records=lambda k: 0 * k + 2)(carry, None, first, inputs)
    old = end_macro(old, first)
    interval = macro_interval(inputs, old.clock.done_in_segment)
    new, _ = StubNode(**changes)(old, None, interval, inputs)
    return old, end_macro(new, interval)


def assert_same(actual, expected):
    jax.tree.map(np.testing.assert_array_equal, actual, expected)


def test_a_macro_step_that_succeeds_is_kept():
    old, new = attempt(records=lambda k: 0 * k + 2)
    assert_same(commit(old, new), new)
    assert new.records.fill[STEPS] == 4
    assert (new.clock.macro_index, new.clock.t, new.clock.done_in_segment) == (2, 1.0, 2)


@pytest.mark.parametrize(("fault", "full"), [(True, False), (False, True), (True, True)])
def test_a_macro_step_that_fails_did_not_happen(fault, full):
    asked = 5 if full else 1
    old, new = attempt(records=lambda k: 0 * k + asked, fault_at=1 if fault else None)
    kept = commit(old, new)
    unchanged = old._replace(status=kept.status, records=kept.records)
    assert_same(kept, unchanged)
    assert_same(kept.status, new.status)
    assert (kept.status.code != ReturnCode.Success) == fault
    assert bool(kept.records.full) == full
    # The records of the macro step before are still there, and its own are not counted.
    assert_same(kept.records.fill, old.records.fill)
    np.testing.assert_array_equal(kept.records.steps.h[:2], old.records.steps.h[:2])
    assert kept.records.needed[STEPS] == 2 + asked


def test_a_call_starts_its_counts_at_zero():
    _, new = attempt(records=lambda k: 0 * k + 5)
    fresh = begin_segment(new._replace(cursors=new.cursors + 3))
    assert fresh.clock.done_in_segment == 0
    assert not fresh.cursors.any()
    assert not (fresh.records.fill.any() or fresh.records.needed.any() or fresh.records.full)
    # What the run has done so far stays.
    assert (fresh.clock.macro_index, fresh.clock.t) == (new.clock.macro_index, new.clock.t)
    assert_same(fresh.u, new.u)


def test_the_loop_ends_after_the_macro_steps_it_was_asked_for():
    u0 = small_problem().u0
    for count in (1, 5, 8):
        carry = call(StubNode(), count=count)
        assert carry.clock.done_in_segment == carry.clock.macro_index == count
        assert carry.clock.t == 0.5 * count
        np.testing.assert_array_equal(carry.u, u0 + 0.5 * count)
        assert carry.status.code == ReturnCode.Success
        assert not carry.records.full


def test_the_loop_ends_at_a_fault():
    carry = call(StubNode(fault_at=3))
    assert carry.status.code == ReturnCode.SolveFailure
    assert (carry.status.macro_index, carry.status.macro_t) == (3, 1.5)
    assert carry.clock.done_in_segment == 3
    np.testing.assert_array_equal(carry.u, small_problem().u0 + 1.5)


def test_the_loop_ends_when_a_record_does_not_fit():
    carry = call(StubNode(records=lambda k: k), steps=7)
    # Macro steps 0 to 3 make 0 + 1 + 2 + 3 records, and the next one asks for 4 more.
    assert carry.records.full
    assert carry.status.code == ReturnCode.Success
    assert carry.clock.done_in_segment == 4
    assert (carry.records.fill[STEPS], carry.records.needed[STEPS]) == (6, 10)
    np.testing.assert_array_equal(carry.records.steps.t[:6], [1, 2, 2, 3, 3, 3])
    np.testing.assert_array_equal(carry.u, small_problem().u0 + 2.0)


def test_a_fault_comes_before_a_full_buffer():
    carry = call(StubNode(records=lambda k: k, fault_at=4), steps=7)
    assert carry.status.code == ReturnCode.SolveFailure
    assert carry.records.full
    assert carry.clock.done_in_segment == 4


def test_program_size_does_not_grow_with_the_macro_steps():
    def lines(macro_steps):
        root = SequenceNode(id="root", children=(leaf("only", "quadratic", dt=0.125),))
        context, clock, carry = setup(macro_steps, node=root)
        inputs = segment_inputs(clock, context, 0, macro_steps, capacity=macro_steps)
        segment = build_segment(build_node(root, context))
        return jax.jit(segment).lower(carry, inputs).as_text().count("\n")

    assert lines(2) == lines(300)


def test_an_uncompiled_segment_gives_the_same_result():
    context, clock, carry = setup(4, steps=2)
    inputs = jax.device_put(segment_inputs(clock, context, 0, 4, capacity=4))
    segment = build_segment(StubNode(records=lambda k: k))
    # Copied, because it can share arrays with the carry, which the next call uses up.
    uncompiled = jax.tree.map(
        np.array, compile_segment(segment, carry, inputs, disable_jit=True)(carry, inputs)
    )
    compiled = compile_segment(segment, carry, inputs)(carry, inputs)
    assert compiled.clock.done_in_segment == 2
    assert_same(uncompiled, compiled)


def test_a_compiled_segment_reuses_the_memory_of_its_carry():
    context, clock, carry = setup()
    inputs = segment_inputs(clock, context, 0, 8, capacity=8)
    program = compile_segment(build_segment(StubNode()), carry, inputs, device=jax.devices()[0])
    result = program(carry, inputs)
    assert carry.u.is_deleted()
    assert result.u.devices() == {jax.devices()[0]}
