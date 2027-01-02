"""The host's times: macro steps, stops, step tables and right-hand-side counts.

Everything here is computed by NumPy with the formulas of the plain-Python oracle, one
operation at a time, so times are compared at 1e-15 relative: a few units in the last
place, which allows another grouping but no other formula.
"""

from dataclasses import replace
from itertools import pairwise

import jax
import numpy as np
import pytest

from earthsci_integrator.clock import (
    RecordedSolutions,
    build_clock,
    fixed_step_rhs_calls,
    limited_inputs,
    macro_steps,
    next_firing,
    segment_inputs,
    stop_times,
)
from earthsci_integrator.errors import ConfigError
from earthsci_integrator.program.context import build_context
from earthsci_integrator.schedule import (
    EveryNode,
    MacroStep,
    MapNode,
    MaximumLimit,
    Restart,
    SequenceNode,
    StrangNode,
    SubcycleNode,
)
from exact_operators import cell_problem, small_problem
from hand_built import leaf
from plain_run import plain_steps, plain_walk, spec_of

RTOL = 1e-15

NESTED = SequenceNode(
    id="root",
    children=(
        StrangNode(
            id="split",
            children=(
                leaf("half", "advection"),
                leaf("fine", "reaction", alg="BS3", dt=0.04, bind_dt={"p2": "leaf"}),
            ),
        ),
        SubcycleNode(id="equal", child=leaf("part", "reaction", alg="Heun", dt=0.02), n=3),
        leaf("whole", "advection", alg="RK4"),
    ),
)


def clock_of(spec):
    context = build_context(spec)
    return build_clock(spec, context), context


def root_leaf(dt, alg="Heun", **options):
    return leaf("root", "quadratic", alg=alg, dt=dt, **options)


# Macro steps and stops


def test_macro_boundaries_are_products():
    dt = 0.1
    macro = macro_steps(0.0, 100.0, dt, np.array([100.0]))
    assert macro.count == 1000
    k = np.arange(1000)
    np.testing.assert_allclose(macro.bounds[:-1], k * dt, rtol=RTOL)
    assert macro.bounds[-1] == 100.0
    assert set(macro.reasons) == {"step.dt"}
    # A running sum is measurably somewhere else by now, so the comparison can fail.
    assert abs(np.cumsum(np.full(1000, dt))[-2] - 999 * dt) > 1e-13


def test_a_division_does_not_decide_the_number_of_macro_steps():
    assert (0.3 - 0.0) / 0.1 < 3
    macro = macro_steps(0.0, 0.3, 0.1, np.array([0.3]))
    np.testing.assert_allclose(macro.bounds, [0.0, 0.1, 0.2, 0.3], rtol=RTOL)
    assert macro.reasons == ("step.dt",) * 3


def test_the_last_macro_step_is_shortened_to_the_end():
    macro = macro_steps(1.0, 2.0, 0.375, np.array([2.0]))
    np.testing.assert_allclose(macro.bounds, [1.0, 1.375, 1.75, 2.0], rtol=RTOL)
    assert macro.reasons == ("step.dt", "step.dt", "tstop")
    only = macro_steps(0.0, 1.0, 5.0, np.array([1.0]))
    assert (only.count, only.reasons) == (1, ("tstop",))


def test_a_boundary_takes_the_time_of_the_stop_that_falls_on_it():
    assert 3 * 0.1 != 0.3
    stops = np.array([0.3, 3 * 0.1, 1.0])
    macro = macro_steps(0.0, 1.0, 0.1, stops)
    assert macro.bounds[3] == 0.3  # the earlier of the two
    assert macro.count == 10


@pytest.mark.parametrize("dt", [0.0, -1.0, float("nan")])
def test_a_macro_step_must_be_positive(dt):
    with pytest.raises(ConfigError, match=r"step\.dt"):
        macro_steps(0.0, 1.0, dt, np.array([1.0]))


def test_stops_come_from_outputs_restarts_and_multiples():
    problem = small_problem()
    spec = spec_of(
        problem, root_leaf(0.1), (0.5, 2.0), 0.5, [1.0], step=MacroStep(dt=0.5, hit_multiples=0.75)
    )
    np.testing.assert_allclose(stop_times(spec), [0.75, 1.0, 1.5, 2.0], rtol=RTOL)
    restarted = replace(
        spec, config=replace(spec.config, restart=Restart(path="/r", times=(1.25,)))
    )
    np.testing.assert_allclose(stop_times(restarted), [0.75, 1.0, 1.25, 1.5, 2.0], rtol=RTOL)


def test_an_output_on_a_rounded_boundary_is_due_there():
    node = SequenceNode(id="root", children=(root_leaf("step"),))
    clock, _ = clock_of(spec_of(small_problem(), node, (0.0, 1.0), 0.1, [0.3, 0.7, 1.0]))
    np.testing.assert_array_equal(clock.output_steps, [3, 7, 10])
    assert not clock.output_inside.any()
    # The host passes the output's own time on, so nothing compares 0.3 with 3 * 0.1.
    assert clock.macro.bounds[3] == 0.3


def test_only_a_single_leaf_with_its_own_dt_lands_inside_a_macro_step():
    problem = small_problem()
    for node in (root_leaf("step"), SequenceNode(id="root", children=(root_leaf(0.1),))):
        with pytest.raises(ConfigError, match=r"0\.25"):
            clock_of(spec_of(problem, node, (0.0, 1.0), 0.5, [0.25, 1.0]))
    clock, _ = clock_of(spec_of(problem, root_leaf(0.1), (0.0, 1.0), 0.5, [0.25, 0.5, 1.0]))
    np.testing.assert_array_equal(clock.output_steps, [1, 1, 2])
    np.testing.assert_array_equal(clock.output_inside, [True, False, False])


# The steps of leaves


def assert_same_steps(clock, spec):
    """Compare every leaf of a clock with a walk in plain Python."""
    expected = {}
    bounds = clock.macro.bounds.tolist()
    for k, (t0, t1) in enumerate(pairwise(bounds)):
        for node, start, end in plain_walk(spec.config.schedule, t0, t1):
            rows, _ = plain_steps(node.dt, start, end)
            expected.setdefault(node.id, []).append((k, start, end, rows))
    assert {steps.node for steps in clock.leaves} == set(expected)
    for leaf_steps in clock.leaves:
        calls = expected[leaf_steps.node]
        np.testing.assert_array_equal(leaf_steps.macro, [k for k, *_ in calls])
        np.testing.assert_array_equal(leaf_steps.steps, [len(rows) for *_, rows in calls])
        rows = np.array([row for *_, call in calls for row in call])
        for actual, wanted in (
            (leaf_steps.t0, [start for _, start, _, _ in calls]),
            (leaf_steps.t1, [end for _, _, end, _ in calls]),
            (leaf_steps.t, rows[:, 0]),
        ):
            np.testing.assert_allclose(actual, wanted, rtol=RTOL)
        # A size is a difference of times, so it is as exact as the times are.
        np.testing.assert_allclose(leaf_steps.h, rows[:, 1], atol=RTOL * abs(bounds[-1]), rtol=0)


def test_nested_leaves_take_the_steps_of_a_plain_walk():
    spec = spec_of(cell_problem(4), NESTED, (0.0, 1.0), 0.3)
    clock, context = clock_of(spec)
    assert_same_steps(clock, spec)
    by_name = {steps.node: steps for steps in clock.leaves}
    np.testing.assert_array_equal(by_name["half"].occurrence, [0, 1] * 4)
    np.testing.assert_array_equal(by_name["part"].occurrence, [0, 1, 2] * 4)
    assert [steps.node for steps in clock.leaves] == list(context.table_numbers)
    for node, _, _ in plain_walk(NESTED, 0.0, 1.0):
        steps = by_name[node.id]
        assert steps.computed.all()


def test_steps_inside_an_invocation_are_added_up():
    # The accumulated time drifts past the landing tolerance, which costs one more step.
    problem = small_problem()
    clock, _ = clock_of(spec_of(problem, root_leaf(0.01), (0.0, 6.3), 6.3))
    (steps,) = clock.leaves
    assert steps.steps.tolist() == [631]
    assert 0 < steps.h[-1] < 1e-12


def test_a_root_leaf_lands_on_the_stops_inside_its_macro_step():
    outputs = [0.25, 0.7, 1.0, 1.5]
    spec = spec_of(small_problem(), root_leaf(0.2), (0.0, 1.5), 1.0, outputs)
    clock, _ = clock_of(spec)
    (steps,) = clock.leaves
    rows, ends = plain_steps(0.2, 0.0, 1.0, outputs)
    more, _ = plain_steps(0.2, 1.0, 1.5, outputs)
    np.testing.assert_allclose(steps.t, [t for t, _ in rows + more], rtol=RTOL)
    np.testing.assert_allclose(steps.h, [h for _, h in rows + more], atol=RTOL, rtol=0)
    expected = np.full(steps.t.size, -1)
    expected[ends.index(0.25)], expected[ends.index(0.7)] = 0, 1
    np.testing.assert_array_equal(steps.output, expected)


def test_a_stop_step_too_short_to_compute():
    # Just below a power of two in size, neighbouring numbers are closer than eps(|t|).
    close = np.nextafter(-1.0, 0.0)
    spec = spec_of(small_problem(), root_leaf(0.5), (-2.0, 0.0), 2.0, [-1.0, close, 0.0])
    clock, context = clock_of(spec)
    (steps,) = clock.leaves
    np.testing.assert_array_equal(steps.computed, [True, True, False, True, True])
    assert steps.h[2] == close + 1.0  # the tape keeps the size
    inputs = segment_inputs(clock, context, 0, 1, capacity=1)
    np.testing.assert_array_equal(inputs.tables[0].h[:5] == 0.0, ~steps.computed)
    np.testing.assert_array_equal(inputs.tables[0].sample[:5], [-1, 0, 1, -1, -1])
    # Heun's first stage is reused twice at most: not at the start, nor after the skip.
    assert fixed_step_rhs_calls(clock, context, 1) == 4 * 3 - 2


def test_a_step_that_does_not_advance_is_refused():
    with pytest.raises(ConfigError, match="advance"):
        clock_of(spec_of(small_problem(), root_leaf(1e-20), (1.0, 2.0), 1.0))


def test_the_stops_of_a_run_whose_macro_steps_limits_choose():
    limited = MacroStep(limits=(MaximumLimit(0.1),))
    child = leaf("only", "quadratic")
    node = EveryNode(id="slow", child=child, period=0.3, phase=0.1)
    outputs = [0.25, 0.7, 1.0]
    clock, _ = clock_of(spec_of(small_problem(), node, (0.1, 1.0), None, outputs, step=limited))
    # A firing at the start of the run is no stop.
    expected = [0.25, 0.1 + 0.3, 0.7, 0.1 + 3 * 0.3, 1.0]
    np.testing.assert_allclose(clock.stops, np.unique(expected), rtol=RTOL)
    inputs = limited_inputs(clock, 3, 0.25, 0.7, 2, capacity=3)
    np.testing.assert_array_equal(inputs.stops, [*clock.stops[1:4], np.inf])
    assert (inputs.until, inputs.macro_count, clock.leaves) == (0.7, 2, ())


def test_a_leaf_that_chooses_every_step_has_one_macro_step():
    alone = {"outputs": [0.3, 2.0], "step": MacroStep()}
    clock, context = clock_of(
        spec_of(small_problem(), root_leaf(None, alg="BS3"), (0.0, 2.0), None, **alone)
    )
    np.testing.assert_array_equal(clock.macro.bounds, [0.0, 2.0])
    assert clock.macro.reasons == ("tstop",)
    inputs = segment_inputs(clock, context, 0, 1, capacity=1)
    np.testing.assert_array_equal(inputs.stops, [0.3, 2.0, 2.0])
    np.testing.assert_array_equal(inputs.stop_sample, [0, -1, -1])
    with pytest.raises(ConfigError, match="single node"):
        clock_of(spec_of(small_problem(), root_leaf(0.25), (0.0, 2.0), None, **alone))


# Firing


def test_the_next_firing():
    t = np.array([-3.0, 0.0, 0.1, 0.5, 0.6, 1.0, 7.3])
    np.testing.assert_allclose(next_firing(0.5, 0.1, t), [0.1, 0.1, 0.1, 0.6, 0.6, 1.1, 7.6])


def test_firing_and_the_interval_since_the_last_firing():
    slow = EveryNode(id="slow", child=leaf("rare", "reaction", dt="accumulated"), period=0.5)
    node = SequenceNode(id="root", children=(leaf("often", "advection"), slow))
    clock, _ = clock_of(spec_of(cell_problem(3), node, (0.0, 1.4), 0.2))
    # Firing times 0, 0.5 and 1 are in the macro steps that start at 0, 0.4 and 1.
    rare = clock.leaves[1]
    np.testing.assert_array_equal(rare.macro, [0, 2, 5])
    np.testing.assert_allclose(rare.t0, [0.0, 0.2, 0.6], rtol=RTOL)
    np.testing.assert_allclose(rare.t1, [0.2, 0.6, 1.2], rtol=RTOL)
    np.testing.assert_allclose(rare.h, [0.2, 0.4, 0.6], rtol=1e-14)  # differences of times


def test_the_host_has_no_steps_below_a_node_that_can_fire_twice_in_a_macro_step():
    slow = EveryNode(id="slow", child=leaf("rare", "advection"), period=0.5)
    node = StrangNode(id="root", children=(slow, leaf("other", "reaction")))
    clock, context = clock_of(spec_of(cell_problem(3), node, (0.0, 1.0), 0.5))
    assert context.recorded_leaves == ("rare",)
    assert [steps.node for steps in clock.leaves] == ["other"]


# The inputs of a segment


@pytest.mark.parametrize("capacity", [1, 3, 4, 100])
def test_every_segment_has_inputs_of_the_same_shapes(capacity):
    node = SequenceNode(
        id="root",
        children=(
            NESTED,
            EveryNode(id="slow", child=leaf("rare", "reaction"), period=0.7),
        ),
    )
    clock, context = clock_of(spec_of(cell_problem(4), node, (0.0, 3.1), 0.3))
    total = clock.macro.count
    shapes = set()
    # Any macro step can be the first, because a call can end early at any of them.
    for first in range(total):
        for count in range(1, min(capacity, total - first) + 1):
            inputs = segment_inputs(clock, context, first, count, capacity=capacity)
            leaves, structure = jax.tree.flatten(inputs)
            shapes.add((structure, tuple((x.shape, x.dtype) for x in leaves)))
            check_segment(clock, inputs, first, count)
    assert len(shapes) == 1


def check_segment(clock, inputs, first, count):
    """Check that a segment's inputs hold its macro steps and lead no leaf past an end."""
    bounds = clock.macro.bounds
    assert inputs.macro_count == count
    np.testing.assert_array_equal(inputs.macro_t0[:count], bounds[first : first + count])
    np.testing.assert_array_equal(inputs.macro_t1[:count], bounds[first + 1 : first + count + 1])
    for leaf_steps, table in zip((*clock.leaves, *clock.subcycles), inputs.tables, strict=True):
        mine = (leaf_steps.macro >= first) & (leaf_steps.macro < first + count)
        calls, rows = int(mine.sum()), int(leaf_steps.steps[mine].sum())
        np.testing.assert_array_equal(table.steps[:calls], leaf_steps.steps[mine])
        assert not table.steps[calls:].any()
        in_segment = np.repeat(mine, leaf_steps.steps)
        np.testing.assert_array_equal(table.t[:rows], leaf_steps.t[in_segment])
        np.testing.assert_array_equal(table.h[:rows], leaf_steps.h[in_segment])
        # Both cursors, after the last invocation too, point at an entry of the table.
        assert calls < table.steps.size
        assert rows < table.t.size == table.h.size == table.sample.size


def test_samples_are_numbered_from_the_start_of_the_segment():
    outputs = [0.3, 0.6, 1.25, 1.75, 2.0]
    clock, context = clock_of(spec_of(small_problem(), root_leaf(0.25), (0.0, 2.0), 1.0, outputs))
    first, second = (
        segment_inputs(clock, context, k, 1, capacity=1).tables[0].sample for k in range(2)
    )
    np.testing.assert_array_equal(first[first >= 0], [0, 1])
    np.testing.assert_array_equal(second[second >= 0], [0, 1])
    both = segment_inputs(clock, context, 0, 2, capacity=2).tables[0].sample
    np.testing.assert_array_equal(both[both >= 0], [0, 1, 2, 3])


def test_the_stops_of_a_segment():
    clock, context = clock_of(
        spec_of(small_problem(), root_leaf(0.25), (0.0, 3.0), 1.0, [0.3, 0.6, 1.0, 3.0])
    )
    inputs = segment_inputs(clock, context, 0, 1, capacity=1)
    np.testing.assert_array_equal(inputs.stops[: inputs.stop_count], [0.3, 0.6, 1.0])
    # The state at 1.0 is that of a finished macro step, which needs no sample.
    np.testing.assert_array_equal(inputs.stop_sample[:3], [0, 1, -1])
    assert (np.asarray(inputs.stops[inputs.stop_count :]) >= 1.0).all()
    assert segment_inputs(clock, context, 1, 1, capacity=1).stop_count == 0
    assert inputs.initial_floor > 0  # the smallest number, which a program may flush


def test_a_segment_outside_the_run_is_refused():
    clock, context = clock_of(spec_of(small_problem(), root_leaf(0.25), (0.0, 3.0), 1.0))
    for first, count in ((0, 0), (0, 3), (2, 2), (-1, 1)):
        with pytest.raises(ValueError, match="macro steps"):
            segment_inputs(clock, context, first, count, capacity=2)


# Right-hand-side calls


@pytest.mark.parametrize(
    ("alg", "alone", "substeps"),
    [
        # Per invocation: one step alone, and four steps of a leaf with a dt of its own.
        ("SSPRK33", 3, 4 * 3),  # nothing to reuse
        ("SSPRK104", 10, 4 * 10),
        ("WRF_RK3", 3, 4 * 3),
        ("Tsit5", 7, 7 + 3 * 6),  # the last stage is the next step's first
        ("BS3", 4, 4 + 3 * 3),
        ("ForwardEuler", 1, 2 + 3 * 1),  # the end of the step is evaluated on top
        ("Heun", 2, 3 + 3 * 2),
        ("RK4", 4, 5 + 3 * 4),
    ],
)
def test_right_hand_side_calls_against_a_hand_count(alg, alone, substeps):
    problem = small_problem()

    def calls(dt, macro_count, **options):
        inner = leaf("only", "quadratic", alg=alg, dt=dt, **options)
        node = SequenceNode(id="root", children=(inner,))
        clock, context = clock_of(spec_of(problem, node, (0.0, 3.0), 1.0))
        return fixed_step_rhs_calls(clock, context, macro_count)

    assert calls("step", 3) == 3 * alone
    assert calls(0.25, 1) == substeps
    assert calls(0.25, 3) == 3 * substeps
    assert calls(0.25, 0) == 0


def test_a_first_stage_is_reused_only_at_the_same_bound_step_size():
    problem = small_problem()

    def calls(dt, **options):
        clock, context = clock_of(
            spec_of(problem, root_leaf(dt, alg="BS3", **options), (0.0, 1.0), 1.0)
        )
        return fixed_step_rhs_calls(clock, context, 1)

    # Steps of 0.375, 0.375 and 0.25: the last has another size.
    assert calls(0.375) == 4 + 3 + 3
    assert calls(0.375, bind_dt={"p0": "macro"}) == 4 + 3 + 3
    assert calls(0.375, bind_dt={"p0": "leaf"}) == 4 + 3 + 4


def test_a_root_leaf_of_one_step_evaluates_its_end():
    clock, context = clock_of(spec_of(small_problem(), root_leaf("step"), (0.0, 1.0), 0.5))
    assert fixed_step_rhs_calls(clock, context, 2) == 2 * 3


def test_maps_take_no_steps():
    node = SequenceNode(id="root", children=(MapNode(id="swap", operator="swap"),))
    clock, context = clock_of(spec_of(small_problem(), node, (0.0, 1.0), 0.5))
    assert clock.leaves == ()
    assert fixed_step_rhs_calls(clock, context, 2) == 0
    assert segment_inputs(clock, context, 0, 2, capacity=2).tables == ()


def test_segments_share_solution_sizes(monkeypatch):
    clock, context = clock_of(spec_of(small_problem(), root_leaf(0.1), (0.0, 1.0), 0.25))
    rows = np.arange(4.0)[:, None]
    node = RecordedSolutions(
        macro=np.array([0, 0, 1, 3]),
        z=rows,
        last_pass=rows,
        actions=np.empty((4, 0), np.int32),
        active=np.empty((4, 2, 1), np.uint8),
    )
    clock = replace(clock, solutions=(node,))
    calls = []
    original = RecordedSolutions.most_within

    def counted(self, capacity):
        calls.append(capacity)
        return original(self, capacity)

    monkeypatch.setattr(RecordedSolutions, "most_within", counted)
    for first in (0, 2):
        inputs = segment_inputs(clock, context, first, 2, capacity=2)
        assert inputs.solutions[0].z.shape == (3, 1)
    assert calls == [2]
