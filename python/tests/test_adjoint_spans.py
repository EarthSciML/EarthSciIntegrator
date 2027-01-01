"""The spans of the reverse sweep: their number changes neither the gradient nor the programs."""

from dataclasses import replace

import jax
import numpy as np
import pytest

import implicit_gradients
from earthsci_integrator import gradient, run
from earthsci_integrator.adjoint import prepare, sweep
from earthsci_integrator.adjoint.sweep import Span, plan_spans
from earthsci_integrator.host.replay import clock_of_run
from earthsci_integrator.problem import Capacities
from plain_adjoint import differs
from test_adjoint_composites import SCHEDULES, run_of
from test_adjoint_explicit import one_leaf


def bound(steps):
    """Return the most two gradients may differ by, relative to the largest element.

    The spans change the grouping of no sum. Only the compiled programs differ, in the shapes
    of their buffers, so there is at most a rounding error for each of the `steps`.
    """
    return steps * np.finfo(float).eps


def with_capacities(spec, every=1, **capacities):
    checkpoint = replace(spec.config.adjoint.checkpoint, every=every)
    config = replace(spec.config, adjoint=replace(spec.config.adjoint, checkpoint=checkpoint))
    options = replace(spec.options, capacities=Capacities(**capacities))
    return replace(spec, config=config, options=options)


def swept(spec):
    """Return the cotangents of a gradient, and the sweep that made them."""
    spec, reverse, *_ = prepare(spec)
    forward = run(spec)
    made, _ = reverse.run(clock_of_run(spec, forward.tape), forward.checkpoints)
    return made, reverse


CAPACITIES = [
    {"macro_steps": 1},
    {"macro_steps": 3},
    {"every": 3},
    {"every": 3, "macro_steps": 2},
    {"every": 100},
    {"every": 100, "macro_steps": 3},
]

RUNS = {
    "everything": lambda: run_of(SCHEDULES["everything"], "saveat"),
    "one leaf": lambda: one_leaf("SSPRK43", "saveat"),
    "one leaf, chosen steps": lambda: one_leaf("Tsit5", "time", dt=None, step=None),
    "Rosenbrock": lambda: implicit_gradients.one_leaf("stiff", "Rodas4", "time", chosen=True),
    "SDIRK": lambda: implicit_gradients.one_leaf("stiff", "TRBDF2", "time", chosen=True),
}


@pytest.mark.parametrize("capacities", CAPACITIES, ids=str)
@pytest.mark.parametrize("case", RUNS)
def test_the_gradient_does_not_depend_on_the_spans(case, capacities):
    spec = RUNS[case]()
    expected = gradient(spec)
    made, reverse = swept(with_capacities(spec, **capacities))
    assert differs(made.u, expected.u0) <= bound(expected.run.accepted)
    assert differs(made.p, expected.p) <= bound(expected.run.accepted)
    if "macro_steps" in capacities:
        assert len(reverse.spans) > 1
        assert max(last - first for first, last in reverse.spans) <= capacities["macro_steps"]


def rows_per_macro_step(spec):
    """Return the accepted steps of all leaves in each macro step."""
    clock = clock_of_run(spec, run(replace(spec, options=replace(spec.options, history=True))).tape)
    return sum(np.bincount(leaf.macro, leaf.steps, clock.macro.count) for leaf in clock.leaves)


@pytest.mark.parametrize("off", [-1, 0, 1])
def test_a_run_on_the_edge_of_the_capacity(off):
    """A buffer one row too small for two macro steps holds one, and no step is lost."""
    spec = run_of(SCHEDULES["sequence"])
    rows = rows_per_macro_step(spec).astype(int)
    assert rows.min() == rows.max()
    two = 2 * rows[0]
    expected = gradient(spec)
    made, reverse = swept(with_capacities(spec, accepted_steps=int(two + off)))
    longest = 1 if off < 0 else 2
    assert {last - first for first, last in reverse.spans} == {longest}
    assert differs(made.u, expected.u0) <= bound(expected.run.accepted)
    assert differs(made.p, expected.p) <= bound(expected.run.accepted)


def test_a_macro_step_larger_than_the_capacity():
    """The buffers always hold one macro step."""
    spec = run_of(SCHEDULES["sequence, chosen steps"])
    expected = gradient(spec)
    made, reverse = swept(with_capacities(spec, every=4, accepted_steps=1000))
    whole = made, len(reverse.spans)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sweep, "_MOST_BYTES", 1)
        made, reverse = swept(with_capacities(spec, every=4))
    assert len(reverse.spans) == expected.run.checkpoints[-1].macro_index > whole[1]
    for result in (whole[0], made):
        assert differs(result.u, expected.u0) <= bound(expected.run.accepted)


@pytest.mark.parametrize("case", ["everything", "Rosenbrock", "SDIRK"])
def test_programs_do_not_depend_on_the_number_of_spans(case):
    """Every operator is traced as often, and two programs are compiled, whatever the run."""
    counts, lengths = set(), set()
    for macro_steps in (8, 2, 1):
        spec = with_capacities(RUNS[case](), macro_steps=macro_steps)
        traced = 0

        def counting(function):
            def call(*arguments):
                nonlocal traced
                traced += 1
                return function(*arguments)

            return call

        spec, reverse, *_ = prepare(spec)
        forward = run(spec)
        for operator in spec.problem.operators.values():
            for name in ("rhs", "jac", "vjp_u", "vjp_p", "hess_u"):
                setattr(operator, name, counting(getattr(operator, name)))
        reverse.run(clock_of_run(spec, forward.tape), forward.checkpoints)
        lengths.add(len(reverse.spans))
        counts.add((traced, reverse.compilations))
    assert len(lengths) == 3
    assert len(counts) == 1
    assert counts.pop()[1] == 2


def test_the_memory_of_a_span_is_bounded(monkeypatch):
    """What a span keeps grows with the run until it reaches the limit, and then no more."""
    limit = 10_000
    monkeypatch.setattr(sweep, "_MOST_BYTES", limit)
    sizes = []
    for dt in (0.05, 0.01, 0.002):
        _, reverse = swept(one_leaf("Tsit5", "final", dt="step", outputs=(1.0,), step=dt))
        sizes.append(sum(x.nbytes for x in jax.tree.leaves(reverse.records.kept)))
        assert sizes[-1] <= limit
    assert sizes[0] < sizes[1] == sizes[2]


def test_spans_end_at_checkpoints_where_they_can():
    kept = np.array([0, 4, 8, 20, 23])
    assert plan_spans(kept, 23, 5) == [
        Span(*ends) for ends in ((0, 4), (4, 8), (8, 13), (13, 18), (18, 23))
    ]
    assert plan_spans(kept, 23, 100) == [Span(0, 23)]
    assert plan_spans(np.array([0]), 3, 2) == [Span(0, 2), Span(2, 3)]


def test_many_spans_share_table_sizes():
    spec, reverse, *_ = prepare(
        with_capacities(one_leaf("Heun", "saveat", dt=1 / 32), macro_steps=1)
    )
    forward = run(spec)
    times = clock_of_run(spec, forward.tape)
    before = sweep.table_sizes.cache_info().misses
    reverse.run(times, forward.checkpoints)
    assert len(reverse.spans) >= 32
    assert sweep.table_sizes.cache_info().misses - before == 1


def test_long_gap_bounds_live_checkpoints(monkeypatch):
    from weakref import WeakSet

    spec = one_leaf("Heun", "final", dt=1 / 64, outputs=(1.0,), step=1.0)
    spec, reverse, *_ = prepare(with_capacities(spec, every=100, macro_steps=1))
    forward = run(spec)
    reverse.begin(clock_of_run(spec, forward.tape), forward.checkpoints)
    live = WeakSet()
    peak = 0
    original = sweep.Checkpoints.__getitem__

    def tracked(self, index):
        nonlocal peak
        checkpoint = original(self, index)
        live.add(checkpoint)
        peak = max(peak, len(live))
        return checkpoint

    monkeypatch.setattr(sweep.Checkpoints, "__getitem__", tracked)
    assert [item.span.first for item in reverse.backwards()] == list(reversed(range(64)))
    assert peak <= 10
