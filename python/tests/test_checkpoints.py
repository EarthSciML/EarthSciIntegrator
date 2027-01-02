"""Checkpoints: a run continued from any of them is the run.

The continued run is the same program on the same device, so everything is compared bit for
bit: states, later checkpoints and the tape. One that takes its steps from the tape is another
program, whose states are compared at the tolerance of spec/device.md §15.
"""

from dataclasses import replace

import numpy as np
import pytest

from agree import assert_agree
from earthsci_integrator import ConfigError, Spans, UnsupportedError, run
from earthsci_integrator.host.checkpoints import kept_boundaries
from earthsci_integrator.problem import Capacities
from earthsci_integrator.schedule import Adjoint, CheckpointOptions, Functional
from exact_operators import cell_problem
from hand_built import leaf
from plain_run import spec_of
from recorded_runs import RUNS, assert_same_checkpoints, recorded_spec


def with_cadence(spec, **options):
    """Return a run with the checkpoints of an adjoint run of its final state."""
    functional = Functional(
        reduction="sum", variable=spec.problem.layout.variables[0].name, over="final"
    )
    adjoint = Adjoint(functional=functional, wrt=("u0",), checkpoint=CheckpointOptions(**options))
    return replace(spec, config=replace(spec.config, adjoint=adjoint))


def assert_is_part_of(part, whole, start, count):
    """Compare a span of `count` macro steps from checkpoint `start` with the whole run."""
    assert part.succeeded
    assert_same_checkpoints(part.checkpoints, whole.checkpoints[start : start + count + 1])
    first = whole.checkpoints[start].macro_index
    macro = [int(record.path.split("/")[0]) for record in whole.tape.records]
    records = zip(whole.tape.records, macro, strict=True)
    if len(whole.checkpoints) == 2:  # one macro step of the program is many on the tape
        assert part.tape == whole.tape
    else:
        own = tuple(record for record, k in records if first <= k < first + count)
        assert part.tape.records == own


@pytest.mark.parametrize("replayed", [False, True], ids=["chosen", "replayed"])
@pytest.mark.parametrize("name", RUNS)
def test_every_span_is_the_run_again(name, replayed):
    spec = recorded_spec(name)
    whole = run(spec)
    assert whole.succeeded
    spans = Spans(spec, whole.tape if replayed else None)
    same = assert_agree if replayed else np.testing.assert_array_equal
    count = len(whole.checkpoints) - 1
    assert count == whole.checkpoints[-1].macro_index
    expected = whole.checkpoints
    for start in range(count):
        part = spans.run(expected[start], 1)
        same(part.checkpoints[-1].u, expected[start + 1].u)
        assert part.checkpoints[-1].t == expected[start + 1].t
        if not replayed:
            assert_is_part_of(part, whole, start, 1)
    # To the end, from the middle.
    middle = count // 2
    rest = spans.run(expected[middle])
    same(rest.states[-1], whole.states[-1])
    if not replayed:
        assert_is_part_of(rest, whole, middle, count - middle)


def test_a_checkpoint_holds_the_held_tendencies():
    """A `split_explicit` node goes on with the tendency it held when the checkpoint was made."""
    spec = recorded_spec("split_explicit, linearized")
    whole = run(spec)
    held = [checkpoint.held[0] for checkpoint in whole.checkpoints]
    assert np.isnan(held[0]).all()
    # It is evaluated in the first macro step and in those that contain 0.05, 0.35 and 0.65.
    changes = [k for k in range(10) if not np.array_equal(held[k], held[k + 1], equal_nan=True)]
    assert changes == [0, 3, 6, 9]
    start, spans = whole.checkpoints[2], Spans(spec)
    np.testing.assert_array_equal(spans.run(start, 1).checkpoints[-1].u, whole.checkpoints[3].u)
    lost = replace(start, held=(np.full_like(start.held[0], np.nan),))
    assert not np.array_equal(spans.run(lost, 1).checkpoints[-1].u, whole.checkpoints[3].u)


def test_the_spans_of_a_run_share_one_program():
    spec = recorded_spec("strang, subcycle and map")
    whole = run(spec)
    spans = Spans(spec)
    counts = [spans.run(checkpoint, 1).compilations for checkpoint in whole.checkpoints[:3]]
    assert counts == [1, 0, 0]


@pytest.mark.parametrize("name", ["strang, subcycle and map", "TRBDF2, chosen"])
def test_a_full_buffer_of_checkpoints_ends_the_call_and_not_the_run(name):
    whole = run(recorded_spec(name))
    for checkpoints in (1, 3):
        small = recorded_spec(name, capacities=Capacities(checkpoints=checkpoints))
        result = run(small)
        assert result.succeeded and result.compilations == 1
        # A program with other buffers may round differently, though the steps are the same.
        np.testing.assert_allclose(result.states, whole.states, rtol=1e-12)
        assert [c.t for c in result.checkpoints] == [c.t for c in whole.checkpoints]
        assert len(result.tape.records) == len(whole.tape.records)
        # The last of them is as good a start as any.
        rest = Spans(small).run(result.checkpoints[-2])
        np.testing.assert_array_equal(rest.states[-1], result.states[-1])


def test_the_cadence_of_an_adjoint_run():
    spec = with_cadence(recorded_spec("explicit, fixed"), every=4)
    result = run(spec)
    assert [c.macro_index for c in result.checkpoints] == [0, 4, 8, 10]
    everything = run(recorded_spec("explicit, fixed"))
    for checkpoint in result.checkpoints:
        same = everything.checkpoints[checkpoint.macro_index]
        np.testing.assert_allclose(checkpoint.u, same.u, rtol=1e-13)
    span = Spans(spec).run(result.checkpoints[1], 4)
    np.testing.assert_array_equal(span.checkpoints[-1].u, result.checkpoints[2].u)
    # Without a history a run keeps its start and its end.
    alone = run(replace(spec, options=replace(spec.options, history=False)))
    assert [c.macro_index for c in alone.checkpoints] == [0, 10]
    assert kept_boundaries(spec.config, True, 9).nonzero()[0].tolist() == [0, 4, 8, 9]


def test_a_schedule_of_checkpoints_that_is_not_supported():
    spec = with_cadence(recorded_spec("explicit, fixed"), schedule="revolve")
    with pytest.raises(UnsupportedError, match="revolve"):
        run(spec)


def test_a_checkpoint_of_another_run_is_refused():
    whole = run(recorded_spec("clips"))
    with pytest.raises(ConfigError, match="checkpoint"):
        Spans(recorded_spec("explicit, chosen")).run(whole.checkpoints[1])


def test_the_history_of_many_steps_takes_few_calls():
    """The checkpoints of 10,000 macro steps come back in the calls their size allows."""
    problem = cell_problem(5)
    node = leaf("only", "advection")
    spec = spec_of(problem, node, (0.0, 1.0), 1e-4, history=True)
    whole = run(spec)
    assert (whole.accepted, len(whole.checkpoints)) == (10_000, 10_001)
    assert whole.compilations == 1
    rest = Spans(spec).run(whole.checkpoints[9_000])
    np.testing.assert_array_equal(rest.states[-1], whole.states[-1])


def test_short_spans_visit_their_own_macro_steps_only(monkeypatch):
    from earthsci_integrator import clock

    spec = recorded_spec("strang, subcycle and map")
    whole = run(spec)
    spans = Spans(spec, whole.tape)
    monkeypatch.setattr(clock, "schedule_visits", lambda *_: pytest.fail("rebuilt visits"))
    for i in (1, 2):
        part = spans.run(whole.checkpoints[i], 1)
        assert part.tape.records == tuple(
            r for r in whole.tape.records if r.path.split("/")[0] == str(i)
        )


def test_draining_slices_before_transfer():
    from earthsci_integrator.host.checkpoints import drain_rows

    class Buffer:
        shape = (8, 2)
        dtype = np.float64

        def __getitem__(self, rows):
            assert rows == slice(None, 2)
            return np.ones((2, 2))

        def __array__(self, *args, **kwargs):
            pytest.fail("transferred the entire buffer")

    assert drain_rows(Buffer(), 0).shape == (0, 2)
    np.testing.assert_array_equal(drain_rows(Buffer(), 2), np.ones((2, 2)))
