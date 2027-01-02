"""Runs that keep no history (spec/device.md §9): no records, and nothing that records would cost.

Such a run is another program than one with a history, so their states are compared at the
tolerance of spec/device.md §15, and their counts exactly.
"""

from dataclasses import replace

import jax
import numpy as np
import pytest

from earthsci_integrator import run
from earthsci_integrator.conformance.agreement import RTOL, scaled_difference
from earthsci_integrator.host import driver
from earthsci_integrator.problem import Capacities
from earthsci_integrator.program.records import SAMPLES
from exact_operators import cell_problem
from hand_built import leaf
from plain_run import spec_of
from recorded_runs import TIGHT, recorded_spec, sequence
from test_chosen_intervals_calls import SPEC as CHOSEN

MANY = spec_of(
    cell_problem(5),
    sequence(leaf("only", "advection", "reaction", alg="Tsit5", dt=None, control=TIGHT)),
    (0.0, 1.0),
    1.0,
    history=True,
)
"""One macro step of many accepted steps."""

RUNS = {
    "many steps in a macro step": MANY,
    "chosen macro steps and substeps": CHOSEN,
    **{
        name: recorded_spec(name)
        for name in (
            "a solve",
            "unknowns, chosen",
            "strang, subcycle and map",
            "clips",
            "alone",
            "alone, clips",
        )
    },
}
ONE = Capacities(accepted_steps=1, intervals=1, recoveries=1, checkpoints=1)


@pytest.fixture
def calls(monkeypatch):
    """Collect what each call returned of its records, and the rows copied to the host."""
    compile_segment, drain_rows = driver.compile_segment, driver.drain_rows
    seen = {"records": [], "copied": 0}

    def watched(*args, **options):
        program = compile_segment(*args, **options)

        def call(*args):
            carry = program(*args)
            seen["records"].append(jax.device_get(carry.records))
            return carry

        return call

    def counting(buffer, count):
        seen["copied"] += int(count)
        return drain_rows(buffer, count)

    monkeypatch.setattr(driver, "compile_segment", watched)
    monkeypatch.setattr(driver, "drain_rows", counting)
    return seen


def without_history(spec, **capacities):
    options = replace(spec.options, history=False, capacities=replace(ONE, **capacities))
    return replace(spec, options=options)


@pytest.mark.parametrize("name", RUNS)
def test_a_run_without_history_records_nothing(name, calls):
    whole = run(RUNS[name])
    assert whole.succeeded, whole.failure
    assert calls["copied"] > 0
    calls.update(records=[], copied=0)

    spec = without_history(RUNS[name])
    result = run(spec)
    assert result.compilations == 1
    assert calls["copied"] == 0
    # A leaf that is the whole schedule reaches every output in one macro step.
    stops = 1 if name.startswith("alone") else spec.output_times.size
    assert len(calls["records"]) == stops
    for records in calls["records"]:
        # The states at outputs inside a macro step are no records of the tape.
        buffers = records._replace(samples=(), fill=(), needed=(), full=())
        assert sum(x.size for x in jax.tree.leaves(buffers)) == 0
        assert np.delete(records.needed, SAMPLES).sum() == 0
        assert not records.full

    assert result.tape is None and result.recoveries == ()
    names = "accepted", "rejected", "rhs_calls", "jacobians", "factorizations", "solves"
    for count in names:
        assert getattr(result, count) == getattr(whole, count), count
    assert (result.retcode, result.times.tolist()) == (whole.retcode, whole.times.tolist())
    assert scaled_difference(result.states, whole.states, RTOL)[0]

    start, end = result.checkpoints
    np.testing.assert_array_equal(start.u, spec.problem.u0)
    np.testing.assert_array_equal(end.u, result.final_state)
    for made, expected in ((start, whole.checkpoints[0]), (end, whole.checkpoints[-1])):
        assert (made.macro_index, made.t) == (expected.macro_index, expected.t)
        assert scaled_difference(made.u[None], expected.u[None], RTOL)[0]
        assert len(made.leaves) == len(expected.leaves)


def test_the_case_has_many_steps():
    assert run(MANY).accepted > 10


def test_only_stops_end_the_calls_of_chosen_macro_steps(calls):
    """No data comes from the host for them, so not even a capacity of one macro step does."""
    result = run(without_history(CHOSEN, macro_steps=1))
    assert result.succeeded and result.compilations == 1
    assert result.checkpoints[-1].macro_index > CHOSEN.output_times.size
    assert len(calls["records"]) == CHOSEN.output_times.size
