"""What a run with grouped subcycles records, writes and refuses."""

from dataclasses import replace

import numpy as np
import pytest

import grouped_cases as cases
from earthsci_integrator import (
    Capacities,
    UnsupportedError,
    gradient,
    load_plan,
    replay,
    run,
)
from earthsci_integrator.host.tape import LeafRecord
from grouped_cases import finished, groups_of, loaded
from planner import needs_compiler, needs_planner
from run_files import needs_writer, read_stream, resumed_from_each_file, sink, streamed

pytestmark = [needs_compiler, needs_planner]
N = 6
RATES = (0.3 * 10 ** (5 * np.arange(N) / (N - 1))).tolist()


@needs_writer
@pytest.mark.parametrize("case", ["adaptive leaf", "warm solve", "located regimes"])
def test_a_resumed_run_is_the_rest_of_the_uninterrupted_one(tmp_path, case):
    """Each group goes on with the step control of its leaf and the unknowns of its solve."""
    if case == "adaptive leaf":
        model, config = cases.stiff_pairs(RATES)
        config["step"]["dt"] = 2
        times = [2.0, 6.0]
    elif case == "warm solve":
        model, config = cases.salts(4, cases.relaxed())
        config["step"]["dt"] = 0.05
        times = [0.05, 0.15]
    else:
        model, config = cases.switched("locate")
        times = [1.0]
    plan = loaded(tmp_path / "plan", (model, config), rounding="reproducible")
    whole, _ = resumed_from_each_file(plan.spec, tmp_path / "restarts", times)
    assert groups_of(whole)


@needs_writer
def test_a_stream_of_a_grouped_run(tmp_path):
    """With less than the whole history, a run writes the same states."""
    model, config = cases.stiff_pairs(RATES)
    plan = loaded(tmp_path / "plan", (model, config))
    times = (4.0, 8.0)
    spec = replace(plan.spec, output_times=np.array(times))
    stream = sink(spec.problem, tmp_path / "out.zarr", times)
    kept = finished(streamed(spec, stream))
    found, states = read_stream(spec.problem, stream)
    np.testing.assert_array_equal(found, (0.0, *times))
    np.testing.assert_array_equal(states, kept.states)


def test_a_run_without_history(tmp_path):
    """It is another program, which keeps no records: spec/device.md §15, 1e-9 relative here."""
    case = cases.stiff_pairs(RATES)
    kept = finished(loaded(tmp_path / "kept", case))
    bare = finished(loaded(tmp_path / "bare", case, history=False))
    assert bare.tape is None and bare.accepted_states is None
    assert (bare.accepted, bare.rejected) == (kept.accepted, kept.rejected)
    np.testing.assert_allclose(bare.final_state, kept.final_state, rtol=1e-9)


def test_the_states_after_accepted_steps(tmp_path):
    """After a step of a group, its own elements are new and the others as the subcycle found
    them."""
    plan = loaded(tmp_path, cases.stiff_pairs(RATES), accepted_states=True)
    result = finished(plan)
    layout = plan.spec.problem.layout
    places = np.array([layout.positions(name) for name in ("Box.u", "Box.v")])
    records = iter([r for r in result.tape.records if isinstance(r, LeafRecord)])
    row = 0
    for interval, counts in enumerate(groups_of(result)):
        before, after = (result.checkpoints[interval + k].u for k in (0, 1))
        for group, count in enumerate(counts):
            steps = sum(len(next(records).steps) for _ in range(count))
            own, others = places[:, group], np.delete(places, group, axis=1)
            states = result.accepted_states[row : row + steps]
            assert np.all(states[:, others] == before[others])
            np.testing.assert_array_equal(states[-1][own], after[own])
            row += steps
    assert row == result.accepted == result.accepted_states.shape[0]


def test_small_buffers_change_nothing(tmp_path):
    """A call whose records do not fit is taken again with larger buffers."""
    case = cases.boxes("tolerance")
    usual = finished(loaded(tmp_path / "usual", case))
    small = Capacities(accepted_steps=600, macro_steps=1)
    again = finished(loaded(tmp_path / "small", case, capacities=small))
    assert groups_of(again) == groups_of(usual)
    assert [r.path for r in again.tape.records] == [r.path for r in usual.tape.records]
    np.testing.assert_allclose(again.final_state, usual.final_state, rtol=1e-9)


# Failures. The counts of a run that fails do not matter, and its state is the last whole one.


@pytest.mark.parametrize("lanes", [1, 2, 8])
def test_the_first_group_that_fails(tmp_path, lanes):
    """The second and the fourth have a limit below zero, and the fourth is the quicker."""
    case = cases.more_boxes([1.0, -40.0, 1.0, -4.0], [0.25, 2.0, 0.25, 2.0])
    plan = loaded(tmp_path, case, capacities=Capacities(lanes=lanes))
    result = run(plan)
    assert result.retcode == "DtLessThanMin"
    assert (result.failure.node, result.failure.unit) == ("groups", 1)
    assert result.final_time == 0.0
    np.testing.assert_array_equal(result.final_state, plan.spec.problem.u0)


def test_a_leaf_of_a_group_that_fails(tmp_path):
    """u' = -1 from 2 and from 1/2, which ends below zero where it may not."""
    model, config = cases.held(-1.0, {}, [1.0, 1.0], {"limits": [{"max": 1}]})
    model["models"]["Box"]["variables"]["x"]["default"] = [2.0, 0.5]
    leaf = {"id": "fixed", "leaf": "relax", "alg": "ForwardEuler", "dt": "step"}
    leaf |= {"domain": {"nonnegative": "all"}}
    cases.node_of(config)["subcycle"] = {"sequence": [leaf]}
    result = run(loaded(tmp_path, (model, config)))
    assert result.retcode == "DomainViolation"
    assert (result.failure.node, result.failure.unit) == ("fixed", 1)


def test_too_many_steps_in_a_stiff_group(tmp_path):
    control = {"controller": "KPP", "dt0": 0.6, "reltol": 1e-3, "abstol": 1e-6, "maxiters": 9}
    case = cases.stiff_pairs(RATES, "KPP_Rodas3", 4, **control)
    failures = []
    for lanes in (1, 4):
        plan = loaded(tmp_path / str(lanes), case, capacities=Capacities(lanes=lanes))
        failures.append(run(plan).failure)
    assert failures[0].code == "MaxIters" and failures[0].unit > 0
    assert (failures[1].code, failures[1].unit) == (failures[0].code, failures[0].unit)


# What is refused


def test_a_replay_is_refused(tmp_path):
    """No runtime differentiates grouped subcycles (spec/run-config.md §4.8), and a replay serves
    nothing else."""
    plan = loaded(tmp_path, cases.stiff_pairs(RATES[:2]))
    result = finished(plan)
    with pytest.raises(UnsupportedError, match="unsupported_subcycle_adjoint"):
        replay(plan, result.tape)


def test_a_gradient_is_refused(tmp_path):
    """The planner makes no plan with one, and a plan without one cannot be given one."""
    case = cases.boxes()
    wanted = {"functional": {"sum": "Box.x", "over": "final"}, "wrt": ["u0"]}
    with pytest.raises(AssertionError, match="unsupported_subcycle_adjoint"):
        loaded(tmp_path / "planned", (case[0], {**case[1], "adjoint": wanted}))
    loaded(tmp_path / "plain", case)
    with pytest.raises(UnsupportedError, match="unsupported_subcycle_adjoint"):
        gradient(load_plan(tmp_path / "plain/plan", adjoint=wanted))
