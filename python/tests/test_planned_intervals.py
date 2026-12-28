"""Step limits, `every` nodes and substeps of a tolerance in planned runs of the toy models."""

import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest

from earthsci_integrator import RunOptions, load_plan, replay, run
from earthsci_integrator.host.tape import LeafRecord, MacroRecord, MapRecord, SubcycleRecord
from planner import PLANNER, needs_compiler, needs_planner

pytestmark = needs_compiler
CONFORMANCE = Path(__file__).parents[2] / "tests/conformance"
FIXTURES = CONFORMANCE / "plans/fixtures"


def loaded(directory):
    return load_plan(directory, options=RunOptions(history=True))


def finished(plan):
    """Return the result of a plan's run, which its tape repeats."""
    result = run(plan)
    assert result.succeeded, result.failure
    again = replay(plan, result.tape)
    assert again.tape == result.tape
    # Another program, which rounds the same operations in its own way.
    np.testing.assert_allclose(again.final_state, result.final_state, rtol=1e-13)
    return result


def records_of(result, kind):
    return [record for record in result.tape.records if isinstance(record, kind)]


def planned(tmp_path, config, model):
    """Plan a run configuration that this test made."""
    (tmp_path / "model.esm").write_text(json.dumps(model))
    path = tmp_path / "case.run.json"
    path.write_text(json.dumps({**config, "model": "model.esm"}))
    subprocess.run([PLANNER, path, tmp_path / "plan"], check=True, capture_output=True)
    return loaded(tmp_path / "plan")


# A source and a decay map, whose observed limit is 0.5 / (1 + u). Each step is a few
# operations, so states and times agree to 1e-13 relative.

NAME = "Box.dtcap"


def limited(u, t, stop, resolution=None, most=math.inf):
    """Return the end of the step from `t` and the limit that gave it, `None` for the stop."""
    limit, source = min((0.5 / (1.0 + u), NAME), (most, "max"))
    if resolution is not None:
        limit = max(resolution, resolution * math.floor(limit / resolution))
    if limit <= stop - t:
        end = t + limit
        return (stop if abs(end - stop) < 1e-12 else end), source
    return stop, None


def test_macro_steps_that_an_observed_limits():
    result = finished(loaded(FIXTURES / "toy_source_decay_map/limits.golden"))
    u, t, steps = 0.0, 0.0, []
    while t != 4.0:
        end, source = limited(u, t, 4.0, 0.01, 0.3)
        u = (u + (end - t)) * math.exp(-0.5 * (end - t))
        steps.append((source or "tstop", t, end - t))
        t = end
    made = records_of(result, MacroRecord)
    assert [record.reason for record in made] == [reason for reason, _, _ in steps]
    assert {"max", NAME} <= {record.reason for record in made}
    times = [(record.t, record.dt) for record in made]
    np.testing.assert_allclose(times, [step[1:] for step in steps], rtol=1e-13, atol=4e-13)
    np.testing.assert_allclose(result.final_state, [u], rtol=1e-13)


@pytest.mark.parametrize(
    ("case", "resolution"),
    [("subcycle", None), ("subcycle_own_resolution", 0.05), ("subcycle_no_resolution", None)],
)
def test_substeps_that_an_observed_limits(case, resolution):
    result = finished(loaded(FIXTURES / f"toy_source_decay_map/{case}.golden"))
    u, counts = 0.0, []
    for k in range(4):
        t, n = float(k), 0
        while t != k + 1.0:
            end, _ = limited(u, t, k + 1.0, resolution)
            u, t, n = u + (end - t), end, n + 1
        counts.append(n)
        u *= math.exp(-0.5)
    assert [record.n for record in records_of(result, SubcycleRecord)] == counts
    np.testing.assert_allclose(result.final_state, [u], rtol=1e-13)


# Other plans, made here


@needs_planner
def test_maps_below_every_nodes_are_evaluated_where_the_node_fires(tmp_path):
    """Whole numbers of seconds, so every value is exact."""
    path = CONFORMANCE / "run-configs/valid/every-map-clock.run.json"
    subprocess.run([PLANNER, path, tmp_path / "plan"], check=True, capture_output=True)
    plan = loaded(tmp_path / "plan")
    result = finished(plan)
    layout = plan.spec.problem.layout
    # The last firing is for the time 77, in the step from 72 to 84. The one before ended at 60.
    expected = {
        "Box.clock_time": 72.0,
        "Box.duration": 24.0,
        "Box.state_sample": 72.0,
        "Box.step_time": 84.0,
        "Box.subcycle_time": 78.0,
        "Box.wrapped_time": 72.0,
    }
    final = {name: result.final_state[layout.positions(name)[0]] for name in expected}
    assert final == expected
    leading = [
        (record.t, record.dt, record.eval_time)
        for record in records_of(result, MapRecord)
        if record.path.startswith("6/capture_substep_time")
    ]
    assert leading == [(60, 6, 72), (66, 6, 72), (72, 6, None), (78, 6, None)]


@needs_planner
@pytest.mark.parametrize("cell", [0, 1])
@pytest.mark.parametrize("case", ["hold", "nohold"])
def test_the_trials_of_one_cell_are_those_of_its_group(case, cell, tmp_path):
    """The committed results are of a run that gives each of two cells its own substeps. A model
    of one of the cells takes the same without a group.

    Sizes come from an error estimate, the difference of nearly equal numbers, and the second
    cell's state decays by 19 orders of magnitude: 1e-7 relative for both, or the committed
    run's absolute tolerance of a state, 1e-8, times that.
    """
    fixture = FIXTURES / "toy_regime_switch"
    config = json.loads((fixture / f"{case}.run.json").read_text())
    expected = json.loads((fixture / f"{case}.runtime.json").read_text())
    model = json.loads((fixture / config["model"]).read_text())
    model["index_sets"]["cell"]["size"] = 1
    for name in ("x", "k"):
        variable = model["models"]["Box"]["variables"][name]
        variable["default"] = [variable["default"][cell]]
    del config["schedule"]["sequence"][0]["group"]
    plan = planned(tmp_path, config, model)
    result = finished(plan)

    counts = [record["groups"][cell] for record in expected["subcycles"]]
    assert [record.n for record in records_of(result, SubcycleRecord)] == counts
    layout, final = plan.spec.problem.layout, expected["outputs"][-1]["u"]
    for name, values in final.items():
        made = result.final_state[layout.positions(name)[0]]
        np.testing.assert_allclose(made, values[cell], rtol=1e-7, atol=1e-15)
    # The records of the first cell come before those of the second.
    steps = [step for record in expected["leaves"] for step in record["steps"]]
    each = [record["groups"] for record in expected["subcycles"]]
    before = [sum(map(sum, each[:k])) + sum(each[k][:cell]) for k in range(len(each))]
    own = [steps[a + i] for a, n in zip(before, counts, strict=True) for i in range(n)]
    made = [step for record in records_of(result, LeafRecord) for step in record.steps]
    np.testing.assert_allclose(made, own, rtol=1e-7)
