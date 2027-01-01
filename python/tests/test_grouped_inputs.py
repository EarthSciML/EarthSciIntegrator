"""What the nodes in a group read: data, observeds that are handed on, frozen operators.

Under limits that are the same for every cell, a group takes the substeps of all cells together.
So each run here is compared with the same one without `group`, which is another program: states to
1e-12 relative, for a few hundred operations each.
"""

import json

import numpy as np
import pytest

import test_plan_forcing as forcing
from earthsci_integrator import DataOptions, RunOptions, load_plan
from earthsci_integrator.host.tape import LeafRecord, SubcycleRecord
from grouped_cases import GLOBAL, finished, groups_of, held, loaded, op, over_cells, value
from planner import needs_compiler, needs_planner
from test_solve_intervals import handing

pytestmark = [needs_compiler, needs_planner]
HOUR = 3600.0


@pytest.mark.parametrize("ranges", ["the set", "numbers"])
def test_data_that_changes_within_the_run(tmp_path, ranges):
    """Each cell reads its own data, and every change of it ends a macro step. EarthSciAST has a
    program for one cell only where a rate is written over the index set."""
    pytest.importorskip("netCDF4")
    forcing.write_files(tmp_path)
    model = forcing.model()
    (equation,) = model["models"]["M"]["equations"]
    if ranges == "the set":
        equation["rhs"]["ranges"] = {"i": {"from": "x"}}
    (tmp_path / "model.esm").write_text(json.dumps(model))
    finals = []
    for group in (["x"], None):
        node = {
            "id": "groups",
            "subcycle": {"leaf": "all", "alg": "RK4", "dt": "step", "control": GLOBAL},
            "limits": [{"max": 700}],
            "resolution": "none",
            **({"group": group} if group else {}),
        }
        config = {
            "esm_integrator": "0.1.0",
            "model": str(tmp_path / "model.esm"),
            "operators": {"all": {"select": {"components": "M"}}},
            "schedule": node,
            "step": {"limits": [{"max": 2 * HOUR}], "hit": ["forcing_refresh", "output"]},
            "time": {"start": 22 * HOUR, "end": 27 * HOUR},
        }
        directory = tmp_path / str(group)
        directory.mkdir()
        plan = load_plan(
            forcing.plan_of(directory, config),
            data=DataOptions(model=tmp_path / "model.esm"),
            options=RunOptions(history=True),
        )
        result = finished(plan)
        finals.append(result.states[-1])
        counts = [r.n for r in result.tape.records if isinstance(r, SubcycleRecord)]
        assert counts == [6 * (forcing.CELLS if group else 1)] * 5
    np.testing.assert_allclose(finals[0], finals[1], rtol=1e-12)


def test_observeds_that_a_sequence_hands_on(tmp_path):
    """The limit of a group and a map read them at its cell."""
    options = RunOptions(history=True)
    runs = []
    for passes in (True, False):
        directory = handing(tmp_path / str(passes), passes=passes, group=["cell"])
        plan = load_plan(directory, options=options)
        assert bool(plan.spec.problem.handed) == passes
        runs.append((plan, finished(plan)))
    (plan, handed), (_, evaluated) = runs
    assert groups_of(handed) == groups_of(evaluated)
    (counts,) = groups_of(handed)
    assert len(set(counts)) > 1
    np.testing.assert_allclose(handed.final_state, evaluated.final_state, rtol=1e-12)
    z, w = (value(plan, handed.final_state, name) for name in ("Box.z", "Box.w"))
    np.testing.assert_allclose(w, z + 0.01, rtol=1e-12)


def two_operators(node_of_leaves, group):
    """x' = -c x + t c, in which the two terms are operators of their own."""
    c = op("index", "c", "i")
    decay = op("*", op("-", c), op("index", "x", "i"))
    model, config = held(op("+", decay, op("*", "t", c)), {}, [0.3, 1.0, 4.0], {})
    (equation,) = model["models"]["Box"]["equations"]
    other = {"lhs": op("D", "y"), "rhs": over_cells(op("*", "t", c))}
    other["lhs"]["wrt"] = "t"
    equation["rhs"] = over_cells(op("-", op("index", "y", "i"), op("*", c, at_x())))
    model["models"]["Box"]["equations"].append(other)
    variables = model["models"]["Box"]["variables"]
    variables["y"] = {"type": "unknown", "shape": ["cell"], "default": 0.5}
    config["operators"] = {
        "first": {"select": {"variables": "Box.x"}},
        "second": {"select": {"variables": "Box.y"}},
    }
    node = config["schedule"]["sequence"][0]
    node["subcycle"] = node_of_leaves
    if not group:
        del node["group"]
    return model, config


def at_x():
    return op("index", "x", "i")


FIRST = {"leaf": "first", "alg": "ROS2", "dt": "step", "linsolve": "dense_lu", "control": GLOBAL}
SECOND = {"leaf": "second", "alg": "RK4", "dt": "step", "control": GLOBAL}


@pytest.mark.parametrize(
    "child",
    [
        {"strang": [SECOND, FIRST]},
        {"sequence": [{"subcycle": SECOND, "n": 3}, FIRST]},
        {"sequence": [{**SECOND, "alg": "ForwardEuler", "frozen": ["first"]}]},
    ],
    ids=["strang", "fixed substeps", "frozen operator"],
)
def test_the_nodes_in_a_group(tmp_path, child):
    finals = []
    for group in (True, False):
        plan = loaded(tmp_path / str(group), two_operators(child, group))
        result = finished(plan)
        finals.append(result.final_state)
        records = [r for r in result.tape.records if isinstance(r, LeafRecord)]
        assert len(records) % (3 if group else 1) == 0
    np.testing.assert_allclose(finals[0], finals[1], rtol=1e-12)
