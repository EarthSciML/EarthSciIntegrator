"""Plans whose solves keep their Jacobian over a subcycle (spec/toy-problems.md §1.22).

The solve's residual is linear, with a coefficient that drifts slowly. The numbers of Jacobians are
those that the tests of the other implementations have for the same schedules.
"""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from earthsci_integrator import RunOptions, load_plan, replay, run
from planner import PLANNER, needs_compiler, needs_planner

TOY = Path(__file__).parents[2] / "tests/conformance/toys/kept_chord.esm"

pytestmark = [needs_compiler, needs_planner]


def finished(directory, chord, *, maxiter=20, **substeps):
    """Plan and run one macro step up to t = 4, before the coefficient jumps."""
    solve = {
        "solve": "alg",
        "unknowns": ["Box.z"],
        "method": {
            "newton": {"chord": chord},
            "converged": {"residual": 1e-12},
            "maxiter": maxiter,
            "step_scope": "block",
            "linsolve": {"block_lu": {}},
        },
    }
    dynamics = {
        "leaf": "dyn",
        "alg": "ROS2",
        "dt": "step",
        "linsolve": "dense_lu",
        "control": {"dt_scope": "global"},
    }
    slow = {"variables": ["Box.x", "Box.s"], "locality": "pointwise"}
    config = {
        "esm_integrator": "0.1.0",
        "model": "model.esm",
        "operators": {"dyn": {"select": slow}, "alg": {"select": {"variables": ["Box.z"]}}},
        "time": {"start": 0, "end": 4},
        "step": {"dt": 4},
        "schedule": {
            "sequence": [{"id": "parts", "subcycle": {"sequence": [dynamics, solve]}, **substeps}]
        },
    }
    directory.mkdir()
    (directory / "model.esm").write_text(TOY.read_text())
    (directory / "case.run.json").write_text(json.dumps(config))
    command = [PLANNER, directory / "case.run.json", directory / "plan"]
    subprocess.run(command, check=True, capture_output=True)
    plan = load_plan(directory / "plan", options=RunOptions(history=True))
    result = run(plan)
    assert result.succeeded, result.failure
    assert replay(plan, result.tape).tape == result.tape
    return result


@pytest.mark.parametrize(
    ("substeps", "solves"),
    [({"limits": [{"max": 0.5}], "resolution": "none"}, 8), ({"n": 20}, 20)],
    ids=["limits", "n"],
)
def test_one_jacobian_lasts_for_the_invocation(substeps, solves, tmp_path):
    own = finished(tmp_path / "own", True, **substeps)
    kept = finished(tmp_path / "kept", "subcycle", **substeps)
    assert (own.solves.jacobians, kept.solves.jacobians) == (solves, 1)
    # Each solve ends within 1e-12 of its root, and the substeps add those errors up.
    np.testing.assert_allclose(kept.final_state, own.final_state, rtol=0, atol=1e-10)
    # One iteration solves a linear equation with its own Jacobian and not with a kept one, so
    # every solve but the first is made again.
    again = finished(tmp_path / "again", "subcycle", maxiter=1, **substeps)
    assert again.solves.jacobians == solves
    assert again.solves.attempts == 2 * solves - 1
    assert again.recoveries == ()
    np.testing.assert_allclose(again.final_state, own.final_state, rtol=0, atol=1e-10)


def test_a_trial_starts_both_its_sides_with_the_same_matrices(tmp_path):
    """The first trial forms one for its whole step and one for each half, as nothing is kept at
    its start. Those that follow start with what the second half left."""
    tolerance = {"reltol": 1e-2, "abstol": 1e-2}
    own = finished(tmp_path / "own", True, tolerance=tolerance)
    kept = finished(tmp_path / "kept", "subcycle", tolerance=tolerance)
    assert own.solves.jacobians == own.solves.attempts
    assert kept.solves.attempts == own.solves.attempts
    assert kept.solves.jacobians == 3
    np.testing.assert_allclose(kept.final_state, own.final_state, rtol=0, atol=1e-10)
