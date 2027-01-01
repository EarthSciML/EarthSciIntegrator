"""Solves in the groups of a subcycle (spec/methods.md §15 and §18.1), planned and run.

Each group converges by itself. So its iterations, its last residual and the life of its Jacobian
are its own, whatever the other groups need.
"""

import numpy as np
import pytest

import grouped_cases as cases
from earthsci_integrator import Capacities
from earthsci_integrator.host.tape import SolveRecord
from grouped_cases import finished, groups_of, loaded, value
from planner import needs_compiler, needs_planner

pytestmark = [needs_compiler, needs_planner]
N = 5

SALTS = {
    "relax": cases.salts(N, cases.relaxed(), alike=True),
    "relax after a map": cases.salts(N, cases.relaxed(), alike=True, after=True),
    "relax by cell": cases.salts(N, cases.relaxed(group=["cell"]), alike=True),
    "relax with invariants": cases.salts(N, cases.relaxed(), alike=True, invariant=True),
    "relax in fixed substeps": cases.salts_with_fixed_substeps(N, cases.relaxed(), alike=True),
    "newton": cases.salts(N, cases.by_newton(), alike=True),
    "newton with invariants": cases.salts(N, cases.by_newton(), alike=True, invariant=True),
}


def iterations_by_group(result):
    """Return the iterations of the solves of each group, in the order of its substeps."""
    records = iter([r for r in result.tape.records if isinstance(r, SolveRecord)])
    counts = groups_of(result)
    made = [[] for _ in counts[0]]
    for interval in counts:
        for group, count in enumerate(interval):
            made[group] += [next(records).iterations for _ in range(count)]
    assert next(records, None) is None
    return made


@pytest.mark.parametrize("name", SALTS)
def test_a_solve_ends_with_its_own_group(tmp_path, name):
    """The same program, started from the same state in every cell, gives each of them what that
    cell has among others, bit for bit: states, substeps and iterations."""
    plan = loaded(tmp_path, SALTS[name], capacities=Capacities(lanes=3))
    layout = plan.spec.problem.layout
    # int[cells, elements]: where the states of each cell are.
    own = np.concatenate(
        [layout.positions(v.name).reshape(N, -1, order="F") for v in layout.variables], axis=1
    )
    result = finished(plan)
    iterations = iterations_by_group(result)
    if name.startswith("relax"):
        assert len({tuple(each) for each in iterations}) > 1
    for cell in (1, N - 1):
        u0 = np.empty(layout.size)
        u0[own] = plan.spec.problem.u0[own[cell]]
        alike = finished(plan, u0=u0)
        assert iterations_by_group(alike) == [iterations[cell]] * N
        assert groups_of(alike) == [[each[cell]] * N for each in groups_of(result)]
        expected = np.broadcast_to(result.final_state[own[cell]], own.shape)
        np.testing.assert_array_equal(alike.final_state[own], expected)


def test_a_test_of_change_reads_its_own_group(tmp_path):
    """The observed that is compared is 1e8 in the second cell, and would hide the first's."""
    plan = loaded(tmp_path, cases.boxes_with_change_test())
    z = value(plan, finished(plan).final_state, "Box.z")[0]
    assert abs(z + z**3 - 0.25) < 1e-8


@pytest.mark.parametrize("kind, kept, per_solve", [("limits", 2, 16), ("trials", 6, None)])
def test_a_jacobian_kept_over_the_subcycle(tmp_path, kind, kept, per_solve):
    """Each group keeps its own, for as long as its iteration converges with it. The counts are
    those of the Rust runtime's tests."""
    plan = loaded(tmp_path / "kept", cases.chord(kind))
    result = finished(plan)
    each = finished(loaded(tmp_path / "each", cases.chord(kind, True)))
    assert result.solves.jacobians == kept
    assert each.solves.jacobians > kept
    if per_solve is not None:
        assert each.solves.jacobians == per_solve
    # Both iterations end at a residual of 1e-12 for a z of order 1, and s is its integral.
    np.testing.assert_allclose(result.final_state, each.final_state, rtol=1e-9)
