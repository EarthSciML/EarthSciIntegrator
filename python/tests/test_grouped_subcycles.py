"""Subcycles whose substeps each group chooses (spec/methods.md §18.1 to §18.5), planned and run.

They are compared with a program in plain Python that follows the text, and with the runtime's own
results for other numbers of groups, other orders and other batches.
"""

import numpy as np
import pytest

import grouped_cases as cases
from earthsci_integrator import Capacities, UnsupportedError, run
from earthsci_integrator.host.tape import LeafRecord, SolveRecord
from grouped_cases import finished, groups_of, loaded, value
from grouped_reference import Tolerance, box, macro_steps, switch
from planner import needs_compiler, needs_planner

pytestmark = [needs_compiler, needs_planner]

RNG = np.random.default_rng(5)
RATES = 10.0 ** RNG.uniform(0.0, 1.5, 7)
LEVELS = RNG.uniform(0.2, 2.0, 7)


def sizes_of_substeps(result):
    """Return the length of every step of the leaf in the groups, in the order of the tape, for a
    run of one macro step. The leaf that follows the subcycle comes last."""
    (counts,) = groups_of(result)
    taken = [r for r in result.tape.records if isinstance(r, LeafRecord)][: sum(counts)]
    return [h for record in taken for _, h in record.steps]


# The boxes of §1.16, whose leaf is Forward Euler. A Newton solve stops at a residual of 1e-12, so
# z is within that of the reference's, and everything else is a few operations per substep.


@pytest.mark.parametrize("case", ["limits", "faq"])
def test_the_substeps_of_a_limit(tmp_path, case):
    """Each cell takes its own limit, whether the plan writes it as an observed or an aggregate."""
    plan = loaded(tmp_path, cases.boxes(case))
    result = finished(plan)
    expected = [macro_steps(box(s, c), [1.0, 0.0], [0.0, 1.0]) for s, c in ((1, 0.25), (40, 2))]
    assert groups_of(result) == [[len(each[1][0]) for each in expected]] == [[3, 400]]
    sizes = [h for each in expected for h in each[1][0]]
    np.testing.assert_allclose(sizes_of_substeps(result), sizes, rtol=1e-10)
    for name, number in (("Box.x", 0), ("Box.z", 1)):
        made = value(plan, result.final_state, name)
        # 400 substeps, each of which multiplies x by 1 - 0.1 to within 1e-12.
        np.testing.assert_allclose(made, [each[0][number] for each in expected], rtol=1e-9)


@pytest.mark.parametrize("tolerance", [None, Tolerance(1e-3, 1e-9)], ids=["limits", "tolerance"])
def test_more_groups_than_lanes(tmp_path, tolerance):
    """Groups of different lengths pass through lanes that are too few for all of them."""
    model, config = cases.more_boxes(RATES.tolist(), LEVELS.tolist())
    if tolerance is not None:
        cases.node_of(config)["tolerance"] = tolerance._asdict()
    plan = loaded(tmp_path, (model, config), capacities=Capacities(lanes=3))
    result = finished(plan)
    expected = [
        macro_steps(box(s, c), [1.0, 0.0], [0.0, 1.0], tolerance)
        for s, c in zip(RATES, LEVELS, strict=True)
    ]
    assert groups_of(result) == [[len(each[1][0]) for each in expected]]
    # An error is the difference of nearly equal numbers, and a size follows from it: 1e-16 of the
    # state is 1e-13 of the tolerance, times the substeps before it.
    sizes = [h for each in expected for h in each[1][0]]
    np.testing.assert_allclose(sizes_of_substeps(result), sizes, rtol=1e-8)
    made = value(plan, result.final_state, "Box.x")
    np.testing.assert_allclose(made, [each[0][0] for each in expected], rtol=1e-8)


@pytest.mark.parametrize("hold", [True, False], ids=["hold", "nohold"])
def test_trials_over_a_switch(tmp_path, hold):
    """§1.18, from states that do not reach the switch at the very end of a macro step."""
    model, config = cases.switched("hold" if hold else "nohold")
    model["models"]["Box"]["variables"]["x"]["default"] = [0.2, 0.5]
    plan = loaded(tmp_path, (model, config))
    result = finished(plan)
    expected = [
        macro_steps(switch(k, hold=hold), [x, 1.0], [0.0, 1.0, 2.0], Tolerance(1e-4, 1e-8))
        for x, k in ((0.2, 2.0), (0.5, 50.0))
    ]
    counts = [[len(sizes) for sizes in each[1]] for each in expected]
    assert groups_of(result) == [list(each) for each in zip(*counts, strict=True)]
    # y of the second cell falls by 19 orders of magnitude, far below the tolerance's 1e-8.
    for number, name in enumerate(("Box.x", "Box.y")):
        made = value(plan, result.final_state, name)
        np.testing.assert_allclose(made, [each[0][number] for each in expected], rtol=1e-6)


def test_an_adaptive_leaf_has_a_controller_for_each_group(tmp_path):
    """Each cell takes the steps of a model of that cell alone, which is another program."""
    together = finished(loaded(tmp_path / "both", cases.boxes_with_adaptive_leaf()))
    steps = [r.steps for r in together.tape.records if isinstance(r, LeafRecord)]
    alone = []
    for cell, (s, c) in enumerate(((1.0, 0.25), (40.0, 2.0))):
        _, config = cases.boxes_with_adaptive_leaf()
        model, _ = cases.more_boxes([s], [c])
        result = finished(loaded(tmp_path / str(cell), (model, config)))
        alone.append([r.steps for r in result.tape.records if isinstance(r, LeafRecord)])
    assert groups_of(together) == [[1, 1]] * 4
    # A macro step has a record for each group and one of the leaf that follows the subcycle.
    for cell, own in enumerate(alone):
        made, expected = steps[cell::3], own[0::2]
        assert [len(each) for each in made] == [len(each) for each in expected]
        for each, other in zip(made, expected, strict=True):
            np.testing.assert_allclose(each, other, rtol=1e-9)
    assert len(steps[1]) > len(steps[0])


def test_a_map_sets_its_own_group(tmp_path):
    """x = k + an offset, and k = s z. A map may read the other cells."""
    for name, offset, added in (("own", 0.0, 0.0), ("other", cases.at("v", 1), None)):
        plan = loaded(tmp_path / name, cases.boxes_with_map(offset))
        result = finished(plan)
        x, z = (value(plan, result.final_state, each) for each in ("Box.x", "Box.z"))
        if added is None:
            added = 1.0  # v of the first cell, which the groups' node does not change
        np.testing.assert_allclose(x, np.array([1.0, 40.0]) * z + added, rtol=1e-14)
        assert groups_of(result) == [[4, 4]]


def test_held_values_of_other_cells(tmp_path):
    """x' = H - x with H = c (1 + t) of the next cell, or of its own times a held scalar. A leaf
    holds them where each substep starts, so this is a recursion of a few operations."""
    c, next_cell = np.array(cases.C), [1, 2, 3, 3]
    for name, case, target in (
        ("next", cases.held_at_next_cell(), lambda t: c[next_cell] * (1 + t)),
        ("scalar", cases.held_scalar(), lambda t: c * (1 + t) * (1 + t)),
    ):
        result = finished(loaded(tmp_path / name, case))
        x = np.arange(1.0, 5.0)
        for number in range(8):
            x = x + 0.25 * (target(0.25 * number) - x)
        np.testing.assert_allclose(result.final_state, x, rtol=1e-14)
        assert groups_of(result) == [[4] * 4] * 2


def test_cell_blocks_of_a_leaf(tmp_path):
    """Under a fixed limit, groups take the substeps that all cells take together."""
    model, config = cases.cell_blocks()
    grouped = finished(loaded(tmp_path / "groups", (model, config)))
    assert groups_of(grouped) == [[4, 4, 4]] * 10
    del config["schedule"]["group"]
    together = finished(loaded(tmp_path / "together", (model, config)))
    # Another program, whose linear solves round in their own way.
    np.testing.assert_allclose(grouped.states, together.states, rtol=1e-11)


def test_a_grouped_node_in_a_limited_one(tmp_path):
    """Its groups begin again in every substep of the node around it."""
    model, config = cases.boxes()
    inner = cases.node_of(config)
    inner["limits"] = [{"max": 1.0}]
    outer = {"id": "outer", "subcycle": inner, "limits": [{"max": 0.25}], "resolution": "none"}
    config["schedule"]["sequence"][0] = outer
    plan = loaded(tmp_path, (model, config))
    result = finished(plan)
    assert groups_of(result) == [[1, 1]] * 4
    k = np.array([1.0, 40.0]) * value(plan, result.final_state, "Box.z")
    x = value(plan, result.final_state, "Box.x")
    np.testing.assert_allclose(x, (1 - 0.25 * k) ** 4, rtol=1e-11)


@pytest.mark.parametrize("rounding", ["fast", "reproducible"])
def test_a_group_does_not_depend_on_the_others(tmp_path, rounding):
    """The same program, started from other states, gives a group bit for bit what it has at
    another place, among other groups and in another lane."""
    n = 9
    options = {"capacities": Capacities(lanes=4), "rounding": rounding}
    plan = loaded(tmp_path, cases.stiff_pairs([30.0] * n), **options)
    layout = plan.spec.problem.layout
    cells = np.array([layout.positions(name) for name in ("Box.u", "Box.v")])
    u0 = np.empty(layout.size)
    u0[cells] = [10.0 ** np.linspace(-2, 4, n), np.linspace(0.1, 50, n)]
    result = finished(plan, u0=u0)
    steps = steps_by_group(result, n)
    assert len({len(each) for each in steps}) > 1

    order = RNG.permutation(n)
    other = np.empty(layout.size)
    other[cells] = u0[cells[:, order]]
    moved = finished(plan, u0=other)
    np.testing.assert_array_equal(moved.final_state[cells], result.final_state[cells[:, order]])
    assert steps_by_group(moved, n) == [steps[i] for i in order]

    # The first and the last stay, among groups that all start as the last one.
    other = u0.copy()
    other[cells[:, 1:-1]] = u0[cells[:, -1:]]
    among = finished(plan, u0=other)
    kept = cells[:, [0, -1]]
    np.testing.assert_array_equal(among.final_state[kept], result.final_state[kept])
    others = steps_by_group(among, n)
    assert [others[0], others[-1]] == [steps[0], steps[-1]]


def steps_by_group(result, n):
    """Return the steps of each group of a run whose substeps are as many for each of them."""
    counts = groups_of(result)
    records = iter([r for r in result.tape.records if isinstance(r, LeafRecord)])
    steps = [[] for _ in range(n)]
    for interval in counts:
        for group, count in enumerate(interval):
            for _ in range(count):
                steps[group] += next(records).steps
    assert next(records, None) is None
    return steps


def test_the_number_of_lanes(tmp_path):
    """It makes another program. What is discrete is the same, and the states are those of
    spec/device.md §15 apart: 1e-9 relative here, as an adaptive step follows from an error."""
    case = cases.more_boxes(RATES.tolist(), LEVELS.tolist())
    node = cases.node_of(case[1])
    node["tolerance"] = {"reltol": 1e-3, "abstol": 1e-9}
    runs = []
    for lanes in (1, 2, 64):
        plan = loaded(tmp_path / str(lanes), case, capacities=Capacities(lanes=lanes))
        runs.append(finished(plan))
    first, *others = runs
    for other in others:
        assert groups_of(other) == groups_of(first)
        assert [r.path for r in other.tape.records] == [r.path for r in first.tape.records]
        assert (other.accepted, other.rejected) == (first.accepted, first.rejected)
        assert (other.rhs_calls, other.solves) == (first.rhs_calls, first.solves)
        np.testing.assert_allclose(other.final_state, first.final_state, rtol=1e-9)


def test_the_records_of_groups(tmp_path):
    """A group's records follow those of the group before it, as if each had run alone."""
    result = finished(loaded(tmp_path, cases.boxes("tolerance")))
    (counts,) = groups_of(result)
    leaves = [r for r in result.tape.records if isinstance(r, LeafRecord)][:-1]
    solves = [r for r in result.tape.records if isinstance(r, SolveRecord)]
    assert len(leaves) == len(solves) == sum(counts)
    starts = [record.steps[0][0] for record in leaves]
    first, second = starts[: counts[0]], starts[counts[0] :]
    assert first == sorted(first) and second == sorted(second)
    assert first[0] == second[0] == 0.0
    # An invocation after the first of its node in a macro step has a number.
    path = leaves[0].path
    assert [r.path for r in leaves] == [path, *(f"{path}#{k}" for k in range(1, len(leaves)))]


@pytest.mark.parametrize("elementwise", [False, True], ids=["every cell", "own cell"])
@pytest.mark.parametrize("slides", [False, True], ids=["crosses", "slides"])
def test_a_leaf_locates_the_surfaces_of_its_group(tmp_path, slides, elementwise):
    """x' is constant on either side of x = 1, so a step is exact and only the location errs."""
    starts = np.array([0.0, 0.45, 0.9, 1.5])
    plan = loaded(tmp_path, cases.crossing(starts.tolist(), slides=slides, elementwise=elementwise))
    # Without programs for one cell a group watches the surfaces of every cell.
    assert plan.spec.problem.groups["groups"].surfaces == (1 if elementwise else 4)
    result = finished(plan)
    if slides:
        expected = np.ones(4)
    else:
        arrival = np.maximum(1.0 - starts, 0.0)
        expected = np.maximum(starts, 1.0) + 4.0 * (2.0 - arrival)
    np.testing.assert_allclose(result.final_state, expected, rtol=1e-9)
    assert groups_of(result) == [[2] * 4] * 2


def test_a_document_without_a_program_for_one_cell_is_named(tmp_path):
    """With EarthSciAST's reason, once."""
    with pytest.warns(RuntimeWarning, match="relax.rhs.esm is evaluated over the whole") as found:
        loaded(tmp_path, cases.crossing([0.0, 0.45]))
    messages = [str(each.message) for each in found if "whole domain" in str(each.message)]
    assert len(messages) == len(set(messages))
    assert all("subcycle over cell: " in each for each in messages)


def test_a_surface_that_a_method_cannot_slide_along(tmp_path):
    """The refusal names the surface of the first cell that meets one."""
    model, config = cases.crossing([-5.0, 0.3, 0.8], slides=True, elementwise=True)
    leaf = cases.node_of(config)["subcycle"]
    leaf |= {"alg": "ROS3P", "linsolve": "dense_lu"}
    with pytest.raises(UnsupportedError, match=r"cell 2|\[2\]|\(2\)|, 2"):
        run(loaded(tmp_path, (model, config)))
