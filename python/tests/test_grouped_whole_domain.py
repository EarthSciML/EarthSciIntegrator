"""Documents of a grouped child that are evaluated over the whole domain (spec/methods.md §18.5).

The states and counts given as numbers are those of the Rust runtime on two threads. Julia's are the
same to 1e-9, which is also what is asked here, with the counts exact (spec/device.md §15). The
other values come from formulas, or from a program in plain Python that follows the text.
"""

from math import exp

import numpy as np
import pytest

import grouped_cases as cases
import grouped_reference as reference
from earthsci_integrator import Capacities, UnsupportedError
from grouped_cases import finished, groups_of, loaded, value
from planner import needs_compiler, needs_planner

pytestmark = [needs_compiler, needs_planner]


def named_documents(found):
    """Return the documents that the warnings name."""
    messages = [str(each.message) for each in found]
    return {each.split(" is evaluated")[0] for each in messages if "over the whole domain" in each}


# A solve whose Jacobian with frozen observeds has no program for one cell

SOLVED = {
    "scalar": (
        [0.6522303347199236, 0.43544367405793644, 1.7719271509800305, 0.09144547410595723],
        [0.17577477768812771, 0.30959938975959944, 0.43221495912698193, 0.5262594733286405],
        [[3, 8, 3, 20], [2, 7, 3, 17]],
    ),
    "scalar and next": (
        [0.6985764589750177, 0.5835317200761401, 1.9386420095226868, 0.18326744155281988],
        [0.1168653503760916, 0.21181598180818828, 0.3235269849295685, 0.36286197245466156],
        [[3, 7, 3, 17], [2, 5, 2, 13]],
    ),
}


def frozen_reference(kind, cell):
    """Return one group of `cases.frozen_observeds`, for states (x, z)."""
    c, s = cases.FROZEN_C[cell], cases.FROZEN_S[cell]
    of_next = cases.FROZEN_C[min(cell + 1, len(cases.FROZEN_C) - 1)]

    def solve(u, t):
        growth, z = 1 + 0.25 * t, u[1]
        g = growth * (growth * (1 + 0.1 * of_next) if "next" in kind else 1)
        for _ in range(100):
            frozen = (1 + z * z) * g
            if abs(frozen * z - c) <= 1e-12:
                return [u[0], z]
            z -= (frozen * z - c) / frozen
        raise AssertionError("no convergence")

    return reference.Group(
        child=lambda u, t, end, held: [u[0] - (end - t) * s * u[1] * u[0], u[1]],
        rate=lambda u, t, held: [-s * u[1] * u[0], 0.0],
        counted=(0,),
        lead=solve,
        limit=lambda u, t: 0.1 / (s * u[1]),
    )


@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("kind", SOLVED)
def test_a_frozen_jacobian_over_the_whole_domain(tmp_path, kind, scaled):
    """Also where the next cell's observed is read by the Jacobian, and the group's own as a scale,
    which changes nothing of Picard's iteration."""
    name = "Box.H" if "next" in kind else "Box.G"
    case = cases.frozen_observeds(kind, **({"scale": {"Box.z": name}} if scaled else {}))
    with pytest.warns(RuntimeWarning) as found:
        plan = loaded(tmp_path, case)
    assert "derived/alg.frozen_jacobian.esm" in named_documents(found)
    result = finished(plan)
    x, z, counts = SOLVED[kind]
    assert groups_of(result) == counts
    np.testing.assert_allclose(value(plan, result.final_state, "Box.x"), x, rtol=1e-9)
    np.testing.assert_allclose(value(plan, result.final_state, "Box.z"), z, rtol=1e-9)
    for cell in range(4):
        group = frozen_reference(kind, cell)
        u, sizes = reference.macro_steps(group, [cell + 1.0, 0.0], [0.0, 1.0, 2.0])
        assert [len(each) for each in sizes] == [each[cell] for each in counts]
        np.testing.assert_allclose([x[cell], z[cell]], u, rtol=1e-9)


def test_a_frozen_jacobian_that_the_hosts_evaluate_for_one_group(tmp_path):
    """The residual has a program for one cell. The Julia and Rust runtimes then compute the frozen
    observeds of that cell only, and the solve fails where the Jacobian reads the next one's."""
    with pytest.raises(UnsupportedError, match=r"frozen observeds of other groups.*'groups'"):
        loaded(tmp_path, cases.frozen_observeds("next"))


def test_underrelaxing_what_other_groups_freeze(tmp_path):
    recover = [{"underrelax_frozen": {"Box.H": 0.5}}]
    with pytest.raises(UnsupportedError, match=r"underrelax_frozen of \['Box.H'\].*'groups'"):
        loaded(tmp_path, cases.frozen_observeds("scalar and next", recover=recover))


# Operators that share switching surfaces, of which only some have a program for one cell

STARTS = (0.05, 0.45, 0.8)
SURFACES = {
    ("one", "Tsit5"): (
        [5.199999999999988, 6.79999999999999],
        [0.17531779449433704, 1.0028578407806772],
    ),
    ("two", "Tsit5"): (
        [5.199999999999981, 6.799999999999959],
        [0.9361633328416286, 1.0714986120128644],
    ),
    ("frozen", "Tsit5"): (
        [13.19999999999999, 14.799999999999992],
        [1.0014564494778644, 1.5566351609643412],
    ),
    ("one", "Rodas4"): (
        [5.199999999999971, 6.79999999999997, 8.199999999999992],
        [0.1753178001643775, 1.4027853276272804, 2.1615632555425903],
    ),
    ("two", "Rodas4"): (
        [5.19999999999998, 6.799999999999957, 8.199999999999969],
        [0.936163339988428, 1.5057464659453674, 2.4312356926117995],
    ),
}


@pytest.mark.parametrize("leaves, alg", SURFACES)
def test_surfaces_shared_with_an_operator_of_all_cells(tmp_path, leaves, alg):
    """A leaf with that operator watches the surfaces of every cell. Another leaf watches its own
    cell's."""
    x, y = SURFACES[leaves, alg]
    n = len(x)
    with pytest.warns(RuntimeWarning) as found:
        plan = loaded(tmp_path, cases.shared_surface(STARTS[:n], leaves, alg))
    named = named_documents(found)
    assert "derived/Y.rhs.esm" in named and "derived/X.rhs.esm" not in named
    result = finished(plan)
    assert groups_of(result) == [[2] * n] * 2
    np.testing.assert_allclose(value(plan, result.final_state, "Box.x"), x, rtol=1e-9)
    np.testing.assert_allclose(value(plan, result.final_state, "Box.y"), y, rtol=1e-9)


@pytest.mark.parametrize("leaves", ["one", "two"])
def test_shared_surfaces_by_formula(tmp_path, leaves):
    """In one leaf y is driven from when x crosses 1, and in two from the start of the substep of
    0.5 in which x does, since the second leaf sees x at its end. The leaves' tolerance is 1e-6."""
    plan = loaded(tmp_path, cases.shared_surface(STARTS, leaves))
    final = finished(plan).final_state
    for cell, start in enumerate(STARTS):
        on = 1.0 - start
        since = on if leaves == "one" else 0.5 * (on // 0.5)
        w = min(cell + 2.0, 3.0)
        x = 5.0 + 4.0 * start
        y = (cell + 0.5) * exp(-2.0) + 3.0 * w * (exp(-1.0) - exp(since - 2.0))
        np.testing.assert_allclose(value(plan, final, "Box.x")[cell], x, rtol=1e-6)
        np.testing.assert_allclose(value(plan, final, "Box.y")[cell], y, rtol=3e-6)


# Located regimes over other index sets than the group's

REGIMES = {
    "held, without a function": (
        cases.partial_regime("rounded", (0.875, 0.0)),
        [3.749965486439077, 3.0, 13.749965486439077, 13.0],
        [[18, 16, 18, 16], [10, 8, 10, 8]],
        [3.75, 3.0, 13.75, 13.0],
    ),
    "held, with a function of no cell": (
        cases.partial_regime("at one time", (0.0, 1.0)),
        [2.8749874975, 5.874987497499999, 12.874987497500001, 15.874987497499998],
        [[18, 10, 18, 10], [8, 8, 8, 8]],
        [2.875, 5.875, 12.875, 15.875],
    ),
    "not held, of no cell": (
        cases.partial_regime("not held, any cell", (0.125, 10.0)),
        [2.8749999974999976, 3.874999997499997, 12.874999997499998, 13.874999997499998],
        [[18, 18, 18, 18], [8, 8, 8, 8]],
        [2.875, 3.875, 12.875, 13.875],
    ),
    "not held, of no cell, in one set": (
        cases.partial_regime("not held, any cell", (0.17, 0.1), ("cell",)),
        [2.899999997499997, 3.8999999974999975],
        [[18, 18], [8, 8]],
        [2.9, 3.9],
    ),
}


@pytest.mark.parametrize("name", REGIMES)
def test_a_located_regime_without_the_sets_of_the_group(tmp_path, name):
    case, states, counts, exact = REGIMES[name]
    with pytest.warns(RuntimeWarning) as found:
        plan = loaded(tmp_path, case)
    assert "derived/groups.switching.esm" in named_documents(found)
    result = finished(plan)
    assert groups_of(result) == counts
    x = value(plan, result.final_state, "Box.x")
    np.testing.assert_allclose(x, states, rtol=1e-9)
    # A switch is located to a share 1e-4 of a trial, which is at most 0.25 long.
    np.testing.assert_allclose(x, exact, rtol=0, atol=2e-4)


DIFFERENT = {
    "held, with a function of each cell": ("at its own time", (0.125, 10.0), ("cell", "sec")),
    "held, with a function of pairs of cells": ("any of a row", (0.0, -7.875), ("cell",)),
    "not held, with some of the sets": ("not held", (0.125, 10.0), ("cell", "sec")),
    "held, and read at every element": ("read anywhere", (0.125, 0.25), ("cell", "sec")),
}


@pytest.mark.parametrize("name", DIFFERENT)
def test_regimes_of_which_the_hosts_compare_different_elements(tmp_path, name):
    message = r"'Box.flag'.*Julia and Rust runtimes compare different elements.*'groups'"
    with pytest.raises(UnsupportedError, match=message):
        loaded(tmp_path, cases.partial_regime(*DIFFERENT[name]))


# Batches

BATCHED = {
    "solve": cases.frozen_observeds("scalar and next"),
    "surfaces": cases.shared_surface(STARTS, "two"),
    "regime": REGIMES["not held, of no cell"][0],
}


@pytest.mark.parametrize("name", BATCHED)
def test_the_number_of_lanes_of_whole_evaluations(tmp_path, name):
    """A lane takes another group when its own ends, and sees no state that another advanced.
    Batches round differently, in a few hundred operations."""
    plans = [
        loaded(tmp_path / str(lanes), BATCHED[name], capacities=Capacities(lanes=lanes))
        for lanes in (1, 3)
    ]
    one, three = map(finished, plans)
    assert groups_of(one) == groups_of(three)
    np.testing.assert_allclose(one.final_state, three.final_state, rtol=1e-12)
