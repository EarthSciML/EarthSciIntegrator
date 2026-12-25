"""The guards of a Jacobian's bands: the points of a band at which its field holds something."""

import json
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator import load_plan
from earthsci_integrator.operators.bands import read_band
from earthsci_integrator.problem import StateLayout
from made_plans import at, derivative_of, op, unknown
from planner import PLANNER, needs_compiler, needs_planner

LEVELS = 6

# What the planner writes


CHOSEN = op("const", value=[1, 0, 1, 1, 0, 1])

GUARDS = {
    "p": op("<", "m", op("+", "k", 1)),
    "q": op("and", op(">", "m", "k"), op("==", op("index", CHOSEN, "m"), 1)),
    "r": op("or", op("<", "m", op("-", "k", 2)), op("==", "m", op("-", LEVELS + 1, "k"))),
}
"""For each state, the levels `m` over which its equation at level `k` sums."""

ALLOWED = {
    "p": lambda k, m: m < k + 1,
    "q": lambda k, m: m > k and [1, 0, 1, 1, 0, 1][m - 1] == 1,
    "r": lambda k, m: m < k - 2 or m == LEVELS + 1 - k,
}


def guarded_sums(directory):
    """Return a plan of p' = sum of q^2 - p and so on, each sum over the levels of its guard."""

    def rate(state, summed):
        square = op("*", at(summed, "m"), at(summed, "m"))
        total = op(
            "faq",
            output_idx=[],
            ranges={"m": {"from": "lev"}},
            reduce="+",
            filter=GUARDS[state],
            expr=square,
        )
        return op(
            "faq",
            output_idx=["k"],
            ranges={"k": {"from": "lev"}},
            expr=op("-", total, at(state, "k")),
        )

    model = {
        "variables": {name: unknown(1.0, "lev") for name in "pqr"},
        "equations": [
            derivative_of("p", rate("p", "q")),
            derivative_of("q", rate("q", "r")),
            derivative_of("r", rate("r", "p")),
        ],
    }
    document = {
        "esm": "1.3.0",
        "metadata": {"name": "guards"},
        "index_sets": {"lev": {"kind": "interval", "size": LEVELS}},
        "models": {"M": model},
    }
    config = {
        "esm_integrator": "0.1.0",
        "model": "model.esm",
        "axes": {"vertical": "lev"},
        "operators": {"all": {"select": {"components": ["M"]}}},
        "schedule": {
            "leaf": ["all"],
            "alg": "Rodas4",
            "dt": "step",
            "linsolve": {"dense_lu": {}},
            "control": {"dt_scope": "global"},
        },
        "step": {"dt": 0.1},
        "time": {"start": 0, "end": 0.1},
    }
    directory.mkdir()
    (directory / "model.esm").write_text(json.dumps(document))
    (directory / "case.run.json").write_text(json.dumps(config))
    command = [PLANNER, directory / "case.run.json", directory / "plan"]
    made = subprocess.run(command, capture_output=True, text=True, check=False)
    assert made.returncode == 0, made.stderr
    return load_plan(directory / "plan")


@needs_compiler
@needs_planner
def test_the_pattern_is_that_of_the_jacobian(tmp_path, rng):
    problem = guarded_sums(tmp_path / "made").spec.problem
    (operator,) = problem.operators.values()
    assert sum("where" in band for band in operator.structure["bands"]) == 3
    p, t = jnp.asarray(problem.p), jnp.float64(0.0)
    pattern = np.zeros((3 * LEVELS,) * 2, bool)
    for band in operator.structure["bands"]:
        places = read_band(band, problem.layout)
        offsets = {variable.name: variable.offset for variable in problem.layout.variables}
        pattern[offsets[places.row] + places.rows, offsets[places.column] + places.columns] = True
    expected = np.eye(3 * LEVELS, dtype=bool)
    for number, name in enumerate("pqr"):
        column = LEVELS * ((number + 1) % 3)
        for k, m in np.ndindex(LEVELS, LEVELS):
            expected[LEVELS * number + k, column + m] |= ALLOWED[name](k + 1, m + 1)
    np.testing.assert_array_equal(pattern, expected)
    for _ in range(3):
        u = jnp.asarray(rng.uniform(0.3, 1.7, 3 * LEVELS))
        slope = np.asarray(jax.jacfwd(lambda u: operator.rhs(u, p, t, ()).value)(u))
        np.testing.assert_array_equal(slope != 0.0, pattern)
        # One multiplication and one subtraction of numbers near 1.
        np.testing.assert_allclose(operator.jac(u, p, t, ()).value, slope, rtol=0, atol=1e-13)


# Each kind of guard


def points(guard):
    """Return the points (k, m) of a band with this guard."""
    band = {
        "row": "u",
        "col": "u",
        "rows": [[1, LEVELS]],
        "row_idx": ["k"],
        "col_idx": ["m"],
        "contracted": [["m", 1, LEVELS]],
        "where": guard,
    }
    band = read_band(band, StateLayout.of({"u": (LEVELS,)}))
    # The field has the axes (k, m).
    np.testing.assert_array_equal(band.elements, band.rows + LEVELS * band.columns)
    return {(k + 1, m + 1) for k, m in zip(band.rows, band.columns, strict=True)}


def chosen(condition):
    levels = range(1, LEVELS + 1)
    return {(k, m) for k in levels for m in levels if condition(k, m)}


SHORT = op("const", value=[0, 1, 1])
"""It has no entry for the levels above 3."""

KINDS = {
    "<": (op("<", "m", "k"), lambda k, m: m < k),
    "<=": (op("<=", "m", op("-", "k", 1)), lambda k, m: m <= k - 1),
    ">": (op(">", "m", op("*", 2, "k")), lambda k, m: m > 2 * k),
    ">=": (op(">=", op("-", "m"), op("-", "k")), lambda k, m: -m >= -k),
    "==": (op("==", "m", 2.5), lambda k, m: False),
    "!=": (op("!=", "m", "k"), lambda k, m: m != k),
    "not": (op("not", op("or", op("==", "m", 1), op("<", "k", 3))), lambda k, m: m > 1 and k >= 3),
    "true": (True, lambda k, m: True),
    "a table read where an earlier condition holds": (
        op("and", op("<=", "m", 3), op("==", op("index", SHORT, "m"), 1)),
        lambda k, m: m in (2, 3),
    ),
    # A superset where a condition cannot be evaluated: the other conditions still count.
    "an unknown operation": (
        op("and", op("==", op("mod", "m", 2), 0), op("<", "m", "k")),
        lambda k, m: m < k,
    ),
    "an unknown operation under or": (
        op("or", op("==", op("mod", "m", 2), 0), op("<", "m", "k")),
        lambda k, m: True,
    ),
    "a table that is too short": (op("==", op("index", SHORT, "m"), 1), lambda k, m: True),
}


@pytest.mark.parametrize("kind", KINDS)
def test_a_guard_leaves_out_the_points_where_it_is_false(kind):
    guard, condition = KINDS[kind]
    assert points(guard) == chosen(condition)
