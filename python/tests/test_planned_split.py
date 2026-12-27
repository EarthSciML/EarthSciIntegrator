"""The `split_explicit` node with operators built from a plan.

Each model is written twice: as a document, which the Rust planner turns into a plan, and as
formulas, whose steps plain Python takes. All formulas are polynomials.
"""

import json
import subprocess
from dataclasses import replace
from itertools import pairwise

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator import load_plan, run
from earthsci_integrator.errors import ConfigError
from earthsci_integrator.operators.interface import MapEvaluation, SparseBlockLayout
from earthsci_integrator.problem import Problem, StateLayout
from made_plans import at, derivative_of, op, unknown
from plain_split import PlainSplit, Term
from planner import PLANNER, needs_compiler, needs_planner

pytestmark = [needs_compiler, needs_planner]

CELLS = 3
STEP, STEPS = 0.1, 4
RTOL = 1e-12
"""Of the largest state: four steps of a few hundred operations each on numbers near 1, whose
errors the oscillation keeps."""


def minus(a, b):
    return op("-", a, b)


def plus(*terms):
    return op("+", *terms)


def times(*factors):
    return op("*", *factors)


def over_cells(expression):
    """Return an expression over cells, in which a string names an array."""

    def indexed(x):
        if isinstance(x, str):
            return op("index", x, "i")
        return {**x, "args": [indexed(y) for y in x["args"]]} if isinstance(x, dict) else x

    return op("faq", output_idx=["i"], ranges={"i": [1, CELLS]}, expr=indexed(expression))


def component(states, rates, observeds=None):
    """Return a component: its initial values, their rates and its observeds."""
    observeds = observeds or {}
    return {
        "variables": {
            **{name: unknown(value, "x") for name, value in states.items()},
            **{name: {"type": "unknown", "shape": ["x"]} for name in observeds},
        },
        "equations": [
            *(derivative_of(name, over_cells(rate)) for name, rate in rates.items()),
            *({"lhs": name, "rhs": over_cells(value)} for name, value in observeds.items()),
        ],
    }


# An oscillation of u and p, whose damping is held during a stage. The pressure in u's
# equation is extrapolated from the substep before, a carried value adds to it, and a tracer
# is moved by the mean of u over the substeps.

SAMPLED = {
    "models": {
        "Fu": component(
            {"u": 1.0},
            {
                "u": minus(
                    times(-3.0, plus("Fp.pe", times(0.35, minus("Fp.pe", "Fp.pm1")))),
                    times(0.2, "Fp.rc"),
                )
            },
            {"uf": plus("u", times(0.1, "T.c"))},
        ),
        "Fp": component(
            {"p": 0.5},
            {"p": minus(times(3.0, "Fu.u"), times("cc", "p"))},
            {
                "cc": times(0.7, plus(1.0, times(0.3, "S.q"), times(0.6, "p", "p"))),
                "pe": times("cc", "p"),
                "pm1": "pe",
                "rc": times(3.0, "Fu.u"),
            },
        ),
        "S": component({"q": 2.0}, {"q": minus(times(0.25, "Fp.p"), times(0.4, "q"))}),
        "T": component(
            {"c": 1.5},
            {"c": minus(times(0.1, "cn"), times(0.9, "Fu.uf", "Fu.uf", "c"))},
            {"cn": times("c", "c")},
        ),
    },
    "schedule": {
        "slow": "s",
        "fast": ["fu", "fp"],
        "scalar": "t",
        "hold": ["Fp.cc"],
        "lag": ["Fp.pm1"],
        "carry": ["Fp.rc"],
        "average": ["Fu.uf"],
        "step_start": ["T.cn"],
    },
    "operators": {"fu": "Fu", "fp": "Fp", "s": "S", "t": "T"},
}

P, U, Q, C = (np.arange(CELLS) + CELLS * i for i in range(4))

SAMPLED_OBSERVEDS = {
    "Fp.cc": lambda xp, u, p, t, o: 0.7 * (1.0 + 0.3 * u[Q] + 0.6 * u[P] * u[P]),
    "Fp.pm1": lambda xp, u, p, t, o: o("Fp.cc") * u[P],
    "Fp.rc": lambda xp, u, p, t, o: 3.0 * u[U],
    "Fu.uf": lambda xp, u, p, t, o: u[U] + 0.1 * u[C],
    "T.cn": lambda xp, u, p, t, o: u[C] * u[C],
}

SAMPLED_FORMULAS = [
    (
        "fu",
        U,
        lambda xp, u, p, t, o: (
            -3.0 * (o("Fp.cc") * u[P] + 0.35 * (o("Fp.cc") * u[P] - o("Fp.pm1"))) - 0.2 * o("Fp.rc")
        ),
        ["Fp.cc", "Fp.pm1", "Fp.rc"],
        P,
    ),
    ("fp", P, lambda xp, u, p, t, o: 3.0 * u[U] - o("Fp.cc") * u[P], ["Fp.cc"], None),
    ("s", Q, lambda xp, u, p, t, o: 0.25 * u[P] - 0.4 * u[Q], [], None),
    (
        "t",
        C,
        lambda xp, u, p, t, o: 0.1 * o("T.cn") - 0.9 * o("Fu.uf") ** 2 * u[C],
        ["Fu.uf", "T.cn"],
        None,
    ),
]


# A stiff pair, w and ph, that one fast operator advances, and a damping of w alone that
# follows it, after which ph is formed again.

FOLLOWED = {
    "models": {
        "A": component(
            {},
            {},
            {"fw": minus(times(1.2, "Fu.u"), times(9.0, "W.ph")), "fph": times(9.0, "W.w")},
        ),
        "D": component({}, {}, {"f": times(-5.0, plus("W.w", times(0.2, "S.qh")))}),
        "Fu": component({"u": 1.0}, {"u": times(-0.8, "W.w")}),
        "S": component({"q": 2.0}, {"q": minus(times(0.3, "W.w"), times(0.4, "q"))}, {"qh": "q"}),
        # Whole arrays, so that the planner finds a term of each of two components in it.
        "W": {
            "variables": {
                "w": unknown(0.4, "x"),
                "ph": unknown(-0.3, "x"),
                **{name: {"type": "unknown", "shape": ["x"]} for name in ("wt", "pht")},
            },
            "equations": [
                derivative_of("w", "wt"),
                {"lhs": "wt", "rhs": plus("A.fw", "D.f")},
                derivative_of("ph", "pht"),
                {"lhs": "pht", "rhs": "A.fph"},
            ],
        },
    },
    "schedule": {
        "slow": "s",
        "fast": ["fu", "fw"],
        "implicit_after": [{"op": "damp", "after": "fw", "reform": ["W.ph"]}],
        "hold": ["S.qh"],
    },
    "operators": {"fu": "Fu", "fw": "A", "damp": "D", "s": "S"},
}

FU, SQ, PH, W = (np.arange(CELLS) + CELLS * i for i in range(4))

FOLLOWED_FORMULAS = [
    ("fu", FU, lambda xp, u, p, t, o: -0.8 * u[W], [], W),
    (
        "fw",
        np.concatenate([PH, W]),
        lambda xp, u, p, t, o: xp.concatenate([9.0 * u[W], 1.2 * u[FU] - 9.0 * u[PH]]),
        [],
        None,
    ),
    ("damp", W, lambda xp, u, p, t, o: -5.0 * (u[W] + 0.2 * o("S.qh")), ["S.qh"], None),
    ("s", SQ, lambda xp, u, p, t, o: 0.3 * u[W] - 0.4 * u[SQ], [], None),
]

MODELS = {
    "sampled": (SAMPLED, SAMPLED_FORMULAS, SAMPLED_OBSERVEDS, ("Fp.p", "Fu.u", "S.q", "T.c")),
    "followed": (
        FOLLOWED,
        FOLLOWED_FORMULAS,
        {"S.qh": lambda xp, u, p, t, o: u[SQ]},
        ("Fu.u", "S.q", "W.ph", "W.w"),
    ),
}


def planned(directory, made, **options):
    """Return the plan that the planner makes of a model."""
    directory.mkdir()
    model = {
        "esm": "1.3.0",
        "metadata": {"name": "split"},
        "index_sets": {"x": {"kind": "interval", "size": CELLS}},
        "models": made["models"],
    }
    fast_alg = {"forward_backward": {"vertical": "implicit", "epssm": 0.1, **options}}
    config = {
        "esm_integrator": "0.1.0",
        "model": "model.esm",
        "axes": {"horizontal": ["x"]},
        "operators": {
            name: part if isinstance(part, dict) else {"select": {"components": part}}
            for name, part in made["operators"].items()
        },
        "inline": ["W"] if "W" in made["models"] else [],
        "schedule": {
            "split_explicit": {
                "alg": "WRF_RK3",
                "substeps": 4,
                "fast_alg": fast_alg,
                **made["schedule"],
            }
        },
        "step": {"dt": STEP},
        "time": {"start": 0.0, "end": STEP * STEPS},
    }
    (directory / "model.esm").write_text(json.dumps(model))
    path = directory / "case.run.json"
    path.write_text(json.dumps(config))
    made = subprocess.run(
        [PLANNER, path, directory / "plan"], capture_output=True, text=True, check=False
    )
    assert made.returncode == 0, made.stderr
    return load_plan(directory / "plan")


def by_formulas(name, u0):
    _, formulas, observeds, states = MODELS[name]
    return Problem(
        name=name,
        layout=StateLayout.of(dict.fromkeys(states, (CELLS,))),
        u0=u0,
        param_names=(),
        p=np.zeros(0),
        tspan=(0.0, STEP * STEPS),
        operators={
            own: Term(own, writes, value, reads, observeds, tuple(read))
            for own, writes, value, read, reads in formulas
        },
    )


@pytest.mark.parametrize(
    "options", [{}, {"implicit_solve": "linearized", "jacobian": "stage"}], ids=["newton", "stage"]
)
@pytest.mark.parametrize("name", MODELS)
def test_a_run_takes_the_steps_of_the_method(name, options, tmp_path):
    plan = planned(tmp_path / "made", MODELS[name][0], **options)
    problem = plan.spec.problem
    assert tuple(variable.name for variable in problem.layout.variables) == MODELS[name][3]
    result = run(plan.spec)
    assert result.retcode == "Success"
    plain = PlainSplit(plan.files.config.schedule, by_formulas(name, problem.u0))
    u = problem.u0
    for t0, t1 in pairwise(STEP * np.arange(STEPS + 1)):
        u = plain.step(u, t0, t1)
    assert np.max(np.abs(result.final_state - u)) <= RTOL * np.max(np.abs(u))


class Cut:
    """q <- max(q - h q^2, 1.7), with `h` the length of the stage."""

    writes, param_writes = Q, np.zeros(0, int)

    def apply(self, u, p, t, dt, forcing):
        cut = np.maximum(u[Q] - p[0] * u[Q] ** 2, 1.7)
        return MapEvaluation(cut, np.zeros(0), np.zeros(0, np.uint8), None)


def test_a_map_after_each_stage_and_an_observed_of_the_parameters(tmp_path):
    """The rate of q has a term `source`, which is an array that depends on `k` alone."""
    s = SAMPLED["models"]["S"]
    source = op("faq", output_idx=["i"], ranges={"i": [1, CELLS]}, expr=times("k", "k", "i"))
    lost = minus(times(0.25, "Fp.p"), times(0.4, "q"))
    model = {
        "variables": {
            **s["variables"],
            "k": {"type": "parameter", "default": 0.3},
            "h": {"type": "parameter", "default": 5.0},
            "source": {"type": "unknown", "shape": ["x"]},
            "cut": {"type": "unknown", "shape": ["x"]},
        },
        "equations": [
            derivative_of("q", over_cells(plus(lost, "source"))),
            {"lhs": "source", "rhs": source},
            {
                "lhs": "cut",
                "rhs": op(
                    "faq",
                    output_idx=["i"],
                    ranges={"i": [1, CELLS]},
                    expr=op("max", minus(at("q"), times("h", at("q"), at("q"))), 1.7),
                ),
            },
        ],
    }
    made = {
        "models": {**SAMPLED["models"], "S": model},
        "schedule": {**SAMPLED["schedule"], "stage_map": ["cut"]},
        "operators": {
            **SAMPLED["operators"],
            "cut": {"map": {"S.q": "S.cut"}, "bind_dt": {"S.h": "node"}},
        },
    }
    plan = planned(tmp_path / "made", made)
    problem = plan.spec.problem
    assert tuple(problem.kept.sizes) == ("S.source",)
    p = np.array([5.0, 0.8])
    assert problem.param_names == ("S.h", "S.k")
    result = run(plan.spec, p=p)
    written = by_formulas("sampled", problem.u0)
    slow = written.operators["s"]
    grown = replace(
        slow,
        value=lambda xp, u, p, t, o: (
            0.25 * u[P] - 0.4 * u[Q] + p[1] * p[1] * np.arange(1, CELLS + 1)
        ),
    )
    written = replace(
        written,
        param_names=problem.param_names,
        p=p,
        operators={**written.operators, "s": grown},
        maps={"cut": Cut()},
    )
    plain = PlainSplit(plan.files.config.schedule, written)
    u = problem.u0
    for t0, t1 in pairwise(STEP * np.arange(STEPS + 1)):
        u = plain.step(u, t0, t1)
    assert np.max(np.abs(result.final_state - u)) <= RTOL * np.max(np.abs(u))


@pytest.mark.parametrize("name", MODELS)
def test_what_an_operator_reads_and_is_given(name, tmp_path, rng):
    """Each operator depends on the states and has the Jacobian that its formula has."""
    problem = planned(tmp_path / "made", MODELS[name][0]).spec.problem
    written = by_formulas(name, problem.u0)
    u = rng.uniform(0.3, 1.7, problem.u0.size)
    here = jnp.asarray(u), jnp.asarray(problem.p), jnp.float64(0.0), ()
    for own, term in written.operators.items():
        operator = problem.operators[own]
        assert operator.observeds == () or set(operator.observeds) == set(term.observeds)
        values = {key: rng.uniform(0.3, 1.7, CELLS) for key in term.observeds}
        given = operator.given({key: jnp.asarray(value) for key, value in values.items()})
        expected = term(np, u, problem.p, 0.0, values)
        # A few additions and multiplications of numbers near 1.
        np.testing.assert_allclose(given.rhs(*here).value, expected, rtol=0, atol=1e-13)
        if operator.right_hand_side.observeds:
            with pytest.raises(ConfigError, match="held observed"):
                operator.rhs(*here)
        samples = operator.sample(term.observeds, *here).values
        np.testing.assert_allclose(
            operator.given(samples).rhs(*here).value,
            term(np, u, problem.p, 0.0, {}),
            rtol=0,
            atol=1e-13,
        )
        for key, value in samples.items():
            at = term.formulas[key](
                np, u, problem.p, 0.0, lambda k, term=term: term.formulas[k](np, u, (), 0.0, None)
            )
            np.testing.assert_allclose(value, at, rtol=0, atol=1e-13)
        slope = jax.jacfwd(lambda u, given=given: given.rhs(u, *here[1:]).value)(here[0])
        read = np.flatnonzero(np.any(np.asarray(slope) != 0.0, axis=0))
        assert set(read) <= set(operator.reads)
        # Nothing that it reads only through observeds counts.
        assert set(operator.reads) <= {*read, *operator.writes}
        if operator.jacobian is not None:
            layout, value = operator.layout, np.asarray(given.jac(*here).value)
            assert layout.positions.tolist() == operator.writes.tolist()
            whole = np.zeros((operator.writes.size,) * 2)
            if isinstance(layout, SparseBlockLayout):
                for row, column, entry in zip(layout.rows, layout.columns, value, strict=True):
                    at = np.arange(CELLS)
                    whole[row * CELLS + at, column * CELLS + at] = entry
            else:
                for row, column in np.ndindex(value.shape[:2]):
                    at = np.arange(CELLS)
                    whole[row * CELLS + at, column * CELLS + at] = value[row, column]
            np.testing.assert_allclose(
                whole, np.asarray(slope)[:, operator.writes], rtol=0, atol=1e-13
            )


def test_operators_of_a_plan_add_up_to_the_right_hand_side(tmp_path, rng):
    """Every term of the model is in one operator, and in only one."""
    problem = planned(tmp_path / "made", SAMPLED).spec.problem
    u = rng.uniform(0.3, 1.7, problem.u0.size)
    total = np.zeros(u.size)
    for operator in problem.operators.values():
        here = jnp.asarray(u), jnp.asarray(problem.p), jnp.float64(0.0), ()
        samples = operator.sample(operator.observeds, *here)
        total[operator.writes] += operator.given(samples.values).rhs(*here).value
    cc = 0.7 * (1.0 + 0.3 * u[Q] + 0.6 * u[P] ** 2)
    expected = np.concatenate(
        [
            3.0 * u[U] - cc * u[P],
            -3.0 * cc * u[P] - 0.6 * u[U],
            0.25 * u[P] - 0.4 * u[Q],
            0.1 * u[C] ** 2 - 0.9 * (u[U] + 0.1 * u[C]) ** 2 * u[C],
        ]
    )
    np.testing.assert_allclose(total, expected, rtol=0, atol=1e-13)
