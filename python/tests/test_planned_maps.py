"""Maps built from a plan, and the observeds that a plan has evaluated once for several nodes.

The model is written twice: as a document, which the Rust planner turns into a plan, and as
the formulas of `Plain`, whose steps plain Python takes.
"""

import json
import subprocess
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agree import assert_agree
from earthsci_integrator import (
    ConfigError,
    RunError,
    UnsupportedError,
    gradient,
    load_plan,
    replay,
    run,
)
from earthsci_integrator.host import driver
from earthsci_integrator.schedule import Adjoint, Functional
from made_plans import at, derivative_of, op, unknown
from planner import PLANNER, needs_compiler, needs_planner

pytestmark = [needs_compiler, needs_planner]

CELLS = 4
STEP, STEPS = 0.1, 6
RTOL = 1e-12
"""Of the largest value: at most some hundred additions and multiplications of numbers near 1,
in an order that the compiler may choose, and no differences that lose digits."""

INDEX = np.arange(1.0, CELLS + 1)


def over_cells(expression):
    return op("faq", output_idx=["i"], ranges={"i": [1, CELLS]}, expr=expression)


def observed():
    return {"type": "unknown", "shape": ["x"]}


def parameter(value):
    return {"type": "parameter", "default": value}


# `scale` depends on the parameters alone. `rate` depends on `a` too, both maps read it, and it
# reads past the end of a table when an element of `a` reaches 5. `lowered` is cut off at zero.
#
#   a' = growth scale a          scale_i = k (1 + slope i)
#   b <- max(b - h rate, 0)      rate = scale + a^2
#   c <- c + rate scale

MODEL = {
    "variables": {
        "a": unknown(0.5, "x"),
        "b": unknown(1.0, "x"),
        "c": unknown(0.25, "x"),
        "k": parameter(0.7),
        "slope": parameter(0.4),
        "growth": parameter(1.0),
        "h": parameter(1.0),
        **{name: observed() for name in ("scale", "rate", "lowered", "raised")},
    },
    "equations": [
        {
            "lhs": "scale",
            "rhs": over_cells(op("*", "k", op("+", 1.0, op("*", "slope", "i")))),
        },
        {
            "lhs": "rate",
            "rhs": over_cells(
                op(
                    "*",
                    op("index", op("const", value=[1.0] * 5), op("+", 1, op("floor", at("a")))),
                    op("+", at("scale"), op("*", at("a"), at("a"))),
                )
            ),
        },
        {
            "lhs": "lowered",
            "rhs": over_cells(op("max", op("-", at("b"), op("*", "h", at("rate"))), 0.0)),
        },
        {"lhs": "raised", "rhs": over_cells(op("+", at("c"), op("*", at("rate"), at("scale"))))},
        derivative_of("a", over_cells(op("*", "growth", at("scale"), at("a")))),
        derivative_of("b", over_cells(op("*", 0.0, at("b")))),
        derivative_of("c", over_cells(op("*", 0.0, at("c")))),
    ],
}

OPERATORS = {
    "all": {"select": {"components": ["M"]}},
    "lower": {"map": {"M.b": "M.lowered"}, "bind_dt": {"M.h": "node"}},
    "raise": {"map": {"M.c": "M.raised"}},
}

EULER = {"leaf": ["all"], "alg": "ForwardEuler", "dt": "step"}
SEQUENCE = {"id": "root", "sequence": [EULER, {"map": "lower"}, {"map": "raise"}]}


def planned(directory, schedule=SEQUENCE, model=MODEL, **options):
    """Return the directory of the plan that the planner makes."""
    directory.mkdir()
    document = {
        "esm": "1.3.0",
        "metadata": {"name": "maps"},
        "index_sets": {"x": {"kind": "interval", "size": CELLS}},
        "models": {"M": model},
    }
    config = {
        "esm_integrator": "0.1.0",
        "model": "model.esm",
        "operators": OPERATORS,
        "schedule": schedule,
        "step": {"dt": STEP},
        "time": {"start": 0.0, "end": STEP * STEPS},
        **options,
    }
    (directory / "model.esm").write_text(json.dumps(document))
    path = directory / "case.run.json"
    path.write_text(json.dumps(config))
    made = subprocess.run(
        [PLANNER, path, directory / "plan"], capture_output=True, text=True, check=False
    )
    assert made.returncode == 0, made.stderr
    return directory / "plan"


@pytest.fixture(scope="module")
def directory(tmp_path_factory):
    return planned(tmp_path_factory.mktemp("maps") / "made")


@pytest.fixture(scope="module")
def plan(directory):
    return load_plan(directory)


def edited(directory, target, change):
    """Return a copy of a plan with a change to `plan.json`."""
    target.mkdir()
    raw = json.loads((directory / "plan.json").read_text())
    change(raw)
    (target / "plan.json").write_text(json.dumps(raw))
    (target / "derived").symlink_to(directory / "derived")
    return target


class Plain:
    """The formulas of the model for some values of its parameters."""

    def __init__(self, problem, p):
        named = dict(zip(problem.param_names, p, strict=True))
        self.growth, self.h = named["M.growth"], named["M.h"]
        self.scale = named["M.k"] * (1.0 + named["M.slope"] * INDEX)

    def rate(self, a):
        return self.scale + a * a

    def lower(self, u, h=None):
        a, b, _ = np.split(u, 3)
        return np.maximum(b - (self.h if h is None else h) * self.rate(a), 0.0)

    def lift(self, u):
        a, _, c = np.split(u, 3)
        return c + self.rate(a) * self.scale

    def step(self, u):
        """Take one step of `SEQUENCE`, the second child of which binds `h` to its interval."""
        a, b, c = np.split(u, 3)
        a = a + STEP * self.growth * self.scale * a
        u = np.concatenate([a, b, c])
        return np.concatenate([a, self.lower(u, STEP), self.lift(u)])

    def steps(self, u, count=STEPS):
        states = [u]
        for _ in range(count):
            states.append(self.step(states[-1]))
        return np.array(states)


def changed(problem, **values):
    p = problem.p.copy()
    for name, value in values.items():
        p[problem.param_names.index(f"M.{name}")] = value
    return p


def assert_close(actual, expected):
    assert np.max(np.abs(np.asarray(actual) - expected)) <= RTOL * np.max(np.abs(expected))


def test_the_planner_evaluates_shared_observeds_once(plan):
    """The other tests are about nothing if the planner stops doing this."""
    assert plan.files.raw["kept"] == ["M.scale"]
    (entry,) = plan.files.raw["handed"]
    assert (entry["node"], entry["from"], entry["to"]) == ("root", 1, 2)
    assert entry["observeds"] == ["M.rate"]
    assert set(entry["readers"]) == {"derived/lower.map.esm", "derived/raise.map.esm"}


# Kept observeds


def test_kept_observeds_follow_the_parameters_without_another_trace(plan):
    problem = plan.spec.problem
    kept = problem.kept
    assert kept.sizes == {"M.scale": CELLS}
    kept.evaluate.clear_cache()
    for p in (problem.p, changed(problem, k=1.9, slope=-0.1)):
        (value,), fault = kept.evaluate(jnp.asarray(p))
        assert_close(value, Plain(problem, p).scale)
        assert fault.check < 0
    assert kept.evaluate._cache_size() == 1


def test_a_run_uses_the_kept_observeds_of_its_parameters(plan):
    problem = plan.spec.problem
    for values in ({}, {"k": 0.3, "slope": 0.9}):
        p = changed(problem, **values)
        result = run(plan, p=p)
        assert result.compilations == 1
        assert_close(result.final_state, Plain(problem, p).steps(problem.u0)[-1])


def test_a_failed_check_of_the_kept_document(plan):
    problem = plan.spec.problem

    def evaluate(p):
        values, fault = problem.kept.evaluate(p)
        return values, fault._replace(document=jnp.int32(0), check=jnp.int32(0))

    broken = replace(
        plan.spec,
        problem=replace(
            problem,
            kept=replace(problem.kept, evaluate=evaluate),
            explain_check=lambda document, check, details: "what was wrong",
        ),
    )
    with pytest.raises(RunError, match="what was wrong, before the first step"):
        run(broken)


# Maps


@pytest.mark.parametrize("name", ["lower", "raise"])
def test_a_map_has_the_values_of_its_formula(name, plan, rng):
    problem = plan.spec.problem
    operator = problem.maps[name]
    start = CELLS * (1 if name == "lower" else 2)
    assert operator.writes.tolist() == list(range(start, start + CELLS))
    assert operator.param_writes.size == 0
    cut = 0
    for h in (0.05, 0.6):
        u = rng.uniform(0.3, 1.7, problem.u0.size)
        p = changed(problem, h=h)
        plain = Plain(problem, p)
        forcing, _ = problem.kept.evaluate(jnp.asarray(p))
        given = operator.given({"M.rate": jnp.asarray(plain.rate(u[:CELLS]))})
        made = given.apply(
            jnp.asarray(u), jnp.asarray(p), jnp.float64(0.0), jnp.float64(9.0), forcing
        )
        expected = plain.lower(u) if name == "lower" else plain.lift(u)
        cut += np.count_nonzero(expected == 0.0)
        assert_close(made.value, expected)
        assert (made.parameters.size, made.mask.size) == (0, 0)
    assert (cut > 0) == (name == "lower")


# Observeds that a sequence hands on


def test_a_sequence_hands_its_observeds_on(plan):
    problem = plan.spec.problem
    result = run(replace(plan.spec, output_times=STEP * np.arange(1, STEPS + 1)))
    assert result.compilations == 1
    expected = Plain(problem, problem.p).steps(problem.u0)
    assert np.any(expected[-1, CELLS : 2 * CELLS] == 0.0)
    assert_close(result.states, expected)


def test_the_planner_can_leave_them_where_they_are(plan, tmp_path):
    passes = {"handed_observeds": False, "kept_observeds": False}
    other = load_plan(planned(tmp_path / "made", passes=passes))
    problem = other.spec.problem
    assert problem.kept is None and problem.handed == ()
    assert_close(run(other).final_state, run(plan).final_state)


def test_a_failed_evaluation_undoes_the_macro_step(plan):
    """`rate` is evaluated at the entry of the second child, after the first changed `a`."""
    problem = plan.spec.problem
    p = changed(problem, growth=5.0)
    states = Plain(problem, p).steps(problem.u0)
    failing = int(np.argmax(np.any(states[:, :CELLS] >= 5.0, axis=1)))
    assert 1 < failing < STEPS
    result = run(plan, p=p)
    assert not result.succeeded
    assert result.checkpoints[-1].macro_index == failing - 1
    assert_close(result.final_state, states[failing - 1])
    assert result.failure.node == plan.files.config.schedule.children[1].id
    assert "root.1.handed.esm" in str(result.failure)


def test_a_replay_hands_them_on_again(plan):
    forward = run(plan)
    again = replay(plan, forward.tape)
    assert_agree(again.states, forward.states)


def test_a_reader_that_is_not_a_map_is_refused(directory, tmp_path):
    def change(raw):
        raw["handed"][0]["readers"]["derived/all.rhs.esm"] = {"M.rate": "M.rate"}

    with pytest.raises(UnsupportedError, match=r"handed on to a document of kind 'rhs'.*'root'"):
        load_plan(edited(directory, tmp_path / "edited", change))


def _other_name(raw):
    raw["handed"][0]["readers"]["derived/lower.map.esm"]["M.other"] = "M.rate"


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda raw: raw["handed"][0].update(node="nowhere"), "no sequence 'nowhere'"),
        (lambda raw: raw["handed"][0].update(to=7), "does not have the children"),
        (lambda raw: raw["handed"][0].update(to=1), "another node too"),
        (_other_name, "does not have 'M.other'"),
        (lambda raw: raw["kept"].append("M.b"), "computes .* not one value for each"),
    ],
)
def test_a_plan_that_disagrees_with_its_documents(change, message, directory, tmp_path):
    with pytest.raises(ConfigError, match=message):
        load_plan(edited(directory, tmp_path / "edited", change))


def test_nothing_moves_to_or_from_the_host_during_a_call(plan, monkeypatch):
    compile_segment = driver.compile_segment
    calls = []

    def guarded(*args, **options):
        program = compile_segment(*args, **options)

        def call(*args):
            calls.append(args)
            with jax.transfer_guard("disallow_explicit"):
                return program(*args)

        return call

    monkeypatch.setattr(driver, "compile_segment", guarded)
    assert run(plan).succeeded
    assert calls


@pytest.mark.parametrize("what", ["kept", "handed-on"])
def test_a_gradient_is_refused(what, plan):
    problem = plan.spec.problem if what == "kept" else replace(plan.spec.problem, kept=None)
    functional = Functional(reduction="sum", variable="M.a", over="final")
    config = replace(plan.spec.config, adjoint=Adjoint(functional=functional, wrt=("u0",)))
    with pytest.raises(UnsupportedError, match=f"adjoint of a plan with {what} observeds"):
        gradient(replace(plan.spec, problem=problem, config=config))
