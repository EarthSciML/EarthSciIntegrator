"""Gradients of plans, whose derivatives come from the documents that the planner derived.

The references are the same runs on hand-written operators, tangents of the replay, central
differences, and the same plan with a dense matrix. A plan is made for each test.
"""

import json
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from differentiated_plans import (
    ALL,
    CONFORMANCE,
    CONTROL,
    FIXTURES,
    GLOBAL,
    STRUCTURED,
    Pair,
    adjoint,
    make_plan,
    structured_plan,
    toy_config,
)
from earthsci_integrator import ConfigError, UnsupportedError, gradient, load_plan, run
from earthsci_integrator.adjoint import prepare, sweep
from earthsci_integrator.conformance.adjoint_checks import (
    dot_product_mismatch,
    finite_difference_error,
)
from earthsci_integrator.host.replay import clock_of_run
from earthsci_integrator.operators.documents import BoundDocument, _initial_names
from earthsci_integrator.problem import DataOptions
from plain_adjoint import differs
from planner import needs_compiler, needs_planner

pytestmark = [needs_compiler, needs_planner]

EPSILONS = (1e-3, 1e-4, 1e-5)
DENSE = {"linsolve": "dense_lu", "jacobian": "symbolic"}


def assert_right(spec, made):
    """Check the dot-product identity at the bound of spec/adjoint.md §7.1, and central
    differences, whose best of three sizes has an error below 1e-6 (§7.2)."""
    mismatch = dot_product_mismatch(spec, made)
    assert max(mismatch.macro_step, mismatch.whole_run) <= 1e-12
    error = finite_difference_error(spec, made, EPSILONS)
    assert error.smallest <= 1e-6, error


def assert_pair_agrees(pair, rtol):
    made, expected = gradient(pair.planned), gradient(pair.written)
    assert abs(made.functional - expected.functional) <= rtol * abs(expected.functional)
    assert differs(made.u0[pair.states], expected.u0) <= rtol
    assert differs(made.p[pair.parameters], expected.p) <= rtol
    # What only the plan has as a parameter is one of the hand-written operator's constants.
    return made


# Against hand-written operators

FIXED = 1e-10
"""The two evaluate the same formulas in another order at the same steps. Newton's method stops
at iterates that differ by rounding times the condition number of its matrix."""
CHOSEN = 1e-8
"""The rounding of the error estimates also changes the sizes of the steps, and the gradient with
them by the error of the method, whose relative tolerance this is."""

METHODS = {
    "Tsit5": {},
    "Rosenbrock23": DENSE,
    "Rodas4": DENSE,
    "Kvaerno3": DENSE,
    "BackwardEuler": DENSE,
    "Theta": {**DENSE, "theta": 0.55},
    "IMEXEuler": {**DENSE, "imex": {"implicit": "oscillator"}},
}
NO_INTEGRAL = ("IMEXEuler", "time")


def one_leaf(alg, chosen):
    node = {"leaf": "oscillator", "alg": alg, **METHODS[alg]}
    if chosen:
        return {**node, "control": CONTROL}
    return {**node, "dt": 0.05, "control": {"reltol": 1e-10, "abstol": 1e-12, **GLOBAL}}


@pytest.mark.parametrize(
    ("alg", "over"),
    # No implicit-explicit step integrates a functional.
    [(alg, over) for alg in METHODS for over in ("final", "time") if (alg, over) != NO_INTEGRAL],
)
def test_fixed_steps(alg, over, tmp_path):
    node = one_leaf(alg, chosen=False)
    step = {"dt": 0.25}
    pair = Pair(tmp_path, "van_der_pol/nonstiff", node, "y", over, end=0.5, step=step)
    made = assert_pair_agrees(pair, FIXED)
    if over == "time" or alg == "IMEXEuler":
        assert_right(pair.planned, made)


@pytest.mark.parametrize("over", ["final", "time"])
@pytest.mark.parametrize("alg", ["Tsit5", "Rosenbrock23", "Rodas4", "Kvaerno3"])
def test_steps_that_the_leaf_chose(alg, over, tmp_path):
    node = one_leaf(alg, chosen=True)
    pair = Pair(tmp_path, "van_der_pol/nonstiff", node, "y", over, end=0.5, step={"dt": 0.25})
    made = assert_pair_agrees(pair, CHOSEN)
    if over == "final":
        assert_right(pair.planned, made)


@pytest.mark.parametrize("alg", ["Rodas4", "Rosenbrock23", "Tsit5"])
def test_an_operator_that_depends_on_time(alg, tmp_path):
    """A Rosenbrock method then reads the partial time derivative too."""
    node = {"leaf": "decay", "alg": alg, "dt": 0.1, "control": GLOBAL, **METHODS[alg]}
    pair = Pair(tmp_path, "forced_decay", node, "u", end=1.0, step={"dt": 0.5})
    assert_right(pair.planned, assert_pair_agrees(pair, 1e-12))


TRANSPORT = {"leaf": "transport", "alg": "SSPRK33", "dt": "step", "control": GLOBAL}
REACTION = {
    "leaf": "reaction",
    "alg": "Rodas4",
    "linsolve": {"block_lu": {}},
    "jacobian": "symbolic",
    "dt": "step",
    "control": GLOBAL,
}
SCHEDULES = {
    "sequence": {"sequence": [TRANSPORT, REACTION]},
    "strang": {"strang": [TRANSPORT, REACTION]},
    "subcycle": {"sequence": [{"subcycle": TRANSPORT, "n": 3}, REACTION]},
    "subcycle in strang": {"strang": [{"subcycle": TRANSPORT, "n": 2}, REACTION]},
    "one leaf": {**REACTION, "leaf": ["transport", "reaction"], "linsolve": "dense_lu"},
}


@pytest.mark.parametrize("schedule", SCHEDULES)
def test_composites(schedule, tmp_path):
    node = SCHEDULES[schedule]
    pair = Pair(tmp_path, "advection_reaction", node, "B", end=0.05, step={"dt": 0.01})
    made = assert_pair_agrees(pair, 1e-12)
    if schedule != "one leaf":
        assert_right(pair.planned, made)


# Matrices stored by columns and cells


@pytest.mark.parametrize("name", STRUCTURED)
def test_the_storage_of_the_matrix_does_not_change_the_gradient(name, tmp_path):
    """The transposed systems are solved in the storage of the plan and with a dense matrix.

    Their condition numbers are below 1e3, so the solutions agree to 1e-12 or so in each of some
    hundred steps.
    """
    stored = structured_plan(tmp_path / "own", name).spec
    dense = structured_plan(tmp_path / "dense", name, "dense_lu").spec
    made, expected = gradient(stored), gradient(dense)
    assert differs(made.u0, expected.u0) <= 1e-9
    if expected.p is not None:
        # A state can depend on a parameter by less than any other number of the run.
        largest = max(np.max(np.abs(expected.p)), 1e-12)
        assert np.max(np.abs(made.p - expected.p)) <= 1e-9 * largest
    mismatch = dot_product_mismatch(stored, made)
    assert max(mismatch.macro_step, mismatch.whole_run) <= 1e-12


# What the programs are


def advection_plan(directory, *, dt=0.01, cells=64, **checkpoint):
    """Return a plan of the advected reaction on a grid of any size."""
    node = SCHEDULES["strang"]
    wanted = adjoint("Reaction.B", **({"checkpoint": checkpoint} if checkpoint else {}))
    config = toy_config("advection_reaction", node, wanted, end=0.08, step={"dt": dt})
    text = (CONFORMANCE / "toys/advection_reaction.esm").read_text()
    directory.mkdir(parents=True, exist_ok=True)
    model = directory / "model.esm"
    model.write_text(re.sub(r"\b64\b", str(cells), text))
    return load_plan(make_plan(directory, {**config, "model": str(model)}), adjoint=wanted)


def recorded_programs(monkeypatch, plan):
    """Take a gradient. Return it, the lowered text of each program of its reverse sweep, and how
    often the documents were traced for them.

    A program runs with every transfer to or from the host forbidden.
    """
    texts, traced = [], []
    compile_segment, call = sweep.compile_segment, BoundDocument.__call__

    def recording(segment, carry, inputs, **options):
        program = compile_segment(segment, carry, inputs, **options)
        count = len(traced)
        texts.append(jax.jit(segment).lower(carry, inputs).as_text(debug_info=True))
        del traced[count:]

        def guarded(*arguments):
            with jax.transfer_guard("disallow_explicit"):
                return program(*arguments)

        return guarded

    def tracing(document, *arguments):
        traced.append(document.path)
        return call(document, *arguments)

    spec, reverse, *_ = prepare(plan)
    forward = run(spec)
    monkeypatch.setattr(sweep, "compile_segment", recording)
    monkeypatch.setattr(BoundDocument, "__call__", tracing)
    made = reverse.run(clock_of_run(spec, forward.tape), forward.checkpoints)
    assert reverse.compilations == len(texts) == 2
    return made, texts, len(traced), len(reverse.spans)


def test_the_programs_do_not_depend_on_the_length_of_the_run(tmp_path, monkeypatch):
    """Neither do the traces of the documents, with one span or several."""
    found, spans = set(), set()
    for number, (dt, every) in enumerate([(0.02, 1), (0.01, 1), (0.01, 3), (0.0025, 4)]):
        with monkeypatch.context() as patch:
            # So that the length of a span is not chosen by the memory.
            plan = advection_plan(tmp_path / str(number), dt=dt, every=every)
            patch.setattr(sweep, "_MOST_BYTES", 200_000)
            _, texts, traced, count = recorded_programs(patch, plan)
            found.add((*(text.count(" = ") for text in texts), traced))
            spans.add(count)
    assert len(spans) > 1
    assert len(found) == 1


def test_the_programs_do_not_grow_with_the_grid(tmp_path, monkeypatch):
    """Nor do they hold a constant for each cell."""
    sizes = set()
    for cells in (64, 192):
        with monkeypatch.context() as patch:
            plan = advection_plan(tmp_path / str(cells), cells=cells)
            _, (_, reverse), *_ = recorded_programs(patch, plan)
            sizes.add(reverse.count(" = "))
            # JAX passes the large ones as arguments of the program.
            constants = [
                *re.findall(r'constant dense<["\[].*?> : tensor<([0-9x]*)x[a-z]', reverse),
                *re.findall(r"tensor<([0-9x]*)x[a-z]\w*> \{jax\.const = true", reverse),
            ]
            elements = [np.prod([*map(int, each.split("x"))]) for each in constants]
            # One number for all elements of an array is not such a constant. The only other one
            # is the weight of each state in the functional.
            *others, largest = sorted(elements)
            assert largest == 2 * cells and max(others) < 64
    assert len(sizes) == 1


DERIVED_BY_JAX = re.compile(r"\b(jvp|vjp|transpose|linearize)\(")
"""How JAX names, in the location of an operation, the transformation that made it."""


def test_no_derivative_is_made_by_jax(tmp_path, monkeypatch):
    """In two ways: the transformations raise when they are called, and no operation of the
    lowered programs comes from one. The second is first seen to find those that do."""

    def value(x):
        return jnp.sum(jnp.sin(x) ** 2)

    text = jax.jit(jax.grad(value)).lower(jnp.ones(3)).as_text(debug_info=True)
    assert DERIVED_BY_JAX.search(text)

    def refused(*arguments, **options):
        raise AssertionError("JAX was asked for a derivative")

    plan = advection_plan(tmp_path)
    for name in ("grad", "value_and_grad", "vjp", "jvp", "linearize", "jacfwd", "jacrev"):
        monkeypatch.setattr(jax, name, refused)
    _, texts, *_ = recorded_programs(monkeypatch, plan)
    for text in texts:
        assert "loc(" in text
        assert not DERIVED_BY_JAX.search(text)


# What a plan and its caller say of the adjoint


def oscillator_plan(directory, wanted, node=None, **config):
    node = node or one_leaf("Tsit5", chosen=False)
    made = toy_config("van_der_pol/nonstiff", node, wanted, end=0.5, step={"dt": 0.25})
    return make_plan(directory, {key: x for key, x in {**made, **config}.items() if x is not None})


def test_a_caller_names_the_functional(tmp_path):
    """A plan made for one gradient serves another functional, and fewer of its parameters."""
    directory = oscillator_plan(tmp_path, adjoint("Oscillator.y"))
    with pytest.raises(ConfigError, match="has no adjoint, which names the functional"):
        gradient(load_plan(directory))
    whole = gradient(load_plan(directory, adjoint=adjoint("Oscillator.y", "time")))
    state = gradient(load_plan(directory, adjoint=adjoint("Oscillator.y", "time", ["u0"])))
    np.testing.assert_array_equal(state.u0, whole.u0)
    assert state.p is None
    with pytest.raises(ConfigError, match="adjoint: at '/functional'"):
        load_plan(directory, adjoint={"functional": {"sum": "Oscillator.y"}, "wrt": ["u0"]})


@pytest.mark.parametrize("alg", ["Tsit5", "Kvaerno3"])
def test_a_plan_made_without_an_adjoint(alg, tmp_path):
    """It has the Jacobian, which is all that the gradient by the state needs."""
    node = one_leaf(alg, chosen=False)
    directory = oscillator_plan(tmp_path / "without", None, node, adjoint=None)
    wanted = adjoint("Oscillator.y", wrt=["u0"])
    made = gradient(load_plan(directory, adjoint=wanted))
    other = oscillator_plan(tmp_path / "with", adjoint("Oscillator.y"), node)
    # an explicit step's plan with an adjoint has a document of the product instead
    np.testing.assert_allclose(
        made.u0, gradient(load_plan(other, adjoint=wanted)).u0, rtol=1e-14, atol=0
    )
    with pytest.raises(UnsupportedError, match=r"operator 'oscillator', which has no vjp_p.*root"):
        gradient(load_plan(directory, adjoint=adjoint("Oscillator.y")))


LINEARIZED = {**one_leaf("BackwardEuler", chosen=False), "implicit_solve": "linearized"}


@pytest.mark.parametrize(
    "node", [one_leaf("Rodas4", chosen=False), LINEARIZED], ids=["Rodas4", "linearized"]
)
def test_steps_that_need_the_second_products(node, tmp_path):
    directory = oscillator_plan(tmp_path, None, node, adjoint=None)
    with pytest.raises(UnsupportedError, match="operator 'oscillator', which has no hess_u"):
        gradient(load_plan(directory, adjoint=adjoint("Oscillator.y", wrt=["u0"])))


def test_linearized_implicit_steps(tmp_path):
    """The planner derives the second products for them too, as spec/plan.md §6.6 says."""
    wanted = adjoint("Oscillator.y")
    plan = load_plan(oscillator_plan(tmp_path / "nonlinear", wanted, LINEARIZED), adjoint=wanted)
    assert_right(plan.spec, gradient(plan))
    wanted, node = adjoint("Decay.u"), {**LINEARIZED, "leaf": "decay"}
    config = toy_config("forced_decay", node, wanted, end=0.5, step={"dt": 0.25})
    plan = load_plan(make_plan(tmp_path / "linear", config), adjoint=wanted)
    assert_right(plan.spec, gradient(plan))


def test_a_parameter_that_the_plan_was_not_made_for(tmp_path):
    wanted = adjoint("Reaction.B", wrt=["params:Reaction.k1"])
    config = toy_config(
        "advection_reaction", SCHEDULES["sequence"], wanted, end=0.02, step={"dt": 0.01}
    )
    directory = make_plan(tmp_path, config)
    made = gradient(load_plan(directory, adjoint=wanted))
    assert np.isfinite(made.p).sum() == 1 and made.u0 is None
    message = (
        "'root.0'.*operator 'transport': parameter 'Reaction.k2' is outside the plan's adjoint "
        "parameter axis"
    )
    with pytest.raises(ConfigError, match=message):
        gradient(load_plan(directory, adjoint=adjoint("Reaction.B", wrt=["params:Reaction.*"])))


def test_initial_parameter_through_pointwise_observeds():
    equations = [
        {"lhs": {"op": "ic", "args": ["M.u"]}, "rhs": "M.a"},
        {"lhs": {"op": "index", "args": ["M.a", 1]}, "rhs": {"op": "index", "args": ["M.b", 1]}},
        {
            "lhs": {
                "op": "faq",
                "args": [],
                "ranges": {"i": [1, 3]},
                "output_idx": ["i"],
                "expr": {"op": "index", "args": ["M.b", "i"]},
            },
            "rhs": "M.c",
        },
    ]
    assert "M.c" in _initial_names({"models": {"M": {"equations": equations}}})


def test_nested_initial_parameter_gradient_is_refused(tmp_path):
    model = json.loads((CONFORMANCE / "toys/forced_decay.esm").read_text())
    decay = model["models"]["Decay"]
    decay["equations"].append({"lhs": {"op": "ic", "args": ["u"]}, "rhs": "k"})
    model["models"] = {"Parent": {"variables": {}, "equations": [], "subsystems": {"Decay": decay}}}
    path = tmp_path / "model.esm"
    path.write_text(json.dumps(model))
    wanted = adjoint("Parent.Decay.u", wrt=["params:Parent.Decay.k"])
    node = {"leaf": "decay", "alg": "Tsit5", "control": CONTROL}
    config = toy_config("forced_decay", node, wanted, end=1.0, step={"dt": 0.1})
    config["model"] = str(path)
    config["operators"]["decay"]["select"]["components"] = "Parent"
    plan = load_plan(make_plan(tmp_path, config), adjoint=wanted)
    with pytest.raises(
        UnsupportedError, match=r"'Parent\.Decay\.k', which the initial state depends on"
    ):
        gradient(plan)


INITIAL = FIXTURES / "initial_condition"


def test_a_parameter_that_the_initial_state_depends_on():
    def loaded(*wrt):
        wanted = adjoint("Decay.u", wrt=list(wrt))
        data = DataOptions(model=INITIAL / "model.esm")
        return load_plan(INITIAL / "auto.golden", data=data, adjoint=wanted)

    plan = loaded("u0", "params:Decay.c")
    assert plan.spec.problem.initial_parameters == {"Decay.c"}
    with pytest.raises(UnsupportedError, match=r"'Decay\.c', which the initial state depends on"):
        gradient(plan)
    by_state = gradient(loaded("u0"))
    assert by_state.p is None
    # From a state that the caller gives, the parameter acts through the steps alone.
    made = gradient(plan, u0=2 * plan.spec.problem.u0)
    assert made.u0 is not None and np.isfinite(made.p).sum() == 1


def with_schedule_of_checkpoints(directory, **schedule):
    plan = json.loads((directory / "plan.json").read_text())
    assert plan["checkpoint_schedule"] == {"kind": "all", "macro_steps": 0}
    (directory / "plan.json").write_text(json.dumps({**plan, "checkpoint_schedule": schedule}))


def test_the_checkpoints_that_a_plan_asks_for(tmp_path):
    wanted = adjoint("Oscillator.y", checkpoint={"every": 2})
    directory = oscillator_plan(tmp_path, wanted, step={"dt": 0.05})
    plain = gradient(load_plan(directory, adjoint=wanted))
    assert [c.macro_index for c in plain.run.checkpoints] == [0, 2, 4, 6, 8, 10]
    with_schedule_of_checkpoints(directory, kind="all", macro_steps=4)
    made = gradient(load_plan(directory, adjoint=wanted))
    assert [c.macro_index for c in made.run.checkpoints] == [0, 4, 8, 10]
    assert differs(made.u0, plain.u0) <= 1e-14
    assert differs(made.p, plain.p) <= 1e-14


@pytest.mark.parametrize("kind", ["revolve", "multilevel"])
def test_other_schedules_of_checkpoints_are_refused(kind, tmp_path):
    wanted = adjoint("Oscillator.y")
    directory = oscillator_plan(tmp_path, wanted)
    with_schedule_of_checkpoints(directory, kind=kind, macro_steps=2, snapshots=1)
    with pytest.raises(UnsupportedError, match=f"checkpoint.schedule '{kind}'"):
        gradient(load_plan(directory, adjoint=wanted))


def test_a_map_of_a_plan_is_refused():
    """The planner derives nothing from its formulas, and plans no gradient through one."""
    directory = CONFORMANCE / "plans/fixtures/toy_source_decay_map/map.golden"
    plan = load_plan(directory)
    variable = plan.spec.problem.layout.variables[0].name
    with pytest.raises(UnsupportedError, match=r"map .*, which has no map_vjp"):
        gradient(load_plan(directory, adjoint=adjoint(variable, wrt=["u0"])))


@pytest.mark.parametrize("wrt", ["fields:Reaction.s", "forcing:Reaction.s"])
def test_gridded_inputs_are_refused(wrt, tmp_path):
    directory = oscillator_plan(tmp_path, adjoint("Oscillator.y"))
    with pytest.raises(UnsupportedError, match=f"with respect to '{wrt}'"):
        gradient(load_plan(directory, adjoint=adjoint("Oscillator.y", wrt=[*ALL, wrt])))
