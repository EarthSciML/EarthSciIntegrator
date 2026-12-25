"""A leaf that locates the switching surfaces of its operators, compared with plain Python.

The operators are written by hand here, so these tests need neither the planner nor the document
compiler. The mode after each step is read from the running program by a callback, because no
record has it.
"""

from collections import Counter
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator import Capacities, UnsupportedError, gradient, replay, run
from earthsci_integrator.clock import build_clock, segment_inputs
from earthsci_integrator.host.replay import Spans
from earthsci_integrator.host.tape import LeafRecord
from earthsci_integrator.operators.interface import DenseLayout, Surfaces, ok
from earthsci_integrator.problem import Problem, StateLayout
from earthsci_integrator.program import switching
from earthsci_integrator.program.carry import initial_carry, record_buffers
from earthsci_integrator.program.context import build_context
from earthsci_integrator.program.forcing import ForcingEpochs
from earthsci_integrator.program.method import Equations
from earthsci_integrator.program.nodes import build_node
from earthsci_integrator.program.segment import build_segment
from earthsci_integrator.schedule import (
    Adjoint,
    Control,
    Domain,
    FrozenOperator,
    Functional,
    LinsolveSpec,
    MacroStep,
    SequenceNode,
)
from hand_built import leaf
from plain_run import spec_of
from plain_switching import CannotGoOn, PlainSurfaces, plain_path

ALONE = MacroStep()
"""No macro step but the run itself."""


class Switching:
    """An operator given by `f(xp, u, t, side)` and its switching functions `g(xp, u, t)`.

    Without shifts each comparison is `g >= 0`, whose zero side is 1, or `g > 0` where `strict`.
    """

    name = "switching"
    depends_on_t = True
    linear_in_u = False
    reads = None

    def __init__(self, f, g, states, surfaces, *, strict=(), state_free=(), name="switching"):
        self.f, self.g, self.name = f, g, name
        self.writes = np.arange(states) if isinstance(states, int) else np.asarray(states)
        self.layout = DenseLayout(self.writes)
        self.zero_side = np.array([-1 if i in strict else 1 for i in range(surfaces)], np.int8)
        self.surfaces = Surfaces(
            slots=np.arange(surfaces),
            zero_side=self.zero_side,
            state_free=np.isin(np.arange(surfaces), state_free),
        )
        self.traces = Counter()

    def sides(self, u, p, t):
        value = self.g(jnp, u, t)
        strict = jnp.asarray(self.zero_side) < 0
        if p.size > 1:  # the problem has one parameter
            value = value - p[1:]
        return jnp.where(jnp.where(strict, value > 0, value >= 0), 1, -1)

    def rhs(self, u, p, t, forcing):
        self.traces["rhs"] += 1
        return ok(self.f(jnp, u, t, self.sides(u, p, t)))

    def jac(self, u, p, t, forcing):
        side = self.sides(u, p, t)
        return ok(jax.jacfwd(lambda u: self.f(jnp, u, t, side))(u)[:, self.writes])

    def ft(self, u, p, t, forcing):
        side = self.sides(u, p, t)
        return ok(jax.jacfwd(lambda t: self.f(jnp, u, t, side))(t))

    def switching(self, u, p, t, forcing):
        self.traces["functions"] += 1
        return ok(self.g(jnp, u, t))

    def plain(self, span, **options):
        """Return the same for plain Python."""
        return PlainSurfaces(
            lambda u, t, side: self.f(np, u, t, np.array(side)),
            lambda u, t: self.g(np, u, t),
            tuple(self.zero_side.tolist()),
            span,
            **options,
        )


def problem_of(operator, u0, *more, tspan=(0.0, 4.0)):
    return Problem(
        name="switching",
        layout=StateLayout.of({f"x{i}": () for i in range(len(u0))}),
        u0=np.array(u0, float),
        param_names=("p0",),
        p=np.array([1.0]),
        tspan=tspan,
        operators={each.name: each for each in (operator, *more)},
        surfaces=operator.surfaces.slots.size,
        explain_surface="number {}".format,
    )


def spec_for(operator, u0, *more, alg="Tsit5", tf=4.0, dt=None, outputs=None, **options):
    control = Control(reltol=1e-6, abstol=1e-8, dt0=options.pop("dt0", None))
    if alg != "Tsit5":
        options |= {"linsolve": LinsolveSpec(kind="dense_lu"), "jacobian": "symbolic"}
    history = options.pop("history", True)
    node = leaf("root", operator.name, alg=alg, dt=None, **{"control": control, **options})
    step = ALONE if dt is None else None
    problem = problem_of(operator, u0, *more, tspan=(0.0, tf))
    return spec_of(problem, node, (0.0, tf), dt, outputs, step=step, history=history)


def steps_of(result):
    records = [record for record in result.tape.records if isinstance(record, LeafRecord)]
    return np.array([step for record in records for step in record.steps])


@pytest.fixture
def modes(monkeypatch):
    """Collect the mode at the start of each invocation and after each accepted step."""
    seen = []

    def collect(taken, side, sliding):
        if taken:
            seen.append((side.tolist(), np.flatnonzero(sliding).tolist()))

    begin, settle = switching.Watcher.begin, switching.Watcher.settle

    def begun(self, *args):
        watch, hindrance = begin(self, *args)
        jax.debug.callback(collect, True, *watch.mode, ordered=True)
        return watch, hindrance

    def settled(self, watch, ending, u, t, advances, moved):
        after = settle(self, watch, ending, u, t, advances, moved)
        jax.debug.callback(collect, advances, *after[0].mode, ordered=True)
        return after

    monkeypatch.setattr(switching.Watcher, "begin", begun)
    monkeypatch.setattr(switching.Watcher, "settle", settled)
    return seen


# Four cells that meet a surface which moves. The first slides along it to the end, the second
# crosses it, the third slides and leaves, and the last does not reach it. A fifth surface is a
# time, and changes what another state does.

RATE = np.array([0.9, 0.7, 0.8, 0.1])
UPPER = np.array([-0.5, 1.0, -1.0, 0.3])
GROWTH = np.array([0.0, 0.0, 0.4, 0.0])


def cells(xp, u, t, side):
    x, y = u[:4], u[4]
    below = RATE * (1.0 + 0.2 * xp.cos(t))
    above = UPPER + GROWTH * t - 0.05 * x
    push = xp.where(side[4] > 0, 0.3, 0.0)
    return xp.concatenate([xp.where(side[:4] < 0, below, above), (x[0] - 0.5 * y + push)[None]])


def distances(xp, u, t):
    surface = 1.0 + 0.1 * xp.sin(0.5 * t)
    return xp.concatenate([u[:4] - surface, xp.asarray(t - 1.3)[None]])


CELLS = Switching(cells, distances, 5, 5, state_free=[4])
START = [0.0, 0.0, 0.0, 0.0, 1.0]


def path_of(operator, u0, stops, **options):
    options = {"reltol": 1e-6, "abstol": 1e-8, **options}
    return plain_path(
        "Tsit5", operator.plain(stops[-1]), np.array(u0, float), 0.0, stops, **options
    )


def test_a_leaf_follows_the_plain_integration(modes):
    """The modes, the steps and the located crossings are the same, and the states agree.

    A rate is a difference of functions near 1 over 5e-5, so rounding gives it an error of about
    1e-11, and so the sliding field. Over 4 time units that is less than 1e-10 in the states.
    """
    stops = [1.0, 2.5, 4.0]
    result = run(spec_for(CELLS, START, outputs=stops, dt0=0.2))
    jax.effects_barrier()
    expected = path_of(CELLS, START, stops, dt0=0.2)
    assert modes == expected.modes
    # One slides to the end, one crosses, one slides and leaves, one is never met.
    assert modes[-1] == ([-1, 1, 1, -1, 1], [0])
    assert any(sliding == [0, 2] for _, sliding in modes)
    assert (expected.located, result.accepted) == (5, len(expected.steps))
    assert result.rejected == expected.rejected
    steps = steps_of(result)
    # Until the first slide the sizes agree as those of any leaf do. After it the error
    # estimates are as small as the rounding above, and the sizes that follow do not agree.
    smooth = [bool(sliding) for _, sliding in modes].index(True)
    np.testing.assert_allclose(steps[:smooth], expected.steps[:smooth], rtol=1e-8)
    ends = np.append(steps[1:, 0], 4.0)
    changes = [k for k in range(len(steps)) if modes[k + 1] != modes[k]]
    assert len(changes) == 5
    planned_ends = np.append([t for t, _ in expected.steps[1:]], 4.0)
    np.testing.assert_allclose(ends[changes], planned_ends[changes], rtol=0, atol=1e-10)
    at = [list(planned_ends).index(stop) for stop in stops]
    np.testing.assert_allclose(
        result.states[1:], [expected.states[k] for k in at], rtol=0, atol=1e-10
    )


# Decisions, on random fields


SURFACES = 4


def table_field(xp, u, t, side):
    """Return a field that every pair of sides changes, with coefficients held in the state."""
    n = SURFACES
    alone, pairs = u[n : n + n * (n + 1)], u[n + n * (n + 1) :]
    alone, pairs = alone.reshape(n, n + 1), pairs.reshape(n, n, n)
    side = xp.asarray(side, float)
    value = alone[:, 0] + alone[:, 1:] @ side + (pairs @ side) @ side
    return xp.concatenate([value, xp.zeros(u.size - n)])


def random_starts(count):
    """Return states that lie on some of the surfaces, and coefficients of their fields.

    A rate is wrong by the rounding of a difference, about 1e-11, and none is as small as that.
    """
    rng = np.random.default_rng(5)
    n = SURFACES
    x = rng.integers(-1, 2, (count, n)) * rng.integers(0, 2, (count, n))
    alone = rng.normal(size=(count, n * (n + 1)))
    # Half of them have surfaces that are independent of each other.
    own = np.zeros((n, n + 1), int)
    own[:, 0], own[np.arange(n), np.arange(n) + 1] = 1, 1
    alone[::2] *= own.ravel()
    pairs = 0.5 * rng.normal(size=(count, n**3)) * (np.arange(count) % 2)[:, None]
    return np.concatenate([x, alone, pairs], axis=1).astype(float)


def located(operator, size):
    """Return the surfaces of a leaf over an operator that advances `size` states."""
    spec = spec_for(operator, np.zeros(size))
    context = build_context(spec)
    surfaces = switching.Switching.of(spec.config.schedule, context)
    equations = Equations(
        operators=(operator,),
        parts=(slice(None),),
        states=slice(None),
        model=jnp.zeros(size),
        parameters=lambda h: jnp.ones(1),
        forcing=ForcingEpochs(()),
    )
    return switching.Located(surfaces, jnp.ones(1), jnp.float64(4.0)), equations


def as_plain(mode, hindrance, k):
    """Return one of many modes, or what is in its way, as the plain functions tell it."""
    obstacle = switching.Obstacle(int(hindrance.obstacle[k]))
    surfaces = int(hindrance.first[k]), int(hindrance.second[k])
    match obstacle:
        case switching.Obstacle.NONE:
            return mode.side[k].tolist(), np.flatnonzero(mode.sliding[k]).tolist()
        case switching.Obstacle.SLIDES:
            return ("slides", surfaces[0])
        case switching.Obstacle.COUPLED:
            return ("coupled", *surfaces)
        case switching.Obstacle.CYCLE:
            return ("cycle",)


def outcome(surfaces, decide):
    try:
        decide()
    except CannotGoOn as why:
        return why.args
    return surfaces.side, surfaces.sliding


@pytest.mark.parametrize("alg", ["Tsit5", "Rodas4"])
def test_random_starts_on_several_surfaces_are_decided_as_in_plain_python(alg):
    states = random_starts(400)
    operator = Switching(
        table_field, lambda xp, u, t: u[:SURFACES], states.shape[1], SURFACES, strict=[1, 2]
    )
    own, equations = located(operator, states.shape[1])
    own = replace(own, surfaces=replace(own.surfaces, can_slide=alg == "Tsit5"))

    def start(u):
        value = own.functions(equations, u, 0.0).value
        return own.start(equations, value, u, jnp.float64(0.0))

    mode, hindrance = jax.jit(jax.vmap(start))(states)
    kinds = Counter()
    for k, u in enumerate(states):
        surfaces = operator.plain(4.0, can_slide=alg == "Tsit5")
        expected = outcome(surfaces, lambda s=surfaces, u=u: s.start(u, 0.0))
        assert as_plain(mode, hindrance, k) == expected, k
        kinds[expected[0] if isinstance(expected[0], str) else bool(expected[1])] += 1
    assert {False, "cycle", "coupled" if alg == "Tsit5" else "slides"} <= kinds.keys()


def test_random_crossings_are_decided_as_in_plain_python():
    """Some surfaces are reached at once, and others are left that the leaf slid along."""
    states = random_starts(400)
    rng = np.random.default_rng(6)
    side = rng.choice([-1, 1], (len(states), SURFACES)).astype(np.int8)
    sliding = rng.random((len(states), SURFACES)) < 0.3
    operator = Switching(table_field, lambda xp, u, t: u[:SURFACES], states.shape[1], SURFACES)
    own, equations = located(operator, states.shape[1])
    # Every monitor starts a step where it can cross.
    before = jnp.ones((3, SURFACES))

    def after(u, side, sliding):
        mode, t = switching.Mode(side, sliding), jnp.float64(0.0)
        end = own.monitors(equations, mode, u, t).value
        mode, monitors, hindrance = own.after(equations, mode, before, end, u, t)
        return mode, monitors, hindrance

    mode, monitors, hindrance = jax.jit(jax.vmap(after))(states, side, sliding)
    kinds = Counter()
    for k, u in enumerate(states):
        surfaces = operator.plain(4.0)
        surfaces.side, surfaces.sliding = side[k].tolist(), np.flatnonzero(sliding[k]).tolist()
        expected = outcome(surfaces, lambda s=surfaces, u=u: s.after([1.0] * 12, u, 0.0))
        assert as_plain(mode, hindrance, k) == expected, k
        if not isinstance(expected[0], str):
            found = np.array(surfaces.monitors(u, 0.0))
            made = np.concatenate([monitors[k][0], monitors[k][1:].T.ravel()])
            np.testing.assert_allclose(made, found, rtol=0, atol=1e-9)
        kinds[expected[0] if isinstance(expected[0], str) else bool(expected[1])] += 1
    assert {False, True, "coupled"} <= kinds.keys()


# One state and one surface at 1


def one_surface(below, above, name="switching", **options):
    """Return x' = `below` where x < 1 and `above` elsewhere, both functions of the time."""

    def field(xp, u, t, side):
        return xp.where(side[:1] < 0, xp.asarray(below(t)), xp.asarray(above(t)))

    return Switching(field, lambda xp, u, t: u[:1] - 1.0, 1, 1, name=name, **options)


def crossing(alg="Tsit5", **options):
    """x' = 0.5 up to x = 1 at t = 2, and then 2, so x(4) = 5."""
    return spec_for(one_surface(lambda t: 0.5, lambda t: 2.0), [0.0], alg=alg, **options)


def sliding(alg="Tsit5", **options):
    """x reaches 1 at t = 1 and stays there."""
    return spec_for(one_surface(lambda t: 1.0, lambda t: -2.0), [0.0], alg=alg, **options)


@pytest.mark.parametrize("alg", ["Tsit5", "BS3", "TRBDF2", "BackwardEuler", "Rodas4", "ROS2"])
def test_every_kind_of_method_ends_a_step_on_the_surface(alg):
    """Each piece is a line, which every method follows up to rounding.

    The step ends within the bracket's width of the surface, 100 units in the last place of the
    time, where the rate changes by 1.5.
    """
    result = run(crossing(alg))
    np.testing.assert_allclose(result.final_state, [5.0], rtol=1e-12)
    t = steps_of(result)[:, 0]
    assert np.min(np.abs(t - 2.0)) <= 200 * np.spacing(2.0)


@pytest.mark.parametrize("alg", ["Tsit5", "TRBDF2", "BackwardEuler"])
def test_methods_that_slide_stay_on_the_surface(alg):
    result = run(sliding(alg, outputs=[0.5, 1.0, 2.0, 4.0]))
    np.testing.assert_allclose(result.states[:, 0], [0.0, 0.5, 1.0, 1.0, 1.0], rtol=0, atol=1e-10)


def test_a_rosenbrock_method_refuses_to_slide():
    with pytest.raises(UnsupportedError, match=r"sliding mode.*number 0.*Rosenbrock") as error:
        run(sliding("Rodas4"))
    assert error.value.node == "root"


def test_two_surfaces_of_which_one_moves_the_other_are_refused_together():
    def field(xp, u, t, side):
        return xp.stack([-0.5 * side[0], -1.0 * side[1]])

    chasing = Switching(field, lambda xp, u, t: xp.stack([u[0] - 1.0, u[1] - u[0]]), 2, 2)
    with pytest.raises(UnsupportedError, match=r"coupled.*number 0 and number 1"):
        run(spec_for(chasing, [0.5, -1.0]))
    # Alone each of them slides.
    apart = Switching(field, lambda xp, u, t: u - 1.0, 2, 2)
    np.testing.assert_allclose(run(spec_for(apart, [0.5, -1.0])).final_state, [1.0, 1.0])


@pytest.mark.parametrize(
    ("strict", "below", "above", "expected"),
    [
        ([], 0.0, 0.0, 1.0),
        ([], -1.0, 1.0, 5.0),  # both leave it, and the comparison as written decides
        ([0], -1.0, 1.0, -3.0),
        ([0], 1.0, 1.0, 5.0),
        ([], -1.0, -1.0, -3.0),
        ([], 1.0, -1.0, 1.0),
    ],
)
def test_a_start_on_the_surface(strict, below, above, expected):
    operator = one_surface(lambda t: below, lambda t: above, strict=strict)
    result = run(spec_for(operator, [1.0]))
    np.testing.assert_allclose(result.final_state, [expected], rtol=0, atol=1e-10)


def test_a_function_that_is_nan_never_switches():
    """No shift changes a comparison with NaN, which is false."""
    operator = Switching(
        lambda xp, u, t, side: xp.where(side > 0, 1.0, -1.0), lambda xp, u, t: u * xp.nan, 1, 1
    )
    np.testing.assert_allclose(run(spec_for(operator, [0.0])).final_state, [-4.0], rtol=1e-14)


def test_the_step_after_a_crossing_may_be_smaller_than_dtmin():
    """The size with which a step ends on a surface is not the controller's."""
    control = Control(reltol=1e-6, abstol=1e-8, dt0=2.0 - 1e-9, dtmin=1e-3)
    result = run(crossing(control=control))
    assert result.succeeded
    assert steps_of(result)[:, 1].min() < 1e-3
    np.testing.assert_allclose(result.final_state, [5.0], rtol=1e-12)


def test_a_frozen_tendency_is_part_of_the_rates_and_has_no_surfaces():
    """Without the frozen tendency of 3 the state would slide, and with it leaves upward at 1.

    The frozen operator compares the same, and is evaluated as written: at 1 it gives 3, and
    below it would give nothing.
    """
    own = one_surface(lambda t: 1.0, lambda t: -2.0)
    frozen = one_surface(lambda t: 0.0, lambda t: 3.0, name="frozen")
    options = {"frozen": (FrozenOperator("frozen"),)}
    result = run(spec_for(own, [1.0], frozen, **options))
    np.testing.assert_allclose(result.final_state, [5.0], rtol=1e-12)
    np.testing.assert_allclose(run(spec_for(own, [1.0])).final_state, [1.0], rtol=1e-10)


def test_a_clipped_state_is_decided_where_the_clip_leaves_it():
    """x falls to 0, where it is clipped, and the surface is just below 0."""

    def field(xp, u, t, side):
        return xp.where(side > 0, -1.0, 100.0)

    operator = Switching(field, lambda xp, u, t: u + 0.1, 1, 1)
    domain = Domain(nonnegative=("x0",), on_violation="clip")
    result = run(spec_for(operator, [1.0], domain=domain))
    assert result.succeeded
    assert 0.0 <= result.final_state[0] < 1e-8


# Programs


def test_neither_crossings_nor_macro_steps_add_to_the_program():
    def switched(rate, tf, **options):
        """x' = 1, and y' changes sign each time that sin(rate x) does."""
        operator = Switching(
            lambda xp, u, t, side: xp.stack([1.0 + 0.0 * t, side[0] * 1.0]),
            lambda xp, u, t: xp.sin(rate * u[:1] + 0.5),
            2,
            1,
        )
        result = run(spec_for(operator, [0.0, 0.0], tf=tf, **options))
        assert result.succeeded
        turns = np.count_nonzero(np.diff(np.sign(np.sin(rate * np.linspace(0, tf, 4001) + 0.5))))
        return operator.traces, result, turns

    few, once, one = switched(1.0, 4.0)
    many, often, more = switched(8.0, 4.0)
    long, longer, most = switched(8.0, 8.0, dt=0.5)
    assert (one, more, most) == (1, 10, 20)
    assert few == many == long
    assert once.compilations == often.compilations == longer.compilations == 1


def lowered(spec):
    """Return the text of a run's program."""
    context = build_context(spec)
    clock = build_clock(spec, context)
    carry = initial_carry(context, spec.problem.u0, spec.problem.p, 0.0)
    sizes = {"recoveries": 0, "samples": 0, "clips": 0, "intervals": 0}
    records = record_buffers(context, carry, steps=8, masks=(), checkpoints=2, **sizes)
    inputs = segment_inputs(clock, context, 0, 1, capacity=1)
    segment = build_segment(build_node(context.config.schedule, context))
    return jax.jit(segment).lower(carry._replace(records=records), inputs).as_text()


def test_a_program_makes_no_host_calls():
    text = lowered(sliding())
    assert "while" in text
    assert "callback" not in text and "infeed" not in text and "outfeed" not in text


def test_only_a_leaf_with_surfaces_that_chooses_its_steps_locates_them():
    operator = one_surface(lambda t: 1.0, lambda t: -2.0)
    plain = one_surface(lambda t: 1.0, lambda t: -2.0)
    plain.surfaces = None
    fixed = {"control": Control()}

    def text(operator, dt):
        problem = replace(problem_of(CELLS, [0.0]), operators={operator.name: operator})
        node = leaf("root", operator.name, alg="Tsit5", dt=dt, **fixed)
        return lowered(spec_of(problem, node, (0.0, 4.0), 1.0, history=True))

    assert text(operator, 0.25) == text(plain, 0.25)
    assert text(operator, None) != text(plain, None)


# Runs again


def test_a_replay_repeats_the_modes(modes):
    spec = spec_for(CELLS, START, outputs=[1.0, 2.5, 4.0])
    result = run(spec)
    jax.effects_barrier()
    taken = [*modes]
    modes.clear()
    again = replay(spec, result.tape)
    jax.effects_barrier()
    assert modes == taken
    assert again.tape == result.tape
    # Two programs, which round the same operations in their own ways.
    np.testing.assert_allclose(again.states, result.states, rtol=1e-12, atol=1e-14)


def test_a_span_that_starts_on_a_surface_repeats_the_run():
    """The mode is decided again at the start of each macro step, and no checkpoint has it."""
    spec = spec_for(CELLS, START, dt=0.5)
    whole = run(spec)
    assert whole.succeeded
    boundary = whole.checkpoints[5]
    t = boundary.t
    assert abs(distances(np, boundary.u, t)[0]) < 1e-10  # it slides here
    for spans in (Spans(spec), Spans(spec, whole.tape)):
        part = spans.run(boundary)
        np.testing.assert_allclose(part.final_state, whole.final_state, rtol=1e-13)
        assert part.accepted == sum(
            record.accepted
            for record in whole.tape.records
            if isinstance(record, LeafRecord) and record.t >= t
        )


def test_a_macro_step_that_is_taken_again_decides_again():
    """The second does not fit the records left, so it is discarded and starts the next call."""
    spec = spec_for(CELLS, START, dt=0.5)
    whole = run(spec)
    most = max(r.accepted for r in whole.tape.records if isinstance(r, LeafRecord))
    options = replace(spec.options, capacities=Capacities(accepted_steps=most + 1))
    again = run(replace(spec, options=options))
    assert again.tape == whole.tape
    np.testing.assert_array_equal(again.final_state, whole.final_state)


def test_a_run_that_fails_returns_the_state_before_the_macro_step():
    control = Control(reltol=1e-6, abstol=1e-8, dt0=0.1, dtmax=0.1, maxiters=8)
    spec = spec_for(CELLS, START, dt=0.5, control=control)
    failed = run(spec)
    assert failed.retcode == "MaxIters"
    assert 0 < failed.final_time < 4.0
    np.testing.assert_array_equal(failed.final_state, failed.checkpoints[-1].u)


def test_surfaces_inside_a_composite_node():
    """Two leaves of a sequence each have their own modes."""
    spec = spec_for(CELLS, START, dt=4.0)
    node = spec.config.schedule
    late = Switching(
        lambda xp, u, t, side: xp.zeros(5), distances, 5, 5, state_free=[4], name="late"
    )
    problem = replace(spec.problem, operators={**spec.problem.operators, "late": late})
    both = SequenceNode(id="both", children=(node, replace(node, id="other", operators=("late",))))
    alone, pair = (
        run(spec),
        run(replace(spec, problem=problem, config=replace(spec.config, schedule=both))),
    )
    np.testing.assert_allclose(pair.final_state, alone.final_state, rtol=1e-13)


def test_the_adjoint_is_refused():
    spec = crossing()
    functional = Functional(reduction="sum", variable="x0", over="final")
    adjoint = Adjoint(functional=functional, wrt=("u0",))
    with pytest.raises(UnsupportedError, match="adjoint of a leaf that locates") as error:
        gradient(replace(spec, config=replace(spec.config, adjoint=adjoint)))
    assert error.value.node == "root"
