"""Data that changes, under step limits, chosen substeps and `every` nodes, and in what a leaf
holds during a step, against the plain-Python walk.

The problems are those of the tests without data, made to read some by `fed_terms`. Plain Python
takes the record of the start of each step, map and limit. The tolerances are those of the
same schedules without data: 1e-12 at given steps, and 1e-9 for states and 1e-6 for times where
an error estimate gives the sizes.
"""

from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator import ConfigError, UnsupportedError, run
from earthsci_integrator.operators.interface import MapEvaluation, no_document_fault, ok
from earthsci_integrator.schedule import (
    Control,
    FrozenOperator,
    MacroStep,
    MapNode,
    MaximumLimit,
    StrangNode,
    SubcycleNode,
)
from fed_terms import FedData, fed
from hand_built import leaf
from interval_problem import LIMITS, MAPS, OPERATORS, leaf_of, problem
from plain_run import spec_of
from plain_schedule import HeldTerm, PlainMap, PlainSchedule, assert_same_run
from regime_problem import located
from test_chosen_intervals import ADJUST, COURANT, GROWTH, RELAX, compared, every, sequence
from test_step_doubling import CLOSE, doubled
from test_step_start import CONTENTS, DENSE, TIGHT
from test_step_start import problem as holding_problem

HOUR, GAIN_TIMES = 0.5, (0.0, 0.25, 0.75)
"""The rate changes at 0.5 and at the end of the run, at 1."""
CHANGES = [0.25, 0.5, 0.75, 1.0]
HIT = ("forcing_refresh", "output")
LIMITED = MacroStep(limits=(COURANT, MaximumLimit(0.08), GROWTH), hit=HIT)


class FedMap:
    """A `MapFormula` whose new values are scaled by the rate and shifted by the gain."""

    param_writes = np.empty(0, int)

    def __init__(self, base, data):
        self.name, self.writes, self.formula, self.data = base.name, base.writes, base.formula, data

    def value(self, xp, u, p, t, dt, rate, gain):
        return self.formula(xp, u, p, t, dt) * (0.9 + 0.1 * rate) + 0.02 * gain

    def apply(self, u, p, t, dt, forcing):
        value = self.value(jnp, u, p, t, dt, *self.data.read(t, forcing))
        return MapEvaluation(value, jnp.empty(0), jnp.empty(0, jnp.uint8), no_document_fault())

    def plain(self):
        data = self.data
        return PlainMap(
            self.writes,
            lambda u, p, t, dt: self.value(np, u, p, t, dt, data.rate(t), data.gain()),
        )


class FedLimit:
    """A `LimitFormula` times the rate and a factor of the gain, which is not below -0.3."""

    def __init__(self, base, data):
        self.formula, self.data = base.formula, data

    def value(self, u, p, t, forcing):
        rate, gain = self.data.read(t, forcing)
        return ok((self.formula(jnp, u, p, t) * rate * (1.0 + gain)).reshape(1))

    def plain(self, u, p, t):
        return self.formula(np, u, p, t) * self.data.rate(t) * (1.0 + self.data.gain())


class PlainWithData(PlainSchedule):
    """The plain walk, which tells the data the time of the record to take."""

    def __init__(self, spec, data, **options):
        maps, limits = spec.problem.maps, spec.problem.limits
        super().__init__(
            spec.problem,
            spec.config,
            maps={name: each.plain() for name, each in maps.items()},
            limits={name: each.plain for name, each in limits.items()},
            **options,
        )
        self.data = data

    def reads_at(self, t):
        self.data.start = t


def fed_spec(node, step, *more, outputs=(0.3, 1.0)):
    """Return a run, and the plain walk of it. `more` are operators to add to the problem."""
    data = FedData(HOUR, GAIN_TIMES)
    made = problem(
        operators={term.name: fed(term, data) for term in (*OPERATORS, *more)},
        maps={each.name: FedMap(each, data) for each in MAPS},
        limits={name: FedLimit(each, data) for name, each in LIMITS.items()},
        forcing=data.buffers(),
    )
    spec = spec_of(made, node, (0.0, 1.0), None, list(outputs), step=step, history=True)
    np.testing.assert_allclose(spec.forcing_times, CHANGES)
    return spec, PlainWithData(spec, data)


@pytest.mark.parametrize("alg", ["Heun", "ROS2", "TRBDF2"])
def test_limited_macro_steps(alg):
    """Limits, a leaf and maps, those of an `every` node too. Each change ends a macro step."""
    maps = sequence(ADJUST, replace(RELAX, id="later"), node_id="maps")
    node = sequence(leaf_of("own", alg), every(maps, 0.3, 0.05), RELAX)
    spec, plain = fed_spec(node, LIMITED)
    result = compared(spec, plain=plain)
    ends = [checkpoint.t for checkpoint in result.checkpoints]
    assert set(CHANGES) <= set(ends)


def test_limited_macro_steps_of_one_leaf():
    """The root leaf lands on stops inside its macro steps, but limits leave none there."""
    spec, plain = fed_spec(leaf_of("root", "Tsit5", dt=0.03), LIMITED)
    compared(spec, plain=plain)


def test_data_that_cannot_be_read_under_step_limits():
    """The host does not know which macro step reaches the change at 0.5, whose rate that step
    needs. So the run ends at the stop before, and none of the macro steps after it are taken."""

    def gone(number):
        if number == 1:
            raise OSError("the disk is gone")
        return np.array([1.0, 1.4])

    spec, _ = fed_spec(sequence(leaf_of("own", "Heun")), LIMITED)
    rate, gain = spec.problem.forcing
    problem = replace(spec.problem, forcing=(replace(rate, read=gone), gain))
    result = run(replace(spec, problem=problem))
    assert (result.retcode, result.final_time) == ("Failure", 0.3)
    assert "'rate' from memory at t = 0.5: the disk is gone" in result.failure.message
    assert result.failure.macro_step == len(result.checkpoints) - 1


@pytest.mark.parametrize("dt", [0.02, None])
def test_a_limited_subcycle_that_ends_where_data_changes(dt):
    options = {"control": Control(reltol=1e-4, abstol=1e-6)} if dt is None else {}
    child = sequence(leaf_of("own", "ROS2", dt=dt, **options), RELAX, node_id="child")
    parts = SubcycleNode(id="parts", child=child, limits=(COURANT, GROWTH))
    node = StrangNode(id="root", children=(leaf_of("slow", "Heun", "feed"), parts))
    spec, plain = fed_spec(node, MacroStep(dt=0.25, hit=HIT), outputs=(0.5, 1.0))
    result = compared(spec, plain=plain, **(CLOSE if dt is None else {}))
    assert len(result.tape.records) > 4 * 5  # more than one substep in each macro step


@pytest.mark.parametrize(
    ("alg", "dt", "reltol", "limits"),
    [
        ("Heun", "step", 1e-2, ()),
        ("Heun", "step", 1e-2, (GROWTH,)),
        ("ROS2", 0.1, 3e-3, ()),
        ("BS3", None, 3e-3, ()),
    ],
)
def test_a_trial_that_ends_where_data_changes_and_is_rejected(alg, dt, reltol, limits):
    """`late` acts for a short time around 0.2 and every 0.25 after it. The pairs of substeps
    have grown by then, and the one that would end the interval is too long."""
    late = HeldTerm(
        "late",
        np.array([0]),
        lambda xp, u, p, t, o: -9 * u[:1] * xp.exp(8 * (xp.cos(8 * np.pi * (t - 0.2)) - 1)),
    )
    child = leaf_of(
        "own", alg, "late", "feed", "main", dt=dt, control=Control(reltol=1e-3, abstol=1e-4),
        frozen=(FrozenOperator("plain", 0.2),),
    )  # fmt: skip
    parts = doubled(child, reltol=reltol, abstol=reltol / 10, limits=limits)
    step = MacroStep(dt=0.25, hit=HIT)
    spec, plain = fed_spec(sequence(parts, RELAX), step, late, outputs=(0.5, 1.0))
    compared(spec, plain=plain, **CLOSE)
    assert any(error > 1 and end in CHANGES for _, end, error in plain.trials)


def held_spec(node, macro_dt):
    """Return a run of the problem whose operators hold observeds, made to read data."""
    data, base = FedData(HOUR, GAIN_TIMES), holding_problem()
    operators = {name: fed(term, data) for name, term in base.operators.items()}
    made = replace(base, operators=operators, forcing=data.buffers())
    step = MacroStep(dt=macro_dt, hit=HIT)
    spec = spec_of(made, node, (0.0, 1.0), None, [0.5, 1.0], step=step, history=True)
    return spec, PlainWithData(spec, data)


def holding(node_id, alg, content, **options):
    if alg != "Tsit5":
        options["linsolve"] = DENSE
    return leaf(node_id, "main", "plain", alg=alg, **{**CONTENTS[content], **options})


@pytest.mark.parametrize("content", CONTENTS)
@pytest.mark.parametrize("alg", ["Tsit5", "ROS2", "TRBDF2"])
def test_what_a_leaf_holds_is_of_the_start_of_the_step(alg, content):
    """An observed that is held and a frozen operator are evaluated with the data of the step's
    start, and so is a stage at its end for data of one record. A frozen operator with a period
    keeps its tendency when the data changes, until it fires."""
    node = sequence(holding("own", alg, content, dt=0.04, control=TIGHT))
    spec, plain = held_spec(node, 0.25)
    result = run(spec)
    states = plain.run(0.0, 1.0, [0.5, 1.0])
    assert_same_run(result, plain, state_rtol=1e-12)
    np.testing.assert_allclose(result.states[1:], states, rtol=1e-12)


@pytest.mark.parametrize("content", CONTENTS)
def test_what_a_leaf_holds_when_data_changes_inside_the_macro_step(content):
    """The leaf lands on each change. Its steps are those of macro steps that end there, unless
    a parameter has the size of the macro step."""
    node = holding("root", "ROS2", content, dt=0.04, control=TIGHT)
    spec, _ = held_spec(node, 1.0)
    _, plain = held_spec(node, 0.25)
    states = plain.run(0.0, 1.0, [0.5, 1.0])
    np.testing.assert_allclose(run(spec).states[1:], states, rtol=1e-12)


# `every` nodes


class Unforced(HeldTerm):
    buffers = frozenset()
    """The numbers of the data it reads."""


def test_a_node_that_catches_up_across_a_change():
    """The leaf's steps would cross the change at 0.25, or later ones."""
    late = every(leaf_of("own", "Heun"), 0.3)
    reason = r"data that changes in the interval of an every node.*'own'"
    for step in (MacroStep(dt=0.05, hit=HIT), LIMITED):
        with pytest.raises(UnsupportedError, match=reason):
            run(fed_spec(sequence(late), step)[0])


def test_a_node_that_does_not_catch_up_across_a_change():
    """It fires in the macro step before each change, so its intervals end there."""
    node = sequence(every(leaf_of("own", "Heun"), 0.25, 0.21), RELAX)
    spec, plain = fed_spec(node, MacroStep(dt=0.05, hit=HIT), outputs=(0.5, 1.0))
    compared(spec, plain=plain)


@pytest.mark.parametrize("step", [MacroStep(dt=0.05, hit=HIT), LIMITED], ids=["fixed", "limited"])
def test_a_node_that_reads_no_data_catches_up(step):
    """The operator says which buffers it reads. The leaf that reads data runs in every step."""
    late = every(leaf_of("own", "Heun", "slowly", dt=0.04), 0.3)
    node = sequence(late, leaf_of("other", "Heun", "feed"))
    spec, plain = fed_spec(node, step)
    slowly = Unforced("slowly", np.array([0]), lambda xp, u, p, t, o: -0.3 * u[:1] * (1 + t))
    operators = {**spec.problem.operators, "slowly": slowly}
    spec = replace(spec, problem=replace(spec.problem, operators=operators))
    plain = PlainWithData(spec, plain.data)
    compared(spec, plain=plain)


def test_switching_functions_that_read_data():
    """The regimes are evaluated from the start of the interval, across the change."""
    node, switching = located(leaf_of("own", "Heun", "slowly"), hold=())
    slowly = Unforced("slowly", np.array([0]), lambda xp, u, p, t, o: -0.3 * u[:1] * (1 + t))
    spec, _ = fed_spec(sequence(every(node, 0.3)), LIMITED, slowly)
    operators = {**spec.problem.operators, "slowly": slowly}
    changed = replace(spec.problem, operators=operators, switching={node.id: switching})
    reason = r"data that changes in the interval of an every node.*'trials'"
    with pytest.raises(UnsupportedError, match=reason):
        run(replace(spec, problem=changed))


def test_several_leaves_and_a_change_inside_the_macro_step():
    node = sequence(leaf_of("one", "Heun"), leaf_of("two", "Heun"))
    with pytest.raises(ConfigError, match=r"the stop at 0\.25 is not on a boundary"):
        run(fed_spec(node, MacroStep(dt=0.1, hit=HIT))[0])


def test_a_map_with_steps_of_its_own_size():
    """A map of an `every` node is evaluated in the macro step, however long its interval is."""
    node = sequence(every(MapNode(id="mixing", operator="mixing"), 0.4), leaf_of("own", "Heun"))
    spec, plain = fed_spec(node, MacroStep(dt=0.05, hit=HIT), outputs=(0.5, 1.0))
    compared(spec, plain=plain)
