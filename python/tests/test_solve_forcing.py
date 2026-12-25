"""Solve nodes whose equations read data that changes, against the plain-Python walk.

The unknowns z follow two states x that leaves advance. The residual, its Jacobian, a bound, what a
Picard iteration freezes and what a solve evaluates once all read the data of `fed_terms`. Plain
Python takes the data of the start of the node's interval, where the whole solve is evaluated.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType

import jax.numpy as jnp
import numpy as np
import pytest

import plain_solve as plain
from earthsci_integrator import ConfigError, UnsupportedError, run
from earthsci_integrator.host.tape import SolveRecord, SubcycleRecord
from earthsci_integrator.operators.interface import (
    AlgebraicEquations,
    DenseLayout,
    FrozenSamples,
    Samples,
    no_document_fault,
    ok,
)
from earthsci_integrator.schedule import (
    LinsolveSpec,
    MacroStep,
    MapNode,
    Newton,
    ObservedLimit,
    Picard,
    SubcycleNode,
    SubcycleTolerance,
)
from fed_terms import FedData, fed
from hand_built import leaf
from interval_problem import LimitFormula, MapFormula
from plain_run import spec_of
from plain_schedule import HeldTerm
from solve_cases import TOLERANCE, solve_node
from solve_schedules import coupled_problem, drain, grow
from test_chosen_intervals import compared, every, records_of, sequence
from test_forcing_intervals import CHANGES, GAIN_TIMES, HIT, HOUR, FedLimit, FedMap, PlainWithData

METHODS = {
    "newton": {"iteration": Newton(), "linesearch": "backtracking"},
    "picard": {"iteration": Picard(("slope",))},
}


def values_of(xp, u, rate, gain):
    """Return what the equations read: a value without unknowns, and one with the first unknown,
    and the upper bounds."""
    return {
        "pushed": rate * u[0] + gain,
        "slope": rate + 0.03 * u[2] ** 2,
        "most": xp.stack([1.0 + gain, 50.0 + 0.0 * gain]),
    }


def residual(xp, u, values):
    first = values["pushed"] - values["slope"] * u[2]
    return xp.stack([first, u[1] + u[2] - 2.0 * u[3]])


def slopes(xp, u, values, *, frozen):
    """Return the derivative by the unknowns, with `slope` a constant if it is frozen."""
    by_first = -values["slope"] - (0.0 if frozen else 0.06 * u[2] ** 2)
    zero = 0.0 * by_first
    return xp.stack([xp.stack([by_first, zero]), xp.stack([zero + 1.0, zero - 2.0])])


@dataclass(frozen=True, kw_only=True, eq=False)
class FedResidual:
    """The residual, whose Jacobian holds `slope` if it is given a value for it."""

    data: FedData
    held: Mapping = field(default_factory=dict)
    name = "pair"
    layout = DenseLayout(np.array([2, 3]))
    writes = layout.positions
    reads = None
    depends_on_t = True
    linear_in_u = False

    def given(self, values):
        single = {name: x.reshape(()) for name, x in values.items() if x.size == 1}
        return replace(self, held={**self.held, **single})

    def _values(self, u, t, forcing):
        return {**values_of(jnp, u, *self.data.read(t, forcing)), **self.held}

    def rhs(self, u, p, t, forcing):
        return ok(residual(jnp, u, self._values(u, t, forcing)))

    def jac(self, u, p, t, forcing):
        values = self._values(u, t, forcing)
        return ok(slopes(jnp, u, values, frozen="slope" in self.held))


@dataclass(frozen=True, kw_only=True, eq=False)
class FedObserveds:
    """What the bound and the Picard iteration read."""

    data: FedData
    frozen: FedResidual
    sizes = MappingProxyType({"slope": 1, "most": 2})

    def given(self, values):
        return self

    def sample(self, u, p, t, forcing):
        values = values_of(jnp, u, *self.data.read(t, forcing))
        found = {name: values[name].reshape(size) for name, size in self.sizes.items()}
        return FrozenSamples(found, None, no_document_fault())


def equations_of(method, data):
    def pushed(u, p, t, forcing):
        value = values_of(jnp, u, *data.read(t, forcing))["pushed"]
        return Samples({"pushed": value.reshape(1)}, no_document_fault())

    observeds = FedObserveds(data=data, frozen=FedResidual(data=data))
    if method == "newton":
        return AlgebraicEquations(bounds={"z": (None, "most")}, observeds=observeds)
    return AlgebraicEquations(observeds=observeds, invariant=pushed)


def plain_solve_of(method, data):
    """Return the function of a solve in the plain walk."""

    def solve(u, p, t):
        rate, gain = data.rate(t), data.gain()

        def at(z):
            whole = np.concatenate([u[:2], z])
            return whole, values_of(np, whole, rate, gain)

        def jacobian(z, state=None):
            return slopes(np, *at(z), frozen=method == "picard")

        limits, step = {}, plain.newton(jacobian=jacobian)
        if method == "newton":
            limits, step = {"upper": at(u[2:])[1]["most"]}, plain.newton(backtracking=True)
        equations = plain.Equations(
            residual=lambda z: residual(np, *at(z)), jacobian=jacobian, size=2, **limits
        )
        z, iterations, _ = plain.solved(equations, u[2:], step, tolerance=TOLERANCE, maxiter=100)
        return z, iterations

    return solve


LIMIT = LimitFormula(lambda xp, u, p, t: 0.05 / (0.1 + u[2] * u[2]))
HALVE = MapFormula("halve", np.array([1]), lambda xp, u, p, t, dt: xp.stack([0.5 * u[1] + u[2]]))


def _kick(xp, u, p, t, _):
    """Acts for a short time around 0.2 and every 0.25 after it."""
    return -9.0 * u[:1] * xp.exp(8.0 * (xp.cos(8 * np.pi * (t - 0.2)) - 1.0))


TERMS = (
    HeldTerm("kick", np.array([0]), _kick, states=4),
    HeldTerm("grow", np.array([0]), lambda xp, u, p, t, _: grow(u, p, t, xp), states=4),
    HeldTerm("drain", np.array([1]), lambda xp, u, p, t, _: drain(u, p, t, xp), states=4),
)
GROW, DRAIN = leaf("grow", "grow", alg="Heun"), leaf("drain", "drain", alg="SSPRK33")
HALVING = MapNode(id="halve", operator="halve")
LIMITS = (ObservedLimit("Box.lim"),)
LIMITED = MacroStep(limits=LIMITS, hit=HIT)
SHORT = MacroStep(dt=0.05, hit=HIT)
LONG = MacroStep(dt=0.25, hit=HIT)


def fed_spec(method, schedule, step, outputs=(0.5, 1.0), **changes):
    """Return a run whose schedule `schedule` makes from its solve node, and the plain walk."""
    data = FedData(HOUR, GAIN_TIMES)
    problem = replace(
        coupled_problem(),
        operators={"pair": FedResidual(data=data), **{x.name: fed(x, data) for x in TERMS}},
        algebraic={"pair": equations_of(method, data)},
        limits={"Box.lim": FedLimit(LIMIT, data)},
        maps={"halve": FedMap(HALVE, data)},
        forcing=data.buffers(),
        **changes,
    )
    node = solve_node(problem, "middle", **METHODS[method])
    made = spec_of(
        problem, schedule(node), (0.0, 1.0), None, list(outputs), step=step, history=True
    )
    np.testing.assert_allclose(made.forcing_times, CHANGES)
    return made, PlainWithData(made, data, solves={"pair": plain_solve_of(method, data)})


both_methods = pytest.mark.parametrize("method", METHODS)


@both_methods
def test_a_solve_between_leaves(method):
    """Each change of the data falls on the end of a macro step. The solve of the next one, and
    not that of this one, reads the new record."""
    spec, walk = fed_spec(method, lambda node: sequence(GROW, node, DRAIN), LONG)
    result = compared(spec, walk)
    solutions = records_of(result, SolveRecord)
    assert [record.t for record in solutions] == [0.0, 0.25, 0.5, 0.75]
    if method == "newton":
        at_bound = {bool(record.active) for record in solutions}
        assert at_bound == {True, False}


@both_methods
@pytest.mark.parametrize("after", [None, "middle", "halve"])
def test_macro_steps_with_limits(method, after):
    step = replace(LIMITED, after=after)
    spec, walk = fed_spec(method, lambda node: sequence(node, HALVING, GROW, DRAIN), step)
    result = compared(spec, walk)
    assert set(CHANGES) <= {checkpoint.t for checkpoint in result.checkpoints}


@both_methods
@pytest.mark.parametrize("after", [None, "middle"])
def test_limited_substeps_that_end_where_data_changes(method, after):
    def schedule(node):
        child = sequence(node, GROW, node_id="child")
        return sequence(SubcycleNode(id="parts", child=child, limits=LIMITS, after=after), DRAIN)

    spec, walk = fed_spec(method, schedule, LONG)
    result = compared(spec, walk)
    assert any(record.n > 1 for record in records_of(result, SubcycleRecord))


@both_methods
@pytest.mark.parametrize("after", [None, "middle"])
def test_a_rejected_trial_that_ends_where_data_changes(method, after):
    def schedule(node):
        kicked = leaf("grow", "grow", "kick", alg="Heun")
        tolerance = SubcycleTolerance(reltol=1e-2, abstol=1e-3)
        child = sequence(node, kicked, node_id="child")
        return sequence(
            SubcycleNode(id="parts", child=child, tolerance=tolerance, after=after), DRAIN
        )

    spec, walk = fed_spec(method, schedule, LONG)
    compared(spec, walk, state_rtol=1e-9, time_rtol=1e-6)
    assert any(error > 1 and end in CHANGES for _, end, error in walk.trials)


# `every` nodes


@both_methods
def test_a_node_that_fires_in_the_epoch_of_its_interval(method):
    """It fires in the macro step before each change, so each interval begins at the change."""

    def schedule(node):
        return sequence(every(sequence(node, DRAIN, node_id="both"), 0.25, 0.21), GROW)

    spec, walk = fed_spec(method, schedule, SHORT)
    result = compared(spec, walk)
    assert len(records_of(result, SolveRecord)) == 4


REASON = r"data that changes in the interval of an every node.*'middle'"


@both_methods
@pytest.mark.parametrize("step", [SHORT, LIMITED], ids=["fixed", "limited"])
def test_a_solve_that_catches_up_across_a_change(method, step):
    """It would be evaluated at the end of the last firing, with data of an earlier epoch."""
    spec, _ = fed_spec(method, lambda node: sequence(every(node, 0.3), GROW), step)
    with pytest.raises(UnsupportedError, match=REASON):
        run(spec)


READING = ("residual", "observeds", "invariant")


@pytest.mark.parametrize("step", [SHORT, LIMITED], ids=["fixed", "limited"])
@pytest.mark.parametrize("reading", [None, *READING])
def test_a_solve_catches_up_only_if_no_part_of_it_reads_data(reading, step):
    """Each part says which data it reads. The leaf beside the solve reads all of it."""

    class Constant(FedData):
        """The values of the start of the run at any time."""

        def read(self, t, forcing):
            return jnp.asarray(1.0), jnp.asarray(0.2)

        def rate(self, t):
            return 1.0

        def gain(self):
            return 0.2

    constant = Constant(HOUR, GAIN_TIMES)
    spec, walk = fed_spec("picard", lambda node: sequence(every(node, 0.3), GROW), step)
    parts = equations_of("picard", constant)

    def marked(part, name):
        """Return a part that says that it reads the gain, or nothing."""

        class Marked(type(part)):
            buffers = frozenset({1} if name == reading else ())

        return Marked(**vars(part))

    class Invariant:
        buffers = frozenset({1} if reading == "invariant" else ())

        def __call__(self, *arguments):
            return parts.invariant(*arguments)

    operators = {
        **spec.problem.operators,
        "pair": marked(FedResidual(data=constant), "residual"),
    }
    algebraic = replace(
        parts, observeds=marked(parts.observeds, "observeds"), invariant=Invariant()
    )
    problem = replace(spec.problem, operators=operators, algebraic={"pair": algebraic})
    spec = replace(spec, problem=problem)
    if reading is not None:
        with pytest.raises(UnsupportedError, match=REASON):
            run(spec)
        return
    walk = PlainWithData(spec, walk.data, solves={"pair": plain_solve_of("picard", constant)})
    compared(spec, walk)


# Linear systems solved by iteration


@pytest.mark.parametrize(
    ("iteration", "linsolve"),
    [
        (Newton(), LinsolveSpec(kind="gmres")),
        (Newton(inexact=True), LinsolveSpec(kind="gmres", precond="none")),
        (Newton(inexact=True), LinsolveSpec(kind="dense_lu")),
    ],
    ids=["gmres", "inexact gmres", "inexact dense_lu"],
)
def test_a_solve_by_iteration(iteration, linsolve):
    """Every solve ends within the residual's tolerance of the root that an exact Newton iteration
    finds, which the tests above compare with the plain walk. The derivatives here are near one,
    and 1e-10 leaves room for the errors that the leaves carry on."""

    def schedule(node):
        method = replace(node.method, iteration=iteration, linsolve=linsolve)
        return sequence(GROW, replace(node, method=method), DRAIN)

    result = run(fed_spec("newton", schedule, LONG)[0])
    exact = run(fed_spec("newton", lambda node: sequence(GROW, node, DRAIN), LONG)[0])
    assert result.succeeded, result.failure
    np.testing.assert_allclose(result.states, exact.states, rtol=0, atol=1e-10)
    made, expected = (records_of(each, SolveRecord) for each in (result, exact))
    assert [record.t for record in made] == [0.0, 0.25, 0.5, 0.75]
    if not iteration.inexact:
        assert [x.iterations for x in made] == [x.iterations for x in expected]


# Changes and reads that a run cannot have


def test_a_change_inside_a_macro_step():
    """Only a leaf that is the whole schedule lands on it, and a solve is none."""
    for schedule in (lambda node: node, lambda node: sequence(GROW, node)):
        spec, _ = fed_spec("newton", schedule, MacroStep(dt=0.1, hit=HIT))
        with pytest.raises(ConfigError, match=r"the stop at 0\.25 is not on a boundary"):
            run(spec)


@both_methods
@pytest.mark.parametrize("step", [LONG, LIMITED], ids=["fixed", "limited"])
def test_data_that_cannot_be_read(method, step):
    """The run ends with the solutions of the macro steps that it completed."""

    def gone(number):
        if number == 1:
            raise OSError("the disk is gone")
        return np.array([1.0, 1.4])

    spec, _ = fed_spec(method, lambda node: sequence(node, GROW, DRAIN), step)
    rate, gain = spec.problem.forcing
    whole = run(spec)
    problem = replace(spec.problem, forcing=(replace(rate, read=gone), gain))
    result = run(replace(spec, problem=problem))
    assert (result.retcode, result.final_time) == ("Failure", 0.25)
    assert "'rate' from memory at t = 0.5: the disk is gone" in result.failure.message
    records = result.tape.records
    assert records == whole.tape.records[: len(records)]
    completed = len(result.checkpoints) - 1
    assert len(records_of(result, SolveRecord)) == completed == result.failure.macro_step
    np.testing.assert_array_equal(result.final_state, whole.checkpoints[completed].u)
