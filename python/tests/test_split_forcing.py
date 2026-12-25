"""The `split_explicit` node with data that changes during the run, against plain Python.

The model is that of `test_split_explicit`. Each of its operators, observeds and maps is
multiplied by a `rate` that comes as two records, between which it interpolates in time, and has
a `gain` added that comes as one.
"""

from dataclasses import dataclass
from itertools import pairwise

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator import ConfigError, replay, run
from earthsci_integrator.forcing import DataBuffer
from earthsci_integrator.operators.interface import ok
from earthsci_integrator.schedule import FrozenOperator, ImplicitAfter, MacroStep
from plain_run import spec_of
from plain_split import PlainSplit, Term
from test_split_explicit import BOTH_SIZES, NODES, Limiter, fluid, split

STEP, STEPS = 0.01, 6
HOUR = 0.02
"""The rate changes at every second macro step, the last end of one included."""
RATES = np.array([1.0, 1.4, 0.7, 1.2, 0.9])
GAIN_TIMES = (0.0, 0.01, 0.04)
GAINS = np.array([0.2, -0.3, 0.5])

RTOL = 1e-12
"""Six steps of a few hundred operations each, on numbers near 1."""


class PlainData:
    """The data of a step that begins at `start`, in plain Python."""

    start = 0.0

    def rate(self, t):
        """Return the rate, which is continuous, so it needs no record to be chosen."""
        return np.interp(t, HOUR * np.arange(RATES.size), RATES)

    def gain(self):
        return GAINS[np.searchsorted(GAIN_TIMES, self.start + 1e-9) - 1]


def read(t, forcing):
    """Return the rate and the gain in a program, from the buffers of a call."""
    (first, second), gain = forcing
    return first + (t / HOUR - jnp.floor(t / HOUR)) * (second - first), gain


@dataclass(frozen=True, eq=False)
class FedTerm(Term):
    """A term that finds `rate` and `gain` among its observeds: in a program from the buffers
    of the call, and in plain Python by their formulas."""

    def _fed(self, t, forcing):
        rate, gain = read(t, forcing)
        return Term(
            self.name,
            self.writes,
            self.value,
            self.reads,
            self.formulas,
            self.observeds,
            {**self.now_given, "rate": rate, "gain": gain},
        )

    def rhs(self, u, p, t, forcing):
        return self._fed(t, forcing).rhs(u, p, t, ())

    def jac(self, u, p, t, forcing):
        return self._fed(t, forcing).jac(u, p, t, ())

    def sample(self, names, u, p, t, forcing):
        return self._fed(t, forcing).sample(names, u, p, t, ())


class FedLimiter(Limiter):
    def __init__(self, data):
        self.data = data

    def apply(self, u, p, t, dt, forcing):
        rate, gain = read(t, forcing) if forcing else (self.data.rate(t), self.data.gain())
        xp = jnp if isinstance(u, jax.Array) else np
        return ok(xp.asarray(super().apply(u, p, t, dt, ()).value * rate + 0.1 * gain))


def fed(formula):
    return lambda xp, u, p, t, o: formula(xp, u, p, t, o) * o("rate") + o("gain")


def fed_fluid(data):
    formulas = {"rate": lambda xp, u, p, t, o: data.rate(t)}
    formulas["gain"] = lambda xp, u, p, t, o: data.gain()
    operators = {}
    for name, term in fluid().operators.items():
        observeds = {own: fed(formula) for own, formula in term.formulas.items()}
        operators[name] = FedTerm(
            name,
            term.writes,
            fed(term.value),
            term.reads,
            {**observeds, **formulas},
            term.observeds,
        )
    rate = DataBuffer.of_values(
        "rate",
        HOUR * np.arange(RATES.size - 1),
        [np.array(pair) for pair in pairwise(RATES)],
        records_per_sample=2,
    )
    gain = DataBuffer.of_values("gain", GAIN_TIMES, GAINS)
    return fluid(operators=operators, maps={"limiter": FedLimiter(data)}, forcing=(rate, gain))


FED_NODES = {
    **NODES,
    "frozen with a period": split(
        frozen=(FrozenOperator("cooling", period=0.02, phase=0.01),), frozen_first=("kick",)
    ),
    "everything": split(
        fast=("push", "given_sound"),
        hold=("drag",),
        lag=("divergence",),
        carry=("memory",),
        implicit_after=(ImplicitAfter("given_damper", "given_sound", ("th",)),),
        scalar=("fluxes",),
        average=("flux",),
        step_start=("origin",),
        finish_last=("heating",),
        finish_bind_dt={"heating": BOTH_SIZES},
        stage_map=("limiter",),
        stage_map_bind_dt={"limiter": BOTH_SIZES},
    ),
}


@pytest.mark.parametrize("name", FED_NODES)
def test_steps_with_data_are_those_of_plain_python(name):
    """The run ends where data changes. In the plain steps a stage at the end of a step reads
    the new rate, and the gain of the step's start."""
    data = PlainData()
    node, problem = FED_NODES[name], fed_fluid(data)
    plain = PlainSplit(node, problem)
    bounds, states = STEP * np.arange(STEPS + 1), [problem.u0]
    for t0, t1 in pairwise(bounds):
        data.start = t0
        states.append(plain.step(states[-1], t0, t1))
    step = MacroStep(dt=STEP, hit=("forcing_refresh", "output"))
    tspan = (0.0, STEP * STEPS)
    spec = spec_of(problem, node, tspan, STEP, bounds[1:], step=step, history=True)
    result = run(spec)
    assert result.retcode == "Success"
    assert result.compilations == 1
    assert spec.forcing_times.size == 4  # 0.01, 0.02, 0.04 and 0.06
    np.testing.assert_allclose(result.states, states, rtol=RTOL, atol=RTOL)
    np.testing.assert_array_equal(replay(spec, result.tape).states, result.states)


def test_data_that_changes_inside_the_step_is_refused():
    node, problem = NODES["converged"], fed_fluid(PlainData())
    step = MacroStep(dt=0.04, hit=("forcing_refresh",))
    spec = spec_of(problem, node, (0.0, 0.04), 0.04, step=step)
    with pytest.raises(ConfigError, match=r"the stop at 0\.01 is not on a boundary"):
        run(spec)
