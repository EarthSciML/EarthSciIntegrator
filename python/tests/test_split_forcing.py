"""The `split_explicit` node with data that changes during the run, against plain Python.

The model is that of `test_split_explicit`. Each of its operators, observeds and maps is
made to read data by `fed_terms`.
"""

from itertools import pairwise

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agree import assert_agree
from earthsci_integrator import ConfigError, replay, run
from earthsci_integrator.operators.interface import ok
from earthsci_integrator.schedule import FrozenOperator, ImplicitAfter, MacroStep
from fed_terms import FedData, fed
from plain_run import spec_of
from plain_split import PlainSplit
from test_split_explicit import BOTH_SIZES, NODES, Limiter, fluid, split

STEP, STEPS = 0.01, 6
HOUR = 0.02
"""The rate changes at every second macro step, the last end of one included."""
GAIN_TIMES = (0.0, 0.01, 0.04)

RTOL = 1e-12
"""Six steps of a few hundred operations each, on numbers near 1."""


class FedLimiter(Limiter):
    def __init__(self, data):
        self.data = data

    def apply(self, u, p, t, dt, forcing):
        rate, gain = (
            self.data.read(t, forcing) if forcing else (self.data.rate(t), self.data.gain())
        )
        xp = jnp if isinstance(u, jax.Array) else np
        return ok(xp.asarray(super().apply(u, p, t, dt, ()).value * rate + 0.1 * gain))


def fed_fluid(data):
    return fluid(
        operators={name: fed(term, data) for name, term in fluid().operators.items()},
        maps={"limiter": FedLimiter(data)},
        forcing=data.buffers(),
    )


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
    data = FedData(HOUR, GAIN_TIMES)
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
    assert_agree(replay(spec, result.tape).states, result.states)


def test_data_that_changes_inside_the_step_is_refused():
    node, problem = NODES["converged"], fed_fluid(FedData(HOUR, GAIN_TIMES))
    step = MacroStep(dt=0.04, hit=("forcing_refresh",))
    spec = spec_of(problem, node, (0.0, 0.04), 0.04, step=step)
    with pytest.raises(ConfigError, match=r"the stop at 0\.01 is not on a boundary"):
        run(spec)
