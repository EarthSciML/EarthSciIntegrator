"""Leaves of planned runs that hold observeds and frozen operators, against their closed forms.

Each step of these small models is a linear solve that can be written out. The Newton
iteration of a converged step stops well below its tolerance on an equation that is linear once
its inputs are held, so every state agrees to a few units of rounding: 1e-12 relative.
"""

from pathlib import Path

import numpy as np

from earthsci_integrator import load_plan, run
from planner import needs_compiler

pytestmark = needs_compiler
FIXTURES = Path(__file__).parents[2] / "tests/conformance/plans/fixtures"


def final(name):
    """Return the final value of each state, and the time that the run spans."""
    plan = load_plan(FIXTURES / f"{name}.golden")
    result = run(plan)
    assert result.succeeded, result.failure
    layout = plan.spec.problem.layout
    values = {
        variable.name: result.final_state[layout.positions(variable.name)[0]]
        for variable in layout.variables
    }
    return values, result.final_time


def test_a_held_observed_and_a_frozen_operator():
    """A boundary layer holds the heating that the frozen radiation also adds."""
    values, span = final("held_inputs/frozen")
    dt, rate, temperature, moisture = 60.0, 0.001, 290.0, 0.01
    for _ in range(round(span / dt)):
        heat = -0.0002 * (temperature - 250.0) * (temperature / 290.0)
        temperature += dt * (rate * 295.0 + 1.5 * heat)
        temperature /= 1.0 + dt * rate
        moisture = (moisture + dt * rate * 0.015) / (1.0 + dt * rate)
    np.testing.assert_allclose([values["Asm.T"], values["Asm.q"]], [temperature, moisture], 1e-12)


def test_an_observed_that_the_leaf_freezes():
    """A gas relaxes towards a particle with the partition coefficient of the step's start."""
    values, _ = final("toy_freeze_relax/frozen")
    rate, a, g = 0.5, 1.0, 3.0
    for _ in range(2):
        x = 1.0 + rate * 2.0 * (1.0 + 0.3 * a)
        new = (a + g - a / x) / (1.0 + rate / x)
        a, g = (a + rate * new) / x, new
    np.testing.assert_allclose([values["Box.a"], values["Box.g"]], [a, g], 1e-12)


def test_a_frozen_operator_with_a_parameter_bound_to_the_step():
    """Relaxation over exactly one step reaches its target in the first, in a state that only
    the frozen operator advances."""
    values, _ = final("operator_bind_dt/frozen")
    np.testing.assert_allclose([values["Relax.x"], values["Decay.y"]], [2.0, 0.875**3], 1e-12)
