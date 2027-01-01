"""Solves that keep their Jacobian in substeps that end where a regime switches.

The plain walk of `plain_locating` has the rows that spec/methods.md §15.3 says: every run of a
trial starts with those of the trial's start, and past a switch each solve forms its own. Both
reach the same root with any Jacobian, so what tells them apart is the iterations of each solve on
the tape, which are compared exactly. The states agree to 1e-9 and the times to 1e-6, as in
`test_located_regimes`.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import plain_solve as plain
from earthsci_integrator import Spans, run
from earthsci_integrator.operators.interface import AlgebraicEquations, BlockDiagonalLayout
from earthsci_integrator.operators.toy_algebraic import ToyResidual
from earthsci_integrator.problem import StateLayout
from earthsci_integrator.schedule import MaximumLimit, Newton, SequenceNode
from plain_schedule import HeldTerm, assert_same_run
from regime_problem import REGIMES, located, one_leaf, plain_of, spec_with
from solve_cases import BLOCK, TOLERANCE, solve_node

THRESHOLD = 0.9
ON = {"functions": (("on", "on"),), "locate": ("on",), "hold": ("on",)}


def stiffness(xp, u):
    """It jumps with the regime, so a Jacobian from before a switch is a poor one after it."""
    return xp.where(u[:2] > THRESHOLD, 30.0, 1.0)


def residual(xp, u):
    return u[:2] - u[2:] - stiffness(xp, u) * u[2:] ** 3


def slope(xp, u):
    return -1.0 - 3.0 * stiffness(xp, u) * u[2:] ** 2


def _rate(xp, u, p, t, o):
    return xp.stack([1.0 + 2.0 * o("on")[0], 0.6 + o("on")[1]]) - 0.4 * u[2:]


def solved(u, p, t, start, formed):
    equations = plain.Equations(
        residual=lambda z: residual(np, np.concatenate([u[:2], z])),
        jacobian=lambda z: np.diag(slope(np, np.concatenate([u[:2], z]))),
        size=2,
        blocks=[np.array([0]), np.array([1])],
        independent=True,
    )
    step = plain.newton(backtracking=True, chord=True, start=start, formed=formed)
    z, iterations, _ = plain.solved(
        equations, u[2:], step, tolerance=TOLERANCE, maxiter=200, by_block=True
    )
    return z, iterations


def compared(*, after=None, x0=(0.0, 0.2), alg="Heun", **options):
    """Compare a run in which w + k w^3 = x and x' follows w with the plain one."""
    own = np.arange(2, 4)
    equations = ToyResidual(
        name="follow",
        layout=BlockDiagonalLayout(own, cells=2, block_size=1),
        value=lambda u, p, _: residual(jnp, u),
        derivative=lambda u, p, _: slope(jnp, u)[None, None],
    )
    rate = HeldTerm(
        "rate", np.arange(2), _rate, states=4, formulas={"on": REGIMES["on"]}, observeds=("on",)
    )
    given = {
        "layout": StateLayout.of({"x": (2,), "w": (2,)}),
        "operators": {"rate": rate, "follow": equations},
        "algebraic": {"follow": AlgebraicEquations()},
        "maps": {},
        "u0": (*x0, 0.0, 0.0),
        "p": (THRESHOLD, 0.0),
    }
    node = solve_node(
        spec_with(located(one_leaf("rate", alg), **ON), **given).problem,
        "middle",
        iteration=Newton(chord="subcycle"),
        linesearch="backtracking",
        linsolve=BLOCK,
        step_scope="block",
        maxiter=200,
    )
    child = SequenceNode(id="child", children=(node, one_leaf("rate", alg)))
    made = located(child, after=after, **{**ON, **options})
    spec = spec_with(made, **given)
    result = run(spec)
    assert result.succeeded, result.failure
    walk = plain_of(spec, solves={"follow": solved})
    walk.run(*spec.tspan)
    # The sizes tried for a switch may differ in number (see `test_located_regimes`).
    tried = sum(map(len, walk.sizes))
    if tried != result.locations.iterates:
        (each,) = walk.iterate_rhs
        walk.rhs += (result.locations.iterates - tried) * each
    assert result.locations.switches == len(walk.events)
    assert_same_run(result, walk, state_rtol=1e-9, time_rtol=1e-6)
    middle = result.checkpoints[len(result.checkpoints) // 2]
    np.testing.assert_array_equal(Spans(spec).run(middle).final_state, result.final_state)
    return result, walk


@pytest.mark.parametrize("after", [None, "middle"])
def test_past_a_switch_each_solve_forms_its_own(after):
    _, walk = compared(after=after, limits=(MaximumLimit(0.2),))
    assert len(walk.events) == 2


@pytest.mark.parametrize("after", [None, "middle"])
def test_a_discarded_run_gives_back_what_was_kept(after):
    """Trials with too large an error are among the discarded runs, before and at the switches."""
    _, walk = compared(after=after, reltol=1e-6, abstol=1e-9)
    assert walk.rejected_trials > 0 and walk.events


def test_in_regimes_entered_from_a_threshold_each_solve_forms_its_own():
    """The leading solve has formed its own by then, with the equations of the other side."""
    _, walk = compared(after="middle", x0=(THRESHOLD, 0.2), limits=(MaximumLimit(0.2),))
    assert all(entered[0][0] == left[0][0] for _, _, left, entered in walk.events)
