"""Clipping negative states to zero after a step of a given size (spec/methods.md §11).

Runs are compared with a plain-Python walk of the schedule. Their steps are smooth and well
conditioned, so states agree to a few units of rounding per step, 1e-12 relative, and the counts
and the clipped states are equal.
"""

import numpy as np
import pytest

from earthsci_integrator import Spans, UnsupportedError, replay, run
from earthsci_integrator.adjoint.nodes import build_reverse
from earthsci_integrator.host.tape import LeafRecord
from earthsci_integrator.problem import Problem, StateLayout
from earthsci_integrator.schedule import Control, Domain, ImexPartition, LinsolveSpec, StrangNode
from earthsci_integrator.tableau import tableau, tableau_names
from hand_built import context_of, leaf
from plain_run import spec_of
from plain_schedule import HeldTerm, PlainSchedule, assert_same_run

CLIPS = Domain(nonnegative=("x",), on_violation="clip")


def problem():
    """Two bounded states that are pushed below zero in turn, and one that is not bounded."""

    def push(xp, u, p, t, o):
        return xp.stack([-1.0 + 4.0 * t - 0.5 * u[1], 0.3 - 2.0 * t * t, u[0] - 1.0])

    def decay(xp, u, p, t, o):
        return xp.stack([-0.3 * u[0] * u[0], -0.2 * u[1] + 0.1 * u[2], -0.5 * u[2]])

    operators = [
        HeldTerm("push", np.arange(3), push, formulas={}),
        HeldTerm("decay", np.arange(3), decay, formulas={}),
    ]
    return Problem(
        name="pushed",
        layout=StateLayout.of({"x": (2,), "y": ()}),
        u0=np.array([0.1, 0.1, 0.4]),
        param_names=(),
        p=np.empty(0),
        tspan=(0.0, 1.0),
        operators={operator.name: operator for operator in operators},
    )


def clipping_leaf(alg, node_id="own", dt=0.05, operators=("push", "decay")):
    options = {"control": Control(reltol=1e-12, abstol=1e-12), "domain": CLIPS}
    if tableau(alg).family != "explicit_rk":
        options["linsolve"] = LinsolveSpec(kind="dense_lu")
    if alg == "IMEXEuler":
        options["imex"] = ImexPartition(("push",), ("decay",))
    return leaf(node_id, *operators, alg=alg, dt=dt, **options)


def compared(node, dt=0.25):
    """Compare a run, its replay and a part of it with the plain one, and return the run."""
    spec = spec_of(problem(), node, (0.0, 1.0), dt, history=True)
    result = run(spec)
    assert result.succeeded, result.failure
    plain = PlainSchedule(spec.problem, spec.config)
    plain.run(0.0, 1.0)
    assert_same_run(result, plain, state_rtol=1e-12)
    again = replay(spec, result.tape)
    np.testing.assert_allclose(again.final_state, result.final_state, rtol=1e-14)
    assert again.rhs_calls == result.rhs_calls
    # The same program on the same values.
    rest = Spans(spec).run(result.checkpoints[2])
    np.testing.assert_array_equal(rest.final_state, result.final_state)
    records = [r for r in result.tape.records if isinstance(r, LeafRecord)]
    assert rest.tape.records == tuple(r for r in result.tape.records if r.t >= 2 * dt)
    return result, {states for record in records for _, states in record.clips}


@pytest.mark.parametrize("alg", tableau_names())
def test_every_method(alg):
    _, clipped = compared(clipping_leaf(alg))
    assert len(clipped) > 1


def test_two_leaves_that_run_in_turn():
    """Each clip belongs to its leaf, of which one runs twice in a macro step."""
    first = clipping_leaf("Heun", "first", 0.05, ("push",))
    second = clipping_leaf("RK4", "second", "step", ("decay", "push"))
    _, clipped = compared(StrangNode(id="root", children=(first, second)))
    assert len(clipped) > 1


def test_a_run_without_a_history_clips_too():
    spec = spec_of(problem(), clipping_leaf("Tsit5"), (0.0, 1.0), 0.25)
    kept = run(spec_of(problem(), clipping_leaf("Tsit5"), (0.0, 1.0), 0.25, history=True))
    result = run(spec)
    np.testing.assert_allclose(result.final_state, kept.final_state, rtol=1e-14)
    assert (result.tape, result.rhs_calls) == (None, kept.rhs_calls)


def test_the_adjoint_is_refused():
    node = clipping_leaf("Heun")
    with pytest.raises(UnsupportedError, match="adjoint of clipping to the domain at a fixed step"):
        build_reverse(node, context_of(problem(), node), False)
