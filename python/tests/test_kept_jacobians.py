"""Solves that keep their Jacobian over a subcycle, `newton.chord: "subcycle"`.

Each run is compared with a plain-Python walk of the schedule, whose solves are those of
`plain_solve` and which keeps the rows that spec/methods.md §15.3 says. The two differ by rounding.
Substeps that a tolerance chooses follow from the difference of nearly equal states, so there the
states agree to 1e-9 and the times to 1e-6. The evaluations, the factorizations and the
attempts are compared exactly.
"""

from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

import plain_solve as plain
from earthsci_integrator import run
from earthsci_integrator.errors import ConfigError
from earthsci_integrator.host.tape import SolveRecord, SubcycleRecord
from earthsci_integrator.operators.interface import (
    AlgebraicEquations,
    BlockDiagonalLayout,
    DenseLayout,
)
from earthsci_integrator.operators.toy_algebraic import ToyObserveds, ToyResidual
from earthsci_integrator.problem import Problem, StateLayout
from earthsci_integrator.program import solve_attempts
from earthsci_integrator.schedule import (
    AlternateMethod,
    MaximumLimit,
    Newton,
    SequenceNode,
    StrangNode,
    SubcycleNode,
    SubcycleTolerance,
    Underrelax,
)
from hand_built import leaf
from plain_run import spec_of
from plain_schedule import HeldTerm, PlainSchedule
from solve_cases import BLOCK, DENSE, SPARSE, TOLERANCE, solve_node
from test_chosen_intervals import compared

CELLS = 3
STIFFNESS = np.array([0.5, 4.0, 60.0])
RATE = np.array([1.0, 3.0, 0.2])
SUBCYCLE = {"iteration": Newton(chord="subcycle"), "linesearch": "backtracking"}


def residual(u):
    x, z = u[:CELLS], u[CELLS:]
    return x - z - STIFFNESS * z**3


def slope(u):
    return -1.0 - 3.0 * STIFFNESS * u[CELLS:] ** 2


def _decay(xp, u, p, t, _):
    return RATE * (0.4 + xp.sin(9.0 * t) - u[CELLS:])


def _kick(xp, u, p, t, _):
    """A short pulse, which the steps before it do not foresee."""
    return RATE * 4.0 * xp.exp(-(((t - 0.4) / 0.02) ** 2)) + 0.0 * u[:CELLS]


def problem_of(*, dense=False):
    """In each cell x' = r (0.4 + sin 9t - z), where z + k z^3 = x."""
    own = np.arange(CELLS, 2 * CELLS)
    equations = ToyResidual(
        name="follow",
        layout=DenseLayout(own) if dense else BlockDiagonalLayout(own, cells=CELLS, block_size=1),
        value=lambda u, p, _: residual(u),
        derivative=lambda u, p, _: jnp.diag(slope(u)) if dense else slope(u)[None, None],
    )
    first = np.arange(CELLS)
    terms = {
        name: HeldTerm(name, first, value, states=2 * CELLS)
        for name, value in {"decay": _decay, "kick": _kick}.items()
    }
    scale = ToyObserveds(
        sizes={"weight": CELLS}, values=lambda u, p: {"weight": 1.0 / (0.2 + u[:CELLS] ** 2)}
    )
    return Problem(
        name="kept",
        layout=StateLayout.of({"x": (CELLS,), "z": (CELLS,)}),
        u0=np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0]),
        param_names=(),
        p=np.empty(0),
        tspan=(0.0, 1.0),
        operators={"follow": equations, **terms},
        algebraic={"follow": AlgebraicEquations(observeds=scale)},
    )


class Solves:
    """The solves of a plain run, with the work of all of them."""

    def __init__(self, *, by_block, dense, weighted=False, maxiter=100, recover=()):
        self.by_block, self.dense, self.weighted = by_block, dense, weighted
        self.maxiter, self.recover = maxiter, recover
        self.counts, self.again = None, 0

    def __call__(self, u, p, t, start, formed):
        x = u[:CELLS]
        equations = plain.Equations(
            residual=lambda z: residual(np.concatenate([x, z])),
            jacobian=lambda z: np.diag(slope(np.concatenate([x, z]))),
            size=CELLS,
            scale=1.0 / (0.2 + x**2) if self.weighted else None,
            blocks=None if self.dense else [np.array([i]) for i in range(CELLS)],
            independent=not self.dense,
        )
        self.counts = equations.counts = self.counts or equations.counts
        self.counts["observeds"] += self.weighted
        usual = {"backtracking": True, "chord": True}
        steps = [(plain.newton(**usual, start=start, formed=formed), self.maxiter)]
        if start:
            steps.append((plain.newton(**usual, formed=formed), self.maxiter))
        steps += [(step(), maxiter) for step, maxiter in self.recover]
        for number, (step, maxiter) in enumerate(steps):
            try:
                z, iterations, _ = plain.solved(
                    equations,
                    u[CELLS:],
                    step,
                    tolerance=TOLERANCE,
                    maxiter=maxiter,
                    by_block=self.by_block,
                )
            except plain.Failed:
                continue
            self.again += bool(start) and number == 1
            return z, iterations
        raise plain.Failed


FORMS = {
    "dense": {"dense": True, "by_block": False},
    "whole": {"dense": False, "by_block": False},
    "cells": {"dense": False, "by_block": True},
}


def solving(problem, *, form="cells", **method):
    """Return the node that solves for z, and its plain solves."""
    how = FORMS[form]
    options = {name: method.pop(name) for name in ("maxiter", "plain_recover") if name in method}
    plain_recover = options.pop("plain_recover", ())
    node = solve_node(
        problem,
        "middle",
        **{
            **SUBCYCLE,
            "linsolve": DENSE if how["dense"] else BLOCK,
            "step_scope": "block" if how["by_block"] else "global",
            **options,
            **method,
        },
    )
    weighted = "scale" in method
    return node, Solves(**how, weighted=weighted, recover=plain_recover, **options)


def solving_run(problem, schedule, solves, *, dt=0.5, **tolerances):
    spec = spec_of(problem, schedule, (0.0, 1.0), dt, [0.5, 1.0], history=True)
    walk = PlainSchedule(problem, spec.config, solves={"follow": solves})
    result = compared(spec, walk, **tolerances)
    made = {name: value for name, value in result.solves._asdict().items() if value}
    assert made == {name: value for name, value in solves.counts.items() if value}
    return result, walk


def sequence(*children, node_id="child"):
    return SequenceNode(id=node_id, children=children)


DECAY = leaf("decay", "decay", alg="ForwardEuler")
KICKED = leaf("decay", "decay", "kick", alg="Heun")


@pytest.mark.parametrize("recovery", [False, True])
def test_subcycle_chord_requires_a_primary_method_inside_a_subcycle(recovery):
    problem = problem_of()
    node, _ = solving(problem)
    if recovery:
        alternate = AlternateMethod(iteration=Newton(chord="subcycle"))
        node, _ = solving(problem, iteration=Newton(), recover=(alternate,))
        node = SubcycleNode(id="parts", n=2, child=node)
    with pytest.raises(ConfigError, match="solve_chord_invalid"):
        run(spec_of(problem, node, (0.0, 1.0), 0.5, [0.5, 1.0]))


def test_kept_storage_and_solve_share_one_linearization(monkeypatch):
    problem = problem_of()
    node, _ = solving(problem)
    schedule = SubcycleNode(id="parts", n=2, child=node)
    builds = []
    build = solve_attempts.build_solve_linearization

    def counted(node, *args):
        builds.append(node.id)
        return build(node, *args)

    monkeypatch.setattr(solve_attempts, "build_solve_linearization", counted)
    assert run(spec_of(problem, schedule, (0.0, 1.0), 0.5, [0.5, 1.0])).succeeded
    assert builds == [node.id]


def without_keeping(problem, schedule, node):
    """Return the Jacobians that the run forms with `chord: true` in the place of `node`."""

    def changed(at):
        if at is node:
            return replace(node, method=replace(node.method, iteration=Newton(chord=True)))
        if hasattr(at, "child"):
            return replace(at, child=changed(at.child))
        if hasattr(at, "children"):
            return replace(at, children=tuple(map(changed, at.children)))
        return at

    result = run(spec_of(problem, changed(schedule), (0.0, 1.0), 0.5, [0.5, 1.0]))
    assert result.succeeded
    return result.solves.jacobians


@pytest.mark.parametrize("form", FORMS)
def test_equal_substeps_start_with_what_the_last_one_left(form):
    problem = problem_of(dense=form == "dense")
    node, solves = solving(problem, form=form)
    schedule = SubcycleNode(id="parts", n=8, child=sequence(node, DECAY))
    result, _ = solving_run(problem, schedule, solves)
    assert result.solves.jacobians < without_keeping(problem, schedule, node)


def test_the_sparse_blocks_are_kept_too():
    problem = problem_of()
    node, solves = solving(problem, linsolve=SPARSE)
    schedule = SubcycleNode(id="parts", n=8, child=sequence(node, DECAY))
    solving_run(problem, schedule, solves)


@pytest.mark.parametrize("form", FORMS)
def test_what_is_kept_has_no_scale(form):
    """The scale follows x, so it is another one in every substep."""
    problem = problem_of(dense=form == "dense")
    node, solves = solving(problem, form=form, scale={"z": "weight"})
    solving_run(problem, SubcycleNode(id="parts", n=6, child=sequence(node, DECAY)), solves)


@pytest.mark.parametrize("after", [None, "middle"])
def test_limited_substeps(after):
    problem = problem_of()
    node, solves = solving(problem)
    child = sequence(node, StrangNode(id="split", children=(DECAY, leaf("more", "kick"))))
    parts = SubcycleNode(id="parts", child=child, limits=(MaximumLimit(0.09),), after=after)
    solving_run(problem, parts, solves)


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("after", [None, "middle"])
def test_a_trial_hands_on_what_it_formed_only_when_it_is_accepted(after, form):
    """Both sides of the error estimate start with the same matrices."""
    problem = problem_of(dense=form == "dense")
    node, solves = solving(problem, form=form)
    parts = SubcycleNode(
        id="parts",
        child=sequence(node, KICKED),
        after=after,
        tolerance=SubcycleTolerance(reltol=1e-3, abstol=1e-5),
    )
    schedule = sequence(parts, leaf("last", "decay", alg="Heun"), node_id="root")
    _, walk = solving_run(problem, schedule, solves, state_rtol=1e-9, time_rtol=1e-6)
    assert walk.rejected_trials > 1


def test_each_subcycle_keeps_its_own():
    """The solve between the two subcycles belongs to the outer one, and finds its own Jacobian
    again after the inner one has ended."""
    problem = problem_of()
    node, solves = solving(problem)
    within = replace(node, id="within")
    inner = SubcycleNode(
        id="inner", n=3, child=sequence(within, replace(DECAY, id="fine"), node_id="in")
    )
    schedule = SubcycleNode(id="outer", n=4, child=sequence(node, inner, DECAY))
    result, _ = solving_run(problem, schedule, solves)
    assert sum(isinstance(r, SubcycleRecord) for r in result.tape.records) == 2 + 8


def test_a_node_solved_twice_in_a_substep():
    """Both of its solves start with what the substep before left, and the last one that formed
    a block hands it on."""
    problem = problem_of()
    node, solves = solving(problem)
    schedule = SubcycleNode(id="parts", n=5, child=StrangNode(id="split", children=(node, DECAY)))
    solving_run(problem, schedule, solves)


@pytest.mark.parametrize(("form", "maxiter"), [("dense", 24), ("whole", 24), ("cells", 29)])
def test_a_solve_that_fails_with_a_kept_jacobian_is_made_again(form, maxiter):
    """That is no recovery, and what it forms is kept. The iterations allowed are just enough
    for a solve that forms its own."""
    problem = problem_of(dense=form == "dense")
    node, solves = solving(problem, form=form, maxiter=maxiter)
    schedule = SubcycleNode(id="parts", n=3, child=sequence(node, DECAY))
    result, _ = solving_run(problem, schedule, solves)
    solved = [r for r in result.tape.records if isinstance(r, SolveRecord)]
    assert solves.again > 0
    assert result.solves.attempts == len(solved) + solves.again
    assert result.recoveries == ()


@pytest.mark.parametrize("form", FORMS)
def test_recovery_neither_uses_nor_leaves_a_jacobian(form):
    """The attempts before it do, also those that fail."""
    problem = problem_of(dense=form == "dense")
    kept_no_longer = AlternateMethod(
        iteration=Newton(chord=True), linesearch="backtracking", maxiter=60
    )
    node, solves = solving(
        problem,
        form=form,
        maxiter=8,
        recover=(Underrelax(0.9), kept_no_longer),
        plain_recover=(
            (lambda: plain.newton(backtracking=True, chord=True, omega=0.9), 8),
            (lambda: plain.newton(backtracking=True, chord=True), 60),
        ),
    )
    schedule = SubcycleNode(id="parts", n=4, child=sequence(node, DECAY))
    result, _ = solving_run(problem, schedule, solves)
    assert {recovery.actions for recovery in result.recoveries} >= {("underrelax", "method")}


def test_a_scheme_with_a_kept_jacobian_does_not_grow_with_the_substeps():
    """Counts how often the equations are traced."""
    traces = []
    for n in (2, 40):
        problem = problem_of()
        node, _ = solving(problem)
        follow, traced = problem.operators["follow"], []

        def value(u, p, held, traced=traced, inner=follow.value):
            traced.append(None)
            return inner(u, p, held)

        problem = replace(
            problem, operators={**problem.operators, "follow": replace(follow, value=value)}
        )
        schedule = SubcycleNode(id="parts", n=n, child=sequence(node, DECAY))
        assert run(spec_of(problem, schedule, (0.0, 1.0), 0.5)).succeeded
        traces.append(len(traced))
    assert traces[0] == traces[1]
