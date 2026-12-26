"""A `solve` node among other nodes: a run against plain Python, its tape and its program."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import plain_solve as plain
from agree import assert_agree
from earthsci_integrator import ReplayMismatchError, UnsupportedError, gradient, replay, run
from earthsci_integrator.host import driver
from earthsci_integrator.host.tape import SolveRecord, Tape, read_tape, write_tape
from earthsci_integrator.operators.interface import AlgebraicEquations, DenseLayout
from earthsci_integrator.operators.toy import toy_problem
from earthsci_integrator.operators.toy_algebraic import ToyResidual
from earthsci_integrator.problem import Problem, StateLayout
from earthsci_integrator.schedule import (
    Adjoint,
    Functional,
    Newton,
    SequenceNode,
    StrangNode,
    SubcycleNode,
    Underrelax,
)
from earthsci_integrator.tableau import tableau
from hand_built import Formula, leaf, plain_step
from solve_cases import TOLERANCE, solve_node, spec_of
from solve_schedules import NEWTON, coupled_problem, drain, grow, pair, pair_jacobian, schedule


def plain_schedule(problem, steps, dt):
    """Return the states after each macro step of `schedule`, and the work of the solves."""
    u, p, states, work, iterations = problem.u0.copy(), problem.p, [problem.u0.copy()], None, []

    def advance(u, alg, value, own, t):
        def f(stage, t):
            slope = np.zeros(4)
            slope[own] = value(stage, p, t, np)
            return slope

        return plain_step(tableau(alg), f, u, t, dt)[0]

    for k in range(steps):
        u = advance(u, "SSPRK33", grow, [0], k * dt)
        x = u[:2]
        equations = plain.Equations(
            residual=lambda z, x=x: pair(z, x, np), jacobian=lambda z: pair_jacobian(z, np), size=2
        )
        work = equations.counts if work is None else work
        equations.counts = work
        z, count, _ = plain.solved(
            equations, u[2:], plain.newton(backtracking=True), tolerance=TOLERANCE, maxiter=100
        )
        iterations.append(count)
        u = advance(np.concatenate([x, z]), "RK4", drain, [1], k * dt)
        states.append(u)
    return np.array(states), iterations, work


def test_a_run_agrees_with_plain_python():
    """The two differ by rounding, which this short run does not amplify: 1e-12."""
    problem = coupled_problem()
    result = run(spec_of(problem, schedule(problem), dt=0.125))
    states, iterations, work = plain_schedule(problem, 8, 0.125)
    assert result.succeeded
    np.testing.assert_allclose([c.u for c in result.checkpoints], states, rtol=0, atol=1e-12)
    records = [record for record in result.tape.records if isinstance(record, SolveRecord)]
    assert [record.path for record in records] == [f"{k}/middle" for k in range(8)]
    assert [record.iterations for record in records] == iterations
    made = {name: value for name, value in result.solves._asdict().items() if value}
    assert made == dict(work)


def test_a_failed_solve_undoes_its_macro_step():
    """0 = 2.2 - x - z^2 has no root once x, which grows at a rate of one, has passed 2.2."""
    residual = ToyResidual(
        name="level",
        layout=DenseLayout(np.array([1])),
        value=lambda u, p, _: 2.2 - u[0] - u[1:] ** 2,
        derivative=lambda u, p, _: -2.0 * u[1:][None],
    )
    problem = Problem(
        name="level",
        layout=StateLayout.of({"x": (), "z": ()}),
        u0=np.array([0.0, 1.0]),
        param_names=(),
        p=np.empty(0),
        tspan=(0.0, 5.0),
        operators={"level": residual, "clock": Formula("clock", [0], lambda u, p, t: jnp.ones(1))},
        algebraic={"level": AlgebraicEquations()},
    )
    node = SequenceNode(
        id="root",
        children=(
            leaf("clock", "clock", alg="ForwardEuler"),
            solve_node(problem, "level", maxiter=20, recover=(Underrelax(0.5),), **NEWTON),
        ),
    )
    result = run(spec_of(problem, node, tf=5.0))
    assert result.retcode == "SolveFailure"
    assert (result.failure.node, result.failure.macro_step) == ("level", 2)
    np.testing.assert_allclose(result.final_state, [2.0, np.sqrt(0.2)], rtol=1e-11)
    assert [record.path for record in result.tape.records if isinstance(record, SolveRecord)] == [
        "0/level",
        "1/level",
    ]


def test_a_solve_inside_a_subcycle_and_a_strang_node():
    """x' = -z with 2 z = x, by hand: each step of h multiplies x by 1 - h/2."""
    problem = toy_problem("resolve_decay")

    def solving(node_id):
        return solve_node(problem, node_id, iteration=Newton())

    decay = leaf("decay", "decay", alg="ForwardEuler")
    twice = SubcycleNode(
        id="twice", child=SequenceNode(id="one", children=(solving("in"), decay)), n=2
    )
    result = run(
        spec_of(problem, SequenceNode(id="root", children=(twice, solving("end"))), dt=0.5)
    )
    np.testing.assert_array_equal(result.final_state, [0.875**4, 0.875**4 / 2])
    around = StrangNode(id="root", children=(solving("outer"), decay))
    result = run(spec_of(problem, around, dt=0.5))
    np.testing.assert_array_equal(result.final_state, [0.75**2, 0.75**2 / 2])
    assert [r.path for r in result.tape.records if isinstance(r, SolveRecord)][:2] == [
        "0/outer",
        "0/outer#1",
    ]


# Tapes


@pytest.fixture(scope="module")
def recorded():
    problem = coupled_problem()
    spec = spec_of(problem, schedule(problem), dt=0.25)
    return spec, run(spec)


def test_a_replay_takes_the_solutions_from_the_tape(recorded, tmp_path):
    spec, forward = recorded
    write_tape(forward.tape, tmp_path / "run.tape.jsonl")
    tape = read_tape(tmp_path / "run.tape.jsonl")
    assert tape == forward.tape
    again = replay(spec, tape)
    assert_agree(again.states, forward.states)
    assert again.tape == tape
    assert set(again.solves) == {0}  # it evaluates nothing


@pytest.mark.parametrize("change", ["unknowns", "a path"])
def test_a_solution_that_does_not_fit_is_refused(recorded, change):
    spec, forward = recorded
    records = list(forward.tape.records)
    i = next(i for i, record in enumerate(records) if isinstance(record, SolveRecord))
    edit = {"z": records[i].z[:1]} if change == "unknowns" else {"path": "0/other"}
    records[i] = replace(records[i], **edit)
    with pytest.raises(ReplayMismatchError, match=repr(records[i].path)):
        replay(spec, Tape(tuple(records)))


# The program


def test_one_program_whatever_the_number_of_macro_steps():
    def traces(steps):
        problem = coupled_problem()
        residual = problem.operators["pair"]
        count = 0

        def value(u, p, held):
            nonlocal count
            count += 1
            return residual.value(u, p, held)

        problem = replace(
            problem, operators={**problem.operators, "pair": replace(residual, value=value)}
        )
        result = run(spec_of(problem, schedule(problem), dt=1.0 / steps))
        assert result.succeeded and result.compilations == 1
        return count

    assert traces(4) == traces(64)


def test_nothing_moves_to_or_from_the_host_during_a_segment(monkeypatch):
    compile_segment = driver.compile_segment
    calls = []

    def guarded(*args, **options):
        program = compile_segment(*args, **options)

        def call(*args):
            calls.append(args)
            with jax.transfer_guard("disallow_explicit"):
                return program(*args)

        return call

    monkeypatch.setattr(driver, "compile_segment", guarded)
    problem = coupled_problem()
    node = schedule(problem, recover=(Underrelax(0.5),))
    assert run(spec_of(problem, node, dt=0.25)).succeeded
    assert calls


def test_a_gradient_names_the_solve_node():
    problem = coupled_problem()
    node = SequenceNode(id="root", children=(solve_node(problem, "middle", **NEWTON),))
    spec = spec_of(problem, node, dt=0.5)
    functional = Functional(reduction="sum", variable="x", over="final")
    config = replace(spec.config, adjoint=Adjoint(functional=functional, wrt=("u0",)))
    with pytest.raises(UnsupportedError, match="solve") as error:
        gradient(replace(spec, config=config))
    assert error.value.node == "middle"
