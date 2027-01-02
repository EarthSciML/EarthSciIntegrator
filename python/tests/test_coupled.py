"""`coupled` nodes: the leaf without algebraic operators, and the steps of an index-1 system.

The system is that of `algebraic_problem`. The references are the leaf, single steps in NumPy from
spec/methods.md §14, and a run of the equivalent ordinary differential equation.
"""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import algebraic_problem as system
from agree import assert_agree
from algebraic_problem import (
    DENSE,
    METHODS,
    algebraic_problem,
    by_cell,
    coupled,
    equation,
    root_of,
    slopes,
)
from earthsci_integrator import ConfigError, Spans, UnsupportedError, replay, run
from earthsci_integrator.clock import build_clock, segment_inputs
from earthsci_integrator.forcing import DataBuffer
from earthsci_integrator.kernels.implicit import sdirk_step
from earthsci_integrator.kernels.linear import DenseLU
from earthsci_integrator.kernels.linearized import Linearized
from earthsci_integrator.kernels.rosenbrock import rosenbrock_step
from earthsci_integrator.operators.interface import AlgebraicEquations, DenseLayout, ok
from earthsci_integrator.parse_schedule import require_supported
from earthsci_integrator.program.carry import initial_carry
from earthsci_integrator.program.context import build_context
from earthsci_integrator.program.nodes import build_node
from earthsci_integrator.program.segment import build_segment
from earthsci_integrator.schedule import (
    AlternateMethod,
    Control,
    Converged,
    CoupledNode,
    FrozenOperator,
    LinsolveSpec,
    MacroStep,
    Newton,
    Picard,
    PseudoTransient,
    Relax,
    SubcycleNode,
    SubcycleTolerance,
)
from earthsci_integrator.tableau import tableau
from exact_operators import small_problem
from hand_built import leaf
from plain_implicit import plain_sdirk_step
from plain_rosenbrock import plain_step
from plain_run import spec_of
from test_implicit_methods import newton_of

methods = pytest.mark.parametrize("alg", METHODS)
SPAN = (0.0, 1.0)


def solved(problem, node, dt=0.25, outputs=None, **options):
    return run(spec_of(problem, node, SPAN, dt, outputs, **options))


# One step

U = np.array([1.2, 0.7, 0.8])
"""A state whose unknown does not solve the equation, so that every term of a step counts."""
MASS = np.array([1.0, 1.0, 0.0])


def whole(xp, u, t):
    return xp.stack([*slopes(xp, u, system.P, t), equation(u, system.P)])


def jacobian(u, t):
    k, _, s, _ = system.P
    x, _, z = u
    return np.array([[-k, 0.0, 1.0], [z, -1.0, x], [-1.0, 0.0, 3.0 * z * z + s]])


@methods
def test_a_step_is_the_specifications(alg):
    """The two solve the same 3 by 3 systems, whose condition numbers are below 1000, so they agree
    to 1e-13 of the largest state."""
    linear = Linearized(
        jac=lambda u, t: ok(jnp.asarray(jacobian(u, t))),
        ft=lambda u, t: ok(jax.jacfwd(lambda t: whole(jnp, u, t))(t)),
        layout=DenseLayout(np.arange(3)),
        solver=DenseLU(),
        algebraic=MASS == 0.0,
    )
    u, t, h, tab = jnp.asarray(U), jnp.float64(0.4), jnp.float64(0.1), tableau(alg)

    def f(u, t):
        return ok(whole(jnp, u, t))

    def plain(u, t):
        return whole(np, u, t)

    if tab.family == "rosenbrock":
        made = rosenbrock_step(tab, f, linear, u, t, h, want_error=True)

        def ft(u, t):
            return np.array([system.P[1] * np.cos(t), 0.0, 0.0])

        expected = plain_step(tab, plain, jacobian, ft, U, 0.4, 0.1, MASS)
    else:
        made = sdirk_step(tab, f, linear, u, t, h, newton_of(adaptive=True), want_error=True)
        tolerances = (np.full(3, 1e-9), 1e-9)
        expected = plain_sdirk_step(
            tab, plain, jacobian, U, 0.4, 0.1, tolerances, adaptive=True, mass=MASS
        )
        assert made.work.newton_iterations == expected.iterations
    assert np.abs(expected.error).max() > 1e-6  # there is something to compare
    np.testing.assert_allclose(made.u, expected.u, rtol=0, atol=2e-13)
    np.testing.assert_allclose(made.error, expected.error, rtol=0, atol=2e-13)


# Whole runs


@methods
def test_a_run_approaches_the_equations_solution(alg):
    """With z the root of the equation it is an ordinary differential equation, integrated here
    with 4000 classical Runge-Kutta steps. The node's tolerances are 1e-7 and 1e-9."""
    p = system.P

    def f(u, t):
        z = root_of(u[:1], p)
        return np.concatenate(slopes(np, (u[:1], u[1:], z), p, t))

    u, h = np.array([1.0, 0.5]), 1.0 / 400
    for i in range(400):
        t = i * h
        a = f(u, t)
        b = f(u + h / 2 * a, t + h / 2)
        c = f(u + h / 2 * b, t + h / 2)
        d = f(u + h * c, t + h)
        u = u + h / 6 * (a + 2 * b + 2 * c + d)
    result = solved(algebraic_problem(), coupled(alg, dt=None))
    expected = np.append(u, root_of(u[:1], p))
    np.testing.assert_allclose(result.final_state, expected, rtol=0, atol=1e-5)
    # The equation holds at the end of every step, to the tolerance of Newton's method.
    assert abs(equation(result.final_state, p)) < 1e-6


@methods
def test_the_unknowns_are_made_consistent_first(alg):
    """Starts at different guesses reach the same root to the residual's tolerance, 1e-13."""
    ends = [solved(algebraic_problem(z=z), coupled(alg)).final_state for z in (0.3, 2.0)]
    np.testing.assert_allclose(*ends, rtol=0, atol=1e-11)
    result = solved(algebraic_problem(), coupled(alg))
    # One solve for each macro step's invocation.
    assert result.solves.attempts == 4
    assert result.solves.iterations > 0


@pytest.mark.parametrize("dt", [0.125, None])
@pytest.mark.parametrize("alg", ["Rodas4", "TRBDF2"])
def test_without_unknowns_it_is_the_leaf(alg, dt):
    """The same program makes the steps, so the states and the tapes are equal bit for bit."""
    options = {"alg": alg, "dt": dt, "linsolve": DENSE, "control": Control(reltol=1e-6)}
    nodes = (
        CoupledNode(id="root", operators=("quadratic",), **options),
        leaf("root", "quadratic", **options),
    )
    made, expected = (
        solved(small_problem(), node, outputs=[0.3, 1.0], history=True) for node in nodes
    )
    np.testing.assert_array_equal(made.states, expected.states)
    assert repr(made.tape.records) == repr(expected.tape.records)
    assert made.solves.attempts == 0


@pytest.mark.parametrize("linsolve", ["block_lu", "sparse_block_lu"])
@pytest.mark.parametrize("alg", ["Rodas4", "Kvaerno4"])
def test_a_solver_by_blocks_agrees_with_dense(alg, linsolve):
    """The two eliminate in different orders, which rounds differently: 1e-12 of the states."""
    initialize = replace(system.INITIALIZE, linsolve=LinsolveSpec(kind="block_lu"))
    by_block = solved(
        algebraic_problem(5),
        coupled(alg, linsolve=LinsolveSpec(kind=linsolve), initialize=initialize),
    )
    expected = solved(algebraic_problem(5), coupled(alg))
    np.testing.assert_allclose(by_block.states, expected.states, rtol=1e-12)


def test_several_operators_give_the_equations_together():
    """In whatever order the node names them, they are the equations of one operator, whose
    matrix is the same: the runs are equal bit for bit but for the order of sums, 1e-14."""
    problem, node = algebraic_problem(2), coupled("Rodas4")
    split, parts = by_cell(node, problem)
    made, expected = solved(parts, split), solved(problem, node)
    np.testing.assert_allclose(made.states, expected.states, rtol=1e-14)
    assert made.solves.attempts == expected.solves.attempts


# What starts an invocation


def test_a_stop_inside_a_macro_step_does_not_start_one():
    result = solved(algebraic_problem(), coupled("TRBDF2", dt=None), 0.5, [0.2, 0.3, 1.0])
    assert result.solves.attempts == 2


class Driven:
    """The equation less a number that comes as data."""

    def __init__(self, equation):
        self.whole = equation
        self.jac, self.ft = equation.jac, equation.ft

    def __getattr__(self, name):
        return getattr(self.whole, name)

    def rhs(self, u, p, t, forcing):
        made = self.whole.rhs(u, p, t, forcing)
        return made._replace(value=made.value - forcing[0][0])

    def stored_as(self, layout):
        return Driven(self.whole.stored_as(layout))


@pytest.mark.parametrize("alg", ["TRBDF2", "Kvaerno4"])
def test_a_change_of_data_inside_a_macro_step_does_not_start_one(alg):
    """The steps after the change bring the unknown to the equation with the new data, to the
    tolerance of Newton's method."""
    problem = algebraic_problem()
    equations = Driven(problem.operators["g"])
    data = DataBuffer.of_values("shift", (0.0, 0.3), [np.array([0.0]), np.array([0.1])])
    problem = replace(
        problem, operators={"f": problem.operators["f"], "g": equations}, forcing=(data,)
    )
    step = MacroStep(dt=0.5, hit=("forcing_refresh", "output"))
    result = run(spec_of(problem, coupled(alg, dt=None), SPAN, 0.5, step=step))
    assert result.solves.attempts == 2
    assert abs(equation(result.final_state, system.P) - 0.1) < 1e-6


def test_every_step_of_a_subcycle_starts_one():
    node = SubcycleNode(id="root", child=coupled("TRBDF2", "c", dt="step"), n=4)
    result = solved(algebraic_problem(), node, 0.5)
    direct = solved(algebraic_problem(), coupled("TRBDF2"), 0.125)
    assert result.solves.attempts == 8
    np.testing.assert_allclose(result.final_state, direct.final_state, rtol=1e-14)


@pytest.mark.parametrize("bound", ["node", "macro", "leaf"])
@pytest.mark.parametrize("alg", ["Rodas4", "Kvaerno3"])
def test_a_bound_parameter_is_set_in_the_first_solve(alg, bound):
    """spec/run-config.md §4.4 binds it in every evaluation the node makes. Of `leaf`, the size of
    the current step, there is none yet. A node that binds its own constant interval is the node
    of a model with that value, to the rounding of the interval's length."""
    child = coupled(alg, "c", dt="step", bind_dt={"b": bound})
    result = solved(algebraic_problem(), SubcycleNode(id="root", child=child, n=2), 0.25)
    if bound == "leaf":
        assert result.retcode == "Success"
        return
    problem = algebraic_problem()
    p = problem.p.copy()
    p[3] = 0.125 if bound == "node" else 0.25
    plain = SubcycleNode(id="root", child=coupled(alg, "c", dt="step"), n=2)
    expected = solved(replace(problem, p=p), plain, 0.25)
    np.testing.assert_allclose(result.states, expected.states, rtol=1e-12)


def test_an_equation_without_a_solution_ends_the_run():
    problem = algebraic_problem()
    initialize = replace(system.INITIALIZE, maxiter=2, converged=Converged(residual=1e-300))
    result = solved(problem, coupled("Rodas4", initialize=initialize))
    assert result.retcode == "InitialFailure"
    assert result.failure.node == "root"
    assert (result.accepted, result.failure.macro_step) == (0, 0)
    np.testing.assert_array_equal(result.final_state, problem.u0)


# Properties of the program


@pytest.mark.parametrize("alg", ["Rodas4", "TRBDF2"])
def test_a_run_is_reproduced_bit_for_bit(alg):
    spec = spec_of(
        algebraic_problem(3), coupled(alg, dt=None), SPAN, 0.25, [0.4, 1.0], history=True
    )
    first, second = run(spec), run(spec)
    np.testing.assert_array_equal(first.states, second.states)
    again = replay(spec, first.tape)
    assert_agree(again.states, first.states)  # another program


def test_a_run_from_a_checkpoint_is_the_rest_of_the_run():
    node = coupled("TRBDF2", dt=None)
    spec = spec_of(algebraic_problem(3), node, SPAN, 0.25, [0.4, 1.0], history=True)
    whole = run(spec)
    assert len(whole.checkpoints) == 5
    rest = Spans(spec).run(whole.checkpoints[2])
    np.testing.assert_array_equal(rest.checkpoints[-1].u, whole.final_state)


def test_program_size_does_not_grow_with_macro_steps_or_cells():
    """The norms add up their numbers in another arrangement for another number of cells, which
    changes a few lines of thousands and none in proportion to the cells."""
    blocks = LinsolveSpec(kind="block_lu")
    initialize = replace(system.INITIALIZE, linsolve=blocks)
    node = coupled("Kvaerno3", linsolve=blocks, initialize=initialize)

    def lines(cells, macro_steps):
        problem = algebraic_problem(cells)
        spec = spec_of(problem, node, SPAN, 1.0 / macro_steps)
        context = build_context(spec)
        clock = build_clock(spec, context)
        inputs = segment_inputs(clock, context, 0, macro_steps, capacity=macro_steps)
        carry = initial_carry(context, problem.u0, problem.p, 0.0)
        segment = build_segment(build_node(node, context))
        return jax.jit(segment).lower(carry, inputs).as_text().count("\n")

    assert lines(4, 2) == lines(4, 64)
    assert abs(lines(4000, 2) - lines(400, 2)) <= 0.01 * lines(400, 2)


# What is refused


def refused(error, match, problem=None, **options):
    with pytest.raises(error, match=match) as raised:
        solved(problem or algebraic_problem(), coupled(options.pop("alg", "Rodas4"), **options))
    return raised.value


@pytest.mark.parametrize("alg", ["Rosenbrock23", "ROS2", "BackwardEuler", "SDIRK2", "Tsit5"])
def test_a_method_that_cannot_integrate_the_equations(alg):
    refused(ConfigError, "dae_method_invalid", alg=alg)


def test_forms_of_initialize_that_need_one_operator():
    problem = algebraic_problem(2)
    forms = {
        "picard": {"iteration": Picard(freeze=("q",))},
        "rel_change": {"converged": Converged(rel_change="q", tol=1e-8)},
        "names a variable": {"scale": {"z": "q"}},
        "block linsolve": {"linsolve": LinsolveSpec(kind="block_lu")},
    }
    for what, options in forms.items():
        node = coupled("Rodas4", initialize=replace(system.INITIALIZE, **options))
        node, split = by_cell(node, problem)
        with pytest.raises(
            ConfigError, match=f"unsupported_dae_initialize: initialize has.*{what}"
        ):
            solved(split, node)


def test_an_unknown_with_a_bound():
    problem = algebraic_problem()
    bounded = AlgebraicEquations(bounds={"z": (0.0, None)})
    refused(ConfigError, "unsupported_dae_bounds", replace(problem, algebraic={"g": bounded}))


def test_relax_is_not_a_method_of_the_first_solve():
    relax = Relax(capacity={"z": "s"}, measure={"z": "s"})
    initialize = replace(system.INITIALIZE, iteration=relax, linesearch="none")
    refused(ConfigError, "solve_relax_invalid", initialize=initialize)


KEPT_BY_A_SUBCYCLE = Newton(chord="subcycle")
LIMITED = PseudoTransient(dt0=0.1, step_limit=0.5)


def test_a_jacobian_kept_through_a_subcycle_is_not_of_the_first_solve():
    """Neither its method nor one that it recovers with can keep one (spec/run-config.md §8)."""
    kept = replace(system.INITIALIZE, iteration=KEPT_BY_A_SUBCYCLE)
    refused(ConfigError, "solve_chord_invalid", initialize=kept)
    recovers = replace(system.INITIALIZE, recover=(AlternateMethod(iteration=KEPT_BY_A_SUBCYCLE),))
    refused(ConfigError, "solve_chord_invalid", initialize=recovers)


@pytest.mark.parametrize("recovers", [False, True])
def test_a_limit_of_the_steps_of_pseudo_time_in_the_first_solve(recovers):
    """The unknowns of the node have no bounds, so no step is shorter for it (spec/methods.md
    §15.4). The equation has the sign with which the flow of pseudo-time ends at its root."""
    problem = algebraic_problem()
    falling = system.Part("g", 1, (2,), lambda xp, u, p, t: (-system.equation(u, p),), False)
    problem = replace(problem, operators={**problem.operators, "g": falling})
    made = []
    for iteration in (LIMITED, PseudoTransient(dt0=0.1)):
        method = replace(system.INITIALIZE, iteration=iteration, linesearch="none")
        if recovers:
            other = AlternateMethod(iteration=iteration, linesearch="none")
            method = replace(system.INITIALIZE, maxiter=1, recover=(other,))
        made.append(solved(problem, coupled("Rodas4", initialize=method)))
    limited, free = made
    assert limited.succeeded, limited.failure
    np.testing.assert_array_equal(limited.states, free.states)
    assert limited.solves == free.solves


def test_frozen_operators():
    error = refused(UnsupportedError, "frozen of a coupled node", frozen=(FrozenOperator("f"),))
    assert error.node == "root"


def test_unknowns_of_a_node_whose_steps_are_the_macro_steps():
    spec = spec_of(algebraic_problem(), coupled("Rodas4", dt=None), SPAN, None, step=MacroStep())
    for refuse in (lambda: run(spec), lambda: require_supported(spec.config)):
        with pytest.raises(UnsupportedError, match="a step without dt or limits") as error:
            refuse()
        assert error.value.node == "root"


def test_without_unknowns_the_steps_of_the_node_can_be_the_macro_steps():
    """It is the leaf there too, bit for bit."""
    options = {"alg": "Rodas4", "linsolve": DENSE, "control": Control(reltol=1e-6)}
    nodes = (
        CoupledNode(id="root", operators=("quadratic",), **options),
        leaf("root", "quadratic", dt=None, **options),
    )
    made, expected = (
        run(spec_of(small_problem(), node, SPAN, None, step=MacroStep())) for node in nodes
    )
    assert made.retcode == "Success"
    np.testing.assert_array_equal(made.states, expected.states)


def test_a_child_of_a_subcycle_with_a_tolerance():
    child = coupled("Rodas4", "c", dt="step")
    node = SubcycleNode(id="root", child=child, tolerance=SubcycleTolerance())
    with pytest.raises(ConfigError, match="subcycle_group_invalid"):
        solved(algebraic_problem(), node)


@pytest.mark.parametrize("split", [False, True])
def test_initialization_scales_only_unknowns(split):
    problem = algebraic_problem(2)
    node = coupled("Rodas4", initialize=replace(system.INITIALIZE, scale={"x": 2.0}))
    if split:
        node, problem = by_cell(node, problem)
    with pytest.raises(ConfigError, match=r"name_wrong_kind.*'x'"):
        solved(problem, node)
