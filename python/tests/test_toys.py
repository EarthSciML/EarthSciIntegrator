"""The toy problems against the formulas and values of spec/toy-problems.md §1.

The formulas are written here a second time, cell by cell in plain Python, as the terms
that each tendency adds up. The sum of the terms' magnitudes is the scale of the rounding
error in a tendency, also where the terms cancel.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator import ConfigError, toy_problem
from earthsci_integrator.operators.toy import TOY_PROBLEMS

EPS = np.finfo(float).eps


def decay(u, p, t):
    return [[-p[0] * u[0], math.sin(p[1] * t)]]


def oscillator(u, p, t):
    y, z = u
    return [[z], [p[0] * z, -p[0] * y**2 * z, -y]]


def kinetics(u, p, t):
    (y1, y2, y3), (k1, k2, k3) = u, p
    forward, back, pair = k1 * y1, k3 * y2 * y3, k2 * y2**2
    return [[-forward, back], [forward, -back, -pair], [pair]]


def photochemistry(u, p, t):
    j0, k, omega = p
    terms = [[] for _ in range(48)]
    for c in range(16):
        no2, no, o3 = u[c], u[16 + c], u[32 + c]
        j = j0 / 2 * (1 + math.sin(omega * t + 2 * math.pi * c / 16))
        terms[c] = [-j * no2, k * no * o3]
        terms[16 + c] = terms[32 + c] = [j * no2, -k * no * o3]
    return terms


def transport(u, p, t):
    return [[-p[0] * u[c] * 64, p[0] * u[(c - 1) % 64] * 64] for c in range(64)]


def reaction(u, p, t):
    _, k1, k2 = p
    loss = [[-k1 * u[c], k2 * u[64 + c]] for c in range(64)]
    return loss + [[-forward, -back] for forward, back in loss]


def source(u, p, t):
    return [[p[0]]]


# Each operator's formula and the relative tolerance of its right-hand side: a few roundings
# of sums and products, or, where the formula has a sine, the error of two different
# implementations of it.
ROUNDING, ELEMENTARY = 1e-13, 1e-12
FORMULAS = {
    "decay": (decay, ELEMENTARY),
    "oscillator": (oscillator, ROUNDING),
    "kinetics": (kinetics, ROUNDING),
    "photochemistry": (photochemistry, ELEMENTARY),
    "transport": (transport, ROUNDING),
    "reaction": (reaction, ROUNDING),
    "source": (source, ROUNDING),
}
TERM_PROBLEMS = [name for name in TOY_PROBLEMS if not toy_problem(name).algebraic]
"""Those with algebraic unknowns have tests of their own."""
OPERATORS = [(name, operator) for name in TERM_PROBLEMS for operator in toy_problem(name).operators]


def sums(terms):
    """Return the sum of each state's terms, and of their magnitudes."""
    return np.array([sum(x) for x in terms]), np.array([sum(map(abs, x)) for x in terms])


def points(problem, rng, count=4):
    """Yield the initial state and time, then states without zeros at times inside the run."""
    t0, tf = problem.tspan
    yield problem.u0, t0
    typical = np.where(problem.u0 == 0, 0.5, np.abs(problem.u0))
    if problem.name == "robertson":
        typical = np.array([1.0, 3e-5, 0.3])
    for _ in range(count):
        yield typical * rng.uniform(0.5, 1.5, typical.size), rng.uniform(t0, tf)


def jacobian_over_the_state(operator, stored, size):
    """Return a Jacobian in its declared storage as an array [writes, whole state]."""
    layout = operator.layout
    assert stored.shape == layout.shape
    n = layout.positions.size
    square = stored
    if layout.structure == "block_diagonal":
        square = np.zeros((n, n))
        for cell in range(layout.cells):
            of_cell = np.arange(layout.block_size) * layout.cells + cell
            square[np.ix_(of_cell, of_cell)] = stored[:, :, cell]
    full = np.zeros((n, size))
    full[:, layout.positions] = square
    return full[np.isin(layout.positions, operator.writes)]


@pytest.mark.parametrize(("name", "operator"), OPERATORS)
def test_right_hand_side(name, operator, rng):
    problem = toy_problem(name)
    formula, tolerance = FORMULAS[operator]
    rhs = jax.jit(problem.operators[operator].rhs)
    for u, t in points(problem, rng):
        value, fault = rhs(u, problem.p, t, ())
        expected, scale = sums(formula(u, problem.p, t))
        assert np.all(np.abs(value - expected) <= tolerance * scale)
        assert value.shape == problem.operators[operator].writes.shape
        assert fault.check == -1


@pytest.mark.parametrize(("name", "operator"), OPERATORS)
def test_jacobian_and_its_pattern(name, operator, rng):
    problem = toy_problem(name)
    formula, _ = FORMULAS[operator]
    toy = problem.operators[operator]
    p, size = jnp.asarray(problem.p), problem.u0.size
    rhs = jax.jit(jax.vmap(lambda u, t: toy.rhs(u, p, t, ()).value, in_axes=(0, None)))
    for i, (u, t) in enumerate(points(problem, rng)):
        stored = np.asarray(toy.jac(jnp.asarray(u), p, jnp.float64(t), ()).value)
        jacobian = jacobian_over_the_state(toy, stored, size)
        # A power of two, so that the steps taken are nearly the ones written.
        h = 2.0**-10
        steps = h * np.eye(size)
        difference = np.asarray((rhs(u + steps, t) - rhs(u - steps, t)) / (2 * h)).T
        # Every tendency is at most quadratic in one state, so a central difference has no
        # truncation error. What is left is the rounding of the two tendencies, a few units
        # in the last place of their terms, divided by the step.
        moved = np.abs(u) + h
        scale = sums(formula(moved, problem.p, t))[1]
        tolerance = 16 * EPS * (scale / h)[:, None]
        assert np.all(np.abs(jacobian - difference) <= tolerance)
        if i > 0:  # the initial state has zeros, which hide entries
            np.testing.assert_array_equal(jacobian != 0, np.abs(difference) > tolerance)


@pytest.mark.parametrize(("name", "operator"), OPERATORS)
def test_time_derivative(name, operator, rng):
    problem = toy_problem(name)
    formula, _ = FORMULAS[operator]
    toy = problem.operators[operator]
    p = jnp.asarray(problem.p)
    # The only angular frequency in a formula that depends on time.
    omega = problem.p[problem.param_names.index("omega")] if toy.depends_on_t else 1.0
    h = 1e-5 / omega
    for u, t in points(problem, rng):
        u = jnp.asarray(u)
        after, before = (np.asarray(toy.rhs(u, p, t + s, ()).value) for s in (h, -h))
        difference = (after - before) / (2 * h)
        # A bound on the sizes of the terms at any time: a sine can be small where its
        # derivatives are not.
        amplitude = 1 + sums(formula(np.abs(np.asarray(u)), problem.p, 0.0))[1]
        # The truncation error h^2/6 |f'''|, where each time derivative brings a factor
        # omega, and the rounding of two tendencies and of the two times.
        tolerance = amplitude * (h**2 / 6 * omega**3 + 16 * EPS * (1 + omega * abs(t)) / h)
        value = np.asarray(toy.ft(u, p, t, ()).value)
        assert np.all(np.abs(value - difference) <= tolerance)
        assert np.any(value) == toy.depends_on_t


def test_linear_operators_have_a_constant_jacobian(rng):
    for name, operator in OPERATORS:
        problem = toy_problem(name)
        toy = problem.operators[operator]
        p = jnp.asarray(problem.p)
        # At one time, since a Jacobian that is independent of the state may depend on time.
        jacobians = [
            np.asarray(toy.jac(jnp.asarray(u), p, 0.0, ()).value) for u, _ in points(problem, rng)
        ]
        constant = all(np.array_equal(jacobians[0], other) for other in jacobians)
        assert constant == toy.linear_in_u, operator


def test_decay_map():
    problem = toy_problem("source_decay_map")
    (a, r), dt = problem.p, 0.5
    result = problem.maps["decay"].apply(jnp.array([1.7]), jnp.array([a, r]), 0.3, dt, ())
    # One exponential and one product.
    np.testing.assert_allclose(result.value, [1.7 * math.exp(-r * dt)], rtol=ELEMENTARY)
    assert result.mask.shape == result.parameters.shape == (0,)
    assert result.fault.check == -1


# Each problem's states, parameters, interval, initial state and number of invariants, as
# the Julia and Rust runtimes define them.
WAVE = [1 + 0.5 * math.sin(2 * math.pi * ((c + 0.5) / 64)) for c in range(64)]
DEFINITIONS = {
    "forced_decay": ("u", {"k": 2.0, "omega": 3.0}, (0, 2), [1.0], 0),
    "van_der_pol/nonstiff": ("y z", {"mu": 1.0}, (0, 6.3), [2.0, 0.0], 0),
    "van_der_pol/stiff": ("y z", {"mu": 1000.0}, (0, 1), [2.0, 0.0], 0),
    "robertson": ("y1 y2 y3", {"k1": 0.04, "k2": 3e7, "k3": 1e4}, (0, 40), [1.0, 0.0, 0.0], 1),
    "photostationary_cells": (
        "NO2 NO O3",
        {"j0": 1e-2, "k": 4.4e-4, "omega": 2 * math.pi / 3600},
        (0, 3600),
        [10.0] * 16 + [5.0] * 16 + [40.0] * 16,
        32,
    ),
    "advection_reaction": (
        "A B",
        {"v": 1.0, "k1": 50.0, "k2": 25.0},
        (0, 0.5),
        WAVE + [0.0] * 64,
        1,
    ),
    "source_decay_map": ("u", {"a": 1.0, "r": 0.5}, (0, 4), [0.0], 0),
}


@pytest.mark.parametrize("name", TERM_PROBLEMS)
def test_definition(name):
    states, parameters, tspan, u0, invariants = DEFINITIONS[name]
    problem = toy_problem(f"toy:{name}")
    assert problem.name == name
    assert [variable.name for variable in problem.layout.variables] == states.split()
    assert dict(zip(problem.param_names, problem.p.tolist(), strict=True)) == parameters
    assert problem.tspan == tspan
    # NumPy's sine and the C library's may differ in the last bit.
    np.testing.assert_allclose(problem.u0, u0, rtol=2 * EPS)
    assert problem.invariant_values(problem.u0).size == invariants


@pytest.mark.parametrize("name", TERM_PROBLEMS)
def test_invariants(name, rng):
    problem = toy_problem(name)
    p = jnp.asarray(problem.p)
    for u, t in points(problem, rng):
        tendency, scale = np.zeros_like(u), np.zeros_like(u)
        for key, operator in problem.operators.items():
            tendency[operator.writes] += operator.rhs(jnp.asarray(u), p, t, ()).value
            scale[operator.writes] += sums(FORMULAS[key][0](u, problem.p, t))[1]
        # The tendencies cancel to the rounding of their own terms and of their sum.
        assert np.all(
            abs(problem.invariant_values(tendency))
            <= u.size * EPS * problem.invariant_values(scale)
        )


def test_photochemistry_invariants_match_the_weight_vectors(rng):
    problem = toy_problem("photostationary_cells")
    states = rng.normal(size=(4, problem.u0.size))
    one = np.eye(16)
    zero = np.zeros_like(one)
    weights = np.block([[one, one, zero], [one, zero, one]])
    assert callable(problem.invariants)
    np.testing.assert_array_equal(problem.invariant_values(states), states @ weights.T)


@pytest.mark.parametrize("name", ["brusselator", "van_der_pol", "robertson/stiff", ""])
def test_unknown_problem(name):
    with pytest.raises(ConfigError, match="unknown toy problem"):
        toy_problem(name)


# Those with algebraic unknowns


@pytest.mark.parametrize("name", [name for name in TOY_PROBLEMS if name not in TERM_PROBLEMS])
def test_the_derivatives_of_a_residual(name, rng):
    """Each is the derivative of its value, to the rounding of a few operations: 1e-13."""
    problem = toy_problem(name)
    u, p = problem.u0 + rng.uniform(0.1, 0.5, problem.u0.size), problem.p
    held = {"nu": 1.5 + 0.0 * u} if name.startswith("picard") else {}
    observeds = [e.observeds.frozen for e in problem.algebraic.values() if e.observeds]
    for operator in [*problem.operators.values(), *observeds]:
        layout = operator.layout
        exact = np.asarray(jax.jacfwd(lambda u, o=operator: o.value(u, p, held))(u))
        exact = exact[:, operator.writes]
        made = np.asarray(operator.derivative(u, p, held))
        if made.ndim == 3:
            whole = np.zeros(exact.shape)
            for cell in range(layout.cells):
                own = np.arange(cell, exact.shape[0], layout.cells)
                whole[np.ix_(own, own)] = made[:, :, cell]
            made = whole
        np.testing.assert_allclose(made, exact, rtol=1e-13, atol=1e-13)
