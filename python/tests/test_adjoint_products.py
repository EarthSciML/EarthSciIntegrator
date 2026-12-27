"""The products of the toy operators' derivatives, against automatic and finite differences."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator import toy_problem

CASES = [
    ("forced_decay", "decay"),
    ("van_der_pol/nonstiff", "oscillator"),
    ("robertson", "kinetics"),
    ("photostationary_cells", "photochemistry"),
    ("advection_reaction", "transport"),
    ("advection_reaction", "reaction"),
    ("source_decay_map", "source"),
]
PRODUCTS = ("vjp_u", "vjp_p", "hess_u", "hess_p", "ft_vjp_u", "ft_vjp_p")
ROUNDING = 1e-13
"""Two ways to sum the same terms, relative to the largest element of either."""


def differs(a, b):
    """Return the largest difference relative to the largest element."""
    return float(np.max(np.abs(np.asarray(a) - b)) / max(np.max(np.abs(b)), 1e-300))


@pytest.fixture(params=CASES, ids=lambda case: case[1])
def sampled(request):
    """An operator, a state that is not the initial one, and random cotangents."""
    name, operator = request.param
    problem, random = toy_problem(name), np.random.default_rng(4)
    operator = problem.operators[operator]
    u = random.uniform(0.5, 2.0, problem.u0.size)
    p = problem.p * random.uniform(0.5, 1.5, problem.p.size)
    if name == "robertson":
        p = np.array([0.7, 1.3, 2.1])  # so that no term is lost among the others
    count = operator.writes.size
    w, mu = random.normal(size=count), random.normal(size=(3, count))
    return operator, u, p, 0.37, w, mu, random.normal(size=(3, u.size))


def contracted(sampled, product):
    """Return the scalar function of the state and the parameters that a product differentiates."""
    operator, _, _, t, w, mu, v = sampled

    def function(u, p):
        if product.startswith("ft"):
            return w @ operator.ft(u, p, t, ()).value
        if product.startswith("vjp"):
            return w @ operator.rhs(u, p, t, ()).value
        rows = [jax.jvp(lambda u: operator.rhs(u, p, t, ()).value, (u,), (x,))[1] for x in v]
        return jnp.sum(mu * jnp.stack(rows))

    return function


def made(sampled, product):
    operator, u, p, t, w, mu, v = sampled
    arguments = (mu, v) if product.startswith("hess") else (w,)
    return operator, getattr(operator, product)(jnp.asarray(u), jnp.asarray(p), t, (), *arguments)


@pytest.mark.parametrize("product", PRODUCTS)
def test_against_automatic_differentiation(sampled, product):
    _, u, p, *_ = sampled
    _, evaluation = made(sampled, product)
    argument = 0 if product.endswith("u") else 1
    exact = jax.grad(contracted(sampled, product), argument)(jnp.asarray(u), jnp.asarray(p))
    assert evaluation.value.shape == exact.shape
    assert evaluation.fault.check == -1
    assert differs(evaluation.value, exact) < ROUNDING


@pytest.mark.parametrize("product", PRODUCTS)
def test_against_finite_differences(sampled, product):
    """Central differences of size 1e-5: their error is about 1e-10 plus rounding over 1e-5."""
    _, u, p, *_ = sampled
    _, evaluation = made(sampled, product)
    function = jax.jit(contracted(sampled, product))
    x = u if product.endswith("u") else p
    for direction in np.random.default_rng(1).normal(size=(3, x.size)):
        shift = 1e-5 * direction * np.abs(x)
        ends = [(u + s, p) if x is u else (u, p + s) for s in (shift, -shift)]
        change = float(function(*ends[0]) - function(*ends[1])) / 2
        scale = max(np.sum(np.abs(np.asarray(evaluation.value) * shift)), 1e-300)
        size = 1e-5 * abs(float(function(u, p)))
        assert abs(change - np.asarray(evaluation.value) @ shift) <= 1e-7 * max(scale, size)


def test_products_that_the_flags_make_zero(sampled):
    operator, *_ = sampled
    if operator.linear_in_u:
        assert not np.any(made(sampled, "hess_u")[1].value)
    if not operator.depends_on_t:
        assert not np.any(made(sampled, "ft_vjp_u")[1].value)
        assert not np.any(made(sampled, "ft_vjp_p")[1].value)


def test_decay_map():
    problem, dt, t = toy_problem("source_decay_map"), jnp.float64(0.3), 1.0
    operator, mask = problem.maps["decay"], jnp.zeros(0, jnp.uint8)
    u, p, w = jnp.array([1.7]), jnp.array([1.1, 0.6]), jnp.array([-0.8])

    def value(u, p):
        return operator.apply(u, p, t, dt, ()).value

    out, pullback = jax.vjp(value, u, p)
    by_u, by_p = pullback(w)
    products = operator.map_vjp(u, p, t, dt, (), mask, w)
    assert differs(products.u, by_u) < ROUNDING
    assert differs(products.p, by_p) < ROUNDING
    v = jnp.array([0.4]), jnp.array([0.2, -1.5])
    tangent = jax.jvp(value, (u, p), v)[1]
    assert differs(operator.map_jvp(u, p, t, dt, (), mask, *v).value, tangent) < ROUNDING
    ends = [value(u + s * v[0], p + s * v[1]) for s in (1e-5, -1e-5)]
    # Second-order differences, whose error here is about 1e-10.
    assert differs((ends[0] - ends[1]) / 2e-5, tangent) < 1e-8
    np.testing.assert_array_equal(operator.apply_frozen(u, p, t, dt, (), mask).value, out)
