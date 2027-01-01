"""The transposed products of a leaf's equations, against automatic differentiation.

`test_adjoint_products` checks those of each operator. Here they are summed over the operators
of a leaf, which advances only some of the model's states.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agree import assert_agree
from earthsci_integrator import toy_problem
from earthsci_integrator.adjoint.equations import AdjointEquations, Wanted
from earthsci_integrator.program.forcing import ForcingEpochs
from exact_operators import cell_problem
from plain_adjoint import with_products

CELLS, T = 3, 0.37
ROUNDING = 1e-12
"""Two ways to sum the same few terms, relative to the largest element."""


def equations(names, by_parameters=True):
    """Return the equations of a leaf with these operators of the problem `cells`.

    `advection` writes the first half of the states, and `forced` depends on time.
    """
    problem = cell_problem(CELLS)
    plain = problem.operators["advection"].rhs

    def forced(u, p, t, forcing):
        made = plain(u, p, t, forcing)
        return made._replace(value=made.value * u[:CELLS] * t**3)

    operators = {**problem.operators}
    operators["advection"].rhs = forced
    operators["advection"].depends_on_t = True
    operators["advection"].linear_in_u = False
    chosen = tuple(with_products(operators[name]) for name in names)
    states = np.unique(np.concatenate([operator.writes for operator in chosen]))
    leaf = AdjointEquations(
        operators=chosen,
        parts=tuple(np.searchsorted(states, operator.writes) for operator in chosen),
        states=states,
        model=jnp.zeros(2 * CELLS),
        p=jnp.asarray(problem.p),
        forcing=ForcingEpochs(()),
        wanted=Wanted(problem.p.size, by_parameters),
    )
    return leaf, problem.u0[states]


def slope(leaf, u, p, t):
    total = jnp.zeros_like(u)
    for operator, part in zip(leaf.operators, leaf.parts, strict=True):
        total = total.at[part].add(operator.rhs(leaf.place(u), p, t, ()).value)
    return total


def of_jacobian(leaf, mu, v):
    def value(u, p):
        rows = [jax.jvp(lambda u: slope(leaf, u, p, T), (u,), (x,))[1] for x in v]
        return jnp.sum(mu * jnp.stack(rows))

    return value


def assert_is_gradient(made, value, u, p):
    by_u, by_p = jax.grad(value, (0, 1))(jnp.asarray(u), p)
    assert made.fault.check == -1
    for found, exact in ((made.u, by_u), (made.p, by_p)):
        assert np.max(np.abs(exact)) > 0
        np.testing.assert_allclose(found, exact, rtol=0, atol=ROUNDING * np.max(np.abs(exact)))


@pytest.mark.parametrize("names", [("advection",), ("reaction",), ("advection", "reaction")])
def test_the_products_of_a_leaf(names):
    leaf, u = equations(names)
    random = np.random.default_rng(3)
    w, mu, v = random.normal(size=u.size), *random.normal(size=(2, 2, u.size))
    made = leaf.vjp(u, T, w)
    assert_is_gradient(made, lambda u, p: w @ slope(leaf, u, p, T), u, leaf.p)
    alone = leaf.vjp(u, T, w, of_state=False)
    assert_agree(alone.p, made.p)
    assert not np.any(alone.u)
    assert_is_gradient(leaf.of_jacobian(u, T, mu, v), of_jacobian(leaf, mu, v), u, leaf.p)
    if "advection" in names:

        def by_time(u, p):
            return w @ jax.jvp(lambda t: slope(leaf, u, p, t), (T,), (1.0,))[1]

        assert_is_gradient(leaf.of_time_derivative(u, T, w), by_time, u, leaf.p)


def test_some_of_the_operators():
    """Each part of a split right-hand side covers the leaf's states."""
    leaf, u = equations(("advection", "reaction"))
    w = np.random.default_rng(5).normal(size=(1, u.size))
    whole = leaf.of_jacobian(u, T, w, w)
    parts = [leaf.only(chosen).of_jacobian(u, T, w, w) for chosen in ((1, 0), (0, 1))]
    np.testing.assert_allclose(parts[0].u + parts[1].u, whole.u, rtol=1e-12)
    np.testing.assert_allclose(parts[0].p + parts[1].p, whole.p, rtol=1e-12)
    assert not np.any(leaf.only((0, 0)).vjp(u, T, w[0]).u)


def test_no_product_of_the_parameters_unless_asked_for():
    leaf, u = equations(("reaction",), by_parameters=False)
    del leaf.operators[0].hess_p, leaf.operators[0].vjp_p
    w = np.ones((1, u.size))
    assert not np.any(leaf.of_jacobian(u, T, w, w).p)
    assert not np.any(leaf.vjp(u, T, w[0]).p)


@pytest.mark.parametrize("name", ["robertson", "photostationary_cells", "van_der_pol/stiff"])
def test_the_jacobian_is_symmetric_in_what_it_is_differentiated_by(name):
    """The second derivatives commute: mu' J(u; v) w is the same with v and w exchanged."""
    problem = toy_problem(name)
    (operator,) = problem.operators.values()
    random = np.random.default_rng(7)
    u = random.uniform(0.5, 2.0, problem.u0.size)
    mu, v, w = random.normal(size=(3, 1, u.size))
    products = [
        float(operator.hess_u(jnp.asarray(u), jnp.asarray(problem.p), T, (), mu, x).value @ y[0])
        for x, y in ((v, w), (w, v))
    ]
    assert products[0] == pytest.approx(products[1], rel=1e-10)
