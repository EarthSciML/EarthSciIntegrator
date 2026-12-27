"""Stiff toy problems whose operators say what their Jacobians join.

Each rate is a function of the state's arrays by name. Its Jacobian is differentiated by JAX,
and its entries are those that are not zero at a random state.
"""

from copy import copy

import jax
import jax.numpy as jnp
import numpy as np

from earthsci_integrator.operators.interface import (
    BlockDiagonalLayout,
    Couplings,
    DenseLayout,
    ok,
    places_among,
)
from earthsci_integrator.problem import Problem, StateLayout, StateVariable


class Structured:
    """An operator over whole states. It stores its Jacobian as a dense matrix, as blocks of
    `cells`, or as a leaf's."""

    depends_on_t = True
    linear_in_u = False
    reads = None

    def __init__(self, name, model, writes, rate, couplings, cells=None):
        self.name, self.model, self.rate, self.couplings = name, model, rate, couplings
        self.states = [state for state in model.variables if state.name in writes]
        self.writes = np.concatenate(
            [state.offset + np.arange(state.size) for state in self.states]
        )
        self.layout = DenseLayout(self.writes)
        u = np.random.default_rng(3).uniform(1, 2, sum(s.size for s in model.variables))
        rows, columns = np.nonzero(self._matrix(jnp.asarray(u), 0.3))
        self.entries = self.writes[rows], self.writes[columns]
        if cells is not None:
            self.layout = BlockDiagonalLayout(self.writes, cells, self.writes.size // cells)

    def _value(self, u, t):
        arrays = {
            state.name: u[state.offset : state.offset + state.size].reshape(state.shape, order="F")
            for state in self.model.variables
        }
        rates = self.rate(arrays, t)
        return jnp.concatenate([rates[state.name].ravel(order="F") for state in self.states])

    def _matrix(self, u, t):
        return jax.jacfwd(self._value)(u, t)[:, self.writes]

    def rhs(self, u, p, t, forcing):
        return ok(self._value(u, t))

    def ft(self, u, p, t, forcing):
        return ok(jax.jacfwd(self._value, argnums=1)(u, t))

    def jac(self, u, p, t, forcing):
        matrix = self._matrix(u, t)
        if isinstance(self.layout, DenseLayout):
            return ok(matrix)
        rows, columns = (places_among(x, self.layout.positions) for x in self.entries)
        inside = np.maximum(rows, columns) < self.layout.positions.size
        own = tuple(places_among(x[inside], self.writes) for x in self.entries)
        stored = jnp.zeros(self.layout.shape).ravel()
        stored = stored.at[self.layout.places(rows[inside], columns[inside])].add(matrix[own])
        return ok(stored.reshape(self.layout.shape))

    def stored_as(self, layout):
        operator = copy(self)
        operator.layout = layout
        return operator


def problem_of(states, *operators):
    """`states` maps names to shapes as index set and size, and `operators` holds the name, the
    written states, the rate, the couplings and perhaps the cells of each."""
    shapes = {name: tuple(size for _, size in axes) for name, axes in states.items()}
    model = StateLayout(
        tuple(
            StateVariable(v.name, v.offset, v.shape, index_sets=tuple(s for s, _ in states[v.name]))
            for v in StateLayout.of(shapes).variables
        )
    )
    made = [Structured(name, model, *rest) for name, *rest in operators]
    count = sum(variable.size for variable in model.variables)
    return Problem(
        name="structured",
        layout=model,
        u0=1.0 + 0.5 * np.sin(1.0 + np.arange(count)),
        param_names=(),
        p=np.zeros(0),
        tspan=(0.0, 1.0),
        operators={operator.name: operator for operator in made},
    )


LEVELS, COLUMNS = 6, 3
_A = (("lev", LEVELS), ("x", COLUMNS))


def _mixed(a, strength):
    """Return the rate of mixing along the first axis, which conserves the sum."""
    flux = strength * (a[1:] - a[:-1])
    zero = jnp.zeros_like(a[:1])
    return jnp.diff(jnp.concatenate([zero, flux, zero]), axis=0)


def _reaction(u, t):
    rate = 800.0 * (u["a"] - 0.5 * u["b"]) + 2.0 * u["a"] * u["b"] - t
    return {"a": -rate, "b": rate - u["b"] ** 2}


def column_problem(*, border):
    """Two species mixed in each column, which react in each level. With `border`, the lowest
    level exchanges with a pool that belongs to the column."""

    def mixing(u, t):
        a, b = _mixed(u["a"], 300.0), _mixed(u["b"], 200.0)
        if not border:
            return {"a": a, "b": b}
        gain = 500.0 * (u["pool"] - u["a"][0])
        return {"a": a.at[0].add(gain), "b": b, "pool": -gain - u["pool"] ** 2}

    states = {"a": _A, "b": _A} | ({"pool": (("x", COLUMNS),)} if border else {})
    return problem_of(
        states,
        ("mixing", list(states), mixing, Couplings(locality="column", vertical=("lev",))),
        ("reaction", ["a", "b"], _reaction, Couplings(locality="pointwise", cell_axes=())),
    )


CELLS, SPECIES = 4, 8


def cell_problem():
    """Species of an array that all react with one other state of their cell."""
    k = jnp.asarray(10.0 ** np.linspace(0, 3, SPECIES))

    def exchange(u, t):
        rate = k[:, None] * (u["q"] - u["free"]) + 0.1 * u["q"] ** 2
        return {"q": -rate, "free": jnp.sum(rate, axis=0) - 50.0 * u["free"] ** 2 + t}

    return problem_of(
        {"q": (("species", SPECIES), ("x", CELLS)), "free": (("x", CELLS),)},
        ("exchange", ["q", "free"], exchange, Couplings(locality="stencil", cell_axes=("x",))),
    )


def scalar_problem():
    """Four species of a cell in a chain of reactions, with the plan's elimination order."""

    def chain(u, t):
        ab, bc = 900.0 * u["a"] * (1.0 + 0.01 * u["b"]), u["b"] * u["c"]
        return {
            "a": -ab + 10.0 * u["c"],
            "b": ab - bc - 200.0 * u["b"],
            "c": bc - 10.0 * u["c"],
            "d": 200.0 * u["b"] - 5.0 * u["d"] * (1.0 + t),
        }

    couplings = Couplings(locality="pointwise", cell_axes=(), elimination=tuple("dacb"))
    return problem_of(
        {name: (("x", CELLS),) for name in "abcd"}, ("chain", list("abcd"), chain, couplings, CELLS)
    )
