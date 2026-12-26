"""A small system with one algebraic equation in every cell, and the nodes that integrate it.

    x' = -k x + z + a sin(t)
    y' = x z - s y
    0  = z^3 + s z - x - b

Its Jacobian with respect to the unknown z, 3 z^2 + s, is positive, so z is a function of x. The
two right-hand sides and the equation are operators of their own, `f` and `g`. Of the parameters,
`f` alone reads k and a, `g` alone reads b, and both read s.
"""

from copy import copy
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from earthsci_integrator.operators.interface import (
    AlgebraicEquations,
    Couplings,
    DenseLayout,
    ok,
    places_among,
)
from earthsci_integrator.problem import Problem, StateLayout, StateVariable
from earthsci_integrator.schedule import (
    Control,
    Converged,
    CoupledNode,
    LinsolveSpec,
    Newton,
    NonlinearMethod,
)
from plain_adjoint import with_products

P = np.array([2.0, 0.4, 1.0, 0.1])
"""k, a, s and b."""
DENSE = LinsolveSpec(kind="dense_lu")
METHODS = ("Rodas3", "Rodas4", "Rodas5P", "TRBDF2", "Kvaerno3", "Kvaerno4")
ESDIRK = METHODS[3:]
INITIALIZE = NonlinearMethod(
    iteration=Newton(),
    linsolve=DENSE,
    linesearch="backtracking",
    converged=Converged(residual=1e-13),
    maxiter=100,
)


def slopes(xp, u, p, t):
    x, y, z = u
    return -p[0] * x + z + p[1] * xp.sin(t), x * z - p[2] * y


def equation(u, p):
    x, _, z = u
    return z**3 + p[2] * z - x - p[3]


class Part:
    """The right-hand sides or the equations, of every cell."""

    linear_in_u = False
    buffers = frozenset()
    couplings = Couplings(locality="pointwise", cell_axes=("cell",))

    def __init__(self, name, cells, own, value, depends_on_t):
        self.name, self.cells, self.own, self.value = name, cells, own, value
        self.depends_on_t = depends_on_t
        self.writes = (np.array(own)[:, None] * cells + np.arange(cells)).ravel()
        self.reads = np.arange(3 * cells)
        self.layout = DenseLayout(self.reads)
        row, column, cell = np.meshgrid(own, range(3), range(cells), indexing="ij")
        self.entries = (row * cells + cell).ravel(), (column * cells + cell).ravel()

    def rhs(self, u, p, t, forcing):
        return ok(jnp.concatenate(self.value(jnp, u.reshape(3, self.cells), p, t)))

    def jac(self, u, p, t, forcing):
        def of_cell(cell):
            return jnp.stack(self.value(jnp, cell, p, t))

        each = jax.vmap(jax.jacfwd(of_cell), in_axes=1, out_axes=2)(u.reshape(3, self.cells))
        places = [places_among(x, self.layout.positions) for x in self.entries]
        inside = np.maximum(*places) < self.layout.positions.size
        rows, columns = (x[inside] for x in places)
        stored = jnp.zeros(self.layout.shape)
        if isinstance(self.layout, DenseLayout):
            return ok(stored.at[rows, columns].set(each.ravel()[inside]))
        flat = stored.ravel().at[self.layout.places(rows, columns)].set(each.ravel()[inside])
        return ok(flat.reshape(self.layout.shape))

    def stored_as(self, layout):
        operator = copy(self)
        operator.layout = layout
        return operator

    def ft(self, u, p, t, forcing):
        return ok(jax.jacfwd(lambda t: self.rhs(u, p, t, forcing).value)(t))


class OfOneCell:
    """The equation of one cell, as an operator of its own."""

    linear_in_u = depends_on_t = False
    buffers = frozenset()

    def __init__(self, name, equations, cell):
        self.name, self.whole, self.cell = name, equations, cell
        self.writes, self.reads = equations.writes[[cell]], equations.reads
        self.layout = equations.layout
        if hasattr(equations, "vjp_u"):
            with_products(self)
            self.reads = equations.reads

    def rhs(self, u, p, t, forcing):
        return ok(self.whole.rhs(u, p, t, forcing).value[self.cell][None])

    def jac(self, u, p, t, forcing):
        jacobian = self.whole.jac(u, p, t, forcing).value
        return ok(jnp.zeros_like(jacobian).at[self.writes[0]].set(jacobian[self.writes[0]]))


def algebraic_problem(cells=1, *, z=0.3, products=False):
    """Return the system. Its unknowns start at `z`, which does not solve the equation."""
    parts = (
        Part("f", cells, (0, 1), slopes, True),
        Part("g", cells, (2,), lambda xp, u, p, t: (equation(u, p),), False),
    )
    if products:
        for part in parts:
            with_products(part)
            part.reads = np.arange(3 * cells)
    x = 1.0 + 0.5 * np.arange(cells) / cells
    return Problem(
        name="algebraic",
        layout=StateLayout(
            tuple(StateVariable(v, i * cells, (cells,), ("cell",)) for i, v in enumerate("xyz"))
        ),
        u0=np.concatenate([x, 0.5 * x, np.full(cells, z)]),
        param_names=("k", "a", "s", "b"),
        p=P,
        tspan=(0.0, 1.0),
        operators={part.name: part for part in parts},
        algebraic={"g": AlgebraicEquations()},
    )


def by_cell(node, problem):
    """Return a node and its problem with an operator for each equation, the last first."""
    whole = problem.operators["g"]
    parts = {f"g{c}": OfOneCell(f"g{c}", whole, c) for c in reversed(range(whole.cells))}
    problem = replace(
        problem,
        operators={"f": problem.operators["f"], **parts},
        algebraic=dict.fromkeys(parts, AlgebraicEquations()),
    )
    return replace(node, operators=("f", *parts), algebraic=tuple(parts)), problem


def coupled(alg, node_id="root", *, dt=0.125, initialize=INITIALIZE, linsolve=DENSE, **options):
    """Return the node that integrates it. With `dt` `None` the node chooses its steps."""
    if dt is None:
        options.setdefault("control", Control(reltol=1e-7, abstol=1e-9))
    return CoupledNode(
        id=node_id, operators=("f", "g"), algebraic=("g",), alg=alg, dt=dt, linsolve=linsolve,
        initialize=initialize, **options,
    )  # fmt: skip


def root_of(x, p):
    """Return the z of each x, by bisection."""
    low, high = np.full_like(x, -10.0), np.full_like(x, 10.0)
    for _ in range(200):
        middle = 0.5 * (low + high)
        above = equation((x, None, middle), p) > 0
        low, high = np.where(above, low, middle), np.where(above, middle, high)
    return 0.5 * (low + high)
