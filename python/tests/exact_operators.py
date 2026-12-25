"""Small polynomial operators for testing kernels and schedule nodes.

They use only additions, subtractions and multiplications, so a plain-Python step on the
same formulas differs from a compiled one by the rounding of those alone. Each formula is
a function of the array namespace, which lets a test evaluate it with NumPy. This is test
code: the package does not ship it.
"""

from types import ModuleType

import jax.numpy as jnp
import numpy as np

from earthsci_integrator.operators.interface import (
    BlockDiagonalLayout,
    DenseLayout,
    Evaluation,
    MapEvaluation,
    no_document_fault,
    ok,
)
from earthsci_integrator.problem import Problem, StateLayout


class Quadratic:
    """A dense operator that depends on time.

    u0' = p0 u1 + p1 t^2 and u1' = -p0 u0 - p1 u0 u1, over the first two states.
    """

    name = "quadratic"
    writes = np.array([0, 1])
    reads = np.array([0, 1])
    depends_on_t = True
    linear_in_u = False
    layout = DenseLayout(np.array([0, 1]))

    @staticmethod
    def values(xp: ModuleType, u, p, t):
        return xp.stack([p[0] * u[1] + p[1] * t * t, -p[0] * u[0] - p[1] * u[0] * u[1]])

    def rhs(self, u, p, t, forcing) -> Evaluation:
        return ok(self.values(jnp, u, p, t))

    def jac(self, u, p, t, forcing) -> Evaluation:
        zero = jnp.zeros_like(u[0])
        return ok(
            jnp.stack(
                [
                    jnp.stack([zero, p[0] + zero]),
                    jnp.stack([-p[0] - p[1] * u[1], -p[1] * u[0]]),
                ]
            )
        )

    def ft(self, u, p, t, forcing) -> Evaluation:
        return ok(jnp.stack([2.0 * p[1] * t, 0.0 * t]))


class CellReaction:
    """A block-diagonal operator: a' = -p0 a b, b' = p0 a b - p1 b in each cell."""

    name = "reaction"
    depends_on_t = False
    linear_in_u = False

    def __init__(self, cells: int) -> None:
        self.cells = cells
        self.writes = np.arange(2 * cells)
        self.reads = self.writes
        self.layout = BlockDiagonalLayout(self.writes, cells=cells, block_size=2)

    def values(self, xp: ModuleType, u, p, t):
        a, b = u[: self.cells], u[self.cells :]
        rate = p[0] * a * b
        return xp.concatenate([-rate, rate - p[1] * b])

    def rhs(self, u, p, t, forcing) -> Evaluation:
        return ok(self.values(jnp, u, p, t))

    def jac(self, u, p, t, forcing) -> Evaluation:
        a, b = u[: self.cells], u[self.cells :]
        return ok(
            jnp.stack(
                [
                    jnp.stack([-p[0] * b, -p[0] * a]),
                    jnp.stack([p[0] * b, p[0] * a - p[1]]),
                ]
            )
        )

    def ft(self, u, p, t, forcing) -> Evaluation:
        return ok(jnp.zeros_like(u))


class Advection:
    """A linear operator that couples neighbours: a_i' = p2 (a_{i-1} - a_i), periodic.

    It writes only the first of the two species, so a leaf over it advances part of the
    state.
    """

    name = "advection"
    depends_on_t = False
    linear_in_u = True

    def __init__(self, cells: int) -> None:
        self.cells = cells
        self.writes = np.arange(cells)
        self.reads = self.writes
        self.layout = DenseLayout(self.writes)

    def values(self, xp: ModuleType, u, p, t):
        a = u[: self.cells]
        return p[2] * (xp.roll(a, 1) - a)

    def rhs(self, u, p, t, forcing) -> Evaluation:
        return ok(self.values(jnp, u, p, t))

    def jac(self, u, p, t, forcing) -> Evaluation:
        identity = jnp.eye(self.cells, dtype=u.dtype)
        return ok(p[2] * (jnp.roll(identity, -1, axis=1) - identity))

    def ft(self, u, p, t, forcing) -> Evaluation:
        return ok(jnp.zeros(self.cells, u.dtype))


class SwapAndCount:
    """A map that exchanges the first two states and adds the step size to parameter 0.

    Both new states come from the state before the map, which a map applied one target at
    a time would get wrong.
    """

    name = "swap"
    writes = np.array([0, 1])
    param_writes = np.array([0])

    def apply(self, u, p, t, dt, forcing) -> MapEvaluation:
        return MapEvaluation(
            value=jnp.stack([u[1], u[0]]),
            parameters=(p[0] + dt)[None],
            mask=jnp.zeros(0, jnp.uint8),
            fault=no_document_fault(),
        )


def small_problem() -> Problem:
    """Two states under `quadratic`, with the map `swap`."""
    return Problem(
        name="small",
        layout=StateLayout.of({"x": (), "y": ()}),
        u0=np.array([1.0, -0.5]),
        param_names=("p0", "p1"),
        p=np.array([0.75, 0.3]),
        tspan=(0.0, 1.0),
        operators={"quadratic": Quadratic()},
        maps={"swap": SwapAndCount()},
    )


def cell_problem(cells: int = 13) -> Problem:
    """Two species in a row of cells under `advection` and `reaction`."""
    position = np.arange(cells) / cells
    return Problem(
        name="cells",
        layout=StateLayout.of({"a": (cells,), "b": (cells,)}),
        u0=np.concatenate([1.0 + position, 0.5 + position * position]),
        param_names=("p0", "p1", "p2"),
        p=np.array([0.6, 0.2, 1.5]),
        tspan=(0.0, 1.0),
        operators={"advection": Advection(cells), "reaction": CellReaction(cells)},
    )
