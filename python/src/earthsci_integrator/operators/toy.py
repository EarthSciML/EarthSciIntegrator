"""The hand-written toy problems of spec/toy-problems.md §1.

The derivatives are written by hand, as the specification asks, so that running these
problems tests them too.
"""

import math
from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from ..errors import ConfigError
from ..numerics import require_64_bit
from ..problem import Problem, StateLayout, StateVariable
from .interface import (
    BlockDiagonalLayout,
    DenseLayout,
    Evaluation,
    Forcing,
    MapEvaluation,
    MapProducts,
    MatrixLayout,
    no_document_fault,
    ok,
)
from .toy_algebraic import ALGEBRAIC_PROBLEMS


def _matrix(rows: Sequence[Sequence[jax.Array | float]], like: jax.Array) -> jax.Array:
    """Return the array indexed (row, column, ...) of entries that broadcast to `like`."""
    return jnp.stack(
        [
            jnp.stack(
                [jnp.broadcast_to(jnp.asarray(entry, like.dtype), like.shape) for entry in row]
            )
            for row in rows
        ]
    )


class _ToyOperator:
    """What the toy operators share: each reads only the states it writes.

    The derivatives here are those of an operator that does not depend on time and is linear
    in the state.
    """

    name: str
    depends_on_t = False
    linear_in_u = False

    def __init__(self, layout: MatrixLayout) -> None:
        self.layout = layout
        self.writes = layout.positions
        self.reads = layout.positions

    def ft(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        return ok(jnp.zeros(self.writes.size, u.dtype))

    def hess_u(
        self,
        u: jax.Array,
        p: jax.Array,
        t: jax.Array,
        forcing: Forcing,
        mu: jax.Array,
        v: jax.Array,
    ) -> Evaluation:
        return ok(jnp.zeros_like(u))

    def ft_vjp_u(
        self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing, w: jax.Array
    ) -> Evaluation:
        return ok(jnp.zeros_like(u))

    def ft_vjp_p(
        self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing, w: jax.Array
    ) -> Evaluation:
        return ok(jnp.zeros_like(p))


class Decay(_ToyOperator):
    """u' = -k u + sin(omega t), with the parameters (k, omega)."""

    name = "decay"
    depends_on_t = True
    linear_in_u = True

    def __init__(self) -> None:
        super().__init__(DenseLayout(np.arange(1)))

    def rhs(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        return ok(-p[0] * u + jnp.sin(p[1] * t))

    def jac(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        return ok(_matrix([[-p[0]]], u[0]))

    def ft(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        return ok((p[1] * jnp.cos(p[1] * t))[None])

    def vjp_u(
        self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing, w: jax.Array
    ) -> Evaluation:
        return ok(-p[0] * w)

    def vjp_p(
        self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing, w: jax.Array
    ) -> Evaluation:
        return ok(jnp.stack([-u[0] * w[0], t * jnp.cos(p[1] * t) * w[0]]))

    def hess_p(
        self,
        u: jax.Array,
        p: jax.Array,
        t: jax.Array,
        forcing: Forcing,
        mu: jax.Array,
        v: jax.Array,
    ) -> Evaluation:
        return ok(jnp.stack([-jnp.sum(mu * v), jnp.zeros(())]))

    def ft_vjp_p(
        self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing, w: jax.Array
    ) -> Evaluation:
        angle = p[1] * t
        return ok(jnp.stack([jnp.zeros(()), (jnp.cos(angle) - angle * jnp.sin(angle)) * w[0]]))


class Oscillator(_ToyOperator):
    """y' = z and z' = mu (1 - y^2) z - y, with the parameter (mu)."""

    name = "oscillator"

    def __init__(self) -> None:
        super().__init__(DenseLayout(np.arange(2)))

    def rhs(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        (y, z), mu = u, p[0]
        return ok(jnp.stack([z, mu * (1.0 - y * y) * z - y]))

    def jac(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        (y, z), mu = u, p[0]
        return ok(_matrix([[0.0, 1.0], [-2.0 * mu * y * z - 1.0, mu * (1.0 - y * y)]], y))

    def vjp_u(
        self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing, w: jax.Array
    ) -> Evaluation:
        (y, z), mu = u, p[0]
        return ok(jnp.stack([(-2.0 * mu * y * z - 1.0) * w[1], w[0] + mu * (1.0 - y * y) * w[1]]))

    def vjp_p(
        self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing, w: jax.Array
    ) -> Evaluation:
        y, z = u
        return ok(((1.0 - y * y) * z * w[1])[None])

    def hess_u(
        self,
        u: jax.Array,
        p: jax.Array,
        t: jax.Array,
        forcing: Forcing,
        mu: jax.Array,
        v: jax.Array,
    ) -> Evaluation:
        (y, z), stiffness = u, p[0]
        by_y, by_z = jnp.sum(mu[:, 1] * v[:, 0]), jnp.sum(mu[:, 1] * v[:, 1])
        return ok(-2.0 * stiffness * jnp.stack([z * by_y + y * by_z, y * by_y]))

    def hess_p(
        self,
        u: jax.Array,
        p: jax.Array,
        t: jax.Array,
        forcing: Forcing,
        mu: jax.Array,
        v: jax.Array,
    ) -> Evaluation:
        y, z = u
        return ok(jnp.sum(mu[:, 1] * (-2.0 * y * z * v[:, 0] + (1.0 - y * y) * v[:, 1]))[None])


class Kinetics(_ToyOperator):
    """Robertson's reactions among (y1, y2, y3), with the parameters (k1, k2, k3)."""

    name = "kinetics"

    def __init__(self) -> None:
        super().__init__(DenseLayout(np.arange(3)))

    def rhs(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        (y1, y2, y3), (k1, k2, k3) = u, p
        return ok(
            jnp.stack(
                [
                    -k1 * y1 + k3 * y2 * y3,
                    k1 * y1 - k3 * y2 * y3 - k2 * (y2 * y2),
                    k2 * (y2 * y2),
                ]
            )
        )

    def jac(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        (_, y2, y3), (k1, k2, k3) = u, p
        rows: list[list[jax.Array | float]] = [
            [-k1, k3 * y3, k3 * y2],
            [k1, -k3 * y3 - 2.0 * k2 * y2, -k3 * y2],
            [0.0, 2.0 * k2 * y2, 0.0],
        ]
        return ok(_matrix(rows, y2))

    def vjp_u(
        self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing, w: jax.Array
    ) -> Evaluation:
        (_, y2, y3), (k1, k2, k3) = u, p
        first, second = w[1] - w[0], w[2] - w[1]
        return ok(
            jnp.stack([k1 * first, -k3 * y3 * first + 2.0 * k2 * y2 * second, -k3 * y2 * first])
        )

    def vjp_p(
        self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing, w: jax.Array
    ) -> Evaluation:
        y1, y2, y3 = u
        first, second = w[1] - w[0], w[2] - w[1]
        return ok(jnp.stack([y1 * first, y2 * y2 * second, -y2 * y3 * first]))

    def hess_u(
        self,
        u: jax.Array,
        p: jax.Array,
        t: jax.Array,
        forcing: Forcing,
        mu: jax.Array,
        v: jax.Array,
    ) -> Evaluation:
        _, k2, k3 = p
        first, second = mu[:, 1] - mu[:, 0], mu[:, 2] - mu[:, 1]
        return ok(
            jnp.stack(
                [
                    jnp.zeros(()),
                    jnp.sum(-k3 * first * v[:, 2] + 2.0 * k2 * second * v[:, 1]),
                    jnp.sum(-k3 * first * v[:, 1]),
                ]
            )
        )

    def hess_p(
        self,
        u: jax.Array,
        p: jax.Array,
        t: jax.Array,
        forcing: Forcing,
        mu: jax.Array,
        v: jax.Array,
    ) -> Evaluation:
        _, y2, y3 = u
        first, second = mu[:, 1] - mu[:, 0], mu[:, 2] - mu[:, 1]
        return ok(
            jnp.stack(
                [
                    jnp.sum(first * v[:, 0]),
                    jnp.sum(2.0 * y2 * second * v[:, 1]),
                    -jnp.sum(first * (y3 * v[:, 1] + y2 * v[:, 2])),
                ]
            )
        )


class Photochemistry(_ToyOperator):
    """NO2 <-> NO + O3 in independent cells, each with its own phase of the sunlight.

    The states are (NO2, NO, O3) and the parameters (j0, k, omega).
    """

    name = "photochemistry"
    depends_on_t = True

    def __init__(self, cells: int) -> None:
        super().__init__(BlockDiagonalLayout(np.arange(3 * cells), cells=cells, block_size=3))
        self.phase = 2.0 * math.pi * np.arange(cells) / cells

    def _photolysis(self, p: jax.Array, t: jax.Array) -> jax.Array:
        return 0.5 * p[0] * (1.0 + jnp.sin(p[2] * t + self.phase))

    @staticmethod
    def _tendencies(rate: jax.Array) -> jax.Array:
        """Return the tendencies of the three species under the net loss of NO2 `rate`."""
        return jnp.concatenate([-rate, rate, rate])

    def rhs(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        no2, no, o3 = u.reshape(3, -1)
        return ok(self._tendencies(self._photolysis(p, t) * no2 - p[1] * no * o3))

    def jac(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        _, no, o3 = u.reshape(3, -1)
        rate = [self._photolysis(p, t), -p[1] * o3, -p[1] * no]
        return ok(_matrix([[-entry for entry in rate], rate, rate], no))

    def ft(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        no2, _, _ = u.reshape(3, -1)
        return ok(self._tendencies(0.5 * p[0] * jnp.cos(p[2] * t + self.phase) * p[2] * no2))

    @staticmethod
    def _of_rate(w: jax.Array) -> jax.Array:
        """Return, in each cell, the cotangent of the net loss of NO2 for one of the state.

        It is `_tendencies` transposed. `w` may have leading axes.
        """
        no2, no, o3 = jnp.moveaxis(w.reshape(*w.shape[:-1], 3, -1), -2, 0)
        return no + o3 - no2

    def vjp_u(
        self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing, w: jax.Array
    ) -> Evaluation:
        _, no, o3 = u.reshape(3, -1)
        rate = self._of_rate(w)
        return ok(
            jnp.concatenate([self._photolysis(p, t) * rate, -p[1] * o3 * rate, -p[1] * no * rate])
        )

    def vjp_p(
        self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing, w: jax.Array
    ) -> Evaluation:
        no2, no, o3 = u.reshape(3, -1)
        rate, angle = self._of_rate(w), p[2] * t + self.phase
        return ok(
            jnp.stack(
                [
                    jnp.sum(rate * 0.5 * (1.0 + jnp.sin(angle)) * no2),
                    -jnp.sum(rate * no * o3),
                    jnp.sum(rate * 0.5 * p[0] * jnp.cos(angle) * t * no2),
                ]
            )
        )

    def hess_u(
        self,
        u: jax.Array,
        p: jax.Array,
        t: jax.Array,
        forcing: Forcing,
        mu: jax.Array,
        v: jax.Array,
    ) -> Evaluation:
        _, no, o3 = jnp.moveaxis(v.reshape(v.shape[0], 3, -1), 1, 0)
        rate = self._of_rate(mu)
        by_no, by_o3 = -p[1] * jnp.sum(rate * o3, 0), -p[1] * jnp.sum(rate * no, 0)
        return ok(jnp.concatenate([jnp.zeros_like(by_no), by_no, by_o3]))

    def hess_p(
        self,
        u: jax.Array,
        p: jax.Array,
        t: jax.Array,
        forcing: Forcing,
        mu: jax.Array,
        v: jax.Array,
    ) -> Evaluation:
        _, no, o3 = u.reshape(3, -1)
        v_no2, v_no, v_o3 = jnp.moveaxis(v.reshape(v.shape[0], 3, -1), 1, 0)
        rate, angle = self._of_rate(mu), p[2] * t + self.phase
        return ok(
            jnp.stack(
                [
                    jnp.sum(rate * 0.5 * (1.0 + jnp.sin(angle)) * v_no2),
                    -jnp.sum(rate * (o3 * v_no + no * v_o3)),
                    jnp.sum(rate * 0.5 * p[0] * jnp.cos(angle) * t * v_no2),
                ]
            )
        )

    def ft_vjp_u(
        self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing, w: jax.Array
    ) -> Evaluation:
        by_no2 = 0.5 * p[0] * jnp.cos(p[2] * t + self.phase) * p[2] * self._of_rate(w)
        return ok(jnp.concatenate([by_no2, jnp.zeros(2 * by_no2.size)]))

    def ft_vjp_p(
        self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing, w: jax.Array
    ) -> Evaluation:
        no2, _, _ = u.reshape(3, -1)
        rate, angle = self._of_rate(w) * no2, p[2] * t + self.phase
        by_omega = jnp.cos(angle) - p[2] * t * jnp.sin(angle)
        return ok(
            jnp.stack(
                [
                    jnp.sum(rate * 0.5 * p[2] * jnp.cos(angle)),
                    jnp.zeros(()),
                    jnp.sum(rate * 0.5 * p[0] * by_omega),
                ]
            )
        )


class Transport(_ToyOperator):
    """First-order upwind advection of A on a periodic grid of (0, 1).

    B, the second half of the state, does not move. The parameters are (v, k1, k2).
    """

    name = "transport"
    linear_in_u = True

    def __init__(self, cells: int) -> None:
        super().__init__(DenseLayout(np.arange(cells)))
        self.cells = cells
        self.dx = 1.0 / cells

    def rhs(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        a = u[: self.cells]
        return ok(-p[0] * (a - jnp.roll(a, 1)) / self.dx)

    def jac(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        own = np.eye(self.cells)
        upwind = np.roll(own, -1, axis=1)
        return ok((p[0] / self.dx * (upwind - own)).astype(u.dtype))

    def vjp_u(
        self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing, w: jax.Array
    ) -> Evaluation:
        by_a = p[0] / self.dx * (jnp.roll(w, -1) - w)
        return ok(jnp.concatenate([by_a, jnp.zeros(u.size - self.cells)]))

    def vjp_p(
        self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing, w: jax.Array
    ) -> Evaluation:
        return ok(self._by_speed(p, u[: self.cells], w))

    def hess_p(
        self,
        u: jax.Array,
        p: jax.Array,
        t: jax.Array,
        forcing: Forcing,
        mu: jax.Array,
        v: jax.Array,
    ) -> Evaluation:
        return ok(self._by_speed(p, v[:, : self.cells], mu))

    def _by_speed(self, p: jax.Array, a: jax.Array, w: jax.Array) -> jax.Array:
        """Return the gradient with respect to the parameters of the sum of w times `rhs`."""
        by_speed = -jnp.sum(w * (a - jnp.roll(a, 1, -1))) / self.dx
        return jnp.zeros_like(p).at[0].set(by_speed)


class Reaction(_ToyOperator):
    """A <-> B in each cell: A' = -k1 A + k2 B = -B', with the parameters (v, k1, k2)."""

    name = "reaction"
    linear_in_u = True

    def __init__(self, cells: int) -> None:
        super().__init__(BlockDiagonalLayout(np.arange(2 * cells), cells=cells, block_size=2))

    def rhs(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        a, b = u.reshape(2, -1)
        return ok(jnp.concatenate([-p[1] * a + p[2] * b, p[1] * a - p[2] * b]))

    def jac(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        a, _ = u.reshape(2, -1)
        return ok(_matrix([[-p[1], p[2]], [p[1], -p[2]]], a))

    def vjp_u(
        self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing, w: jax.Array
    ) -> Evaluation:
        by_a, by_b = w.reshape(2, -1)
        return ok(jnp.concatenate([p[1] * (by_b - by_a), p[2] * (by_a - by_b)]))

    def vjp_p(
        self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing, w: jax.Array
    ) -> Evaluation:
        return ok(self._by_rates(u, w))

    def hess_p(
        self,
        u: jax.Array,
        p: jax.Array,
        t: jax.Array,
        forcing: Forcing,
        mu: jax.Array,
        v: jax.Array,
    ) -> Evaluation:
        return ok(self._by_rates(v, mu))

    def _by_rates(self, u: jax.Array, w: jax.Array) -> jax.Array:
        """Return the gradient with respect to the parameters of the sum of w times `rhs`."""
        a, b = jnp.moveaxis(u.reshape(*u.shape[:-1], 2, -1), -2, 0)
        by_a, by_b = jnp.moveaxis(w.reshape(*w.shape[:-1], 2, -1), -2, 0)
        gained = by_b - by_a
        return jnp.stack([jnp.zeros(()), jnp.sum(a * gained), -jnp.sum(b * gained)])


class Source(_ToyOperator):
    """u' = a, with the parameters (a, r)."""

    name = "source"
    linear_in_u = True

    def __init__(self) -> None:
        super().__init__(DenseLayout(np.arange(1)))

    def rhs(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        return ok(p[:1])

    def jac(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        return ok(jnp.zeros((1, 1), u.dtype))

    def vjp_u(
        self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing, w: jax.Array
    ) -> Evaluation:
        return ok(jnp.zeros_like(u))

    def vjp_p(
        self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing, w: jax.Array
    ) -> Evaluation:
        return ok(jnp.stack([w[0], jnp.zeros(())]))

    def hess_p(
        self,
        u: jax.Array,
        p: jax.Array,
        t: jax.Array,
        forcing: Forcing,
        mu: jax.Array,
        v: jax.Array,
    ) -> Evaluation:
        return ok(jnp.zeros_like(p))


class DecayMap:
    """The map u <- u exp(-r dt), with the parameters (a, r). It takes no decisions."""

    name = "decay"
    writes = np.arange(1)
    param_writes = np.arange(0)

    def apply(
        self, u: jax.Array, p: jax.Array, t: jax.Array, dt: jax.Array, forcing: Forcing
    ) -> MapEvaluation:
        return MapEvaluation(
            value=u * jnp.exp(-p[1] * dt),
            parameters=p[:0],
            mask=jnp.zeros(0, jnp.uint8),
            fault=no_document_fault(),
        )

    def apply_frozen(
        self,
        u: jax.Array,
        p: jax.Array,
        t: jax.Array,
        dt: jax.Array,
        forcing: Forcing,
        mask: jax.Array,
    ) -> MapEvaluation:
        return self.apply(u, p, t, dt, forcing)

    def map_vjp(
        self,
        u: jax.Array,
        p: jax.Array,
        t: jax.Array,
        dt: jax.Array,
        forcing: Forcing,
        mask: jax.Array,
        w: jax.Array,
    ) -> MapProducts:
        kept = jnp.exp(-p[1] * dt) * w
        by_p = jnp.stack([jnp.zeros(()), -dt * u[0] * kept[0]])
        return MapProducts(kept, by_p, no_document_fault())

    def map_jvp(
        self,
        u: jax.Array,
        p: jax.Array,
        t: jax.Array,
        dt: jax.Array,
        forcing: Forcing,
        mask: jax.Array,
        v_u: jax.Array,
        v_p: jax.Array,
    ) -> Evaluation:
        return ok(jnp.exp(-p[1] * dt) * (v_u - dt * u * v_p[1]))


def _cell_layout(cells: int, *names: str) -> StateLayout:
    """Return the layout of species over the index set `cell`, one species after another."""
    return StateLayout(
        tuple(StateVariable(name, i * cells, (cells,), ("cell",)) for i, name in enumerate(names))
    )


def _forced_decay() -> Problem:
    return Problem(
        name="forced_decay",
        layout=StateLayout.of({"u": ()}),
        u0=np.array([1.0]),
        param_names=("k", "omega"),
        p=np.array([2.0, 3.0]),
        tspan=(0.0, 2.0),
        operators={"decay": Decay()},
    )


def _van_der_pol(variant: str, mu: float, end: float) -> Problem:
    return Problem(
        name=f"van_der_pol/{variant}",
        layout=StateLayout.of({"y": (), "z": ()}),
        u0=np.array([2.0, 0.0]),
        param_names=("mu",),
        p=np.array([mu]),
        tspan=(0.0, end),
        operators={"oscillator": Oscillator()},
    )


def _robertson() -> Problem:
    return Problem(
        name="robertson",
        layout=StateLayout.of({"y1": (), "y2": (), "y3": ()}),
        u0=np.array([1.0, 0.0, 0.0]),
        param_names=("k1", "k2", "k3"),
        p=np.array([0.04, 3e7, 1e4]),
        tspan=(0.0, 40.0),
        operators={"kinetics": Kinetics()},
        invariants=(np.ones(3),),
    )


def _photostationary_cells() -> Problem:
    cells = 16

    def conserved(u: np.ndarray) -> np.ndarray:
        no2, no, o3 = np.split(u, 3, axis=-1)
        return np.concatenate((no2 + no, no2 + o3), axis=-1)

    return Problem(
        name="photostationary_cells",
        layout=_cell_layout(cells, "NO2", "NO", "O3"),
        u0=np.repeat([10.0, 5.0, 40.0], cells),
        param_names=("j0", "k", "omega"),
        p=np.array([1e-2, 4.4e-4, 2.0 * math.pi / 3600.0]),
        tspan=(0.0, 3600.0),
        operators={"photochemistry": Photochemistry(cells)},
        # NO2 + NO, then NO2 + O3, in each cell.
        invariants=conserved,
    )


def _advection_reaction() -> Problem:
    cells = 64
    x = (np.arange(cells) + 0.5) / cells
    return Problem(
        name="advection_reaction",
        layout=_cell_layout(cells, "A", "B"),
        u0=np.concatenate([1.0 + 0.5 * np.sin(2.0 * math.pi * x), np.zeros(cells)]),
        param_names=("v", "k1", "k2"),
        p=np.array([1.0, 50.0, 25.0]),
        tspan=(0.0, 0.5),
        operators={"transport": Transport(cells), "reaction": Reaction(cells)},
        invariants=(np.ones(2 * cells),),
    )


def _source_decay_map() -> Problem:
    return Problem(
        name="source_decay_map",
        layout=StateLayout.of({"u": ()}),
        u0=np.array([0.0]),
        param_names=("a", "r"),
        p=np.array([1.0, 0.5]),
        tspan=(0.0, 4.0),
        operators={"source": Source()},
        maps={"decay": DecayMap()},
    )


_PROBLEMS: dict[str, Callable[[], Problem]] = {
    "forced_decay": _forced_decay,
    "van_der_pol/nonstiff": lambda: _van_der_pol("nonstiff", 1.0, 6.3),
    "van_der_pol/stiff": lambda: _van_der_pol("stiff", 1000.0, 1.0),
    "robertson": _robertson,
    "photostationary_cells": _photostationary_cells,
    "advection_reaction": _advection_reaction,
    "source_decay_map": _source_decay_map,
    **ALGEBRAIC_PROBLEMS,
}

TOY_PROBLEMS = tuple(_PROBLEMS)
"""The names `toy_problem` knows."""


def toy_problem(name: str) -> Problem:
    """Return the toy problem `<problem>` or `<problem>/<variant>`.

    A leading `toy:`, as a conformance case's `model` writes it, is accepted. An unknown
    name raises `ConfigError`.
    """
    require_64_bit()
    build = _PROBLEMS.get(name.removeprefix("toy:"))
    if build is None:
        raise ConfigError(f"unknown toy problem {name!r}; there are {', '.join(TOY_PROBLEMS)}")
    return build()
