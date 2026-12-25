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
    MatrixLayout,
    no_document_fault,
    ok,
)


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

    The time derivative here is that of an operator that does not depend on time.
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
