"""The hand-written toy problems with algebraic unknowns (spec/toy-problems.md §1.7 to §1.17).

The derivatives are written by hand, as those of the other toy problems are.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace

import jax
import jax.numpy as jnp
import numpy as np

from ..problem import Problem, StateLayout, StateVariable
from .interface import (
    AlgebraicEquations,
    BlockDiagonalLayout,
    DenseLayout,
    Evaluation,
    Forcing,
    FrozenSamples,
    HoldingOperator,
    MatrixLayout,
    no_document_fault,
    ok,
)

type _Values = Mapping[str, jax.Array]


@dataclass(frozen=True, kw_only=True, eq=False)
class ToyResidual:
    """An operator given by its value and its derivative at the model state, neither of which
    depends on time. Both also take the observeds that the operator is given."""

    name: str
    layout: MatrixLayout
    value: Callable[[jax.Array, jax.Array, _Values], jax.Array]
    derivative: Callable[[jax.Array, jax.Array, _Values], jax.Array]
    linear_in_u: bool = False
    held: _Values = field(default_factory=dict)
    depends_on_t = False
    reads = None
    buffers = frozenset[int]()
    """The numbers of the forcing buffers it reads."""

    @property
    def writes(self) -> np.ndarray:
        return self.layout.positions

    def given(self, values: _Values) -> "ToyResidual":
        return replace(self, held=values)

    def rhs(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        return ok(self.value(u, p, self.held))

    def jac(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        return ok(self.derivative(u, p, self.held))

    def ft(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        return ok(jnp.zeros(self.writes.size, u.dtype))


@dataclass(frozen=True, kw_only=True, eq=False)
class ToyObserveds:
    """Observeds given by a function of the model state and the parameters."""

    sizes: Mapping[str, int]
    values: Callable[[jax.Array, jax.Array], _Values]
    frozen: HoldingOperator | None = None
    residual: Callable[[jax.Array, jax.Array, _Values], jax.Array] | None = None
    """G, where one evaluation is to give both."""
    buffers = frozenset[int]()

    def given(self, values: _Values) -> "ToyObserveds":
        return self

    def sample(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> FrozenSamples:
        g = None if self.residual is None else self.residual(u, p, {})
        return FrozenSamples(self.values(u, p), g, no_document_fault())


def _diagonal(entries: jax.Array) -> jax.Array:
    """Return the array of a Jacobian with one block of one unknown for each cell."""
    return entries[None, None, :]


def _each_alone(size: int) -> BlockDiagonalLayout:
    return BlockDiagonalLayout(np.arange(size), cells=size, block_size=1)


def cubic_roots() -> Problem:
    """0 = c - z - z^3 in each of four cells."""
    operator = ToyResidual(
        name="cubic",
        layout=_each_alone(4),
        value=lambda z, c, _: c - z - z * z * z,
        derivative=lambda z, c, _: _diagonal(-1.0 - 3.0 * z * z),
    )
    return Problem(
        name="cubic_roots",
        layout=StateLayout((StateVariable("z", 0, (4,), ("cell",)),)),
        u0=np.zeros(4),
        param_names=tuple(f"c[{i}]" for i in range(1, 5)),
        p=np.arange(1.0, 5.0),
        tspan=(0.0, 1.0),
        operators={"cubic": operator},
        algebraic={"cubic": AlgebraicEquations()},
    )


def box_lcp() -> Problem:
    """0 = b - A z for two unknowns between zero and `zmax`."""
    matrix = np.array([[2.0, 1.0], [1.0, 2.0]])
    operator = ToyResidual(
        name="box",
        layout=DenseLayout(np.arange(2)),
        value=lambda z, b, _: b - matrix @ z,
        derivative=lambda z, b, _: -jnp.asarray(matrix),
        linear_in_u=True,
    )
    return Problem(
        name="box_lcp",
        layout=StateLayout((StateVariable("z", 0, (2,), ("k",)),)),
        u0=np.zeros(2),
        param_names=("b[1]", "b[2]"),
        p=np.array([1.0, -2.0]),
        tspan=(0.0, 1.0),
        operators={"box": operator},
        algebraic={
            "box": AlgebraicEquations(
                bounds={"z": (0.0, "zmax")}, arrays={"zmax": np.array([0.25, 10.0])}
            )
        },
    )


def phase_joint() -> Problem:
    """Two salts and the water that dissolves them, in two cells. The solids are not negative.

    The unknowns of a cell are its two solids s and then its water w. The parameter is kappa.
    """
    total = np.array([[2.0, 0.5], [1.0, 1.0]])  # [salt, cell]
    constant = np.array([[1.0], [10.0]])

    def value(u: jax.Array, p: jax.Array, _: _Values) -> jax.Array:
        *solids, water = u.reshape(3, 2)
        dissolved = total - jnp.stack(solids)
        rate = dissolved / (constant * water) - 1.0
        return jnp.concatenate([rate.ravel(), p[0] * jnp.sum(dissolved, axis=0) - water])

    def derivative(u: jax.Array, p: jax.Array, _: _Values) -> jax.Array:
        *solids, water = u.reshape(3, 2)
        by_solid = -1.0 / (constant * water)
        by_water = -(total - jnp.stack(solids)) / (constant * water * water)
        none, one = jnp.zeros(2), jnp.ones(2)
        return jnp.stack(
            [
                jnp.stack([by_solid[0], none, by_water[0]]),
                jnp.stack([none, by_solid[1], by_water[1]]),
                jnp.stack([-p[0] * one, -p[0] * one, -one]),
            ]
        )

    layout = BlockDiagonalLayout(np.arange(6), cells=2, block_size=3)
    return Problem(
        name="phase_joint",
        layout=StateLayout(
            (
                StateVariable("s", 0, (2, 2), ("cell", "salt")),
                StateVariable("w", 4, (2,), ("cell",)),
            )
        ),
        u0=np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0]),
        param_names=("kappa",),
        p=np.array([0.5]),
        tspan=(0.0, 1.0),
        operators={
            "phase": ToyResidual(name="phase", layout=layout, value=value, derivative=derivative)
        },
        algebraic={"phase": AlgebraicEquations(bounds={"s": (0.0, None)})},
    )


def picard_roots(name: str = "picard_roots", factor: float = 0.25, faces: bool = False) -> Problem:
    """0 = c - nu z with the observed nu = 1 + z^2, in each of four cells.

    The parameters are c = `factor` (1, 2, 3, 4). With `faces` the unknown is indexed by two
    cells and two faces.
    """

    def value(z: jax.Array, c: jax.Array, _: _Values) -> jax.Array:
        return c - (1.0 + z * z) * z

    layout = _each_alone(4)
    held = ToyResidual(
        name="picard",
        layout=layout,
        value=lambda z, c, values: c - values["nu"] * z,
        derivative=lambda z, c, values: _diagonal(-values["nu"]),
    )
    operator = ToyResidual(
        name="picard",
        layout=layout,
        value=value,
        derivative=lambda z, c, _: _diagonal(-1.0 - 3.0 * z * z),
    )
    observeds = ToyObserveds(sizes={"nu": 4}, values=lambda z, c: {"nu": 1.0 + z * z}, frozen=held)
    unknown = StateVariable("z", 0, (4,), ("cell",))
    order = np.arange(1.0, 5.0)
    if faces:
        unknown = StateVariable("z", 0, (2, 2), ("cell", "face"))
        order = order.reshape(2, 2).ravel(order="F")
    return Problem(
        name=name,
        layout=StateLayout((unknown,)),
        u0=np.zeros(4),
        param_names=tuple(f"c[{i}]" for i in range(1, 5)),
        p=factor * order,
        tspan=(0.0, 1.0),
        operators={"picard": operator},
        algebraic={"picard": AlgebraicEquations(observeds=observeds)},
    )


def resolve_decay() -> Problem:
    """x' = -z, where z solves 2 z = x."""
    decay = ToyResidual(
        name="decay",
        layout=DenseLayout(np.array([0])),
        value=lambda u, p, _: -u[1:2],
        derivative=lambda u, p, _: jnp.zeros((1, 1)),
    )
    half = ToyResidual(
        name="half",
        layout=DenseLayout(np.array([1])),
        value=lambda u, p, _: u[0:1] - 2.0 * u[1:2],
        derivative=lambda u, p, _: jnp.full((1, 1), -2.0),
        linear_in_u=True,
    )
    return Problem(
        name="resolve_decay",
        layout=StateLayout((StateVariable("x", 0), StateVariable("z", 1))),
        u0=np.array([1.0, 0.0]),
        param_names=(),
        p=np.empty(0),
        tspan=(0.0, 1.0),
        operators={"decay": decay, "half": half},
        algebraic={"half": AlgebraicEquations()},
    )


ALGEBRAIC_PROBLEMS: Mapping[str, Callable[[], Problem]] = {
    "cubic_roots": cubic_roots,
    "box_lcp": box_lcp,
    "phase_joint": phase_joint,
    "picard_roots": picard_roots,
    "picard_stiff": lambda: picard_roots("picard_stiff", 2.5),
    "picard_faces": lambda: picard_roots("picard_faces", faces=True),
    "resolve_decay": resolve_decay,
}
