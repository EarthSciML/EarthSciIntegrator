"""A schedule with a `solve` node between two leaves, for the tests of schedules and of tapes."""

import jax.numpy as jnp
import numpy as np

from earthsci_integrator.operators.interface import AlgebraicEquations, DenseLayout
from earthsci_integrator.operators.toy_algebraic import ToyResidual
from earthsci_integrator.problem import Problem, StateLayout
from earthsci_integrator.schedule import Newton, SequenceNode
from hand_built import Formula, leaf
from solve_cases import solve_node


def grow(u, p, t, xp=jnp):
    return xp.stack([p[0] * u[0] + u[2]])


def drain(u, p, t, xp=jnp):
    return xp.stack([-u[1] + 0.5 * u[0] * u[1]])


def pair(z, x, xp=jnp):
    """0 = x0 - z0 - z0^3 and 0 = x1 + z0 - 2 z1, whatever z is."""
    return xp.stack([x[0] - z[0] - z[0] ** 3, x[1] + z[0] - 2.0 * z[1]])


def pair_jacobian(z, xp=jnp):
    zero = 0.0 * z[0]
    return xp.stack([xp.stack([-1.0 - 3.0 * z[0] ** 2, zero]), xp.stack([zero + 1.0, zero - 2.0])])


def coupled_problem():
    """States x that two operators advance, and unknowns z that follow them."""
    residual = ToyResidual(
        name="pair",
        layout=DenseLayout(np.array([2, 3])),
        value=lambda u, p, _: pair(u[2:], u[:2]),
        derivative=lambda u, p, _: pair_jacobian(u[2:]),
    )
    return Problem(
        name="coupled",
        layout=StateLayout.of({"x": (2,), "z": (2,)}),
        u0=np.array([0.5, 1.0, 0.0, 0.0]),
        param_names=("rate",),
        p=np.array([0.75]),
        tspan=(0.0, 1.0),
        operators={
            "pair": residual,
            "grow": Formula("grow", [0], grow),
            "drain": Formula("drain", [1], drain),
        },
        algebraic={"pair": AlgebraicEquations()},
    )


NEWTON = {"iteration": Newton(), "linesearch": "backtracking"}


def schedule(problem, **method):
    return SequenceNode(
        id="root",
        children=(
            leaf("before", "grow", alg="SSPRK33"),
            solve_node(problem, "middle", **{**NEWTON, **method}),
            leaf("after", "drain", alg="RK4"),
        ),
    )
