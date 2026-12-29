"""The adjoint of the Rosenbrock methods (spec/adjoint.md §4.2)."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np

from ..kernels.explicit import first_failed
from ..kernels.linear import LeafGMRES, shifted
from ..kernels.linear.rows import BlockLayout, meets_transposed, system_matrix
from ..kernels.linearized import of_differential_rows
from ..kernels.newton import KAPPA
from ..kernels.sums import add_up
from ..operators.interface import DecoupledLayout
from ..program.linearization import Linearization
from ..tableau import Tableau
from ..time_arithmetic import stage_time
from .equations import (
    AdjointEquations,
    Cotangents,
    Unsolved,
    combined,
    first_unsolved,
    state_shapes,
)
from .stages import Number, Stages

type _Solve = Callable[[jax.Array], tuple[jax.Array, jax.Array]]
"""Returns the solution for a right-hand side, and an `Unsolved`."""


def transposed_solver(
    linearization: Linearization,
    equations: AdjointEquations,
    u: jax.Array,
    t: jax.Array,
    sigma: jax.Array,
    *,
    of_stage: bool = False,
    held: jax.Array | None = None,
) -> tuple[_Solve, Cotangents]:
    """Factor M = sigma I - J, with the Jacobian at the leaf's states `u` and the time `t`. The
    rows where `held` holds are those of the identity.

    Returns the solution of Mᵀ x = b as a function of b, and cotangents of zero with the failed
    check of the Jacobian and whether the matrix is singular.

    `gmres` solves to its own tolerance. With `of_stage` the system is that of a converged
    implicit stage, which is solved at least as tightly as Newton's method solved the stage
    (spec/adjoint.md §4.3): then no relative residual may be above `KAPPA`, for `gmres` and for
    factors in single precision, whose residual is taken in f64 for each block.
    """
    linear = linearization.at_step(equations.place, equations.given, equations.forcing)
    jacobian = linear.jac(u, t)
    if held is None:
        matrix = shifted(linear.layout, jacobian.value, sigma, linear.algebraic)
    else:
        layout, one = cast(BlockLayout, linear.layout), jnp.ones(held.size)
        matrix = system_matrix(layout, jacobian.value, one, sigma * one, held)
    solver = linear.solver
    if isinstance(solver, LeafGMRES) and of_stage:
        solver = solver.at_most(KAPPA)
    factors, usable = solver.factor(matrix)
    singular = jnp.where(jnp.all(usable), Unsolved.NONE, Unsolved.SINGULAR)
    nothing = Cotangents(
        jnp.zeros_like(u),
        equations.wanted.none,
        jacobian.fault,
        first_unsolved(jacobian.fault, Unsolved.NONE, singular),
    )

    def solve(b: jax.Array) -> tuple[jax.Array, jax.Array]:
        met: jax.Array | bool = True
        if isinstance(solver, LeafGMRES):
            x, _, met = solver.attempt(factors, b, transposed=True)
        else:
            x = solver.solve_transposed(factors, b)
            if linearization.low_precision and of_stage:
                met = meets_transposed(
                    cast(BlockLayout | DecoupledLayout, linear.layout), matrix, x, b, KAPPA
                )
        return x, jnp.where(jnp.all(jnp.asarray(met)), Unsolved.NONE, Unsolved.MISSED)

    return solve, nothing


@dataclass(frozen=True)
class RosenbrockAdjoint:
    """The adjoint of a Rosenbrock method.

    It factors the matrix of the step again, from the state that the step started from, so a
    replay keeps no factors.
    """

    table: Tableau
    linearization: Linearization
    stage_loop: bool
    """Whether the stages are the iterations of one device loop. Rosenbrock23 has no such form."""

    def kept(self, u: jax.ShapeDtypeStruct) -> tuple[jax.ShapeDtypeStruct, jax.ShapeDtypeStruct]:
        """Return the shapes of the states and the slopes of the stages."""
        shape = state_shapes(self.table.stages, u)
        return shape, shape

    def step(
        self,
        equations: AdjointEquations,
        kept: tuple[jax.Array, jax.Array],
        t: jax.Array,
        h: jax.Array,
        w: jax.Array,
    ) -> Cotangents:
        """Return the cotangents before a step with the stage states and slopes `kept`."""
        if self.table.form == "rosenbrock23":
            return self._rosenbrock23(equations, *kept, t, h, w)
        return self._transformed(equations, *kept, t, h, w)

    def _transformed(
        self,
        equations: AdjointEquations,
        states: jax.Array,
        slopes: jax.Array,
        t: jax.Array,
        h: jax.Array,
        w: jax.Array,
    ) -> Cotangents:
        table = self.table
        a, coupling, b, d, gamma = table.A, table.C, table.b, table.d, table.gamma
        assert a and coupling and b and isinstance(d, tuple) and gamma  # the form has them
        solve, matrix = transposed_solver(
            self.linearization, equations, states[0], t, 1.0 / (h * gamma)
        )
        times = stage_time(jnp, t, np.array(table.c), h)
        stages = Stages.of(b, a, coupling, loop=self.stage_loop)
        by_state, by_coupling = stages.readers(a), stages.readers(coupling)
        # The cotangent of the integral's own right-hand side in each stage, divided by h.
        integral = [0.0] * stages.count
        for i in reversed(stages.used):
            coupled = sum(c * q for c, q in zip(by_coupling[i], integral, strict=True))
            integral[i] = gamma * (b[i] + coupled)

        def stage(i: Number, done: tuple) -> tuple:
            of_state, of_rhs, of_parameters, fault, unsolved = done
            direct = stages.scaled(tuple(integral), i, h, equations.integrand)
            of_slope = [
                *stages.scaled(b, i, 1.0, w),
                *stages.weighted(by_state, i, 1.0, of_state),
                *(
                    of_differential_rows(self.linearization.algebraic, x)
                    for x in stages.weighted(by_coupling, i, lambda c: c / h, of_rhs)
                ),
                *direct,
            ]
            mu, missed = solve(add_up(of_slope))
            made = equations.vjp(states[i], times[i], mu)
            return (
                stages.put(of_state, i, add_up([made.u, *direct])),
                stages.put(of_rhs, i, mu),
                stages.put(of_parameters, i, made.p),
                first_failed(fault, made.fault),
                first_unsolved(fault, unsolved, missed),
            )

        none = stages.none(w)
        start = none, none, stages.none(equations.wanted.none), matrix.fault, matrix.unsolved
        of_state, of_rhs, of_parameters, fault, unsolved = stages.backwards(stage, start)
        mu = stages.stacked(of_rhs)
        parts = [
            Cotangents(stages.total(of_state), stages.total(of_parameters), fault, unsolved),
            equations.of_jacobian(states[0], t, mu, slopes[np.array(stages.used)]),
        ]
        if any(d):
            weights = h * np.array(d)[np.array(stages.used)]
            parts.append(equations.of_time_derivative(states[0], t, weights @ mu))
        return combined(parts, w)

    def _rosenbrock23(
        self,
        equations: AdjointEquations,
        states: jax.Array,
        slopes: jax.Array,
        t: jax.Array,
        h: jax.Array,
        w: jax.Array,
    ) -> Cotangents:
        assert isinstance(self.table.d, float)  # the form has it
        size = h * self.table.d
        sigma = 1.0 / size
        solve, matrix = transposed_solver(self.linearization, equations, states[0], t, sigma)
        # The second solution alone carries the integral's cotangent: that of the first is zero.
        direct = [] if equations.integrand is None else [h * equations.integrand]
        of_k2 = h * w
        mu2, missed = solve(add_up([of_k2, *(size * x for x in direct)]))
        mu2 = mu2 * sigma
        matrix = matrix._replace(unsolved=first_unsolved(matrix.fault, matrix.unsolved, missed))
        second = equations.vjp(states[1], t + h / 2.0, mu2)
        second = second._replace(u=add_up([second.u, *direct]))
        mu1, missed = solve((of_k2 - mu2) + (h / 2.0) * second.u)
        mu1 = mu1 * sigma
        first = equations.vjp(states[0], t, mu1)
        first = first._replace(unsolved=first_unsolved(second.fault, Unsolved.NONE, missed))
        vectors = size * jnp.stack([slopes[0], slopes[1] - slopes[0]])
        jacobian = equations.of_jacobian(states[0], t, jnp.stack([mu1, mu2]), vectors)
        time = equations.of_time_derivative(states[0], t, size * mu1)
        return combined([matrix, first, second, jacobian, time], w)
