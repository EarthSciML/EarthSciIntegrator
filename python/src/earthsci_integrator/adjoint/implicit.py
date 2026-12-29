"""The adjoints of the implicit methods (spec/adjoint.md §4.3 to §4.5).

They differentiate the exact solutions of the stage equations at the states where the run's
iterations ended, and never the iterations. Each transposed system has the matrix at such a
state, which is not the one that the run factored, so every implicit stage forms a Jacobian and
factors it.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from ..kernels.explicit import first_failed
from ..kernels.sums import add_up
from ..operators.interface import no_document_fault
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
from .rosenbrock import transposed_solver
from .stages import Number, Stages


@dataclass(frozen=True)
class SdirkAdjoint:
    """The adjoint of a singly diagonally implicit Runge-Kutta method (spec/adjoint.md §4.3)."""

    table: Tableau
    linearization: Linearization
    stage_loop: bool
    """Whether the implicit stages are the iterations of one device loop."""

    def kept(self, u: jax.ShapeDtypeStruct) -> jax.ShapeDtypeStruct:
        """Return the shape of the stage states."""
        return state_shapes(self.table.stages, u)

    def step(
        self, equations: AdjointEquations, kept: jax.Array, t: jax.Array, h: jax.Array, w: jax.Array
    ) -> Cotangents:
        """Return the cotangents before a step whose stage states are `kept`."""
        a, b = self.table.A, self.table.b
        assert a is not None and b is not None  # the form has them
        gamma = a[-1][-1]
        sigma = 1.0 / (h * gamma)
        times = stage_time(jnp, t, np.array(self.table.c), h)
        stages = Stages.of(b, a, loop=self.stage_loop)
        readers = stages.readers(a)

        def stage(i: Number, done: tuple, *, implicit: bool = True) -> tuple:
            of_state, of_parameters, fault, unsolved = done
            direct = stages.scaled(b, i, h, equations.integrand)
            of_slope = [*stages.scaled(b, i, h, w), *stages.weighted(readers, i, h, of_state)]
            if implicit:
                of_slope += [(h * gamma) * x for x in direct]
            omega = add_up(of_slope)
            if implicit:
                solve, matrix = transposed_solver(
                    self.linearization, equations, kept[i], times[i], sigma, of_stage=True
                )
                omega, missed = solve(omega * sigma)
                unsolved = first_unsolved(fault, unsolved, matrix.unsolved)
                fault = first_failed(fault, matrix.fault)
                unsolved = first_unsolved(fault, unsolved, missed)
            made = equations.vjp(kept[i], times[i], omega)
            return (
                stages.put(of_state, i, add_up([made.u, *direct])),
                stages.put(of_parameters, i, made.p),
                first_failed(fault, made.fault),
                unsolved,
            )

        nothing = no_document_fault(), jnp.int32(Unsolved.NONE)
        start = stages.none(w), stages.none(equations.wanted.none), *nothing
        if self.table.explicit_first_stage:
            after_first = [i for i in stages.used if i > 0]
            end = stage(0, stages.backwards(stage, start, after_first), implicit=False)
        else:
            end = stages.backwards(stage, start)
        of_state, of_parameters, fault, unsolved = end
        return Cotangents(w + stages.total(of_state), stages.total(of_parameters), fault, unsolved)


@dataclass(frozen=True)
class OneStageAdjoint:
    """The adjoint of the theta method and of implicit-explicit Euler (spec/adjoint.md §4.4, §4.5).

    `kept` holds the states before and after the step.
    """

    linearization: Linearization | None
    """That of the implicit part. `None` if there is none, which is at `theta` 0."""
    theta: float
    """The weight of the implicit part, which is 1 for Euler's methods."""
    implicit: tuple[bool, ...] | None
    """For each of the leaf's operators, whether it is in the implicit part of
    implicit-explicit Euler. `None` for the theta method, both of whose parts have all."""

    def kept(self, u: jax.ShapeDtypeStruct) -> jax.ShapeDtypeStruct:
        """Return the shape of two states."""
        return state_shapes(2, u)

    def step(
        self, equations: AdjointEquations, kept: jax.Array, t: jax.Array, h: jax.Array, w: jax.Array
    ) -> Cotangents:
        """Return the cotangents before a step."""
        before, after = kept
        explicit, implicit, weight = equations, equations, 1.0 - self.theta
        if self.implicit is not None:
            explicit = equations.only([not chosen for chosen in self.implicit])
            implicit, weight = equations.only(self.implicit), 1.0
        parts, omega, size = [], w, h * self.theta
        if self.linearization is not None:
            solve, matrix = transposed_solver(
                self.linearization, equations, after, t + h, 1.0 / size, of_stage=True
            )
            if equations.integrand is not None:
                omega = omega + size * equations.integrand
            omega, missed = solve(omega * (1.0 / size))
            matrix = matrix._replace(unsolved=first_unsolved(matrix.fault, matrix.unsolved, missed))
            parts += [matrix, implicit.vjp(after, t + h, size * omega, of_state=False)]
        if weight != 0.0 and explicit.operators:
            made = explicit.vjp(before, t, (h * weight) * omega)
            if equations.integrand is not None:
                made = made._replace(u=made.u + (h * weight) * equations.integrand)
            parts.append(made)
        return combined(parts, omega)


@dataclass(frozen=True)
class LinearizedAdjoint:
    """The adjoint of a linearized step of BackwardEuler or implicit-explicit Euler.

    The step is one stage of a Rosenbrock method whose matrix has the Jacobian of the implicit
    part alone (spec/adjoint.md §4.4). `kept` holds the state before the step and its change.
    """

    linearization: Linearization
    implicit: tuple[bool, ...] | None
    """As in `OneStageAdjoint`. `None` for BackwardEuler, whose operators all are."""

    def kept(self, u: jax.ShapeDtypeStruct) -> jax.ShapeDtypeStruct:
        """Return the shape of two states."""
        return state_shapes(2, u)

    def step(
        self, equations: AdjointEquations, kept: jax.Array, t: jax.Array, h: jax.Array, w: jax.Array
    ) -> Cotangents:
        """Return the cotangents before a step."""
        before, change = kept
        solve, matrix = transposed_solver(self.linearization, equations, before, t, 1.0 / h)
        implicit = equations if self.implicit is None else equations.only(self.implicit)
        if equations.integrand is not None:
            # The integral over the step is its size times the integrand after it.
            w = w + h * equations.integrand
        mu, missed = solve(w)
        matrix = matrix._replace(unsolved=first_unsolved(matrix.fault, matrix.unsolved, missed))
        jacobian = implicit.of_jacobian(before, t, mu[None], change[None])
        return combined([matrix, equations.vjp(before, t, mu), jacobian], w)
