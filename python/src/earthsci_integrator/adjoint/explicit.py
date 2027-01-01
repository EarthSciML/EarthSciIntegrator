"""The adjoint of the explicit Runge-Kutta methods (spec/adjoint.md §4.1)."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from ..kernels.explicit import first_failed
from ..kernels.sums import add_up
from ..operators.interface import no_document_fault
from ..tableau import Matrix, Tableau
from ..time_arithmetic import stage_time
from .equations import AdjointEquations, Cotangents, state_shapes
from .stages import Number, Stages


@dataclass(frozen=True)
class ExplicitAdjoint:
    """The adjoint of an explicit Runge-Kutta method.

    It evaluates the products once at each stage whose value the step's result depends on.
    """

    table: Tableau
    stage_loop: bool
    """Whether the stages are the iterations of one device loop."""

    def kept(self, u: jax.ShapeDtypeStruct) -> jax.ShapeDtypeStruct:
        """Return the shape of the stage states."""
        return state_shapes(self.table.stages, u)

    def step(
        self, equations: AdjointEquations, kept: jax.Array, t: jax.Array, h: jax.Array, w: jax.Array
    ) -> Cotangents:
        """Return the cotangents before a step whose stage states are `kept`."""
        times = stage_time(jnp, t, np.array(self.table.c), h)
        if self.table.form == "butcher":
            return self._butcher(equations, kept, times, h, w)
        return self._shu_osher(equations, kept, times, h, w)

    def _butcher(
        self,
        equations: AdjointEquations,
        states: jax.Array,
        times: jax.Array,
        h: jax.Array,
        w: jax.Array,
    ) -> Cotangents:
        a, b = self.table.A, self.table.b
        assert a is not None and b is not None  # the form has them
        stages = Stages.of(b, a, loop=self.stage_loop)
        readers = stages.readers(a)

        def stage(i: Number, done: tuple) -> tuple:
            of_state, of_parameters, fault = done
            of_slope = [*stages.scaled(b, i, h, w), *stages.weighted(readers, i, h, of_state)]
            made = equations.vjp(states[i], times[i], add_up(of_slope))
            own = add_up([made.u, *stages.scaled(b, i, h, equations.integrand)])
            return (
                stages.put(of_state, i, own),
                stages.put(of_parameters, i, made.p),
                first_failed(fault, made.fault),
            )

        start = stages.none(w), stages.none(equations.wanted.none), no_document_fault()
        of_state, of_parameters, fault = stages.backwards(stage, start)
        return Cotangents(w + stages.total(of_state), stages.total(of_parameters), fault)

    def _shu_osher(
        self,
        equations: AdjointEquations,
        states: jax.Array,
        times: jax.Array,
        h: jax.Array,
        w: jax.Array,
    ) -> Cotangents:
        alpha, beta = self.table.alpha, self.table.beta
        assert alpha is not None and beta is not None  # the form has them
        count = self.table.stages
        # Every slope is read by the state after its stage. State i is the one after i stages, and
        # row j has the weights with which each state reads the state and the slope of stage j.
        stages = Stages(count + 1, tuple(range(count)), self.stage_loop)
        by_state, by_slope = _columns(alpha), _columns(beta)
        # The cotangent of the integral after each number of stages, and what each slope adds.
        of_integral, direct = [0.0] * count + [1.0], [0.0] * count
        for j in reversed(range(count)):
            of_integral[j] = _dot(by_state[j], of_integral)
            direct[j] = _dot(by_slope[j], of_integral)

        def stage(j: Number, done: tuple) -> tuple:
            of_state, of_parameters, fault = done
            of_slope = add_up(stages.weighted(by_slope, j, h, of_state))
            made = equations.vjp(states[j], times[j], of_slope)
            summands = [
                *stages.weighted(by_state, j, 1.0, of_state),
                made.u,
                *stages.scaled(tuple(direct), j, h, equations.integrand),
            ]
            return (
                stages.put(of_state, j, add_up(summands)),
                stages.put(of_parameters, j, made.p),
                first_failed(fault, made.fault),
            )

        of_end = stages.put(stages.none(w), count, w)
        start = of_end, stages.none(equations.wanted.none), no_document_fault()
        of_state, of_parameters, fault = stages.backwards(stage, start)
        before = of_state[0]
        assert before is not None  # the last iteration made it
        return Cotangents(before, stages.total(of_parameters), fault)


def _columns(triangle: Matrix) -> Matrix:
    """Return the weights with which the states before and after every stage read each stage."""
    count = len(triangle)
    return tuple(
        (0.0, *(triangle[i][j] if j <= i else 0.0 for i in range(count))) for j in range(count)
    )


def _dot(x: tuple[float, ...], y: list[float]) -> float:
    return sum(a * b for a, b in zip(x, y, strict=True))
