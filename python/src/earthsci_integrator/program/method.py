"""What a leaf asks of a one-step method, and the methods in that form.

The leaf's loop knows steps, stops and records; a `StepMethod` knows how a step is made and
what it costs. A new family of methods adds a class like `ExplicitMethod` and a line in
`step_method`, and the loops stay as they are.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple, Protocol

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..kernels.controllers import Failure
from ..kernels.explicit import (
    RightHandSide,
    butcher_step,
    first_failed,
    rk4_residuals,
    shu_osher_step,
)
from ..kernels.linearized import Work
from ..kernels.rosenbrock import rosenbrock_step
from ..numerics import call_operator
from ..operators.interface import (
    DocumentFault,
    Evaluation,
    Forcing,
    Operator,
    no_document_fault,
)
from ..schedule import LeafNode
from ..tableau import Tableau, tableau
from ..time_arithmetic import stage_time
from .context import BuildContext
from .linearization import Linearization, build_linearization


@dataclass(frozen=True, eq=False)
class Equations:
    """A leaf's equations during one invocation, over the leaf's own states."""

    operators: tuple[Operator, ...]
    parts: tuple[slice | np.ndarray, ...]
    """For each operator, the places among the leaf's states that it writes."""
    states: slice | np.ndarray
    """The leaf's states in the model state."""
    model: jax.Array
    """The model state at the start of the invocation."""
    parameters: Callable[[jax.Array], jax.Array]
    """From a step's size to the parameters during that step."""
    forcing: Forcing

    def place(self, u: jax.Array) -> jax.Array:
        """Return the model state with the leaf's states `u` in it."""
        return self.model.at[self.states].set(u)

    def rhs(self, h: jax.Array) -> RightHandSide:
        """Return the right-hand side, the sum of the operators, during a step of size `h`."""
        p = self.parameters(h)

        def rhs(u: jax.Array, t: jax.Array) -> Evaluation:
            model = self.place(u)
            value, fault = jnp.zeros_like(u), no_document_fault()
            for operator, part in zip(self.operators, self.parts, strict=True):
                evaluation = call_operator(operator.rhs, model, p, t, self.forcing)
                value = value.at[part].add(evaluation.value)
                fault = first_failed(fault, evaluation.fault)
            return Evaluation(value, fault)

        return rhs


type Carried = Any
"""What a method keeps from one step to the next: a pytree that only the method reads."""


class StepResult(NamedTuple):
    """One attempted step, before the leaf accepts or rejects it."""

    u: jax.Array
    error: jax.Array
    """[estimates, states]: error estimates of the step. The largest of their norms
    controls the step size. There are no estimates at a fixed step."""
    failure: jax.Array
    """int32: a `Failure`. A step that failed is rejected, and its `error` is not read. At
    a fixed step it ends the run."""
    fault: DocumentFault
    """The first failed document check. It ends the run."""
    carried: Carried
    """What the next step is given if this one is accepted with `u` as it is."""
    if_rejected: Carried
    """What the next attempt from the same state and time is given if this one is rejected."""
    work: Work
    stages: jax.Array | None = None
    """[stages, states]: the stage states that `domain.check_stages` applies to. `None` for
    a method that has none."""


class StepMethod(Protocol):
    """A one-step method, which estimates its error if the leaf chooses its own steps.

    Its order and the constants of its controller are in its coefficient table, which the
    leaf reads for itself.
    """

    def start(self, u: jax.Array) -> Carried:
        """Return what a step is given when no step before it can be used.

        This is so for the first step of an invocation, and when the leaf changed the state
        or the time since the last step. `u` gives the shape and the type only.
        """

    def step(
        self, equations: Equations, u: jax.Array, t: jax.Array, h: jax.Array, carried: Carried
    ) -> StepResult:
        """Attempt a step of size `h` from the state `u` at `t`."""


def step_method(node: LeafNode, context: BuildContext, positions: np.ndarray) -> StepMethod:
    """Return the method of a leaf that advances the states at `positions`."""
    options = StepSettings(
        table=tableau(node.alg),
        estimates=node.is_adaptive,
        stage_loop=context.options.compile_size == "loop",
        depends_on_size="leaf" in node.bind_dt.values(),
    )
    if options.table.family == "rosenbrock":
        return RosenbrockMethod(options, build_linearization(node, context, positions))
    return ExplicitMethod(options)


@dataclass(frozen=True)
class StepSettings:
    """What every family of methods reads of its leaf."""

    table: Tableau
    estimates: bool
    """Whether the leaf reads the error estimate. If not, it takes fixed steps, and the
    method keeps nothing from one step to the next."""
    stage_loop: bool
    depends_on_size: bool
    """Whether a parameter is bound to the step's size. Then a slope holds for steps of
    the same size only."""


class LastSlope(NamedTuple):
    """The right-hand side at the end of a step, which is the next step's first stage."""

    value: jax.Array
    known: jax.Array
    """bool: whether there was such a step. Without one, `value` means nothing."""
    h: jax.Array
    """f64: the size of that step."""

    @classmethod
    def unknown(cls, u: jax.Array) -> "LastSlope":
        """Return a slope that is not known, for states like `u`."""
        return cls(jnp.zeros_like(u), jnp.bool_(False), jnp.float64(0.0))

    def first_stage(
        self, f: RightHandSide, u: jax.Array, t: jax.Array, h: jax.Array, settings: StepSettings
    ) -> tuple[Evaluation, jax.Array]:
        """Return the evaluation at the start of a step, and whether this slope gave it."""
        usable = self.known & (not settings.depends_on_size or self.h == h)
        evaluation = lax.cond(
            usable, lambda: Evaluation(self.value, no_document_fault()), lambda: f(u, t)
        )
        return evaluation, usable


@dataclass(frozen=True)
class ExplicitMethod:
    """An explicit Runge-Kutta method.

    One that estimates its error and whose table has `first_same_as_last` evaluates the
    right-hand side at the end of every attempt, and its first stage only when the last
    step does not give it.
    """

    settings: StepSettings

    def start(self, u: jax.Array) -> LastSlope:
        """Return a slope that is not known."""
        return LastSlope.unknown(u)

    def step(
        self, equations: Equations, u: jax.Array, t: jax.Array, h: jax.Array, carried: LastSlope
    ) -> StepResult:
        """Attempt a step of size `h` from the state `u` at `t`."""
        settings, f = self.settings, equations.rhs(h)
        tab, estimates = settings.table, settings.estimates
        take_step = butcher_step if tab.form == "butcher" else shu_osher_step
        stage_t = stage_time(jnp, t, np.array(tab.c), h)
        calls = jnp.int64(tab.stages)
        first, fault = None, no_document_fault()
        if estimates and tab.first_same_as_last:
            (first, fault), reused = carried.first_stage(f, u, stage_t[0], h, settings)
            calls = calls - reused
        result = take_step(
            tab,
            f,
            u,
            stage_t,
            h,
            first=first,
            want_error=estimates,
            stage_loop=settings.stage_loop,
        )
        fault = first_failed(fault, result.fault)
        last_f = result.last_f if estimates else None
        if estimates and tab.first_same_as_last and last_f is None:
            end = f(result.u, t + h)
            last_f, fault, calls = end.value, first_failed(fault, end.fault), calls + 1

        if not estimates:
            error = _no_estimates(u)
        elif (points := tab.residual_control) is not None:
            assert first is not None and last_f is not None  # RK4 is first same as last
            end = Evaluation(last_f, no_document_fault())
            residuals = rk4_residuals(tab, f, u, result.u, first, t, h, end)
            error = points.scale * residuals.value
            fault, calls = first_failed(fault, residuals.fault), calls + len(points.sigma)
        else:
            assert result.error is not None  # `Controller.of` made sure of an estimate
            error = result.error[None]
        return StepResult(
            u=result.u,
            error=error,
            failure=jnp.int32(Failure.NONE),
            fault=fault,
            carried=carried if last_f is None else LastSlope(last_f, jnp.bool_(True), h),
            if_rejected=carried,
            work=Work(rhs=calls),
        )


@dataclass(frozen=True)
class RosenbrockMethod:
    """A Rosenbrock method, with one Jacobian and one factorization in every attempt.

    An attempt whose matrix cannot be factored fails before its first stage, so it counts
    no evaluation of the right-hand side.
    """

    settings: StepSettings
    linearization: Linearization

    def start(self, u: jax.Array) -> LastSlope:
        """Return a slope that is not known."""
        return LastSlope.unknown(u)

    def step(
        self, equations: Equations, u: jax.Array, t: jax.Array, h: jax.Array, carried: LastSlope
    ) -> StepResult:
        """Attempt a step of size `h` from the state `u` at `t`."""
        settings, f = self.settings, equations.rhs(h)
        tab, estimates = settings.table, settings.estimates
        linear = self.linearization.at_step(
            equations.place, equations.parameters(h), equations.forcing
        )
        calls = jnp.int64(tab.stages - sum(tab.repeated_stages))
        first = None
        if estimates and tab.first_same_as_last:
            first, reused = carried.first_stage(f, u, t, h, settings)
            # The evaluation at the end of the step is no stage of Rosenbrock23.
            calls = calls + 1 - reused
        result = rosenbrock_step(
            tab,
            f,
            linear,
            u,
            t,
            h,
            first=first,
            want_error=estimates,
            stage_loop=settings.stage_loop,
        )
        last_f = result.last_f
        return StepResult(
            u=result.u,
            error=_no_estimates(u) if result.error is None else result.error[None],
            failure=jnp.where(result.usable, Failure.NONE, Failure.SINGULAR_MATRIX).astype(
                jnp.int32
            ),
            fault=result.fault,
            carried=carried if last_f is None else LastSlope(last_f, jnp.bool_(True), h),
            if_rejected=carried,
            work=Work(
                rhs=jnp.where(result.usable, calls, 0),
                jacobians=jnp.int64(1),
                factorizations=jnp.int64(1),
            ),
            # The first stage is at the state the step starts from, which was checked when
            # it was accepted.
            stages=result.stages[1:],
        )


def _no_estimates(u: jax.Array) -> jax.Array:
    return jnp.zeros((0, *u.shape), u.dtype)
