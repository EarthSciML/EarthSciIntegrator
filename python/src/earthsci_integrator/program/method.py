"""What a leaf asks of a one-step method, and the methods in that form.

The leaf's loop knows steps, stops and records; a `StepMethod` knows how a step is made and
what it costs. A new family of methods adds a class like `ExplicitMethod` and a line in
`step_method`, and the loops stay as they are.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import compress
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, cast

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
from ..kernels.implicit import (
    ImplicitResult,
    PreviousStep,
    imex_euler_step,
    linearized_step,
    sdirk_step,
    theta_step,
)
from ..kernels.linearized import Linearized, Work
from ..kernels.newton import NewtonOptions, StageCorrection
from ..kernels.norms import Tolerances, error_norm
from ..kernels.quadrature import explicit_integral, rosenbrock_integral, sdirk_integral
from ..kernels.rosenbrock import rosenbrock_step
from ..kernels.sums import add_up, terms
from ..numerics import call_operator
from ..operators.interface import (
    DocumentFault,
    Evaluation,
    HoldingOperator,
    Operator,
    no_document_fault,
)
from ..schedule import StepOptions
from ..tableau import Tableau, tableau
from ..time_arithmetic import stage_time
from .context import BuildContext
from .forcing import ForcingEpochs
from .linearization import Linearization, build_linearization
from .step_start import StepConstants, changes_every_step

if TYPE_CHECKING:
    from .switching import InMode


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
    forcing: ForcingEpochs
    integrand: Callable[[jax.Array], jax.Array] | None = None
    """From the leaf's states to the functional that is integrated along with them."""
    added: jax.Array | None = None
    """A constant tendency of the leaf's states, added to that of the operators. In an
    implicit-explicit step it belongs to the explicit part."""
    given: Mapping[str, Mapping[str, jax.Array]] = field(default_factory=dict)
    """The observeds that each of `operators` was given for the step, by its name."""
    mode: "InMode | None" = None
    """How the operators are evaluated between their switching surfaces, if they have any."""

    def place(self, u: jax.Array) -> jax.Array:
        """Return the model state with the leaf's states `u` in it."""
        return self.model.at[self.states].set(u)

    @property
    def constants(self) -> StepConstants:
        """What the equations hold constant in the step that they are those of."""
        return StepConstants({name: dict(own) for name, own in self.given.items()}, self.added)

    def holding(self, constants: StepConstants) -> "Equations":
        """Return the equations in a step with these constants."""
        given, added = constants
        operators = tuple(
            cast(HoldingOperator, each).given(given[each.name]) if each.name in given else each
            for each in self.operators
        )
        return replace(self, operators=operators, given=given, added=added)

    def only(self, chosen: Sequence[bool]) -> "Equations":
        """Return the equations with those operators for which `chosen` holds, in order."""
        return replace(
            self,
            operators=tuple(compress(self.operators, chosen)),
            parts=tuple(compress(self.parts, chosen)),
        )

    def rhs(self, h: jax.Array) -> RightHandSide:
        """Return the right-hand side, the sum of the operators, during a step of size `h`."""
        p = self.parameters(h)
        return self.as_written(p) if self.mode is None else self.mode.rhs(self, p)

    def as_written(self, p: jax.Array) -> RightHandSide:
        """Return the sum of the operators with the parameters `p`."""

        def rhs(u: jax.Array, t: jax.Array) -> Evaluation:
            model = self.place(u)
            t, forcing = self.forcing.at(t)
            value = jnp.zeros_like(u) if self.added is None else self.added
            fault = no_document_fault()
            for operator, part in zip(self.operators, self.parts, strict=True):
                evaluation = call_operator(operator.rhs, model, p, t, forcing)
                value = value.at[part].add(evaluation.value)
                fault = first_failed(fault, evaluation.fault)
            return Evaluation(value, fault)

        return rhs

    def linear(self, linearization: Linearization, h: jax.Array) -> Linearized:
        """Return the linearization of the operators during a step of size `h`."""
        p = self.parameters(h)
        if self.mode is not None:
            return self.mode.linear(self, linearization, p)
        return linearization.at_step(self.place, p, self.forcing, self.given)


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
    least_error: jax.Array | None = None
    """f64: a bound that the step's error is not below, for a method that cannot estimate
    the error of every step."""
    if_clipped: Carried | None = None
    """What the next step is given if this one is accepted and the leaf clips its state.
    `None` stands for what `StepMethod.start` returns."""
    integral: jax.Array | None = None
    """f64: the integral of `Equations.integrand` over the step, if there is one."""
    kept: Any = None
    """What the method's adjoint step reads of this one, a pytree of arrays, in a replay for an
    adjoint: the states of the stages, and with them the slopes of a Rosenbrock method. A method
    of one implicit stage keeps the states before and after the step, or the state before a
    linearized step and its change."""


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

    def after_change(self, carried: Carried) -> Carried:
        """Return what the next step is given when data changes at the time it starts from.

        A slope from before the change is not that of the next step, and is dropped.
        """

    def step(
        self, equations: Equations, u: jax.Array, t: jax.Array, h: jax.Array, carried: Carried
    ) -> StepResult:
        """Attempt a step of size `h` from the state `u` at `t`."""


def step_method(
    node: StepOptions, context: BuildContext, positions: np.ndarray, tolerances: Tolerances
) -> StepMethod:
    """Return the method of a leaf that advances the states at `positions`.

    The implicit methods read the `tolerances` of those states at fixed steps too.
    """
    newton = newton_options(
        tolerances, adaptive=node.is_adaptive, correct=context.options.correct_stages
    )
    options = StepSettings(
        table=tableau(node.alg),
        # An adjoint reads the accepted steps, whose sizes the tape has.
        estimates=node.is_adaptive and not context.for_adjoint,
        stage_loop=context.options.compile_size == "loop",
        depends_on_size="leaf" in node.bind_dt.values(),
        changes_every_step=changes_every_step(node, context),
        for_adjoint=context.for_adjoint,
    )
    if options.table.family == "rosenbrock":
        return RosenbrockMethod(options, build_linearization(node, context, positions))
    if options.table.form == "sdirk" and node.implicit_solve == "converged":
        return SdirkMethod(options, build_linearization(node, context, positions), newton)
    if options.table.family in ("sdirk", "theta", "imex"):
        return _one_stage_method(node, context, positions, newton)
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
    locating: bool = False
    """Reuse the adaptive first stage during location, without estimating error."""
    changes_every_step: bool = False
    """Whether the right-hand side is another function in each step. Then no slope holds for
    the next one."""
    for_adjoint: bool = False
    """Whether each step returns `StepResult.kept`."""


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
        if settings.changes_every_step:
            return f(u, t), jnp.bool_(False)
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

    def after_change(self, carried: LastSlope) -> LastSlope:
        """Return a slope that is not known."""
        return LastSlope.unknown(carried.value)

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
        if (estimates or settings.locating) and tab.first_same_as_last:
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
            integral=_integral(
                equations, lambda values: explicit_integral(tab, values, h), result.stages
            ),
            kept=result.stages if settings.for_adjoint else None,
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

    def after_change(self, carried: LastSlope) -> LastSlope:
        """Return a slope that is not known."""
        return LastSlope.unknown(carried.value)

    def step(
        self, equations: Equations, u: jax.Array, t: jax.Array, h: jax.Array, carried: LastSlope
    ) -> StepResult:
        """Attempt a step of size `h` from the state `u` at `t`."""
        settings, f = self.settings, equations.rhs(h)
        tab, estimates = settings.table, settings.estimates
        linear = equations.linear(self.linearization, h)
        calls = jnp.int64(tab.stages - sum(tab.repeated_stages))
        first = None
        if (estimates or settings.locating) and tab.first_same_as_last:
            first, reused = carried.first_stage(f, u, t, h, settings)
            # The evaluation at the end of the step is no stage of Rosenbrock23.
            calls = calls + int(estimates) - reused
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
            stages=result.stages,
            integral=_integral(
                equations,
                lambda values, slopes: rosenbrock_integral(tab, values, slopes, h),
                result.stages,
                result.slopes,
            ),
            kept=(result.stages, result.slopes) if settings.for_adjoint else None,
        )


@dataclass(frozen=True)
class SdirkMethod:
    """A singly diagonally implicit Runge-Kutta method.

    Every attempt forms one Jacobian and factors one matrix, before its first stage.
    """

    settings: StepSettings
    linearization: Linearization
    newton: NewtonOptions
    """An adjoint's replay iterates as the run did, though it estimates no errors."""

    def start(self, u: jax.Array) -> PreviousStep:
        """Return a previous step that is not known."""
        return PreviousStep(jnp.bool_(False), jnp.zeros_like(u), jnp.float64(0.0))

    def after_change(self, carried: PreviousStep) -> PreviousStep:
        """Return the same, because it holds a state and no slope."""
        return carried

    def step(
        self, equations: Equations, u: jax.Array, t: jax.Array, h: jax.Array, carried: PreviousStep
    ) -> StepResult:
        """Attempt a step of size `h` from the state `u` at `t`."""
        settings = self.settings
        made = sdirk_step(
            settings.table,
            equations.rhs(h),
            equations.linear(self.linearization, h),
            u,
            t,
            h,
            self.newton,
            want_error=settings.estimates,
            previous=carried,
        )
        least_error = None
        if settings.estimates and settings.table.error_estimate == "divided_difference":
            # The first step of an invocation has nothing to estimate from (spec/methods.md §5.5).
            least_error = jnp.where(carried.known, 0.0, 1.0)
        follows = PreviousStep(jnp.bool_(True), u, t)
        return _of_implicit(made, u, follows, carried)._replace(
            least_error=least_error,
            if_clipped=follows,
            integral=_integral(
                equations, lambda values: sdirk_integral(settings.table, values, h), made.stages
            ),
            kept=made.stages if settings.for_adjoint else None,
        )


@dataclass(frozen=True)
class OneStageMethod:
    """The theta method, implicit-explicit Euler, or a linearized step.

    These take fixed steps and keep nothing from one step to the next.
    """

    linearization: Linearization | None
    """That of the implicit part. `None` if there is none, which is at `theta` 0."""
    newton: NewtonOptions
    theta: float
    """The weight of the implicit part, which is 1 for Euler's methods."""
    linearized: bool
    implicit: tuple[bool, ...] | None
    """For each of the leaf's operators, whether it is in the implicit part of
    implicit-explicit Euler. `None` for the methods with one part."""
    for_adjoint: bool = False
    """Whether each step returns `StepResult.kept`."""

    def start(self, u: jax.Array) -> tuple[()]:
        """Return nothing."""
        return ()

    def after_change(self, carried: tuple[()]) -> tuple[()]:
        """Return nothing."""
        return ()

    def step(
        self, equations: Equations, u: jax.Array, t: jax.Array, h: jax.Array, carried: tuple[()]
    ) -> StepResult:
        """Take a step of size `h` from the state `u` at `t`."""
        explicit, implicit = None, equations.rhs(h)
        if self.implicit is not None and not (all(self.implicit) and equations.added is None):
            explicit = equations.only([not chosen for chosen in self.implicit]).rhs(h)
            implicit = replace(equations.only(self.implicit), added=None).rhs(h)
        linear = None
        if self.linearization is not None:
            linear = equations.linear(self.linearization, h)
        if linear is None:
            made = theta_step(0.0, implicit, None, u, t, h, self.newton)
        elif self.linearized:
            parts = (implicit,) if explicit is None else (explicit, implicit)
            made = linearized_step(parts, linear, u, t, h, self.theta)
        elif self.implicit is not None:
            made = imex_euler_step(explicit, implicit, linear, u, t, h, self.newton)
        else:
            made = theta_step(self.theta, implicit, linear, u, t, h, self.newton)
        # A linearized BackwardEuler step gives the same as a converged one, up to rounding,
        # because the integrand is linear.
        weights = (1.0 - self.theta, self.theta)
        return _of_implicit(made, u, (), ())._replace(
            integral=_integral(
                equations,
                lambda values: add_up(terms(weights, h, values)),
                jnp.stack([u, made.u]),
            ),
            kept=(
                jnp.stack([u, made.u if made.change is None else made.change])
                if self.for_adjoint
                else None
            ),
        )


def _one_stage_method(
    node: StepOptions, context: BuildContext, positions: np.ndarray, newton: NewtonOptions
) -> OneStageMethod:
    theta = 1.0 if node.theta is None else node.theta
    names = node.operators if node.imex is None else node.imex.implicit
    return OneStageMethod(
        linearization=(
            None if theta == 0.0 else build_linearization(node, context, positions, names)
        ),
        newton=newton,
        theta=theta,
        linearized=node.implicit_solve == "linearized",
        implicit=None if node.imex is None else tuple(name in names for name in node.operators),
        for_adjoint=context.for_adjoint,
    )


def newton_options(
    tolerances: Tolerances, adaptive: bool, correct: StageCorrection | None = None
) -> NewtonOptions:
    """Return the options of a leaf's Newton iterations, which use its error norm."""
    return NewtonOptions(
        lambda increment, u, stage: error_norm(increment, u, stage, tolerances), adaptive, correct
    )


def _of_implicit(
    made: ImplicitResult, u: jax.Array, carried: Carried, if_rejected: Carried
) -> StepResult:
    return StepResult(
        u=made.u,
        error=_no_estimates(u) if made.error is None else made.error[None],
        failure=made.failure,
        fault=made.fault,
        carried=carried,
        if_rejected=if_rejected,
        work=made.work,
    )


def _integral(
    equations: Equations, rule: Callable[..., jax.Array], *states: jax.Array | None
) -> jax.Array | None:
    """Return a step's integral from the integrand of each row of `states`, given as lists."""
    integrand = equations.integrand
    if integrand is None:
        return None
    return rule(*([integrand(state) for state in rows] for rows in states if rows is not None))


def _no_estimates(u: jax.Array) -> jax.Array:
    return jnp.zeros((0, *u.shape), u.dtype)
