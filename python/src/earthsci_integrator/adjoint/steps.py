"""The adjoint of each one-step method (spec/adjoint.md §4).

An `AdjointMethod` is to the reverse sweep what a `StepMethod` is to a run: the sweep knows
steps, clips and output times, and the method knows how one step is transposed. A new family of
methods adds a class like `ExplicitAdjoint` and a case in `adjoint_method`, and its `StepMethod`
returns `StepResult.kept` in a replay for an adjoint.
"""

from typing import cast

import numpy as np

from ..errors import ConfigError, UnsupportedError
from ..operators.interface import AdjointOperator
from ..operators.planned_products import DifferentiatedOperator
from ..problem import RunSpec
from ..program.context import BuildContext
from ..program.leaf import tolerances_of
from ..program.method import (
    ExplicitMethod,
    OneStageMethod,
    RosenbrockMethod,
    SdirkMethod,
    step_method,
)
from ..program.switching import Switching
from ..schedule import StepOptions, walk
from .equations import AdjointMethod, Wanted
from .explicit import ExplicitAdjoint
from .implicit import LinearizedAdjoint, OneStageAdjoint, SdirkAdjoint
from .rosenbrock import RosenbrockAdjoint
from .switching import AdjointInMode


def adjoint_method(
    node: StepOptions, context: BuildContext, positions: np.ndarray, wanted: Wanted
) -> AdjointMethod:
    """Return the adjoint of a leaf's method. `positions` are those of the leaf's states.

    Raises `UnsupportedError` for a method whose adjoint is not implemented, and for an operator
    that lacks a product the adjoint needs.
    """
    method = _of_method(node, context, positions, wanted)
    surfaces = Switching.of(node, context)
    return method if surfaces is None else AdjointInMode(method, surfaces)


def _of_method(
    node: StepOptions, context: BuildContext, positions: np.ndarray, wanted: Wanted
) -> AdjointMethod:
    method = step_method(node, context, positions, tolerances_of(node.control, positions, context))
    everything = (True,) * len(node.operators)
    none = (False,) * len(node.operators)
    match method:
        case ExplicitMethod(settings=settings):
            _require_products(node, context, wanted, none)
            return ExplicitAdjoint(settings.table, settings.stage_loop)
        case RosenbrockMethod(settings=settings):
            weights = settings.table.d
            in_time = any(weights) if isinstance(weights, tuple) else True
            _require_products(node, context, wanted, everything, in_time=in_time)
            return RosenbrockAdjoint(settings.table, method.linearization, settings.stage_loop)
        case SdirkMethod(settings=settings):
            _require_products(node, context, wanted, none)
            return SdirkAdjoint(settings.table, method.linearization, settings.stage_loop)
        case OneStageMethod(linearized=True) if node.alg != "Theta":
            _require_products(node, context, wanted, method.implicit or everything)
            assert method.linearization is not None  # only `theta` 0 has none
            return LinearizedAdjoint(method.linearization, method.implicit)
        case OneStageMethod(linearized=False):
            _require_products(node, context, wanted, none)
            return OneStageAdjoint(method.linearization, method.theta, method.implicit)
    # The specification does not define the adjoint of a linearized theta step.
    form = "a linearized step of " if node.implicit_solve == "linearized" else ""
    raise UnsupportedError(f"the adjoint of {form}alg {node.alg!r}", node.id)


def _require_products(
    node: StepOptions,
    context: BuildContext,
    wanted: Wanted,
    linearized: tuple[bool, ...],
    *,
    in_time: bool = False,
) -> None:
    """Raise `UnsupportedError` for an operator of a leaf without a product that is needed.

    Every operator needs the products of its right-hand side. Those for which `linearized`
    holds also need those of their Jacobian, which the step reads, and with `in_time` those of
    their time derivative (spec/operator-interface.md §8.3).
    """
    for name, second_order in zip(node.operators, linearized, strict=True):
        operator = context.problem.operators[name]
        by_state, by_parameters = ["vjp_u"], ["vjp_p"]
        if second_order:
            by_state += [] if operator.linear_in_u else ["hess_u"]
            by_parameters += ["hess_p"]
        if in_time and operator.depends_on_t:
            by_state += ["ft_vjp_u"]
            by_parameters += ["ft_vjp_p"]
        products = [*by_state, *(by_parameters if wanted.parameters else ())]
        if wanted.read_by(operator):
            products += [name.replace("_p", "_forcing") for name in by_parameters]
        for product in products:
            if not hasattr(operator, product):
                raise UnsupportedError(
                    f"the adjoint of operator {name!r}, which has no {product}", node.id
                )


def require_parameters(spec: RunSpec, chosen: np.ndarray) -> None:
    """Raise `ConfigError` if a plan lacks an operator's derivatives by a chosen parameter.

    `chosen` marks the parameters that `adjoint.wrt` names.
    """
    names = {spec.problem.param_names[i] for i in np.flatnonzero(chosen).tolist()}
    names |= {name for name, (start, _) in spec.problem.fields.items() if chosen[start]}
    for node in walk(spec.config.schedule):
        for name in node.operators if isinstance(node, StepOptions) else ():
            operator = spec.problem.operators[name]
            if not isinstance(operator, DifferentiatedOperator):
                continue
            if missing := sorted(names & {*operator.not_differentiated}):
                raise ConfigError(
                    f"schedule node {node.id!r}: operator {name!r}: parameter {missing[0]!r} is "
                    "outside the plan's adjoint parameter axis, which has those that the run "
                    "configuration named when the plan was made"
                )


def adjoint_operators(node: StepOptions, context: BuildContext) -> tuple[AdjointOperator, ...]:
    """Return a leaf's operators, which `adjoint_method` found to have the products it needs."""
    return tuple(
        cast("AdjointOperator", context.problem.operators[name]) for name in node.operators
    )
