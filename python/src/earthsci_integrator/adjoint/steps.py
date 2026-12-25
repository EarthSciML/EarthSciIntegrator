"""The adjoint steps of the one-step methods (spec/adjoint.md §4).

An `AdjointMethod` is to the reverse sweep what a `StepMethod` is to a run: the sweep knows
steps, clips and output times, and the method knows how one step is transposed. A new family of
methods adds a class like `ExplicitAdjoint` and a line in `adjoint_method`, and its
`StepMethod` returns `StepResult.kept` when `StepSettings.for_adjoint` holds.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple, Protocol, cast

import jax
import jax.numpy as jnp
import numpy as np

from ..errors import UnsupportedError
from ..kernels.explicit import first_failed
from ..kernels.sums import add_up, terms
from ..numerics import call_operator
from ..operators.interface import AdjointOperator, DocumentFault, no_document_fault
from ..program.context import BuildContext
from ..program.forcing import ForcingEpochs
from ..schedule import LeafNode
from ..tableau import Tableau, tableau
from ..time_arithmetic import stage_time


class Cotangents(NamedTuple):
    """The derivatives of the functional with respect to the state and to the parameters."""

    u: jax.Array
    """f64: for a leaf's states, or for the model state."""
    p: jax.Array
    """f64: for every parameter. A step returns what it adds to them."""
    fault: DocumentFault


@dataclass(frozen=True, eq=False)
class AdjointEquations:
    """The transposed derivatives of a leaf's equations, over the leaf's own states."""

    operators: tuple[AdjointOperator, ...]
    parts: tuple[slice | np.ndarray, ...]
    """For each operator, the places among the leaf's states that it writes."""
    states: slice | np.ndarray
    """The leaf's states in the model state."""
    model: jax.Array
    """A model state. No operator reads what it holds outside the leaf's states."""
    p: jax.Array
    """The parameters of the run."""
    forcing: ForcingEpochs
    wants_p: bool
    """Whether the derivative with respect to the parameters is asked for. If not, it is
    zero."""
    integrand: jax.Array | None = None
    """The gradient, over the leaf's states, of the functional that the leaf integrates."""

    def place(self, u: jax.Array) -> jax.Array:
        """Return a model state with the leaf's states `u` in it."""
        return self.model.at[self.states].set(u)

    def vjp(self, u: jax.Array, t: jax.Array, w: jax.Array) -> Cotangents:
        """Return the products of the leaf's right-hand side at the leaf's states `u` with `w`."""
        model = self.place(u)
        t, forcing = self.forcing.at(t)
        by_u, by_p, fault = jnp.zeros_like(w), jnp.zeros_like(self.p), no_document_fault()
        for operator, part in zip(self.operators, self.parts, strict=True):
            made = call_operator(operator.vjp_u, model, self.p, t, forcing, w[part])
            by_u, fault = by_u + made.value[self.states], first_failed(fault, made.fault)
            if self.wants_p:
                made = call_operator(operator.vjp_p, model, self.p, t, forcing, w[part])
                by_p, fault = by_p + made.value, first_failed(fault, made.fault)
        return Cotangents(by_u, by_p, fault)


class AdjointMethod(Protocol):
    """The transposed steps of a one-step method."""

    def kept(self, u: jax.ShapeDtypeStruct) -> Any:
        """Return the shapes of the `StepResult.kept` of a step from states like `u`."""

    def step(
        self, equations: AdjointEquations, kept: Any, t: jax.Array, h: jax.Array, w: jax.Array
    ) -> Cotangents:
        """Return the cotangent of the state before a step from that of the state after it.

        `kept` is what the step of size `h` from `t` returned as `StepResult.kept`, and `w` the
        cotangent of the leaf's states. The result's `p` is the step's part alone. The
        integral's cotangent is 1 in every step.
        """


def adjoint_method(
    node: LeafNode, context: BuildContext, positions: np.ndarray, wants_p: bool
) -> AdjointMethod:
    """Return the adjoint of a leaf's method. `positions` are those of the leaf's states.

    Raises `UnsupportedError` for a method whose adjoint is not implemented, and for an operator
    that lacks a product the adjoint needs.
    """
    table = tableau(node.alg)
    if table.family != "explicit_rk":
        raise UnsupportedError(f"the adjoint of alg {node.alg!r}", node.id)
    require_products(node, context, ("vjp_u", "vjp_p") if wants_p else ("vjp_u",))
    return ExplicitAdjoint(table)


def require_products(node: LeafNode, context: BuildContext, products: Sequence[str]) -> None:
    """Raise `UnsupportedError` for an operator of a leaf without one of these products."""
    for name in node.operators:
        for product in products:
            if not hasattr(context.problem.operators[name], product):
                raise UnsupportedError(
                    f"the adjoint of operator {name!r}, which has no {product}", node.id
                )


@dataclass(frozen=True)
class ExplicitAdjoint:
    """The adjoint of an explicit Runge-Kutta method (spec/adjoint.md §4.1).

    It evaluates the products once at each stage whose value the step's result depends on. The
    program has every stage written out.
    """

    table: Tableau

    def kept(self, u: jax.ShapeDtypeStruct) -> jax.ShapeDtypeStruct:
        """Return the shape of the stage states."""
        return jax.ShapeDtypeStruct((self.table.stages, *u.shape), u.dtype)

    def step(
        self,
        equations: AdjointEquations,
        kept: jax.Array,
        t: jax.Array,
        h: jax.Array,
        w: jax.Array,
    ) -> Cotangents:
        """Return the cotangents before a step whose stage states are `kept`."""
        times = stage_time(jnp, t, np.array(self.table.c), h)
        if self.table.form == "butcher":
            return self._butcher(equations, kept, times, h, w)
        return self._shu_osher(equations, kept, times, h, w)

    def _butcher(
        self,
        equations: AdjointEquations,
        stages: jax.Array,
        times: jax.Array,
        h: jax.Array,
        w: jax.Array,
    ) -> Cotangents:
        a, b = self.table.A, self.table.b
        assert a is not None and b is not None  # the form has them
        # The cotangent of each stage state, of the stages that count, last first.
        of_stage: dict[int, Cotangents] = {}
        for i in reversed(range(self.table.stages)):
            later = sorted(of_stage)
            summands = [
                *terms((b[i],), h, [w]),
                *terms(tuple(a[j][i] for j in later), h, [of_stage[j].u for j in later]),
            ]
            made = None
            if summands:
                made = equations.vjp(stages[i], times[i], add_up(summands))
            if equations.integrand is not None and b[i] != 0.0:
                direct = (h * b[i]) * equations.integrand
                made = _plus(made, direct, equations.p)
            if made is not None:
                of_stage[i] = made
        ascending = [of_stage[i] for i in sorted(of_stage)]
        return Cotangents(add_up([w, *(made.u for made in ascending)]), *_rest(ascending))

    def _shu_osher(
        self,
        equations: AdjointEquations,
        stages: jax.Array,
        times: jax.Array,
        h: jax.Array,
        w: jax.Array,
    ) -> Cotangents:
        alpha, beta = self.table.alpha, self.table.beta
        assert alpha is not None and beta is not None  # the form has them
        count = self.table.stages
        # The cotangents of the states and of the integrals after each stage, by stage.
        of_state, of_integral = {count: w}, {count: 1.0}
        products = []
        for j in reversed(range(count)):
            later = range(j + 1, count + 1)
            states = [of_state[i] for i in later]
            by_alpha = tuple(alpha[i - 1][j] for i in later)
            by_beta = tuple(beta[i - 1][j] for i in later)
            integrals = [of_integral[i] for i in later]
            of_integral[j] = sum(x * q for x, q in zip(by_alpha, integrals, strict=True))
            made = None
            if any(by_beta):
                made = equations.vjp(stages[j], times[j], add_up(terms(by_beta, h, states)))
            weight = sum(x * q for x, q in zip(by_beta, integrals, strict=True))
            if equations.integrand is not None and weight != 0.0:
                made = _plus(made, (h * weight) * equations.integrand, equations.p)
            summands = terms(by_alpha, 1.0, states)
            if made is not None:
                products.append(made)
                summands.append(made.u)
            of_state[j] = add_up(summands) if summands else jnp.zeros_like(w)
        return Cotangents(of_state[0], *_rest(products[::-1]))


def _plus(made: Cotangents | None, u: jax.Array, p: jax.Array) -> Cotangents:
    """Return products with `u` added, or `u` alone when there are none."""
    if made is None:
        return Cotangents(u, jnp.zeros_like(p), no_document_fault())
    return made._replace(u=made.u + u)


def _rest(products: list[Cotangents]) -> tuple[jax.Array, DocumentFault]:
    """Return the sum over ascending stages for the parameters, and the first fault met."""
    fault = no_document_fault()
    for made in reversed(products):
        fault = first_failed(fault, made.fault)
    return add_up([made.p for made in products]), fault


def adjoint_operators(node: LeafNode, context: BuildContext) -> tuple[AdjointOperator, ...]:
    """Return a leaf's operators, which `adjoint_method` found to have the products it needs."""
    return tuple(
        cast("AdjointOperator", context.problem.operators[name]) for name in node.operators
    )
