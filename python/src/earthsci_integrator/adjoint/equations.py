"""What the adjoint of every one-step method is made of (spec/adjoint.md §3)."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from enum import IntEnum
from itertools import compress
from typing import Any, NamedTuple, Protocol

import jax
import jax.numpy as jnp
import numpy as np

from ..kernels.explicit import first_failed
from ..numerics import call_operator
from ..operators.interface import (
    AdjointOperator,
    DataWindow,
    DocumentFault,
    Evaluation,
    no_document_fault,
)
from ..program.forcing import ForcingEpochs


class Unsolved(IntEnum):
    """Why a transposed linear system has no solution. The derivatives then mean nothing."""

    NONE = 0
    SINGULAR = 1
    """Its matrix cannot be factored."""
    MISSED = 2
    """The solution that was found leaves too large a residual."""


@dataclass(frozen=True)
class Wanted:
    """What a sweep differentiates with respect to besides the state.

    The derivatives are one vector: those by the parameters of the run, those by the windows of
    the data in the epoch of the steps that are reversed, and those by the same windows in the
    epoch after it, which stages at its start read (spec/adjoint.md §6.3).
    """

    count: int
    """The number of the parameters of the run."""
    parameters: bool
    """Whether the derivatives by the parameters are asked for. If not, they are zero."""
    windows: tuple[DataWindow, ...] = ()

    @property
    def size_of_data(self) -> int:
        """The number of the derivatives by the data of one epoch."""
        return sum(window.size for window in self.windows)

    @property
    def none(self) -> jax.Array:
        """The vector with every derivative zero."""
        return jnp.zeros(self.count + 2 * self.size_of_data)

    def read_by(self, operator: Any) -> bool:
        """Return whether an operator may read data of a window."""
        if not self.windows:
            return False
        buffers = getattr(operator, "buffers", None)
        return buffers is None or any(window.buffer in buffers for window in self.windows)

    def of_epochs(self, by_data: jax.Array, forcing: ForcingEpochs, t: jax.Array) -> jax.Array:
        """Return the derivatives by the data of both epochs from those by the values that a
        stage at `t` reads."""
        now, later, start = [], [], 0
        for window in self.windows:
            own = by_data[start : start + window.size]
            follows = forcing.is_following(window.buffer, t)
            now.append(jnp.where(follows, 0.0, own))
            later.append(jnp.where(follows, own, 0.0))
            start += window.size
        return jnp.concatenate([*now, *later])


class Cotangents(NamedTuple):
    """The derivatives of the functional with respect to the state and to the wanted."""

    u: jax.Array
    """f64: for a leaf's states, or for the model state."""
    p: jax.Array
    """f64: for every parameter of the run, and for data as `Wanted` says. A step returns what it
    adds to them."""
    fault: DocumentFault
    unsolved: jax.Array | np.int32 = np.int32(Unsolved.NONE)
    """int32: an `Unsolved`, for the first system without a solution. A check that failed before
    it leaves it out."""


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
    wanted: Wanted
    """What the products give derivatives by besides the state."""
    held: jax.Array | None = None
    """The parameters with the shifts after them that hold each switching surface on the side
    that the step was taken on, for a leaf that locates surfaces."""
    integrand: jax.Array | None = None
    """The gradient, over the leaf's states, of the functional that the leaf integrates."""

    def place(self, u: jax.Array) -> jax.Array:
        """Return a model state with the leaf's states `u` in it."""
        return self.model.at[self.states].set(u)

    @property
    def given(self) -> jax.Array:
        """The parameters as the operators receive them."""
        return self.p if self.held is None else self.held

    def only(self, chosen: Sequence[bool]) -> "AdjointEquations":
        """Return the equations with those operators for which `chosen` holds, in order."""
        return replace(
            self,
            operators=tuple(compress(self.operators, chosen)),
            parts=tuple(compress(self.parts, chosen)),
        )

    def vjp(self, u: jax.Array, t: jax.Array, w: jax.Array, *, of_state: bool = True) -> Cotangents:
        """Return the products of the leaf's right-hand side at the leaf's states `u` with `w`.

        Without `of_state` the one with respect to the state is not formed, and is zero.
        """
        arguments = self.place(u), self.given, *self.forcing.at(t)
        return self._sum(
            t,
            lambda op, part: call_operator(op.vjp_u, *arguments, w[part]) if of_state else None,
            lambda op, part: call_operator(op.vjp_p, *arguments, w[part]),
            lambda op, part: call_operator(op.vjp_forcing, *arguments, w[part]),
        )

    def of_jacobian(self, u: jax.Array, t: jax.Array, mu: jax.Array, v: jax.Array) -> Cotangents:
        """Return the gradient of the sum over i of mu[i]ᵀ J v[i], where J is the Jacobian.

        Each row of `mu` and of `v` covers the leaf's states, `u` among them.
        """
        arguments = self.place(u), self.given, *self.forcing.at(t)
        whole = jnp.zeros((v.shape[0], self.model.size), v.dtype).at[:, self.states].set(v)
        return self._sum(
            t,
            lambda op, part: (
                None if op.linear_in_u else call_operator(op.hess_u, *arguments, mu[:, part], whole)
            ),
            lambda op, part: call_operator(op.hess_p, *arguments, mu[:, part], whole),
            lambda op, part: call_operator(op.hess_forcing, *arguments, mu[:, part], whole),
        )

    def of_time_derivative(self, u: jax.Array, t: jax.Array, w: jax.Array) -> Cotangents:
        """Return the gradient of the product of `w` with the partial time derivative."""
        arguments = self.place(u), self.given, *self.forcing.at(t)

        def product(name: str) -> _Product:
            def of(op: AdjointOperator, part: slice | np.ndarray) -> Evaluation | None:
                if not op.depends_on_t:
                    return None
                product: Callable[..., Evaluation] = getattr(op, name)
                return call_operator(product, *arguments, w[part])

            return of

        return self._sum(t, product("ft_vjp_u"), product("ft_vjp_p"), product("ft_vjp_forcing"))

    def _sum(
        self, t: jax.Array, of_state: "_Product", of_parameters: "_Product", of_data: "_Product"
    ) -> Cotangents:
        """Return the sums of three products over the operators, for a stage at `t`. `None` stands
        for zero."""
        wanted = self.wanted
        by_u, by_p = jnp.zeros(self.model.size), jnp.zeros(wanted.count)
        by_data = jnp.zeros(wanted.size_of_data)
        fault = no_document_fault()
        for operator, part in zip(self.operators, self.parts, strict=True):
            made = of_state(operator, part)
            if made is not None:
                by_u, fault = by_u + made.value, first_failed(fault, made.fault)
            made = of_parameters(operator, part) if wanted.parameters else None
            if made is not None:
                by_p, fault = by_p + made.value, first_failed(fault, made.fault)
            made = of_data(operator, part) if wanted.read_by(operator) else None
            if made is not None:
                by_data, fault = by_data + made.value, first_failed(fault, made.fault)
        if wanted.windows:
            of_epochs = wanted.of_epochs(by_data, self.forcing, t)
            by_p = jnp.concatenate([by_p, of_epochs])
        return Cotangents(by_u[self.states], by_p, fault)


type _Product = Callable[[AdjointOperator, slice | np.ndarray], Evaluation | None]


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


def state_shapes(count: int, u: jax.ShapeDtypeStruct) -> jax.ShapeDtypeStruct:
    """Return the shape of `count` states like `u`."""
    return jax.ShapeDtypeStruct((count, *u.shape), u.dtype)


def combined(parts: Sequence[Cotangents], *others: jax.Array) -> Cotangents:
    """Return the sum of `others` and of cotangents, and the first fault among those."""
    fault = no_document_fault()
    by_u, by_p = sum(others, start=jnp.zeros_like(parts[0].u)), jnp.zeros_like(parts[0].p)
    unsolved: jax.Array | np.int32 = np.int32(Unsolved.NONE)
    for part in parts:
        by_u, by_p = by_u + part.u, by_p + part.p
        unsolved = first_unsolved(fault, unsolved, part.unsolved)
        fault = first_failed(fault, part.fault)
    return Cotangents(by_u, by_p, fault, unsolved)


def first_unsolved(
    fault: DocumentFault, before: jax.Array | np.int32 | int, after: jax.Array | np.int32 | int
) -> jax.Array:
    """Return the first of two `Unsolved`, the second only if `fault`, which is from before it, has
    no failed check. What follows a failure is not a failure of its own."""
    found = jnp.where(jnp.asarray(before) != Unsolved.NONE, before, after)
    return jnp.where(
        (fault.check >= 0) & (jnp.asarray(before) == Unsolved.NONE), Unsolved.NONE, found
    ).astype(jnp.int32)
