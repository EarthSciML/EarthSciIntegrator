"""Step-size control: the controllers and the first step (spec/methods.md §8 and §9).

A controller's memory and every size are scalars. Nothing here branches on a value or
combines values of different units, so the functions also serve many units at once under
`jax.vmap`.
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import IntEnum
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp

from ..errors import ConfigError
from ..operators.interface import DocumentFault, Evaluation
from ..tableau import ControllerConstants, KppConstants, Tableau
from ..time_arithmetic import clamp_step, eps, next_up, round_proposal
from .explicit import first_failed
from .norms import Tolerances, rms_norm

type ControllerKind = Literal["PI", "I", "PID", "KPP"]


class ControllerState(NamedTuple):
    """A step-size controller's memory (spec/methods.md §8.6). Every field is a scalar."""

    eold: jax.Array
    """f64: the PI controller's previous error."""
    pid_history: jax.Array
    """f64[2]: the PID controller's last two inverse errors, the latest first."""
    accepted_any: jax.Array
    """bool: whether the leaf has accepted a step in this run."""
    reject_last: jax.Array
    """bool: KPP's rule only, whether the previous attempt was rejected."""
    reject_more: jax.Array
    """bool: KPP's rule only, whether the last two attempts were rejected."""


@dataclass(frozen=True, kw_only=True)
class Controller:
    """A controller with the constants its method's table gives."""

    kind: ControllerKind
    constants: ControllerConstants
    order: int
    embedded_order: int
    kpp: KppConstants | None = None

    @classmethod
    def of(cls, kind: ControllerKind, tab: Tableau) -> "Controller":
        """Return the controller for a method. Raises `ConfigError` if it cannot have it."""
        if tab.controller is None or tab.embedded_order is None:
            raise ConfigError(f"alg {tab.name!r} has no error estimate, so its leaf must give dt")
        if kind == "KPP" and tab.kpp is None:
            raise ConfigError(
                f"controller 'KPP' is for KPP's Rosenbrock methods only, not alg {tab.name!r}"
            )
        return cls(
            kind=kind,
            constants=tab.controller,
            order=tab.order,
            embedded_order=tab.embedded_order,
            kpp=tab.kpp if kind == "KPP" else None,
        )

    @property
    def starts_afresh(self) -> bool:
        """Whether every invocation of the leaf discards the controller's memory."""
        return self.kind == "KPP"

    def initial_state(self) -> ControllerState:
        """Return the memory at the start of a run."""
        return ControllerState(
            eold=jnp.float64(self.constants.qoldinit),
            pid_history=jnp.ones(2, jnp.float64),
            accepted_any=jnp.bool_(False),
            reject_last=jnp.bool_(False),
            reject_more=jnp.bool_(False),
        )


class Failure(IntEnum):
    """Why an attempt has no result that an error could judge. It is always rejected."""

    NONE = 0
    SINGULAR_MATRIX = 1
    NO_CONVERGENCE = 2


class Decision(NamedTuple):
    """What a controller made of one attempt."""

    accepted: jax.Array
    size: jax.Array
    """The next size: after an accepted step before `propose` rounds and bounds it."""
    state: ControllerState


def decide(
    controller: Controller,
    state: ControllerState,
    error: jax.Array,
    h: jax.Array,
    base: jax.Array,
    violation: jax.Array,
    failure: jax.Array,
) -> Decision:
    """Accept or reject an attempt of size `h` with the scaled error `error`.

    `base` is the size that an accepted step's proposal is formed from (`proposal_base`).
    An error that is not finite, a `violation` of the domain and a `failure` each reject the
    attempt with a size of their own, and leave the memory as it is (spec/methods.md §8.5).
    """
    constants = controller.constants
    usable = jnp.isfinite(error) & ~violation & (failure == Failure.NONE)
    factor = _factor(controller, state, error)
    passes = factor >= constants.pid_accept_safety if controller.kind == "PID" else error <= 1.0
    accepted = usable & passes

    grown, kept = _after_acceptance(controller, state, error, factor, base)
    singular = failure == Failure.SINGULAR_MATRIX
    shrunk = jnp.select(
        [singular | usable, failure == Failure.NO_CONVERGENCE],
        [
            _rejection_size(controller, state, jnp.where(singular, 2.0, error), h),
            h / constants.failfactor,
        ],
        h * constants.qmin,
    )
    refused = state
    if controller.kind == "KPP":
        refused = state._replace(
            reject_more=state.reject_last, reject_last=jnp.ones_like(state.reject_last)
        )
    size = jnp.where(accepted, grown, shrunk)
    after = jax.tree.map(
        lambda yes, no, unchanged: jnp.where(accepted, yes, jnp.where(usable, no, unchanged)),
        kept,
        refused,
        state,
    )
    return Decision(accepted, size, after)


def _rejection_size(
    controller: Controller, state: ControllerState, error: jax.Array, h: jax.Array
) -> jax.Array:
    """Return the size after an attempt of size `h` that the error rejects."""
    constants = controller.constants
    factor = _factor(controller, state, error)
    match controller.kind:
        case "PI":
            q = jnp.minimum(1.0 / constants.qmin, error**constants.beta1 / constants.gamma)
            return h / q
        case "I":
            return h / factor
        case "PID":
            return h * factor
        case "KPP":
            return h * jnp.where(state.reject_more, _kpp(controller).fac_rej, factor)


def _factor(controller: Controller, state: ControllerState, error: jax.Array) -> jax.Array:
    """Return the factor that divides the size under PI and I, or multiplies it otherwise."""
    constants = controller.constants
    if controller.kind == "PID":
        k = min(controller.order, controller.embedded_order) + 1
        product = (
            _inverse_error(error) ** (constants.beta1 / k)
            * state.pid_history[0] ** (constants.beta2 / k)
            * state.pid_history[1] ** (constants.pid_beta3 / k)
        )
        return 1.0 + jnp.arctan(product - 1.0)
    if controller.kind == "KPP":
        kpp = _kpp(controller)
        # An error of 0 gives infinity here, and so the largest factor.
        return jnp.clip(kpp.fac_safe / error ** (1.0 / kpp.elo), kpp.fac_min, kpp.fac_max)
    if controller.kind == "PI":
        q = error**constants.beta1 / state.eold**constants.beta2 / constants.gamma
    else:
        q = error ** (1.0 / (controller.embedded_order + 1)) / constants.gamma
    least = 1.0 / jnp.where(state.accepted_any, constants.qmax, constants.qmax_first_step)
    return jnp.where(error == 0.0, least, jnp.clip(q, least, 1.0 / constants.qmin))


def _after_acceptance(
    controller: Controller,
    state: ControllerState,
    error: jax.Array,
    factor: jax.Array,
    base: jax.Array,
) -> tuple[jax.Array, ControllerState]:
    """Return the size after an accepted step, not yet rounded, and the new memory."""
    constants = controller.constants

    def steadied(q: jax.Array, size: jax.Array) -> jax.Array:
        steady = (constants.qsteady_min <= q) & (q <= constants.qsteady_max)
        return jnp.where(steady, base, size)

    state = state._replace(accepted_any=jnp.ones_like(state.accepted_any))
    match controller.kind:
        case "PI":
            state = state._replace(eold=jnp.maximum(error, constants.qoldinit))
            return steadied(factor, base / factor), state
        case "I":
            return steadied(factor, base / factor), state
        case "PID":
            history = jnp.stack([_inverse_error(error), state.pid_history[0]])
            return steadied(1.0 / factor, base * factor), state._replace(pid_history=history)
        case "KPP":
            size = base * factor
            cleared = jnp.zeros_like(state.reject_last)
            return (
                jnp.where(state.reject_last, jnp.minimum(size, base), size),
                state._replace(reject_last=cleared, reject_more=cleared),
            )


def _inverse_error(error: jax.Array) -> jax.Array:
    return 1.0 / jnp.maximum(error, jnp.finfo(jnp.float64).eps)


def _kpp(controller: Controller) -> KppConstants:
    assert controller.kpp is not None  # `Controller.of` made sure
    return controller.kpp


# Sizes (spec/methods.md §8.6)


def proposal_base(
    t: jax.Array,
    h: jax.Array,
    size: jax.Array,
    lands: jax.Array,
    previous_accepted: jax.Array,
    dtmin: jax.Array,
    dtmax: jax.Array,
) -> jax.Array:
    """Return the size from which the proposal after an accepted step is formed.

    The step went from `t` with the size `h`, which `stop_rule` made of the controller's
    `size`. A step that lands on a stop counts with its own size, within the bounds, when
    the attempt before it was accepted, and with the controller's size when it was not.
    """
    return jnp.where(lands & previous_accepted, clamp_step(jnp, t, h, dtmin, dtmax), size)


def propose(t: jax.Array, size: jax.Array, dtmin: jax.Array, dtmax: jax.Array) -> jax.Array:
    """Return `size` rounded and bounded, as the proposal after a step that ended at `t`."""
    return clamp_step(jnp, t, round_proposal(jnp, t, size), dtmin, dtmax)


class FirstStep(NamedTuple):
    """The size of a leaf's first step, and what it took to find it."""

    h: jax.Array
    """NaN when the second evaluation gave a NaN."""
    rhs: jax.Array
    """int64: the evaluations of the right-hand side."""
    fault: DocumentFault


def first_step(
    f: Callable[[jax.Array, jax.Array], Evaluation],
    u: jax.Array,
    t: jax.Array,
    order: int,
    tolerances: Tolerances,
    dtmin: jax.Array,
    dtmax: jax.Array,
    small: jax.Array | float = 1e-6,
) -> FirstStep:
    """Return the size of the first step from `u` at `t` (spec/methods.md §9).

    `dtmax` must already be no more than the distance to the first stop. `small` is the size
    of a step about which nothing is known, in seconds.
    """
    counted = tolerances.counted
    scale = tolerances.abstol + jnp.abs(u.astype(jnp.float64)) * tolerances.reltol

    def norm(x: jax.Array) -> jax.Array:
        return rms_norm(x.astype(jnp.float64) / scale, counted)

    start = f(u, t)
    d0, d1 = norm(u), norm(start.value)
    least = next_up(jnp, jnp.maximum(dtmin, eps(jnp, t)))
    small = jnp.maximum(least, small)
    unusable = jnp.any(counted & jnp.isnan(start.value)) | jnp.isnan(d1)

    h0 = jnp.minimum(jnp.where((d0 < 1e-5) | (d1 < 1e-5), small, d0 / d1 / 100.0), dtmax)
    end = f(u + h0.astype(u.dtype) * start.value, t + h0)
    unchanged = jnp.all(~counted | (end.value == start.value))
    d2 = norm(end.value - start.value) / h0
    # A NaN in `d2` goes through each maximum and minimum below.
    largest = jnp.maximum(d1, d2)
    h1 = jnp.where(
        largest <= 1e-15,
        jnp.maximum(small, h0 * 1e-3),
        10.0 ** (-(2.0 + jnp.log10(largest)) / order),
    )
    estimate = jnp.minimum(jnp.minimum(100.0 * h0, h1), dtmax)
    h = jnp.maximum(least, jnp.where(unchanged, 100.0 * h0, estimate))
    # After a first evaluation that is unusable, the second one does not count.
    fault = jax.tree.map(
        lambda alone, both: jnp.where(unusable, alone, both),
        start.fault,
        first_failed(start.fault, end.fault),
    )
    return FirstStep(
        h=jnp.where(unusable, least, h),
        rhs=jnp.where(unusable, 1, 2).astype(jnp.int64),
        fault=fault,
    )
