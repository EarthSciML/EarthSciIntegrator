"""The functional that a run accumulates over time (spec/adjoint.md §2.1)."""

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from ..errors import ConfigError, UnsupportedError
from ..numerics import total
from ..problem import Problem
from ..schedule import Functional, RunConfig, StepOptions
from ..tableau import tableau


def _root(config: RunConfig) -> StepOptions | None:
    return config.schedule if isinstance(config.schedule, StepOptions) else None


UNSUPPORTED: tuple[tuple[str, Callable[[RunConfig], bool]], ...] = (
    ("a functional over time of a schedule that is not a single leaf", lambda c: _root(c) is None),
    (
        "a functional over time with an implicit-explicit method",
        lambda c: (leaf := _root(c)) is not None and tableau(leaf.alg).family == "imex",
    ),
    (
        "a functional over time with a linearized theta method",
        lambda c: (
            (leaf := _root(c)) is not None
            and leaf.implicit_solve == "linearized"
            and tableau(leaf.alg).family == "theta"
        ),
    ),
)
"""What this runtime cannot integrate a functional over time with, and whether a run has it."""


def integrates(config: RunConfig) -> bool:
    """Whether a run accumulates a functional."""
    return config.adjoint is not None and config.adjoint.functional.over == "time"


@dataclass(frozen=True, eq=False)
class Integrand:
    """The sum or the mean of some elements of a state variable."""

    positions: np.ndarray
    """Their canonical positions, ascending."""
    weight: float

    @classmethod
    def of(cls, config: RunConfig, problem: Problem) -> "Integrand | None":
        """Return what a run integrates, or `None`."""
        if config.adjoint is None or not integrates(config):
            return None
        for construct, present in UNSUPPORTED:
            if present(config):
                raise UnsupportedError(construct, config.schedule.id)
        functional = config.adjoint.functional
        if functional.integrate_in not in (None, config.schedule.id):
            raise ConfigError(f"integrate_in names {functional.integrate_in!r}, which is no leaf")
        return cls.named_by(functional, problem)

    @classmethod
    def named_by(cls, functional: Functional, problem: Problem) -> "Integrand":
        """Return the sum or the mean that a functional names, whatever its `over`."""
        positions = _chosen(functional, problem)
        weight = 1.0 / positions.size if functional.reduction == "mean" else 1.0
        return cls(positions, weight)

    def over(self, states: np.ndarray) -> Callable[[jax.Array], jax.Array]:
        """Return the integrand as a function of the states at `states`, ascending positions.

        Those of its elements that are not among them count nothing.
        """
        own = np.flatnonzero(np.isin(states, self.positions))
        return lambda u: total(self.weight * u[own].astype(jnp.float64))

    def outside(self, states: np.ndarray) -> Callable[[jax.Array], jax.Array]:
        """Return the rest of the integrand, as a function of the model state."""
        rest = np.setdiff1d(self.positions, states)
        return lambda model: total(self.weight * model[rest].astype(jnp.float64))

    def gradient(self, size: int) -> np.ndarray:
        """Return the derivative with respect to a model state of `size` elements."""
        result = np.zeros(size)
        result[self.positions] = self.weight
        return result


def _chosen(functional: Functional, problem: Problem) -> np.ndarray:
    """Return the canonical positions of a functional's elements."""
    named = [v for v in problem.layout.variables if v.name == functional.variable]
    if not named:
        raise ConfigError(f"the problem has no state {functional.variable!r} for the functional")
    (variable,) = named
    if unknown := functional.where.keys() - set(variable.index_sets):
        raise ConfigError(f"state {variable.name!r} has no index set {min(unknown)!r}")
    chosen: list[slice] = []
    for name, length in zip(variable.index_sets, variable.shape, strict=False):
        given = functional.where.get(name, (1, length))
        first, last = (given, given) if isinstance(given, int) else given
        if not 1 <= first <= last <= length:
            raise ConfigError(f"index set {name!r} has no elements {first} to {last}")
        chosen.append(slice(first - 1, last))
    elements = np.arange(variable.size).reshape(variable.shape, order="F")
    return variable.offset + np.sort(elements[tuple(chosen)].ravel())
