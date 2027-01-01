"""What the methods of a `solve` node share (spec/methods.md §15.1 and §15.2).

A solve finds the root of a residual G over some unknowns, each of which may have bounds. The
functions here are pure functions of arrays with one element for each unknown.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..operators.interface import DocumentFault, Evaluation, FrozenSamples
from .explicit import first_failed
from .linear import LinearSolver
from .linear.krylov import GMRES
from .linear.rows import BlockLayout


class SolveWork(NamedTuple):
    """The work of some solves. Every field is an int64 count.

    An evaluation counts once, for the whole domain or for the blocks that need it. One that
    is not made because its result is known (spec/methods.md §15.10) does not count.
    """

    attempts: jax.Array | int = 0
    """The first attempts and those of recovery actions."""
    iterations: jax.Array | int = 0
    """Iterations, or passes of `relax`, of all attempts."""
    residuals: jax.Array | int = 0
    """Evaluations of the residual document, line-search trials included."""
    observeds: jax.Array | int = 0
    """Evaluations of the document that computes the observeds a solve reads, which can give
    the residual too."""
    jacobians: jax.Array | int = 0
    factorizations: jax.Array | int = 0
    """Matrices factored. The blocks of all cells together are one."""


def no_work() -> SolveWork:
    """Return the counts of a solve that has evaluated nothing."""
    return SolveWork(*(jnp.int64(0) for _ in SolveWork._fields))


def more_work(work: SolveWork, **added: jax.Array | int) -> SolveWork:
    """Return `work` with some counts increased."""
    return work._replace(
        **{
            name: getattr(work, name) + jnp.asarray(count, jnp.int64)
            for name, count in added.items()
        }
    )


class Box(NamedTuple):
    """The bounds of the unknowns, infinite where there is none."""

    lower: jax.Array
    upper: jax.Array

    def project(self, z: jax.Array) -> jax.Array:
        """Return `mid(l, z, u)`."""
        return jnp.minimum(jnp.maximum(z, self.lower), self.upper)

    def residual(self, z: jax.Array, g: jax.Array) -> jax.Array:
        """Return R = z - mid(l, z + G, u), which is infinite where G is not a number: the
        bounds must not hide it.

        Between the bounds it is -G, which subtracting z again would lose for a large z.
        """
        moved = z + g
        r = jnp.where(
            moved <= self.lower,
            z - self.lower,
            jnp.where(moved >= self.upper, z - self.upper, -g),
        )
        return jnp.where(jnp.isnan(g), jnp.inf, r)

    def held(self, z: jax.Array, g: jax.Array) -> jax.Array:
        """Return where R takes a bound."""
        moved = z + g
        return (moved <= self.lower) | (moved >= self.upper)


@dataclass(frozen=True, eq=False)
class Blocks:
    """A division of the unknowns: `number` holds the block of each, counted from 0."""

    number: np.ndarray
    count: int

    @classmethod
    def of(cls, number: np.ndarray) -> "Blocks":
        return cls(number, int(number.max(initial=-1)) + 1)

    @classmethod
    def whole(cls, size: int) -> "Blocks":
        """Return one block of every unknown."""
        return cls(np.zeros(size, np.int64), 1)

    @cached_property
    def _members(self) -> np.ndarray | None:
        """[block, member]: the unknowns of each block, or `None` if the sizes differ."""
        sizes = np.bincount(self.number, minlength=self.count)
        if np.any(sizes != sizes[0]):
            return None
        return np.argsort(self.number, kind="stable").reshape(self.count, -1)

    def largest(self, x: jax.Array) -> jax.Array:
        """Return the largest element of each block. `x` must not be negative."""
        if self._members is not None:
            return jnp.max(x[self._members], axis=1, initial=0.0)
        return jax.ops.segment_max(x, self.number, self.count)

    def total(self, x: jax.Array) -> jax.Array:
        """Return the sum of each block's elements."""
        if self._members is not None:
            return jnp.sum(x[self._members], axis=1)
        return jax.ops.segment_sum(x, self.number, self.count)

    def any(self, x: jax.Array) -> jax.Array:
        """Return for each block whether one of its elements holds."""
        return self.largest(x.astype(jnp.int32)) > 0

    def all(self, x: jax.Array) -> jax.Array:
        """Return for each block whether all of its elements hold."""
        return ~self.any(~x)

    def spread(self, x: jax.Array) -> jax.Array:
        """Return for each unknown the value of its block."""
        return x[self.number]


@dataclass(frozen=True, eq=False)
class AlgebraicSystem:
    """The equations of a solve, as functions of the unknowns and the parameters.

    The rest of the model state, the time and the data are already bound.
    """

    residual: Callable[[jax.Array, jax.Array], Evaluation]
    """G, without its scale."""
    jacobian: Callable[[jax.Array, jax.Array, Mapping[str, jax.Array]], Evaluation]
    """The derivative of G by the unknowns, stored as `layout` says. The values are those of
    the observeds that a `picard` method freezes, and are empty for another method."""
    observeds: Callable[[jax.Array, jax.Array], FrozenSamples] | None
    """The observeds that the solve reads, if there are any."""
    layout: BlockLayout | None
    solver: LinearSolver | GMRES | None
    """`None` for a method that solves no linear system."""
    linear_blocks: Blocks
    """The blocks of the linear systems."""
    block_solve: bool
    """Whether `solver` factors each cell's block on its own."""
    independent: bool
    """Whether the residual in each of `linear_blocks` reads only the unknowns of the block."""
    bounded: bool
    """Whether any unknown has a bound."""

    def evaluate(self, z: jax.Array, p: jax.Array) -> tuple[FrozenSamples, SolveWork]:
        """Return the observeds together with G, from one document where it gives both."""
        assert self.observeds is not None
        samples = self.observeds(z, p)
        work = more_work(no_work(), observeds=1)
        if samples.residual is not None:
            return samples, work
        made = self.residual(z, p)
        fault = first_failed(samples.fault, made.fault)
        return FrozenSamples(samples.values, made.value, fault), more_work(work, residuals=1)


@dataclass(frozen=True, eq=False)
class PerUnknown:
    """Where an observed holds the value that belongs to each unknown.

    The parts follow the order of the unknowns. Each has the name of its observed, or `None`
    where there is none, and the element for each of its unknowns.
    """

    parts: tuple[tuple[str | None, np.ndarray], ...]

    def read(self, values: Mapping[str, jax.Array], otherwise: jax.Array) -> jax.Array:
        """Return the value of each unknown, that of `otherwise` where it has no observed."""
        found, first = [], 0
        for name, elements in self.parts:
            own = slice(first, first + elements.size)
            found.append(otherwise[own] if name is None else values[name][elements])
            first += elements.size
        return jnp.concatenate(found)


def add_work(one: SolveWork, other: SolveWork) -> SolveWork:
    """Return the sum of two counts."""
    return jax.tree.map(jnp.add, one, other)


def same_bits(a: jax.Array, b: jax.Array) -> jax.Array:
    """Return whether two vectors are equal in every element, a zero only to one of its sign."""
    equal = (a == b) & (jnp.signbit(a) == jnp.signbit(b))
    return jnp.all(equal | (jnp.isnan(a) & jnp.isnan(b)))


class KeptRows(NamedTuple):
    """The last Jacobian that each block of a solve formed, without the scale of its rows."""

    jacobian: jax.Array
    has: jax.Array
    """bool[blocks]: those that have formed one. The rows of another mean nothing."""


class Start(NamedTuple):
    """Where an attempt begins, and what it takes as given."""

    z: jax.Array
    """The starting iterate, inside the bounds."""
    g: jax.Array
    """G at `z`."""
    values: Mapping[str, jax.Array]
    """The observeds at `z`, for a method that reads them there. Otherwise it is empty."""
    fault: DocumentFault
    p: jax.Array
    box: Box
    scale: jax.Array
    """The positive scale of each residual."""
    underrelax: jax.Array
    """The factor of every step."""
    frozen_factors: Mapping[str, jax.Array]
    """The factor of `underrelax_frozen` for each observed it names in any attempt, which is 1
    in the others."""
    kept: KeptRows | None = None
    """What a method that keeps its Jacobian starts with, if there is anything."""


class Attempt(NamedTuple):
    """Where an attempt ended. Unless it converged, `z` and `g` mean nothing."""

    z: jax.Array
    g: jax.Array
    """G at `z`. A `relax` method leaves it out, with zeros."""
    converged: jax.Array
    iterations: jax.Array
    """int32."""
    report: tuple[jax.Array, ...]
    """The observeds that a `relax` method reports, from where its last passes began."""
    work: SolveWork
    fault: DocumentFault
    formed: KeptRows | tuple[()] = ()
    """The Jacobian that a method which keeps one ended with, and the blocks that formed theirs
    in this attempt. Empty for another method."""


class ActiveSet(NamedTuple):
    """Which unknowns ended at a bound, and whether their residuals are zero there."""

    lower: jax.Array
    upper: jax.Array
    degenerate: jax.Array


def active_set(z: jax.Array, g: jax.Array, box: Box, tolerance: float) -> ActiveSet:
    """Return the unknowns of a converged iterate that are at a bound (spec/run-config.md
    §4.10). The lower bound wins where both hold."""
    small = jnp.abs(g) <= tolerance
    lower = jnp.isfinite(box.lower) & (
        (z + g <= box.lower) | ((z - box.lower <= tolerance) & small)
    )
    upper = (
        ~lower
        & jnp.isfinite(box.upper)
        & ((z + g >= box.upper) | ((box.upper - z <= tolerance) & small))
    )
    return ActiveSet(lower, upper, (lower | upper) & small)


def exactly_at_bounds(z: jax.Array, box: Box) -> ActiveSet:
    """Return the unknowns that are equal to a bound, none of them degenerate."""
    lower = jnp.isfinite(box.lower) & (z <= box.lower)
    upper = ~lower & jnp.isfinite(box.upper) & (z >= box.upper)
    return ActiveSet(lower, upper, jnp.zeros_like(lower))
