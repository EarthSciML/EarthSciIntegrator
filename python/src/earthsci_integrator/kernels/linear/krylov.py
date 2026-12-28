"""Restarted GMRES with right preconditioning (spec/methods.md §15.3)."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple, Protocol

import jax
import jax.numpy as jnp
from jax import lax

from ...operators.interface import SparseBlockLayout
from ...schedule import LinsolveSpec
from .incomplete import IncompleteLU
from .rows import BlockLayout, ordered_product

type _Map = Callable[[jax.Array], jax.Array]
type _Three = tuple[jax.Array, jax.Array, jax.Array]
type _Four = tuple[jax.Array, jax.Array, jax.Array, jax.Array]

DEFAULT_TOLERANCE = 1e-12
"""The relative residual at which GMRES stops, where `rtol` does not say."""


class KrylovSolution(NamedTuple):
    """Where the iteration ended."""

    x: jax.Array
    iterations: jax.Array
    """int32: over all cycles."""


class _Cycle(NamedTuple):
    """What a cycle carries from one iteration to the next."""

    basis: jax.Array
    """[iteration, unknown]: the orthonormal vectors of the Krylov space."""
    columns: jax.Array
    """[iteration, row]: the columns of the triangular factor of the Hessenberg matrix."""
    cosines: jax.Array
    sines: jax.Array
    rotated: jax.Array
    """The right-hand side of the least-squares problem after the rotations."""
    rest: jax.Array
    """Its last element, whose magnitude is the norm of the residual."""
    length: jax.Array
    ended: jax.Array


class _State(NamedTuple):
    x: jax.Array
    cycle: _Cycle
    iterations: jax.Array
    ended: jax.Array


def gmres(
    apply: _Map,
    precondition: _Map,
    b: jax.Array,
    *,
    tolerance: jax.Array,
    restart: int | None = None,
    maxiter: int | None = None,
) -> KrylovSolution:
    """Solve A x = b from x = 0 until the 2-norm of the residual is at most `tolerance`.

    `apply` multiplies by A and `precondition` by the inverse of the preconditioner P. The
    iteration is on A P⁻¹ y = b with x = P⁻¹ y, so its residual is that of x. A cycle has at
    most `restart` iterations, and all together at most `maxiter`. Both are the number of
    unknowns by default. An iteration that ends otherwise returns the last x. A number that is
    not finite makes x so too.

    The memory is that of `restart` vectors, or of `maxiter` if that is less.
    """
    size = b.size
    maxiter = maxiter or max(size, 1)
    length = min(restart or max(size, 1), maxiter)

    def iterate(cycle: _Cycle) -> _Cycle:
        j = cycle.length
        w = apply(precondition(cycle.basis[j]))

        def orthogonalize(state: _Four) -> _Four:
            """Take one vector of the basis out of `w`, and rotate the element of the new
            column that this gives with the one before it."""
            i, w, column, last = state
            h = _dot(w, cycle.basis[i])
            w = w - h * cycle.basis[i]
            before = jnp.where(i > 0, i - 1, length)  # past the end for the first element
            cosine = jnp.where(i > 0, cycle.cosines[i - 1], 1.0)
            sine = jnp.where(i > 0, cycle.sines[i - 1], 0.0)
            column = column.at[before].set(cosine * last + sine * h, mode="drop")
            return i + 1, w, column, cosine * h - sine * last

        start = jnp.int32(0), w, jnp.zeros_like(cycle.rotated), jnp.zeros((), b.dtype)
        _, w, column, last = lax.while_loop(lambda state: state[0] <= j, orthogonalize, start)
        beyond = two_norm(w)
        radius = jnp.sqrt(last * last + beyond * beyond)
        cosine = jnp.where(radius == 0, 1.0, last / _nonzero(radius))
        sine = jnp.where(radius == 0, 0.0, beyond / _nonzero(radius))
        rest = -sine * cycle.rest
        return _Cycle(
            basis=cycle.basis.at[j + 1].set(w / _nonzero(beyond), mode="drop"),
            columns=cycle.columns.at[j].set(column.at[j].set(radius)),
            cosines=cycle.cosines.at[j].set(cosine),
            sines=cycle.sines.at[j].set(sine),
            rotated=cycle.rotated.at[j].set(cosine * cycle.rest),
            rest=rest,
            length=j + 1,
            # Without a new vector, the solution in the space is exact unless A is singular.
            ended=~(jnp.abs(rest) > tolerance) | (beyond == 0) | ~jnp.isfinite(rest),
        )

    def run_cycle(state: _State) -> _State:
        r = lax.cond(state.iterations == 0, lambda x: b, lambda x: b - apply(x), state.x)
        size_of_r = two_norm(r)
        limit = jnp.minimum(length, maxiter - state.iterations)
        cycle = lax.while_loop(
            lambda cycle: ~cycle.ended & (cycle.length < limit),
            iterate,
            state.cycle._replace(
                basis=state.cycle.basis.at[0].set(r / _nonzero(size_of_r)),
                rest=size_of_r,
                length=jnp.int32(0),
                ended=~(size_of_r > tolerance) | ~jnp.isfinite(size_of_r),
            ),
        )
        weights = _combination(cycle)
        correction = lax.fori_loop(
            0, cycle.length, lambda i, x: x + weights[i] * cycle.basis[i], jnp.zeros_like(b)
        )
        x = state.x + precondition(correction)
        return _State(
            x=jnp.where(jnp.isfinite(size_of_r), x, jnp.nan),
            cycle=cycle,
            iterations=state.iterations + cycle.length,
            ended=cycle.ended,
        )

    zeros = jnp.zeros(length, b.dtype)
    end = lax.while_loop(
        lambda state: ~state.ended & (state.iterations < maxiter),
        run_cycle,
        _State(
            x=jnp.zeros_like(b),
            cycle=_Cycle(
                basis=jnp.zeros((length, size), b.dtype),
                columns=jnp.zeros((length, length), b.dtype),
                cosines=zeros,
                sines=zeros,
                rotated=zeros,
                rest=jnp.zeros((), b.dtype),
                length=jnp.int32(0),
                ended=jnp.bool_(False),
            ),
            iterations=jnp.int32(0),
            ended=jnp.bool_(False),
        ),
    )
    return KrylovSolution(end.x, end.iterations)


def _combination(cycle: _Cycle) -> jax.Array:
    """Return the factor of each vector of the basis in the solution of the least-squares
    problem. It is zero for those that the cycle did not reach."""

    def eliminate(state: _Three) -> _Three:
        i, right, found = state
        column = cycle.columns[i]
        y = jnp.where(column[i] == 0, 0.0, right[i] / _nonzero(column[i]))
        return i - 1, right - y * column, found.at[i].set(y)

    start = cycle.length - 1, cycle.rotated, jnp.zeros_like(cycle.rotated)
    return lax.while_loop(lambda state: state[0] >= 0, eliminate, start)[2]


def _dot(x: jax.Array, y: jax.Array) -> jax.Array:
    return lax.scan(lambda total, term: (total + term, None), jnp.zeros((), x.dtype), x * y)[0]


def two_norm(x: jax.Array) -> jax.Array:
    """Euclidean norm with a left-to-right sum (§15.3)."""
    return jnp.sqrt(_dot(x, x))


def _nonzero(x: jax.Array) -> jax.Array:
    return jnp.where(x == 0, 1.0, x)


# Preconditioners. An LU solver is one too.


class Preconditioner(Protocol):
    """An approximation P of a matrix, whose systems are easy to solve."""

    def factor(self, matrix: jax.Array) -> tuple[Any, jax.Array]:
        """Factor P, and say whether the factors can be used."""

    def solve(self, factors: Any, b: jax.Array) -> jax.Array:
        """Return the solution x of P x = b."""


@dataclass(frozen=True)
class Unpreconditioned:
    """`none`: P is the identity."""

    def factor(self, matrix: jax.Array) -> tuple[Any, jax.Array]:
        return (), jnp.bool_(True)

    def solve(self, factors: Any, b: jax.Array) -> jax.Array:
        return b


@dataclass(frozen=True)
class DiagonalPreconditioner:
    """P is the diagonal of a dense matrix, with 1 in place of each zero."""

    def factor(self, matrix: jax.Array) -> tuple[jax.Array, jax.Array]:
        return _nonzero(jnp.diagonal(matrix)), jnp.bool_(True)

    def solve(self, factors: jax.Array, b: jax.Array) -> jax.Array:
        return b / factors


# The solver


class KrylovFactors(NamedTuple):
    """A matrix with the factors of its preconditioner."""

    matrix: jax.Array
    preconditioner: Any


@dataclass(frozen=True, eq=False)
class GMRES:
    """`gmres`: the matrix stays as `layout` stores it, and only the preconditioner is factored."""

    layout: BlockLayout
    preconditioner: Preconditioner
    restart: int | None = None
    maxiter: int | None = None
    rtol: float = DEFAULT_TOLERANCE

    @classmethod
    def of(cls, spec: LinsolveSpec, layout: SparseBlockLayout) -> "GMRES":
        """Return the solver with the options of a `linsolve`, for one matrix over all the
        unknowns that `layout` stores by its entries."""
        return cls(
            layout,
            Unpreconditioned() if spec.precond == "none" else IncompleteLU(layout),
            restart=spec.restart,
            maxiter=spec.maxiter,
            rtol=DEFAULT_TOLERANCE if spec.rtol is None else spec.rtol,
        )

    @property
    def factors_blocks(self) -> bool:
        """Whether the preconditioner is an LU factorization of the blocks of the matrix."""
        kinds = Unpreconditioned, DiagonalPreconditioner, IncompleteLU
        return not isinstance(self.preconditioner, kinds)

    def factor(self, matrix: jax.Array) -> tuple[KrylovFactors, jax.Array]:
        """Factor the preconditioner, and say whether it can be used."""
        factors, usable = self.preconditioner.factor(matrix)
        return KrylovFactors(matrix, factors), usable

    def solve(self, factors: KrylovFactors, b: jax.Array, tolerance: jax.Array) -> KrylovSolution:
        """Return the last iterate for A x = b, whether or not the norm of its residual came
        down to `tolerance`."""
        return gmres(
            lambda x: ordered_product(self.layout, factors.matrix, x),
            lambda x: self.preconditioner.solve(factors.preconditioner, x),
            b,
            tolerance=tolerance,
            restart=self.restart,
            # For inexact Newton with block LU, P = A (§15.3).
            maxiter=1 if self.factors_blocks else self.maxiter,
        )
