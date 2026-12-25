"""Restarted GMRES with right preconditioning (spec/methods.md §15.3)."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from .incomplete import IncompleteLU
from .rows import BlockLayout, product, product_transposed

if TYPE_CHECKING:
    from . import LinearSolver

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
    converged: jax.Array
    """Whether the residual met the tolerance."""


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
    converged: jax.Array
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
            h = jnp.dot(w, cycle.basis[i])
            w = w - h * cycle.basis[i]
            before = jnp.where(i > 0, i - 1, length)  # past the end for the first element
            cosine = jnp.where(i > 0, cycle.cosines[i - 1], 1.0)
            sine = jnp.where(i > 0, cycle.sines[i - 1], 0.0)
            column = column.at[before].set(cosine * last + sine * h, mode="drop")
            return i + 1, w, column, cosine * h - sine * last

        start = jnp.int32(0), w, jnp.zeros_like(cycle.rotated), jnp.zeros((), b.dtype)
        _, w, column, last = lax.while_loop(lambda state: state[0] <= j, orthogonalize, start)
        beyond = _norm(w)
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
        size_of_r = _norm(r)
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
        x = state.x + precondition(_combination(cycle) @ cycle.basis)
        return _State(
            x=jnp.where(jnp.isfinite(size_of_r), x, jnp.nan),
            cycle=cycle,
            iterations=state.iterations + cycle.length,
            converged=jnp.abs(cycle.rest) <= tolerance,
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
            converged=jnp.bool_(False),
            ended=jnp.bool_(False),
        ),
    )
    return KrylovSolution(end.x, end.iterations, end.converged)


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


def _norm(x: jax.Array) -> jax.Array:
    return jnp.sqrt(jnp.dot(x, x))


def _nonzero(x: jax.Array) -> jax.Array:
    return jnp.where(x == 0, 1.0, x)


# Preconditioners. An LU solver is one too.


@dataclass(frozen=True)
class Unpreconditioned:
    """`none`: P is the identity."""

    def factor(self, matrix: jax.Array) -> tuple[Any, jax.Array]:
        return (), jnp.bool_(True)

    def solve(self, factors: Any, b: jax.Array) -> jax.Array:
        return b

    def solve_transposed(self, factors: Any, b: jax.Array) -> jax.Array:
        return b


@dataclass(frozen=True)
class DiagonalPreconditioner:
    """P is the diagonal of a dense matrix, with 1 in place of each zero."""

    def factor(self, matrix: jax.Array) -> tuple[jax.Array, jax.Array]:
        return _nonzero(jnp.diagonal(matrix)), jnp.bool_(True)

    def solve(self, factors: jax.Array, b: jax.Array) -> jax.Array:
        return b / factors

    def solve_transposed(self, factors: jax.Array, b: jax.Array) -> jax.Array:
        return b / factors


# The solver


class KrylovFactors(NamedTuple):
    """A matrix with its preconditioner, and the one to use if the first fails."""

    matrix: jax.Array
    first: Any
    first_usable: jax.Array
    fallback: Any
    """`()` where there is none."""
    fallback_usable: jax.Array


@dataclass(frozen=True, eq=False)
class GMRES:
    """`gmres`: the matrix stays as `layout` stores it, and only the preconditioner is factored."""

    layout: BlockLayout
    preconditioner: "LinearSolver"
    fallback: "LinearSolver | None" = None
    """Tried from the start when the iteration with the first does not converge."""
    restart: int | None = None
    maxiter: int | None = None
    rtol: float = DEFAULT_TOLERANCE

    @property
    def factors_blocks(self) -> bool:
        """Whether the preconditioner is an LU factorization of the blocks of the matrix."""
        kinds = Unpreconditioned, DiagonalPreconditioner, IncompleteLU
        return not isinstance(self.preconditioner, kinds)

    def factor(self, matrix: jax.Array) -> tuple[KrylovFactors, jax.Array]:
        """Factor the preconditioners, and say whether one of them can be used."""
        first, usable = self.preconditioner.factor(matrix)
        if self.fallback is None:
            return KrylovFactors(matrix, first, jnp.all(usable), (), jnp.bool_(False)), usable
        fallback, also = self.fallback.factor(matrix)
        made = KrylovFactors(matrix, first, jnp.all(usable), fallback, jnp.all(also))
        return made, made.first_usable | made.fallback_usable

    def approximate(
        self, factors: KrylovFactors, b: jax.Array, tolerance: jax.Array
    ) -> KrylovSolution:
        """Return the last iterate with the first preconditioner, converged or not.

        `tolerance` bounds the norm of the residual.
        """
        return self._iterate(factors, b, tolerance, transposed=False, fallback=False)

    def solve(self, factors: KrylovFactors, b: jax.Array) -> jax.Array:
        """Return the solution x of A x = b, or NaN if the iteration does not converge.

        Its derivative is that of the exact solution, for the checks of an adjoint.
        """
        return lax.custom_linear_solve(
            lambda x: self._multiply(factors, x),
            b,
            lambda _, b: self._solve(factors, b, transposed=False),
        )

    def solve_transposed(self, factors: KrylovFactors, b: jax.Array) -> jax.Array:
        """Return the solution x of Aᵀ x = b, or NaN if the iteration does not converge.

        It is an iteration of its own, with the transposed preconditioner.
        """
        return self._solve(factors, b, transposed=True)

    def _solve(self, factors: KrylovFactors, b: jax.Array, *, transposed: bool) -> jax.Array:
        tolerance = self.rtol * _norm(b)

        def attempt(usable: jax.Array, *, fallback: bool) -> KrylovSolution:
            return lax.cond(
                usable,
                lambda: self._iterate(
                    factors, b, tolerance, transposed=transposed, fallback=fallback
                ),
                lambda: KrylovSolution(jnp.zeros_like(b), jnp.int32(0), jnp.bool_(False)),
            )

        found = attempt(factors.first_usable, fallback=False)
        if self.fallback is not None:
            found = lax.cond(
                found.converged,
                lambda: found,
                lambda: attempt(factors.fallback_usable, fallback=True),
            )
        return jnp.where(found.converged, found.x, jnp.nan)

    def _multiply(
        self, factors: KrylovFactors, x: jax.Array, *, transposed: bool = False
    ) -> jax.Array:
        multiply = product_transposed if transposed else product
        return multiply(self.layout, factors.matrix, x)

    def _iterate(
        self,
        factors: KrylovFactors,
        b: jax.Array,
        tolerance: jax.Array,
        *,
        transposed: bool,
        fallback: bool,
    ) -> KrylovSolution:
        solver = self.fallback if fallback else self.preconditioner
        assert solver is not None
        own = factors.fallback if fallback else factors.first
        solve = solver.solve_transposed if transposed else solver.solve
        return gmres(
            lambda x: self._multiply(factors, x, transposed=transposed),
            lambda x: solve(own, x),
            b,
            tolerance=tolerance,
            restart=self.restart,
            maxiter=self.maxiter,
        )
