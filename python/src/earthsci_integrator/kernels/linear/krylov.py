"""Restarted GMRES with right preconditioning (spec/methods.md §15.3), and as the linear solver of
a leaf (§4.5).

The sums over the unknowns, which are the dot products, the norms and the rows of a product with
the matrix, are balanced trees of adjacent pairs (`numerics.total`), the fixed order that
spec/device.md §6.1 leaves to the runtime. It takes the place of the left-to-right sums of §15.3.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, NamedTuple, Protocol

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ...numerics import total
from ...operators.interface import SparseBlockLayout
from ...schedule import LinsolveSpec
from .incomplete import IncompleteLU
from .rows import BlockLayout, product, product_transposed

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
    """Whether the residual met the tolerance, by the rule that `gmres` was given."""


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
    """Its last element, whose magnitude is the norm of the residual but for rounding."""
    length: jax.Array
    ended: jax.Array
    singular: jax.Array
    """Whether the last column has a zero on the diagonal. The matrix then is singular, whatever
    `rest` says."""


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
    by_residual: bool = False,
) -> KrylovSolution:
    """Solve A x = b from x = 0 until the 2-norm of the residual is at most `tolerance`.

    A cycle ends when its own estimate of that norm is. This ends the solve too, unless
    `by_residual` leaves the decision to b - A x alone (spec/methods.md §4.5). That is formed
    after every cycle, and while its norm is larger another cycle starts from it.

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
            singular=radius == 0,
        )

    def check(x: jax.Array, cycle: _Cycle, iterations: jax.Array, r: jax.Array) -> _State:
        """Start another cycle only if the true residual still needs work."""
        norm = two_norm(r)
        return _State(
            x=jnp.where(jnp.isfinite(norm), x, jnp.nan),
            cycle=cycle._replace(
                basis=cycle.basis.at[0].set(r / _nonzero(norm)),
                rest=norm,
                length=jnp.int32(0),
                ended=jnp.bool_(False),
                singular=jnp.bool_(False),
            ),
            iterations=iterations,
            converged=norm <= tolerance,
            ended=~(norm > tolerance) | ~jnp.isfinite(norm) | (iterations >= maxiter),
        )

    def run_cycle(state: _State) -> _State:
        limit = jnp.minimum(length, maxiter - state.iterations)
        cycle = lax.while_loop(
            lambda cycle: ~cycle.ended & (cycle.length < limit),
            iterate,
            state.cycle,
        )
        weights = _combination(cycle)
        correction = lax.fori_loop(
            0, cycle.length, lambda i, x: x + weights[i] * cycle.basis[i], jnp.zeros_like(b)
        )
        x = state.x + precondition(correction)
        iterations = state.iterations + cycle.length
        converged = (jnp.abs(cycle.rest) <= tolerance) & ~cycle.singular
        done = cycle.singular if by_residual else cycle.ended | (iterations >= maxiter)
        return lax.cond(
            done,
            lambda: _State(x, cycle, iterations, converged, done),
            lambda: check(x, cycle, iterations, b - apply(x)),
        )

    zeros = jnp.zeros(length, b.dtype)
    empty = _Cycle(
        basis=jnp.zeros((length, size), b.dtype),
        columns=jnp.zeros((length, length), b.dtype),
        cosines=zeros,
        sines=zeros,
        rotated=zeros,
        rest=jnp.zeros((), b.dtype),
        length=jnp.int32(0),
        ended=jnp.bool_(False),
        singular=jnp.bool_(False),
    )
    end = lax.while_loop(
        lambda state: ~state.ended,
        run_cycle,
        check(jnp.zeros_like(b), empty, jnp.int32(0), b),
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


def _dot(x: jax.Array, y: jax.Array) -> jax.Array:
    return total(x * y)


def two_norm(x: jax.Array) -> jax.Array:
    """Return the Euclidean norm, whose squares `total` adds up."""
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

    def solve_transposed(self, factors: Any, b: jax.Array) -> jax.Array:
        """Return the solution x of Pᵀ x = b."""


@dataclass(frozen=True)
class Unpreconditioned:
    """`none`: P is the identity."""

    def factor(self, matrix: jax.Array) -> tuple[Any, jax.Array]:
        return (), jnp.bool_(True)

    def solve(self, factors: Any, b: jax.Array) -> jax.Array:
        return b

    solve_transposed = solve


@dataclass(frozen=True)
class DiagonalPreconditioner:
    """P is the diagonal of a dense matrix, with 1 in place of each zero."""

    def factor(self, matrix: jax.Array) -> tuple[jax.Array, jax.Array]:
        return _nonzero(jnp.diagonal(matrix)), jnp.bool_(True)

    def solve(self, factors: jax.Array, b: jax.Array) -> jax.Array:
        return b / factors

    solve_transposed = solve


# The solvers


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
    by_residual: bool = False
    """As in `gmres`."""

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

    def solve(
        self,
        factors: KrylovFactors,
        b: jax.Array,
        tolerance: jax.Array,
        *,
        transposed: bool = False,
    ) -> KrylovSolution:
        """Return the last iterate for A x = b, or with `transposed` for Aᵀ x = b, whether or not
        the norm of its residual came down to `tolerance`.

        The transposed system has the transposed preconditioner, also applied on the right.
        """
        multiply = product_transposed if transposed else product
        own = self.preconditioner
        precondition = own.solve_transposed if transposed else own.solve
        return gmres(
            lambda x: multiply(self.layout, factors.matrix, x),
            lambda x: precondition(factors.preconditioner, x),
            b,
            tolerance=tolerance,
            restart=self.restart,
            # For inexact Newton with block LU, P = A (§15.3).
            maxiter=1 if self.factors_blocks else self.maxiter,
            by_residual=self.by_residual,
        )


LEAF_RESTART = 30
"""The iterations of a cycle on a leaf, where `restart` does not say."""

LEAF_ITERATIONS = 300
"""The iterations of a solve on a leaf over all its cycles, where `maxiter` does not say."""


class _Attempt(NamedTuple):
    """A matrix with one preconditioner."""

    factors: KrylovFactors
    usable: jax.Array
    """bool[cells]: whether the preconditioner could be factored."""


@dataclass(frozen=True, eq=False)
class LeafGMRES:
    """`gmres` of a leaf: a solver like the direct ones, whose solution is NaN where it was not
    found (spec/methods.md §4.5).

    Each cell of `layout` is a system of its own, with its own iterations and its own fallback.
    """

    layout: SparseBlockLayout
    solvers: tuple[GMRES, ...]
    """For one cell each. The second, if there is one, starts from zero in the cells in which the
    first does not converge or cannot be used."""

    @classmethod
    def of(cls, spec: LinsolveSpec, layout: SparseBlockLayout) -> "LeafGMRES":
        """Return the solver with the options of a leaf's `linsolve`."""
        cell = SparseBlockLayout(np.arange(layout.block_size), 1, layout.rows, layout.columns)
        first = replace(
            spec,
            restart=LEAF_RESTART if spec.restart is None else spec.restart,
            maxiter=LEAF_ITERATIONS if spec.maxiter is None else spec.maxiter,
        )
        specs = [first]
        if spec.fallback is not None:
            specs.append(replace(first, precond=spec.fallback))
        solvers = (replace(GMRES.of(own, cell), by_residual=True) for own in specs)
        return cls(layout, tuple(solvers))

    def at_most(self, limit: float) -> "LeafGMRES":
        """Return the same with a relative tolerance of `limit`, unless its own is smaller."""
        solvers = tuple(replace(own, rtol=min(own.rtol, limit)) for own in self.solvers)
        return replace(self, solvers=solvers)

    def factor(self, matrix: jax.Array) -> tuple[_Attempt, jax.Array]:
        """Factor the primary preconditioner and report whether either attempt is usable."""
        cells = matrix.T[:, :, None]
        primary = _Attempt(*self._each(self.solvers[0].factor)(cells))
        # Only the identity can rescue an unusable ILU, and it is always usable.
        if len(self.solvers) == 2 and isinstance(self.solvers[1].preconditioner, Unpreconditioned):
            return primary, jnp.ones_like(primary.usable)
        return primary, primary.usable

    def solve(self, factors: _Attempt, b: jax.Array) -> jax.Array:
        """Return the solution x of A x = b, or NaN in the cells that miss the tolerance."""
        return self.attempt(factors, b).x

    def solve_transposed(self, factors: _Attempt, b: jax.Array) -> jax.Array:
        """Return the solution x of Aᵀ x = b, or NaN in the cells that miss the tolerance."""
        return self.attempt(factors, b, transposed=True).x

    def attempt(
        self, factors: _Attempt, b: jax.Array, *, transposed: bool = False
    ) -> KrylovSolution:
        """Return the same as `solve` or `solve_transposed`, with the iterations in each cell,
        those of the fallback included, and whether it converged."""
        by_cell = b.reshape(self.layout.block_size, self.layout.cells).T

        def run(own: GMRES, attempt: _Attempt, needed: jax.Array) -> KrylovSolution:
            def cell(
                factors: KrylovFactors, usable: jax.Array, needed: jax.Array, b: jax.Array
            ) -> KrylovSolution:
                # A zero right-hand side takes no iteration.
                right = jnp.where(usable & needed, b, 0.0)
                found = own.solve(factors, right, own.rtol * two_norm(right), transposed=transposed)
                return found._replace(converged=found.converged & usable)

            return self._each(cell)(*attempt, needed, by_cell)

        first = self.solvers[0]
        found = run(first, factors, jnp.ones(self.layout.cells, bool))
        if len(self.solvers) == 2:
            fallback = self.solvers[1]
            missed = ~found.converged

            def retry() -> KrylovSolution:
                attempt = factors
                if type(first.preconditioner) is not type(fallback.preconditioner):
                    attempt = _Attempt(*self._each(fallback.factor)(factors.factors.matrix))
                return run(fallback, attempt, missed)

            again = lax.cond(jnp.any(missed), retry, lambda: found)
            found = KrylovSolution(
                x=jnp.where(missed[:, None], again.x, found.x),
                iterations=found.iterations + jnp.where(missed, again.iterations, 0),
                converged=found.converged | again.converged,
            )
        x = jnp.where(found.converged[:, None], found.x, jnp.nan)
        return found._replace(x=x.T.reshape(b.shape))

    def _each[**P, T](self, function: Callable[P, T]) -> Callable[P, T]:
        """Return a function that applies `function` to each cell of its arguments' first axis.

        One cell alone is not a batch: a conditional in a batch computes both of its sides.
        """
        if self.layout.cells > 1:
            return jax.vmap(function)

        def alone(*args: P.args, **options: P.kwargs) -> T:
            made = function(*jax.tree.map(lambda x: x[0], args), **options)
            return jax.tree.map(lambda x: x[None], made)

        return alone
