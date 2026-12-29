"""The checks of a gradient that need no other implementation (spec/adjoint.md §7).

Automatic differentiation is used here only, to check the hand-written adjoint. No gradient is
computed with it.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..adjoint import Gradient, prepare
from ..adjoint.equations import Cotangents
from ..adjoint.objective import adjoint_of, differentiated, functional_value
from ..host.replay import Spans, clock_of_run
from ..host.results import ForwardRun
from ..kernels.explicit import RightHandSide
from ..kernels.linear import (
    BlockLU,
    DecoupledSolver,
    LeafGMRES,
    LinearSolver,
    Refined,
    Reordered,
    SinglePrecisionBlockLU,
)
from ..kernels.linear.krylov import LEAF_ITERATIONS, LEAF_RESTART
from ..kernels.linear.rows import BlockLayout, product
from ..kernels.linearized import Linearized
from ..kernels.newton import Stage
from ..operators.interface import DecoupledLayout
from ..problem import RunSpec
from ..program.carry import Carry, SegmentInputs

_NEWTON_STEPS = 4
"""Enough to go from any error that a leaf's tolerances leave to rounding."""


@dataclass(frozen=True, kw_only=True)
class Mismatch:
    """The relative mismatch of the dot-product identity."""

    macro_step: float
    """The largest over the macro steps, each with random cotangents and directions. A step of a
    leaf that is the whole schedule is one macro step here."""
    whole_run: float
    macro_steps: int


def dot_product_mismatch(spec: RunSpec, gradient: Gradient) -> Mismatch:
    """Compare a gradient, and the adjoint of each macro step, with tangents of the replay.

    The replay program is differentiated in forward mode at the recorded steps, clips and
    decisions, an implicit stage as the exact solution of its equation, and a linear system that is
    solved by iteration or with factors in single precision as if it were solved exactly. Both sides
    of the identity are scaled as spec/adjoint.md §7.1 says.
    """
    forward = gradient.run
    options = spec.options
    single = replace(
        options,
        capacities=replace(options.capacities, macro_steps=1),
        correct_stages=_with_exact_tangent,
        correct_solves=_with_exact_tangent_of_solve,
    )
    spec, sweep, wants_state, parameters = prepare(replace(spec, options=single))
    problem, random = spec.problem, np.random.default_rng(7)
    p = forward.checkpoints[0].p

    def of_parameters() -> np.ndarray:
        return np.where(parameters, random.normal(size=p.size) * _sizes(p), 0.0)

    @jax.jit
    def tangent(
        carry: Carry, inputs: SegmentInputs, u: jax.Array, du: jax.Array, dp: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Return the state after a macro step, its change and the change of the integral."""

        def end(u: jax.Array, p: jax.Array) -> tuple[jax.Array, jax.Array]:
            after = sweep.replay(carry._replace(u=u, p=p), inputs)
            return after.u, jnp.sum(after.integrals)

        (after, _), (change, of_integral) = jax.jvp(end, (u, carry.p), (du, dp))
        return after, change, of_integral

    sweep.begin(clock_of_run(spec, forward.tape), forward.checkpoints)
    worst = 0.0
    inputs: dict[int, SegmentInputs] = {}
    for replayed in sweep.backwards():
        start = replayed.start.u
        inputs[replayed.span.first] = jax.device_get(replayed.inputs)
        du, dp = random.normal(size=start.size) * _sizes(start), of_parameters()
        _, change, of_integral = jax.device_get(
            tangent(replayed.carry, replayed.inputs, start, du, dp)
        )
        w = random.normal(size=start.size) / _sizes(change)
        before = sweep.on_host(sweep.take_back(sweep.cotangents(w), replayed, with_outputs=False))
        carry = replayed.carry
        worst = max(worst, _mismatch([*(w * change), of_integral], _products(before, du, dp)))

    du, dp = np.zeros(problem.u0.size), of_parameters()
    if wants_state:
        first = forward.checkpoints[0].u
        du = random.normal(size=first.size) * _sizes(first)
    right = _products(gradient, du, dp)
    u, change, total = jnp.asarray(forward.checkpoints[0].u), jnp.asarray(du), 0.0
    for span in sweep.spans:
        u, change, of_integral = tangent(carry, inputs[span.first], u, change, jnp.asarray(dp))
        total += float(of_integral)
        if (count := sweep.outputs(span)[0]) and sweep.output_gradient is not None:
            total += count * float(sweep.output_gradient @ np.asarray(change))
    return Mismatch(
        macro_step=worst, whole_run=_mismatch([total], right), macro_steps=len(sweep.spans)
    )


def _correction(
    f: RightHandSide, linear: Linearized, stage: Stage, z: jax.Array, *, tangent: bool
) -> jax.Array:
    """Take a Newton step with the leaf's solver for sigma I - J at the stage state."""
    at = stage.known + stage.gamma * z
    residual = stage.of_differential(z) - stage.h * f(at, stage.t).value
    jacobian = linear.jac(at, stage.t).value
    if tangent:
        # Keep the primal unchanged and differentiate only the residual.
        residual = residual - lax.stop_gradient(residual)
        jacobian = lax.stop_gradient(jacobian)
    factors, _ = linear.factor(jacobian, stage.sigma)
    return z - linear.solve(factors, stage.sigma * residual)


def _with_exact_tangent(
    f: RightHandSide, linear: Linearized, stage: Stage, z: jax.Array
) -> jax.Array:
    """Differentiate the stage equation at z, ignoring the iteration that led to z."""
    return _correction(f, linear, stage, lax.stop_gradient(z), tangent=True)


def _accurate(solver: LinearSolver) -> LinearSolver:
    """Keep the storage, but solve corrections independently of the leaf's accuracy."""
    if isinstance(solver, LeafGMRES):
        # A loose solve may also have a short restart or a small iteration budget.
        tight = replace(
            solver,
            solvers=tuple(
                replace(
                    own,
                    rtol=1e-9,
                    restart=max(LEAF_RESTART, own.restart or 0),
                    maxiter=max(LEAF_ITERATIONS, own.maxiter or 0),
                )
                for own in solver.solvers
            ),
        )
        # One residual correction squares the relative error without asking GMRES
        # to meet a true residual below the rounding error of the product.
        return Refined(tight, solver.layout, sweeps=1)
    if isinstance(solver, (DecoupledSolver, Reordered)):
        return replace(solver, solver=_accurate(solver.solver))
    if isinstance(solver, (SinglePrecisionBlockLU, Refined)):
        return BlockLU()
    return solver


def _with_exact_tangent_of_solve(
    layout: BlockLayout | DecoupledLayout,
    solver: LinearSolver,
    matrix: jax.Array,
    b: jax.Array,
    x: jax.Array,
) -> jax.Array:
    """Keep x and solve A dx = db - dA x without differentiating the iteration."""

    @jax.custom_jvp
    def solution(matrix: jax.Array, b: jax.Array, x: jax.Array) -> jax.Array:
        return x

    @solution.defjvp
    def tangent(
        primals: tuple[jax.Array, ...], tangents: tuple[jax.Array, ...]
    ) -> tuple[jax.Array, jax.Array]:
        matrix, _, x = primals
        change, db, _ = tangents
        accurate = _accurate(solver)
        factors, _ = accurate.factor(matrix)
        return x, accurate.solve(factors, db - product(layout, change, x))

    return solution(matrix, b, lax.stop_gradient(x))


def _solved_to_rounding(
    f: RightHandSide, linear: Linearized, stage: Stage, z: jax.Array
) -> jax.Array:
    """Refine the stage solution with a fresh Jacobian at each Newton step."""

    linear = replace(linear, solver=_accurate(linear.solver))

    def improved(_: int, z: jax.Array) -> jax.Array:
        return _correction(f, linear, stage, z, tangent=False)

    return lax.fori_loop(0, _NEWTON_STEPS, improved, z)


def _products(made: Gradient | Cotangents, du: np.ndarray, dp: np.ndarray) -> list[np.ndarray]:
    """Return the terms of the derivative in a direction."""
    of_state = made.u0 if isinstance(made, Gradient) else np.asarray(made.u)
    of_parameters = None if made.p is None else np.asarray(made.p)
    return [_times(of_state, du), _times(of_parameters, dp)]


def _times(gradient: np.ndarray | None, change: np.ndarray) -> np.ndarray:
    """Return the products of the inputs that change. A gradient is NaN for those not asked for."""
    if gradient is None:
        return np.zeros(0)
    changes = change != 0.0
    return gradient[changes] * change[changes]


def _sizes(x: np.ndarray) -> np.ndarray:
    """Return the magnitude of each element, or 1 for a zero."""
    return np.where(x == 0.0, 1.0, np.abs(x))


def _mismatch(left: Sequence[float], right: Sequence[np.ndarray]) -> float:
    """Return the difference of two sums relative to the larger sum of magnitudes.

    It is infinite if either sum is not finite, so that no bound on it holds.
    """
    a, b = np.asarray(left, float), np.concatenate(right)
    magnitudes = np.sum(np.abs(a)), np.sum(np.abs(b))
    if not np.all(np.isfinite(magnitudes)):
        return float("inf")
    scale = max(magnitudes)
    return float(abs(np.sum(a) - np.sum(b)) / scale) if scale > 0 else 0.0


@dataclass(frozen=True, kw_only=True)
class DirectionError:
    """How well central differences agree with a gradient in the worst direction."""

    direction: str
    errors: tuple[float, ...]
    """For each difference size."""
    directions: int

    @property
    def smallest(self) -> float:
        """The error at the best difference size, or infinity if one of them is not finite."""
        return min(self.errors) if np.all(np.isfinite(self.errors)) else float("inf")


def finite_difference_error(
    spec: RunSpec, gradient: Gradient, epsilons: Sequence[float]
) -> DirectionError:
    """Compare a gradient with central differences on the frozen tape (spec/adjoint.md §7.2).

    The runs solve the equation of each implicit stage to rounding, because the error that a
    leaf's tolerances leave does not vary smoothly with the inputs.

    The directions are a random one in all inputs, the same in the initial state alone, and each
    parameter alone. Every error is relative to its own derivative, or to a thousandth of the
    largest if that is more.
    """
    forward = gradient.run
    assert forward.tape is not None  # a gradient's run has one
    exactly = replace(spec, options=replace(spec.options, correct_stages=_solved_to_rounding))
    spans, start = Spans(exactly, forward.tape), forward.checkpoints[0]
    random = np.random.default_rng(11)

    def value(u: np.ndarray, p: np.ndarray) -> float:
        return functional_value(spec, spans.run(spans.start(u, p)))

    _, parameters = differentiated(adjoint_of(spec), spec.problem)
    chosen = {spec.problem.param_names[i]: i for i in np.flatnonzero(parameters).tolist()}
    directions = _directions(gradient, forward, chosen, random.uniform)
    exact = {
        name: float(sum(np.sum(terms) for terms in _products(gradient, du, dp)))
        for name, (du, dp) in directions.items()
    }
    floor = max(1e-3 * max(map(abs, exact.values())), np.finfo(float).tiny)
    results = []
    for name, (du, dp) in directions.items():
        errors = []
        for size in epsilons:
            ends = [value(start.u + s * du, start.p + s * dp) for s in (size, -size)]
            difference = (ends[0] - ends[1]) / (2.0 * size)
            errors.append(abs(difference - exact[name]) / max(abs(exact[name]), floor))
        results.append(
            DirectionError(direction=name, errors=tuple(errors), directions=len(directions))
        )
    return max(results, key=lambda result: result.smallest)


def _directions(
    gradient: Gradient,
    forward: ForwardRun,
    parameters: Mapping[str, int],
    uniform: Callable[..., np.ndarray],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return changes of the initial state and the parameters, by name.

    A state that starts at zero changes on the scale of its largest magnitude in the run.
    """
    start = forward.checkpoints[0]
    seen = np.array([*(np.abs(c.u) for c in forward.checkpoints), *np.abs(forward.states)])
    largest = seen.max(axis=0)
    du, dp = np.zeros(start.u.size), np.zeros(start.p.size)
    result = {}
    if gradient.u0 is not None:
        scale = np.where(start.u == 0.0, np.where(largest > 0.0, largest, 1.0), np.abs(start.u))
        du = uniform(-1.0, 1.0, du.size) * scale
        result["u0"] = du, np.zeros(dp.size)
    for name, i in parameters.items():
        alone = np.zeros(dp.size)
        alone[i] = _sizes(start.p)[i]
        dp[i] = uniform(-1.0, 1.0) * alone[i]
        result[f"parameter {name!r}"] = np.zeros(du.size), alone
    return {"all inputs": (du, dp), **result}
