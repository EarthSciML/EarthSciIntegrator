"""The checks of a gradient that need no other implementation (spec/adjoint.md §7).

Automatic differentiation is used here only, to check the hand-written adjoint. No gradient is
computed with it.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..adjoint import Gradient, prepare, starts_as_planned
from ..adjoint.objective import Asked, differentiated, functional_value
from ..forcing import DataBuffer
from ..host.replay import Spans, clock_of_run
from ..host.results import Checkpoint
from ..kernels.explicit import RightHandSide
from ..kernels.linear import (
    BlockLU,
    DecoupledSolver,
    DenseLU,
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
from ..operators.interface import (
    DataWindow,
    DecoupledLayout,
    DenseLayout,
    Evaluation,
    Forcing,
    InitialState,
    no_document_fault,
)
from ..problem import RunSpec
from ..program.carry import Carry, SegmentInputs
from ..program.switching import Watch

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


@dataclass(frozen=True, kw_only=True, eq=False)
class _Direction:
    """A change of everything that a run is differentiated with respect to."""

    u: np.ndarray
    p: np.ndarray
    data: Mapping[str, Mapping[float, np.ndarray]]
    """For each data-fed parameter, that of each of its records, by the record's time."""

    def of_buffer(self, spec: RunSpec, window: DataWindow, number: int) -> np.ndarray:
        """Return the change of the value with this number of a data-fed parameter."""
        buffer = spec.problem.forcing[window.buffer]
        if window.name not in self.data:
            return np.zeros(buffer.shape)
        records = [self.data[window.name][time] for time in buffer.record_times(number)]
        change = records[0] if len(records) == 1 else np.stack(records)
        return change if change.shape == buffer.shape else change.ravel(order="F")

    def of_epoch(self, spec: RunSpec, epoch: int) -> tuple[jax.Array, ...]:
        """Return the change of every buffer in an epoch, and zeros after the last."""
        changes = [np.zeros(buffer.shape) for buffer in spec.problem.forcing]
        for window in spec.problem.windows if epoch < len(spec.epochs.values) else ():
            number = int(spec.epochs.values[epoch, window.buffer])
            changes[window.buffer] = self.of_buffer(spec, window, number)
        return tuple(map(jnp.asarray, changes))

    def of_windows(self, spec: RunSpec, epoch: int) -> np.ndarray:
        """Return the change of the windows' data in an epoch and in the next one."""
        parts = [np.zeros(0)]
        for each in (epoch, epoch + 1):
            changes = self.of_epoch(spec, each)
            for window in spec.problem.windows:
                whole = np.asarray(changes[window.buffer]).reshape(window.declared, order="F")
                box = zip(window.offset, window.shape, strict=True)
                parts.append(whole[tuple(slice(o, o + n) for o, n in box)].ravel(order="F"))
        return np.concatenate(parts)


def _random_data(gradient: Gradient, random: np.random.Generator) -> dict:
    """Return a change of each record that the run was differentiated with respect to.

    It has the scale of what it changes, and covers the elements that no operator reads.
    """
    return {
        name: {
            -np.inf if np.isnan(record.time) else record.time: random.normal(
                size=record.values.shape
            )
            for record in records
        }
        for name, records in gradient.forcing.items()
    }


def _scaled_to(spec: RunSpec, data: Mapping[str, Mapping[float, np.ndarray]]) -> dict:
    """Return changes of data times the largest magnitude of what each of them changes."""
    result = {}
    for window in spec.problem.windows:
        if window.name in data:
            buffer = spec.problem.forcing[window.buffer]
            largest = max(float(np.max(np.abs(buffer.value(i)))) for i in (0, -1)) or 1.0
            changes = data[window.name].items()
            result[window.name] = {time: largest * change for time, change in changes}
    return result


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
    first = forward.checkpoints[0]
    planned = starts_as_planned(spec.problem, first.u, first.p)
    made = prepare(replace(spec, options=single), planned_start=planned)
    spec, sweep, asked = made.spec, made.sweep, made.asked
    random, p = np.random.default_rng(7), first.p

    def of_parameters() -> np.ndarray:
        return np.where(asked.parameters, random.normal(size=p.size) * _sizes(p), 0.0)

    type _Data = tuple[Forcing, tuple[jax.Array | None, ...]]

    @jax.jit
    def tangent(
        carry: Carry,
        inputs: SegmentInputs,
        u: jax.Array,
        du: jax.Array,
        dp: jax.Array,
        of_data: _Data,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Return the state after a macro step, its change and the change of the integral."""
        data = inputs.forcing.current, inputs.forcing.following

        def end(u: jax.Array, p: jax.Array, data: _Data) -> tuple[jax.Array, jax.Array]:
            forcing = inputs.forcing._replace(current=data[0], following=data[1])
            after = sweep.replay(carry._replace(u=u, p=p), inputs._replace(forcing=forcing))
            return after.u, jnp.sum(after.integrals)

        (after, _), (change, of_integral) = jax.jvp(end, (u, carry.p, data), (du, dp, of_data))
        return after, change, of_integral

    def data_tangent(direction: _Direction, epoch: int, inputs: SegmentInputs) -> _Data:
        now, following = (direction.of_epoch(spec, each) for each in (epoch, epoch + 1))
        held = inputs.forcing.following
        return now, tuple(
            None if value is None else change
            for value, change in zip(held, following if held else (), strict=True)
        )

    whole = _Direction(
        u=random.normal(size=first.u.size) * _sizes(first.u) * asked.state,
        p=of_parameters(),
        data=_scaled_to(spec, _random_data(gradient, random)),
    )
    sweep.begin(clock_of_run(spec, forward.tape), forward.checkpoints)
    worst = 0.0
    starts: dict[int, tuple[Watch | None, SegmentInputs]] = {}
    for replayed in sweep.backwards():
        start, epoch = replayed.start.u, sweep.epoch_of(replayed.span)
        carry = replayed.carry._replace(watch=jax.device_put(replayed.watch))
        starts[replayed.span.first] = replayed.watch, jax.device_get(replayed.inputs)
        du = random.normal(size=start.size) * _sizes(start)
        own = replace(whole, u=du, p=of_parameters())
        of_data = data_tangent(own, epoch, replayed.inputs)
        _, change, of_integral = jax.device_get(
            tangent(carry, replayed.inputs, start, du, own.p, of_data)
        )
        w = random.normal(size=start.size) / _sizes(change)
        before = sweep.on_host(sweep.take_back(sweep.cotangents(w), replayed, with_outputs=False))
        of_inputs = own.p
        if asked.windows:
            of_inputs = np.append(own.p, own.of_windows(spec, epoch))
        right = [_times(np.asarray(before.u), du), _times(np.asarray(before.p), of_inputs)]
        worst = max(worst, _mismatch([*(w * change), of_integral], right))

    right = _products(gradient, whole)
    change, total = jnp.asarray(whole.u), 0.0
    if made.initial_state is not None:
        change = change + _tangent_of_start(spec, made.initial_state, first, whole)
    u = jnp.asarray(first.u)
    for span in sweep.spans:
        watch, inputs = starts[span.first]
        carry = carry._replace(watch=jax.device_put(watch))
        of_data = data_tangent(whole, sweep.epoch_of(span), inputs)
        u, change, of_integral = tangent(carry, inputs, u, change, jnp.asarray(whole.p), of_data)
        total += float(of_integral)
        if (count := sweep.outputs(span)[0]) and sweep.output_gradient is not None:
            total += count * float(sweep.output_gradient @ np.asarray(change))
    return Mismatch(
        macro_step=worst, whole_run=_mismatch([total], right), macro_steps=len(sweep.spans)
    )


def _tangent_of_start(
    spec: RunSpec, initial_state: InitialState, start: Checkpoint, direction: _Direction
) -> jax.Array:
    """Return the change of the initial state with what its equations read."""
    t, data = jnp.float64(start.t), _data_at_start(spec)

    def value(p: jax.Array, forcing: Forcing) -> jax.Array:
        return initial_state.value(jnp.asarray(start.u), p, t, forcing).value

    changes = jnp.asarray(direction.p), direction.of_epoch(spec, 0)
    return jax.jvp(value, (jnp.asarray(start.p), data), changes)[1]


def _data_at_start(spec: RunSpec) -> Forcing:
    numbers = spec.epochs.values[0].tolist()
    buffers = zip(spec.problem.forcing, numbers, strict=True)
    return tuple(jnp.asarray(buffer.value(number)) for buffer, number in buffers)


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


def _linearized(f: RightHandSide, size: int) -> Linearized:
    """Return the dense derivative of the equations 0 = f(z), for a caller that has none."""

    def jac(z: jax.Array, t: jax.Array) -> Evaluation:
        return Evaluation(jax.jacfwd(lambda z: f(z, t).value)(z), no_document_fault())

    layout = DenseLayout(np.arange(size))
    return Linearized(jac, None, layout, DenseLU(), algebraic=np.ones(size, dtype=bool))


def _with_exact_tangent(
    f: RightHandSide, linear: Linearized | None, stage: Stage, z: jax.Array
) -> jax.Array:
    """Differentiate the stage equation at z, ignoring the iteration that led to z."""
    linear = linear or _linearized(f, z.size)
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
    f: RightHandSide, linear: Linearized | None, stage: Stage, z: jax.Array
) -> jax.Array:
    """Refine the stage solution with a fresh Jacobian at each Newton step."""

    linear = linear or _linearized(f, z.size)
    linear = replace(linear, solver=_accurate(linear.solver))

    def improved(_: int, z: jax.Array) -> jax.Array:
        return _correction(f, linear, stage, z, tangent=False)

    return lax.fori_loop(0, _NEWTON_STEPS, improved, z)


def _products(made: Gradient, direction: _Direction) -> list[np.ndarray]:
    """Return the terms of the derivative in a direction."""
    of_data = [
        np.ravel(
            record.values * direction.data[name][-np.inf if np.isnan(record.time) else record.time]
        )
        for name, records in made.forcing.items()
        if name in direction.data
        for record in records
    ]
    return [_times(made.u0, direction.u), _times(made.p, direction.p), *of_data]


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

    The directions are a random one in all inputs, the same in the initial state alone, in each
    parameter alone, in each field and in the records of each data-fed parameter. Every error is
    relative to its own derivative, or to a thousandth of the largest if that is more.
    """
    forward = gradient.run
    assert forward.tape is not None  # a gradient's run has one
    options = replace(spec.options, correct_stages=_solved_to_rounding)
    exactly, nudge = _with_nudged_data(replace(spec, options=options))
    spans, start = Spans(exactly, forward.tape), forward.checkpoints[0]
    problem, asked = spec.problem, differentiated(spec)
    initial = problem.initial_state if starts_as_planned(problem, start.u, start.p) else None

    def value(direction: _Direction, size: float) -> float:
        nudge.direction, nudge.size = direction, size
        u, p = start.u + size * direction.u, start.p + size * direction.p
        if initial is not None:
            u = u + _initial_values(exactly, initial, start, p)
            nudge.size = 0.0
            u = u - _initial_values(exactly, initial, start, start.p)
            nudge.size = size
        spans.read_data_again()
        return functional_value(spec, spans.run(spans.start(u, p)))

    directions = _directions(spec, gradient, asked, np.random.default_rng(11))
    exact = {
        name: float(sum(np.sum(terms) for terms in _products(gradient, direction)))
        for name, direction in directions.items()
    }
    floor = max(1e-3 * max(map(abs, exact.values())), np.finfo(float).tiny)
    results = []
    for name, direction in directions.items():
        errors = []
        for size in epsilons:
            ends = [value(direction, s) for s in (size, -size)]
            difference = (ends[0] - ends[1]) / (2.0 * size)
            errors.append(abs(difference - exact[name]) / max(abs(exact[name]), floor))
        results.append(
            DirectionError(direction=name, errors=tuple(errors), directions=len(directions))
        )
    return max(results, key=lambda result: result.smallest)


@dataclass(eq=False)
class _Nudge:
    """How much of a direction is added to the data that is read."""

    direction: _Direction
    size: float = 0.0


def _with_nudged_data(spec: RunSpec) -> tuple[RunSpec, _Nudge]:
    """Return a run whose data has a part of a direction added to it, and that part."""
    problem = spec.problem
    nudge = _Nudge(_Direction(u=problem.u0, p=problem.p, data={}))
    buffers = list(problem.forcing)

    def nudged(window: DataWindow, buffer: DataBuffer) -> DataBuffer:
        def read(number: int) -> np.ndarray:
            change = nudge.direction.of_buffer(spec, window, number)
            return np.asarray(buffer.read(number)) + nudge.size * change

        return replace(buffer, read=read)

    for window in problem.windows:
        buffers[window.buffer] = nudged(window, buffers[window.buffer])
    return replace(spec, problem=replace(problem, forcing=tuple(buffers))), nudge


def _initial_values(
    spec: RunSpec, initial_state: InitialState, start: Checkpoint, p: np.ndarray
) -> np.ndarray:
    made = initial_state.value(
        jnp.asarray(start.u), jnp.asarray(p), jnp.float64(start.t), _data_at_start(spec)
    )
    return np.asarray(made.value)


def _directions(
    spec: RunSpec, gradient: Gradient, asked: Asked, random: np.random.Generator
) -> dict[str, _Direction]:
    """Return changes of the inputs, by name.

    A state that starts at zero changes on the scale of its largest magnitude in the run.
    """
    forward, problem = gradient.run, spec.problem
    start = forward.checkpoints[0]
    seen = np.array([*(np.abs(c.u) for c in forward.checkpoints), *np.abs(forward.states)])
    largest = seen.max(axis=0)
    nothing = _Direction(u=np.zeros(start.u.size), p=np.zeros(start.p.size), data={})
    result, whole = {}, nothing
    if asked.state:
        scale = np.where(start.u == 0.0, np.where(largest > 0.0, largest, 1.0), np.abs(start.u))
        whole = replace(whole, u=random.uniform(-1.0, 1.0, start.u.size) * scale)
        result["u0"] = replace(nothing, u=whole.u)
    dp, of_fields = np.zeros(start.p.size), {}
    for name, (first, shape) in problem.fields.items():
        of_fields.update(dict.fromkeys(range(first, first + math.prod(shape)), name))
    for i in np.flatnonzero(asked.parameters).tolist():
        step = _sizes(start.p)[i]
        dp[i] = random.uniform(-1.0, 1.0) * step
        if i in of_fields:
            name = f"field {of_fields[i]!r}"
            alone = result[name].p.copy() if name in result else np.zeros(dp.size)
            alone[i] = dp[i]
        else:
            name, alone = f"parameter {problem.param_names[i]!r}", np.zeros(dp.size)
            alone[i] = step
        result[name] = replace(nothing, p=alone)
    data = _scaled_to(spec, _random_data(gradient, random))
    for name, records in data.items():
        result[f"data {name!r}"] = replace(nothing, data={name: records})
    return {"all inputs": replace(whole, p=dp, data=data), **result}
