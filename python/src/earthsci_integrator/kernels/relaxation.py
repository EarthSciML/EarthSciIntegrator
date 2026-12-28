"""The `relax` method of a `solve` node: explicit relaxation (spec/methods.md §15.9).

Each unknown moves by a fraction of an amount that the model gives, and the fraction follows
from how the unknown's measure changed. No linear system is solved.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from ..operators.interface import DocumentFault
from .algebraic import (
    AlgebraicSystem,
    Attempt,
    Blocks,
    PerUnknown,
    SolveWork,
    Start,
    add_work,
    more_work,
    no_work,
)
from .explicit import first_failed


@dataclass(frozen=True, kw_only=True, eq=False)
class Relaxation:
    """The options of the method."""

    capacity: PerUnknown
    measure: PerUnknown
    snap: PerUnknown
    stop: PerUnknown
    reported: tuple[str, ...]
    """The observeds that an attempt returns, from where each block's last pass began."""
    blocks: Blocks
    """The unknowns that stop together."""
    tolerance: float
    maxiter: int
    accepts: bool
    """Whether an attempt succeeds that has made its last pass before every block stopped."""


class _Pass(NamedTuple):
    """What the loop over the passes carries."""

    z: jax.Array
    began: jax.Array
    """Where the last pass of each block began."""
    values: Mapping[str, jax.Array]
    """The reported observeds at the start of the last pass."""
    on: jax.Array
    """bool[blocks]: those that still take passes."""
    measure: jax.Array
    fraction: jax.Array
    iterations: jax.Array
    failed: jax.Array
    work: SolveWork
    fault: DocumentFault


def relax(system: AlgebraicSystem, method: Relaxation, start: Start) -> Attempt:
    """Return where the passes from `start` end. The scale and the factor of the steps do not
    apply."""
    blocks, box, observeds = method.blocks, start.box, system.observeds
    assert observeds is not None

    def reported(values: Mapping[str, jax.Array]) -> dict[str, jax.Array]:
        return {name: values[name] for name in method.reported}

    def advance(state: _Pass) -> _Pass:
        z, on = state.z, blocks.spread(state.on)

        def given(
            _: jax.Array,
        ) -> tuple[jax.Array, Mapping[str, jax.Array], SolveWork, DocumentFault]:
            return start.g, start.values, no_work(), start.fault

        def evaluated(
            z: jax.Array,
        ) -> tuple[jax.Array, Mapping[str, jax.Array], SolveWork, DocumentFault]:
            samples, work = system.evaluate(z, start.p)
            assert samples.residual is not None
            return samples.residual, samples.values, work, samples.fault

        first = state.iterations == 0
        g, values, work, fault = lax.cond(first, given, evaluated, z)
        outward = ((z <= box.lower) & (g < 0)) | ((z >= box.upper) & (g > 0))
        rate = jnp.where(outward, 0.0, g)
        measure = method.measure.read(values, otherwise=rate)
        failed = jnp.any(on & ~(jnp.isfinite(rate) & jnp.isfinite(measure)))

        snaps = on & (method.snap.read(values, jnp.zeros_like(z)) != 0) & (z > box.lower) & ~failed
        snapped = jnp.where(snaps, box.lower, z)
        rate, measure = jnp.where(snaps, 0.0, rate), jnp.where(snaps, 0.0, measure)
        at_snapped, more, again = lax.cond(
            jnp.any(snaps),
            lambda z: _observed(system, z, start.p),
            lambda _: (values, no_work(), fault),
            snapped,
        )
        capacity = method.capacity.read(at_snapped, jnp.zeros_like(z))
        halts = method.stop.read(at_snapped, jnp.zeros_like(z)) != 0
        stopped = blocks.any(halts) | blocks.all(jnp.abs(measure) <= method.tolerance)
        still_on = state.on & ~stopped
        moving = blocks.spread(still_on)

        fraction = _fraction(measure, state.measure, state.fraction, first)
        step = _step(rate, fraction, capacity, snapped - box.lower)
        failed |= jnp.any(moving & ~jnp.isfinite(step))
        return _Pass(
            z=jnp.where(moving, box.project(snapped + step), snapped),
            began=jnp.where(on, z, state.began),
            values=reported(values),
            on=still_on,
            measure=jnp.where(moving, measure, state.measure),
            fraction=jnp.where(moving, fraction, state.fraction),
            iterations=state.iterations + 1,
            failed=failed | (fault.check >= 0) | (again.check >= 0),
            work=add_work(state.work, add_work(work, more)),
            fault=first_failed(fault, again),
        )

    zeros = jnp.zeros_like(start.z)
    end = lax.while_loop(
        lambda state: jnp.any(state.on) & ~state.failed & (state.iterations < method.maxiter),
        advance,
        _Pass(
            z=start.z,
            began=start.z,
            values=reported(start.values),
            on=jnp.ones(blocks.count, bool),
            measure=zeros,
            fraction=zeros,
            iterations=jnp.int32(0),
            failed=start.fault.check >= 0,
            work=no_work(),
            fault=start.fault,
        ),
    )
    converged = ~end.failed & (method.accepts | ~jnp.any(end.on))
    values, work, fault = end.values, end.work, end.fault
    if method.reported and blocks.count > 1:
        # The blocks stopped at different passes, and an observed can read more than one.
        def at_beginnings(z: jax.Array) -> tuple[Mapping[str, jax.Array], SolveWork, DocumentFault]:
            values, work, fault = _observed(system, z, start.p)
            return reported(values), work, fault

        values, more, fault = lax.cond(
            converged, at_beginnings, lambda _: (end.values, no_work(), end.fault), end.began
        )
        work = add_work(work, more)
    return Attempt(
        z=end.z,
        g=zeros,
        converged=converged & (fault.check < 0),
        iterations=end.iterations,
        report=tuple(values[name] for name in method.reported),
        work=more_work(work, iterations=end.iterations),
        fault=fault,
    )


def _observed(
    system: AlgebraicSystem, z: jax.Array, p: jax.Array
) -> tuple[Mapping[str, jax.Array], SolveWork, DocumentFault]:
    assert system.observeds is not None
    samples = system.observeds(z, p)
    return samples.values, more_work(no_work(), observeds=1), samples.fault


def _fraction(
    measure: jax.Array, before: jax.Array, fraction: jax.Array, first: jax.Array
) -> jax.Array:
    """Return the fraction of each step from the last two values of the measure."""
    size = jnp.abs(measure)
    compares = ~first & (measure * before > 0)
    change = (size - jnp.abs(before)) / jnp.where(compares, fraction, 1.0)
    change = jnp.where(compares, change, 0.0)
    falling = jnp.minimum(3.0 * jnp.exp(jnp.maximum(change, -10.0)) * size, 0.9)
    level = jnp.minimum(size / 3.0, 0.5)
    return jnp.where(change < 0, falling, jnp.where(change > 0, jnp.minimum(size, 0.5), level))


def _step(rate: jax.Array, fraction: jax.Array, capacity: jax.Array, above: jax.Array) -> jax.Array:
    """Return each step. `above` is the distance to the lower bound."""
    divisor = jnp.where(rate == 0, 1.0, rate)
    fills = capacity / divisor
    grows = jnp.where(fills == 0, 0.0, fraction * fills * rate)
    empties = -above / divisor
    shortest = jnp.where(fills == 0, empties, jnp.minimum(-fills, empties))
    return jnp.where(rate > 0, grows, jnp.where(rate < 0, fraction * shortest * rate, 0.0))
