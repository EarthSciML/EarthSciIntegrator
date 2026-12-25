"""Record buffers: arrays of fixed length that a program call fills for the host.

A record that does not fit sets `Records.full` and is dropped. The macro step that made
it is then discarded and taken again in the next call, so no record is ever missing from
a macro step that counts.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

STEPS, RECOVERIES, SAMPLES = 0, 1, 2
"""The position of each buffer's count in `Records.fill`."""


class StepRecords(NamedTuple):
    """The accepted steps of adaptive leaves, one row each, in execution order.

    Host-computed steps are not recorded, since the host has them already.
    """

    leaf: jax.Array
    """int32[S]: `BuildContext.leaf_numbers`."""
    invocation: jax.Array
    """int32[S]: the leaf's invocations before this one in the program call."""
    t: jax.Array
    """f64[S]: the start of the step."""
    h: jax.Array
    """f64[S]: its size."""
    rejected: jax.Array
    """int32[S]: the attempts rejected since the step before it in the invocation."""


class RecoveryRecords(NamedTuple):
    """The solves that converged only after a recovery action, one row each."""

    solve: jax.Array
    """int32[R]: `BuildContext.solve_numbers`."""
    t: jax.Array
    """f64[R]: the start of the node's interval."""
    iterations: jax.Array
    """int32[R]: the iterations of the attempt that converged."""
    actions: jax.Array
    """int32[R]: the number of actions taken, from the start of the node's ladder."""


class Records(NamedTuple):
    """Every buffer of a program call."""

    steps: StepRecords
    recoveries: RecoveryRecords
    samples: jax.Array
    """[slots, degrees of freedom]: the model state at output times inside a macro step."""
    fill: jax.Array
    """int32[3]: the rows in use, indexed by `STEPS`, `RECOVERIES` and `SAMPLES`."""
    needed: jax.Array
    """int32[3]: the rows asked for, those that did not fit included. After a macro step
    that does not fit an empty buffer, it is the size the buffer must have."""
    full: jax.Array
    """bool: whether a record did not fit."""


def empty_records(
    *, steps: int, recoveries: int, samples: int, state_size: int, dtype: jnp.dtype
) -> Records:
    """Return empty buffers of the given lengths, any of which may be 0."""
    return Records(
        steps=StepRecords(
            leaf=jnp.zeros(steps, jnp.int32),
            invocation=jnp.zeros(steps, jnp.int32),
            t=jnp.zeros(steps, jnp.float64),
            h=jnp.zeros(steps, jnp.float64),
            rejected=jnp.zeros(steps, jnp.int32),
        ),
        recoveries=RecoveryRecords(
            solve=jnp.zeros(recoveries, jnp.int32),
            t=jnp.zeros(recoveries, jnp.float64),
            iterations=jnp.zeros(recoveries, jnp.int32),
            actions=jnp.zeros(recoveries, jnp.int32),
        ),
        samples=jnp.zeros((samples, state_size), dtype),
        fill=jnp.zeros(3, jnp.int32),
        needed=jnp.zeros(3, jnp.int32),
        full=jnp.bool_(False),
    )


def append_step(records: Records, row: StepRecords) -> Records:
    """Return `records` with one step added. `row` holds scalars."""
    steps = _write_row(records.steps, row, records.fill[STEPS])
    return _appended(records._replace(steps=steps), STEPS, records.steps.t.shape[0])


def append_recovery(records: Records, row: RecoveryRecords) -> Records:
    """Return `records` with one recovered solve added. `row` holds scalars."""
    recoveries = _write_row(records.recoveries, row, records.fill[RECOVERIES])
    return _appended(
        records._replace(recoveries=recoveries), RECOVERIES, records.recoveries.t.shape[0]
    )


def write_sample(records: Records, slot: jax.Array, u: jax.Array) -> Records:
    """Return `records` with the model state `u` stored in `slot`, unless `slot` is -1.

    Slots are filled in ascending order.
    """
    wanted = slot >= 0
    slots = records.samples.shape[0]
    # A negative index would count from the end, so an unwanted sample is sent past it.
    samples = _set_row(records.samples, jnp.where(wanted, slot, slots), u)
    fits = slot < slots
    fill = records.fill.at[SAMPLES].set(
        jnp.where(wanted & fits, slot + 1, records.fill[SAMPLES]).astype(jnp.int32)
    )
    needed = records.needed.at[SAMPLES].set(
        jnp.where(wanted, slot + 1, records.needed[SAMPLES]).astype(jnp.int32)
    )
    full = records.full | (wanted & ~fits)
    return records._replace(samples=samples, fill=fill, needed=needed, full=full)


def _write_row[T: tuple](buffers: T, row: T, position: jax.Array) -> T:
    return jax.tree.map(lambda buffer, value: _set_row(buffer, position, value), buffers, row)


def _set_row(buffer: jax.Array, position: jax.Array, value: jax.Array) -> jax.Array:
    """Return `buffer` with one row replaced, or unchanged when `position` is past its end."""
    if buffer.shape[0] == 0:  # JAX refuses to index an axis of length 0.
        return buffer
    return buffer.at[position].set(value, mode="drop")


def _appended(records: Records, buffer: int, capacity: int) -> Records:
    fits = records.fill[buffer] < capacity
    fill = records.fill.at[buffer].add(fits.astype(jnp.int32))
    needed = records.needed.at[buffer].add(1)
    return records._replace(fill=fill, needed=needed, full=records.full | ~fits)
