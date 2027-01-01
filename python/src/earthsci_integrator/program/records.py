"""Record buffers: arrays of fixed length that a program call fills for the host.

A record that does not fit sets `Records.full` and is dropped. The macro step that made
it is then discarded and taken again in the next call, so no record is ever missing from
a macro step that counts.
"""

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

STEPS, RECOVERIES, SAMPLES, CLIPS, INTERVALS, STATES, MASKS = range(7)
"""The position of each buffer's count in `Records.fill`. The buffers of map decisions have
the positions from `MASKS` on, and those of solutions follow them."""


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


class SolutionRecords(NamedTuple):
    """The invocations of one `solve` node, one row each."""

    z: jax.Array
    """f64[S, unknowns]: the solution."""
    iterations: jax.Array
    """int32[S]: the iterations of the attempt that converged."""
    actions: jax.Array
    """int32[S]: the number of recovery actions taken, from the start of the node's ladder."""
    active: jax.Array
    """uint8[S, 3, bytes]: one bit for each unknown at its lower bound, at its upper bound, and
    at one with a zero residual, in the order of `numpy.packbits`."""
    last_pass: jax.Array
    """f64[S, elements]: the values of the states that `last_pass` sets."""


class ClipRecords(NamedTuple):
    """The accepted steps that clipped their state to the domain, one row each."""

    leaf: jax.Array
    """int32[C]: `BuildContext.leaf_numbers`."""
    step: jax.Array
    """int32[C]: the step's row in `StepRecords`, or in the table of a leaf that has one."""
    states: jax.Array
    """uint8[C, bytes]: one bit for each of the leaf's states, set where the step clipped it,
    in the order of `numpy.packbits`."""


class IntervalRecords(NamedTuple):
    """The macro steps and the substeps whose sizes the program chooses, one row each.

    They are in the order in which they begin.
    """

    node: jax.Array
    """int32[I]: `BuildContext.node_numbers` of the `subcycle` node, or `limits.MACRO_STEP`."""
    t: jax.Array
    """f64[I]: the start."""
    end: jax.Array
    """f64[I]"""
    reason: jax.Array
    """int32[I]: what gave it its size, by the names of `limits.ChosenBy`."""
    last: jax.Array
    """bool[I]: whether it ends the invocation of its node."""


class Kept(NamedTuple):
    """What a replay keeps for the adjoint of its steps and maps, in execution order.

    The host gives every buffer the rows that its macro steps need, so none can be too small.
    """

    steps: tuple[Any, ...]
    """`StepResult.kept` of every row of each leaf's table, indexed by
    `BuildContext.table_numbers`. Every array has a leading axis of rows."""
    states: tuple[jax.Array, ...]
    """[invocations, degrees of freedom]: the model state before each invocation of each map or
    `solve` node, or after each initialization of a `coupled` node, indexed by `BuildContext.map_numbers`."""

    def with_step(self, table: int, row: jax.Array, step: Any) -> "Kept":
        """Return this with what a step of a leaf keeps."""
        return self._replace(steps=_with_row(self.steps, table, row, step))

    def with_state(self, number: int, row: jax.Array, u: jax.Array) -> "Kept":
        """Return this with the model state of an invocation of a node."""
        return self._replace(states=_with_row(self.states, number, row, u))


def _with_row(buffers: tuple[Any, ...], number: int, row: jax.Array, value: Any) -> tuple[Any, ...]:
    return tuple(
        _write_row(buffer, value, row) if i == number else buffer
        for i, buffer in enumerate(buffers)
    )


class Records(NamedTuple):
    """Every buffer of a program call."""

    steps: StepRecords
    recoveries: RecoveryRecords
    clips: ClipRecords
    intervals: IntervalRecords
    masks: tuple[jax.Array, ...]
    """uint8[invocations, decisions]: the mask of each invocation of each map that takes
    decisions, indexed by `BuildContext.decisions`."""
    solutions: tuple[SolutionRecords, ...]
    """Indexed by `BuildContext.solve_numbers`. Without rows in a run that keeps no history."""
    checkpoints: Any
    """A `carry.Boundary` whose every array has a leading axis of slots, or `()`. The host
    never asks for more of them than there are slots."""
    samples: jax.Array
    """[slots, degrees of freedom]: the model state at output times inside a macro step."""
    states: jax.Array
    """[S, degrees of freedom]: the model state after each accepted step of each leaf, in
    execution order. Without rows unless `BuildContext.keeps_states` holds."""
    fill: jax.Array
    """int32[MASKS + maps + solves]: the rows in use, indexed by `STEPS` and the constants
    beside it."""
    needed: jax.Array
    """int32[MASKS + maps + solves]: the rows asked for, those that did not fit included. After a macro step
    that does not fit an empty buffer, it is the size the buffer must have."""
    full: jax.Array
    """bool: whether a record did not fit."""
    kept: Kept | None = None
    """`None` except in the replay that an adjoint needs."""
    groups: tuple[jax.Array, ...] | None = None
    """int32[rows, 2] for each buffer, indexed as `fill`: of a row that a group of a `subcycle` node
    made, the first row of the node's invocation and the group. Both are -1 for any other row.
    The groups of an invocation make their rows at the same time, and the host puts them in
    order. `None` in a run without groups."""


def empty_records(
    *,
    steps: int,
    recoveries: int,
    samples: int,
    state_size: int,
    dtype: jnp.dtype,
    clips: tuple[int, int] = (0, 0),
    intervals: int = 0,
    masks: tuple[tuple[int, int], ...] = (),
    solutions: tuple[tuple[int, int, int], ...] = (),
    checkpoints: Any = (),
    states: int = 0,
    grouped: bool = False,
) -> Records:
    """Return empty buffers of the given lengths, any of which may be 0.

    `grouped` says whether the run has groups. `clips` and each entry of `masks` give the rows and the bytes of a row. Each entry of
    `solutions` gives the rows, the unknowns and the elements of `last_pass`.
    """
    buffers = MASKS + len(masks) + len(solutions)
    rows = [steps, recoveries, 0, clips[0], intervals, states]
    rows += [*(mask[0] for mask in masks), *(solution[0] for solution in solutions)]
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
        clips=ClipRecords(
            leaf=jnp.zeros(clips[0], jnp.int32),
            step=jnp.zeros(clips[0], jnp.int32),
            states=jnp.zeros(clips, jnp.uint8),
        ),
        intervals=IntervalRecords(
            node=jnp.zeros(intervals, jnp.int32),
            t=jnp.zeros(intervals, jnp.float64),
            end=jnp.zeros(intervals, jnp.float64),
            reason=jnp.zeros(intervals, jnp.int32),
            last=jnp.zeros(intervals, bool),
        ),
        masks=tuple(jnp.zeros(shape, jnp.uint8) for shape in masks),
        solutions=tuple(
            SolutionRecords(
                z=jnp.zeros((rows, unknowns)),
                iterations=jnp.zeros(rows, jnp.int32),
                actions=jnp.zeros(rows, jnp.int32),
                active=jnp.zeros((rows, 3, (unknowns + 7) // 8), jnp.uint8),
                last_pass=jnp.zeros((rows, elements)),
            )
            for rows, unknowns, elements in solutions
        ),
        checkpoints=checkpoints,
        samples=jnp.zeros((samples, state_size), dtype),
        states=jnp.zeros((states, state_size), dtype),
        fill=jnp.zeros(buffers, jnp.int32),
        needed=jnp.zeros(buffers, jnp.int32),
        full=jnp.bool_(False),
        groups=tuple(jnp.full((each, 2), -1, jnp.int32) for each in rows) if grouped else None,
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


def append_clip(records: Records, leaf: int, step: jax.Array, clipped: jax.Array) -> Records:
    """Return `records` with the states that a step clipped, as `ClipRecords` names it.

    `clipped` is bool, one element for each of the leaf's states.
    """
    states = records.clips.states
    bits = jnp.packbits(clipped)
    row = ClipRecords(
        leaf=jnp.int32(leaf),
        step=step,
        states=jnp.zeros(states.shape[1], jnp.uint8).at[: bits.size].set(bits),
    )
    clips = _write_row(records.clips, row, records.fill[CLIPS])
    return _appended(records._replace(clips=clips), CLIPS, states.shape[0])


def append_state(records: Records, u: jax.Array) -> Records:
    """Return `records` with the model state after an accepted step added."""
    states = _set_row(records.states, records.fill[STATES], u)
    return _appended(records._replace(states=states), STATES, states.shape[0])


def append_interval(records: Records, row: IntervalRecords) -> Records:
    """Return `records` with one macro step or substep added. `row` holds scalars."""
    intervals = _write_row(records.intervals, row, records.fill[INTERVALS])
    return _appended(records._replace(intervals=intervals), INTERVALS, records.intervals.t.shape[0])


def append_mask(records: Records, number: int, mask: jax.Array) -> Records:
    """Return `records` with the decisions of one invocation of map `number` added."""
    position = MASKS + number
    masks = list(records.masks)
    masks[number] = _set_row(masks[number], records.fill[position], mask)
    return _appended(records._replace(masks=tuple(masks)), position, masks[number].shape[0])


def append_solution(records: Records, number: int, row: SolutionRecords) -> Records:
    """Return `records` with one invocation of `solve` node `number` added."""
    position = MASKS + len(records.masks) + number
    solutions = list(records.solutions)
    solutions[number] = _write_row(solutions[number], row, records.fill[position])
    capacity = solutions[number].z.shape[0]
    return _appended(records._replace(solutions=tuple(solutions)), position, capacity)


def append_lanes(
    records: Records,
    lanes: Records,
    group: jax.Array,
    *,
    first: jax.Array,
    share: int,
    masks: int,
    solutions: int,
) -> Records:
    """Return `records` with the rows that some groups have made, each in the buffers of a lane.

    Every array of `lanes` has a leading axis of lanes, and `group` is int32[lanes]. `first` is
    the `fill` of the records when the node's invocation began. The buffers of `records` have `share`
    times the rows of a lane's. `masks` and `solutions` say which are the first of those buffers
    that the groups fill.
    """
    fill, needed, full = records.fill, records.needed, records.full | jnp.any(lanes.full)
    assert records.groups is not None  # a run with groups has them
    tags = list(records.groups)

    def add[T](position: int, own: int, buffers: T, rows: T) -> T:
        nonlocal fill, needed, full
        size = jax.tree.leaves(buffers)[0].shape[0]
        each = jax.tree.leaves(rows)[0].shape[1]
        asked, made = lanes.needed[:, own], lanes.fill[:, own]
        # A lane's buffer that is too small grows with that of the run.
        least = jnp.where(jnp.any(asked > each), jnp.max(asked) * share, 0)
        end = fill[position] + jnp.sum(made, dtype=jnp.int32)
        needed = needed.at[position].set(
            jnp.maximum(needed[position] + jnp.sum(asked, dtype=jnp.int32), least)
        )
        full |= end > size
        if size and each:
            row = jnp.arange(each)
            starts = fill[position] + jnp.cumsum(made, dtype=jnp.int32) - made
            places = jnp.where(row < made[:, None], starts[:, None] + row, size).ravel()
            tag = jnp.stack([jnp.broadcast_to(first[position], group.shape), group], axis=1)
            tags[position] = (
                tags[position].at[places].set(jnp.repeat(tag, each, axis=0), mode="drop")
            )
            buffers = jax.tree.map(
                lambda x, y: x.at[places].set(y.reshape(places.size, *y.shape[2:]), mode="drop"),
                buffers,
                rows,
            )
        fill = fill.at[position].set(jnp.minimum(end, size))
        return buffers

    made = lanes.fill[:, STEPS]
    before = fill[STEPS] + jnp.cumsum(made, dtype=jnp.int32) - made
    clips = lanes.clips._replace(step=lanes.clips.step + before[:, None])
    all_masks, all_solutions = list(records.masks), list(records.solutions)
    for k, mask in enumerate(lanes.masks):
        all_masks[masks + k] = add(MASKS + masks + k, MASKS + k, all_masks[masks + k], mask)
    for k, solution in enumerate(lanes.solutions):
        all_solutions[solutions + k] = add(
            MASKS + len(all_masks) + solutions + k,
            MASKS + len(lanes.masks) + k,
            all_solutions[solutions + k],
            solution,
        )
    return records._replace(
        steps=add(STEPS, STEPS, records.steps, lanes.steps),
        recoveries=add(RECOVERIES, RECOVERIES, records.recoveries, lanes.recoveries),
        clips=add(CLIPS, CLIPS, records.clips, clips),
        intervals=add(INTERVALS, INTERVALS, records.intervals, lanes.intervals),
        states=add(STATES, STATES, records.states, lanes.states),
        masks=tuple(all_masks),
        solutions=tuple(all_solutions),
        groups=tuple(tags),
        fill=fill,
        needed=needed,
        full=full,
    )


def write_checkpoint(records: Records, slot: jax.Array, boundary: Any) -> Records:
    """Return `records` with a `carry.Boundary` stored in `slot`, unless `slot` is -1."""
    slots = records.checkpoints.t.shape[0]
    position = jnp.where(slot >= 0, slot, slots)
    return records._replace(checkpoints=_write_row(records.checkpoints, boundary, position))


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


def _write_row[T](buffers: T, row: T, position: jax.Array) -> T:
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
