"""The data of a segment: what its loop carries, what the host passes in, and intervals.

A segment is one call of the compiled program. It takes macro steps until it has taken as
many as it was asked for, a record does not fit, or a fault occurs.
"""

from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..kernels.algebraic import KeptRows, SolveWork
from ..kernels.algebraic import no_work as no_solve_work
from ..kernels.controllers import Controller, ControllerState
from ..kernels.linearized import Work
from ..kernels.location import LocationCounts
from ..operators.interface import Forcing
from ..schedule import SolveNode, StepOptions, walk
from ..tableau import tableau
from .context import BuildContext
from .forcing import ForcingEpochs
from .records import Records, empty_records
from .status import Status, no_fault


class MacroClock(NamedTuple):
    """Where the run stands."""

    macro_index: jax.Array
    """int64: the macro steps completed since the start of the run."""
    t: jax.Array
    """f64: the time reached."""
    done_in_segment: jax.Array
    """int32: the macro steps, or parts of one, completed in this call: the row of the next in
    `SegmentInputs`."""


class LeafCarry(NamedTuple):
    """What an adaptive leaf keeps between invocations.

    Under a `dt_scope` of `cell` or `shard`, every array has a leading axis of units. That of a
    leaf in the groups of a `subcycle` node has a leading axis of groups.
    """

    dt: jax.Array
    """f64: the proposed next step, NaN before the first."""
    controller: ControllerState
    composition: tuple[jax.Array, ...] = ()
    """The cells of each shard, under a `dt_scope` of `shard` only."""


class Counts(NamedTuple):
    """The work done, per leaf and per `solve` node. All but `solves` and `locations` are
    int64[leaves], indexed by `leaf_numbers`.

    A leaf that reads its steps from a table counts no steps here, because the host counts
    them, and its work only if the host cannot tell it from the table (`step_counts.counted_by_host`).
    """

    accepted: jax.Array
    rejected: jax.Array
    work: Work
    solves: SolveWork
    """Each field is int64[solves], first the `solve` nodes by `solve_numbers` and then
    `BuildContext.initializations`."""
    locations: LocationCounts
    """Each field is an int64 scalar, for all `subcycle` nodes."""

    def with_solve(self, solve: int, work: SolveWork) -> "Counts":
        """Return the counts with the work of an invocation of a `solve` node added."""
        return self._replace(
            solves=jax.tree.map(lambda total, more: total.at[solve].add(more), self.solves, work)
        )

    def with_work(self, leaf: int, work: Work) -> "Counts":
        """Return the counts with the work of some step attempts of a leaf added."""
        return self._replace(
            work=jax.tree.map(lambda total, more: total.at[leaf].add(more), self.work, work)
        )


class Paused(NamedTuple):
    """What a leaf keeps from one part of its invocation to the next (`MacroParts`)."""

    attempts: jax.Array
    """int64: the step attempts of a leaf that chooses its steps."""
    carried: Any
    """What its method keeps from the last step, a pytree that only the method reads."""
    reusable: jax.Array
    """f64: the size of the last step, if the next can reuse its last evaluation, or NaN. Only a
    leaf whose fixed steps the program counts reads it."""
    integral: jax.Array
    """f64: that of the functional over the parts so far."""
    watch: Any = None
    """A `Watch`, which says which side of its switching surfaces the leaf is on, and what its
    search for a crossing knows. `None` for a leaf without any."""


class TrialHolds(NamedTuple):
    """The observeds that leaves hold over a trial of step doubling, indexed by the order of
    `BuildContext.trial_observeds`."""

    values: tuple[jax.Array, ...]
    known: tuple[jax.Array, ...]
    """bool: whether the leaf has evaluated each in this trial. If not, its value means nothing."""

    def forgotten(self) -> "TrialHolds":
        """Return this as it is at the start of a trial."""
        return self._replace(known=tuple(jnp.bool_(False) for _ in self.known))


class KeptJacobian(NamedTuple):
    """The Jacobian that a `solve` node with `newton.chord: "subcycle"` keeps."""

    start: KeptRows
    """What its solves start with."""
    latest: KeptRows
    """That, with the rows that the solves since have formed."""


class Carry(NamedTuple):
    """Everything a segment passes from one macro step to the next, and returns.

    `Boundary` holds the part of it that a checkpoint needs.
    """

    u: jax.Array
    """The model state in canonical order."""
    p: jax.Array
    """f64: the parameters. A map can change them."""
    clock: MacroClock
    leaves: tuple[LeafCarry, ...]
    """Indexed by `adaptive_numbers`."""
    held: tuple[jax.Array, ...]
    """The held tendency of each frozen operator with a period, indexed by `held_numbers`. It
    is NaN before the first. In groups it has a leading axis of them, as `leaves` and `warm`."""
    trial: TrialHolds
    """No trial goes beyond a macro step, so a checkpoint has none of it."""
    fired: jax.Array
    """f64[`every` nodes]: the end of the last firing, or the start of the run."""
    warm: tuple[jax.Array, ...]
    """f64: the model's initial value of the unknowns of each `solve` node, indexed by
    `solve_numbers`, and then of each of `BuildContext.initializations`. A node with
    `warm_start: "initial"` starts from them, and so does a recovery that reverts to them."""
    integrals: jax.Array
    """f64[0 or 1]: the integral of `BuildContext.integrand` from the start of the run."""
    cursors: jax.Array
    """int32[tables + maps + solves, 2]: for each step table, the next invocation and the next
    row, for each of `BuildContext.map_numbers` the next invocation, and in a replay for each
    `solve` node the next invocation."""
    invocations: jax.Array
    """int32[leaves]: the invocations of each adaptive leaf in this call, indexed by
    `leaf_numbers`."""
    counts: Counts
    records: Records
    status: Status
    watch: Any = None
    """A `Watch`: the mode in which the leaf that is the whole schedule goes on, in a replay for an adjoint of
    one that locates switching surfaces. Each of its steps is then an invocation of its own."""
    paused: Paused | None = None
    """`None` unless `BuildContext.in_parts` holds. It is read only in the middle of a macro
    step, so a checkpoint does not need it."""
    jacobians: Mapping[str, KeptJacobian] = {}
    """Those that the `subcycle` node now running keeps for the solves below it, by their ids. It
    is empty outside of one, so a checkpoint has none."""


class Boundary(NamedTuple):
    """What a run needs to go on from a macro-step boundary (spec/tape.md §4).

    The fields are those of `Carry` and its clock.
    """

    macro_index: jax.Array
    t: jax.Array
    u: jax.Array
    p: jax.Array
    leaves: tuple[LeafCarry, ...]
    held: tuple[jax.Array, ...]
    fired: jax.Array
    warm: tuple[jax.Array, ...]
    integrals: jax.Array

    @classmethod
    def of(cls, carry: Carry) -> "Boundary":
        """Return the boundary at which a carry stands."""
        own = {name: getattr(carry, name) for name in cls._fields[2:]}
        return cls(carry.clock.macro_index, carry.clock.t, **own)


class StepTable(NamedTuple):
    """The steps of one leaf, or the substeps of one `subcycle` node, in one segment.

    The host computes them.

    There is one entry of `steps` per invocation and one row of the other arrays per
    step, both in execution order. The leaf reads them through its two cursors in
    `Carry.cursors`: an invocation takes the next `steps` entry and that many rows, and
    then advances both cursors. Entries past the end of the segment are padding.
    """

    steps: jax.Array
    """int32[I]: the number of steps in each invocation."""
    t: jax.Array
    """f64[R]: the start of each step."""
    h: jax.Array
    """f64[R]: its size. A size of 0 marks a stop step that the leaf must accept without
    computing it, leaving the state unchanged (spec/methods.md §10)."""
    sample: jax.Array
    """int32[R]: the slot of `Records.samples` for the state after this step, or -1."""
    clip: jax.Array | None = None
    """int32[R]: the row of `clipped` for this step, or -1 if it clipped nothing. `None` for
    a leaf that does not clip its states."""
    clipped: jax.Array | None = None
    """uint8[C, bytes]: the states that a step clipped, as in `ClipRecords.states`."""


class SolutionTable(NamedTuple):
    """The solutions that one `solve` node takes from a tape in one segment of a replay.

    There is one row for each invocation, in execution order, and padding after them.
    """

    z: jax.Array
    """f64[I, unknowns]."""
    last_pass: jax.Array
    """f64[I, elements]: the values of the states that `last_pass` sets."""
    actions: jax.Array
    """int32[I]: the recovery actions that were taken."""
    active: jax.Array
    """uint8[I, 2, bytes]: the unknowns at their lower and at their upper bounds, one bit each,
    as `jnp.packbits` stores them."""


class MacroParts(NamedTuple):
    """How the rows of a call make up macro steps, when the host acts inside some of them.

    A macro step is cut where data changes, because a call has the data of one epoch only, and
    where a stream has a record. Each part is then a row of `SegmentInputs`. The leaf that is
    the whole schedule goes on in each part where it stopped in the one before, as if nothing
    had come between.
    """

    continues: jax.Array
    """bool[M]: whether a part goes on with the macro step of the part before it."""
    ends: jax.Array
    """bool[M]: whether it is the last of its macro step."""
    macro_dt: jax.Array
    """f64[M]: the length of its macro step."""
    taken: jax.Array
    """int32[M]: the rows of the leaf's table that earlier parts of the macro step took."""
    changes: jax.Array
    """bool[M]: whether data changes at the end of a part inside a macro step."""
    keeps_mode: jax.Array
    """bool[M]: whether a leaf goes on in the mode, between its switching surfaces, of the part
    before. It does if the part `continues`, unless data that a switching function reads changes
    where it starts. The function can then change its sign without a crossing, so the mode is
    decided again, as at the start of an invocation."""


class SegmentInputs(NamedTuple):
    """What the host passes to one call.

    Every row or slot is numbered from the first macro step of the call. With `parts`, a row
    stands for a part of a macro step, and so does a macro step below. The program
    starts each call with `done_in_segment`, the cursors, the record counts and
    `Records.full` at zero, so after a call that ended early the host passes inputs that
    begin with the first macro step not yet completed.

    `M` is the program's capacity in macro steps, and `K` its capacity in stops.
    """

    macro_count: jax.Array
    """int32: the macro steps to take, at most M."""
    macro_t0: jax.Array
    """f64[M]: the start of each macro step. Read only if the host has them."""
    macro_t1: jax.Array
    """f64[M]: its end."""
    tables: tuple[StepTable, ...]
    """Those of the leaves, indexed by `table_numbers`, then those of `subcycle_numbers`."""
    stops: jax.Array
    """f64[K + 1]: the stops in the segment, ascending, for steps the program computes. If
    limits choose the macro steps, they are those after the segment's start. A
    stop on a macro-step boundary is that boundary, bit for bit. At least one entry of
    padding follows them, no less than the end of the segment."""
    stop_count: jax.Array
    """int32: the number of them."""
    stop_sample: jax.Array
    """int32[K + 1]: the slot of `Records.samples` for the state at each stop, or -1. Only
    a stop inside a macro step has one."""
    forcing: ForcingEpochs
    initial_floor: jax.Array
    """f64: the smallest step at the start of the run, `eps(t0)` as the host computes
    it. A program may flush it to zero when `t0` is 0."""
    until: jax.Array | None = None
    """f64: the stop at which the call ends. `None` unless limits choose the macro steps."""
    checkpoint_slot: jax.Array | None = None
    """int32[M]: the slot of `Records.checkpoints` for the end of each macro step, or -1.
    `None` for a program that keeps no checkpoints."""
    kept: Forcing = ()
    """The value of each kept observed, which the run's parameters alone determine."""
    parts: MacroParts | None = None
    """`None` unless `BuildContext.in_parts` holds."""
    solutions: tuple[SolutionTable, ...] = ()
    """In a replay, those of each `solve` node, indexed by `solve_numbers`."""

    @property
    def buffers(self) -> Forcing:
        """What operators read, besides the state, the parameters and the time, at the start of
        an interval or inside it."""
        return self.stage_forcing.at_start

    @property
    def stage_forcing(self) -> ForcingEpochs:
        """What gives the buffers for a stage of a step, which can be at the end of the call."""
        return self.forcing._replace(kept=self.kept)


class Interval(NamedTuple):
    """The interval of one invocation. Every field is an f64 scalar."""

    t0: jax.Array
    t1: jax.Array
    dt: jax.Array
    """The length. It is computed once, by `make_interval`, and never again. For a part of a
    macro step it is the length of the whole."""
    macro_dt: jax.Array
    """The length of the macro step the invocation belongs to."""


class Local(NamedTuple):
    """Values that live within one macro step, shared by the children of a node."""

    increments: tuple[jax.Array, ...] = ()
    """The increments that a later child of a `sequence` reads."""
    handed: Mapping[str, jax.Array] = {}
    """The observeds that a `sequence` hands on to the map of the child it runs, by the names
    that the map has for them."""
    not_before: jax.Array | float = -jnp.inf
    """f64: the earliest time at which a map is evaluated, the start of the interval in which
    an `every` node around it fires."""


type NodeFunction = Callable[[Carry, Local, Interval, SegmentInputs], tuple[Carry, Local]]
"""Advances the model over an interval. Every schedule node becomes one."""

type MacroStepFunction = Callable[[Carry, SegmentInputs], tuple[Carry, Interval]]
"""Takes one macro step from where the clock stands, and returns the interval it chose."""

type SegmentProgram = Callable[[Carry, SegmentInputs], Carry]
"""Takes up to `macro_count` macro steps."""


def make_interval(t0: jax.Array, t1: jax.Array, macro_dt: jax.Array | None = None) -> Interval:
    """Return the interval from `t0` to `t1`. Without `macro_dt` it is a macro step's own."""
    dt = t1 - t0
    return Interval(t0, t1, dt, dt if macro_dt is None else macro_dt)


def initial_carry(
    context: BuildContext,
    u0: np.ndarray | jax.Array,
    p: np.ndarray | jax.Array,
    t0: float,
    **rows: Any,
) -> Carry:
    """Return the carry at the start of a run, with the buffers of `record_buffers`."""
    # Copies, because a program may reuse the memory of the carry it is given.
    u = jnp.array(u0, copy=True)
    leaves = len(context.leaf_numbers)

    def per_group[T](node_id: str, start: T) -> T:
        """Return what a node starts with, for each group of a node in groups."""
        if (group := context.group_of(node_id)) is None:
            return start
        count = group.frame.count
        return jax.tree.map(lambda x: jnp.tile(x, (count, *(1 for _ in x.shape))), start)

    def warm(node: SolveNode) -> jax.Array:
        positions = context.positions(node)
        if (group := context.group_of(node.id)) is not None:
            frame, own = group.frame, group.context.positions(node)
            positions = np.stack([frame.positions(each)[own] for each in range(frame.count)])
        return jnp.asarray(context.problem.u0[positions], jnp.float64)

    carry = Carry(
        u=u,
        p=jnp.array(p, jnp.float64, copy=True),
        clock=MacroClock(jnp.int64(0), jnp.float64(t0), jnp.int32(0)),
        leaves=tuple(
            per_group(node.id, LeafCarry(jnp.float64(jnp.nan), _controller(node).initial_state()))
            for node in walk(context.config.schedule)
            if node.id in context.adaptive_numbers and isinstance(node, StepOptions)
        ),
        held=tuple(
            per_group(
                node_id,
                jnp.full(
                    context.owner(node_id).problem.operators[operator].writes.size, jnp.nan, u.dtype
                ),
            )
            for node_id, operator in context.held_numbers
        ),
        trial=TrialHolds(
            tuple(jnp.zeros(each.shape, each.dtype) for each in context.trial_observeds.values()),
            tuple(jnp.bool_(False) for _ in context.trial_observeds),
        ),
        fired=jnp.full(len(context.every_numbers), t0, jnp.float64),
        warm=tuple(map(warm, (*context.solves, *context.initializations))),
        integrals=jnp.zeros(0 if context.integrand is None else 1, jnp.float64),
        cursors=initial_cursors(context),
        invocations=jnp.zeros(leaves, jnp.int32),
        counts=Counts(
            accepted=jnp.zeros(leaves, jnp.int64),
            rejected=jnp.zeros(leaves, jnp.int64),
            work=Work(*(jnp.zeros(leaves, jnp.int64) for _ in Work._fields)),
            solves=jax.tree.map(
                lambda _: jnp.zeros(len(context.solves) + len(context.initializations), jnp.int64),
                no_solve_work(),
            ),
            locations=LocationCounts(*(jnp.int64(0) for _ in LocationCounts._fields)),
        ),
        records=empty_records(steps=0, recoveries=0, samples=0, state_size=u.size, dtype=u.dtype),
        status=no_fault(),
    )
    return carry._replace(records=record_buffers(context, carry, **rows))


def initial_cursors(context: BuildContext) -> jax.Array:
    """Return `Carry.cursors` before the first invocation."""
    solves = len(context.solves) if context.replayed else 0
    return jnp.zeros((context.solve_cursors + solves, 2), jnp.int32)


def with_kept_state(carry: Carry, number: int, context: BuildContext) -> Carry:
    """Return the carry of a replay for an adjoint, with the model state kept for the node that
    has this number in `map_numbers`."""
    place = context.map_cursors + number, 0
    kept = carry.records.kept
    assert kept is not None  # such a replay has it
    kept = kept.with_state(number, carry.cursors[place], carry.u)
    return carry._replace(
        cursors=carry.cursors.at[place].add(1), records=carry.records._replace(kept=kept)
    )


def record_buffers(
    context: BuildContext,
    carry: Carry,
    *,
    steps: int = 0,
    recoveries: int = 0,
    samples: int = 0,
    clips: int = 0,
    intervals: int = 0,
    masks: tuple[int, ...] | None = None,
    solutions: tuple[int, ...] | None = None,
    checkpoints: int = 0,
    states: int = 0,
) -> Records:
    """Return empty record buffers for a run, with the given number of rows in each.

    `masks` has one number for each map that takes decisions, and `solutions` one for each
    `solve` node.
    """
    widths = context.decisions.values()
    return empty_records(
        steps=steps,
        recoveries=recoveries,
        samples=samples,
        state_size=carry.u.size,
        dtype=carry.u.dtype,
        clips=(clips, context.clip_bytes),
        intervals=intervals,
        states=states,
        masks=tuple(zip(masks or [0] * len(widths), widths, strict=True)),
        solutions=tuple(
            (rows, *of_node)
            for rows, of_node in zip(
                solutions or [0] * len(context.solves), context.solve_widths, strict=True
            )
        ),
        checkpoints=jax.tree.map(
            lambda x: jnp.zeros((checkpoints, *x.shape), x.dtype), Boundary.of(carry)
        ),
        grouped=bool(context.groups),
    )


def _controller(node: StepOptions) -> Controller:
    return Controller.of(node.control.controller, tableau(node.alg))
