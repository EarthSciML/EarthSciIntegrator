"""The data of a segment: what its loop carries, what the host passes in, and intervals.

A segment is one call of the compiled program. It takes macro steps until it has taken as
many as it was asked for, a record does not fit, or a fault occurs.
"""

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..kernels.controllers import Controller, ControllerState
from ..kernels.linearized import Work
from ..operators.interface import Forcing
from ..schedule import StepOptions, walk
from ..tableau import tableau
from .context import BuildContext
from .records import Records, empty_records
from .status import Status, no_fault


class MacroClock(NamedTuple):
    """Where the run stands."""

    macro_index: jax.Array
    """int64: the macro steps completed since the start of the run."""
    t: jax.Array
    """f64: the time reached."""
    done_in_segment: jax.Array
    """int32: the macro steps completed in this call: the row of the next one in
    `SegmentInputs`."""


class LeafCarry(NamedTuple):
    """What an adaptive leaf keeps between invocations.

    Under a `dt_scope` of `cell` or `shard`, every array has a leading axis of units.
    """

    dt: jax.Array
    """f64: the proposed next step, NaN before the first."""
    controller: ControllerState
    composition: tuple[jax.Array, ...] = ()
    """The cells of each shard, under a `dt_scope` of `shard` only."""


COUNTED_BY_HOST = ("explicit_rk", "rosenbrock")
"""The families of methods whose work at fixed steps follows from the steps alone. The program
counts that of the others, whose Newton iterations depend on the state."""


class Counts(NamedTuple):
    """The work done, per leaf. Each is int64[leaves], indexed by `leaf_numbers`.

    A leaf that reads its steps from a table counts no steps here, because the host counts
    them, and its work only if the host cannot tell it from the table (`COUNTED_BY_HOST`).
    """

    accepted: jax.Array
    rejected: jax.Array
    work: Work

    def with_work(self, leaf: int, work: Work) -> "Counts":
        """Return the counts with the work of some step attempts of a leaf added."""
        return self._replace(
            work=jax.tree.map(lambda total, more: total.at[leaf].add(more), self.work, work)
        )


class Carry(NamedTuple):
    """Everything a segment passes from one macro step to the next, and returns.

    A checkpoint (spec/tape.md §4) is `u`, `p`, `clock`, `leaves`, `held`, `fired`,
    `warm` and `integrals`.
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
    is NaN before the first."""
    fired: jax.Array
    """f64[`every` nodes]: the end of the last firing, or the start of the run."""
    warm: tuple[jax.Array, ...]
    """The initial unknowns of each `solve` node that starts from them."""
    integrals: jax.Array
    """f64: the integrals accumulated over time."""
    cursors: jax.Array
    """int32[tables, 2]: for each step table, the next invocation and the next row."""
    invocations: jax.Array
    """int32[leaves]: the invocations of each adaptive leaf in this call, indexed by
    `leaf_numbers`."""
    counts: Counts
    records: Records
    status: Status


class StepTable(NamedTuple):
    """The steps of one leaf in one segment, computed by the host.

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


class ForcingEpochs(NamedTuple):
    """The forcing of a segment's epoch and of the epoch that starts at its end.

    A stage that falls exactly on the end of the segment reads the next epoch
    (spec/operator-interface.md §8.4.1).
    """

    current: Forcing
    following: Forcing


class SegmentInputs(NamedTuple):
    """What the host passes to one call.

    Every row or slot is numbered from the first macro step of the call. The program
    starts each call with `done_in_segment`, the cursors, the record counts and
    `Records.full` at zero, so after a call that ended early the host passes inputs that
    begin with the first macro step not yet completed.

    `M` is the program's capacity in macro steps, and `K` its capacity in stops.
    """

    macro_count: jax.Array
    """int32: the macro steps to take, at most M."""
    macro_t0: jax.Array
    """f64[M]: the start of each macro step. Read only under a fixed macro step."""
    macro_t1: jax.Array
    """f64[M]: its end."""
    tables: tuple[StepTable, ...]
    """Indexed by `table_numbers`."""
    fires: jax.Array
    """bool[M, `every` nodes]: whether each fires. Read only under a fixed macro step."""
    stops: jax.Array
    """f64[K + 1]: the stops in the segment, ascending, for steps the program computes. A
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


class Interval(NamedTuple):
    """The interval of one invocation. Every field is an f64 scalar."""

    t0: jax.Array
    t1: jax.Array
    dt: jax.Array
    """The length. It is computed once, by `make_interval`, and never again."""
    macro_dt: jax.Array
    """The length of the macro step the invocation belongs to."""


class Local(NamedTuple):
    """Values that live within one macro step, shared by the children of a node."""

    increments: tuple[jax.Array, ...] = ()
    """The increments that a later child of a `sequence` reads."""
    handed: tuple[jax.Array, ...] = ()
    """Observed values computed by one node for another."""
    regime: tuple[jax.Array, ...] = ()
    """The regimes and observeds held over a trial substep."""


type NodeFunction = Callable[[Carry, Local, Interval, SegmentInputs], tuple[Carry, Local]]
"""Advances the model over an interval. Every schedule node becomes one."""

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
    *,
    steps: int = 0,
    recoveries: int = 0,
    samples: int = 0,
) -> Carry:
    """Return the carry at the start of a run, with record buffers of the given lengths.

    `warm` and `integrals` are empty: no construct that uses them is implemented.
    """
    # Copies, because a program may reuse the memory of the carry it is given.
    u = jnp.array(u0, copy=True)
    leaves = len(context.leaf_numbers)
    return Carry(
        u=u,
        p=jnp.array(p, jnp.float64, copy=True),
        clock=MacroClock(jnp.int64(0), jnp.float64(t0), jnp.int32(0)),
        leaves=tuple(
            LeafCarry(jnp.float64(jnp.nan), _controller(node).initial_state())
            for node in walk(context.config.schedule)
            if node.id in context.adaptive_numbers and isinstance(node, StepOptions)
        ),
        held=tuple(
            jnp.full(context.problem.operators[operator].writes.size, jnp.nan, u.dtype)
            for _, operator in context.held_numbers
        ),
        fired=jnp.full(len(context.every_numbers), t0, jnp.float64),
        warm=(),
        integrals=jnp.zeros(0, jnp.float64),
        cursors=jnp.zeros((len(context.table_numbers), 2), jnp.int32),
        invocations=jnp.zeros(leaves, jnp.int32),
        counts=Counts(
            accepted=jnp.zeros(leaves, jnp.int64),
            rejected=jnp.zeros(leaves, jnp.int64),
            work=Work(*(jnp.zeros(leaves, jnp.int64) for _ in Work._fields)),
        ),
        records=empty_records(
            steps=steps, recoveries=recoveries, samples=samples, state_size=u.size, dtype=u.dtype
        ),
        status=no_fault(),
    )


def _controller(node: StepOptions) -> Controller:
    return Controller.of(node.control.controller, tableau(node.alg))
