"""Checkpoints: where a run keeps them, and how one becomes the start of a run again."""

from bisect import bisect_right
from collections.abc import Iterable, Sequence
from itertools import accumulate
from typing import overload

import jax
import jax.numpy as jnp
import numpy as np

from ..errors import ConfigError
from ..kernels.controllers import ControllerState
from ..program.carry import Boundary, Carry, LeafCarry, MacroClock, initial_carry
from ..program.context import BuildContext
from ..program.records import Records
from ..schedule import RunConfig
from .results import Checkpoint, LeafCheckpoint

_MOST_BYTES = 2**26
"""The memory for the checkpoints of one program call, when `Capacities.checkpoints` does not
say. There is always room for one."""


def checkpoint_capacity(boundary: Boundary, macro_steps: int) -> int:
    """Return the checkpoints that one call of at most `macro_steps` keeps by default."""
    size = sum(x.nbytes for x in jax.tree.leaves(boundary))
    return min(macro_steps, max(1, _MOST_BYTES // size))


def checkpoint_interval(config: RunConfig) -> int:
    """Return the macro steps between two checkpoints of a run that keeps its history."""
    return config.adjoint.checkpoint.every if config.adjoint is not None else 1


def kept_boundaries(config: RunConfig, history: bool, count: int) -> np.ndarray:
    """Return which of the boundaries of `count` macro steps get a checkpoint, as bool.

    Without a history they are the first and the last. With one, the run configuration's
    `adjoint.checkpoint.every` is the number of macro steps between two, counted from the
    start of the run.
    """
    kept = np.zeros(count + 1, bool)
    if history:
        kept[:: checkpoint_interval(config)] = True
    kept[[0, -1]] = True
    return kept


class Checkpoints(Sequence[Checkpoint]):
    """The checkpoints of a run in time order, each made when it is asked for.

    They are kept as the program returned them: arrays with one row for each checkpoint.
    """

    def __init__(self, parts: Iterable[Boundary]) -> None:
        self._parts = [part for part in parts if part.t.size > 0]
        self._ends = list(accumulate(part.t.size for part in self._parts))

    def __len__(self) -> int:
        return self._ends[-1] if self._ends else 0

    @overload
    def __getitem__(self, index: int) -> Checkpoint: ...
    @overload
    def __getitem__(self, index: slice) -> tuple[Checkpoint, ...]: ...
    def __getitem__(self, index: int | slice) -> Checkpoint | tuple[Checkpoint, ...]:
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(len(self))))
        position = index + len(self) if index < 0 else index
        if not 0 <= position < len(self):
            raise IndexError(f"checkpoint {index} of {len(self)}")
        part = bisect_right(self._ends, position)
        row = position - (self._ends[part - 1] if part else 0)
        return _on_host(jax.tree.map(lambda x: x[row], self._parts[part]))


def drain_checkpoints(records: Records, count: int) -> Boundary:
    """Return the first `count` checkpoints of a call, copied to the host."""
    return drain_rows(records.checkpoints, count)


def drain_rows[T](buffer: T, count: int) -> T:
    """Transfer only occupied rows of each device array."""
    return jax.tree.map(
        lambda x: np.array(x[:count]) if count else np.empty((0, *x.shape[1:]), x.dtype),
        buffer,
    )


def boundary_now(carry: Carry) -> Boundary:
    """Return the checkpoint of the boundary a carry stands at, as a part of `Checkpoints`."""
    return jax.tree.map(lambda x: np.array(x)[None], Boundary.of(carry))


def _leaf_on_host(leaf: LeafCarry) -> LeafCheckpoint:
    if np.ndim(leaf.dt):
        kept = {name: np.asarray(x) for name, x in leaf.controller._asdict().items()}
        return LeafCheckpoint(dt=np.asarray(leaf.dt), **kept)
    return LeafCheckpoint(
        dt=float(leaf.dt),
        eold=float(leaf.controller.eold),
        pid_history=tuple(leaf.controller.pid_history.tolist()),
        accepted_any=bool(leaf.controller.accepted_any),
        reject_last=bool(leaf.controller.reject_last),
        reject_more=bool(leaf.controller.reject_more),
    )


def _on_host(boundary: Boundary) -> Checkpoint:
    return Checkpoint(
        macro_index=int(boundary.macro_index),
        t=float(boundary.t),
        u=np.asarray(boundary.u),
        p=np.asarray(boundary.p),
        leaves=tuple(map(_leaf_on_host, boundary.leaves)),
        held=tuple(map(np.asarray, boundary.held)),
        fired=np.asarray(boundary.fired),
        warm=tuple(map(np.asarray, boundary.warm)),
        integrals=np.asarray(boundary.integrals),
    )


def carry_from(context: BuildContext, checkpoint: Checkpoint) -> Carry:
    """Return the carry that goes on from a checkpoint, with empty record buffers of length 0.

    A replay asks no controller, so it leaves out what the checkpoint holds of them.
    """
    if checkpoint.u.shape != context.problem.u0.shape or (
        context.adaptive_numbers and len(checkpoint.leaves) != len(context.adaptive_numbers)
    ):
        raise ConfigError("the checkpoint is not one of a run with these states and leaves")
    carry = initial_carry(context, checkpoint.u, checkpoint.p, checkpoint.t)
    leaves = tuple(
        LeafCarry(
            jnp.float64(leaf.dt),
            ControllerState(
                eold=jnp.float64(leaf.eold),
                pid_history=jnp.array(leaf.pid_history, jnp.float64),
                accepted_any=jnp.bool_(leaf.accepted_any),
                reject_last=jnp.bool_(leaf.reject_last),
                reject_more=jnp.bool_(leaf.reject_more),
            ),
        )
        for leaf in checkpoint.leaves
        if context.adaptive_numbers
    )
    return carry._replace(
        clock=MacroClock(
            jnp.int64(checkpoint.macro_index), jnp.float64(checkpoint.t), jnp.int32(0)
        ),
        leaves=leaves,
        held=tuple(map(jnp.asarray, checkpoint.held)),
        fired=jnp.asarray(checkpoint.fired),
        warm=tuple(map(jnp.asarray, checkpoint.warm)),
        integrals=jnp.asarray(checkpoint.integrals),
    )
