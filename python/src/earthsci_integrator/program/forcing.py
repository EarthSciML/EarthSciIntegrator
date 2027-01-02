"""What a call of an operator reads of data that changes during a run."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..operators.interface import Forcing
from ..time_arithmetic import landing_tolerance


class ForcingEpochs(NamedTuple):
    """The data of the epoch that a program call lies in, and of the one that starts at its end.

    No step crosses the start of an epoch, so a call needs no other data. A stage at that very
    time takes the limit of each parameter from the left: one that brackets the time with two
    records takes the next epoch's, and one with a single record keeps the current epoch's
    (spec/operator-interface.md §8.4.1).
    """

    current: Forcing
    following: tuple[jax.Array | None, ...] = ()
    """The next epoch's buffer of each two-record parameter read at the endpoint, and `None`
    for the others. Empty when no such buffer is needed."""
    start: jax.Array | np.float64 = np.float64(np.inf)
    """f64: the time at which the next epoch starts, or infinity if the call ends before it."""
    kept: Forcing = ()
    """More buffers, after those of `current`, that never change during a run."""
    began: jax.Array | np.float64 = np.float64(-np.inf)
    """f64: the time at which the epoch of the call started. Minus infinity when no parameter
    has two records, whose values mean nothing before it."""

    @property
    def at_start(self) -> Forcing:
        """The buffers of a call at the start of a step or of an interval."""
        return self.current + self.kept

    def at(self, t: jax.Array) -> tuple[jax.Array, Forcing]:
        """Return the time of a stage and the buffers it reads.

        A stage of a step that lands on the start of an epoch can miss it by the rounding of
        `t + c h`. It gets the start itself, so that an operator that blends two records by the
        time does so on the side whose records it reads.
        """
        if all(buffer is None for buffer in self.following):
            return t, self.at_start
        reached = self._reached(t)
        chosen = tuple(
            now if following is None else jnp.where(reached, following, now)
            for now, following in zip(self.current, self.following, strict=True)
        )
        return jnp.where(reached, self.start, t), chosen + self.kept

    def is_following(self, buffer: int, t: jax.Array) -> jax.Array | bool:
        """Return whether a stage at `t` reads the next epoch's value of a buffer."""
        has_next = bool(self.following) and self.following[buffer] is not None
        return self._reached(t) if has_next else False

    def _reached(self, t: jax.Array) -> jax.Array:
        # The tolerance is the one by which the step was made to land there.
        return jnp.abs(t - self.start) <= landing_tolerance(jnp, self.start, self.start)
