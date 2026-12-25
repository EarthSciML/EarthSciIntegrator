"""The tape: what a run did, node by node (spec/tape.md)."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from os import PathLike

from ..clock import RunClock
from ..errors import UnsupportedError
from ..program.context import BuildContext


@dataclass(frozen=True, kw_only=True)
class Invocation:
    """What every record has: which invocation it is, and its interval."""

    path: str
    """`<macro step>/<node id>[#<occurrence>]` (spec/tape.md §1)."""
    t: float
    dt: float


@dataclass(frozen=True, kw_only=True)
class LeafRecord(Invocation):
    """An invocation of a `leaf` or `coupled` node."""

    steps: tuple[tuple[float, float], ...]
    """The start and size of each accepted step."""
    accepted: int
    rejected: int
    retcode: str
    clips: tuple[tuple[int, tuple[int, ...]], ...] = ()
    """The steps that clipped, each with the leaf's states it clipped."""


@dataclass(frozen=True, kw_only=True)
class SubcycleRecord(Invocation):
    """An invocation of a `subcycle` node, after the records of its substeps."""

    n: int
    groups: tuple[int, ...] | None = None


@dataclass(frozen=True, kw_only=True)
class MapRecord(Invocation):
    """An invocation of a `map` node."""

    mask: tuple[int, ...]
    eval_time: float | None = None
    """The evaluation time, when it is not `t`."""


@dataclass(frozen=True, kw_only=True)
class ActiveSet:
    """The elements of a bounded unknown that ended a solve at a bound."""

    lower: tuple[int, ...] = ()
    upper: tuple[int, ...] = ()
    degenerate: tuple[int, ...] = ()


@dataclass(frozen=True, kw_only=True)
class SolveRecord(Invocation):
    """An invocation of a `solve` node."""

    z: tuple[float, ...]
    iterations: int
    recover: tuple[str, ...]
    active: Mapping[str, ActiveSet] = field(default_factory=dict)
    last_pass: tuple[float, ...] = ()


@dataclass(frozen=True, kw_only=True)
class MacroRecord(Invocation):
    """A macro step, after the records of the invocations in it."""

    reason: str


type TapeRecord = LeafRecord | SubcycleRecord | MapRecord | SolveRecord | MacroRecord


@dataclass(frozen=True)
class Tape:
    """The records of a run in execution order."""

    records: tuple[TapeRecord, ...]


def fixed_step_tape(clock: RunClock, context: BuildContext, macro_count: int) -> Tape:
    """Return the tape of the first `macro_count` macro steps of a fixed-step run.

    Nothing was recorded on the device: the host's clock already has every step.
    """
    raise UnsupportedError("the tape")


def write_tape(tape: Tape, path: str | PathLike[str]) -> None:
    """Write a tape as JSON Lines (spec/tape.md §5).

    Numbers are written so that reading them back gives the same bits.
    """
    raise UnsupportedError("writing a tape")


def read_tape(path: str | PathLike[str]) -> Tape:
    """Read a tape written by any of the runtimes."""
    raise UnsupportedError("reading a tape")
