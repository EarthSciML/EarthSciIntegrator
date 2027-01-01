"""What a run returns, and its result file."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from ..errors import RunError
from ..kernels.location import LocationCounts
from ..problem import Rounding
from .tape import Tape


@dataclass(frozen=True, kw_only=True)
class Failure:
    """Why a run ended before its last macro step."""

    code: str
    """The return code (spec/methods.md §12), or `"Failure"` for a failed document check."""
    node: str
    """The id of the schedule node that failed."""
    macro_step: int
    """The macro step in which it failed, from 0."""
    time: float
    """The end of the node's last accepted step."""
    message: str
    document: str | None = None
    check: int | None = None
    """The number of the check of `document` that failed."""
    unit: int | None = None
    """The cell, shard or group that failed, from 0."""


@dataclass(frozen=True, kw_only=True)
class Recovery:
    """A solve that converged only after a recovery action."""

    path: str
    t: float
    iterations: int
    actions: tuple[str, ...]


class SolveCounts(NamedTuple):
    """The work of all `solve` nodes and of the initializations of `coupled` nodes, by the rules
    of spec/methods.md §15.10. An initialization's Jacobians and factorizations are not counted
    (spec/profile.md §3.3).

    An evaluation counts once, whether for the whole domain or for the blocks that need it.
    """

    attempts: int = 0
    iterations: int = 0
    """Those of all attempts, the failed ones included."""
    residuals: int = 0
    observeds: int = 0
    """Evaluations of the documents that give the observeds a solve reads."""
    jacobians: int = 0
    factorizations: int = 0


@dataclass(frozen=True, kw_only=True, eq=False)
class LeafCheckpoint:
    """What an adaptive leaf keeps between macro steps, on the host.

    That of a leaf in the groups of a `subcycle` node has arrays with a leading axis of groups.
    """

    dt: float | np.ndarray
    eold: float | np.ndarray
    pid_history: tuple[float, float] | np.ndarray
    accepted_any: bool | np.ndarray
    reject_last: bool | np.ndarray
    reject_more: bool | np.ndarray


@dataclass(frozen=True, kw_only=True, eq=False)
class Checkpoint:
    """Everything a run needs to continue from a macro-step boundary (spec/tape.md §4)."""

    macro_index: int
    t: float
    u: np.ndarray
    p: np.ndarray
    leaves: tuple[LeafCheckpoint, ...]
    held: tuple[np.ndarray, ...]
    fired: np.ndarray
    warm: tuple[np.ndarray, ...]
    integrals: np.ndarray


@dataclass(frozen=True, kw_only=True, eq=False)
class ForwardRun:
    """The result of a run.

    A run that fails keeps everything up to its last completed macro step, and the outputs that it
    reached inside the next one.
    """

    times: np.ndarray
    """f64: t0, then each output time reached."""
    states: np.ndarray
    """[times, degrees of freedom]: the state at each, in canonical order."""
    retcode: str
    """`"Success"`, or the code of the failure."""
    failure: Failure | None
    final_time: float
    """The end of the last completed macro step."""
    final_state: np.ndarray
    accepted: int
    """Accepted steps, over all leaves."""
    rejected: int
    rhs_calls: int
    jacobians: int
    """Jacobians formed, over all leaves (spec/profile.md §3.2)."""
    factorizations: int
    """Iteration matrices factored, over all leaves."""
    tape: Tape | None
    """`None` unless the run kept its history (`RunOptions.history`)."""
    checkpoints: Sequence[Checkpoint]
    """The first and last macro-step boundary, or all of them with `history`."""
    recoveries: tuple[Recovery, ...]
    """The solves that recovered, in execution order. A replay solves nothing and has none, and
    a run that keeps no history has none either, because they are records of its tape."""
    integral: float | None
    """The functional over `time` from the start of the run to `final_time`, if the run
    configuration's `adjoint` has one."""
    solves: SolveCounts
    locations: LocationCounts
    compilations: int
    """The segment programs compiled. More than one means a record buffer had to grow."""
    device: str
    """The kind of device that computed the run, by JAX's name of its platform."""
    rounding: Rounding
    """The `RunOptions.rounding` it was computed with."""
    accepted_states: np.ndarray | None = None
    """[accepted steps, degrees of freedom]: the model state after each accepted step of each
    leaf, in execution order. `None` unless `RunOptions.accepted_states` asked for them."""

    @property
    def succeeded(self) -> bool:
        return self.retcode == "Success"


def write_result(
    run: ForwardRun,
    case: str,
    path: str | PathLike[str],
    *,
    derivative: tuple[float, Mapping[str, np.ndarray | None]] | None = None,
) -> None:
    """Write a successful run as a result file (spec/toy-problems.md §3).

    `case` is the conformance case's id. The producer is `"python"`. `derivative` holds the
    run's functional and its gradient with respect to `u0` and `p`, if it has them. Raises `RunError` for
    a run that failed.
    """
    if not run.succeeded:
        raise RunError(f"case {case!r} ended with {run.retcode}, so it has no result file")
    result: dict[str, Any] = {
        "case": case,
        "producer": "python",
        "t": run.times.tolist(),
        "u": run.states.tolist(),
        "stats": {
            "accepted": run.accepted,
            "rejected": run.rejected,
            "rhs_calls": run.rhs_calls,
        },
    }
    if derivative is not None:
        functional, gradient = derivative
        result["functional"] = functional
        result["gradient"] = {k: v.tolist() for k, v in gradient.items() if v is not None}
    Path(path).write_text(json.dumps(result, allow_nan=False) + "\n", encoding="utf-8")
