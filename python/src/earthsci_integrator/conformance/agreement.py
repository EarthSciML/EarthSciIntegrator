"""Agreement between two runs that different compiled programs made (spec/device.md §15).

Two such programs round differently, so their states are compared at a tolerance: that of each
scalar component is relative to its largest absolute value over the compared times in either
run. Times, units, return codes and what failed must be the same.
"""

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from ..host.results import Failure, ForwardRun
from ..host.tape import LeafRecord

RTOL = 1e-9
RTOL_LOWER_PRECISION = 1e-5
RTOL_STEPS_DIFFER = 1e-4


@dataclass(frozen=True, kw_only=True)
class Agreement:
    """The outcome of a comparison."""

    problems: tuple[str, ...]
    """What differs by more than it may. Empty if the runs agree."""
    largest: float
    """The largest difference of a state component, relative to that component's largest
    absolute value, or infinity if some values cannot be compared."""
    rtol: float
    """The tolerance on it."""
    counts: tuple[str, ...] = ()
    """The counts of each unit whose step sequences differ, in words."""

    @property
    def passed(self) -> bool:
        return not self.problems


def default_rtol(dtype: Any) -> float:
    """Return the tolerance for states of an element type."""
    return RTOL if np.dtype(dtype) == np.float64 else RTOL_LOWER_PRECISION


def scaled_difference(x: np.ndarray, y: np.ndarray, rtol: float) -> tuple[bool, float]:
    """Return whether two arrays of [times, components] agree, and their largest difference.

    The difference is relative to each component's largest absolute value. A component that is
    zero throughout must be zero in both. Values that are not finite never agree.
    """
    if x.shape != y.shape or not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        return False, float("inf")
    if x.size == 0:
        return True, 0.0
    largest = np.max(np.maximum(np.abs(x), np.abs(y)), axis=0)
    difference = np.abs(x - y)
    relative = difference / np.where(largest > 0, largest, 1.0)
    return bool(np.all(difference <= rtol * largest)), float(np.max(relative))


def replay_agreement(
    recorded: ForwardRun, again: ForwardRun, rtol: float | None = None
) -> Agreement:
    """Compare a run with its replay: every accepted state, every boundary and the end state.

    Both have `RunOptions.accepted_states`. The replay must have followed the tape, whose counts
    of rejected attempts are the replay's too.
    """
    if recorded.accepted_states is None or again.accepted_states is None:
        raise ValueError("a replay is compared by the accepted states, which a run did not keep")
    rtol = default_rtol(recorded.final_state.dtype) if rtol is None else rtol
    problems = _outcome_problems(recorded, again)
    if again.tape != recorded.tape:
        problems.append("the replay has another tape")
    counts, own = ((run.accepted, run.rejected) for run in (recorded, again))
    if counts != own:
        problems.append(f"accepted and rejected are {counts} and {own}")
    boundaries = [[(c.macro_index, c.t) for c in run.checkpoints] for run in (recorded, again)]
    if boundaries[0] != boundaries[1]:
        problems.append("the checkpoints are at other boundaries")
    # The states in one array, because a component has one scale.
    compared = {
        "states": [
            np.concatenate(
                [
                    np.asarray(run.accepted_states),
                    run.states,
                    *(checkpoint.u[None] for checkpoint in run.checkpoints),
                    run.final_state[None],
                ]
            )
            for run in (recorded, again)
        ],
        **{
            name: [
                np.stack([getattr(c, name) for c in run.checkpoints]) for run in (recorded, again)
            ]
            for name in ("p", "integrals")
        },
    }
    worst = 0.0
    for name, (x, y) in compared.items():
        within, largest = scaled_difference(x, y, rtol)
        worst = max(worst, largest)
        if not within:
            problems.append(f"the {name} differ by {largest:.3g} (rtol {rtol:g})")
    return Agreement(problems=tuple(problems), largest=worst, rtol=rtol)


class _Unit(NamedTuple):
    """What one unit did in a run."""

    steps: list[tuple[str, float, float]]
    """The invocation, start and size of each accepted step."""
    accepted: int
    rejected: int
    codes: list[str]
    """The return codes of its invocations, each once, in the order they came."""


def _units(run: ForwardRun) -> dict[str, _Unit]:
    """Return what each leaf did. All leaves have one controller, so a leaf is one unit."""
    if run.tape is None:
        raise ValueError("the step sequences are compared, and a run kept no history")
    records = defaultdict(list)
    for record in run.tape.records:
        if isinstance(record, LeafRecord):
            records[record.path.partition("/")[2].partition("#")[0]].append(record)
    return {
        unit: _Unit(
            [(record.path, *step) for record in own for step in record.steps],
            sum(record.accepted for record in own),
            sum(record.rejected for record in own),
            list(dict.fromkeys(record.retcode for record in own)),
        )
        for unit, own in records.items()
    }


def invariance_agreement(
    first: ForwardRun,
    second: ForwardRun,
    rtol: float | None = None,
    rtol_steps_differ: float = RTOL_STEPS_DIFFER,
) -> Agreement:
    """Compare the output states of one run made by two programs, and the counts of each unit.

    A unit whose accepted steps differ, in number, time or size, attempted other steps. The
    states are then held to `rtol_steps_differ`, and its counts may differ, which the result
    reports. Counts that differ without another sequence of steps are a problem.
    """
    rtol = default_rtol(first.states.dtype) if rtol is None else rtol
    problems, counts = _outcome_problems(first, second), []
    units, others = _units(first), _units(second)
    if units.keys() != others.keys():
        problems.append(f"the units are {sorted(units)} and {sorted(others)}")
    for unit in units.keys() & others.keys():
        a, b = units[unit], others[unit]
        if a.codes != b.codes:
            problems.append(f"the return codes of {unit} are {a.codes} and {b.codes}")
        words = (
            f"{unit} accepted {a.accepted} and {b.accepted} steps and rejected {a.rejected} and "
            f"{b.rejected}"
        )
        if a.steps != b.steps:
            counts.append(words)
        elif (a.accepted, a.rejected) != (b.accepted, b.rejected):
            problems.append(f"{words}, in the same sequence of steps")
    if counts:
        rtol = rtol_steps_differ
    within, largest = scaled_difference(first.states, second.states, rtol)
    if not within:
        problems.append(f"the output states differ by {largest:.3g} (rtol {rtol:g})")
    return Agreement(
        problems=tuple(problems), largest=largest, rtol=rtol, counts=tuple(sorted(counts))
    )


def _outcome_problems(a: ForwardRun, b: ForwardRun) -> list[str]:
    """Return how two runs differ in their output times and in how they ended."""
    problems = []
    if not np.array_equal(a.times, b.times):
        problems.append("the output times differ")
    if a.retcode != b.retcode:
        problems.append(f"the return codes are {a.retcode} and {b.retcode}")
    if _failed(a.failure) != _failed(b.failure):
        problems.append(f"what failed is {_failed(a.failure)} and {_failed(b.failure)}")
    return problems


def _failed(failure: Failure | None) -> tuple[Any, ...] | None:
    if failure is None:
        return None
    return failure.code, failure.node, failure.unit, failure.document, failure.check
