"""The tape: what a run did, node by node (spec/tape.md)."""

import json
import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from itertools import pairwise
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from ..clock import RunClock
from ..errors import ConfigError, UnsupportedError
from ..program.context import BuildContext
from ..program.records import ClipRecords, IntervalRecords, SolutionRecords, StepRecords
from ..schedule import EveryNode, MapNode, SolveNode, StepOptions, SubcycleNode
from .walk import Planned, walk_of

if TYPE_CHECKING:
    from .results import Checkpoint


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
    """For a node with a `group` or a `tolerance`, the substeps of each group. Their sum is `n`, and
    without `group` there is one. The records of a group precede those of the next."""
    substeps: tuple[tuple[float, float, str], ...] = ()
    """The start and the size of each substep that `limits` or `tolerance` chose, and what gave
    it its size: a limit, or `"remaining"` for the rest of the interval. Under a tolerance it
    is `"tolerance"`. Empty for a node of equal substeps, whose sizes follow from `n`."""


@dataclass(frozen=True, kw_only=True)
class EveryRecord(Invocation):
    """An invocation of an `every` node, after the records of its child if it fired."""

    fired: bool
    interval: float | None = None
    """The length of the interval that its child ran over, or `None` if it did not run."""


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


type TapeRecord = LeafRecord | SubcycleRecord | EveryRecord | MapRecord | SolveRecord | MacroRecord


@dataclass(frozen=True)
class Tape:
    """The records of a run in execution order."""

    records: tuple[TapeRecord, ...]


class Recorded(NamedTuple):
    """What the program recorded over some macro steps, as NumPy arrays."""

    steps: StepRecords
    """In execution order, with `invocation` counting from the first of the macro steps."""
    clips: ClipRecords
    """With `step` the row in `steps`, or in `RunClock.leaves` for a leaf that has a table."""
    intervals: IntervalRecords
    masks: tuple[np.ndarray, ...]
    """[invocations, decisions]: indexed as `Records.masks`."""
    solutions: tuple[SolutionRecords, ...]
    """Indexed as `Records.solutions`."""


@dataclass(frozen=True, eq=False)
class _Steps:
    """The steps of one leaf, in execution order."""

    first: np.ndarray
    """int64[invocations + 1]: the row of each invocation's first step, and the end."""
    t: np.ndarray
    h: np.ndarray
    rejected: np.ndarray
    """int64: the attempts rejected before each step."""
    clips: Mapping[int, tuple[int, ...]]
    """For each row that clipped, the states it clipped."""


def _steps_by_leaf(
    clock: RunClock, context: BuildContext, recorded: Recorded, first: int, last: int
) -> dict[str, _Steps]:
    """Return the steps of each leaf: the clock's, or those the program recorded."""
    steps = {}
    program, clips = recorded.steps, recorded.clips
    states = np.unpackbits(clips.states, axis=1)

    def clips_of(node_id: str) -> dict[int, tuple[int, ...]]:
        own = np.flatnonzero(clips.leaf == context.leaf_numbers[node_id])
        return {int(clips.step[i]): tuple(np.flatnonzero(states[i]).tolist()) for i in own}

    for leaf in clock.leaves:
        calls, _ = leaf.within(first, last)
        rows = leaf.first_step[calls.start : calls.stop + 1]
        rejected = np.broadcast_to(0, leaf.t.shape)
        steps[leaf.node] = _Steps(rows, leaf.t, leaf.h, rejected, clips_of(leaf.node))
    for node_id in context.recorded_leaves:
        own = np.flatnonzero(program.leaf == context.leaf_numbers[node_id])
        # Every invocation has a step, so the last record names the last one.
        counts = np.bincount(program.invocation[own])
        steps[node_id] = _Steps(
            np.concatenate([[0], np.cumsum(counts)]),
            np.asarray(program.t)[own],
            np.asarray(program.h)[own],
            np.asarray(program.rejected)[own],
            {int(np.searchsorted(own, row)): clip for row, clip in clips_of(node_id).items()},
        )
    return steps


def make_tape(
    clock: RunClock, context: BuildContext, recorded: Recorded, start: "Checkpoint", last: int
) -> Tape:
    """Return the tape of the macro steps from the checkpoint `start` to `last - 1` of a run.

    The clock has every step that the host computed, and `recorded` the others and the
    decisions of maps. When a single leaf chooses the macro steps, each of its accepted steps
    is one on the tape (spec/run-config.md §5), although the program takes them all in one
    invocation.
    """
    first = start.macro_index
    leaves = _steps_by_leaf(clock, context, recorded, first, last)
    maps = {node_id: recorded.masks[i] for i, node_id in enumerate(context.decisions)}
    walk, macro = walk_of(clock, context, recorded.intervals, first, last, start.t, start.fired)
    records: list[TapeRecord] = []
    for planned in walk:
        path, t, dt, k, node, number = planned[:6]
        match node:
            case None:
                reason = macro.reasons[k - first]
                records.append(MacroRecord(path=path, t=t, dt=dt, reason=reason))
            case MapNode():
                mask = tuple(maps[node.id][number].tolist()) if node.id in maps else ()
                records.append(
                    MapRecord(path=path, t=t, dt=dt, mask=mask, eval_time=planned.eval_time)
                )
            case SubcycleNode():
                chosen = planned.substeps if node.n is None else ()
                substeps = tuple((t, end - t, reason) for t, end, reason in chosen)
                n = len(planned.substeps)
                records.append(
                    SubcycleRecord(
                        path=path, t=t, dt=dt, n=n, groups=planned.groups, substeps=substeps
                    )
                )
            case EveryNode():
                interval = planned.interval
                fired = interval is not None
                records.append(EveryRecord(path=path, t=t, dt=dt, fired=fired, interval=interval))
            case SolveNode():
                solutions = recorded.solutions[context.solve_numbers[node.id]]
                records.append(_solve_record(context, solutions, planned))
            case StepOptions() if chooses_macro_steps(context):
                records.extend(_one_macro_step_each(leaves[node.id], node.id, clock))
                break
            case StepOptions():
                leaf = leaves[node.id]
                rows = slice(leaf.first[number], leaf.first[number + 1])
                records.append(_leaf_record(leaf, rows, path, t, dt))
            case _:
                raise UnsupportedError("the tape of a node of this kind", node.id)
    return Tape(tuple(records))


def _solve_record(
    context: BuildContext, solutions: SolutionRecords, planned: Planned
) -> SolveRecord:
    node, row = planned.node, planned.number
    assert isinstance(node, SolveNode)
    size, first = solutions.z.shape[1], 0
    own, model = context.owner(node.id), context.problem
    # A record names elements of the unknowns of the whole model, and a group has some of them.
    places = np.arange(model.layout.size)
    if (frame := own.problem.frame) is not None and planned.group is not None:
        places = frame.positions(planned.group)
    active = np.unpackbits(np.asarray(solutions.active[row]), axis=1, count=size)
    sets = {}
    for state in own.states(node):
        elements = places[state.offset : state.offset + state.size]
        elements = elements - model.layout.positions(state.name)[0]
        found = (elements[x[first : first + state.size] != 0].tolist() for x in active)
        lower, upper, degenerate = map(tuple, found)
        if lower or upper:
            sets[state.name] = ActiveSet(lower=lower, upper=upper, degenerate=degenerate)
        first += state.size
    return SolveRecord(
        path=planned.path,
        t=planned.t,
        dt=planned.dt,
        z=tuple(solutions.z[row].tolist()),
        iterations=int(solutions.iterations[row]),
        recover=node.recovery_actions[: int(solutions.actions[row])],
        active=sets,
        last_pass=tuple(solutions.last_pass[row].tolist()),
    )


def _leaf_record(leaf: _Steps, rows: slice, path: str, t: float, dt: float) -> LeafRecord:
    steps = tuple(zip(leaf.t[rows].tolist(), leaf.h[rows].tolist(), strict=True))
    return LeafRecord(
        path=path,
        t=t,
        dt=dt,
        steps=steps,
        accepted=len(steps),
        rejected=int(leaf.rejected[rows].sum()),
        retcode="Success",
        clips=tuple(
            (row - int(rows.start), leaf.clips[row])
            for row in range(rows.start, rows.stop)
            if row in leaf.clips
        ),
    )


def chooses_macro_steps(context: BuildContext) -> bool:
    """Whether the accepted steps of a single leaf are the macro steps of the run."""
    step = context.config.step
    return step.dt is None and not step.limits


STEP_CONTROL = "control"
"""The reason for a macro step that the error control of a single leaf chose."""


def _one_macro_step_each(leaf: _Steps, node_id: str, clock: RunClock) -> Iterator[TapeRecord]:
    """Yield the records of each accepted step of a run's only leaf as a macro step."""
    bounds = [*leaf.t.tolist(), float(clock.macro.bounds[-1])]
    lands = np.isin(bounds[1:], clock.stops)
    for k, (t, end) in enumerate(pairwise(bounds)):
        yield _leaf_record(leaf, slice(k, k + 1), f"{k}/{node_id}", t, end - t)
        reason = "tstop" if lands[k] else STEP_CONTROL
        yield MacroRecord(path=str(k), t=t, dt=end - t, reason=reason)


def write_tape(tape: Tape, path: str | PathLike[str]) -> None:
    """Write a tape as JSON Lines (spec/tape.md §5).

    Numbers are written so that reading them back gives the same bits.
    """
    lines = (json.dumps(_to_json(record), allow_nan=False) + "\n" for record in tape.records)
    Path(path).write_text("".join(lines), encoding="utf-8")


def read_tape(path: str | PathLike[str]) -> Tape:
    """Read a tape written by any of the runtimes."""
    records = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                records.append(_from_json(json.loads(line)))
            except (KeyError, TypeError, ValueError) as error:
                raise ConfigError(f"{path}, line {number}: not a tape record: {error!r}") from error
    return Tape(tuple(records))


_NOT_FINITE = {"NaN": math.nan, "Infinity": math.inf, "-Infinity": -math.inf}


def _number(x: float) -> float | str:
    """Return a number as JSON holds it: one that is not finite is a string."""
    if math.isfinite(x):
        return x
    return "NaN" if math.isnan(x) else "Infinity" if x > 0 else "-Infinity"


def _float(raw: float | str) -> float:
    return _NOT_FINITE[raw] if isinstance(raw, str) else float(raw)


def _to_json(record: TapeRecord) -> dict[str, Any]:
    """Return a record's JSON object. What spec/tape.md §2 omits when empty is left out."""
    names = {
        LeafRecord: "leaf",
        SubcycleRecord: "subcycle",
        EveryRecord: "every",
        MapRecord: "map",
        SolveRecord: "solve",
        MacroRecord: "macro",
    }
    raw: dict[str, Any] = {
        "path": record.path,
        "node": names[type(record)],
        "t": _number(record.t),
        "dt": _number(record.dt),
    }
    match record:
        case LeafRecord():
            raw["steps"] = [[_number(t), _number(h)] for t, h in record.steps]
            raw |= {
                "accepted": record.accepted,
                "rejected": record.rejected,
                "retcode": record.retcode,
            }
            if record.clips:
                raw["clips"] = record.clips
        case SubcycleRecord():
            raw["n"] = record.n
            if record.groups is not None:
                raw["groups"] = record.groups
            if record.substeps:
                raw["substeps"] = [[_number(t), _number(h), why] for t, h, why in record.substeps]
        case EveryRecord():
            raw["fired"] = record.fired
            if record.interval is not None:
                raw["interval"] = _number(record.interval)
        case MapRecord():
            raw["mask"] = record.mask
            if record.eval_time is not None:
                raw["eval_time"] = _number(record.eval_time)
        case SolveRecord():
            raw |= {
                "z": [_number(z) for z in record.z],
                "iterations": record.iterations,
                "recover": record.recover,
            }
            active = {
                name: {bound: elements for bound, elements in vars(found).items() if elements}
                for name, found in record.active.items()
            }
            if active := {name: bounds for name, bounds in active.items() if bounds}:
                raw["active"] = active
            if record.last_pass:
                raw["last_pass"] = [_number(value) for value in record.last_pass]
        case MacroRecord():
            raw["reason"] = record.reason
    return raw


def _from_json(raw: Mapping[str, Any]) -> TapeRecord:
    if raw.get("cells") is not None or raw.get("shards") is not None:
        raise UnsupportedError("a tape with records per cell or per shard")
    path, t, dt = raw["path"], _float(raw["t"]), _float(raw["dt"])
    match raw["node"]:
        case "leaf":
            return LeafRecord(
                path=path,
                t=t,
                dt=dt,
                steps=tuple((_float(start), _float(size)) for start, size in raw["steps"]),
                accepted=raw["accepted"],
                rejected=raw["rejected"],
                retcode=raw["retcode"],
                clips=tuple((step, tuple(states)) for step, states in raw.get("clips", ())),
            )
        case "subcycle":
            groups = raw.get("groups")
            return SubcycleRecord(
                path=path,
                t=t,
                dt=dt,
                n=raw["n"],
                groups=None if groups is None else tuple(groups),
                substeps=tuple(
                    (_float(start), _float(size), why)
                    for start, size, why in raw.get("substeps", ())
                ),
            )
        case "every":
            interval = raw.get("interval")
            return EveryRecord(
                path=path,
                t=t,
                dt=dt,
                fired=raw["fired"],
                interval=None if interval is None else _float(interval),
            )
        case "map":
            time = raw.get("eval_time")
            return MapRecord(
                path=path,
                t=t,
                dt=dt,
                mask=tuple(map(int, raw["mask"])),
                eval_time=None if time is None else _float(time),
            )
        case "solve":
            return SolveRecord(
                path=path,
                t=t,
                dt=dt,
                z=tuple(map(_float, raw["z"])),
                iterations=raw["iterations"],
                recover=tuple(raw["recover"]),
                active={
                    name: ActiveSet(**{bound: tuple(elements) for bound, elements in found.items()})
                    for name, found in raw.get("active", {}).items()
                },
                last_pass=tuple(map(_float, raw.get("last_pass", ()))),
            )
        case "macro":
            return MacroRecord(path=path, t=t, dt=dt, reason=raw["reason"])
        case other:
            raise ValueError(f"unknown node {other!r}")
