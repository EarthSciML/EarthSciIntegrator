"""The invocations of a run, in the order of its tape.

A walk of the schedule on the host finds every interval from the macro steps and the substeps.
Its arithmetic is that of the program, so the times are the program's, bit for bit.
"""

import math
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from itertools import pairwise
from typing import Any, NamedTuple

import jax
import numpy as np

from ..clock import MacroSteps, RunClock
from ..program.context import BuildContext
from ..program.limits import MACRO_STEP, ChosenBy
from ..program.records import IntervalRecords
from ..schedule import (
    EveryNode,
    MapNode,
    ScheduleNode,
    SequenceNode,
    SplitExplicitNode,
    StrangNode,
    SubcycleNode,
    children,
    walk,
)
from ..time_arithmetic import fires_in, midpoint, substep_bounds


class Substep(NamedTuple):
    """A substep that the run chose."""

    t: float
    end: float
    reason: str


class Planned(NamedTuple):
    """An invocation that the schedule makes, or a macro step, after those inside it."""

    path: str
    t: float
    dt: float
    macro: int
    node: ScheduleNode | None
    """`None` for the macro step itself."""
    number: int
    """The invocations of the node before this one, since the first of the macro steps."""
    end: float
    substeps: tuple[Substep, ...] = ()
    """Those of a `subcycle` node, equal ones too."""
    interval: float | None = None
    """The length of the interval of an `every` node's child, or `None` if it does not fire."""
    groups: tuple[int, ...] | None = None
    """For a `subcycle` node with a `group` or a `tolerance`, how many of the substeps are each
    group's. They follow one another in the order of the groups."""
    group: int | None = None
    """The group that the node is in, if it is in one."""
    eval_time: float | None = None
    """The time at which a map is evaluated, if it is not the start of its interval."""


type Substeps = Callable[[SubcycleNode, int, float, float], Sequence[Substep]]
"""From a `subcycle` node that chooses its substeps, the number of an invocation and its
interval to the substeps."""


class Walk:
    """Walks over macro steps `first` and following ones."""

    def __init__(
        self,
        context: BuildContext,
        first: int,
        macro: MacroSteps,
        substeps: Substeps,
        fired: np.ndarray,
    ) -> None:
        """`macro` holds the walked macro steps only, and `fired` is the first checkpoint's."""
        self._context, self._first, self._macro = context, first, macro
        self._substeps = substeps
        self._fired = dict(zip(context.every_numbers, fired.tolist(), strict=True))
        self._before = Counter[str]()
        self._group: int | None = None

    def __iter__(self) -> Iterator[Planned]:
        root, after = self._context.config.schedule, self._context.config.step.after
        for k, (t0, t1) in enumerate(pairwise(self._macro.bounds.tolist()), self._first):
            self._k, self._occurrences = k, Counter[str]()
            yield from self._staged(root, after, t0, t1, t1 - t0, -math.inf)
            yield Planned(str(k), t0, t1 - t0, k, None, 0, t1)

    def _planned(
        self, node: ScheduleNode, t: float, dt: float, end: float, **details: Any
    ) -> Planned:
        occurrence = self._occurrences[node.id]
        path = f"{self._k}/{node.id}" + (f"#{occurrence}" if occurrence else "")
        number = self._before[node.id]
        self._occurrences[node.id] += 1
        self._before[node.id] += 1
        planned = Planned(path, t, dt, self._k, node, number, end, group=self._group)
        return planned._replace(**details)

    def _staged(
        self, node: ScheduleNode, after: str | None, t0: float, t1: float, dt: float, floor: float
    ) -> Iterator[Planned]:
        """Walk a node over [t0, t1], its children up to `after` at `t0`.

        Those are leading solves and maps, whose records have the length `dt`.
        """
        if after is None:
            yield from self._enter(node, t0, t1, floor)
            return
        below = children(node)
        first = [child.id for child in below].index(after) + 1
        for child in below[:first]:
            yield self._planned(child, t0, dt, t0, **_evaluated(child, t0, floor))
        for child in below[first:]:
            yield from self._enter(child, t0, t1, floor)

    def _enter(self, node: ScheduleNode, t0: float, t1: float, floor: float) -> Iterator[Planned]:
        """Walk a node over [t0, t1]. A map is evaluated no earlier than at `floor`."""
        match node:
            case SequenceNode():
                for child in node.children:
                    yield from self._enter(child, t0, t1, floor)
            case StrangNode():
                middle = float(midpoint(np, t0, t1))
                *halves, whole = node.children
                for child in halves:
                    yield from self._enter(child, t0, middle, floor)
                yield from self._enter(whole, t0, t1, floor)
                for child in reversed(halves):
                    yield from self._enter(child, middle, t1, floor)
            case SplitExplicitNode():
                return
            case EveryNode():
                interval = None
                if fires_in(np, node.period, node.phase, t0, t1):
                    start = self._fired[node.id]
                    yield from self._enter(node.child, start, t1, max(floor, t0))
                    self._fired[node.id], interval = t1, t1 - start
                yield self._planned(node, t0, t1 - t0, t1, interval=interval)
            case SubcycleNode():
                yield from self._subcycle(node, t0, t1, floor)
            case _:
                yield self._planned(node, t0, t1 - t0, t1, **_evaluated(node, t0, floor))

    def _subcycle(
        self, node: SubcycleNode, t0: float, t1: float, floor: float
    ) -> Iterator[Planned]:
        if node.group:
            counts, every = [], list[Substep]()
            invocation, groups = self._before[node.id], self._context.groups[node.id].frame.count
            for group in range(groups):
                self._group = group
                own = self._substeps(node, invocation * groups + group, t0, t1)
                yield from self._over(node, own, floor)
                counts.append(len(own))
                every += own
            self._group = None
            yield self._planned(node, t0, t1 - t0, t1, substeps=tuple(every), groups=tuple(counts))
            return
        if node.n is not None:
            starts, ends = substep_bounds(np, t0, t1, node.n, np.arange(node.n))
            substeps = tuple(
                Substep(t, end, "") for t, end in zip(starts.tolist(), ends.tolist(), strict=True)
            )
        else:
            substeps = tuple(self._substeps(node, self._before[node.id], t0, t1))
        yield from self._over(node, substeps, floor)
        one = None if node.tolerance is None else (len(substeps),)
        yield self._planned(node, t0, t1 - t0, t1, substeps=substeps, groups=one)

    def _over(
        self, node: SubcycleNode, substeps: Sequence[Substep], floor: float
    ) -> Iterator[Planned]:
        """Walk the child of a `subcycle` node over some substeps."""
        for i, (t, end, _) in enumerate(substeps):
            stamp = end - t
            if node.tolerance is not None and i % 2 == 0 and i + 1 < len(substeps):
                # The leading nodes ran before the first of two halves was known to be one.
                stamp = substeps[i + 1].end - t
            yield from self._staged(node.child, node.after, t, end, stamp, floor)


def _evaluated(node: ScheduleNode, t: float, floor: float) -> dict[str, float]:
    """Return the details of an invocation of a node at `t`."""
    return {"eval_time": floor} if isinstance(node, MapNode) and floor > t else {}


class Chosen:
    """The macro steps and the substeps that a program chose."""

    def __init__(self, records: IntervalRecords, context: BuildContext, start: float) -> None:
        """`records` are those since the time `start`."""
        self._numbers, step = context.node_numbers, context.config.step
        self._reasons = {
            node.id: _reasons(node)
            for node in walk(context.config.schedule)
            if isinstance(node, SubcycleNode) and node.n is None
        }
        self._records = jax.tree.map(np.asarray, records)
        own = self._records.node == MACRO_STEP
        names = ChosenBy(step.limits, "tstop").names
        self.macro = MacroSteps(
            bounds=np.concatenate([[start], self._records.end[own]]),
            reasons=tuple(names[i] for i in self._records.reason[own].tolist()),
        )
        self._rows: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for node_id in self._reasons:
            rows = np.flatnonzero(self._records.node == self._numbers[node_id])
            ends = np.flatnonzero(self._records.last[rows]) + 1
            self._rows[node_id] = rows, np.concatenate([[0], ends])

    def substeps(self, node: SubcycleNode, number: int) -> list[Substep]:
        """Return the substeps of invocation `number` of a node. In a node with groups every group
        counts as one."""
        rows, ends = self._rows[node.id]
        own, records = rows[ends[number] : ends[number + 1]], self._records
        names = self._reasons[node.id]
        return [
            Substep(t, end, names[reason])
            for t, end, reason in zip(
                records.t[own].tolist(),
                records.end[own].tolist(),
                records.reason[own].tolist(),
                strict=True,
            )
        ]


def _reasons(node: SubcycleNode) -> tuple[str, ...]:
    otherwise = "remaining" if node.tolerance is None else "tolerance"
    return ChosenBy(node.limits, otherwise).names


def walk_of(
    clock: RunClock,
    context: BuildContext,
    intervals: IntervalRecords,
    first: int,
    last: int,
    start: float,
    fired: np.ndarray,
) -> tuple[Walk, MacroSteps]:
    """Return the walk over macro steps `first` to `last - 1` of a run, and those steps.

    The substeps are those of `clock`, or those in `intervals`, which the program recorded
    since the checkpoint at the time `start` with the firings `fired`.
    """
    chosen = Chosen(intervals, context, start)
    macro = chosen.macro
    if not context.has_limited_steps:
        bounds, reasons = clock.macro.bounds, clock.macro.reasons
        macro = MacroSteps(bounds=bounds[first : last + 1], reasons=reasons[first:last])
    tables = {steps.node: steps for steps in clock.subcycles}
    before = {node_id: steps.within(first, last)[0].start for node_id, steps in tables.items()}

    def substeps(node: SubcycleNode, number: int, t0: float, t1: float) -> Sequence[Substep]:
        if node.id not in tables:
            return chosen.substeps(node, number)
        steps, invocation = tables[node.id], before[node.id] + number
        rows = slice(*steps.first_step[invocation : invocation + 2])
        starts = steps.t[rows].tolist()
        ends = [*starts[1:], t1]
        return [Substep(t, end, "") for t, end in zip(starts, ends, strict=True)]

    return Walk(context, first, macro, substeps, fired), macro
