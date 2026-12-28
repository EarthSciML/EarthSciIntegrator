"""The macro steps of a run, cut where the host acts inside them.

A program call has the data of one epoch, so none can go past the start of the next. Nor does one
go past the time of a stream's record, which is written there. Such a time can be inside a macro
step when the schedule is a single leaf that lands on it.
"""

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .clock import LeafSteps, MacroSteps, RunClock
from .program.carry import MacroParts
from .program.context import BuildContext
from .program.switching import Switching
from .schedule import StepOptions


@dataclass(frozen=True, kw_only=True, eq=False)
class Parts:
    """The parts of a run's macro steps, in order. A macro step that is not cut is one part."""

    clock: RunClock
    """The run's times, with every part as a macro step of its own."""
    first: np.ndarray
    """int64[macro steps + 1]: the parts before each macro step, and their number."""
    rows: MacroParts | None
    """What a program is told of each part, as arrays over the parts of the run. `None` for a run
    whose macro steps cannot be cut."""

    def before(self, macro_step: int) -> int:
        """Return the number of parts before a macro step."""
        return macro_step if self.rows is None else int(self.first[macro_step])

    def begins_several(self, part: int) -> bool:
        """Whether a part is the first of a macro step that has more."""
        if self.rows is None:
            return False
        macro_step = self.completed(part)
        return bool(self.first[macro_step] == part and self.first[macro_step + 1] > part + 1)

    def completed(self, parts: int) -> int:
        """Return the macro steps that are completed after so many parts."""
        if self.rows is None:
            return parts
        return int(np.searchsorted(self.first, parts, side="right")) - 1

    def of_call(self, first: int, count: int, capacity: int) -> MacroParts | None:
        """Return `SegmentInputs.parts` for `count` parts from number `first`, padded."""
        if self.rows is None:
            return None

        def padded(rows: Any) -> Any:
            result = np.zeros(capacity, rows.dtype)
            result[:count] = rows[first : first + count]
            return result

        return MacroParts(*map(padded, self.rows))


def cut_into_parts(clock: RunClock, context: BuildContext) -> Parts:
    """Cut the macro steps of a run at `RunClock.cuts`, if `BuildContext.in_parts` holds."""
    if not context.in_parts:
        return Parts(clock=clock, first=np.arange(clock.macro.count + 1), rows=None)
    whole, cuts = clock.macro.bounds, clock.cuts
    bounds = np.union1d(whole, cuts)
    first = np.searchsorted(bounds, whole)
    count = bounds.size - 1
    macro = np.searchsorted(whole, bounds[:-1], side="right") - 1
    ends = np.isin(np.arange(count) + 1, first)
    leaves, taken = clock.leaves, np.zeros(count, int)
    if cuts.size > 0 and leaves:
        (leaf,) = leaves  # only a schedule of one leaf has such times
        leaves = (_cut(leaf, bounds, macro, clock.output_times, cuts),)
        taken = leaves[0].first_step[:-1] - leaf.first_step[macro]
    continues = np.append(False, ~ends[:-1])
    outputs = clock.output_times
    output_steps = np.where(
        clock.output_inside, np.searchsorted(bounds, outputs), first[clock.output_steps]
    )
    as_array: Any = np.asarray
    return Parts(
        clock=replace(
            clock,
            macro=MacroSteps(
                bounds=bounds, reasons=tuple(clock.macro.reasons[k] for k in macro.tolist())
            ),
            changes=np.empty(0),
            cuts=np.empty(0),
            stop_is_output=clock.stop_is_output & ~np.isin(clock.stops, cuts),
            leaves=leaves,
            output_steps=output_steps,
            output_ends=bounds[output_steps],
            output_inside=clock.output_inside & ~np.isin(outputs, cuts),
        ),
        first=first,
        rows=MacroParts(
            continues=as_array(continues),
            ends=as_array(ends),
            macro_dt=as_array((whole[1:] - whole[:-1])[macro]),
            taken=as_array(taken, np.int32),
            changes=as_array(np.isin(bounds[1:], clock.changes)),
            keeps_mode=as_array(continues & ~np.isin(bounds[:-1], _decisive_times(context))),
        ),
    )


def _decisive_times(context: BuildContext) -> np.ndarray:
    """Return the times at which data changes that a switching function of the root leaf reads."""
    root = context.config.schedule
    surfaces = Switching.of(root, context) if isinstance(root, StepOptions) else None
    read = [] if surfaces is None else [context.problem.forcing[i].times for i in surfaces.buffers]
    return np.concatenate([np.empty(0), *read])


def _cut(
    leaf: LeafSteps,
    bounds: np.ndarray,
    macro: np.ndarray,
    output_times: np.ndarray,
    cuts: np.ndarray,
) -> LeafSteps:
    """Return a leaf's steps with those of each part as an invocation of their own.

    An output at the end of a part is that of the call's state, and no longer a sample.
    """
    first_step = np.append(np.searchsorted(leaf.t, bounds[:-1]), leaf.t.size)
    sampled = leaf.output >= 0
    at_end = sampled & np.isin(output_times[leaf.output], cuts) if sampled.any() else sampled
    count = macro.size
    return replace(
        leaf,
        macro=np.arange(count),
        occurrence=np.zeros(count, int),
        t0=bounds[:-1],
        t1=bounds[1:],
        steps=np.diff(first_step),
        first_step=first_step,
        output=np.where(at_end, -1, leaf.output),
    )
