"""The host's side of time: macro steps, stops, and the steps of fixed-step leaves.

Everything here is NumPy. Nothing depends on the state, so all of it is known before the
first program call. It applies to runs with a fixed macro step.
"""

from dataclasses import dataclass

import numpy as np

from .errors import UnsupportedError
from .operators.interface import Forcing
from .problem import RunSpec
from .program.carry import SegmentInputs
from .program.context import BuildContext


@dataclass(frozen=True, kw_only=True, eq=False)
class MacroSteps:
    """The macro steps of a run."""

    bounds: np.ndarray
    """f64[N + 1]: the boundaries, from t0 to t_f."""
    reasons: tuple[str, ...]
    """Why each step has its size: `"step.dt"`, or `"tstop"` for a shortened last step."""


@dataclass(frozen=True, kw_only=True, eq=False)
class LeafSteps:
    """Every step of one leaf in a run, in execution order.

    The first group of arrays has one entry per invocation, the second one per step.
    """

    node: str
    """The leaf's id."""
    macro: np.ndarray
    """int64: the macro step of each invocation."""
    occurrence: np.ndarray
    """int64: the invocations of the leaf before it in the same macro step."""
    t0: np.ndarray
    """f64: the start of the invocation's interval."""
    t1: np.ndarray
    """f64: its end."""
    steps: np.ndarray
    """int64: the number of steps in the invocation."""

    t: np.ndarray
    """f64: the start of each step."""
    h: np.ndarray
    """f64: its size, as recorded on the tape."""
    computed: np.ndarray
    """bool: false for a stop step too short to compute, whose table row has size 0."""
    stage_t: np.ndarray
    """f64[steps, stages]: the time of each stage."""
    output: np.ndarray
    """int64: the position in `RunSpec.output_times` of the output that falls on the end
    of the step, inside a macro step, or -1."""


@dataclass(frozen=True, kw_only=True, eq=False)
class RunClock:
    """All the times of a run."""

    macro: MacroSteps
    leaves: tuple[LeafSteps, ...]
    """Indexed by `BuildContext.table_numbers`."""
    fires: np.ndarray
    """bool[macro steps, `every` nodes]."""
    output_steps: np.ndarray
    """int64: for each output time, the macro steps completed when it is reached. An
    output inside a macro step has the number completed at the end of that step."""


def stop_times(spec: RunSpec) -> np.ndarray:
    """Return every tstop of a run, ascending and unique, ending with t_f.

    They are the times that `step.hit` names and the multiples of `hit_multiples`
    (spec/run-config.md §5).
    """
    raise UnsupportedError("the stops of a run")


def macro_steps(t0: float, tf: float, dt: float, stops: np.ndarray) -> MacroSteps:
    """Return the macro steps of a fixed `step.dt` (spec/run-config.md §5).

    Boundary k is `t0 + k * dt`, or the stop within the landing tolerance of it. The stop
    rule decides which step is the last, and that one ends at `tf`.
    """
    raise UnsupportedError("the macro steps of a run")


def build_clock(spec: RunSpec, context: BuildContext) -> RunClock:
    """Walk the schedule over the whole run and return its times.

    Inside an invocation each step ends at its start plus its size, added up as the host
    runtimes do, and the steps that reach a stop end at the stop. The macro-step
    boundaries are products instead (`macro_steps`).
    """
    raise UnsupportedError("the times of a run")


def segment_inputs(
    clock: RunClock,
    context: BuildContext,
    first: int,
    count: int,
    *,
    capacity: int,
    forcing: tuple[Forcing, Forcing] = ((), ()),
) -> SegmentInputs:
    """Return the inputs for `count` macro steps from number `first`, padded.

    The result has the same shapes for every segment of a run, so one program serves all.
    """
    raise UnsupportedError("the inputs of a segment")


def fixed_step_rhs_calls(clock: RunClock, context: BuildContext, macro_count: int) -> int:
    """Return the right-hand-side calls that the first `macro_count` macro steps count.

    The count is what a host runtime reports. A first stage that may reuse the previous
    step's last evaluation is not counted (spec/methods.md §3.3), although the program
    evaluates it again.
    """
    raise UnsupportedError("counting right-hand-side calls")
