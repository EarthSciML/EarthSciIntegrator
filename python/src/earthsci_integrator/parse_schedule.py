"""Run configurations from JSON to `schedule.RunConfig`."""

from collections.abc import Mapping, Sequence
from typing import Any

from .errors import UnsupportedError
from .numerics import require_64_bit
from .problem import Problem, RunOptions, RunSpec
from .schedule import RunConfig, ScheduleNode


def parse_node(
    raw: Mapping[str, Any], path: str = "root", parameters: Mapping[str, float] | None = None
) -> ScheduleNode:
    """Return the schedule node a JSON object describes, with every child.

    `path` is the node's path from the root (spec/plan.md §7.1), which is its id when it
    gives none. `parameters` are the values that durations may name. Options left out
    take the defaults of spec/plan.md §7.1. Every kind of node is accepted, supported or
    not. A malformed node raises `ConfigError` naming its path and key.
    """
    raise UnsupportedError("parsing a schedule node")


def parse_run_config(raw: Mapping[str, Any], problem: Problem) -> RunConfig:
    """Return the resolved form of a run configuration for a hand-written problem.

    The document is validated against the run-config schema, and its `esm_integrator` must
    be `SPEC_VERSION`. What the planner would choose from the model's structure is chosen
    by the rules the specification gives for hand-written problems (spec/run-config.md
    §4.2). A `"auto"` schedule raises `UnsupportedError`.
    """
    raise UnsupportedError("parsing a run configuration")


def require_supported(config: RunConfig) -> None:
    """Raise `UnsupportedError` for the first construct this runtime cannot run.

    Nodes are checked in tree order, then the macro step, then the other settings. One
    table in this module says what is supported.
    """
    raise UnsupportedError("checking a run configuration")


def build_run(
    problem: Problem,
    run_config: Mapping[str, Any],
    tspan: tuple[float, float] | None = None,
    *,
    saveat: Sequence[float] | None = None,
    options: RunOptions | None = None,
) -> RunSpec:
    """Return a run of a hand-written problem, ready for `run`.

    Parameters
    ----------
    problem:
        What `toy_problem` returns, or a `Problem` made by the caller.
    run_config:
        A run configuration as parsed from JSON.
    tspan:
        The run interval in seconds. By default the run configuration's `time`, else the
        problem's interval.
    saveat:
        The times at which to report the state. Times outside (t0, t_f] are dropped, and
        the rest are sorted and made unique. By default the end of the interval alone.
    options:
        Options of this runtime.

    Raises
    ------
    ConfigError
        The run configuration is malformed, or JAX's 64-bit mode is off.
    UnsupportedError
        The run configuration asks for something this runtime does not implement.
    """
    require_64_bit()
    raise UnsupportedError("building a run from a run configuration")
