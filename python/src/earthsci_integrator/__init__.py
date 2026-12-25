"""Time integration of EarthSciML models on one device, compiled with JAX.

`load_plan` and `run` integrate a plan. `toy_problem` and `build_run` do the same for the
hand-written problems of the specification. JAX's 64-bit mode must be on.
"""

from .adjoint import Gradient, gradient
from .errors import (
    ConfigError,
    IntegratorError,
    PlannerRefusal,
    ReplayMismatchError,
    RunError,
    UnsupportedError,
)
from .host.driver import run
from .host.replay import Spans, replay
from .host.results import Checkpoint, Failure, ForwardRun, Recovery
from .host.tape import Tape
from .operators.toy import toy_problem
from .parse_schedule import build_run
from .plan import LoadedPlan, load_plan
from .problem import Capacities, DataOptions, Problem, RunOptions, RunSpec
from .version import SPEC_VERSION

__all__ = [
    "SPEC_VERSION",
    "Capacities",
    "Checkpoint",
    "ConfigError",
    "DataOptions",
    "Failure",
    "ForwardRun",
    "Gradient",
    "IntegratorError",
    "LoadedPlan",
    "PlannerRefusal",
    "Problem",
    "Recovery",
    "ReplayMismatchError",
    "RunError",
    "RunOptions",
    "RunSpec",
    "Spans",
    "Tape",
    "UnsupportedError",
    "build_run",
    "gradient",
    "load_plan",
    "replay",
    "run",
    "toy_problem",
]
