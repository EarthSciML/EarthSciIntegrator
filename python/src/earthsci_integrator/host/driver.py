"""The run loop: compile once, call the program, and act at the stops."""

from collections.abc import Sequence

import numpy as np

from ..errors import UnsupportedError
from ..numerics import require_64_bit
from ..plan import LoadedPlan
from ..problem import RunSpec
from .results import ForwardRun
from .tape import Tape


def run(
    plan: LoadedPlan | RunSpec,
    *,
    u0: np.ndarray | None = None,
    p: np.ndarray | None = None,
    saveat: Sequence[float] | None = None,
) -> ForwardRun:
    """Integrate a plan, or a run made by `build_run`, over its interval.

    Parameters
    ----------
    plan:
        What `load_plan` or `build_run` returns.
    u0, p:
        The initial state and the parameters. By default the problem's.
    saveat:
        The times at which to report the state, in place of the run's own.

    Returns
    -------
    ForwardRun
        The result. A run that fails returns too: `retcode` and `failure` say why, and the
        state is the one after the last completed macro step.
    """
    require_64_bit()
    raise UnsupportedError("running a schedule")


def replay(plan: LoadedPlan | RunSpec, tape: Tape) -> ForwardRun:
    """Repeat a run with the steps its tape records in place of the controllers' choices.

    A tape that does not fit the schedule raises `ReplayMismatchError`.
    """
    require_64_bit()
    raise UnsupportedError("replaying a tape")
