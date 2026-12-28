"""Gradients by the discrete adjoint (spec/adjoint.md)."""

from dataclasses import dataclass, replace

import numpy as np

from ..errors import RunError, UnsupportedError
from ..host.driver import run, spec_of
from ..host.replay import clock_of_run
from ..host.results import ForwardRun
from ..plan import LoadedPlan
from ..problem import RunSpec
from .objective import adjoint_of, differentiated, functional_value
from .steps import require_parameters
from .sweep import Sweep

__all__ = ["Gradient", "gradient"]


@dataclass(frozen=True, kw_only=True, eq=False)
class Gradient:
    """The functional of a run and its derivatives."""

    functional: float
    u0: np.ndarray | None
    """With respect to the initial state, when `adjoint.wrt` asks for it."""
    p: np.ndarray | None
    """With respect to the parameters, NaN for those `adjoint.wrt` does not match, so that no
    number is read as a derivative that nobody asked for (spec/adjoint.md §6.1). `None` when it
    names none."""
    run: ForwardRun
    """The run that was differentiated, with its tape and its checkpoints."""


def gradient(
    plan: LoadedPlan | RunSpec, *, u0: np.ndarray | None = None, p: np.ndarray | None = None
) -> Gradient:
    """Return the gradient of the functional the run configuration's `adjoint` names.

    The derivative is that of the discrete run with its step sizes, its clips and its maps'
    decisions held as they were (spec/adjoint.md §2.2).

    Parameters
    ----------
    plan:
        What `load_plan` or `build_run` returns.
    u0, p:
        The initial state and the parameters. By default the problem's.

    Raises
    ------
    ConfigError
        The run configuration has no `adjoint`, or one that does not fit the problem.
    UnsupportedError
        The run uses a construct whose adjoint this runtime does not implement. Nothing has
        run then.
    RunError
        The run failed.
    """
    problem = spec_of(plan).problem
    planned = _same(u0, problem.u0) and _same(p, problem.p)
    spec, sweep, wants_state, parameters = prepare(plan, planned_start=planned)
    forward = run(spec, u0=u0, p=p)
    if forward.failure is not None:
        raise RunError(forward.failure.message)
    clock = clock_of_run(spec, forward.tape)
    made = sweep.run(clock, forward.checkpoints)
    return Gradient(
        functional=functional_value(spec, forward),
        u0=np.array(made.u) if wants_state else None,
        p=np.where(parameters, made.p, np.nan) if parameters.any() else None,
        run=forward,
    )


def _same(given: np.ndarray | None, planned: np.ndarray) -> bool:
    return given is None or np.array_equal(given, planned, equal_nan=True)


def prepare(
    plan: LoadedPlan | RunSpec, *, planned_start: bool = True
) -> tuple[RunSpec, Sweep, bool, np.ndarray]:
    """Return a run that keeps its history, its reverse sweep, and what `adjoint.wrt` asks for.

    This raises for everything that `gradient` refuses before it runs anything. With
    `planned_start` the initial state is the one that the equations of the model give, so a
    parameter that these read has a derivative through it too (spec/adjoint.md §6.2).
    """
    spec = spec_of(plan)
    adjoint = adjoint_of(spec)
    spec = spec_of(replace(spec, options=replace(spec.options, history=True)))
    wants_state, parameters = differentiated(adjoint, spec.problem)
    if planned_start:
        for name, wanted in zip(spec.problem.param_names, parameters, strict=True):
            if wanted and name in spec.problem.initial_parameters:
                raise UnsupportedError(
                    f"the adjoint with respect to {name!r}, which the initial state depends on"
                )
    sweep = Sweep(spec, bool(parameters.any()))
    require_parameters(spec, parameters)
    return spec, sweep, wants_state, parameters
