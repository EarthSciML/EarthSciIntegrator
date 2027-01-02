"""Gradients by the discrete adjoint (spec/adjoint.md)."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np

from ..errors import RunError, UnsupportedError
from ..host.driver import run, spec_of
from ..host.replay import clock_of_run
from ..host.results import ForwardRun
from ..operators.interface import InitialState
from ..plan import LoadedPlan
from ..problem import Problem, RunSpec
from .data import RecordGradient
from .equations import Wanted
from .objective import Asked, differentiated, functional_value
from .steps import require_parameters
from .stores import check_absent
from .sweep import Sweep

__all__ = ["Gradient", "RecordGradient", "gradient"]


@dataclass(frozen=True, kw_only=True, eq=False)
class Gradient:
    """The functional of a run and its derivatives."""

    functional: float
    u0: np.ndarray | None
    """With respect to the initial state, when `adjoint.wrt` asks for it."""
    p: np.ndarray | None
    """With respect to the parameters, NaN for those `adjoint.wrt` does not match, so that no
    number is read as a derivative that nobody asked for (spec/adjoint.md §6.1). `None` when it
    names none. The elements of the array parameters that `fields:` entries match are among
    them: `Problem.fields` says where."""
    forcing: Mapping[str, tuple[RecordGradient, ...]]
    """With respect to each data-fed parameter that a `forcing:` entry matches: one derivative for
    each record that the run could read, in the order of their times. Empty for a plan with
    `adjoint.output`, which has them written to Zarr stores as the sweep completes them."""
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
        The run configuration has no `adjoint`, or one that does not fit the problem, or a store
        of `adjoint.output` exists.
    UnsupportedError
        The run uses a construct whose adjoint this runtime does not implement. Nothing has
        run then.
    RunError
        The run failed, or a store could not be written.
    """
    problem = spec_of(plan).problem
    planned = starts_as_planned(problem, u0, p)
    made = prepare(plan, planned_start=planned)
    spec, asked = made.spec, made.asked
    names = [window.name for window in asked.windows]
    if (output := spec.config.gradient_output) is not None:
        check_absent(output, names)
    forward = run(spec, u0=u0, p=p)
    if forward.failure is not None:
        raise RunError(forward.failure.message)
    clock = clock_of_run(spec, forward.tape)
    cotangents, of_data = made.sweep.run(
        clock, forward.checkpoints, made.initial_state, stored=names
    )
    return Gradient(
        functional=functional_value(spec, forward),
        u0=np.array(cotangents.u) if asked.state else None,
        p=(
            np.where(asked.parameters, cotangents.p[: asked.parameters.size], np.nan)
            if asked.parameters.any()
            else None
        ),
        forcing={name: own for name, own in of_data.by_parameter().items() if name in names},
        run=forward,
    )


def starts_as_planned(problem: Problem, u0: np.ndarray | None, p: np.ndarray | None) -> bool:
    """Return whether a run started from the problem's own state and parameters, bit for bit."""
    return _same(u0, problem.u0) and _same(p, problem.p)


def _same(given: np.ndarray | None, planned: np.ndarray) -> bool:
    return given is None or np.array_equal(given, planned, equal_nan=True)


class Prepared(NamedTuple):
    """A run that keeps its history, with its reverse sweep."""

    spec: RunSpec
    sweep: Sweep
    asked: Asked
    initial_state: InitialState | None
    """The equations of the initial state, if what `adjoint.wrt` asks for has derivatives through
    them."""


def prepare(plan: LoadedPlan | RunSpec, *, planned_start: bool = True) -> Prepared:
    """Build the reverse sweep of a run for what its `adjoint.wrt` asks for.

    This raises for everything that `gradient` refuses before it runs anything. With
    `planned_start` the initial state is the one that the equations of the model give, so what
    these read has a derivative through it too (spec/adjoint.md §6.2).
    """
    spec = spec_of(plan)
    spec = spec_of(replace(spec, options=replace(spec.options, history=True)))
    problem, asked = spec.problem, differentiated(spec)
    names = {problem.param_names[i] for i in np.flatnonzero(asked.parameters).tolist()}
    names |= {name for name, (start, _) in problem.fields.items() if asked.parameters[start]}
    names |= {window.name for window in asked.windows}
    through = names & problem.initial_parameters if planned_start else set()
    initial_state = problem.initial_state if through else None
    has = frozenset() if initial_state is None else initial_state.differentiated
    if missing := sorted(through - has):
        raise UnsupportedError(
            f"the adjoint with respect to {missing[0]!r}, which the initial state depends on, "
            "without the derivatives of that"
        )
    # A plan has the products for all the windows of its problem together.
    windows = problem.windows if asked.windows else ()
    wanted = Wanted(problem.p.size, bool(asked.parameters.any()), windows)
    sweep = Sweep(spec, wanted)
    require_parameters(spec, asked.parameters)
    return Prepared(spec=spec, sweep=sweep, asked=asked, initial_state=initial_state)
