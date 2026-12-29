"""What an adjoint run differentiates, and with respect to what."""

from dataclasses import dataclass
from math import prod

import numpy as np

from ..errors import ConfigError, RunError
from ..host.results import ForwardRun
from ..operators.interface import DataWindow
from ..problem import RunSpec
from ..program.integrands import Integrand
from ..schedule import Adjoint, MapNode, SolveNode, StepOptions, matches, walk


def adjoint_of(spec: RunSpec) -> Adjoint:
    """Return the `adjoint` of a run's configuration, or raise `ConfigError` if it has none."""
    if spec.config.adjoint is None:
        raise ConfigError(
            "the run configuration has no adjoint, which names the functional (a plan keeps it "
            "only with output streams, and otherwise load_plan takes it)"
        )
    return spec.config.adjoint


@dataclass(frozen=True)
class Asked:
    """What `adjoint.wrt` asks for."""

    state: bool
    """The initial state."""
    parameters: np.ndarray
    """bool: for each parameter of the run."""
    windows: tuple[DataWindow, ...]
    """Those of the problem's data."""


def differentiated(spec: RunSpec) -> Asked:
    """Return what `wrt` asks for.

    `params:numeric` is every scalar parameter, and in a pattern a `*` stands for any characters
    (spec/run-config.md §7.2). Neither asks for a parameter that `bind_dt` sets, and its name
    alone is refused, because it is a constant of the tape (spec/adjoint.md §5.8).
    """
    problem = spec.problem
    names = problem.param_names
    bound = {
        name
        for node in walk(spec.config.schedule)
        if isinstance(node, StepOptions | MapNode | SolveNode)
        for name in node.bind_dt
    }
    of_fields = np.zeros(len(names), bool)
    for start, shape in problem.fields.values():
        of_fields[start : start + prod(shape)] = True
    free = np.array([name not in bound for name in names], bool)
    state, chosen, windows = False, np.zeros(len(names), bool), set()
    for entry in adjoint_of(spec).wrt:
        kind, _, pattern = entry.partition(":")
        if entry == "u0":
            state = True
        elif kind == "fields":
            found = [place for name, place in problem.fields.items() if matches(pattern, name)]
            if not found:
                raise ConfigError(
                    f"adjoint.wrt: {entry!r} matches no array parameter that the operators read"
                )
            for start, shape in found:
                chosen[start : start + prod(shape)] = True
        elif kind == "forcing":
            data = [window for window in problem.windows if matches(pattern, window.name)]
            if not data:
                raise ConfigError(
                    f"adjoint.wrt: {entry!r} matches no data-fed parameter that the operators read"
                )
            windows.update(data)
        else:
            glob = "*" if pattern == "numeric" else pattern
            named = np.array([matches(glob, name) for name in names], bool) & ~of_fields
            if "*" not in glob and np.any(named & ~free):
                raise ConfigError(
                    f"adjoint.wrt: {entry!r} names a parameter that bind_dt sets, which is a "
                    "constant of the tape (spec/adjoint.md §5.8)"
                )
            if not np.any(named & free):
                raise ConfigError(f"adjoint.wrt: {entry!r} matches no parameter")
            chosen |= named & free
    return Asked(state, chosen, tuple(each for each in problem.windows if each in windows))


def functional_value(spec: RunSpec, run: ForwardRun) -> float:
    """Return the functional of a successful run, or of a replay (spec/adjoint.md §2.1)."""
    if run.failure is not None:
        raise RunError(run.failure.message)
    functional = adjoint_of(spec).functional
    if functional.over == "time":
        assert run.integral is not None  # the run was built with this functional
        return run.integral
    states = run.final_state[None] if functional.over == "final" else run.states[1:]
    gradient = Integrand.named_by(functional, spec.problem).gradient(run.final_state.size)
    return float(sum(gradient @ state for state in states))
