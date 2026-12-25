"""What an adjoint run differentiates, and with respect to what."""

import re

import numpy as np

from ..errors import ConfigError, RunError, UnsupportedError
from ..host.results import ForwardRun
from ..problem import Problem, RunSpec
from ..program.integrands import Integrand
from ..schedule import Adjoint


def adjoint_of(spec: RunSpec) -> Adjoint:
    """Return the `adjoint` of a run's configuration, or raise `ConfigError` if it has none."""
    if spec.config.adjoint is None:
        raise ConfigError(
            "the run configuration has no adjoint, which names the functional (a plan keeps it "
            "only with output streams, and otherwise load_plan takes it)"
        )
    return spec.config.adjoint


def differentiated(adjoint: Adjoint, problem: Problem) -> tuple[bool, np.ndarray]:
    """Return whether `wrt` asks for the initial state, and which parameters it asks for.

    `params:numeric` is every parameter, and in `params:<pattern>` a `*` stands for any
    characters (spec/run-config.md §7.2).
    """
    state, chosen = False, np.zeros(len(problem.param_names), bool)
    for entry in adjoint.wrt:
        kind, _, pattern = entry.partition(":")
        if entry == "u0":
            state = True
        elif kind == "fields":
            raise UnsupportedError(
                f"the adjoint with respect to {entry!r}, whose elements a run does not hold as "
                "parameters"
            )
        elif kind == "forcing":
            raise UnsupportedError(
                f"the adjoint with respect to {entry!r}, for which a plan has no documents of "
                "derivatives by data"
            )
        else:
            glob = "*" if pattern == "numeric" else pattern
            expression = ".*".join(map(re.escape, glob.split("*")))
            named = [re.fullmatch(expression, name, re.S) for name in problem.param_names]
            if not any(named):
                raise ConfigError(f"adjoint.wrt: {entry!r} matches no parameter")
            chosen |= np.array([match is not None for match in named])
    return state, chosen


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
