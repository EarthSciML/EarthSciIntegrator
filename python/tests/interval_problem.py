"""A problem with maps and step limits, for schedules whose intervals depend on the state."""

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from earthsci_integrator.operators.interface import MapEvaluation, no_document_fault, ok
from earthsci_integrator.problem import Problem, StateLayout
from earthsci_integrator.schedule import Control, FrozenOperator, LinsolveSpec
from earthsci_integrator.tableau import tableau
from hand_built import leaf
from plain_schedule import HeldTerm, PlainMap


@dataclass(frozen=True, eq=False)
class MapFormula:
    """A map given as `value(xp, u, p, t, dt)`, the new values of the states `writes`."""

    name: str
    writes: np.ndarray
    formula: object
    param_writes = np.empty(0, int)

    def apply(self, u, p, t, dt, forcing):
        value = self.formula(jnp, u, p, t, dt)
        # Whether the first state grows is a decision, for the tape to hold.
        mask = (value[:1] > u[self.writes[:1]]).astype(jnp.uint8)
        return MapEvaluation(value, jnp.empty(0), mask, no_document_fault())

    def plain(self):
        return PlainMap(self.writes, lambda u, p, t, dt: self.formula(np, u, p, t, dt))


class LimitFormula:
    """A step limit given as `formula(xp, u, p, t)`."""

    def __init__(self, formula):
        self.formula = formula

    def value(self, u, p, t, forcing):
        return ok(self.formula(jnp, u, p, t).reshape(1))


OBSERVEDS = {"mix": lambda xp, u, p, t, o: xp.stack([u[0] * u[1] + t, u[2] - 0.5 * u[0]])}


def _term(name, writes, value, **observeds):
    return HeldTerm(name, np.array(writes), value, formulas=OBSERVEDS, **observeds)


OPERATORS = [
    _term(
        "main",
        [0, 1],
        lambda xp, u, p, t, o: xp.stack(
            [-2.0 * u[0] + o("mix")[0], 0.5 * o("mix")[1] * u[0] - 1.5 * u[1] * u[1]]
        ),
        observeds=("mix",),
        held=("mix",),
    ),
    _term("plain", [0, 1], lambda xp, u, p, t, o: xp.stack([-u[0] * u[1], u[0] - 2.0 * u[1]])),
    _term("feed", [1, 2], lambda xp, u, p, t, o: xp.stack([0.3 * u[0] + 0.1 * t, -p[0] * u[2]])),
    _term("pulse", [2, 0], lambda xp, u, p, t, o: xp.stack([u[1] - t, -0.2 * u[2] * u[2]])),
]
MAPS = [
    MapFormula(
        "relax",
        np.array([2, 0]),
        lambda xp, u, p, t, dt: xp.stack([u[2] + p[1] * (0.5 + 0.1 * t - u[2]), u[0] * 0.98]),
    ),
    MapFormula(
        "adjust",
        np.array([1]),
        lambda xp, u, p, t, dt: xp.stack([0.9 * u[1] + 0.05 * u[0] + 0.01 * t]),
    ),
    # Maps whose effect does not depend on how often they run in an interval.
    MapFormula(
        "balance", np.array([1]), lambda xp, u, p, t, dt: xp.stack([0.2 + 0.4 * u[0] + 0.01 * t])
    ),
    MapFormula(
        "mixing", np.array([2]), lambda xp, u, p, t, dt: xp.stack([u[2] + dt * (0.5 * u[0] - u[2])])
    ),
]
LIMITS = {
    "Box.courant": LimitFormula(lambda xp, u, p, t: 0.09 / (0.5 + u[0] * u[0])),
    "growth": LimitFormula(lambda xp, u, p, t: 0.1 * p[0] / (u[1] + 0.3 + 0.5 * t)),
}


def problem(**changes):
    return Problem(
        **{
            "name": "limited",
            "layout": StateLayout.of({"x": (2,), "y": ()}),
            "u0": np.array([1.2, 0.6, 0.9]),
            "param_names": ("p0", "size"),
            "p": np.array([0.8, 0.1]),
            "tspan": (0.0, 1.0),
            "operators": {operator.name: operator for operator in OPERATORS},
            "maps": {each.name: each for each in MAPS},
            "limits": LIMITS,
            **changes,
        }
    )


PLAIN_MAPS = {each.name: each.plain() for each in MAPS}
PLAIN_LIMITS = {
    name: lambda u, p, t, limit=limit: limit.formula(np, u, p, t) for name, limit in LIMITS.items()
}
TIGHT = Control(reltol=1e-12, abstol=1e-12)
CHOSEN = {"dt": None, "control": Control(reltol=1e-4, abstol=1e-6)}
FROZEN = (FrozenOperator("feed"), FrozenOperator("pulse", 0.3, 0.07))


def leaf_of(node_id, alg, *operators, **options):
    """Return a leaf at a fixed step, unless `options` say otherwise."""
    extra = {"control": TIGHT}
    if tableau(alg).family != "explicit_rk":
        extra["linsolve"] = LinsolveSpec(kind="dense_lu")
    return leaf(node_id, *(operators or ("main", "plain")), alg=alg, **{**extra, **options})
