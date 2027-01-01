"""Problems whose rates switch on the state, with the switching functions of the regimes."""

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from earthsci_integrator.operators.interface import Samples, no_document_fault
from earthsci_integrator.problem import Problem, StateLayout
from earthsci_integrator.schedule import SubcycleNode, SubcycleTolerance
from interval_problem import MapFormula, leaf_of
from plain_locating import PlainLocating
from plain_run import spec_of
from plain_schedule import HeldTerm


def flag(xp, condition):
    return xp.where(condition, 1.0, 0.0)


REGIMES = {
    "on": lambda xp, u, p, t, o: flag(xp, u[:2] > p[0]),
    "low": lambda xp, u, p, t, o: flag(xp, u[2:] < p[1]),
}
"""`on` for each of two elements of x, and `low` for z."""

FUNCTIONS = {
    "on": lambda xp, u, p: u[:2] - p[0],
    "low": lambda xp, u, p: u[2:] - p[1],
    # That of a quantity which jumps with `on`.
    "jump": lambda xp, u, p: xp.where(u[:2] > p[0], 40.0, -1.0),
}


@dataclass(frozen=True)
class Switching:
    """A switching document: `regimes` and, for each of `functions`, a formula."""

    regimes: tuple[str, ...]
    functions: tuple[tuple[str, str], ...]
    """The regime of each, and its name in `FUNCTIONS`."""

    def entries(self, xp, u, p, t):
        return [
            *(REGIMES[name](xp, u, p, t, None) for name in self.regimes),
            *(FUNCTIONS[name](xp, u, p) for _, name in self.functions),
        ]

    def __call__(self, u, p, t, forcing):
        numbers = range(1, len(self.functions) + 1)
        names = [*self.regimes, *(f"switching_{number}" for number in numbers)]
        values = self.entries(jnp, u, p, t)
        return Samples(dict(zip(names, values, strict=True)), no_document_fault())


def _term(name, value):
    return HeldTerm(
        name,
        np.arange(3),
        value,
        formulas=REGIMES,
        observeds=("on", "low"),
    )


OPERATORS = [
    _term(
        "speeds up",
        lambda xp, u, p, t, o: xp.stack(
            [
                1.0 + 3.0 * o("on")[0] - 0.4 * u[0],
                0.6 + 2.0 * o("on")[1] + 0.2 * o("low")[0] * u[1],
                -(1.0 + o("low")[0]) * u[2],
            ]
        ),
    ),
    # Each side of the threshold drives the state to the other.
    _term(
        "turns back",
        lambda xp, u, p, t, o: xp.stack(
            [1.0 - 3.0 * o("on")[0] + 0.1 * u[2], 0.7 + 0.1 * u[1], -(0.5 + o("low")[0]) * u[2]]
        ),
    ),
    # A decay that turns to growth when the map below has taken z away.
    _term(
        "carries back",
        lambda xp, u, p, t, o: xp.stack(
            [
                0.2 + 0.0 * u[0],
                0.0 * u[1],
                -0.5 * u[2] * ((2.0 * u[1] - 1.0) * (1.0 - o("low")[0]) + 0.5 * o("low")[0]),
            ]
        ),
    ),
]
MAPS = [
    MapFormula(
        "expel",
        np.array([1]),
        lambda xp, u, p, t, dt: u[1:2] * (1.0 - REGIMES["low"](xp, u, p, t, None)),
    ),
    # Its effect does not depend on how often it runs.
    MapFormula("follows", np.array([1]), lambda xp, u, p, t, dt: xp.stack([0.3 + 0.8 * u[0]])),
]
BOTH = (("on", "on"), ("low", "low"))


def located(
    child,
    *,
    node_id="trials",
    functions=BOTH,
    locate=("on", "low"),
    hold=("low", "on"),
    limits=(),
    after=None,
    **options,
):
    tolerance = SubcycleTolerance(
        locate=locate,
        hold=hold,
        switching=tuple(regime for regime, _ in functions),
        **{"reltol": 1e-4, "abstol": 1e-7, **options},
    )
    node = SubcycleNode(id=node_id, child=child, tolerance=tolerance, limits=limits, after=after)
    return node, Switching(locate, functions)


def one_leaf(name, alg="ROS2", **options):
    return leaf_of("own", alg, name, **{"dt": "step", **options})


def problem(switching, u0=(0.0, 0.2, 1.0), p=(0.9, 0.55), **changes):
    """`carries back` starts with the second element of x at 1."""
    return Problem(
        **{
            "name": "regimes",
            "layout": StateLayout.of({"x": (2,), "z": ()}),
            "u0": np.array(u0),
            "param_names": ("threshold", "least"),
            "p": np.array(p),
            "tspan": (0.0, 2.0),
            "operators": {operator.name: operator for operator in OPERATORS},
            "maps": {each.name: each for each in MAPS},
            "switching": switching,
            **changes,
        }
    )


def spec_with(made, *, root=None, dt=0.5, end=2.0, history=True, step=None, options=None, **given):
    """Return a run of the node and the switching document that `located` made, or of `root`
    around it."""
    node, switching = made
    return spec_of(
        problem({node.id: switching}, **given), root or node, (0.0, end), dt, step=step,
        history=history, **(options or {}),
    )  # fmt: skip


def plain_of(spec, **options):
    documents = {
        node: lambda u, p, t, own=own: own.entries(np, u, p, t)
        for node, own in spec.problem.switching.items()
    }
    maps = {name: each.plain() for name, each in spec.problem.maps.items()}
    return PlainLocating(spec.problem, spec.config, maps=maps, switching=documents, **options)
