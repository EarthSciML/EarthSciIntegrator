"""Gradients of runs whose intervals, step sizes and clips are on the tape, against three oracles.

`plain_adjoint.assert_gradient_is_right` states the oracles and their tolerances.
"""

from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator import ConfigError, UnsupportedError, build_run, gradient
from earthsci_integrator.host.tape import LeafRecord, MacroRecord, SubcycleRecord
from earthsci_integrator.operators.toy import toy_problem
from earthsci_integrator.schedule import (
    Domain,
    FrozenOperator,
    LinsolveSpec,
    MacroStep,
    MapNode,
    MaximumLimit,
    ObservedLimit,
    SequenceNode,
    SubcycleNode,
    SubcycleTolerance,
)
from exact_operators import small_problem
from hand_built import Formula, leaf, with_operators
from interval_problem import LimitFormula
from plain_adjoint import Reset, assert_gradient_is_right, differentiating, with_products
from plain_run import spec_of
from recorded_runs import BLOCKS, TIGHT, sequence
from test_adjoint_composites import chemistry, chosen, reset, run_of, strang, transport

COURANT = ObservedLimit("Box.courant")
DENSE = LinsolveSpec(kind="dense_lu")
STIFF = {"alg": "Rodas4", "dt": 0.04, "linsolve": BLOCKS}


def limited(node, step=None, **options):
    """Return a run in which limits choose intervals from the state."""
    spec = run_of(node, **options)
    courant = LimitFormula(lambda xp, u, p, t: 0.2 / (0.7 + u[0] * u[0] + 0.5 * t))
    problem = replace(spec.problem, limits={"Box.courant": courant})
    config = replace(spec.config, step=step or spec.config.step)
    return replace(spec, problem=problem, config=config)


def records_of(made, kind):
    return [record for record in made.run.tape.records if isinstance(record, kind)]


@pytest.mark.parametrize("over", ["final", "saveat"])
def test_macro_steps_that_limits_chose(over):
    step = MacroStep(limits=(COURANT, MaximumLimit(0.17)), after="reset")
    node = sequence(reset(), transport(alg="SSPRK43"), chemistry(**STIFF))
    made = assert_gradient_is_right(limited(node, step, over=over))
    assert {"Box.courant", "limit"} & {record.reason for record in records_of(made, MacroRecord)}
    assert len({record.dt for record in records_of(made, MacroRecord)}) > 3


def test_substeps_that_limits_chose():
    """Their number differs between macro steps, whose sizes limits choose too."""
    child = sequence(reset(), transport(**chosen("BS3")))
    parts = SubcycleNode(
        id="parts", child=replace(child, id="child"), limits=(COURANT,), after="reset"
    )
    node = strang(parts, chemistry(alg="Heun"))
    made = assert_gradient_is_right(limited(node, MacroStep(limits=(MaximumLimit(0.4),))))
    assert len({record.n for record in records_of(made, SubcycleRecord)}) > 1


@pytest.mark.parametrize("substeps", [False, True])
def test_a_map_before_the_interval_is_known_gets_no_length(substeps):
    """The reverse sweep gives it the length that the run gave it, which is zero.

    The map multiplies the state by exp(-r length) = 1, so that u(4) = u(0) + 4 a.
    """
    fade = {"id": "fade", "map": "decay"}
    source = {"leaf": "source", "alg": "ForwardEuler", "dt": "step"}
    child, limits = {"sequence": [fade, source]}, {"limits": [{"max": 0.5}], "after": "fade"}
    chosen_parts = {"id": "parts", "subcycle": child, **limits}
    config = {
        "esm_integrator": "0.1.0",
        "model": "toy:source_decay_map",
        "schedule": chosen_parts if substeps else child,
        "step": {"dt": 1.0} if substeps else limits,
        "adjoint": {"functional": {"sum": "u", "over": "final"}, "wrt": ["u0", "params:*"]},
    }
    made = gradient(build_run(toy_problem(config["model"]), config, (0.0, 4.0)))
    # All the sums are exact in binary64.
    np.testing.assert_array_equal(made.run.final_state, [4.0])
    np.testing.assert_array_equal(made.p, [4.0, 0.0])
    np.testing.assert_array_equal(made.u0, [1.0])


def pushed(alg, **options):
    """Return a leaf with a fixed step that is pushed below zero, and what it advances."""

    def push(u, p, t):
        return jnp.stack([-p[0] + 4.0 * t - 0.5 * u[1], 0.3 - p[1] * t * t, u[0] - 0.4 * u[2]])

    problem = replace(
        small_problem(),
        layout=type(small_problem().layout).of({"x": (2,), "y": ()}),
        u0=np.array([0.1, 0.1, 0.4]),
        p=np.array([1.0, 2.0]),
        operators={"push": with_products(Formula("push", np.arange(3), push))},
    )
    domain = Domain(nonnegative=("x",), on_violation="clip")
    return problem, leaf("own", "push", alg=alg, dt=0.06, domain=domain, control=TIGHT, **options)


@pytest.mark.parametrize(
    ("alg", "options", "alone"),
    [
        ("Heun", {}, True),
        ("RK4", {}, False),
        ("TRBDF2", {"linsolve": DENSE}, False),
        ("Rodas4", {"linsolve": DENSE}, True),
    ],
)
def test_steps_of_a_fixed_size_that_clip(alg, options, alone):
    problem, node = pushed(alg, **options)
    spec = spec_of(problem, node if alone else sequence(node), (0.0, 1.0), 0.25)
    made = assert_gradient_is_right(differentiating(spec, "y"))
    clips = [states for record in records_of(made, LeafRecord) for _, states in record.clips]
    assert len(set(clips)) > 1


# Parameters that `bind_dt` sets


def sized(node, step=0.25, **options):
    """Return a run in which `size` is set by the nodes that bind it."""

    def value(u, p, t):
        return jnp.stack(
            [
                p[0] * u[1] + p[2] * u[0] ** 2,
                -p[0] * u[0] - p[1] * u[0] * u[1] + t * p[2],
            ]
        )

    problem = with_operators(small_problem(), maps=(SizedMap(),))
    problem = replace(
        problem,
        param_names=("p0", "p1", "size"),
        p=np.array([0.75, 0.3, 7.0]),
        operators={"own": with_products(Formula("own", np.arange(2), value))},
    )
    spec = spec_of(problem, node, (0.0, 1.0), None, (0.5, 1.0), step=MacroStep(dt=step))
    return differentiating(spec, "x", **options)


class SizedMap(Reset):
    """A map whose decision and value read the parameter `size`."""

    name = "sized"

    def __init__(self):
        super().__init__(2, -10.0)

    def frozen(self, u, p, dt, mask):
        return super().frozen(u, p.at[0].set(1.0 - p[2] * p[1]), dt, mask)

    def map_vjp(self, u, p, t, dt, forcing, mask, w):
        made = super().map_vjp(u, p.at[0].set(1.0 - p[2] * p[1]), t, dt, forcing, mask, w)
        by_p = made.p.at[0].set(0.0).at[1].add(-p[2] * made.p[0]).at[2].set(-p[1] * made.p[0])
        return made._replace(p=by_p)


def own(node_id="own", bound="leaf", **options):
    return leaf(node_id, "own", bind_dt={"size": bound}, **{"alg": "Heun", "dt": 0.1, **options})


BINDING = {
    "leaf": own(),
    "node": own(bound="node", alg="Tsit5"),
    "macro": own(bound="macro", alg="TRBDF2", linsolve=DENSE),
    "leaf, chosen steps": own(
        dt=None, alg="Rodas4", linsolve=DENSE, control=replace(TIGHT, reltol=1e-3, abstol=1e-4)
    ),
    "several nodes": sequence(
        MapNode(id="map", operator="sized", bind_dt={"size": "node"}),
        SubcycleNode(
            id="parts",
            n=2,
            child=SequenceNode(id="child", children=(own("first", "macro"), own("second", "node"))),
        ),
    ),
}


@pytest.mark.parametrize("over", ["final", "time"])
@pytest.mark.parametrize("binding", BINDING)
def test_parameters_bound_to_sizes(binding, over):
    """The size of a step is a constant of the tape, so what is bound to it has no derivative."""
    node = BINDING[binding]
    if over == "time" and isinstance(node, SequenceNode):
        over = "saveat"
    step = None if binding == "leaf, chosen steps" else 0.25
    made = assert_gradient_is_right(sized(node, step, over=over))
    np.testing.assert_array_equal(np.isnan(made.p), [False, False, True])


def test_what_wrt_says_of_a_bound_parameter():
    spec = sized(own(), wrt=("params:*",))
    np.testing.assert_array_equal(np.isnan(gradient(spec).p), [False, False, True])
    with pytest.raises(ConfigError, match="'params:size' names a parameter that bind_dt sets"):
        gradient(sized(own(), wrt=("params:size",)))
    with pytest.raises(ConfigError, match=r"'params:s\*' matches no parameter"):
        gradient(sized(own(), wrt=("u0", "params:s*")))


# What neither of the other runtimes differentiates


def refused(construct, spec, node="own"):
    with pytest.raises(UnsupportedError) as error:
        gradient(spec)
    assert (error.value.construct, error.value.node) == (construct, node)


def test_a_subcycle_that_tries_its_substeps_is_refused():
    tolerance = SubcycleTolerance(reltol=1e-3, abstol=1e-4)
    parts = SubcycleNode(id="parts", child=transport(), tolerance=tolerance)
    construct = "unsupported_subcycle_adjoint: the adjoint of a subcycle with tolerance"
    refused(construct, run_of(sequence(parts)), "parts")


def test_frozen_operators_are_refused():
    node = transport("own", frozen=(FrozenOperator("reaction"),))
    refused("the adjoint of the option frozen", run_of(node))
