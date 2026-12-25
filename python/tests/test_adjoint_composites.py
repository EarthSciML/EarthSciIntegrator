"""Gradients of schedules of several nodes, against three oracles.

`plain_adjoint.assert_gradient_is_right` states the oracles and their tolerances.
"""

from dataclasses import replace

import numpy as np
import pytest

from earthsci_integrator import UnsupportedError, gradient
from earthsci_integrator.host.tape import LeafRecord, MapRecord
from earthsci_integrator.schedule import MacroStep, MapNode, StrangNode, SubcycleNode
from exact_operators import cell_problem
from hand_built import leaf, with_operators
from plain_adjoint import Reset, assert_gradient_is_right, differentiating, with_products
from plain_run import spec_of
from recorded_runs import BLOCKS, CLIPS, TIGHT, sequence

CELLS = 5
LOOSE = replace(TIGHT, reltol=1e-4, abstol=1e-6)


def transport(node_id="transport", **options):
    return leaf(node_id, "advection", **options)


def chemistry(node_id="chemistry", **options):
    return leaf(node_id, "reaction", **options)


def chosen(alg, **options):
    return {"alg": alg, "dt": None, "control": LOOSE, **options}


def solved(alg):
    return {"alg": alg, "dt": 0.04, "linsolve": BLOCKS}


def reset(node_id="reset"):
    return MapNode(id=node_id, operator="reset")


def subcycle(child, n=3, node_id="parts"):
    return SubcycleNode(id=node_id, child=child, n=n)


def strang(*children, node_id="root"):
    return StrangNode(id=node_id, children=children)


SCHEDULES = {
    "sequence": sequence(transport(alg="SSPRK43"), chemistry(alg="Tsit5", dt=0.03)),
    "sequence, chosen steps": sequence(transport(**chosen("SSPRK43")), chemistry(**chosen("BS3"))),
    "strang": strang(transport(alg="Heun"), chemistry(alg="RK4")),
    "strang of three": strang(transport(), chemistry(**chosen("Tsit5")), reset()),
    "subcycle": sequence(subcycle(transport(dt=0.02)), chemistry(alg="WRF_RK3")),
    "subcycle, chosen steps": sequence(subcycle(chemistry(**chosen("BS3")), 2), transport()),
    "map": sequence(chemistry(alg="SSPRK104"), reset(), transport()),
    "map before and after": sequence(reset("first"), chemistry(alg="Heun"), reset("last")),
    "implicit chemistry": sequence(transport(alg="SSPRK43"), chemistry(**solved("Rodas4"))),
    "implicit strang": strang(
        subcycle(transport(alg="Heun"), 2), chemistry(**solved("Kvaerno3")), reset()
    ),
    "implicit in halves": strang(chemistry(**solved("TRBDF2")), transport()),
    "everything": strang(
        subcycle(sequence(transport(alg="SSPRK43"), reset()), 2),
        chemistry(**chosen("Tsit5")),
    ),
    "nested": subcycle(
        strang(subcycle(transport(), 2, "inner"), chemistry(), node_id="split"), 2, "root"
    ),
}


def run_of(node, over="final", variable="a", dt=0.125, **options):
    """Return a run over [0, 1] of cells whose reset has a level that some cross on the way."""
    problem = with_operators(cell_problem(CELLS), maps=(Reset(CELLS, 1.1),))
    for operator in problem.operators.values():
        with_products(operator)
    spec = spec_of(problem, node, (0.0, 1.0), None, (0.25, 0.5, 1.0), step=MacroStep(dt=dt))
    return differentiating(spec, variable, over, **options)


@pytest.mark.parametrize("over", ["final", "saveat"])
@pytest.mark.parametrize("schedule", SCHEDULES)
def test_schedules(schedule, over):
    node = SCHEDULES[schedule]
    made = assert_gradient_is_right(run_of(node, over))
    masks = {record.mask for record in made.run.tape.records if isinstance(record, MapRecord)}
    # The map's decisions change during the run, and some states pass it unchanged.
    assert not masks or (len(masks) > 1 and any(0 < sum(mask) < CELLS for mask in masks))


@pytest.mark.parametrize("schedule", ["strang of three", "implicit strang", "everything"])
def test_a_schedule_whose_large_operators_are_compiled_once(schedule):
    """The replay and the reverse run the children of a strang node in a loop."""
    spec = run_of(SCHEDULES[schedule])
    spec = replace(spec, options=replace(spec.options, compile_size="loop"))
    assert_gradient_is_right(spec)


def test_chosen_steps_that_clip():
    """Two leaves clip, each its own states, in steps that differ in number."""
    drain = chosen("BS3", domain=CLIPS)
    spec = run_of(sequence(transport(**drain), chemistry(**drain)), variable="b")
    problem = replace(
        spec.problem, u0=np.linspace(0.02, 1.0, 2 * CELLS), p=np.array([0.6, 9.0, 40.0])
    )
    loose = replace(LOOSE, reltol=0.3, abstol=0.3)
    children = tuple(replace(x, control=loose) for x in spec.config.schedule.children)
    config = replace(spec.config, schedule=sequence(*children))
    made = assert_gradient_is_right(replace(spec, problem=problem, config=config))
    records = [record for record in made.run.tape.records if isinstance(record, LeafRecord)]
    assert sum(len(record.clips) for record in records) > 0


def test_a_map_without_products_is_refused():
    spec = run_of(sequence(transport(), reset()))
    plain = Reset(CELLS, 1.0)

    class WithoutProducts:
        name, writes, param_writes, apply = "reset", plain.writes, plain.param_writes, plain.apply

    problem = replace(spec.problem, maps={"reset": WithoutProducts()})
    with pytest.raises(UnsupportedError, match="map 'reset', which has no map_vjp"):
        gradient(replace(spec, problem=problem))


def test_a_functional_over_time_of_several_leaves_is_refused():
    with pytest.raises(UnsupportedError, match="a functional over time"):
        gradient(run_of(SCHEDULES["sequence"], "time"))
