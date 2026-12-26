"""Gradients by the initial state of runs of an index-1 system (spec/adjoint.md §5.10).

The system is that of `algebraic_problem`. The references are tangents of the replay, at the
bound of spec/adjoint.md §7.1, and central differences of it, whose best of three sizes has an
error below 1e-6 (§7.2). Both take the exact solutions of the stages and of the first solve.
"""

from dataclasses import replace

import numpy as np
import pytest

from algebraic_problem import METHODS, algebraic_problem, coupled
from earthsci_integrator import UnsupportedError, gradient
from earthsci_integrator.conformance.adjoint_checks import (
    dot_product_mismatch,
    finite_difference_error,
)
from earthsci_integrator.schedule import Control, ScaleParameter, SubcycleNode
from plain_adjoint import EPSILONS, differentiating
from plain_run import spec_of


def differentiated(node, *, cells=2, dt=0.25, over="final", wrt=("u0",), every=1):
    problem = algebraic_problem(cells, products=True)
    spec = spec_of(problem, node, (0.0, 1.0), dt)
    return differentiating(spec, "y", over, wrt=wrt, every=every)


def assert_right(spec):
    made = gradient(spec)
    mismatch = dot_product_mismatch(spec, made)
    assert max(mismatch.macro_step, mismatch.whole_run) <= 1e-12
    assert finite_difference_error(spec, made, EPSILONS).smallest <= 1e-6
    # The solve only starts from the unknowns, so nothing depends on them.
    np.testing.assert_array_equal(made.u0[-spec.problem.layout.variables[-1].size :], 0.0)
    return made


@pytest.mark.parametrize("over", ["final", "time"])
@pytest.mark.parametrize("alg", METHODS)
def test_a_node_that_is_the_whole_schedule(alg, over):
    assert_right(differentiated(coupled(alg), over=over))


@pytest.mark.parametrize("alg", ["Rodas5P", "Kvaerno4"])
def test_steps_that_the_node_chose(alg):
    node = coupled(alg, dt=None, control=Control(reltol=1e-4, abstol=1e-6))
    assert_right(differentiated(node))


@pytest.mark.parametrize("alg", ["Rodas4", "TRBDF2"])
def test_a_node_that_a_subcycle_repeats(alg):
    node = SubcycleNode(id="root", child=coupled(alg, "c", dt="step"), n=2)
    made = assert_right(differentiated(node))
    # Both make the same steps, each from its own solve.
    direct = gradient(differentiated(coupled(alg), dt=0.125))
    np.testing.assert_allclose(made.u0, direct.u0, rtol=1e-12)


def test_checkpoints_farther_apart_change_nothing():
    """The steps are replayed again bit for bit."""
    first, second = (gradient(differentiated(coupled("TRBDF2"), every=n)).u0 for n in (1, 3))
    np.testing.assert_array_equal(first, second)


def refused(match, node, **options):
    with pytest.raises(UnsupportedError, match=match) as error:
        gradient(differentiated(node, **options))
    assert error.value.node == "root"


def test_the_gradient_by_parameters_is_refused():
    refused("adjoint by parameters", coupled("TRBDF2"), wrt=("u0", "params:numeric"))


def test_a_first_solve_that_changes_a_parameter_is_refused():
    node = coupled("TRBDF2")
    recover = (ScaleParameter(name="s", by=2.0, max=2),)
    refused("scale_param", replace(node, initialize=replace(node.initialize, recover=recover)))
