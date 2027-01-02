"""Gradients of runs of an index-1 system (spec/adjoint.md §5.10).

The system is that of `algebraic_problem`. The references are tangents of the replay, at the
bound of spec/adjoint.md §7.1, and central differences of it, whose best of three sizes has an
error below 1e-6 (§7.2), in each parameter alone too. Both take the exact solutions of the stages
and of the first solve.
"""

from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

from agree import assert_agree
from algebraic_problem import METHODS, algebraic_problem, by_cell
from algebraic_problem import coupled as node_of
from earthsci_integrator import RunError, UnsupportedError, gradient, run
from earthsci_integrator.adjoint import algebraic, prepare
from earthsci_integrator.conformance import adjoint_checks
from earthsci_integrator.conformance.adjoint_checks import (
    dot_product_mismatch,
    finite_difference_error,
)
from earthsci_integrator.host.replay import clock_of_run
from earthsci_integrator.kernels.linear import LeafGMRES
from earthsci_integrator.operators.interface import CellBlockLayout, SparseBlockLayout
from earthsci_integrator.schedule import Control, LinsolveSpec, ScaleParameter, SubcycleNode
from plain_adjoint import EPSILONS, differentiating
from plain_run import spec_of

CONTROL = Control(reltol=1e-6, abstol=1e-9)
"""The adjoint is taken at the stages that Newton's method left, so a gradient differs from central
differences by about this `reltol`: it is no looser than their bound (spec/adjoint.md §7.2)."""
EVERYTHING = ("u0", "params:numeric")


def coupled(alg, node_id="root", **options):
    return node_of(alg, node_id, control=CONTROL, **options)


def differentiated(
    node, *, cells=2, dt=0.25, over="final", wrt=EVERYTHING, every=1, by_equation=False
):
    """With `by_equation` each cell's equation is an operator of its own."""
    problem = algebraic_problem(cells, products=True)
    if by_equation:
        node, problem = by_cell(node, problem)
    spec = spec_of(problem, node, (0.0, 1.0), dt)
    return differentiating(spec, "y", over, wrt=wrt, every=every)


def assert_right(spec):
    made = gradient(spec)
    mismatch = dot_product_mismatch(spec, made)
    assert max(mismatch.macro_step, mismatch.whole_run) <= 1e-12
    assert finite_difference_error(spec, made, EPSILONS).smallest <= 1e-6
    # The solve only starts from the unknowns, so nothing depends on them.
    np.testing.assert_array_equal(made.u0[-spec.problem.layout.variables[-1].size :], 0.0)
    # Every parameter counts: those of the equation alone, of the slopes alone, and of both.
    assert np.abs(made.p).min() > 1e-6
    return made


@pytest.mark.parametrize("over", ["final", "time"])
@pytest.mark.parametrize("alg", METHODS)
def test_a_node_that_is_the_whole_schedule(alg, over):
    assert_right(differentiated(coupled(alg), over=over))


@pytest.mark.parametrize("by_equation", [False, True])
@pytest.mark.parametrize("alg", METHODS)
def test_steps_that_the_node_chose(alg, by_equation):
    assert_right(differentiated(coupled(alg, dt=None), by_equation=by_equation))


@pytest.mark.parametrize("alg", METHODS)
def test_two_operators_of_equations_give_the_gradient_of_one(alg):
    """The products are added up in another order, which rounds differently: 1e-12."""
    made = assert_right(differentiated(coupled(alg), by_equation=True))
    whole = gradient(differentiated(coupled(alg)))
    np.testing.assert_allclose(made.u0, whole.u0, rtol=1e-12)
    np.testing.assert_allclose(made.p, whole.p, rtol=1e-12)


@pytest.mark.parametrize("alg", ["Rodas4", "TRBDF2"])
def test_a_parameter_alone(alg):
    """Those that `adjoint.wrt` does not name have no derivative."""
    whole = gradient(differentiated(coupled(alg)))
    for i, name in enumerate(("k", "a", "s", "b")):
        made = gradient(differentiated(coupled(alg), wrt=(f"params:{name}",)))
        assert made.u0 is None
        np.testing.assert_array_equal(np.isnan(made.p), np.arange(4) != i)
        np.testing.assert_allclose(made.p[i], whole.p[i], rtol=1e-12)


@pytest.mark.parametrize("alg", ["Rodas4", "TRBDF2"])
def test_a_node_that_a_subcycle_repeats(alg):
    node = SubcycleNode(id="root", child=coupled(alg, "c", dt="step"), n=2)
    made = assert_right(differentiated(node))
    # Both make the same steps, each from its own solve.
    direct = gradient(differentiated(coupled(alg), dt=0.125))
    np.testing.assert_allclose(made.u0, direct.u0, rtol=1e-12)
    np.testing.assert_allclose(made.p, direct.p, rtol=1e-12)


def test_checkpoints_farther_apart_change_nothing():
    """The spans are longer, so the programs that replay the steps and go back are others."""
    first, second = (gradient(differentiated(coupled("TRBDF2"), every=n)) for n in (1, 3))
    assert_agree(first.u0, second.u0)
    assert_agree(first.p, second.p)


def refused(match, node, **options):
    with pytest.raises(UnsupportedError, match=match) as error:
        gradient(differentiated(node, **options))
    assert error.value.node == "root"


def test_a_first_solve_that_changes_a_parameter_is_refused():
    node = coupled("TRBDF2")
    recover = (ScaleParameter(name="s", by=2.0, max=2),)
    refused("scale_param", replace(node, initialize=replace(node.initialize, recover=recover)))


@pytest.mark.parametrize(
    ("whole", "where"),
    [
        (True, "the step from t = 0.75 of size 0.25"),
        (False, "the solve for its unknowns at t = 0.75"),
    ],
)
def test_a_transposed_system_without_a_solution_names_its_node_and_place(whole, where):
    """The run is that of an equation whose Jacobian the reverse sweep then finds changed. Without
    any entry the matrix of a step is singular. Without those of the unknowns, only that of the
    solve before the steps is."""
    spec, sweep, *_ = prepare(differentiated(coupled("TRBDF2", dt=0.25)))
    forward = run(spec)
    sweep.begin(clock_of_run(spec, forward.tape), forward.checkpoints)
    replayed = next(sweep.backwards())
    equation = spec.problem.operators["g"]
    jac, z = equation.jac, equation.writes

    def changed(*arguments):
        made = jac(*arguments)
        value = jnp.zeros_like(made.value) if whole else made.value.at[np.ix_(z, z)].set(0.0)
        return made._replace(value=value)

    equation.jac = changed
    carry = sweep.take_back(sweep.cotangents(np.ones(spec.problem.u0.size)), replayed)
    with pytest.raises(RunError, match=f"singular matrix in schedule node 'root', in {where}"):
        sweep.on_host(carry)


@pytest.mark.parametrize("restart,maxiter", [(None, None), (5, 17)])
def test_reverse_initialization_keeps_gmres(monkeypatch, restart, maxiter):
    original = algebraic.transposed_solver
    seen = []

    def checked(linearization, *args, **options):
        assert isinstance(linearization.solver, LeafGMRES)
        assert isinstance(linearization.layout, SparseBlockLayout)
        (solver,) = linearization.solver.solvers
        assert solver.restart == (restart or 30)
        assert solver.maxiter == (maxiter or 300)
        seen.append(linearization.layout.shape)
        return original(linearization, *args, **options)

    monkeypatch.setattr(algebraic, "transposed_solver", checked)
    node = coupled("Rodas4")
    spec = LinsolveSpec(kind="gmres", precond="none", restart=restart, maxiter=maxiter)
    method = replace(node.initialize, linsolve=spec)
    assert_right(differentiated(replace(node, initialize=method)))
    assert seen


def test_gradient_checks_keep_initialization_blocks(monkeypatch):
    original = adjoint_checks._correction
    seen = set()

    def checked(f, linear, stage, z, *, tangent):
        assert isinstance(linear.layout, CellBlockLayout)
        assert linear.layout.shape == (1, 1, 2)
        seen.add(tangent)
        return original(f, linear, stage, z, tangent=tangent)

    monkeypatch.setattr(adjoint_checks, "_correction", checked)
    node = coupled("Rodas4")
    method = replace(node.initialize, linsolve=LinsolveSpec(kind="block_lu"))
    assert_right(differentiated(replace(node, initialize=method)))
    assert seen == {True, False}
