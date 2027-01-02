"""How the host calls a program that chooses its own intervals."""

from dataclasses import replace

import jax
import numpy as np
import pytest

from earthsci_integrator import run
from earthsci_integrator.host import driver
from earthsci_integrator.problem import Capacities
from earthsci_integrator.program import substeps
from earthsci_integrator.schedule import SubcycleNode, SubcycleTolerance
from interval_problem import CHOSEN, FROZEN, leaf_of
from test_chosen_intervals import COURANT, LIMITED, RELAX, every, sequence, spec_with

TOLERANCE = SubcycleTolerance(reltol=1e-3, abstol=1e-5, hold=("mix",))
NODE = sequence(
    SubcycleNode(id="limited", child=leaf_of("one", "Heun", frozen=FROZEN), limits=(COURANT,)),
    SubcycleNode(id="doubled", child=leaf_of("two", "ROS2", **CHOSEN), tolerance=TOLERANCE),
    every(sequence(leaf_of("rare", "Heun", "feed"), RELAX, node_id="slow child"), 0.3),
)
SPEC = spec_with(NODE, LIMITED)


@pytest.fixture(scope="module")
def whole():
    result = run(SPEC)
    assert result.succeeded, result.failure
    return result


def test_nothing_moves_to_or_from_the_host_during_a_call(monkeypatch, whole):
    compile_segment = driver.compile_segment
    calls = []

    def guarded(*args, **options):
        program = compile_segment(*args, **options)

        def call(*args):
            calls.append(args)
            with jax.transfer_guard("disallow_explicit"):
                return program(*args)

        return call

    monkeypatch.setattr(driver, "compile_segment", guarded)
    result = run(SPEC)
    np.testing.assert_array_equal(result.final_state, whole.final_state)
    # One call for each output, though neither knows how many macro steps it takes.
    assert len(calls) == SPEC.output_times.size


def test_a_run_without_a_history_ends_in_the_same_state(whole):
    """Its program keeps fewer checkpoints and may round in its own way: 1e-13 relative.

    It records no steps either, so a buffer for one is enough.
    """
    options = replace(SPEC.options, history=False, capacities=Capacities(accepted_steps=1))
    result = run(replace(SPEC, options=options))
    assert result.compilations == 1
    assert result.tape is None and len(result.checkpoints) == 2
    np.testing.assert_allclose(result.states, whole.states, rtol=1e-13)
    assert (result.accepted, result.rejected) == (whole.accepted, whole.rejected)
    assert result.checkpoints[-1].macro_index == whole.checkpoints[-1].macro_index


def test_the_same_program_repeats_the_run_bit_for_bit(whole):
    result = run(SPEC)
    assert result.tape == whole.tape
    np.testing.assert_array_equal(result.states, whole.states)


@pytest.mark.parametrize("node", NODE.children[:2], ids=lambda node: node.id)
@pytest.mark.parametrize("most", [1, 3])
def test_an_invocation_with_too_many_substeps_ends_the_run(node, most, monkeypatch):
    """The state is that before the macro step, never that of the substeps so far."""
    monkeypatch.setattr(substeps, "MOST_SUBSTEPS", most)
    result = run(spec_with(sequence(node), dt=0.5, outputs=[0.5]))
    assert (result.retcode, result.failure.node) == ("MaxIters", node.id)
    np.testing.assert_array_equal(result.final_state, SPEC.problem.u0)
