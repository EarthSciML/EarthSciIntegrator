"""The numbering of nodes, the status word, the record buffers and the initial carry."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from earthsci_integrator.errors import ConfigError
from earthsci_integrator.operators.interface import no_document_fault
from earthsci_integrator.problem import RunSpec, StateLayout
from earthsci_integrator.program.carry import initial_carry, make_interval
from earthsci_integrator.program.context import build_context
from earthsci_integrator.program.records import (
    RECOVERIES,
    SAMPLES,
    STEPS,
    RecoveryRecords,
    StepRecords,
    append_recovery,
    append_step,
    empty_records,
    write_sample,
)
from earthsci_integrator.program.status import (
    ReturnCode,
    first_document_fault,
    first_fault,
    no_fault,
)
from earthsci_integrator.schedule import (
    EveryNode,
    LeafNode,
    MacroStep,
    MapNode,
    MaximumLimit,
    RunConfig,
    SequenceNode,
    StrangNode,
    SubcycleNode,
)
from exact_operators import small_problem


def leaf(node_id, dt="step", alg="Tsit5"):
    return LeafNode(id=node_id, operators=("quadratic",), alg=alg, dt=dt)


def spec(schedule, step=None):
    config = RunConfig(model="small", schedule=schedule, step=step or MacroStep(dt=0.5))
    return RunSpec(
        problem=small_problem(), config=config, tspan=(0.0, 1.0), output_times=np.array([1.0])
    )


SCHEDULE = SequenceNode(
    id="root",
    children=(
        StrangNode(id="split", children=(leaf("fixed"), leaf("adaptive", dt=None))),
        EveryNode(id="slow", child=leaf("rare", dt="accumulated"), period=1.0),
        SubcycleNode(id="limited", child=leaf("inner"), limits=(MaximumLimit(0.1),)),
        SubcycleNode(id="equal", child=leaf("nested"), n=2),
        MapNode(id="swap", operator="swap"),
    ),
)


def test_nodes_are_numbered_in_tree_order():
    context = build_context(spec(SCHEDULE))
    order = "root split fixed adaptive slow rare limited inner equal nested swap".split()
    assert list(context.node_numbers) == order
    assert list(context.node_numbers.values()) == list(range(len(order)))
    assert list(context.leaf_numbers) == ["fixed", "adaptive", "rare", "inner", "nested"]
    assert context.table_numbers == {"fixed": 0, "rare": 1, "nested": 2}
    assert context.subcycle_numbers == {"equal": 0}
    assert context.adaptive_numbers == {"adaptive": 0}
    assert context.every_numbers == {"slow": 0}


def test_no_steps_are_known_in_advance_under_step_limits():
    limited = spec(SCHEDULE, MacroStep(limits=(MaximumLimit(0.1),)))
    assert build_context(limited).table_numbers == {}


def fault(status, tripped, code, node):
    return first_fault(
        status,
        jnp.bool_(tripped),
        code=code,
        node=node,
        macro_index=jnp.int64(4),
        macro_t=jnp.float64(2.0),
        node_t=jnp.float64(2.25),
    )


def test_the_first_fault_is_kept():
    status = fault(no_fault(), False, ReturnCode.MaxIters, 1)
    assert status.code == ReturnCode.Success
    status = fault(status, True, ReturnCode.Unstable, 2)
    status = fault(status, True, ReturnCode.DtNaN, 3)
    assert (status.code, status.node, status.macro_index) == (ReturnCode.Unstable, 2, 4)
    assert (status.macro_t, status.node_t) == (2.0, 2.25)


def test_a_failed_document_check_is_a_fault():
    where = {
        "node": 5,
        "macro_index": jnp.int64(0),
        "macro_t": jnp.float64(0.0),
        "node_t": jnp.float64(0.0),
    }
    assert first_document_fault(no_fault(), no_document_fault(), **where).code == 0
    failed = no_document_fault()._replace(
        document=jnp.int32(3), check=jnp.int32(0), element=jnp.int64(7)
    )
    status = first_document_fault(no_fault(), failed, **where)
    assert (status.code, status.node) == (ReturnCode.Failure, 5)
    assert (status.document, status.check, status.element) == (3, 0, 7)


def test_the_status_keeps_its_types_in_a_loop():
    def body(i, status):
        return fault(status, i == 3, ReturnCode.MaxIters, 1)

    assert jax.lax.fori_loop(0, 5, body, no_fault()).code == ReturnCode.MaxIters


def buffers(**lengths):
    sizes = {"steps": 0, "recoveries": 0, "samples": 0} | lengths
    return empty_records(**sizes, state_size=2, dtype=jnp.float64)


def test_steps_are_appended_until_the_buffer_is_full():
    records = buffers(steps=2)
    for i in range(3):
        assert not records.full
        records = append_step(records, StepRecords(1, i, 0.5 * i, 0.5, 0))
    assert records.full
    assert records.fill[STEPS] == 2
    np.testing.assert_array_equal(records.steps.t, [0.0, 0.5])
    np.testing.assert_array_equal(records.steps.invocation, [0, 1])


def test_recoveries_are_appended():
    records = append_recovery(buffers(recoveries=1), RecoveryRecords(2, 0.5, 9, 1))
    assert (records.fill[RECOVERIES], records.recoveries.iterations[0]) == (1, 9)
    assert append_recovery(records, RecoveryRecords(2, 0.5, 9, 1)).full


def test_samples_go_to_their_slots():
    records = buffers(samples=2)
    records = write_sample(records, jnp.int32(-1), jnp.array([9.0, 9.0]))
    np.testing.assert_array_equal(records.samples, np.zeros((2, 2)))
    records = write_sample(records, jnp.int32(0), jnp.array([1.0, 2.0]))
    records = write_sample(records, jnp.int32(1), jnp.array([3.0, 4.0]))
    assert (records.fill[SAMPLES], bool(records.full)) == (2, False)
    np.testing.assert_array_equal(records.samples, [[1.0, 2.0], [3.0, 4.0]])
    assert write_sample(records, jnp.int32(2), jnp.array([5.0, 6.0])).full


def test_an_empty_buffer_is_full_at_the_first_record():
    assert append_step(buffers(), StepRecords(0, 0, 0.0, 1.0, 0)).full
    assert write_sample(buffers(), jnp.int32(0), jnp.zeros(2)).full


def test_initial_carry():
    problem = small_problem()
    carry = initial_carry(
        build_context(spec(SCHEDULE)), problem.u0, problem.p, 0.25, steps=3, samples=4
    )
    np.testing.assert_array_equal(carry.u, problem.u0)
    np.testing.assert_array_equal(carry.p, problem.p)
    assert (carry.clock.macro_index, carry.clock.t) == (0, 0.25)
    assert len(carry.leaves) == 1
    assert np.isnan(carry.leaves[0].dt)
    np.testing.assert_array_equal(carry.fired, [0.25])
    assert carry.cursors.shape == (4, 2)  # three leaves and a subcycle
    assert carry.counts.accepted.shape == (5,)
    assert (carry.records.steps.t.shape, carry.records.samples.shape) == ((3,), (4, 2))
    assert carry.status.code == ReturnCode.Success


def test_an_adaptive_leaf_needs_an_error_estimate():
    problem = small_problem()
    context = build_context(spec(leaf("root", dt=None, alg="SSPRK33"), MacroStep()))
    with pytest.raises(ConfigError, match="SSPRK33"):
        initial_carry(context, problem.u0, problem.p, 0.0)


def test_interval_lengths():
    macro = make_interval(jnp.float64(1.0), jnp.float64(3.0))
    assert (macro.dt, macro.macro_dt) == (2.0, 2.0)
    half = make_interval(jnp.float64(1.0), jnp.float64(2.0), macro.macro_dt)
    assert (half.dt, half.macro_dt) == (1.0, 2.0)


def test_state_layout():
    layout = StateLayout.of({"a": (2, 3), "b": (), "c": (4,)})
    assert layout.size == 11
    np.testing.assert_array_equal(layout.positions("c"), [7, 8, 9, 10])
    with pytest.raises(ConfigError, match="no state 'd'"):
        layout.positions("d")


@pytest.mark.parametrize("times", [[0.0], [0.5, 0.5], [1.5]])
def test_output_times_must_lie_in_the_run(times):
    with pytest.raises(ConfigError, match="output_times"):
        RunSpec(
            problem=small_problem(),
            config=RunConfig(model="small", schedule=SCHEDULE),
            tspan=(0.0, 1.0),
            output_times=np.array(times),
        )
