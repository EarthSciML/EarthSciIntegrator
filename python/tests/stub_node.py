"""A root node that does nothing but what a test of the segment loop needs."""

import jax.numpy as jnp
from jax import lax

from earthsci_integrator.program.records import StepRecords, append_step
from earthsci_integrator.program.status import ReturnCode, first_fault


class StubNode:
    """Adds the macro step's length to every state, and records and fails as told.

    Macro step k makes `records(k)` step records, whose `t` is k and whose `h` counts them.
    With `fault_at`, that macro step fails after changing the state and making its records.
    `traces` counts how often the program was traced.
    """

    def __init__(self, records=lambda k: 0 * k, fault_at=None):
        self.records = records
        self.fault_at = fault_at
        self.traces = 0

    def __call__(self, carry, local, interval, inputs):
        self.traces += 1
        k = carry.clock.macro_index

        def add(i, records):
            row = StepRecords(
                leaf=jnp.int32(0),
                invocation=carry.clock.done_in_segment,
                t=k.astype(jnp.float64),
                h=jnp.asarray(i, jnp.float64),
                rejected=jnp.int32(0),
            )
            return append_step(records, row)

        records = lax.fori_loop(0, self.records(k).astype(jnp.int32), add, carry.records)
        status = carry.status
        if self.fault_at is not None:
            status = first_fault(
                status,
                k == self.fault_at,
                code=ReturnCode.SolveFailure,
                node=0,
                macro_index=k,
                macro_t=interval.t0,
                node_t=interval.t0 + 0.25 * interval.dt,
            )
        return carry._replace(u=carry.u + interval.dt, records=records, status=status), local
