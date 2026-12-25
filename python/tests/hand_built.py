"""Schedule nodes run on step tables and intervals written by hand.

This stands in for the host's clock and the segment loop, so a node can be tested alone.
"""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from earthsci_integrator.operators.interface import DenseLayout, no_document_fault, ok
from earthsci_integrator.problem import Problem, RunOptions, RunSpec
from earthsci_integrator.program.carry import (
    ForcingEpochs,
    Local,
    SegmentInputs,
    StepTable,
    initial_carry,
    make_interval,
)
from earthsci_integrator.program.context import build_context
from earthsci_integrator.program.nodes import build_node
from earthsci_integrator.schedule import LeafNode, MacroStep, RunConfig
from earthsci_integrator.tableau import tableau

EXPLICIT_METHODS = (
    "ForwardEuler",
    "Heun",
    "RK4",
    "BS3",
    "Tsit5",
    "WRF_RK3",
    "SSPRK33",
    "SSPRK43",
    "SSPRK104",
)
FORMS = ("unrolled", "loop")


class Formula:
    """An operator over the states `writes`, given as `value(u, p, t)`.

    `check(u, t)`, if given, is whether the operator's one document check passes.
    """

    depends_on_t = True
    linear_in_u = False

    def __init__(self, name, writes, value, check=None):
        self.name = name
        self.writes = np.asarray(writes)
        self.reads = None
        self.layout = DenseLayout(self.writes)
        self.value = value
        self.check = check
        self.traces = 0

    def rhs(self, u, p, t, forcing):
        self.traces += 1
        evaluation = ok(self.value(u, p, t))
        if self.check is None:
            return evaluation
        return evaluation._replace(fault=failing(~self.check(u, t)))


def failing(tripped):
    """Return the record of check 4 of document 1, failed at element 7 if `tripped`."""
    record = no_document_fault()
    return record._replace(
        document=jnp.where(tripped, 1, record.document).astype(jnp.int32),
        check=jnp.where(tripped, 4, record.check).astype(jnp.int32),
        element=jnp.where(tripped, 7, record.element),
    )


def with_operators(problem: Problem, *operators, maps=()) -> Problem:
    """Return `problem` with these operators and maps added."""
    return replace(
        problem,
        operators={**problem.operators, **{operator.name: operator for operator in operators}},
        maps={**problem.maps, **{operator.name: operator for operator in maps}},
    )


def leaf(node_id, *operators, alg="SSPRK33", dt="step", **options):
    return LeafNode(id=node_id, operators=operators, alg=alg, dt=dt, **options)


def context_of(problem, node, compile_size="unrolled", **config):
    return build_context(
        RunSpec(
            problem=problem,
            config=RunConfig(model=problem.name, schedule=node, step=MacroStep(dt=1.0), **config),
            tspan=(0.0, 10.0),
            output_times=np.array([10.0]),
            options=RunOptions(compile_size=compile_size),
        )
    )


def step_table(alg, invocations, samples=None):
    """Return the table of invocations that each list their steps as `(t, h)`."""
    rows = [row for invocation in invocations for row in invocation]
    t, h = (np.array(column, dtype=float) for column in zip(*rows, strict=True))
    return StepTable(
        steps=jnp.array([len(invocation) for invocation in invocations], jnp.int32),
        t=jnp.asarray(t),
        h=jnp.asarray(h),
        stage_t=jnp.asarray(t[:, None] + h[:, None] * np.array(tableau(alg).c)),
        sample=jnp.asarray([-1] * len(rows) if samples is None else samples, jnp.int32),
    )


def equal_steps(t0, t1, n):
    """Return the `(t, h)` rows of `n` equal steps."""
    h = (t1 - t0) / n
    return [(t0 + i * h, h) for i in range(n)]


def inputs_of(tables=()):
    return SegmentInputs(
        macro_count=jnp.int32(1),
        macro_t0=jnp.zeros(1),
        macro_t1=jnp.ones(1),
        tables=tuple(tables),
        fires=jnp.zeros((1, 0), bool),
        stops=jnp.full(1, jnp.inf),
        stop_count=jnp.int32(0),
        stop_sample=jnp.full(1, -1, jnp.int32),
        forcing=ForcingEpochs((), ()),
        initial_floor=jnp.float64(5e-324),
    )


def compiled(context):
    """Return the root node as a compiled function of the carry, the inputs and an interval."""
    node = build_node(context.config.schedule, context)
    return jax.jit(lambda carry, inputs, interval: node(carry, Local(), interval, inputs)[0])


def run(problem, node, tables=(), t0=0.0, t1=1.0, *, carry=None, samples=0, **options):
    """Run a node once over `[t0, t1]` from the problem's initial state."""
    context = context_of(problem, node, **options)
    if carry is None:
        carry = initial_carry(context, problem.u0, problem.p, t0, samples=samples)
    interval = make_interval(jnp.float64(t0), jnp.float64(t1))
    return compiled(context)(carry, inputs_of(tables), interval)


def plain_step(tab, f, u, t, h):
    """Take one step in NumPy, from the formulas of spec/methods.md §3.1 and §3.2.

    Returns the new state, the error estimate or `None`, and the stage slopes.
    """
    c = tab.c
    if tab.form == "butcher":
        k = []
        for i in range(tab.stages):
            stage = u.copy()
            for j in range(i):
                if tab.A[i][j] != 0:
                    stage = stage + (h * tab.A[i][j]) * k[j]
            k.append(f(stage, t + c[i] * h))
        new = u.copy()
        for b, slope in zip(tab.b, k, strict=True):
            if b != 0:
                new = new + (h * b) * slope
        error = None
        if tab.btilde is not None:
            error = sum((h * b) * slope for b, slope in zip(tab.btilde, k, strict=True))
        return new, error, k
    states, k = [u], []
    for i in range(1, tab.stages + 1):
        k.append(f(states[i - 1], t + c[i - 1] * h))
        new = np.zeros_like(u)
        for j in range(i):
            if tab.alpha[i - 1][j] != 0:
                new = new + tab.alpha[i - 1][j] * states[j]
            if tab.beta[i - 1][j] != 0:
                new = new + (h * tab.beta[i - 1][j]) * k[j]
        states.append(new)
    error = None
    if tab.embedded is not None:
        other = sum(a * y for a, y in zip(tab.embedded.alpha, states, strict=True))
        other = other + sum((h * b) * slope for b, slope in zip(tab.embedded.beta, k, strict=True))
        error = tab.embedded.scale * (other - states[-1])
    return states[-1], error, k
