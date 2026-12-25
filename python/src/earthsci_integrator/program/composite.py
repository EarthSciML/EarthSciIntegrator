"""The nodes that run other nodes, and the map node."""

from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import chain
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.extend.core import Jaxpr, subjaxprs

from ..errors import UnsupportedError
from ..numerics import call_operator
from ..operators.interface import DocumentFault, Forcing, ReadingMap
from ..schedule import (
    MapNode,
    ScheduleNode,
    SequenceNode,
    SolveNode,
    SplitExplicitNode,
    StepOptions,
    StrangNode,
    SubcycleNode,
    walk,
)
from ..time_arithmetic import midpoint
from . import nodes
from .bindings import as_index, bind_parameters, increment_positions, state_changes
from .carry import Carry, Interval, Local, NodeFunction, SegmentInputs, make_interval
from .context import BuildContext
from .records import append_mask
from .status import ReturnCode, first_document_fault

_LARGE_OPERATOR = 2000
"""The operations above which `compile_size="auto"` compiles an operator of a `strang`
node once rather than twice. A larger program costs more to compile than a loop to run."""


def build_sequence(node: SequenceNode, context: BuildContext) -> NodeFunction:
    """Return the function of a `sequence` node. Without children it changes nothing."""
    functions = [nodes.build_node(child, context) for child in node.children]
    ids = [child.id for child in node.children]
    # For each child, the earlier child and the states of each increment it reads.
    reads: list[list[tuple[int, np.ndarray]]] = [
        [
            (ids.index(binding.source), increment_positions(binding.states, child.id, context))
            for binding in child.uses_increment
        ]
        if isinstance(child, StepOptions | MapNode | SolveNode)
        else []
        for child in node.children
    ]

    groups = [handed for handed in context.problem.handed if handed.node == node.id]

    def advance(
        carry: Carry, local: Local, interval: Interval, inputs: SegmentInputs
    ) -> tuple[Carry, Local]:
        states = [carry.u]  # before the first child and after each
        values: dict[int, Mapping[str, jax.Array]] = {}  # of each group that has begun
        for k, (child, function) in enumerate(zip(node.children, functions, strict=True)):
            increments = tuple(
                state_changes(states[source], states[source + 1], positions)
                for source, positions in reads[k]
            )
            handed: dict[str, jax.Array] = {}
            for number, group in enumerate(groups):
                if group.first == k:
                    samples = call_operator(
                        group.sample, carry.u, carry.p, interval.t0, inputs.buffers
                    )
                    values[number] = samples.values
                    carry = _checked(
                        carry, samples.fault, context.node_numbers[child.id], interval.t0
                    )
                if isinstance(child, MapNode) and group.first <= k <= group.last:
                    names = group.readers.get(child.operator, {})
                    handed |= {own: values[number][name] for own, name in names.items()}
            shared = local._replace(increments=increments, handed=handed)
            carry, _ = function(carry, shared, interval, inputs)
            states.append(carry.u)
        return carry, local

    return advance


def _checked(carry: Carry, fault: DocumentFault, node: int, t: jax.Array) -> Carry:
    """Return `carry` with a failed check of a document that a node evaluated at `t`."""
    status = first_document_fault(
        carry.status,
        fault,
        node=node,
        macro_index=carry.clock.macro_index,
        macro_t=carry.clock.t,
        node_t=t,
    )
    return carry._replace(status=status)


def build_strang(node: StrangNode, context: BuildContext) -> NodeFunction:
    """Return the function of a `strang` node.

    All children but the last run over the first half of the interval, the last runs over
    the whole of it, and the others run again over the second half in reverse order.
    `context.options.compile_size` decides whether each child is traced twice or once.
    """
    functions = [nodes.build_node(child, context) for child in node.children]

    def advance(
        carry: Carry, local: Local, interval: Interval, inputs: SegmentInputs
    ) -> tuple[Carry, Local]:
        return run_visits(
            [
                lambda state, part, function=function: function(*state, part, inputs)
                for function in functions
            ],
            (carry, local),
            strang_visits(len(functions), interval),
            once=compiles_children_once(
                node, context, carry.u, carry.p, carry.clock.t, inputs.buffers
            ),
        )

    return advance


def strang_visits(count: int, interval: Interval) -> list[tuple[int, Interval]]:
    """Return the number of the child and the interval of each invocation, in order."""
    last = count - 1
    middle = midpoint(jnp, interval.t0, interval.t1)
    first_half = make_interval(interval.t0, middle, interval.macro_dt)
    second_half = make_interval(middle, interval.t1, interval.macro_dt)
    return [
        *((child, first_half) for child in range(last)),
        (last, interval),
        *((child, second_half) for child in reversed(range(last))),
    ]


def run_visits[State](
    functions: Sequence[Callable[[State, Interval], State]],
    state: State,
    visits: Sequence[tuple[int, Interval]],
    *,
    once: bool,
) -> State:
    """Apply to `state` the function of each visit in turn. With `once` each is traced once."""
    if not once:
        for child, part in visits:
            state = functions[child](state, part)
        return state

    def visit(state: State, which: tuple[jax.Array, Interval]) -> tuple[State, None]:
        child, part = which
        branches = [
            lambda state, function=function: function(state, part) for function in functions
        ]
        return lax.switch(child, branches, state), None

    children = jnp.array([child for child, _ in visits])
    parts = jax.tree.map(lambda *times: jnp.stack(times), *(part for _, part in visits))
    return lax.scan(visit, state, (children, parts))[0]


def compiles_children_once(
    node: StrangNode,
    context: BuildContext,
    u: jax.Array | np.ndarray,
    p: jax.Array,
    t: jax.Array,
    forcing: Forcing,
) -> bool:
    """Whether `compile_size` asks for a loop over the invocations of a node's children."""
    compile_size = context.options.compile_size
    return compile_size == "loop" or (
        compile_size == "auto"
        and _has_large_operator(node.children[:-1], context, u, p, t, forcing)
    )


def build_subcycle(node: SubcycleNode, context: BuildContext) -> NodeFunction:
    """Return the function of a `subcycle` node with `n` equal substeps.

    The substeps are the iterations of one device loop, so the program does not grow with
    `n`. They start at the times of the node's table, each ends where the next one starts,
    and the last ends at the end of the node's interval.
    """
    refused = {
        "a subcycle with limits": bool(node.limits),
        "a subcycle with tolerance": node.tolerance is not None,
        "a subcycle with group": bool(node.group),
        "a subcycle whose interval depends on the state": node.id not in context.subcycle_numbers,
    }
    for construct, present in refused.items():
        if present:
            raise UnsupportedError(construct, node.id)
    n = node.n
    assert n is not None  # such a node is numbered
    function = nodes.build_node(node.child, context)
    table_number = len(context.table_numbers) + context.subcycle_numbers[node.id]

    def advance(
        carry: Carry, local: Local, interval: Interval, inputs: SegmentInputs
    ) -> tuple[Carry, Local]:
        starts = inputs.tables[table_number].t
        first = carry.cursors[table_number, 1]

        def substep(i: jax.Array, state: tuple[Carry, Local]) -> tuple[Carry, Local]:
            row = first + i
            end = jnp.where(i == n - 1, interval.t1, starts[row + 1])
            return function(*state, make_interval(starts[row], end, interval.macro_dt), inputs)

        used = jnp.array([1, n], jnp.int32)
        carry = carry._replace(cursors=carry.cursors.at[table_number].add(used))
        return lax.fori_loop(0, n, substep, (carry, local))

    return advance


def build_map(node: MapNode, context: BuildContext) -> NodeFunction:
    """Return the function of a `map` node.

    The operator is evaluated at the start of the interval, from the state and parameters
    before the map, and then all its targets are assigned at once. Nothing is assigned
    when a check of the operator fails or an earlier node has met a fault.
    """
    operator = context.problem.maps[node.operator]
    writes, param_writes = as_index(operator.writes), as_index(operator.param_writes)
    bind = bind_parameters(node, context)
    node_number = context.node_numbers[node.id]
    number = context.map_numbers.get(node.id)
    decides = list(context.decisions).index(node.id) if node.id in context.decisions else None

    def advance(
        carry: Carry, local: Local, interval: Interval, inputs: SegmentInputs
    ) -> tuple[Carry, Local]:
        ready = cast(ReadingMap, operator).given(local.handed) if local.handed else operator
        result = call_operator(
            ready.apply,
            carry.u,
            bind(carry.p, local, interval, interval.dt),
            interval.t0,
            interval.dt,
            inputs.buffers,
        )
        if number is not None:
            place = context.map_cursors + number, 0
            kept = carry.records.kept
            assert kept is not None  # such a replay has it
            kept = kept.with_state(number, carry.cursors[place], carry.u)
            carry = carry._replace(
                cursors=carry.cursors.at[place].add(1), records=carry.records._replace(kept=kept)
            )
        carry = _checked(carry, result.fault, node_number, interval.t0)
        usable = carry.status.code == ReturnCode.Success

        def assign(old: jax.Array, where: slice | np.ndarray, value: jax.Array) -> jax.Array:
            return old.at[where].set(jnp.where(usable, value, old[where]))

        assigned = carry._replace(
            u=assign(carry.u, writes, result.value),
            p=assign(carry.p, param_writes, result.parameters),
        )
        if decides is not None:
            assigned = assigned._replace(
                records=append_mask(assigned.records, decides, result.mask)
            )
        return assigned, local

    return advance


def _has_large_operator(
    subtrees: Iterable[ScheduleNode],
    context: BuildContext,
    u: jax.Array | np.ndarray,
    p: jax.Array,
    t: jax.Array,
    forcing: Forcing,
) -> bool:
    """Whether an operator under `subtrees` has more than `_LARGE_OPERATOR` operations."""
    problem = context.problem
    for node in chain.from_iterable(map(walk, subtrees)):
        sizes: Iterable[int] = ()
        if isinstance(node, StepOptions | SplitExplicitNode):
            sizes = (
                _operations(problem.operators[name].rhs, u, p, t, forcing)
                for name in node.operators
            )
        elif isinstance(node, MapNode):
            sizes = (_operations(context.ready_map(node.operator).apply, u, p, t, t, forcing),)
        if any(size > _LARGE_OPERATOR for size in sizes):
            return True
    return False


def _operations(function: Callable, *args: object) -> int:
    """Return the number of operations JAX traces for a call, those in loop bodies once."""

    def count(jaxpr: Jaxpr) -> int:
        return len(jaxpr.eqns) + sum(map(count, subjaxprs(jaxpr)))

    return count(jax.make_jaxpr(function)(*args).jaxpr)
