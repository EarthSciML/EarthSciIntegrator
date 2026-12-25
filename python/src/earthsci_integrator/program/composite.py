"""The nodes that run other nodes, and the map node."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from itertools import chain
from typing import NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.extend.core import Jaxpr, subjaxprs

from ..errors import UnsupportedError
from ..numerics import call_operator
from ..operators.interface import DocumentFault, Forcing, HandedObserveds, ReadingMap
from ..schedule import (
    EveryNode,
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
from ..time_arithmetic import fires_in, midpoint, substep_bounds
from . import nodes
from .bindings import as_index, bind_parameters, increment_positions, state_changes
from .carry import (
    Carry,
    Interval,
    Local,
    MacroStepFunction,
    NodeFunction,
    SegmentInputs,
    SegmentProgram,
    make_interval,
)
from .context import BuildContext
from .limits import StepLimits
from .records import append_mask
from .segment import build_segment, repeat_macro_step
from .status import ReturnCode, first_document_fault

_LARGE_OPERATOR = 2000
"""The operations above which `compile_size="auto"` compiles an operator of a `strang`
node once rather than twice. A larger program costs more to compile than a loop to run."""

MOST_SUBSTEPS = 1_000_000
"""The substeps an invocation of a `subcycle` node may choose. The specification sets no bound,
and this one is that of the step attempts of a leaf (spec/methods.md §12)."""


class Passed(NamedTuple):
    """What the children of a `sequence` pass on to those after them."""

    states: tuple[jax.Array, ...]
    """The model state before the first child and after each that has run."""
    handed: Mapping[int, Mapping[str, jax.Array]]
    """The values of each group of handed-on observeds that has begun, by its number."""


@dataclass(frozen=True, eq=False)
class _Children:
    """Runs the children of a `sequence` node, some at a time."""

    node: SequenceNode
    functions: tuple[NodeFunction, ...]
    reads: tuple[tuple[tuple[int, np.ndarray], ...], ...]
    """For each child, the earlier child and the states of each increment it reads."""
    groups: tuple[HandedObserveds, ...]
    context: BuildContext

    @classmethod
    def of(cls, node: SequenceNode, context: BuildContext) -> "_Children":
        ids = [child.id for child in node.children]
        return cls(
            node,
            tuple(nodes.build_node(child, context) for child in node.children),
            tuple(
                tuple(
                    (
                        ids.index(binding.source),
                        increment_positions(binding.states, child.id, context),
                    )
                    for binding in child.uses_increment
                )
                if isinstance(child, StepOptions | MapNode | SolveNode)
                else ()
                for child in node.children
            ),
            tuple(handed for handed in context.problem.handed if handed.node == node.id),
            context,
        )

    def run(
        self,
        which: range,
        carry: Carry,
        local: Local,
        passed: Passed,
        interval: Interval,
        inputs: SegmentInputs,
    ) -> tuple[Carry, Passed]:
        """Run the children `which`, those before them having passed on `passed`."""
        states, values = list(passed.states), dict(passed.handed)
        for k in which:
            child = self.node.children[k]
            increments = tuple(
                state_changes(states[source], states[source + 1], positions)
                for source, positions in self.reads[k]
            )
            handed: dict[str, jax.Array] = {}
            for number, group in enumerate(self.groups):
                if group.first == k:
                    samples = call_operator(
                        group.sample, carry.u, carry.p, interval.t0, inputs.buffers
                    )
                    values[number] = samples.values
                    number_of_child = self.context.node_numbers[child.id]
                    carry = _checked(carry, samples.fault, number_of_child, interval.t0)
                if isinstance(child, MapNode) and group.first <= k <= group.last:
                    names = group.readers.get(child.operator, {})
                    handed |= {own: values[number][name] for own, name in names.items()}
            shared = local._replace(increments=increments, handed=handed)
            carry, _ = self.functions[k](carry, shared, interval, inputs)
            states.append(carry.u)
        return carry, Passed(tuple(states), values)


def build_sequence(node: SequenceNode, context: BuildContext) -> NodeFunction:
    """Return the function of a `sequence` node. Without children it changes nothing."""
    whole = _Children.of(node, context)

    def advance(
        carry: Carry, local: Local, interval: Interval, inputs: SegmentInputs
    ) -> tuple[Carry, Local]:
        every = range(len(node.children))
        carry, _ = whole.run(every, carry, local, Passed((carry.u,), {}), interval, inputs)
        return carry, local

    return advance


@dataclass(frozen=True, eq=False)
class Staged:
    """A node whose first children run before the size of its interval is known.

    They are the children of a `sequence` up to the one that `after` names, and there are none
    without `after` (spec/run-config.md §4.8 and §5).
    """

    lead: Callable[[Carry, Local, jax.Array, SegmentInputs], tuple[Carry, Passed]]
    """Runs them at a time."""
    rest: Callable[[Carry, Local, Passed, Interval, SegmentInputs], Carry]
    """Runs what follows them over the interval."""

    @classmethod
    def of(cls, node: ScheduleNode, after: str | None, context: BuildContext) -> "Staged":
        if after is None:
            function = nodes.build_node(node, context)
            return cls(
                lambda carry, local, t, inputs: (carry, Passed((), {})),
                lambda carry, local, passed, interval, inputs: function(
                    carry, local, interval, inputs
                )[0],
            )
        assert isinstance(node, SequenceNode)  # checked where the configuration is read
        whole = _Children.of(node, context)
        first = [child.id for child in node.children].index(after) + 1

        def lead(
            carry: Carry, local: Local, t: jax.Array, inputs: SegmentInputs
        ) -> tuple[Carry, Passed]:
            start = Passed((carry.u,), {})
            return whole.run(range(first), carry, local, start, make_interval(t, t), inputs)

        def rest(
            carry: Carry, local: Local, passed: Passed, interval: Interval, inputs: SegmentInputs
        ) -> Carry:
            others = range(first, len(node.children))
            return whole.run(others, carry, local, passed, interval, inputs)[0]

        return cls(lead, rest)


def build_root(context: BuildContext) -> NodeFunction:
    """Return the function of the whole schedule over a macro step whose size is known."""
    staged = Staged.of(context.config.schedule, context.config.step.after, context)

    def advance(
        carry: Carry, local: Local, interval: Interval, inputs: SegmentInputs
    ) -> tuple[Carry, Local]:
        carry, passed = staged.lead(carry, local, interval.t0, inputs)
        return staged.rest(carry, local, passed, interval, inputs), local

    return advance


def build_program(context: BuildContext) -> SegmentProgram:
    """Return the segment program of a run, not compiled."""
    if context.has_limited_steps:
        return repeat_macro_step(build_limited_step(context))
    return build_segment(build_root(context))


def build_limited_step(context: BuildContext) -> MacroStepFunction:
    """Return the function of a macro step whose size `step.limits` chooses."""
    root, step = context.config.schedule, context.config.step
    staged = Staged.of(root, step.after, context)
    limits = StepLimits.of(step.limits, step.resolution, root.id, context)

    def advance(carry: Carry, inputs: SegmentInputs) -> tuple[Carry, Interval]:
        t = carry.clock.t
        carry, passed = staged.lead(carry, Local(), t, inputs)
        # The time is one of the stops or lies between two, bit for bit.
        stop = inputs.stops[jnp.searchsorted(inputs.stops, t, side="right")]
        carry, end = limits.next_end(carry, t, stop, inputs)
        interval = make_interval(t, end)
        return staged.rest(carry, Local(), passed, interval, inputs), interval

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
    last = len(functions) - 1
    compile_size = context.options.compile_size

    def advance(
        carry: Carry, local: Local, interval: Interval, inputs: SegmentInputs
    ) -> tuple[Carry, Local]:
        middle = midpoint(jnp, interval.t0, interval.t1)
        first_half = make_interval(interval.t0, middle, interval.macro_dt)
        second_half = make_interval(middle, interval.t1, interval.macro_dt)
        visits = [
            *((child, first_half) for child in range(last)),
            (last, interval),
            *((child, second_half) for child in reversed(range(last))),
        ]
        once = compile_size == "loop" or (
            compile_size == "auto"
            and _has_large_operator(node.children[:-1], context, carry, inputs.buffers)
        )
        if not once:
            for child, part in visits:
                carry, local = functions[child](carry, local, part, inputs)
            return carry, local

        def visit(
            state: tuple[Carry, Local], which: tuple[jax.Array, Interval]
        ) -> tuple[tuple[Carry, Local], None]:
            child, part = which
            branches = [
                lambda state, function=function: function(*state, part, inputs)
                for function in functions
            ]
            return lax.switch(child, branches, state), None

        children = jnp.array([child for child, _ in visits])
        parts = jax.tree.map(lambda *times: jnp.stack(times), *(part for _, part in visits))
        (carry, local), _ = lax.scan(visit, (carry, local), (children, parts))
        return carry, local

    return advance


def build_subcycle(node: SubcycleNode, context: BuildContext) -> NodeFunction:
    """Return the function of a `subcycle` node.

    The substeps are the iterations of one device loop, so the program does not grow with
    their number. Each ends where the next one starts, and the last at the end of the node's
    interval.
    """
    for construct, present in {
        "a subcycle with tolerance": node.tolerance is not None,
        "a subcycle with group": bool(node.group),
    }.items():
        if present:
            raise UnsupportedError(construct, node.id)
    staged = Staged.of(node.child, node.after, context)
    if node.id in context.subcycle_numbers:
        return _with_table_substeps(node, context, staged)
    if node.n is None:
        return _with_limited_substeps(node, context, staged)
    return _with_equal_substeps(node.n, staged)


def _with_table_substeps(node: SubcycleNode, context: BuildContext, staged: Staged) -> NodeFunction:
    """Return the function of a `subcycle` node whose substeps the host has."""
    table_number = len(context.table_numbers) + context.subcycle_numbers[node.id]

    def advance(
        carry: Carry, local: Local, interval: Interval, inputs: SegmentInputs
    ) -> tuple[Carry, Local]:
        table = inputs.tables[table_number]
        starts, (invocation, first) = table.t, carry.cursors[table_number]
        n = table.steps[invocation] if node.n is None else jnp.int32(node.n)

        def substep(i: jax.Array, carry: Carry) -> Carry:
            row = first + i
            end = jnp.where(i == n - 1, interval.t1, starts[row + 1])
            carry, passed = staged.lead(carry, local, starts[row], inputs)
            part = make_interval(starts[row], end, interval.macro_dt)
            return staged.rest(carry, local, passed, part, inputs)

        used = jnp.stack([jnp.int32(1), n])
        carry = carry._replace(cursors=carry.cursors.at[table_number].add(used))
        return lax.fori_loop(0, node.n or n, substep, carry), local

    return advance


def _with_equal_substeps(n: int, staged: Staged) -> NodeFunction:
    """Return the function of a `subcycle` node of `n` substeps, which the program computes."""

    def advance(
        carry: Carry, local: Local, interval: Interval, inputs: SegmentInputs
    ) -> tuple[Carry, Local]:
        def substep(i: jax.Array, carry: Carry) -> Carry:
            start, end = substep_bounds(jnp, interval.t0, interval.t1, n, i)
            carry, passed = staged.lead(carry, local, start, inputs)
            part = make_interval(start, end, interval.macro_dt)
            return staged.rest(carry, local, passed, part, inputs)

        return lax.fori_loop(0, n, substep, carry), local

    return advance


class Substeps(NamedTuple):
    """What the loop over substeps that the program chooses carries."""

    carry: Carry
    t: jax.Array
    """f64: the start of the next one."""
    taken: jax.Array
    """int32"""


def run_substeps(
    take: Callable[[Substeps], Substeps],
    start: Substeps,
    end: jax.Array,
    limits: StepLimits,
) -> Carry:
    """Take substeps until one reaches `end`, and return the carry after the last.

    The loop also ends at a fault, when a record does not fit, and after `MOST_SUBSTEPS`, which
    is the failure `ReturnCode.MaxIters`.
    """

    def keep_going(state: Substeps) -> jax.Array:
        carry = state.carry
        usable = (carry.status.code == ReturnCode.Success) & ~carry.records.full
        return (state.t < end) & usable & (state.taken < MOST_SUBSTEPS)

    state = lax.while_loop(keep_going, take, start)
    unfinished = (state.t < end) & (state.taken >= MOST_SUBSTEPS)
    return limits.fault(state.carry, state.t, unfinished, ReturnCode.MaxIters)


def _with_limited_substeps(
    node: SubcycleNode, context: BuildContext, staged: Staged
) -> NodeFunction:
    """Return the function of a `subcycle` node whose substeps its limits choose."""
    limits = StepLimits.of(node.limits, node.resolution, node.id, context)

    def advance(
        carry: Carry, local: Local, interval: Interval, inputs: SegmentInputs
    ) -> tuple[Carry, Local]:
        def substep(state: Substeps) -> Substeps:
            carry, t, taken = state
            carry, passed = staged.lead(carry, local, t, inputs)
            carry, end = limits.next_end(carry, t, interval.t1, inputs)
            part = make_interval(t, end, interval.macro_dt)
            carry = staged.rest(carry, local, passed, part, inputs)
            return Substeps(carry, end, taken + 1)

        start = Substeps(carry, interval.t0, jnp.int32(0))
        return run_substeps(substep, start, interval.t1, limits), local

    return advance


def build_every(node: EveryNode, context: BuildContext) -> NodeFunction:
    """Return the function of an `every` node.

    When a firing time lies in its interval, its child runs from the end of the firing before,
    or the start of the run, to the end of the interval. Otherwise nothing happens
    (spec/run-config.md §4.9).
    """
    if node.hold != "none":
        raise UnsupportedError("an every node with hold 'tendency'", node.id)
    function = nodes.build_node(node.child, context)
    number = context.every_numbers[node.id]

    def advance(
        carry: Carry, local: Local, interval: Interval, inputs: SegmentInputs
    ) -> tuple[Carry, Local]:
        def fire(carry: Carry) -> Carry:
            inside = local._replace(not_before=jnp.maximum(local.not_before, interval.t0))
            whole = make_interval(carry.fired[number], interval.t1, interval.macro_dt)
            carry, _ = function(carry, inside, whole, inputs)
            return carry._replace(fired=carry.fired.at[number].set(interval.t1))

        fires = fires_in(jnp, node.period, node.phase, interval.t0, interval.t1)
        return lax.cond(fires, fire, lambda carry: carry, carry), local

    return advance


def build_map(node: MapNode, context: BuildContext) -> NodeFunction:
    """Return the function of a `map` node.

    The operator is evaluated at the start of the interval, or of the interval in which an
    `every` node around it fires if that is later, from the state and parameters before the map.
    Then all its targets are assigned at once. Nothing is assigned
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
        t = jnp.maximum(interval.t0, local.not_before)
        ready = cast(ReadingMap, operator).given(local.handed) if local.handed else operator
        result = call_operator(
            ready.apply,
            carry.u,
            bind(carry.p, local, interval, interval.dt),
            t,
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
        carry = _checked(carry, result.fault, node_number, t)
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
    subtrees: Iterable[ScheduleNode], context: BuildContext, carry: Carry, forcing: Forcing
) -> bool:
    """Whether an operator under `subtrees` has more than `_LARGE_OPERATOR` operations."""
    problem, u, p, t = context.problem, carry.u, carry.p, carry.clock.t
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
