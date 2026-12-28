"""The nodes that run other nodes, and the map node."""

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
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
    walk,
)
from ..time_arithmetic import fires_in, midpoint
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


class Passed(NamedTuple):
    """What the children of a `sequence` pass on to those after them."""

    states: tuple[jax.Array, ...]
    """The model state before the first child and after each that has run."""
    handed: Mapping[int, Mapping[str, jax.Array]]
    """The values of each group of handed-on observeds that has begun, by its number."""


type HandedToLimits = Mapping[str, Mapping[str, jax.Array]]
"""For each step limit that reads handed-on observeds, their values by its own names."""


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
                if group.first == k and number not in values:
                    carry, values[number] = self._begin(group, carry, interval.t0, inputs)
                if isinstance(child, MapNode) and group.first <= k <= group.last:
                    names = group.readers.get(child.operator, {})
                    handed |= {own: values[number][name] for own, name in names.items()}
            shared = local._replace(increments=increments, handed=handed)
            carry, _ = self.functions[k](carry, shared, interval, inputs)
            states.append(carry.u)
        return carry, Passed(tuple(states), values)

    def _begin(
        self, group: HandedObserveds, carry: Carry, t: jax.Array, inputs: SegmentInputs
    ) -> tuple[Carry, Mapping[str, jax.Array]]:
        """Return the values of a group at the entry of its first child."""
        samples = call_operator(group.sample, carry.u, carry.p, t, inputs.buffers)
        child = self.context.node_numbers[self.node.children[group.first].id]
        return _checked(carry, samples.fault, child, t), samples.values

    def before_limits(
        self, first: int, carry: Carry, passed: Passed, t: jax.Array, inputs: SegmentInputs
    ) -> tuple[Carry, Passed, HandedToLimits]:
        """Evaluate the groups that limits read at the entry of child `first`, and return what
        each limit reads (spec/plan.md §6.14)."""
        values, read = dict(passed.handed), dict[str, dict[str, jax.Array]]()
        for number, group in enumerate(self.groups):
            if group.first == first and group.limit_readers:
                carry, values[number] = self._begin(group, carry, t, inputs)
                for limit, names in group.limit_readers.items():
                    own = {name: values[number][observed] for name, observed in names.items()}
                    read.setdefault(limit, {}).update(own)
        return carry, passed._replace(handed=values), read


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
    before_limits: Callable[
        [Carry, Passed, jax.Array, SegmentInputs], tuple[Carry, Passed, HandedToLimits]
    ]
    """Evaluates, at a time between the two, what the limits read of what `rest` hands on."""

    @classmethod
    def of(cls, node: ScheduleNode, after: str | None, context: BuildContext) -> "Staged":
        if after is None and not _hands_to_limits(node, context):
            function = nodes.build_node(node, context)
            return cls(
                lambda carry, local, t, inputs: (carry, Passed((), {})),
                lambda carry, local, passed, interval, inputs: function(
                    carry, local, interval, inputs
                )[0],
                lambda carry, passed, t, inputs: (carry, passed, {}),
            )
        assert isinstance(node, SequenceNode)  # checked where the configuration is read
        whole = _Children.of(node, context)
        first = 0
        if after is not None:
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

        return cls(lead, rest, partial(whole.before_limits, first))


def _hands_to_limits(node: ScheduleNode, context: BuildContext) -> bool:
    return any(each.node == node.id and each.limit_readers for each in context.problem.handed)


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
    limits = StepLimits.of(step.limits, step.resolution, root.id, context, of_macro_step=True)

    def advance(carry: Carry, inputs: SegmentInputs) -> tuple[Carry, Interval]:
        t = carry.clock.t
        carry, passed = staged.lead(carry, Local(), t, inputs)
        # The time is one of the stops or lies between two, bit for bit.
        stop = inputs.stops[jnp.searchsorted(inputs.stops, t, side="right")]
        carry, end = limits.next_end(carry, t, stop, inputs, {})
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
