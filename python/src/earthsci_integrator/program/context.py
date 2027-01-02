"""What the functions that build a program share: the run and its numbering.

A program holds integers where the host holds names. The numbers are fixed when the run
is built, and every part of the runtime takes them from here.
"""

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import cached_property, partial
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np

from ..errors import ConfigError
from ..operators.interface import MapOperator, ReadingMap, SamplingOperator
from ..problem import Problem, RunOptions, RunSpec, StateVariable
from ..schedule import (
    AlternateMethod,
    CoupledNode,
    EveryNode,
    MapNode,
    Newton,
    NonlinearMethod,
    RunConfig,
    ScheduleNode,
    SolveNode,
    SplitExplicitNode,
    StepOptions,
    StrangNode,
    SubcycleNode,
    children,
    walk,
)
from .integrands import Integrand
from .storage import unique_indices

if TYPE_CHECKING:
    from .solve_attempts import Invocation


def keeps_jacobian(method: NonlinearMethod | AlternateMethod) -> bool:
    """Whether the method keeps a Jacobian across solves in its subcycle."""
    return isinstance(method.iteration, Newton) and method.iteration.chord == "subcycle"


def check_chord(node: ScheduleNode, inside: bool = False) -> None:
    """Check the scope of a kept Jacobian (spec/run-config.md §4.10)."""
    if isinstance(node, SolveNode):
        alternates = (a for a in node.method.recover if isinstance(a, AlternateMethod))
        if (not inside and keeps_jacobian(node.method)) or any(map(keeps_jacobian, alternates)):
            raise ConfigError(
                f"schedule node {node.id!r}: solve_chord_invalid: newton.chord "
                "'subcycle' requires the primary method of a solve inside a subcycle"
            )
    for child in children(node):
        check_chord(child, inside or isinstance(node, SubcycleNode))


@dataclass(frozen=True, kw_only=True)
class BuildContext:
    """A run and the number of each of its nodes.

    Each mapping goes from a node's id to its number. Numbers count from 0 in tree order,
    a node before its children and children in written order.
    """

    problem: Problem
    config: RunConfig
    options: RunOptions
    node_numbers: Mapping[str, int]
    """Every node."""
    leaf_numbers: Mapping[str, int]
    """`leaf`, `coupled` and `split_explicit` nodes: the entries of `Counts`."""
    table_numbers: Mapping[str, int]
    """Those whose steps the host computes: the first entries of `SegmentInputs.tables`."""
    subcycle_numbers: Mapping[str, int]
    """`subcycle` nodes whose substeps the host has: their tables follow those of the leaves.
    In a replay these are all of them."""
    adaptive_numbers: Mapping[str, int]
    """Those that choose their steps from an error estimate: the entries of `Carry.leaves`.
    A replay has none, because all of its leaves have tables."""
    solve_numbers: Mapping[str, int]
    """`solve` nodes: the entries of `Carry.warm` and of `Counts.solves`."""
    every_numbers: Mapping[str, int]
    """`every` nodes: the entries of `Carry.fired`."""
    held_numbers: Mapping[tuple[str, str], int]
    """The frozen operators with a period, by the ids of the node and the operator: the entries
    of `Carry.held`."""

    integrand: Integrand | None
    """The functional that the run accumulates over time."""

    in_parts: bool = False
    """Whether data can change inside a macro step, or a stream have a record there. The macro
    step is then cut into parts (`MacroParts`). Only a leaf that is the whole schedule lands on
    such times."""
    replayed: bool = False
    """Whether every choice of the run is taken from a tape."""
    for_adjoint: bool = False
    """Whether this is a replay that keeps what the adjoint of its steps reads."""
    kept_solves: Mapping[str, "Invocation"] = field(default_factory=dict)
    """The solves that keep Jacobians in the enclosing subcycle, by node id."""
    map_numbers: Mapping[str, int] = field(default_factory=dict)
    """`map` and `solve` nodes, and `coupled` nodes with algebraic unknowns, in a replay for an adjoint only.
    It keeps a model state for each of their invocations, which their cursors count. These
    follow those of the tables."""

    @property
    def keeps_states(self) -> bool:
        """Whether the program records the model state after every accepted step."""
        return self.options.accepted_states and not self.for_adjoint

    @property
    def has_limited_steps(self) -> bool:
        """Whether the program finds the macro steps, from limits."""
        return bool(self.config.step.limits) and not self.replayed

    @property
    def chosen_subcycles(self) -> tuple[SubcycleNode, ...]:
        """The `subcycle` nodes whose substeps the program chooses, and records for the host."""
        return tuple(
            node
            for node in walk(self.config.schedule)
            if isinstance(node, SubcycleNode) and node.n is None and not self.replayed
        )

    @cached_property
    def trial_observeds(self) -> Mapping[tuple[str, str], jax.ShapeDtypeStruct]:
        """The observeds that a leaf below a `subcycle` node with `tolerance.hold` holds over each
        trial, by the ids of the leaf and the observed: the entries of `Carry.trial`."""
        found = {}
        for node in walk(self.config.schedule):
            if not isinstance(node, SubcycleNode) or node.tolerance is None:
                continue
            for leaf in walk(node.child):
                for name in leaf.evaluated if isinstance(leaf, StepOptions) else ():
                    operator = self.problem.operators[name]
                    names = tuple(
                        each
                        for each in getattr(operator, "observeds", ())
                        if each in node.tolerance.hold
                    )
                    if names:
                        values = self.sample_shapes(name, names)
                        found.update({(leaf.id, each): values[each] for each in names})
        return found

    def sample_shapes(
        self, operator: str, names: tuple[str, ...]
    ) -> Mapping[str, jax.ShapeDtypeStruct]:
        """Return the shapes of observeds that an operator evaluates."""
        sample = partial(cast(SamplingOperator, self.problem.operators[operator]).sample, names)
        t = jax.ShapeDtypeStruct((), np.float64)
        args = self.problem.u0, self.problem.p, t, self.buffer_shapes
        values: Mapping[str, jax.ShapeDtypeStruct] = jax.eval_shape(sample, *args).values
        return values

    @property
    def map_cursors(self) -> int:
        """The position in `Carry.cursors` of the first map."""
        return len(self.table_numbers) + len(self.subcycle_numbers)

    @property
    def solve_cursors(self) -> int:
        """The position in `Carry.cursors` of the first `solve` node of a replay."""
        return self.map_cursors + len(self.map_numbers)

    def positions(self, node: StepOptions | SolveNode) -> np.ndarray:
        """Return the canonical positions of a node's states or unknowns, ascending.

        A state that only a frozen operator advances is one of them.
        """
        names = node.evaluated if isinstance(node, StepOptions) else node.operators
        writes = [self.problem.operators[name].writes for name in names]
        return unique_indices(np.concatenate(writes))

    def algebraic_rows(self, node: StepOptions) -> np.ndarray | None:
        """Return which of the `positions` of a node are algebraic unknowns, as bool, or `None`
        if none are."""
        solve = node.initialization if isinstance(node, CoupledNode) else None
        return None if solve is None else np.isin(self.positions(node), self.positions(solve))

    def states(self, node: StepOptions | SolveNode) -> tuple[StateVariable, ...]:
        """Return the states that a node advances or solves for, in the model's order."""
        first = set(self.positions(node).tolist())
        return tuple(state for state in self.problem.layout.variables if state.offset in first)

    @property
    def buffer_shapes(self) -> tuple[jax.ShapeDtypeStruct, ...]:
        """The shape of each of `SegmentInputs.buffers`."""
        kept = self.problem.kept
        shapes = [buffer.shape for buffer in self.problem.forcing]
        shapes += [] if kept is None else [(size,) for size in kept.sizes.values()]
        return tuple(jax.ShapeDtypeStruct(shape, np.float64) for shape in shapes)

    def ready_map(self, name: str) -> MapOperator:
        """Return a map operator that can be traced to learn the shape or size of a call.

        The observeds that a `sequence` hands on to it are zero.
        """
        zeros = {
            own: jnp.zeros(handed.sizes[observed])
            for handed in self.problem.handed
            for own, observed in handed.readers.get(name, {}).items()
        }
        operator = self.problem.maps[name]
        return cast(ReadingMap, operator).given(zeros) if zeros else operator

    @cached_property
    def decisions(self) -> Mapping[str, int]:
        """The number of decisions of each map that takes any, by id.

        The maps are those of a run that keeps its history, in the order of `Records.masks`.
        """
        if not self.options.history:
            return {}
        problem, t = self.problem, jax.ShapeDtypeStruct((), np.float64)
        forcing = self.buffer_shapes
        sizes = {
            node.id: jax.eval_shape(
                self.ready_map(node.operator).apply, problem.u0, problem.p, t, t, forcing
            ).mask.size
            for node in walk(self.config.schedule)
            if isinstance(node, MapNode)
        }
        return {node_id: size for node_id, size in sizes.items() if size > 0}

    @cached_property
    def solves(self) -> tuple[SolveNode, ...]:
        """The `solve` nodes, in the order of `solve_numbers`."""
        return tuple(node for node in walk(self.config.schedule) if isinstance(node, SolveNode))

    @cached_property
    def initializations(self) -> tuple[SolveNode, ...]:
        """The solves at the start of the invocations of the `coupled` nodes that have algebraic
        unknowns. Their entries of `Carry.warm` and `Counts.solves` follow those of `solves`."""
        return tuple(
            solve
            for node in walk(self.config.schedule)
            if isinstance(node, CoupledNode) and (solve := node.initialization) is not None
        )

    def last_pass_positions(self, node: SolveNode) -> np.ndarray:
        """Return the positions of the states that the `last_pass` of a `solve` node sets."""
        states = [self.problem.layout.positions(state) for state, _ in node.last_pass]
        return np.concatenate([np.empty(0, np.int64), *states])

    @cached_property
    def solve_widths(self) -> tuple[tuple[int, int], ...]:
        """For each `solve` node, the unknowns and the values of its `last_pass`."""
        return tuple(
            (self.positions(node).size, self.last_pass_positions(node).size) for node in self.solves
        )

    @cached_property
    def clip_bytes(self) -> int:
        """The bytes of a row of `ClipRecords.states`: a bit for each state of the largest leaf
        that clips its states, or 0 for a run that records no clipping."""
        sizes = [
            self.positions(node).size
            for node in walk(self.config.schedule)
            if isinstance(node, StepOptions) and node.domain.clips
        ]
        records = self.options.history and not self.replayed
        return (max(sizes, default=0) + 7) // 8 if records else 0

    @property
    def recorded_leaves(self) -> tuple[str, ...]:
        """The leaves whose steps the program computes, and records for the host."""
        return tuple(
            node.id
            for node in walk(self.config.schedule)
            if isinstance(node, StepOptions) and node.id not in self.table_numbers
        )


def build_context(
    spec: RunSpec, *, replayed: bool = False, for_adjoint: bool = False
) -> BuildContext:
    """Return the context of a run, or of a replay, in which the host has every leaf's steps.

    `for_adjoint` asks for a replay that keeps what an adjoint reads.
    """
    replayed = replayed or for_adjoint
    root = spec.config.schedule
    check_chord(root)
    nodes = tuple(walk(root))
    leaves = [node for node in nodes if isinstance(node, StepOptions)]
    timed = _with_host_times(root, spec.config.step.dt is not None)
    output = spec.config.output
    writes_streams = output is not None and bool(output.sinks)
    return BuildContext(
        problem=spec.problem,
        config=spec.config,
        options=spec.options,
        node_numbers=_number(node.id for node in nodes),
        leaf_numbers=_number(
            node.id for node in nodes if isinstance(node, StepOptions | SplitExplicitNode)
        ),
        table_numbers=_number(leaf.id for leaf in leaves if replayed or leaf.id in timed),
        subcycle_numbers=_number(
            node.id
            for node in nodes
            if isinstance(node, SubcycleNode) and (replayed or node.id in timed)
        ),
        adaptive_numbers=_number(leaf.id for leaf in leaves if leaf.is_adaptive and not replayed),
        solve_numbers=_number(node.id for node in nodes if isinstance(node, SolveNode)),
        every_numbers=_number(node.id for node in nodes if isinstance(node, EveryNode)),
        held_numbers=_number(
            (node.id, entry.operator)
            for node in nodes
            if isinstance(node, StepOptions | SplitExplicitNode)
            for entry in node.frozen
            if entry.period is not None
        ),
        integrand=Integrand.of(spec.config, spec.problem),
        in_parts=(
            isinstance(root, StepOptions)
            and not root.takes_one_step
            and (spec.forcing_times.size > 0 or (writes_streams and not replayed))
            # Every change ends a macro step that limits choose.
            and not spec.config.step.limits
            # The reverse sweep takes every step of such a leaf as a macro step.
            and not for_adjoint
        ),
        replayed=replayed,
        for_adjoint=for_adjoint,
        map_numbers=_number(
            node.id
            for node in nodes
            if for_adjoint
            and (
                isinstance(node, MapNode | SolveNode)
                or (isinstance(node, CoupledNode) and node.initialization is not None)
            )
        ),
    )


def _number[Name](names: Iterable[Name]) -> dict[Name, int]:
    return {name: number for number, name in enumerate(names)}


def _with_host_times(node: ScheduleNode, interval_known: bool, once: bool = True) -> frozenset[str]:
    """Return the ids of the leaves and `subcycle` nodes whose steps do not depend on the state.

    `interval_known` says whether the host can compute the node's intervals, and `once` whether
    it runs at most once in a macro step. The clock follows the last firing of an `every` node
    from macro step to macro step only, so below one that can fire twice in the same it has no
    times.
    """
    if isinstance(node, StepOptions):
        return frozenset({node.id} if interval_known and not node.is_adaptive else ())
    own: frozenset[str] = frozenset()
    if isinstance(node, SubcycleNode):
        interval_known, once = interval_known and node.n is not None, False
        own = frozenset({node.id} if interval_known else ())
    elif isinstance(node, EveryNode):
        interval_known = interval_known and once
    below = children(node)
    return own.union(
        *(
            _with_host_times(
                child, interval_known, once and not (isinstance(node, StrangNode) and i > 0)
            )
            for i, child in enumerate(reversed(below))
        )
    )


def visits_per_macro_step(
    node: ScheduleNode, most_substeps: Mapping[str, int] = {}
) -> Counter[str]:
    """Return how often a node and each below it run in a macro step, at most.

    `most_substeps` has the most substeps of an invocation of `subcycle` nodes that choose
    them. Without it they count as one.
    """
    visits = Counter({node.id: 1})
    below = children(node)
    for i, child in enumerate(reversed(below)):
        times = 2 if isinstance(node, StrangNode) and i > 0 else 1
        if isinstance(node, SubcycleNode):
            times = most_substeps.get(node.id, 1) if node.n is None else node.n
        for node_id, count in visits_per_macro_step(child, most_substeps).items():
            visits[node_id] += times * count
    return visits
