"""What the functions that build a program share: the run and its numbering.

A program holds integers where the host holds names. The numbers are fixed when the run
is built, and every part of the runtime takes them from here.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np

from ..operators.interface import MapOperator, ReadingMap
from ..problem import Problem, RunOptions, RunSpec, StateVariable
from ..schedule import (
    EveryNode,
    MapNode,
    RunConfig,
    ScheduleNode,
    SolveNode,
    SplitExplicitNode,
    StepOptions,
    SubcycleNode,
    children,
    walk,
)
from .integrands import Integrand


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
    """`subcycle` nodes of `n` equal substeps, whose tables follow those of the leaves."""
    adaptive_numbers: Mapping[str, int]
    """Those that choose their steps from an error estimate: the entries of `Carry.leaves`.
    A replay has none, because all of its leaves have tables."""
    solve_numbers: Mapping[str, int]
    """`solve` nodes: the entries of `Carry.warm` and of `Counts.solves`."""
    every_numbers: Mapping[str, int]
    """`every` nodes: the entries of `Carry.fired` and the columns of `SegmentInputs.fires`."""
    held_numbers: Mapping[tuple[str, str], int]
    """The frozen operators with a period of `split_explicit` nodes, by the ids of the node and
    the operator: the entries of `Carry.held`."""

    integrand: Integrand | None
    """The functional that the run accumulates over time."""

    replayed: bool = False
    """Whether this is a replay, in which each `solve` node takes the solution of a tape."""
    for_adjoint: bool = False
    """Whether this is a replay that keeps what the adjoint of its steps reads."""
    map_numbers: Mapping[str, int] = field(default_factory=dict)
    """`map` nodes, in a replay for an adjoint only. Their cursors, which count invocations,
    follow those of the tables."""

    @property
    def map_cursors(self) -> int:
        """The position in `Carry.cursors` of the first map."""
        return len(self.table_numbers) + len(self.subcycle_numbers)

    @property
    def solve_cursors(self) -> int:
        """The position in `Carry.cursors` of the first `solve` node of a replay."""
        return self.map_cursors + len(self.map_numbers)

    def positions(self, node: StepOptions | SolveNode) -> np.ndarray:
        """Return the canonical positions of a leaf's states, ascending."""
        writes = [self.problem.operators[name].writes for name in node.operators]
        return np.unique(np.concatenate(writes))

    def states(self, node: StepOptions | SolveNode) -> tuple[StateVariable, ...]:
        """Return the states that a node advances or solves for, in the model's order."""
        first = set(self.positions(node).tolist())
        return tuple(state for state in self.problem.layout.variables if state.offset in first)

    @property
    def buffer_shapes(self) -> tuple[jax.ShapeDtypeStruct, ...]:
        """The shape of each of `SegmentInputs.buffers`."""
        kept = self.problem.kept
        shapes = [data.shape for data in self.problem.forcing]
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
        that clips its states, or 0 for a run that keeps no history."""
        sizes = [
            self.positions(node).size
            for node in walk(self.config.schedule)
            if isinstance(node, StepOptions) and node.domain.clips
        ]
        return (max(sizes, default=0) + 7) // 8 if self.options.history else 0


def build_context(
    spec: RunSpec, *, replayed: bool = False, for_adjoint: bool = False
) -> BuildContext:
    """Return the context of a run, or of a replay, in which the host has every leaf's steps.

    `for_adjoint` asks for a replay that keeps what an adjoint reads.
    """
    replayed = replayed or for_adjoint
    root = spec.config.schedule
    nodes = tuple(walk(root))
    leaves = [node for node in nodes if isinstance(node, StepOptions)]
    timed = _with_host_times(root, spec.config.step.dt is not None)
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
            node.id for node in nodes if isinstance(node, SubcycleNode) and node.id in timed
        ),
        adaptive_numbers=_number(leaf.id for leaf in leaves if leaf.is_adaptive and not replayed),
        solve_numbers=_number(node.id for node in nodes if isinstance(node, SolveNode)),
        every_numbers=_number(node.id for node in nodes if isinstance(node, EveryNode)),
        held_numbers=_number(
            (node.id, entry.operator)
            for node in nodes
            if isinstance(node, SplitExplicitNode)
            for entry in node.frozen
            if entry.period is not None
        ),
        integrand=Integrand.of(spec.config, spec.problem),
        replayed=replayed,
        for_adjoint=for_adjoint,
        map_numbers=_number(node.id for node in nodes if for_adjoint and isinstance(node, MapNode)),
    )


def _number[Name](names: Iterable[Name]) -> dict[Name, int]:
    return {name: number for number, name in enumerate(names)}


def _with_host_times(node: ScheduleNode, interval_known: bool) -> frozenset[str]:
    """Return the ids of the leaves and `subcycle` nodes whose steps do not depend on the state.

    `interval_known` says whether the host can compute the node's intervals.
    """
    if isinstance(node, StepOptions):
        return frozenset({node.id} if interval_known and not node.is_adaptive else ())
    own: frozenset[str] = frozenset()
    if isinstance(node, SubcycleNode):
        interval_known = interval_known and node.n is not None
        own = frozenset({node.id} if interval_known else ())
    return own.union(*(_with_host_times(child, interval_known) for child in children(node)))
