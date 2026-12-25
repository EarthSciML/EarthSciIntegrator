"""What the functions that build a program share: the run and its numbering.

A program holds integers where the host holds names. The numbers are fixed when the run
is built, and every part of the runtime takes them from here.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from ..problem import Problem, RunOptions, RunSpec
from ..schedule import (
    EveryNode,
    RunConfig,
    ScheduleNode,
    SolveNode,
    SplitExplicitNode,
    StepOptions,
    SubcycleNode,
    children,
    walk,
)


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
    """Those whose steps the host computes: the entries of `SegmentInputs.tables`."""
    adaptive_numbers: Mapping[str, int]
    """Those that choose their steps from an error estimate: the entries of `Carry.leaves`."""
    solve_numbers: Mapping[str, int]
    """`solve` nodes: the entries of `Carry.warm`."""
    every_numbers: Mapping[str, int]
    """`every` nodes: the entries of `Carry.fired` and the columns of `SegmentInputs.fires`."""
    held_numbers: Mapping[tuple[str, str], int]
    """The frozen operators with a period of `split_explicit` nodes, by the ids of the node and
    the operator: the entries of `Carry.held`."""


def build_context(spec: RunSpec) -> BuildContext:
    """Return the context of a run."""
    root = spec.config.schedule
    nodes = tuple(walk(root))
    leaves = [node for node in nodes if isinstance(node, StepOptions)]
    in_tables = _with_host_times(root, spec.config.step.dt is not None)
    return BuildContext(
        problem=spec.problem,
        config=spec.config,
        options=spec.options,
        node_numbers=_number(node.id for node in nodes),
        leaf_numbers=_number(
            node.id for node in nodes if isinstance(node, StepOptions | SplitExplicitNode)
        ),
        table_numbers=_number(leaf.id for leaf in leaves if leaf.id in in_tables),
        adaptive_numbers=_number(leaf.id for leaf in leaves if leaf.is_adaptive),
        solve_numbers=_number(node.id for node in nodes if isinstance(node, SolveNode)),
        every_numbers=_number(node.id for node in nodes if isinstance(node, EveryNode)),
        held_numbers=_number(
            (node.id, entry.operator)
            for node in nodes
            if isinstance(node, SplitExplicitNode)
            for entry in node.frozen
            if entry.period is not None
        ),
    )


def _number[Name](names: Iterable[Name]) -> dict[Name, int]:
    return {name: number for number, name in enumerate(names)}


def _with_host_times(node: ScheduleNode, interval_known: bool) -> frozenset[str]:
    """Return the ids of the leaves whose steps do not depend on the state.

    `interval_known` says whether the host can compute the node's intervals.
    """
    if isinstance(node, StepOptions):
        return frozenset({node.id} if interval_known and not node.is_adaptive else ())
    if isinstance(node, SubcycleNode):
        interval_known = interval_known and node.n is not None
    return frozenset().union(*(_with_host_times(child, interval_known) for child in children(node)))
