"""From a schedule node to the function that advances the model over its interval."""

from ..errors import UnsupportedError
from ..schedule import (
    CoupledNode,
    EveryNode,
    LeafNode,
    MapNode,
    ScheduleNode,
    SequenceNode,
    SolveNode,
    SplitExplicitNode,
    StrangNode,
    SubcycleNode,
)
from . import composite, leaf, solve_node, split_explicit, subcycle
from .carry import NodeFunction
from .context import BuildContext

_NOT_IMPLEMENTED = {
    CoupledNode: "coupled",
}


def build_node(node: ScheduleNode, context: BuildContext) -> NodeFunction:
    """Return the function of a node and everything below it.

    A fault does not end the function. It leaves the first fault in the status, and the
    nodes after it change nothing: a leaf takes no steps and a map's values are not
    selected.

    Raises `UnsupportedError`, naming the construct and the node, for a node this runtime
    cannot run.
    """
    match node:
        case LeafNode():
            return leaf.build_leaf(node, context)
        case SequenceNode():
            return composite.build_sequence(node, context)
        case StrangNode():
            return composite.build_strang(node, context)
        case SubcycleNode():
            return subcycle.build_subcycle(node, context)
        case EveryNode():
            return composite.build_every(node, context)
        case MapNode():
            return composite.build_map(node, context)
        case SolveNode():
            return solve_node.build_solve(node, context)
        case SplitExplicitNode():
            return split_explicit.build_split_explicit(node, context)
        case _:
            raise UnsupportedError(f"the {_NOT_IMPLEMENTED[type(node)]} node", node.id)
