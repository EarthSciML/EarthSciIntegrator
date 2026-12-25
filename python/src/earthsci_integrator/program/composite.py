"""The nodes that run other nodes, and the map node."""

from ..errors import UnsupportedError
from ..schedule import MapNode, SequenceNode, StrangNode
from .carry import NodeFunction
from .context import BuildContext


def build_sequence(node: SequenceNode, context: BuildContext) -> NodeFunction:
    """Return the function of a `sequence` node. Without children it changes nothing."""
    raise UnsupportedError("the sequence node", getattr(node, "id", None))


def build_strang(node: StrangNode, context: BuildContext) -> NodeFunction:
    """Return the function of a `strang` node.

    All children but the last run over the first half of the interval, the last runs over
    the whole of it, and the others run again over the second half in reverse order.
    `context.options.compile_size` decides whether each child is traced twice or once.
    """
    raise UnsupportedError("the strang node", getattr(node, "id", None))


def build_map(node: MapNode, context: BuildContext) -> NodeFunction:
    """Return the function of a `map` node.

    The operator is evaluated at the start of the interval, from the state and parameters
    before the map, and then all its targets are assigned at once.
    """
    raise UnsupportedError("the map node", getattr(node, "id", None))
