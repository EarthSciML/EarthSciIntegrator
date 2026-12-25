"""From a schedule node to the function that advances the model over its interval."""

from ..errors import UnsupportedError
from ..schedule import ScheduleNode
from .carry import NodeFunction
from .context import BuildContext


def build_node(node: ScheduleNode, context: BuildContext) -> NodeFunction:
    """Return the function of a node and everything below it.

    Raises `UnsupportedError`, naming the construct and the node, for a node this runtime
    cannot run.
    """
    raise UnsupportedError("building a schedule node", getattr(node, "id", None))
