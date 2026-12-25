"""The invocation of a leaf: its states, its steps and their records."""

from ..errors import UnsupportedError
from ..schedule import LeafNode
from .carry import NodeFunction
from .context import BuildContext


def build_leaf(node: LeafNode, context: BuildContext) -> NodeFunction:
    """Return the function of a `leaf` node.

    It gathers the states the leaf's operators write, takes the steps of the invocation
    and scatters the result into the model state. A leaf in `context.table_numbers`
    takes its steps from its table and advances its cursors, stores the samples the table
    asks for, and reports a state that is not finite as `ReturnCode.Unstable`.
    """
    raise UnsupportedError("the leaf node", getattr(node, "id", None))
