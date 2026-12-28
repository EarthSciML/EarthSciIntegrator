"""The exceptions this package raises.

A run that ends with a return code of spec/methods.md §12 raises nothing: the code
is in `ForwardRun.retcode` and the details are in `ForwardRun.failure`.
"""


class IntegratorError(Exception):
    """The base class of every exception this package defines."""


class ConfigError(IntegratorError, ValueError):
    """A run cannot start: a malformed or stale input, or an unusable JAX setting."""


class UnsupportedError(IntegratorError, NotImplementedError):
    """A valid construct that this runtime does not implement.

    Raised when a run is loaded or built. While a run is running it is raised only where the
    trajectory itself needs the construct, as a sliding mode of a method that cannot slide.
    """

    def __init__(self, construct: str, node: str | None = None) -> None:
        self.construct = construct
        """What is not implemented, in the words of the run configuration."""
        self.node = node
        """The id of the schedule node that asks for it, when there is one."""
        where = f" (schedule node {node!r})" if node is not None else ""
        super().__init__(f"not supported by the Python runtime: {construct}{where}")

    def __reduce__(self) -> tuple[type, tuple[str, str | None]]:
        return type(self), (self.construct, self.node)


class RunError(IntegratorError, RuntimeError):
    """A run could not continue for a reason that has no return code."""


class ForcingReadError(RunError):
    """Data that an operator reads could not be read."""


class ReplayMismatchError(IntegratorError, RuntimeError):
    """A tape does not fit the schedule it is replayed on."""


class PlannerRefusal(IntegratorError):
    """The planner refuses a run configuration (spec/planner-errors.json)."""

    def __init__(self, code: str, pointer: str, message: str) -> None:
        self.code = code
        """The refusal code."""
        self.pointer = pointer
        """The JSON pointer, in the run configuration, of what is refused."""
        self.message = message
        super().__init__(f"{code} at {pointer!r}: {message}")

    def __reduce__(self) -> tuple[type, tuple[str, str, str]]:
        return type(self), (self.code, self.pointer, self.message)
