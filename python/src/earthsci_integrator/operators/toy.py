"""The hand-written toy problems of spec/toy-problems.md §1."""

from ..errors import UnsupportedError
from ..numerics import require_64_bit
from ..problem import Problem


def toy_problem(name: str) -> Problem:
    """Return the toy problem `<problem>` or `<problem>/<variant>`.

    A leading `toy:`, as a conformance case's `model` writes it, is accepted. An unknown
    name raises `ConfigError`.
    """
    require_64_bit()
    raise UnsupportedError("toy problems")
