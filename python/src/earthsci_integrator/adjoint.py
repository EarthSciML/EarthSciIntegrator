"""Gradients by the discrete adjoint (spec/adjoint.md)."""

from dataclasses import dataclass

import numpy as np

from .errors import UnsupportedError
from .numerics import require_64_bit
from .plan import LoadedPlan
from .problem import RunSpec


@dataclass(frozen=True, kw_only=True, eq=False)
class Gradient:
    """The functional of a run and its derivatives."""

    functional: float
    u0: np.ndarray | None
    """With respect to the initial state, when `adjoint.wrt` asks for it."""
    p: np.ndarray | None
    """With respect to the parameters, zero for those `adjoint.wrt` does not name."""


def gradient(
    plan: LoadedPlan | RunSpec, *, u0: np.ndarray | None = None, p: np.ndarray | None = None
) -> Gradient:
    """Return the gradient of the functional the run configuration's `adjoint` names.

    `u0` and `p` replace the problem's initial state and parameters.
    """
    require_64_bit()
    raise UnsupportedError("the adjoint")
