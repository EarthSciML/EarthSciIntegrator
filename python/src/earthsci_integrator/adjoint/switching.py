"""The adjoint of a step between switching surfaces (spec/methods.md §16.7).

The step was taken with each surface held on one side, and its adjoint holds them there too. The
step's size is a constant of the tape, so where the surfaces are has no derivative.
"""

from dataclasses import dataclass, replace
from typing import Any

import jax
import numpy as np

from ..program.switching import KeptInMode, Switching
from .equations import AdjointEquations, AdjointMethod, Cotangents


@dataclass(frozen=True, eq=False)
class AdjointInMode:
    """The transposed steps of a method, each on the sides that it was taken on."""

    method: AdjointMethod
    surfaces: Switching

    def kept(self, u: jax.ShapeDtypeStruct) -> KeptInMode:
        side: Any = jax.ShapeDtypeStruct((self.surfaces.count,), np.int8)
        return KeptInMode(self.method.kept(u), side)

    def step(
        self,
        equations: AdjointEquations,
        kept: KeptInMode,
        t: jax.Array,
        h: jax.Array,
        w: jax.Array,
    ) -> Cotangents:
        held = self.surfaces.held(equations.p, kept.side)
        return self.method.step(replace(equations, held=held), kept.made, t, h, w)
