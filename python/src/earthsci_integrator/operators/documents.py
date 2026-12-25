"""One derived document of a plan as a function of the model state.

EarthSciAST compiles the document. Everything this package asks of it is here: which
states and parameters a document has, the order they are in, and its checks.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib.util import find_spec
from math import prod
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..errors import ConfigError, UnsupportedError
from ..problem import StateLayout
from .interface import DocumentFault, Evaluation, Forcing, no_document_fault

COMPILER_MODULE = "earthsci_ast.jax_compiler"
"""The part of EarthSciAST that compiles documents with JAX."""

type Block = tuple[int, int]
"""The start of consecutive elements and their number."""


def missing_compiler() -> str | None:
    """Return the module without which no document can be compiled, if it is not installed."""
    for module in ("earthsci_ast", COMPILER_MODULE):
        if find_spec(module) is None:
            return module
    return None


@dataclass(frozen=True, eq=False)
class CompiledDocument:
    """A document as EarthSciAST compiled it, in EarthSciAST's own order."""

    path: str
    """Its key in the plan."""
    program: Any
    """EarthSciAST's program of the right-hand side."""
    start: Mapping[str, np.ndarray]
    """The initial value of each of its states, column-major."""

    @property
    def shapes(self) -> dict[str, tuple[int, ...]]:
        """The shape of each of its states."""
        return {block.name: tuple(block.shape) for block in self.program.state_layout}

    @property
    def defaults(self) -> dict[str, float | None]:
        """The declared value of each scalar parameter that no data feeds."""
        return {slot.name: slot.default for slot in self.program.parameters}

    @property
    def fixed(self) -> dict[str, float]:
        """The parameters that the program holds as constants, and their values."""
        return dict(self.program.baked_parameters)

    @property
    def fixed_data(self) -> frozenset[str]:
        """The data-fed parameters whose data the program holds as constants."""
        return frozenset(self.program.baked_forcing)

    def describe(self, check: int, details: Sequence[int]) -> str:
        """Return the code and the message of a check that failed."""
        failed = self.program.program.checks[check]
        return f"{failed.code}: {failed.template.format(*details)} in {failed.rule}"


def compile_document(
    path: str,
    content: bytes,
    tspan: tuple[float, float],
    data: Mapping[str, np.ndarray] | None = None,
) -> CompiledDocument:
    """Compile a derived document.

    `data` holds the arrays of data-fed parameters at the start of the run, which initial
    values can depend on. An unknown that has no initial value starts as NaN.

    Raises `UnsupportedError` for a document that the compiler refuses.
    """
    if (missing := missing_compiler()) is not None:
        raise UnsupportedError(
            f"running a plan without {missing}: install the 'plan' extra of this package"
        )
    import earthsci_ast
    from earthsci_ast.errors import MissingInitialValueError

    document = json.loads(content)

    def build(u0: dict[str, float] | None) -> Any:
        return earthsci_ast.esm_problem(
            document, tspan, compiler="jax", u0=u0, const_arrays=dict(data) if data else None
        )

    try:
        try:
            problem = build(None)
        except MissingInitialValueError as error:
            problem = build(dict.fromkeys(error.names, float("nan")))
        program = earthsci_ast.rhs_program(problem)
    except earthsci_ast.CompilerRefusedRuleError as error:
        raise UnsupportedError(f"a rule of {path} ({error})") from error
    state = program.from_problem_state(earthsci_ast.initial_state(problem))
    sizes = [prod(block.shape) for block in program.state_layout]
    parts = np.split(state, np.cumsum(sizes)[:-1])
    names = [block.name for block in program.state_layout]
    return CompiledDocument(path, program, dict(zip(names, parts, strict=False)))


@dataclass(frozen=True, eq=False)
class BoundDocument:
    """A document as a function of the model state and of the model's parameters and data."""

    document: CompiledDocument
    number: int
    """Its number in `Problem.documents`."""
    states: tuple[Block | int, ...]
    """What its state vector is made of: consecutive elements of the model state, or a
    number of zeros for states that only the document has."""
    parameters: np.ndarray | None
    """The position in the model's parameters of each of its own. `None`: the same ones."""
    forcing: tuple[int, ...]
    """The position in the model's forcing buffers of each of its own."""
    blocks: Mapping[str, Block] = field(repr=False)
    """Where each of its states is in its state vector and in what it computes."""

    @classmethod
    def bind(
        cls,
        document: CompiledDocument,
        number: int,
        layout: StateLayout,
        parameters: Mapping[str, float],
        forcing: Sequence[str],
    ) -> "BoundDocument":
        """Return a document that takes the model's states, parameters and forcing buffers.

        Of the document's states, those that are not in `layout` are its outputs only.
        """
        model = {variable.name: variable for variable in layout.variables}
        blocks: dict[str, Block] = {}
        states: list[Block | int] = []
        offset = 0
        for name, shape in document.shapes.items():
            size = prod(shape)
            blocks[name] = (offset, size)
            offset += size
            if name not in model:
                states = _joined(states, size)
                continue
            if model[name].shape != shape:
                raise ConfigError(
                    f"{document.path} declares the state {name!r} with the shape {shape}, and "
                    f"the model's has {model[name].shape}"
                )
            states = _joined(states, (model[name].offset, size))
        names = list(parameters)
        index = []
        for name, default in document.defaults.items():
            if name not in parameters:
                raise ConfigError(f"{document.path} has a parameter {name!r} of its own")
            if default != parameters[name]:
                raise ConfigError(
                    f"{document.path} gives the parameter {name!r} the value {default}, and "
                    f"another document {parameters[name]}"
                )
            index.append(names.index(name))
        same = index == list(range(len(names)))
        slots = [slot.name for slot in document.program.forcing_slots]
        if unknown := sorted(set(slots) - set(forcing)):
            raise ConfigError(f"{document.path} reads data the plan does not list: {unknown}")
        return cls(
            document=document,
            number=number,
            states=tuple(states),
            parameters=None if same else np.array(index, dtype=np.int64),
            forcing=tuple(list(forcing).index(name) for name in slots),
            blocks=blocks,
        )

    def __call__(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        """Return the derivative of each of the document's states, in its own order.

        The arguments are the model's.
        """
        if self.states == ((0, u.size),):
            state = u
        else:
            parts = [
                jnp.zeros(part, u.dtype) if isinstance(part, int) else u[_slice(part)]
                for part in self.states
            ]
            state = jnp.concatenate(parts) if parts else u[:0]
        own = p if self.parameters is None else p[self.parameters]
        values, record = self.document.program.fragment(
            state, jnp.zeros(0, u.dtype), own, t, tuple(forcing[i] for i in self.forcing)
        )
        if not self.document.program.program.checks:
            return Evaluation(values, no_document_fault())
        number = jnp.where(record.index >= 0, jnp.int32(self.number), jnp.int32(-1))
        return Evaluation(
            values, DocumentFault(number, record.index, record.element, record.details)
        )

    def take(self, values: jax.Array, names: Sequence[str]) -> jax.Array:
        """Return the elements of some states, one state after another."""
        parts: list[Block | int] = []
        for name in names:
            parts = _joined(parts, self.blocks[name])
        if parts == [(0, values.size)]:
            return values
        slices = [values[_slice(part)] for part in parts if not isinstance(part, int)]
        return slices[0] if len(slices) == 1 else jnp.concatenate([values[:0], *slices])


def _joined(parts: list[Block | int], new: Block | int) -> list[Block | int]:
    """Return `parts` and `new`, which extends the last part if it continues it."""
    if parts:
        last = parts[-1]
        if isinstance(last, int) and isinstance(new, int):
            return [*parts[:-1], last + new]
        if isinstance(last, tuple) and isinstance(new, tuple) and sum(last) == new[0]:
            return [*parts[:-1], (last[0], last[1] + new[1])]
    return [*parts, new]


def _slice(block: Block) -> slice:
    return slice(block[0], block[0] + block[1])
