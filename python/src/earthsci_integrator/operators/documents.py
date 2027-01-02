"""One derived document of a plan as a function of the model state.

EarthSciAST compiles the document. Everything this package asks of it is here: which
states and parameters a document has, the order they are in, and its checks.
"""

import json
from collections.abc import Collection, Iterator, Mapping, Sequence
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

type Part = Block | int | str
"""What some consecutive elements of a document's state are: elements of the model state, a
number of zeros, or an observed that the caller gives."""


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
    index_sets: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    """The name of each dimension of its arrays, where the document names them."""
    initial_names: frozenset[str] = frozenset()
    """What its `ic` equations read, directly or through observeds."""
    fields: Mapping[str, np.ndarray] = field(default_factory=dict)
    """The value of each of its array parameters that is an input of the program."""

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


def compile_document(
    path: str,
    content: bytes,
    tspan: tuple[float, float],
    data: Mapping[str, np.ndarray] | None = None,
    fields: Collection[str] = (),
) -> CompiledDocument:
    """Compile a derived document.

    `data` holds the arrays of data-fed parameters at the start of the run, which initial
    values can depend on. An unknown that has no initial value starts as NaN. The array
    parameters in `fields` are inputs of the program, and others are part of it.

    Raises `UnsupportedError` for a document that the compiler refuses.
    """
    if (missing := missing_compiler()) is not None:
        raise UnsupportedError(
            f"running a plan without {missing}: install the 'plan' extra of this package"
        )
    import earthsci_ast
    from earthsci_ast.errors import MissingInitialValueError

    document = json.loads(content)
    own_fields = sorted(array_parameters(document) & set(fields))
    initial_names = _initial_names(document)
    unset: list[str] = []

    def build(u0: dict[str, float] | None) -> Any:
        return earthsci_ast.esm_problem(
            document,
            tspan,
            compiler="jax",
            u0=u0,
            const_arrays=dict(data) if data else None,
            runtime_array_parameters=own_fields,
        )

    try:
        try:
            problem = build(None)
        except MissingInitialValueError as error:
            if initial_names & set(error.names):
                raise
            # The compiler takes NaN for no value, so the program is built with another number.
            unset = error.names
            problem = build(dict.fromkeys(unset, 0.0))
        program = earthsci_ast.rhs_program(problem)
    except earthsci_ast.CompilerRefusedRuleError as error:
        raise UnsupportedError(f"a rule of {path} ({error})") from error
    state = program.from_problem_state(earthsci_ast.initial_state(problem))
    sizes = [prod(block.shape) for block in program.state_layout]
    parts = np.split(state, np.cumsum(sizes)[:-1])
    names = [block.name for block in program.state_layout]
    start = dict(zip(names, parts, strict=False))
    start |= {name: np.full_like(start[name], np.nan) for name in unset}
    held = zip(program.forcing_slots, program.source.default_forcing.buffers, strict=True)
    return CompiledDocument(
        path,
        program,
        start,
        _index_sets(document),
        initial_names,
        {slot.name: np.asarray(values) for slot, values in held if slot.name in own_fields},
    )


def array_parameters(document: Mapping[str, Any]) -> set[str]:
    """Return the array parameters of a document that no data feeds."""
    return {
        f"{component}.{name}"
        for component, model in document.get("models", {}).items()
        for name, variable in model.get("variables", {}).items()
        if variable["type"] == "parameter" and variable.get("shape") and "update" not in variable
    }


def _index_sets(document: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    """Return the index sets of a document's arrays whose dimensions all have a name."""
    found = {}
    for component, model in document.get("models", {}).items():
        for name, variable in model.get("variables", {}).items():
            shape = variable.get("shape") or ()
            if all(isinstance(each, str) for each in shape):
                found[f"{component}.{name}"] = tuple(shape)
    return found


def _initial_names(document: Mapping[str, Any]) -> frozenset[str]:
    """Return every name in a document's equations at the start, those of an initialization
    system included, and in the equations of the observeds that these name."""
    read: dict[str, set[str]] = {}
    pending: set[str] = set()
    models = list(document.get("models", {}).values())
    while models:
        model = models.pop()
        models.extend(model.get("subsystems", {}).values())
        for equation in model.get("equations", ()):
            lhs = equation["lhs"]
            while isinstance(lhs, dict) and lhs.get("op") == "faq":
                lhs = lhs["expr"]
            match lhs:
                case str(name) | {"op": "index", "args": [str(name), *_]}:
                    read.setdefault(name, set()).update(_strings(equation["rhs"]))
                case dict() if _reads_the_start(lhs):
                    pending.update(_strings(lhs), _strings(equation["rhs"]))
    found: set[str] = set()
    while pending:
        name = pending.pop()
        if name not in found:
            found.add(name)
            pending |= read.get(name, set())
    return frozenset(found)


def _reads_the_start(expression: Any) -> bool:
    match expression:
        case {"op": "ic"}:
            return True
        case dict():
            return any(_reads_the_start(each) for each in expression.values())
        case list():
            return any(_reads_the_start(each) for each in expression)
    return False


def _strings(expression: Any) -> Iterator[str]:
    match expression:
        case str():
            yield expression
        case dict():
            for each in expression.values():
                yield from _strings(each)
        case list():
            for each in expression:
                yield from _strings(each)


@dataclass(frozen=True, eq=False)
class BoundDocument:
    """The derivatives of some of a document's states, as a function of the model state and
    of the model's parameters and data."""

    path: str
    program: Any
    """EarthSciAST's program of these derivatives alone."""
    number: int
    """Its number in `Problem.documents`."""
    written: tuple[Part, ...]
    """The states whose derivatives it computes. Zeros stand for one that is an output only,
    which nothing reads."""
    read: tuple[Part, ...]
    """The other states that it reads."""
    parameters: np.ndarray | None
    """The position in the model's parameters of each of its own. `None`: the same ones."""
    model_parameters: int
    """The number of the model's parameters. What follows them is not for this document."""
    forcing: tuple[int | slice, ...]
    """The position in the model's forcing buffers of each of its own, or, for a field, the
    positions of its elements in the model's parameters."""
    blocks: Mapping[str, Block] = field(repr=False)
    """Where the derivative of each state is in what it computes."""
    index_sets: Mapping[str, tuple[str, ...]] = field(default_factory=dict, repr=False)
    """`CompiledDocument.index_sets`."""

    @classmethod
    def bind(
        cls,
        document: CompiledDocument,
        number: int,
        layout: StateLayout,
        parameters: Mapping[str, float],
        forcing: Sequence[str],
        observeds: Sequence[str] = (),
        component: str | None = None,
        fields: Mapping[str, tuple[int, tuple[int, ...]]] | None = None,
    ) -> "BoundDocument":
        """Return what computes the derivatives of a document's states.

        With `component` these are only the states of that component, which are the outputs of
        the document and not states of the model. It takes the model's states, parameters and
        forcing buffers, and the values of those of `observeds` that the document has as states.
        `fields` is `Problem.fields`.
        """
        import earthsci_ast

        model = {variable.name: variable for variable in layout.variables}
        for name, shape in document.shapes.items():
            if name in model and model[name].shape != shape:
                raise ConfigError(
                    f"{document.path} declares the state {name!r} with the shape {shape}, and "
                    f"the model's has {model[name].shape}"
                )

        def parts(states: Sequence[Any]) -> tuple[Part, ...]:
            found: list[Part] = []
            for state in states:
                if state.name in model:
                    variable = model[state.name]
                    found = _joined(found, (variable.offset, variable.size))
                elif state.name in observeds:
                    found.append(state.name)
                elif component is not None and state.name.startswith(f"{component}."):
                    found = _joined(found, prod(state.shape))
                else:
                    raise ConfigError(f"{document.path} reads {state.name!r}, which has no value")
            return tuple(found)

        program = document.program
        if component is not None:
            # The rates of the model's states, which are zeros here, are left out by origin.
            program = earthsci_ast.select(
                program,
                writes=[name for name in document.shapes if name.startswith(f"{component}.")],
                terms=[earthsci_ast.TermOrigin(component=component)],
            )
        blocks: dict[str, Block] = {}
        offset = 0
        for state in program.state_layout:
            blocks[state.name] = (offset, prod(state.shape))
            offset += prod(state.shape)
        places = {name: place for place, name in enumerate(parameters)}
        index = []
        for name, default in document.defaults.items():
            if name not in parameters:
                raise ConfigError(f"{document.path} has a parameter {name!r} of its own")
            if default != parameters[name]:
                raise ConfigError(
                    f"{document.path} gives the parameter {name!r} the value {default}, and "
                    f"another document {parameters[name]}"
                )
            index.append(places[name])
        same = index == list(range(len(places)))
        numbers: dict[str, int | slice] = {name: number for number, name in enumerate(forcing)}
        for name, (start, shape) in (fields or {}).items():
            numbers[name] = slice(start, start + prod(shape))
        slots = [slot.name for slot in document.program.forcing_slots]
        if unknown := sorted(set(slots) - numbers.keys()):
            raise ConfigError(f"{document.path} reads data the plan does not list: {unknown}")
        return cls(
            path=document.path,
            program=program,
            number=number,
            written=parts(program.state_layout),
            read=parts(program.aux_layout),
            parameters=None if same else np.array(index, dtype=np.int64),
            model_parameters=len(places),
            forcing=tuple(numbers[name] for name in slots),
            blocks=blocks,
            index_sets=document.index_sets,
        )

    @property
    def buffers(self) -> frozenset[int]:
        """The model's forcing buffers that it reads."""
        return frozenset(place for place in self.forcing if isinstance(place, int))

    @property
    def observeds(self) -> tuple[str, ...]:
        """The observeds whose values a call takes."""
        return tuple(part for part in self.written + self.read if isinstance(part, str))

    def describe(self, check: int, details: Sequence[int]) -> str:
        """Return the code and the message of a check that failed."""
        return describe_check(self.program, check, details)

    def __call__(
        self,
        u: jax.Array,
        p: jax.Array,
        t: jax.Array,
        forcing: Forcing,
        values: Mapping[str, jax.Array] | None = None,
    ) -> Evaluation:
        """Return the derivatives, one state after another as `blocks` says.

        `values` holds each of `observeds`, column-major. The other arguments are the model's.
        """

        def vector(parts: tuple[Part, ...]) -> jax.Array:
            made = [_elements(part, u, values or {}) for part in parts]
            return made[0] if len(made) == 1 else jnp.concatenate([u[:0], *made])

        result, record = self.program.fragment(
            vector(self.written), vector(self.read), *self.arguments(p, t, forcing)
        )
        return Evaluation(result, fault_of(self.program, self.number, record))

    def arguments(
        self, p: jax.Array, t: jax.Array, forcing: Forcing
    ) -> tuple[jax.Array, jax.Array, Forcing]:
        """Return its own parameters, the time and its own buffers, from the model's."""
        own = p if p.size == self.model_parameters else p[: self.model_parameters]
        return (
            own if self.parameters is None else own[self.parameters],
            t,
            tuple(p[i] if isinstance(i, slice) else forcing[i] for i in self.forcing),
        )

    def take(self, values: jax.Array, names: Sequence[str]) -> jax.Array:
        """Return the elements of some states, one state after another."""
        return take_blocks(self.blocks, values, names)


def fault_of(program: Any, number: int, record: Any) -> DocumentFault:
    """Return the failed check of an evaluation of the document with this number, if any."""
    if not program.program.checks:
        return no_document_fault()
    document = jnp.where(record.index >= 0, jnp.int32(number), jnp.int32(-1))
    return DocumentFault(document, record.index, record.element, record.details)


def describe_check(program: Any, check: int, details: Sequence[int]) -> str:
    """Return the code and the message of a check of a program that failed."""
    failed = program.program.checks[check]
    return f"{failed.code}: {failed.template.format(*details)} in {failed.rule}"


def take_blocks(blocks: Mapping[str, Block], values: jax.Array, names: Sequence[str]) -> jax.Array:
    """Return the blocks of some states from what a document computes, one after another."""
    parts: list[Part] = []
    for name in names:
        parts = _joined(parts, blocks[name])
    if parts == [(0, values.size)]:
        return values
    slices = [_elements(part, values, {}) for part in parts]
    return slices[0] if len(slices) == 1 else jnp.concatenate([values[:0], *slices])


def is_local_to(program: Any, sets: Sequence[str]) -> bool:
    """Return whether what a program computes in a cell of these index sets reads the states of
    that cell only."""
    import earthsci_ast
    from earthsci_ast.errors import SimulationError

    try:
        earthsci_ast.cell_program(program, sets)
    except SimulationError:
        return False
    return True


def _joined(parts: list[Part], new: Block | int) -> list[Part]:
    """Return `parts` and `new`, which extends the last part if it continues it."""
    if parts:
        last = parts[-1]
        if isinstance(last, int) and isinstance(new, int):
            return [*parts[:-1], last + new]
        if isinstance(last, tuple) and isinstance(new, tuple) and sum(last) == new[0]:
            return [*parts[:-1], (last[0], last[1] + new[1])]
    return [*parts, new]


def _elements(part: Part, u: jax.Array, values: Mapping[str, jax.Array]) -> jax.Array:
    if isinstance(part, int):
        return jnp.zeros(part, u.dtype)
    if isinstance(part, str):
        return values[part]
    start, size = part
    return u if size == u.size else u[start : start + size]
