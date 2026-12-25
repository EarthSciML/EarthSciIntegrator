"""The problem that a plan describes: its states, parameters, data and operators."""

from collections.abc import Iterable, Iterator, Mapping
from functools import cache
from typing import TYPE_CHECKING

import numpy as np

from ..errors import ConfigError, UnsupportedError
from ..problem import Problem, StateLayout
from ..schedule import MapNode, ScheduleNode, StepOptions, walk
from .documents import BoundDocument, CompiledDocument, compile_document
from .planned import PlannedOperator

if TYPE_CHECKING:
    from ..plan import PlanFiles

_VALUES_FROM_OTHER_DOCUMENTS = {
    "held": "held observeds",
    "invariant": "observeds that a solve holds constant",
}
"""Keys of an operator's entry that name values its documents take from another one."""


def scheduled_operators(files: "PlanFiles") -> tuple[str, ...]:
    """Return the operators the schedule names, in tree order.

    Raises `UnsupportedError` for one that this runtime cannot build.
    """
    for key, construct in (("kept", "kept observeds"), ("handed", "handed-on observeds")):
        if files.raw.get(key):
            raise UnsupportedError(construct)
    names: dict[str, None] = {}
    for name, node in _uses(files.config.schedule):
        entry = files.raw["operators"][name]
        if entry["kind"] != "rhs":
            raise UnsupportedError(f"operator {name!r} of kind {entry['kind']!r}", node)
        for key, construct in _VALUES_FROM_OTHER_DOCUMENTS.items():
            if entry.get(key):
                raise UnsupportedError(f"{construct} (operator {name!r})", node)
        names[name] = None
    if not names:
        raise UnsupportedError("a plan without operators")
    return tuple(names)


def _uses(root: ScheduleNode) -> Iterator[tuple[str, str]]:
    """Yield each operator a node names, with the node's id."""
    for node in walk(root):
        if isinstance(node, MapNode):
            raise UnsupportedError("a map operator built from a plan", node.id)
        if isinstance(node, StepOptions):
            for name in node.operators:
                yield name, node.id


def plan_problem(files: "PlanFiles", data: Mapping[str, np.ndarray]) -> Problem:
    """Build the operators that a plan's schedule names, and the problem they make up.

    `data` holds, for each parameter of the plan's `forcing`, its array.

    Raises
    ------
    ConfigError
        The documents of the plan do not agree with it or with each other.
    UnsupportedError
        An operator needs something this runtime or the document compiler does not provide.
    """
    names = scheduled_operators(files)
    paths = tuple(files.documents)
    forcing = tuple(sorted(files.raw.get("forcing", {})))

    @cache
    def compiled(name: str, kind: str) -> CompiledDocument:
        path = _path(files, name, kind)
        assert path is not None
        return compile_document(path, files.documents[path].content, files.tspan, data)

    right_hand_sides = {name: compiled(name, "rhs") for name in names}
    first = right_hand_sides[names[0]]
    layout = StateLayout.of({name: first.shapes[name] for name in sorted(first.shapes)})
    u0 = np.concatenate([first.start[variable.name] for variable in layout.variables])
    parameters = _parameters(right_hand_sides.values())
    for document in right_hand_sides.values():
        if document.shapes != first.shapes:
            raise ConfigError(f"{document.path} and {first.path} declare different states")
        for name, start in document.start.items():
            if not np.array_equal(start, first.start[name], equal_nan=True):
                raise ConfigError(
                    f"{document.path} and {first.path} give {name!r} different initial values"
                )

    fixed: dict[str, float] = {}

    def bound(name: str, kind: str) -> BoundDocument:
        document = compiled(name, kind)
        if document.fixed_data:
            raise UnsupportedError(
                f"data that decides the size of an array ({', '.join(sorted(document.fixed_data))})"
            )
        fixed.update(document.fixed)
        return BoundDocument.bind(document, paths.index(document.path), layout, parameters, forcing)

    def derivative(name: str, kind: str) -> BoundDocument | None:
        return None if _path(files, name, kind) is None else bound(name, kind)

    def operator(name: str) -> PlannedOperator:
        advanced_with = _advanced_with(name, files)
        jacobian = time_derivative = None
        own_columns_only = _path(files, name, "jacobian") is None
        if advanced_with:
            jacobian = derivative(name, "split_jacobian" if own_columns_only else "jacobian")
            time_derivative = derivative(name, "time_derivative")
        return PlannedOperator(
            name=name,
            entry=files.raw["operators"][name],
            model=layout,
            advanced_with=advanced_with,
            right_hand_side=bound(name, "rhs"),
            jacobian=jacobian,
            own_columns_only=own_columns_only,
            time_derivative=time_derivative,
        )

    operators = {name: operator(name) for name in names}
    _refuse_bindings(files.config.schedule, fixed)

    def explain(document: int, check: int, details: np.ndarray) -> str:
        kind = files.documents[paths[document]].kind
        operator = files.documents[paths[document]].operator
        assert operator is not None
        return compiled(operator, kind).describe(check, details.tolist())

    return Problem(
        name=files.config.model,
        layout=layout,
        u0=u0,
        param_names=tuple(parameters),
        p=np.array(list(parameters.values()), dtype=np.float64),
        tspan=files.tspan,
        operators=operators,
        documents=paths,
        fixed_parameters=fixed,
        forcing=tuple(data[name] for name in forcing),
        explain_check=explain,
    )


def _path(files: "PlanFiles", operator: str, kind: str) -> str | None:
    """Return the path of an operator's document of a kind, if it has one."""
    for path, document in files.documents.items():
        if document.operator == operator and document.kind == kind:
            return path
    if kind == "rhs":
        raise ConfigError(f"the plan has no right-hand-side document for operator {operator!r}")
    return None


def _parameters(documents: Iterable[CompiledDocument]) -> dict[str, float]:
    """Return the parameters of all documents, in code-point order of their names."""
    values: dict[str, float] = {}
    for document in documents:
        for name, value in document.defaults.items():
            if value is None:
                raise ConfigError(f"{document.path} gives the parameter {name!r} no value")
            values.setdefault(name, value)
    return {name: values[name] for name in sorted(values)}


def _advanced_with(operator: str, files: "PlanFiles") -> frozenset[str]:
    """Return the states of the leaves that solve linear systems with an operator.

    There are none for an operator that only explicit methods advance.
    """
    return frozenset(
        state
        for node in walk(files.config.schedule)
        if isinstance(node, StepOptions) and node.linsolve is not None
        if operator in node.operators
        for name in node.operators
        for state in files.raw["operators"][name]["writes"]
    )


def _refuse_bindings(root: ScheduleNode, fixed: Mapping[str, float]) -> None:
    """Refuse a node that sets a parameter whose value the compiled documents hold."""
    for node in walk(root):
        bound = set(getattr(node, "bind_dt", {}))
        bound.update(*(b.states for b in getattr(node, "uses_increment", ())))
        for name in sorted(bound & set(fixed)):
            raise UnsupportedError(
                f"setting {name!r}, which decides the shape of a compiled document,", node.id
            )
