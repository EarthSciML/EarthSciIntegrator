"""The problem that a plan describes: its states, parameters, data and operators."""

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import replace
from functools import cache
from typing import TYPE_CHECKING, Any

import numpy as np

from ..errors import ConfigError, UnsupportedError
from ..problem import Problem, StateLayout
from ..schedule import MapNode, ScheduleNode, SplitExplicitNode, StepOptions, walk
from .documents import BoundDocument, CompiledDocument, compile_document
from .planned import PlannedOperator, Sampler

if TYPE_CHECKING:
    from ..plan import PlanFiles

_OBSERVEDS = ("held", "lagged", "carried", "averaged", "step_start")
"""Keys of an operator's entry that list the observeds its documents take as states."""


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
            raise UnsupportedError(f"operator {name!r} of kind {entry['kind']!r}", node.id)
        if entry.get("invariant"):
            raise UnsupportedError(f"observeds that a solve holds constant ({name!r})", node.id)
        if not isinstance(node, SplitExplicitNode) and any(entry.get(key) for key in _OBSERVEDS):
            raise UnsupportedError(f"observeds held during a step (operator {name!r})", node.id)
        names[name] = None
    if not names:
        raise UnsupportedError("a plan without operators")
    return tuple(names)


def _uses(root: ScheduleNode) -> Iterator[tuple[str, StepOptions | SplitExplicitNode]]:
    """Yield each term operator a node names, with the node."""
    for node in walk(root):
        if isinstance(node, MapNode) or (isinstance(node, SplitExplicitNode) and node.stage_map):
            raise UnsupportedError("a map operator built from a plan", node.id)
        if isinstance(node, StepOptions | SplitExplicitNode):
            for name in node.operators:
                yield name, node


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
    shapes = _model_shapes(files, names[0], first)
    layout = StateLayout(
        tuple(
            replace(variable, index_sets=first.index_sets.get(variable.name, ()))
            for variable in StateLayout.of(shapes).variables
        )
    )
    u0 = np.concatenate([first.start[variable.name] for variable in layout.variables])
    parameters = _parameters(right_hand_sides.values())
    for name, document in right_hand_sides.items():
        if _model_shapes(files, name, document) != shapes:
            raise ConfigError(f"{document.path} and {first.path} declare different states")
        for state in shapes:
            if not np.array_equal(document.start[state], first.start[state], equal_nan=True):
                raise ConfigError(
                    f"{document.path} and {first.path} give {state!r} different initial values"
                )

    fixed: dict[str, float] = {}
    in_use: dict[int, BoundDocument] = {}

    def bound(name: str, kind: str, component: str | None = None) -> BoundDocument:
        document = compiled(name, kind)
        if document.fixed_data:
            raise UnsupportedError(
                f"data that decides the size of an array ({', '.join(sorted(document.fixed_data))})"
            )
        fixed.update(document.fixed)
        number = paths.index(document.path)
        observeds = _observeds(files.raw["operators"][name])
        in_use[number] = BoundDocument.bind(
            document, number, layout, parameters, forcing, observeds, component
        )
        return in_use[number]

    def derivative(name: str, kind: str) -> BoundDocument | None:
        return None if _path(files, name, kind) is None else bound(name, kind, "JacobianEval")

    def samplers(name: str) -> Iterator[Sampler]:
        # The first document that lists an observed is the one it is evaluated with.
        entry = files.raw["operators"][name]
        seen: set[str] = set()
        for kind, listed in (
            ("lagged", [*entry.get("lagged", ()), *entry.get("carried", ())]),
            ("averaged", entry.get("averaged", ())),
            ("step_start", entry.get("step_start", ())),
            ("held", entry.get("held", ())),
        ):
            outputs = {
                observed: f"FrozenEval.frozen_{number}"
                for number, observed in enumerate(listed, start=1)
                if observed not in seen
            }
            if outputs and _path(files, name, kind) is not None:
                seen |= outputs.keys()
                yield Sampler(bound(name, kind, "FrozenEval"), outputs)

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
            samplers=tuple(samplers(name)),
        )

    operators = {name: operator(name) for name in names}
    _refuse_bindings(files.config.schedule, fixed)

    def explain(document: int, check: int, details: np.ndarray) -> str:
        return in_use[document].describe(check, details.tolist())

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


def _observeds(entry: Mapping[str, Any]) -> tuple[str, ...]:
    """Return the observeds that an operator's documents take as states."""
    return tuple(sorted({name for key in _OBSERVEDS for name in entry.get(key, ())}))


def _model_shapes(
    files: "PlanFiles", operator: str, document: CompiledDocument
) -> dict[str, tuple[int, ...]]:
    """Return the shapes of the model's states in an operator's right-hand-side document."""
    observeds = _observeds(files.raw["operators"][operator])
    return {name: document.shapes[name] for name in sorted(document.shapes.keys() - set(observeds))}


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
    """Return the states of the implicit steps that solve linear systems with an operator.

    There are none for an operator that only explicit methods advance.
    """
    together: set[str] = set()
    for node in walk(files.config.schedule):
        if isinstance(node, StepOptions) and node.linsolve is not None:
            if operator in node.operators:
                together.update(node.operators)
        elif isinstance(node, SplitExplicitNode):
            after = node.roles["implicit_after"]
            fast = node.fast if node.fast_alg.vertical == "implicit" else ()
            together.update({operator} & {*fast, *after})
    return frozenset(state for name in together for state in files.raw["operators"][name]["writes"])


def _refuse_bindings(root: ScheduleNode, fixed: Mapping[str, float]) -> None:
    """Refuse a node that sets a parameter whose value the compiled documents hold."""
    for node in walk(root):
        bound = set(getattr(node, "bind_dt", {}))
        if isinstance(node, SplitExplicitNode):
            for by_operator in (
                node.scalar_bind_dt,
                node.finish_bind_dt,
                node.stage_map_bind_dt,
                node.implicit_after_bind_dt,
            ):
                bound.update(*by_operator.values())
        bound.update(*(b.states for b in getattr(node, "uses_increment", ())))
        for name in sorted(bound & set(fixed)):
            raise UnsupportedError(
                f"setting {name!r}, which decides the shape of a compiled document,", node.id
            )
