"""The problem that a plan describes: its states, parameters, data and operators."""

import json
from bisect import bisect_right
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import replace
from functools import cache
from math import prod
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

from ..errors import ConfigError, UnsupportedError
from ..problem import Problem, StateLayout
from ..schedule import (
    MapNode,
    MaximumLimit,
    RunConfig,
    ScheduleNode,
    SequenceNode,
    SplitExplicitNode,
    StepOptions,
    SubcycleNode,
    walk,
)
from .documents import BoundDocument, CompiledDocument, compile_document
from .interface import DocumentFault, Forcing, HandedObserveds, KeptObserveds, Surfaces
from .planned import PlannedLimit, PlannedMap, PlannedOperator, Sampler, SwitchingDocuments
from .sites import (
    COMPONENT,
    Sites,
    discover,
    function_name,
    shift_name,
    switching_document,
    with_shifts,
)

if TYPE_CHECKING:
    from ..plan import PlanFiles

_KEPT_DOCUMENT = "derived/kept.esm"

_VALUES = "FrozenEval"
"""The component of a document whose states' derivatives are the values of observeds."""

_SPLIT_OBSERVEDS = ("lagged", "carried", "averaged", "step_start")
_OBSERVEDS = ("held", *_SPLIT_OBSERVEDS)
"""Keys of an operator's entry that list the observeds its documents take as states. Only
`split_explicit` nodes have those of `_SPLIT_OBSERVEDS`."""


def scheduled_operators(files: "PlanFiles") -> tuple[str, ...]:
    """Return the operators the schedule names, in tree order.

    Raises `UnsupportedError` for one that this runtime cannot build.
    """
    names: dict[str, None] = {}
    for name, node in _uses(files.config.schedule):
        entry = files.raw["operators"][name]
        if entry["kind"] != "rhs":
            raise UnsupportedError(f"operator {name!r} of kind {entry['kind']!r}", node.id)
        if entry.get("invariant"):
            raise UnsupportedError(f"observeds that a solve holds constant ({name!r})", node.id)
        if not isinstance(node, SplitExplicitNode):
            for key in _SPLIT_OBSERVEDS:
                if entry.get(key):
                    raise UnsupportedError(f"observeds that are {key} (operator {name!r})", node.id)
        names[name] = None
    if not names:
        raise UnsupportedError("a plan without operators")
    return tuple(names)


def _uses(root: ScheduleNode) -> Iterator[tuple[str, StepOptions | SplitExplicitNode]]:
    """Yield each term operator a node names, with the node."""
    for node in walk(root):
        if isinstance(node, StepOptions | SplitExplicitNode):
            for name in node.evaluated if isinstance(node, StepOptions) else node.operators:
                yield name, node


def scheduled_maps(root: ScheduleNode) -> tuple[str, ...]:
    """Return the map operators the schedule names, in tree order."""
    names: dict[str, None] = {}
    for node in walk(root):
        if isinstance(node, MapNode):
            names[node.operator] = None
        elif isinstance(node, SplitExplicitNode):
            names.update(dict.fromkeys(node.stage_map))
    return tuple(names)


def scheduled_limits(config: RunConfig) -> tuple[str, ...]:
    """Return the step limits whose values depend on the state, by the names of their documents."""
    limits = [*config.step.limits]
    for node in walk(config.schedule):
        limits += node.limits if isinstance(node, SubcycleNode) else ()
    names = [limit.source for limit in limits if not isinstance(limit, MaximumLimit)]
    return tuple(dict.fromkeys(names))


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
    map_names = scheduled_maps(files.config.schedule)
    limit_names = scheduled_limits(files.config)
    paths = [*files.documents]
    data_names = tuple(sorted(files.raw.get("forcing", {})))
    kept_names = tuple(files.raw.get("kept", ()))
    handing = _handing(files)

    @cache
    def compiled(path: str) -> CompiledDocument:
        if path not in files.documents:
            raise ConfigError(f"the plan has no document {path}")
        return compile_document(path, files.documents[path].content, files.tspan, data)

    right_hand_sides = {name: compiled(_path(files, name, "rhs")) for name in names}
    maps = {name: compiled(_path(files, name, "map")) for name in map_names}
    limits = {name: compiled(_path(files, name, "limit")) for name in limit_names}
    kept_document = compiled(_KEPT_DOCUMENT) if kept_names else None
    handed_documents = [compiled(entry["document"]) for entry in handing]
    first = right_hand_sides[names[0]]
    shapes = _model_shapes(files, names[0], first)
    layout = StateLayout(
        tuple(
            replace(variable, index_sets=first.index_sets.get(variable.name, ()))
            for variable in StateLayout.of(shapes).variables
        )
    )
    u0 = np.concatenate([first.start[variable.name] for variable in layout.variables])
    others = [kept_document] if kept_document is not None else []
    parameters = _parameters(
        [
            *right_hand_sides.values(),
            *maps.values(),
            *limits.values(),
            *others,
            *handed_documents,
        ]
    )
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

    def bound(
        path: str, observeds: Sequence[str] = (), component: str | None = None
    ) -> BoundDocument:
        return bound_as(path, compiled(path), paths.index(path), observeds, component)

    def bound_as(
        path: str,
        document: CompiledDocument,
        number: int,
        observeds: Sequence[str],
        component: str | None,
    ) -> BoundDocument:
        if document.fixed_data:
            raise UnsupportedError(
                f"data that decides the size of an array ({', '.join(sorted(document.fixed_data))})"
            )
        fixed.update(document.fixed)
        for slot in document.program.forcing_slots:
            if slot.name in kept_sizes and prod(slot.shape) != kept_sizes[slot.name]:
                raise ConfigError(
                    f"{path} reads {slot.name!r} with the shape {slot.shape}, and "
                    f"{_KEPT_DOCUMENT} computes {kept_sizes[slot.name]} elements of it"
                )
        in_use[number] = BoundDocument.bind(
            document, number, layout, parameters, data_names + kept_names, observeds, component
        )
        return in_use[number]

    def sampler(path: str, listed: Sequence[str], observeds: Sequence[str] = ()) -> Sampler:
        """Return what computes the observeds that a document lists, in the plan's order."""
        outputs = {name: f"{_VALUES}.frozen_{number}" for number, name in enumerate(listed, 1)}
        document = bound(path, observeds, _VALUES)
        if document.blocks.keys() != set(outputs.values()):
            raise ConfigError(
                f"{path} computes {sorted(document.blocks)}, not one value for each of "
                f"{list(listed)}"
            )
        return Sampler(document, outputs)

    kept_sizes: dict[str, int] = {}
    kept = None
    if kept_names:
        kept = _kept(sampler(_KEPT_DOCUMENT, kept_names), layout.size, files.tspan[0])
        kept_sizes.update(kept.sizes)

    def derivative(name: str, kind: str) -> BoundDocument | None:
        path = _find(files, name, kind)
        observeds = _observeds(files.raw["operators"][name])
        return None if path is None else bound(path, observeds, "JacobianEval")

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
            new = [observed for observed in listed if observed not in seen]
            path = _find(files, name, kind)
            if new and path is not None:
                seen.update(new)
                made = sampler(path, listed, _observeds(entry))
                yield replace(made, outputs={name: made.outputs[name] for name in new})

    sites, sites_of = _sites(files, names)
    first_slots = sites.slots()

    def switches(name: str, documents: Sequence[BoundDocument | None]) -> SwitchingDocuments:
        """Return what locates the surfaces of an operator with these documents of the plan."""
        own = sorted(sites_of[name])
        shifts = {
            shift_name(number): slice(first_slots[number], first_slots[number + 1])
            for number in own
        }
        observeds = _observeds(files.raw["operators"][name])

        def rewritten(
            path: str, content: Mapping[str, Any], added: Sequence[str], component: str | None
        ) -> BoundDocument:
            document = compile_document(path, json.dumps(content).encode(), files.tspan, data)
            paths.append(f"{path} (with switching surfaces)")
            listed = [*observeds, *added]
            return bound_as(path, document, len(paths) - 1, listed, component)

        shifted = {}
        for document in documents:
            if document is None:
                continue
            path, component = document.path, "JacobianEval"
            content = with_shifts(json.loads(files.documents[path].content), sites, own)
            if content is None:
                continue
            is_rhs = document is documents[0]
            made = rewritten(path, content, [*shifts], None if is_rhs else component)
            if not is_rhs and made.blocks != document.blocks:
                raise ConfigError(f"{path} has other fields with its comparisons shifted")
            shifted[path] = made
        path = _path(files, name, "rhs")
        functions = switching_document(json.loads(files.documents[path].content), sites, own)
        return SwitchingDocuments(
            surfaces=Surfaces(
                slots=np.concatenate(
                    [np.arange(first_slots[number], first_slots[number + 1]) for number in own]
                ),
                zero_side=np.concatenate(
                    [
                        np.full(sites.sites[number].cells, sites.sites[number].zero_side, np.int8)
                        for number in own
                    ]
                ),
                state_free=np.concatenate(
                    [np.full(sites.sites[number].cells, sites_of[name][number]) for number in own]
                ),
            ),
            functions=rewritten(path, functions, (), COMPONENT),
            outputs=tuple(map(function_name, own)),
            shifted=shifted,
            shifts=shifts,
        )

    def explain_surface(slot: int) -> str:
        number = bisect_right(first_slots, slot) - 1
        return sites.sites[number].describe(slot - first_slots[number])

    def operator(name: str) -> PlannedOperator:
        advanced_with = _advanced_with(name, files)
        jacobian = time_derivative = None
        own_columns_only = _find(files, name, "jacobian") is None
        if advanced_with:
            jacobian = derivative(name, "split_jacobian" if own_columns_only else "jacobian")
            time_derivative = derivative(name, "time_derivative")
        right_hand_side = bound(_path(files, name, "rhs"), _observeds(files.raw["operators"][name]))
        return PlannedOperator(
            name=name,
            entry=files.raw["operators"][name],
            model=layout,
            advanced_with=advanced_with,
            right_hand_side=right_hand_side,
            jacobian=jacobian,
            own_columns_only=own_columns_only,
            time_derivative=time_derivative,
            samplers=tuple(samplers(name)),
            switches=(
                switches(name, (right_hand_side, jacobian, time_derivative))
                if name in sites_of
                else None
            ),
        )

    def planned_map(name: str) -> PlannedMap:
        path = _path(files, name, "map")
        # The document's values are in the order of their targets.
        targets = sorted(files.raw["operators"][name]["map"])
        handed = [own for entry in handing for own in entry["readers"].get(path, ())]
        computed = sampler(path, targets, handed)
        for entry, document in zip(handing, handed_documents, strict=True):
            sizes = _sizes_of(entry["observeds"], document)
            for own, observed in entry["readers"].get(path, {}).items():
                shape = maps[name].shapes.get(own)
                if own in shapes or shape is None or prod(shape) != sizes[observed]:
                    raise ConfigError(
                        f"{path} does not have {own!r} as a state of its own with the shape of "
                        f"{observed!r} in {document.path}"
                    )
        states = [target for target in targets if target in shapes]
        numbers = [target for target in targets if target not in shapes]
        if unknown := sorted(set(numbers) - parameters.keys()):
            raise ConfigError(f"map operator {name!r} sets {unknown}, which the model has not")
        for target in targets:
            found = computed.document.blocks[computed.outputs[target]][1]
            if found != prod(shapes.get(target, ())):
                raise ConfigError(f"{path} computes {found} elements of {target!r}")
        return PlannedMap(
            name=name,
            document=computed.document,
            writes=np.concatenate([np.empty(0, np.int64), *map(layout.positions, states)]),
            param_writes=np.array([list(parameters).index(x) for x in numbers], np.int64),
            states=tuple(computed.outputs[target] for target in states),
            parameters=tuple(computed.outputs[target] for target in numbers),
        )

    def planned_limit(name: str) -> PlannedLimit:
        document = limits[name]
        if (size := prod(document.shapes[f"{_VALUES}.frozen_1"])) != 1:
            raise ConfigError(f"{document.path} computes {size} elements, not one limit")
        return PlannedLimit(name, sampler(document.path, [name]))

    def handed_on(entry: Mapping[str, Any], document: CompiledDocument) -> HandedObserveds:
        values = sampler(document.path, entry["observeds"])
        map_of = {_path(files, name, "map"): name for name in map_names}
        return HandedObserveds(
            node=entry["node"],
            first=entry["from"],
            last=entry["to"],
            sizes=_sizes_of(entry["observeds"], document),
            sample=values,
            readers={map_of[path]: dict(names) for path, names in entry["readers"].items()},
        )

    operators = {name: operator(name) for name in names}
    planned_maps = {name: planned_map(name) for name in map_names}
    handed = tuple(map(handed_on, handing, handed_documents))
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
        maps=planned_maps,
        limits={name: planned_limit(name) for name in limit_names},
        documents=tuple(paths),
        fixed_parameters=fixed,
        forcing=tuple(data[name] for name in data_names),
        kept=kept,
        handed=handed,
        explain_check=explain,
        surfaces=first_slots[-1],
        explain_surface=explain_surface,
    )


def _sites(files: "PlanFiles", names: Sequence[str]) -> tuple[Sites, dict[str, dict[int, bool]]]:
    """Return the comparisons where the operators `names` switch, if some leaf locates them.

    With them comes, for each operator whose surfaces a leaf locates, the numbers of its own,
    each with whether the operator compares nothing there that depends on the state.
    """
    located = {}
    for node in walk(files.config.schedule):
        if isinstance(node, StepOptions) and node.locates_surfaces:
            located.update({name: node.id for name in node.operators})
    sites, sites_of = Sites(), {}
    # The numbers are those of the whole plan, whichever operators need them.
    for name in names if located else ():
        content = files.documents[_path(files, name, "rhs")].content
        own: dict[int, bool] = {}
        for site in discover(json.loads(content)):
            number = sites.number(site)
            own[number] = own.get(number, True) and site.state_free
        if own and name in located:
            if files.raw["operators"][name].get("held"):
                raise UnsupportedError(
                    "a leaf that chooses its own steps, of an operator with held inputs and "
                    f"switching surfaces ({name!r})",
                    located[name],
                )
            sites_of[name] = own
    return sites, sites_of


def _observeds(entry: Mapping[str, Any]) -> tuple[str, ...]:
    """Return the observeds that an operator's documents take as states."""
    return tuple(sorted({name for key in _OBSERVEDS for name in entry.get(key, ())}))


def _model_shapes(
    files: "PlanFiles", operator: str, document: CompiledDocument
) -> dict[str, tuple[int, ...]]:
    """Return the shapes of the model's states in an operator's right-hand-side document."""
    observeds = _observeds(files.raw["operators"][operator])
    return {name: document.shapes[name] for name in sorted(document.shapes.keys() - set(observeds))}


def _find(files: "PlanFiles", operator: str, kind: str) -> str | None:
    """Return the path of an operator's document of a kind, if it has one."""
    for path, document in files.documents.items():
        if document.operator == operator and document.kind == kind:
            return path
    return None


def _path(files: "PlanFiles", operator: str, kind: str) -> str:
    """Return the path of a document that an operator must have."""
    path = _find(files, operator, kind)
    if path is None:
        what = "right-hand-side" if kind == "rhs" else kind
        raise ConfigError(f"the plan has no {what} document for operator {operator!r}")
    return path


def _sizes_of(listed: Sequence[str], document: CompiledDocument) -> dict[str, int]:
    """Return the elements of each observed whose values a document computes."""
    shapes = [document.shapes[f"{_VALUES}.frozen_{number}"] for number in range(1, len(listed) + 1)]
    return dict(zip(listed, map(prod, shapes), strict=True))


def _kept(values: Sampler, size: int, t0: float) -> KeptObserveds:
    """Return the kept observeds of a plan. Their document reads the parameters alone, so it is
    evaluated at a state of zeros."""

    @jax.jit
    def evaluate(p: jax.Array) -> tuple[Forcing, DocumentFault]:
        made = values(jnp.zeros(size), p, jnp.float64(t0), ())
        return tuple(made.values.values()), made.fault

    blocks = values.document.blocks
    return KeptObserveds({name: blocks[own][1] for name, own in values.outputs.items()}, evaluate)


def _handing(files: "PlanFiles") -> list[Mapping[str, Any]]:
    """Return the entries of the plan's `handed`, after checking them against the schedule."""
    nodes = {node.id: node for node in walk(files.config.schedule)}
    entries: list[Mapping[str, Any]] = files.raw.get("handed", [])
    for entry in entries:
        node, document = nodes.get(entry["node"]), entry["document"]
        if not isinstance(node, SequenceNode):
            raise ConfigError(f"{document}: the schedule has no sequence {entry['node']!r}")
        if not 0 <= entry["from"] <= entry["to"] < len(node.children):
            raise ConfigError(f"{document}: node {node.id!r} does not have the children it names")
        # A node inside a child, or one that applies a stage map, does not read these values.
        span = {
            child.id
            for child in node.children[entry["from"] : entry["to"] + 1]
            if isinstance(child, MapNode)
        }
        for path, names in entry["readers"].items():
            reader = files.documents.get(path)
            if reader is None or not set(names.values()) <= set(entry["observeds"]):
                raise ConfigError(f"{document}: the plan has no such reader as it lists in {path}")
            if reader.kind != "map":
                raise UnsupportedError(
                    f"observeds handed on to a document of kind {reader.kind!r} ({path})", node.id
                )
            uses = {
                other.id
                for other in nodes.values()
                if (isinstance(other, MapNode) and other.operator == reader.operator)
                or (isinstance(other, SplitExplicitNode) and reader.operator in other.stage_map)
            }
            if not uses or not uses <= span:
                raise ConfigError(
                    f"{document}: the map of {path} is applied by none of the map nodes of its "
                    "span, or by another node too"
                )
    return entries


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
                together.update(node.evaluated)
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
