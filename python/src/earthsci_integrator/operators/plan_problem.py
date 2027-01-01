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

from ..errors import ConfigError, ForcingReadError, UnsupportedError
from ..forcing import DataBuffer
from ..problem import Problem, StateLayout
from ..schedule import (
    CoupledNode,
    MapNode,
    MaximumLimit,
    RunConfig,
    ScheduleNode,
    SequenceNode,
    SolveNode,
    SplitExplicitNode,
    StepOptions,
    SubcycleNode,
    matches,
    walk,
)
from .documents import (
    BoundDocument,
    CompiledDocument,
    array_parameters,
    compile_document,
    is_local_to,
)
from .groups import GroupDocument, at_group, grouped_nodes
from .interface import (
    AlgebraicEquations,
    DataWindow,
    DocumentFault,
    Forcing,
    HandedObserveds,
    KeptObserveds,
    Surfaces,
)
from .planned import (
    PlannedLimit,
    PlannedMap,
    PlannedObserveds,
    PlannedOperator,
    Sampler,
    SwitchingDocuments,
)
from .planned_products import (
    DOCUMENT_KINDS,
    OF_BOUNDS,
    OF_DATA,
    OF_PARAMETERS,
    DifferentiatedObserveds,
    DifferentiatedOperator,
    PlannedInitialState,
    ProductDocument,
    bind_product,
    box_of,
    component_of,
    product_inputs,
)
from .sites import (
    COMPONENT,
    Sites,
    discover,
    function_name,
    independent_cells,
    read_by_sites,
    shift_name,
    switching_document,
    with_shifts,
)

if TYPE_CHECKING:
    from ..plan import PlanFiles

_KEPT_DOCUMENT = "derived/kept.esm"
_INITIAL = "derived/initial-condition.{}.esm"
_INITIAL_DOCUMENTS = tuple(_INITIAL.format(kind) for kind in ("rhs", "vjp", "vjp_forcing"))
"""The equations of the initial state, and the products of their derivatives."""

_VALUES = "FrozenEval"
"""The component of a document whose states' derivatives are the values of observeds."""

_SPLIT_OBSERVEDS = ("lagged", "carried", "averaged", "step_start")
_OBSERVEDS = ("held", *_SPLIT_OBSERVEDS, "invariant")
"""Keys of an operator's entry that list the observeds its documents take as states. Only
`split_explicit` nodes have those of `_SPLIT_OBSERVEDS`."""


def scheduled_operators(files: "PlanFiles") -> tuple[str, ...]:
    """Return the term and the algebraic operators the schedule names, in tree order.

    Raises `UnsupportedError` for one that this runtime cannot build.
    """
    names: dict[str, None] = {}
    for name, node in _uses(files.config.schedule):
        entry = files.raw["operators"][name]
        # Which operators of a `coupled` node are algebraic was read from their kinds.
        solved = isinstance(node, SolveNode) or (
            isinstance(node, CoupledNode) and name in node.algebraic
        )
        if entry["kind"] != ("algebraic" if solved else "rhs"):
            raise UnsupportedError(f"operator {name!r} of kind {entry['kind']!r}", node.id)
        if not isinstance(node, SplitExplicitNode):
            for key in _SPLIT_OBSERVEDS:
                if entry.get(key):
                    raise UnsupportedError(f"observeds that are {key} (operator {name!r})", node.id)
        names[name] = None
    if not names:
        raise UnsupportedError("a plan without operators")
    return tuple(names)


def _uses(
    root: ScheduleNode,
) -> Iterator[tuple[str, StepOptions | SplitExplicitNode | SolveNode]]:
    """Yield each term or algebraic operator a node names, with the node."""
    for node in walk(root):
        if isinstance(node, SolveNode):
            yield node.operator, node
        elif isinstance(node, StepOptions | SplitExplicitNode):
            for name in node.evaluated if isinstance(node, StepOptions) else node.operators:
                yield name, node


def _solves(root: ScheduleNode) -> Iterator[SolveNode]:
    """Yield the `solve` nodes and the initializations of the `coupled` nodes."""
    for node in walk(root):
        if isinstance(node, SolveNode):
            yield node
        elif isinstance(node, CoupledNode) and (solve := node.initialization) is not None:
            yield solve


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


def plan_problem(files: "PlanFiles", data: Mapping[str, DataBuffer]) -> Problem:
    """Build the operators that a plan's schedule names, and the problem they make up.

    `data` has an entry for each parameter of the plan's `forcing`.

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
    wanted = files.config.adjoint.wrt if files.config.adjoint is not None else ()
    field_names = _fields(files, wanted)
    data_names = tuple(sorted(files.raw.get("forcing", {})))
    kept_names = tuple(files.raw.get("kept", ()))
    handing = _handing(files)
    # Initial values can depend on the data at the start of the run.
    at_start = {name: buffer.value(0) for name, buffer in data.items()}

    @cache
    def compiled(path: str) -> CompiledDocument:
        if path not in files.documents:
            raise ConfigError(f"the plan has no document {path}")
        content = files.documents[path].content
        return compile_document(path, content, files.tspan, at_start, field_names)

    kinds = {
        name: "residual" if files.raw["operators"][name]["kind"] == "algebraic" else "rhs"
        for name in names
    }
    right_hand_sides = {name: compiled(_path(files, name, kind)) for name, kind in kinds.items()}
    maps = {name: compiled(_path(files, name, "map")) for name in map_names}
    limits = {name: compiled(_path(files, name, "limit")) for name in limit_names}
    located = {
        node.id: node.tolerance.switching_entries
        for node in walk(files.config.schedule)
        if isinstance(node, SubcycleNode) and node.tolerance is not None and node.tolerance.locate
    }
    switching = {node: compiled(_path(files, node, "switching")) for node in located}
    kept_document = compiled(_KEPT_DOCUMENT) if kept_names else None
    handed_documents = [compiled(entry["document"]) for entry in handing]
    initial_documents = [compiled(path) for path in _INITIAL_DOCUMENTS if path in files.documents]
    first = right_hand_sides[names[0]]
    shapes = _model_shapes(files, names[0], first)
    layout = StateLayout(
        tuple(
            replace(variable, index_sets=first.index_sets.get(variable.name, ()))
            for variable in StateLayout.of(shapes).variables
        )
    )
    initial = next(
        (compiled(p) for p, d in files.documents.items() if d.kind == "initial_state"), None
    )
    if initial is None:
        if fed := sorted(first.initial_names & set(data_names)):
            raise ConfigError(
                f"the initial state depends on the data of {fed[0]!r}, and the plan has no "
                "initial-state document: plan the model again"
            )
        initial = first
    elif initial.shapes.items() != shapes.items():
        raise ConfigError(f"{initial.path} and {first.path} declare different states")
    u0 = np.concatenate([initial.start[variable.name] for variable in layout.variables])
    others = [kept_document] if kept_document is not None else []
    parameters, fields = _parameters(
        [
            *right_hand_sides.values(),
            *maps.values(),
            *limits.values(),
            *switching.values(),
            *others,
            *handed_documents,
            *initial_documents,
        ]
    )
    windows = _windows(files, wanted, data_names, [*right_hand_sides.values(), *initial_documents])
    for name, document in right_hand_sides.items():
        if _model_shapes(files, name, document) != shapes:
            raise ConfigError(f"{document.path} and {first.path} declare different states")
        for state in shapes:
            if not np.array_equal(document.start[state], first.start[state], equal_nan=True):
                raise ConfigError(
                    f"{document.path} and {first.path} give {state!r} different initial values"
                )

    by_parameters = any(wrt.startswith(("params:", "fields:")) for wrt in wanted)
    fixed: dict[str, float] = {}
    in_use: dict[int, BoundDocument] = {}
    in_groups: dict[int, GroupDocument] = {}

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
            document,
            number,
            layout,
            parameters,
            data_names + kept_names,
            observeds,
            component,
            fields,
        )
        return in_use[number]

    def sampler(
        path: str, listed: Sequence[str], observeds: Sequence[str] = (), *, rates: bool = False
    ) -> Sampler:
        """Return what computes the observeds that a document lists, in the plan's order.

        With `rates` its document computes the derivatives of the model's states too.
        """
        outputs = {name: f"{_VALUES}.frozen_{number}" for number, name in enumerate(listed, 1)}
        if rates:
            document = bound(path, (*observeds, *outputs.values()))
        else:
            document = bound(path, observeds, _VALUES)
        made = {name for name in document.blocks if name.startswith(f"{_VALUES}.")}
        if made != set(outputs.values()):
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

    # A residual has no trajectory that could cross a surface.
    sites, sites_of = _sites(files, [name for name in names if kinds[name] == "rhs"])
    first_slots = sites.slots()

    def switches(name: str, documents: Sequence[BoundDocument | None]) -> SwitchingDocuments:
        """Return what locates the surfaces of an operator with these documents of the plan."""
        own = sorted(sites_of[name])
        shifts = {
            shift_name(number): slice(first_slots[number], first_slots[number + 1])
            for number in own
        }
        observeds = _observeds(files.raw["operators"][name])

        shifted = {}
        for document in documents:
            if document is None:
                continue
            component = None if document is documents[0] else "JacobianEval"
            made = held_on_a_side(name, document, observeds, component)
            if made is not None:
                shifted[document.path] = made
        path = _path(files, name, "rhs")
        content = json.loads(files.documents[path].content)
        grid = [sites.sites[i] for i in own if not sites_of[name][i]]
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
                independent_cells=bool(grid)
                and all(site.shape == grid[0].shape for site in grid)
                and independent_cells(content, grid[0]),
                sites_per_cell=len(grid),
                buffers=frozenset(read_by_sites(content, sites, own, data_names)),
            ),
            functions=rewritten(
                path, switching_document(content, sites, own), observeds, COMPONENT
            ),
            outputs=tuple(map(function_name, own)),
            shifted=shifted,
            shifts=shifts,
        )

    def rewritten(
        path: str, content: Mapping[str, Any], given: Sequence[str], component: str | None
    ) -> BoundDocument:
        document = compile_document(
            path, json.dumps(content).encode(), files.tspan, at_start, field_names
        )
        paths.append(f"{path} (with switching surfaces)")
        return bound_as(path, document, len(paths) - 1, given, component)

    def held_on_a_side(
        name: str,
        document: BoundDocument,
        given: Sequence[str],
        component: str | None,
        *,
        reductions: bool = False,
    ) -> BoundDocument | None:
        """Return a document of an operator with its comparisons shifted, if it has any.

        `given` are the observeds that it takes, and `component` is as in `bound`.
        """
        path, own = document.path, sorted(sites_of[name])
        content = json.loads(files.documents[path].content)
        content = with_shifts(content, sites, own, reductions=reductions)
        if content is None:
            return None
        made = rewritten(path, content, [*given, *map(shift_name, own)], component)
        if component is not None and made.blocks != document.blocks:
            raise ConfigError(f"{path} has other fields with its comparisons shifted")
        return made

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
        path = _path(files, name, kinds[name])
        right_hand_side = bound(path, _observeds(files.raw["operators"][name]))
        made = PlannedOperator(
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
        return made if files.config.adjoint is None else differentiated(made)

    def product_document(entry: Mapping[str, Any], product: str, path: str) -> ProductDocument:
        kind = DOCUMENT_KINDS[product]
        given = (*_observeds(entry), *product_inputs(entry, kind))
        document = bound(path, given, component_of(kind))
        places = {name: (place, 1) for place, name in enumerate(parameters)}
        places |= {name: (start, prod(shape)) for name, (start, shape) in fields.items()}
        return bind_product(entry, product, document, layout, places, windows)

    def initial_state() -> PlannedInitialState | None:
        """Return the equations of the initial state, if the plan has products of them."""
        if (entry := files.raw.get("initial_condition")) is None or not (by_parameters or windows):
            return None
        products = {
            product: product_document(entry, product, _INITIAL.format(kind))
            for product, kind, needed in (
                ("vjp_p", "vjp", by_parameters),
                ("vjp_forcing", "vjp_forcing", bool(windows)),
            )
            if kind in entry and needed
        }
        return PlannedInitialState(
            model=layout,
            document=bound(_INITIAL.format("rhs")),
            by_parameters=products.get("vjp_p"),
            by_data=products.get("vjp_forcing"),
            differentiated=frozenset(name for kind in entry for name in entry[kind]["vjp"]),
        )

    def differentiated(operator: PlannedOperator) -> DifferentiatedOperator:
        """Return an operator with the products of its derivatives that the plan has."""
        name, entry, whole = operator.name, operator.entry, operator.jacobian
        if _find(files, name, DOCUMENT_KINDS["vjp_u"]) is not None:
            whole = None
        elif whole is None or operator.own_columns_only:
            whole = derivative(name, "jacobian")
        products = {}
        for product, kind in DOCUMENT_KINDS.items():
            path = _find(files, name, kind)
            if product == OF_BOUNDS:
                continue
            if (path is None) != (kind not in entry):
                has, lacks = ("entry", "document") if path is None else ("document", "entry")
                raise ConfigError(f"operator {name!r} has the {has} {kind!r} without its {lacks}")
            if path is None:
                continue
            if product in OF_PARAMETERS and not by_parameters:
                continue
            if product in OF_DATA and not windows:
                continue
            products[product] = product_document(entry, product, path)
        if operator.switches is not None:
            switches, shifted = operator.switches, {}
            if whole is not None and whole.path not in switches.shifted:
                shifted[whole.path] = held_on_a_side(name, whole, _observeds(entry), "JacobianEval")
            for product, made in products.items():
                kind = DOCUMENT_KINDS[product]
                given = (*_observeds(entry), *product_inputs(entry, kind))
                shifted[made.document.path] = held_on_a_side(
                    name, made.document, given, component_of(kind), reductions=True
                )
            added = {path: document for path, document in shifted.items() if document}
            operator = replace(
                operator, switches=replace(switches, shifted={**switches.shifted, **added})
            )
        scalars = tuple(parameters)[: len(parameters) - sum(prod(s) for _, s in fields.values())]
        return DifferentiatedOperator.of(operator, (*scalars, *fields), whole, products)

    def frozen_operator(name: str, observeds: Sequence[str]) -> PlannedOperator | None:
        """Return the residual whose Jacobian holds the observeds that a method freezes."""
        path = _find(files, name, "frozen_jacobian")
        if path is None:
            return None
        whole = operators[name]
        own_names = {each: f"{_VALUES}.frozen_{i}" for i, each in enumerate(observeds, 1)}
        structure = {**whole.structure, "bands": whole.entry["frozen_bands"]}
        return replace(
            whole,
            entry={**whole.entry, "structure": structure},
            jacobian=bound(path, tuple(own_names.values()), "JacobianEval"),
            own_columns_only=False,
            own_names=own_names,
        )

    def algebraic_equations(name: str) -> AlgebraicEquations:
        entry, residual = files.raw["operators"][name], operators[name].right_hand_side
        observeds = invariant = None
        if listed := entry.get("frozen", ()):
            both = bool(entry.get("frozen_gives_residual"))
            path = _path(files, name, "frozen_residual")
            observeds = PlannedObserveds(
                sampler=sampler(path, listed, _observeds(entry), rates=both),
                frozen=frozen_operator(name, listed),
                unknowns=tuple(state.name for state in operators[name].written) if both else (),
            )
            if (of_bounds := _find(files, name, DOCUMENT_KINDS[OF_BOUNDS])) is not None:
                product = product_document(entry, OF_BOUNDS, of_bounds)
                names = {each: f"{_VALUES}.frozen_{i}" for i, each in enumerate(listed, 1)}
                observeds = DifferentiatedObserveds.of(observeds, product, names)
        if held := entry.get("invariant", ()):
            invariant = sampler(_path(files, name, "invariant"), held)
        limits = {
            state: (pair.get("lb"), pair.get("ub"))
            for state, pair in entry.get("bounds", {}).items()
        }
        solves = [node for node in _solves(files.config.schedule) if name in node.operators]
        named = {source for pair in limits.values() for source in pair}
        named.update(source for node in solves for source in node.method.scale.values())
        arrays = {source for source in named if isinstance(source, str)}
        arrays -= {*parameters, *listed, *fields}
        # The document has a default for a data-fed parameter too, which is not its value.
        if fed := sorted(arrays & {*data_names, *kept_names}):
            raise UnsupportedError(
                f"a bound or a scale that is a data-fed parameter or a kept observed which the "
                f"solve does not evaluate ({', '.join(fed)})",
                solves[0].id,
            )
        return AlgebraicEquations(
            bounds=limits,
            arrays={each: _array_parameter(files, residual.path, each) for each in sorted(arrays)},
            observeds=observeds,
            is_local_to=lambda sets: is_local_to(residual.program, sets),
            invariant=invariant,
        )

    def handed_to(path: str) -> list[str]:
        """Return the states that a document has for the observeds handed on to it."""
        for entry, document in zip(handing, handed_documents, strict=True):
            sizes = _sizes_of(entry["observeds"], document)
            for own, observed in entry["readers"].get(path, {}).items():
                shape = compiled(path).shapes.get(own)
                if own in shapes or shape is None or prod(shape) != sizes[observed]:
                    raise ConfigError(
                        f"{path} does not have {own!r} as a state of its own with the shape of "
                        f"{observed!r} in {document.path}"
                    )
        return [own for entry in handing for own in entry["readers"].get(path, ())]

    def planned_map(name: str) -> PlannedMap:
        path = _path(files, name, "map")
        # The document's values are in the order of their targets.
        targets = sorted(files.raw["operators"][name]["map"])
        computed = sampler(path, targets, handed_to(path))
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

    grouped = grouped_nodes(files.config.schedule)
    limits_of_groups = {limit.source for node in grouped for limit in node.limits}

    def planned_limit(name: str) -> PlannedLimit:
        document = limits[name]
        size = prod(document.shapes[f"{_VALUES}.frozen_1"])
        # A group of a subcycle can have a value of its own.
        if size != 1 and name not in limits_of_groups:
            raise ConfigError(f"{document.path} computes {size} elements, not one limit")
        return PlannedLimit(name, sampler(document.path, [name], handed_to(document.path)))

    def handed_on(entry: Mapping[str, Any], document: CompiledDocument) -> HandedObserveds:
        values = sampler(document.path, entry["observeds"])

        def readers(kind: str, names: Iterable[str]) -> dict[str, Mapping[str, str]]:
            paths = {name: _path(files, name, kind) for name in names}
            found = {name: entry["readers"].get(path) for name, path in paths.items()}
            return {name: dict(own) for name, own in found.items() if own}

        return HandedObserveds(
            node=entry["node"],
            first=entry["from"],
            last=entry["to"],
            sizes=_sizes_of(entry["observeds"], document),
            sample=values,
            readers=readers("map", map_names),
            limit_readers=readers("limit", limit_names),
        )

    operators = {name: operator(name) for name in names}
    algebraic = {name: algebraic_equations(name) for name in names if kinds[name] == "residual"}
    planned_maps = {name: planned_map(name) for name in map_names}
    handed = tuple(map(handed_on, handing, handed_documents))
    _refuse_bindings(files.config.schedule, fixed)

    def explain(document: int, check: int, details: np.ndarray) -> str:
        return (in_groups.get(document) or in_use[document]).describe(check, details.tolist())

    def numbered(document: GroupDocument) -> int:
        paths.append(f"{document.path} (at one group)")
        in_groups[len(paths) - 1] = document
        return len(paths) - 1

    problem = Problem(
        name=files.config.model,
        layout=layout,
        u0=u0,
        param_names=tuple(parameters),
        p=np.array(list(parameters.values()), dtype=np.float64),
        tspan=files.tspan,
        operators=operators,
        algebraic=algebraic,
        maps=planned_maps,
        limits={name: planned_limit(name) for name in limit_names},
        switching={
            node: sampler(document.path, located[node]) for node, document in switching.items()
        },
        documents=tuple(paths),
        fixed_parameters=fixed,
        fields=fields,
        initial_parameters=initial.initial_names & {*parameters, *fields, *data_names},
        initial_state=initial_state(),
        windows=windows,
        forcing=tuple(_as_read(data[name], in_use.values()) for name in data_names),
        kept=kept,
        handed=handed,
        explain_check=explain,
        surfaces=first_slots[-1],
        explain_surface=explain_surface,
    )
    groups = {node.id: at_group(problem, node, numbered) for node in grouped}
    return replace(problem, groups=groups, documents=tuple(paths))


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
            if held := files.raw["operators"][name].get("held"):
                count = sum(sites.sites[number].cells for number in own)
                raise UnsupportedError(
                    f"a leaf that chooses its own steps, of the operator {name!r} with held "
                    f"inputs ({', '.join(held)}) and {count} switching surfaces",
                    located[name],
                )
            sites_of[name] = own
    return sites, sites_of


def _as_read(data: DataBuffer, documents: Iterable[BoundDocument]) -> DataBuffer:
    """Return data in the order and the type in which the documents read it.

    What none of them reads is data for initial values alone. It is taken at the start of the
    run, and when it changes later is of no concern.
    """
    slots = (slot for document in documents for slot in document.program.forcing_slots)
    slot = next((slot for slot in slots if slot.name == data.name), None)
    if slot is None:
        return DataBuffer.constant(data.name, data.value(0), data.source)
    if data.times.size > 1:
        try:
            data.value(data.times.size - 1)
        except ForcingReadError as error:
            raise ConfigError(str(error)) from error
    from earthsci_ast import forcing_from_sample

    return replace(
        data,
        read=lambda number: forcing_from_sample(data.read(number), slot),
        shape=(prod(slot.shape),),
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


def _array_parameter(files: "PlanFiles", path: str, name: str) -> np.ndarray:
    """Return the elements of an array parameter that a document declares, column-major."""
    component, _, own = name.rpartition(".")
    models = json.loads(files.documents[path].content)["models"]
    variable = models.get(component, {}).get("variables", {}).get(own)
    if variable is None or variable["type"] != "parameter" or variable.get("default") is None:
        raise ConfigError(f"{path} gives {name!r} no value, which a bound or a scale names")
    return np.ravel(np.asarray(variable["default"], dtype=np.float64), order="F")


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
            if reader.kind == "limit":
                _check_limit_reader(files.config, node, entry, reader.operator)
                continue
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


def _check_limit_reader(
    config: RunConfig, sequence: SequenceNode, entry: Mapping[str, Any], limit: str | None
) -> None:
    """Raise `ConfigError` unless a limit is evaluated only where a `sequence` hands on values."""
    named = [
        node
        for node in walk(config.schedule)
        if isinstance(node, SubcycleNode) and limit in {each.source for each in node.limits}
    ]
    elsewhere = limit in {each.source for each in config.step.limits}
    # The trials of a tolerance evaluate what is below them outside its sequence too.
    if (
        elsewhere
        or not named
        or any(node.child is not sequence or node.tolerance is not None for node in named)
    ):
        raise ConfigError(
            f"{entry['document']}: the limit {limit!r} is not one of a subcycle without tolerance "
            f"over {sequence.id!r} alone"
        )
    ids = [child.id for child in sequence.children]
    for node in named:
        if entry["from"] != (0 if node.after is None else ids.index(node.after) + 1):
            raise ConfigError(
                f"{entry['document']}: node {node.id!r} evaluates {limit!r} before another child"
            )


def _parameters(
    documents: Iterable[CompiledDocument],
) -> tuple[dict[str, float], dict[str, tuple[int, tuple[int, ...]]]]:
    """Return the parameters of all documents, and the place and the shape of each field.

    The scalar ones come first, in code-point order of their names, and then the elements of
    each field, which are named by their number.
    """
    values: dict[str, float] = {}
    arrays: dict[str, np.ndarray] = {}
    shapes: dict[str, tuple[int, ...]] = {}
    for document in documents:
        for name, value in document.defaults.items():
            if value is None:
                raise ConfigError(f"{document.path} gives the parameter {name!r} no value")
            values.setdefault(name, value)
        slots = {slot.name: tuple(slot.shape) for slot in document.program.forcing_slots}
        for name, array in document.fields.items():
            if not np.array_equal(arrays.setdefault(name, array), array, equal_nan=True):
                raise ConfigError(f"{document.path} gives {name!r} other values than the others")
            shapes[name] = slots[name]
    ordered = {name: values[name] for name in sorted(values)}
    fields = {}
    for name in sorted(arrays):
        fields[name] = len(ordered), shapes[name]
        ordered |= {f"{name}[{i}]": value for i, value in enumerate(arrays[name].tolist(), 1)}
    return ordered, fields


def _matches(wanted: Sequence[str], kind: str, name: str) -> bool:
    """Return whether an entry `kind:pattern` of `adjoint.wrt` matches a name."""
    patterns = [entry.removeprefix(f"{kind}:") for entry in wanted if entry.startswith(f"{kind}:")]
    return any(matches(pattern, name) for pattern in patterns)


def _fields(files: "PlanFiles", wanted: Sequence[str]) -> frozenset[str]:
    """Return the array parameters that the gradient of a run is with respect to."""
    if not any(entry.startswith("fields:") for entry in wanted):
        return frozenset()
    contents = [json.loads(document.content) for document in files.documents.values()]
    names = {name for content in contents for name in array_parameters(content)}
    return frozenset(name for name in names if _matches(wanted, "fields", name))


def _windows(
    files: "PlanFiles",
    wanted: Sequence[str],
    data_names: Sequence[str],
    documents: Sequence[CompiledDocument],
) -> tuple[DataWindow, ...]:
    """Return what the operators and the initial state have derivatives by of the data that the
    gradient of a run is with respect to. `documents` are those of their equations."""
    shapes = {
        slot.name: tuple(slot.shape)
        for document in documents
        for slot in document.program.forcing_slots
    }
    declared = {
        f"{component}.{name}": variable
        for document in documents
        for component, model in json.loads(files.documents[document.path].content)["models"].items()
        for name, variable in model["variables"].items()
    }
    entries = [*files.raw["operators"].values(), files.raw.get("initial_condition", {})]
    products = [entry["vjp_forcing"] for entry in entries if "vjp_forcing" in entry]
    windows = []
    for buffer, name in enumerate(data_names):
        if name not in shapes or not _matches(wanted, "forcing", name):
            continue
        rank = len(shapes[name])
        boxes = [box_of(product, name) for product in products if name in product["vjp"]]
        first = np.min([offset for offset, _ in boxes] or [(0,) * rank], axis=0)
        last = np.max([np.add(*box) for box in boxes] or [(0,) * rank], axis=0)
        if np.any(last > shapes[name]):
            raise ConfigError(f"the plan has derivatives outside the shape of {name!r}")
        windows.append(
            DataWindow(
                name=name,
                buffer=buffer,
                declared=shapes[name],
                offset=tuple(first.tolist()),
                shape=tuple((last - first).tolist()),
                axes=tuple(map(str, declared[name]["shape"])),
            )
        )
    return tuple(windows)


def _advanced_with(operator: str, files: "PlanFiles") -> frozenset[str]:
    """Return the states of the implicit steps that solve linear systems with an operator.

    There are none for an operator that only explicit methods advance.
    """
    together: set[str] = set()
    for node in walk(files.config.schedule):
        if isinstance(node, StepOptions) and node.linsolve is not None:
            if operator in node.operators:
                together.update(node.evaluated)
        elif isinstance(node, SolveNode) and node.method.linsolve is not None:
            together.update({operator} & {node.operator})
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
