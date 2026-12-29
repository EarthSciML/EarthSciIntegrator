"""Run configurations and plans from JSON to `schedule.RunConfig`.

The JSON Schemas of the specification check the structure of a document. The functions
here then read it without checking it again, fill in the defaults, and check the rules that
need no more than the schedule. A refused document raises `ConfigError`, whose message
gives the place and, where spec/planner-errors.json has one, the refusal code.
"""

import copy
import hashlib
import json
import math
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from functools import cache
from importlib.resources import files
from typing import Any, Literal

import numpy as np
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from .durations import parse_duration
from .errors import ConfigError, UnsupportedError
from .kernels.linear import UNSUPPORTED_SOLVERS
from .numerics import require_64_bit
from .operators.interface import Operator
from .problem import Problem, RunOptions, RunSpec, StateLayout
from .program.initialization import (
    FROZEN_OF_COUPLED,
    GMRES_OF_COUPLED,
    UNKNOWNS_WITHOUT_MACRO_STEP,
    check_coupled,
    solved_by_gmres,
    takes_the_macro_steps,
)
from .program.integrands import UNSUPPORTED as UNSUPPORTED_INTEGRALS
from .program.integrands import integrates
from .program.linearization import UNSUPPORTED_PRECISIONS, automatic_linsolve
from .program.solve_attempts import UNSUPPORTED_OPTIONS, keeps_jacobian_through_subcycle
from .program.split_rules import check_lists, check_operators
from .schedule import (
    Adjoint,
    AlternateMethod,
    CheckpointOptions,
    Control,
    Converged,
    CoupledNode,
    Domain,
    EveryNode,
    ExpressionLimit,
    ForwardBackward,
    FrozenOperator,
    Functional,
    GradientOutput,
    ImexPartition,
    ImplicitAfter,
    IncrementBinding,
    LeafNode,
    LeafPartition,
    LinsolveSpec,
    MacroStep,
    MapNode,
    MaximumLimit,
    Newton,
    NonlinearMethod,
    ObservedLimit,
    Output,
    OutputAxis,
    OutputSink,
    OutputVariable,
    Picard,
    PrecisionRoles,
    PseudoTransient,
    RecoverAction,
    Relax,
    Restart,
    RevertWarmStart,
    RunConfig,
    ScaleParameter,
    ScheduleNode,
    SequenceNode,
    SolveNode,
    SplitExplicitNode,
    StepLimit,
    StepOptions,
    StrangNode,
    SubcycleNode,
    SubcycleTolerance,
    Underrelax,
    UnderrelaxFrozen,
    children,
    names_a_value,
    walk,
)
from .tableau import tableau
from .version import SPEC_VERSION

type Json = Mapping[str, Any]

_LOCALITIES = frozenset({"pointwise", "column", "stencil", "global"})
_INITIALIZE: Json = {"newton": {}, "linesearch": "backtracking"}


# Structure: the JSON Schemas


@cache
def _validator(schema: str, definition: str) -> Draft202012Validator:
    schemas = {
        name: json.loads(
            (files(__package__) / "data" / "schemas" / f"{name}.schema.json").read_text("utf-8")
        )
        for name in ("run-config", "plan")
    }
    # An explicit part may be empty, and a plan writes it so when every term is implicit
    # (spec/run-config.md §4.5), but the schema wants an entry in it.
    imex = schemas["run-config"]["$defs"]["imex"]["properties"]
    imex["explicit"] = {"anyOf": [imex["explicit"], {"const": []}]}
    registry = Registry().with_resources(
        [(document["$id"], Resource.from_contents(document)) for document in schemas.values()]
    )
    return Draft202012Validator(
        {"$ref": f"{schemas[schema]['$id']}#{definition}"}, registry=registry
    )


def schema_problem(
    document: Any, schema: Literal["run-config", "plan"], definition: str = ""
) -> str | None:
    """Return what keeps a document from fitting a schema, or `None` when it fits.

    `definition` is the JSON pointer of a part of the schema. The text gives the JSON
    pointer of the defect in the document and the keyword of the schema that it breaks.
    """
    errors = list(_validator(schema, definition).iter_errors(document))
    if not errors:
        return None
    error = errors[0]
    while error.context:
        error = _nearest_branch(error.context)[0]
    pointer = "".join(f"/{key}" for key in error.absolute_path)
    return f"at {pointer!r}: {error.validator}: {error.message}"


def _nearest_branch(errors: Iterable[Any]) -> list[Any]:
    """Return the errors of the alternative of a `oneOf` or `anyOf` that fits best.

    That is the one whose errors lie deepest, of those the one with the fewest, and of those
    one for the value's own type. An alternative for another kind of node already fails at
    the node itself.
    """
    branches: dict[Any, list[Any]] = {}
    for error in errors:
        branches.setdefault(error.schema_path[0], []).append(error)
    return max(
        branches.values(),
        key=lambda branch: (
            min(len(error.path) for error in branch),
            -len(branch),
            branch[0].validator != "type",
        ),
    )


def _refusal(code: str, where: str, message: str) -> ConfigError:
    return ConfigError(f"{where}: {code}: {message}")


def check_version(document: Json) -> None:
    """Raise `ConfigError` unless a document targets the specification implemented here."""
    version = document.get("esm_integrator")
    if isinstance(version, str) and version != SPEC_VERSION:
        raise _refusal(
            "version_unsupported",
            "/esm_integrator",
            f"the document is for version {version} of the specification, and this package "
            f"implements {SPEC_VERSION}",
        )


# The schedule


def parse_node(
    raw: Mapping[str, Any], path: str = "root", parameters: Mapping[str, float] | None = None
) -> ScheduleNode:
    """Return the schedule node a JSON object describes, with every child.

    `path` is the node's path from the root (spec/plan.md §7.1), which is its id when it
    gives none. `parameters` are the values that durations may name. Options left out
    take the defaults of spec/plan.md §7.1. Every kind of node is accepted, supported or
    not. A malformed node raises `ConfigError` naming its path and key.

    A choice that depends on the model's structure takes the value for a model of no
    particular structure: a `linsolve` left out is `dense_lu`, and a `dt_scope` left out is
    `global`. A subcycle's `resolution` left out is no floor. An `alg` left to the planner
    raises `UnsupportedError`.
    """
    problem = schema_problem(raw, "run-config", "/$defs/node")
    if problem is not None:
        raise _refusal("run_config_invalid", f"schedule node {path!r}", problem)
    return _Reader(parameters=parameters or {}).tree(raw, path)


@dataclass(frozen=True, kw_only=True)
class _Reader:
    """Reads the nodes of a schedule that fits its schema."""

    parameters: Mapping[str, float] = field(default_factory=dict)
    """The values durations may name."""
    resolution: float | None = None
    """`step.resolution`, the floor of a subcycle that gives none."""
    operators: Mapping[str, Operator] = field(default_factory=dict)
    """The problem's operators, whose Jacobians decide about a `linsolve` left out."""
    algebraic: Collection[str] | None = None
    """Which operators are algebraic. `None` when nobody knows, and then a `coupled` node has
    an `initialize` whether it needs one or not."""
    partitions: Mapping[str, LeafPartition] = field(default_factory=dict)
    """How leaves are divided, by node id or operator name."""

    def tree(self, raw: Json, path: str) -> ScheduleNode:
        root = self.node(raw, path)
        ids = [node.id for node in walk(root)]
        for i, node_id in enumerate(ids):
            if node_id in ids[:i]:
                raise _refusal(
                    "duplicate_node_id",
                    f"schedule node {node_id!r}",
                    "another node has the same id",
                )
        _check_increments(root, ())
        return root

    def node(self, raw: Json, path: str) -> ScheduleNode:
        node_id = raw.get("id", path)
        if node_id != path and (node_id == "root" or node_id.startswith("root.")):
            raise _refusal(
                "node_id_reserved", f"schedule node {path!r}, id", f"{node_id!r} is another path"
            )
        kind = next(kind for kind in _NODE_READERS if kind in raw)
        return _NODE_READERS[kind](self, raw, path, node_id)

    # Every reader of a node takes the node, its path and its id.

    def leaf(self, raw: Json, path: str, node_id: str) -> LeafNode:
        options = self.step_options(raw, path, _names(raw["leaf"]))
        partition = self.partition(raw, path, node_id, options["operators"])
        if partition.reshard_every is not None and options["control"].dt_scope != "shard":
            raise _refusal(
                "reshard_without_shard_scope",
                f"schedule node {path!r}, partition/reshard",
                "only a leaf with dt_scope 'shard' composes its shards again",
            )
        return LeafNode(id=node_id, partition=partition, **options)

    def coupled(self, raw: Json, path: str, node_id: str) -> CoupledNode:
        # A choice left to the planner has one answer here (spec/run-config.md §4.3).
        alg = raw.get("alg", "auto")
        operators = _names(raw["coupled"])
        options = self.step_options(
            {**raw, "alg": "Rodas4" if alg == "auto" else alg}, path, operators
        )
        if options["control"].dt_scope != "global":
            raise _refusal(
                "dt_scope_not_local",
                f"schedule node {path!r}, control/dt_scope",
                "a coupled node steps globally",
            )
        for name in (node_id, *operators):
            if name in self.partitions and self.partitions[name].shards is not None:
                raise _refusal(
                    "run_config_invalid",
                    f"/partition/shards/{name}",
                    f"coupled node {node_id!r} cannot be sharded",
                )
        algebraic = tuple(name for name in operators if name in (self.algebraic or ()))
        initialize = None
        if self.algebraic is None or algebraic:
            # Blocks are those of one operator, so several are solved as one dense system.
            of_one = algebraic if len(algebraic) == 1 else ()
            initialize = self.method(raw.get("initialize", _INITIALIZE), of_one)
        return CoupledNode(id=node_id, initialize=initialize, algebraic=algebraic, **options)

    def sequence(self, raw: Json, path: str, node_id: str) -> SequenceNode:
        return SequenceNode(id=node_id, children=self.nodes(raw["sequence"], path))

    def strang(self, raw: Json, path: str, node_id: str) -> StrangNode:
        return StrangNode(id=node_id, children=self.nodes(raw["strang"], path))

    def tolerance(self, raw: Json, path: str) -> SubcycleTolerance:
        given: dict[str, Any] = {
            key: tuple(value) if isinstance(value, list) else value
            for key, value in raw.items()
            if key != "abstol_dims"  # Where a named abstol repeats; `abstol` still names it.
        }
        if "first_step" in raw:
            given["first_step"] = self.seconds(raw, "first_step", path)
        return SubcycleTolerance(**given)

    def subcycle(self, raw: Json, path: str, node_id: str) -> SubcycleNode:
        child = self.node(raw["subcycle"], f"{path}.subcycle")
        limits = self.limits(raw, path)
        resolution = self.resolution if limits else None
        if raw.get("resolution") == "none":
            resolution = None
        elif "resolution" in raw:
            resolution = self.seconds(raw, "resolution", path)
        if "after" in raw:
            _check_after(raw["after"], child, f"schedule node {path!r}, after")
        return SubcycleNode(
            id=node_id,
            child=child,
            n=raw.get("n"),
            limits=limits,
            resolution=resolution,
            after=raw.get("after"),
            group=tuple(raw.get("group", ())),
            group_dims=_tuples(raw.get("group_dims", {})),
            tolerance=self.tolerance(raw["tolerance"], path) if "tolerance" in raw else None,
        )

    def every(self, raw: Json, path: str, node_id: str) -> EveryNode:
        child = self.node(raw["every"], f"{path}.every")
        hold = raw.get("hold", "none")
        if hold == "tendency" and not isinstance(child, LeafNode):
            raise _refusal(
                "hold_tendency_child_not_leaf",
                f"schedule node {path!r}, every",
                "a node with hold 'tendency' runs a single leaf",
            )
        return EveryNode(
            id=node_id,
            child=child,
            period=self.seconds(raw, "period", path),
            phase=self.phase(raw, path),
            hold=hold,
        )

    def map(self, raw: Json, path: str, node_id: str) -> MapNode:
        return MapNode(id=node_id, operator=raw["map"], **_bindings(raw, path))

    def solve(self, raw: Json, path: str, node_id: str) -> SolveNode:
        return SolveNode(
            id=node_id,
            operator=raw["solve"],
            unknowns=tuple(raw["unknowns"]),
            method=self.method(raw["method"], (raw["solve"],)),
            warm_start=raw.get("warm_start", "previous"),
            uses_increment=_bindings(raw, path)["uses_increment"],
        )

    def split_explicit(self, raw: Json, path: str, node_id: str) -> SplitExplicitNode:
        parts = raw["split_explicit"]
        names: dict[str, Any] = {
            key: _names(parts.get(key, ()))
            for key in (
                *("slow", "fast", "scalar", "scalar_last", "finish_last", "stage_map"),
                *("frozen_first", "hold", "hold_first", "lag", "carry", "average", "step_start"),
            )
        }
        bindings = {key: parts[key] for key in parts if key.endswith("bind_dt")}
        fast_alg = ForwardBackward(**parts.get("fast_alg", {}).get("forward_backward", {}))
        node = SplitExplicitNode(
            id=node_id,
            substeps=parts["substeps"],
            alg=parts["alg"],
            fast_alg=fast_alg,
            frozen=self.frozen(parts, path),
            implicit_after=tuple(
                ImplicitAfter(entry["op"], entry["after"], tuple(entry.get("reform", ())))
                for entry in parts.get("implicit_after", ())
            ),
            **names,
            **bindings,
        )
        check_lists(node)
        return node

    # The parts of nodes

    def nodes(self, raw: Sequence[Json], path: str) -> tuple[ScheduleNode, ...]:
        return tuple(self.node(child, f"{path}.{i}") for i, child in enumerate(raw))

    def seconds(self, raw: Json, key: str, path: str) -> float:
        return _seconds(raw[key], self.parameters, f"schedule node {path!r}, {key}")

    def phase(self, raw: Json, path: str) -> float:
        return self.seconds(raw, "phase", path) if raw.get("phase", 0) != 0 else 0.0

    def limits(self, raw: Json, path: str) -> tuple[StepLimit, ...]:
        return _limits(raw, self.parameters, f"schedule node {path!r}")

    def frozen(self, raw: Json, path: str) -> tuple[FrozenOperator, ...]:
        return tuple(
            FrozenOperator(entry)
            if isinstance(entry, str)
            else FrozenOperator(
                entry["every"], self.seconds(entry, "period", path), self.phase(entry, path)
            )
            for entry in raw.get("frozen", ())
        )

    def step_options(self, raw: Json, path: str, operators: tuple[str, ...]) -> dict[str, Any]:
        """Return the fields of `StepOptions` other than the id."""
        where = f"schedule node {path!r}"
        alg = raw.get("alg", "auto")
        if alg == "auto":
            raise UnsupportedError("alg 'auto', which the planner resolves", raw.get("id", path))
        dt = raw.get("dt")
        if dt is not None and dt not in ("step", "accumulated"):
            dt = self.seconds(raw, "dt", path)
        control = self.control(raw.get("control", {}), path, adaptive=dt is None)
        implicit_solve = raw.get("implicit_solve", "converged")
        bindings = _bindings(raw, path)
        method = tableau(alg)
        if dt is None and (
            not method.has_error_estimate
            or (alg == "BackwardEuler" and implicit_solve == "linearized")
        ):
            raise _refusal("adaptive_without_error_estimate", where, f"alg {alg!r} here needs a dt")
        if "leaf" in bindings["bind_dt"].values():
            if dt is None and control.dt0 is None:
                raise _refusal(
                    "bind_dt_leaf_without_dt0",
                    f"{where}, bind_dt",
                    "a node that chooses its steps and binds a parameter to them needs control/dt0",
                )
            if control.dt_scope != "global":
                raise _refusal(
                    "dt_scope_bind_dt",
                    f"{where}, control/dt_scope",
                    "a parameter bound to the leaf's step has one value, so dt_scope is 'global'",
                )
        jacobian = raw.get("jacobian", "auto")
        return {
            "operators": operators,
            "alg": alg,
            "dt": dt,
            "control": control,
            "theta": raw.get("theta") if alg == "Theta" else None,
            "implicit_solve": implicit_solve,
            "jacobian": "symbolic" if jacobian == "auto" else jacobian,
            "linsolve": (
                self.linsolve(raw.get("linsolve", "auto"), operators)
                if method.family != "explicit_rk"
                else None
            ),
            # On any other method the key is ignored (spec/run-config.md §8 rule 6).
            "imex": _imex(raw, operators, where) if alg == "IMEXEuler" else None,
            "domain": _domain(raw.get("domain", {})),
            "frozen": self.frozen(raw, path),
            "freeze": tuple(raw.get("freeze", ())),
            **bindings,
        }

    def control(self, raw: Json, path: str, *, adaptive: bool) -> Control:
        given: dict[str, Any] = {
            key: raw[key] for key in ("reltol", "abstol", "maxiters", "error_outputs") if key in raw
        }
        given["uncontrolled"] = tuple(raw.get("uncontrolled", ()))
        if raw.get("dt_scope", "auto") != "auto":
            given["dt_scope"] = raw["dt_scope"]
        # A fixed step has no controller, whatever the document gives (spec/plan.md §7.1).
        if adaptive:
            if raw.get("controller", "auto") != "auto":
                given["controller"] = raw["controller"]
            for key in ("dt0", "dtmin", "dtmax"):
                if key in raw:
                    given[key] = _seconds(
                        raw[key], self.parameters, f"schedule node {path!r}, control/{key}"
                    )
        return Control(**given)

    def linsolve(self, raw: str | Json, operators: tuple[str, ...]) -> LinsolveSpec:
        if raw == "auto":
            known = [self.operators[name] for name in operators if name in self.operators]
            return automatic_linsolve(known if len(known) == len(operators) else ())
        kind: Any
        kind, options = (raw, {}) if isinstance(raw, str) else next(iter(raw.items()))
        defaults = {"block_lu": {"pivot": True, "refine": 0}, "sparse_block_lu": {"refine": 0}}
        return LinsolveSpec(kind=kind, **{**defaults.get(kind, {}), **options})

    def method(self, raw: Json, operators: tuple[str, ...]) -> NonlinearMethod:
        given: dict[str, Any] = {
            key: raw[key]
            for key in ("linesearch", "anderson", "maxiter", "on_maxiter", "scale", "step_scope")
            if key in raw
        }
        if "converged" in raw:
            given["converged"] = _converged(raw["converged"])
        # Relaxation solves no linear system.
        if "relax" not in raw or "linsolve" in raw:
            given["linsolve"] = self.linsolve(raw.get("linsolve", "auto"), operators)
        return NonlinearMethod(
            iteration=_iteration(raw),
            recover=tuple(_recover(action) for action in raw.get("recover", ())),
            **given,
        )

    def partition(
        self, raw: Json, path: str, node_id: str, operators: tuple[str, ...]
    ) -> LeafPartition:
        """Return a leaf's division: its own, else its id's, else its operators'."""
        by_operator = [self.partitions[name] for name in operators if name in self.partitions]
        if any(entry != by_operator[0] for entry in by_operator):
            raise _refusal(
                "partition_conflict",
                f"schedule node {path!r}",
                "the partition/shards entries of its operators disagree",
            )
        shared = self.partitions.get(node_id, by_operator[0] if by_operator else LeafPartition())
        if "partition" not in raw:
            return shared
        own = _partition(raw["partition"])
        if raw["partition"].keys() & {"shards", "shard_size"}:
            return own
        return replace(own, shards=shared.shards)


_NODE_READERS: dict[str, Callable[[_Reader, Json, str, str], ScheduleNode]] = {
    "leaf": _Reader.leaf,
    "coupled": _Reader.coupled,
    "sequence": _Reader.sequence,
    "strang": _Reader.strang,
    "subcycle": _Reader.subcycle,
    "every": _Reader.every,
    "split_explicit": _Reader.split_explicit,
    "map": _Reader.map,
    "solve": _Reader.solve,
}


def _seconds(value: float | str, parameters: Mapping[str, float], where: str) -> float:
    try:
        return parse_duration(value, parameters)
    except ConfigError as error:
        raise ConfigError(f"{where}: {error}") from None


def _names(raw: str | Sequence[str]) -> tuple[str, ...]:
    return (raw,) if isinstance(raw, str) else tuple(raw)


def _tuples(raw: Mapping[str, Sequence[int]]) -> dict[str, tuple[int, ...]]:
    return {name: tuple(values) for name, values in raw.items()}


def _limits(raw: Json, parameters: Mapping[str, float], where: str) -> tuple[StepLimit, ...]:
    limits: list[StepLimit] = []
    for i, entry in enumerate(raw.get("limits", ())):
        if isinstance(entry, str):
            limits.append(ObservedLimit(entry))
        elif "max" in entry:
            limits.append(
                MaximumLimit(_seconds(entry["max"], parameters, f"{where}, limits/{i}/max"))
            )
        else:
            limits.append(ExpressionLimit(entry["name"], entry["expr"]))
    return tuple(limits)


def _bindings(raw: Json, path: str) -> dict[str, Any]:
    """Return the fields `bind_dt` and `uses_increment` of a node."""
    increments = tuple(
        IncrementBinding(entry["from"], entry["states"]) for entry in raw.get("uses_increment", ())
    )
    bound = list(raw.get("bind_dt", {}))
    for binding in increments:
        for name in binding.states:
            if name in bound:
                raise _refusal(
                    "increment_binding_invalid",
                    f"schedule node {path!r}, uses_increment",
                    f"parameter {name!r} is bound twice",
                )
            bound.append(name)
    return {"bind_dt": raw.get("bind_dt", {}), "uses_increment": increments}


def _check_increments(node: ScheduleNode, earlier: Sequence[str]) -> None:
    """Refuse an increment of anything but an earlier child of the same sequence."""
    for binding in getattr(node, "uses_increment", ()):
        if binding.source not in earlier:
            raise _refusal(
                "increment_source_invalid",
                f"schedule node {node.id!r}, uses_increment",
                f"{binding.source!r} is not an earlier child of the same sequence",
            )
    ids: list[str] = []
    for child in children(node):
        _check_increments(child, ids)
        if isinstance(node, SequenceNode):
            ids.append(child.id)


def _check_after(after: str, node: ScheduleNode, where: str) -> None:
    """Refuse an `after` that is not among the leading solves and maps of a sequence."""
    for child in children(node) if isinstance(node, SequenceNode) else ():
        if not (isinstance(child, SolveNode) or (isinstance(child, MapNode) and not child.bind_dt)):
            break
        if child.id == after:
            return
    raise _refusal(
        "step_after_invalid",
        where,
        f"{after!r} is not a child of the sequence with only solves, and maps that bind no "
        "step size, at or before it",
    )


def _imex(raw: Json, operators: tuple[str, ...], where: str) -> ImexPartition:
    if "imex" not in raw:
        raise _refusal("imex_partition_invalid", where, "alg 'IMEXEuler' needs imex")
    implicit = _names(raw["imex"]["implicit"])
    if "explicit" in raw["imex"]:
        return ImexPartition(_names(raw["imex"]["explicit"]), implicit)
    if _LOCALITIES & set(implicit):
        raise UnsupportedError(
            "an imex partition by locality, which the planner resolves", raw.get("id")
        )
    return ImexPartition(tuple(name for name in operators if name not in implicit), implicit)


def _domain(raw: Json) -> Domain:
    given = dict(raw)
    if isinstance(raw.get("nonnegative"), list):
        given["nonnegative"] = tuple(raw["nonnegative"])
    return Domain(**given)


def _partition(raw: Json) -> LeafPartition:
    shards, reshard = raw.get("shards", "auto"), raw.get("reshard", "none")
    return LeafPartition(
        shards=None if shards == "auto" else shards,
        shard_size=raw.get("shard_size"),
        lanes=raw.get("lanes"),
        reshard_every=None if reshard == "none" else reshard["every"],
    )


def _iteration(raw: Json) -> Newton | Picard | PseudoTransient | Relax:
    if "newton" in raw:
        return Newton(**raw["newton"])
    if "picard" in raw:
        return Picard(tuple(raw["picard"]["freeze"]))
    if "ptc" in raw:
        return PseudoTransient(**raw["ptc"])
    parts = dict(raw["relax"])
    group, dims = tuple(parts.pop("group", ())), _tuples(parts.pop("group_dims", {}))
    return Relax(group=group, group_dims=dims, **parts)


def _converged(raw: Json) -> Converged:
    norm = raw.get("norm", "l2")
    by = {} if norm == "l2" else norm
    return Converged(
        residual=raw.get("residual"),
        rel_change=raw.get("rel_change"),
        tol=raw.get("tol"),
        l1_by=by.get("l1_by"),
        l1_stride=by.get("stride"),
        l1_count=by.get("count"),
    )


def _recover(raw: str | Json) -> RecoverAction:
    if isinstance(raw, str):
        return RevertWarmStart()
    if "underrelax" in raw:
        return Underrelax(raw["underrelax"])
    if "underrelax_frozen" in raw:
        return UnderrelaxFrozen(raw["underrelax_frozen"])
    if "scale_param" in raw:
        return ScaleParameter(raw["scale_param"], raw["by"], raw.get("max", 1))
    method = raw["method"]
    iteration = _iteration(method)
    assert isinstance(iteration, Newton | PseudoTransient)  # by the schema
    options = {key: method[key] for key in ("linesearch", "maxiter") if key in method}
    return AlternateMethod(iteration=iteration, **options)


# The other settings


def _macro_step(raw: Json, parameters: Mapping[str, float], root: ScheduleNode) -> MacroStep:
    durations = {
        key: _seconds(raw[key], parameters, f"/step/{key}")
        for key in ("dt", "hit_multiples", "resolution")
        if key in raw
    }
    if "dt" not in raw and "limits" not in raw:
        if not (isinstance(root, StepOptions) and root.is_adaptive):
            raise _refusal(
                "step_control_missing",
                "/step",
                "only a single node that chooses its own steps runs without dt or limits",
            )
    if "after" in raw:
        _check_after(raw["after"], root, "/step/after")
    return MacroStep(
        limits=_limits(raw, parameters, "/step"),
        hit=tuple(sorted(raw.get("hit", ()))),
        after=raw.get("after"),
        **durations,
    )


def parse_adjoint(raw: Json, planned: Json | None = None, *, has_stores: bool = False) -> Adjoint:
    """Return the `adjoint` of a run configuration.

    `planned` is the `checkpoint_schedule` of its plan, if it has one, which decides the kind of
    the schedule. One of 0 macro steps leaves the rest to `raw` (spec/plan.md §7.6). `has_stores` is
    whether the plan says where the derivatives by data are written, which decides it.
    """
    if "output" in raw:
        if not any(entry.startswith("forcing:") for entry in raw["wrt"]):
            raise _refusal(
                "run_config_invalid", "/adjoint/output", "requires a forcing: entry in adjoint.wrt"
            )
        if not has_stores:
            raise UnsupportedError("adjoint output without the stores that a plan names")
    functional = raw["functional"]
    reduction: Literal["mean", "sum"] = "mean" if "mean" in functional else "sum"
    checkpoint = dict(raw.get("checkpoint", {}))
    if checkpoint.get("every") == "macro_step":
        checkpoint["every"] = 1
    if "store" in checkpoint:
        checkpoint["store"] = tuple(checkpoint["store"])
    if planned is not None and (planned["kind"] != "all" or planned["macro_steps"] > 0):
        checkpoint["schedule"] = planned["kind"]
        checkpoint["snapshots"] = planned.get("snapshots")
        checkpoint["every"] = max(1, planned["macro_steps"])
    return Adjoint(
        functional=Functional(
            reduction=reduction,
            variable=functional[reduction],
            over=functional["over"],
            where={
                name: tuple(index) if isinstance(index, list) else index
                for name, index in functional.get("where", {}).items()
            },
            integrate_in=functional.get("integrate_in"),
        ),
        wrt=tuple(raw["wrt"]),
        checkpoint=CheckpointOptions(**checkpoint),
    )


_BITS = {"f16": 16, "bf16": 16, "f32": 32, "f64": 64}


def _precision(raw: Json, root: ScheduleNode, known: Iterable[str]) -> dict[str, PrecisionRoles]:
    """Return every role of every node that takes steps, by id (spec/plan.md §7.5)."""
    unknown = raw.keys() - {"default", *known, *(node.id for node in walk(root))}
    if unknown:
        raise _refusal(
            "name_unresolved", f"/precision/{min(unknown)}", "no operator or node has this name"
        )
    resolved = {}
    for node in walk(root):
        if not isinstance(node, StepOptions | SplitExplicitNode):
            continue
        by_operator: dict[str, str] = {}
        source = dict.fromkeys(raw.get("default", {}), "default")
        for name in node.operators:
            for role, kind in raw.get(name, {}).items():
                if role not in by_operator:
                    source[role] = name
                if by_operator.setdefault(role, kind) != kind:
                    raise _refusal(
                        "precision_conflict",
                        f"/precision/{name}",
                        f"the operators of node {node.id!r} disagree on {role}",
                    )
        roles = {**raw.get("default", {}), **by_operator, **raw.get(node.id, {})}
        source |= dict.fromkeys(raw.get(node.id, {}), node.id)
        state = roles.get("state", "f64")
        rhs = roles.get("rhs", state)
        if (state, rhs) == ("f64", "f32"):
            raise _refusal(
                "precision_rhs_below_state",
                f"/precision/{source['rhs']}",
                f"rhs is below state at {node.id!r}",
            )
        resolved[node.id] = own = PrecisionRoles(
            state=state,
            rhs=rhs,
            jacobian=roles.get("jacobian", rhs),
            factors=roles.get("factors", rhs),
            tables=roles.get("tables", "f64"),
        )
        # These methods lose their order with a matrix that is not exact.
        if (
            isinstance(node, StepOptions)
            and tableau(node.alg).family == "rosenbrock"
            and node.alg != "Rosenbrock23"
        ):
            for role, kind in (("jacobian", own.jacobian), ("factors", own.factors)):
                if _BITS[kind] < _BITS[rhs]:
                    raise _refusal(
                        "precision_low_with_classical_rosenbrock",
                        f"/precision/{source[role]}",
                        f"node {node.id!r} takes {node.alg} with {role} below {rhs}",
                    )
    return resolved


def parse_time(raw: Json) -> tuple[float, float]:
    """Return the run interval that a run configuration's `time` gives, in seconds.

    A timestamp counts from 1970-01-01T00:00:00Z, the origin of a model that gives none
    (spec/run-config.md §1.1).
    """
    start = _time_point(raw["start"], "/time/start")
    if "end" in raw:
        end = _time_point(raw["end"], "/time/end")
    else:
        end = start + _seconds(raw["duration"], {}, "/time/duration")
    if not -math.inf < start < end < math.inf:
        raise _refusal("time_interval_empty", "/time", f"[{start}, {end}] is not an interval")
    return start, end


def _time_point(value: float | str, where: str) -> float:
    if not isinstance(value, str):
        return float(value)
    whole, _, fraction = value.removesuffix("Z").partition(".")
    try:
        instant = datetime.strptime(whole, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=UTC)
    except ValueError:
        raise _refusal("time_invalid_date", where, f"{value!r} names no calendar day") from None
    return instant.timestamp() + float(f"0.{fraction or 0}")


# Whole documents


def parse_run_config(raw: Mapping[str, Any], problem: Problem) -> RunConfig:
    """Return the resolved form of a run configuration for a hand-written problem.

    The document is validated against the run-config schema, and its `esm_integrator` must
    be `SPEC_VERSION`. What the planner would choose from the model's structure is chosen
    by the rules the specification gives for hand-written problems: a `linsolve` by
    spec/run-config.md §4.2, and a `dt_scope` of `global` by spec/toy-problems.md. What
    needs the planner raises `UnsupportedError`: an `"auto"` schedule or `alg`, an `imex`
    partition by locality, `operators`, `output` and `restart`.
    """
    check_version(raw)
    defect = schema_problem(raw, "run-config")
    if defect is not None:
        raise ConfigError(f"run_config_invalid: {defect}")
    if raw["schedule"] == "auto":
        raise UnsupportedError("schedule 'auto', which the planner resolves")
    for key in ("operators", "output", "restart"):
        if key in raw:
            raise UnsupportedError(f"{key} of a hand-written problem")
    parameters = dict(zip(problem.param_names, problem.p.tolist(), strict=True))
    step = raw.get("step", {})
    reader = _Reader(
        parameters=parameters,
        resolution=(
            _seconds(step["resolution"], parameters, "/step/resolution")
            if "resolution" in step
            else None
        ),
        operators=problem.operators,
        algebraic=problem.algebraic,
        partitions={
            name: _partition({"shards": shards})
            for name, shards in raw.get("partition", {}).get("shards", {}).items()
        },
    )
    root = reader.tree(raw["schedule"], "root")
    _check_names(root, problem)
    if "adjoint" in raw:
        for node in walk(root):
            if isinstance(node, SplitExplicitNode):
                raise _refusal(
                    "unsupported_split_explicit",
                    f"schedule node {node.id!r}",
                    "the adjoint of a split_explicit step is not implemented",
                )
    precision = raw.get("precision", {})
    return RunConfig(
        model=raw["model"],
        schedule=root,
        step=_macro_step(step, parameters, root),
        precision=(
            _precision(precision, root, (*problem.operators, *problem.maps)) if precision else {}
        ),
        adjoint=parse_adjoint(raw["adjoint"]) if "adjoint" in raw else None,
        backend=raw.get("backend", "host"),
    )


def _check_names(root: ScheduleNode, problem: Problem) -> None:
    """Refuse the names that a node gives and the problem lacks."""
    states = {variable.name for variable in problem.layout.variables}
    for node in walk(root):
        if isinstance(node, SplitExplicitNode):
            check_operators(node, problem)
        if isinstance(node, CoupledNode):
            check_coupled(node, problem)
        if not isinstance(node, StepOptions | MapNode | SolveNode):
            continue
        where = f"schedule node {node.id!r}"
        parameters = {*node.bind_dt, *(name for use in node.uses_increment for name in use.states)}
        named_states = {name for use in node.uses_increment for name in use.states.values()}
        if isinstance(node, MapNode):
            operators, known = {node.operator}, problem.maps.keys()
        elif isinstance(node, SolveNode):
            operators, known = {node.operator}, problem.algebraic.keys()
            named_states.update(node.unknowns, (state for state, _ in node.last_pass))
        else:
            operators, known = {*node.operators}, problem.operators.keys()
            operators.update(entry.operator for entry in node.frozen)
            if isinstance(node.control.abstol, Mapping):
                named_states.update(node.control.abstol)
            if node.domain.nonnegative != "all":
                named_states.update(node.domain.nonnegative)
            if node.imex is not None and sorted(node.imex.explicit + node.imex.implicit) != sorted(
                node.operators
            ):
                if _LOCALITIES & {*node.imex.explicit, *node.imex.implicit}:
                    raise UnsupportedError(
                        "an imex partition by locality, which the planner resolves", node.id
                    )
                raise _refusal(
                    "imex_partition_invalid", where, "imex needs each operator in exactly one part"
                )
        for code, kind, names in (
            ("operator_undefined", "operator", operators - known),
            ("name_unresolved", "parameter", parameters - set(problem.param_names)),
            ("name_unresolved", "state", named_states - states),
        ):
            if names:
                raise _refusal(code, where, f"the problem has no {kind} {min(names)!r}")


def parse_plan(raw: Mapping[str, Any]) -> RunConfig:
    """Return the settings of a plan (spec/plan.md §7).

    `raw` is a `plan.json` that fits the plan schema. A plan with an adjoint but no output
    streams does not record the functional (spec/plan.md §7.3), so its `adjoint` is `None`.
    """
    partition = raw.get("partition", {})
    by_node = {key: partition.get(key, {}) for key in ("shards", "lanes", "reshard")}
    partitions = {
        node_id: _partition({key: of[node_id] for key, of in by_node.items() if node_id in of})
        for node_id in set().union(*by_node.values())
    }
    step = raw["step"]
    reader = _Reader(
        resolution=step.get("resolution"),
        algebraic=[
            name for name, entry in raw["operators"].items() if entry["kind"] == "algebraic"
        ],
        partitions=partitions,
    )
    root = reader.tree(raw["schedule"], "root")
    output, restart, stores = (raw.get(key) for key in ("output", "restart", "gradient_output"))
    return RunConfig(
        model=raw["inputs"]["model"]["path"],
        schedule=root,
        step=_macro_step(step, {}, root),
        precision={
            node_id: PrecisionRoles(**roles) for node_id, roles in raw.get("precision", {}).items()
        },
        adjoint=(
            parse_adjoint(
                output["adjoint"], raw.get("checkpoint_schedule"), has_stores=stores is not None
            )
            if output and "adjoint" in output
            else None
        ),
        gradient_output=(
            GradientOutput(
                path=stores["path"],
                time_units=stores["time_units"],
                stores={
                    each["path"]: tuple(each["parameters"]) for each in stores["stores"].values()
                },
            )
            if stores
            else None
        ),
        output=_output(output) if output else None,
        restart=(
            Restart(
                path=restart["path"],
                times=tuple(restart["times"]),
                start_from=restart.get("from"),
                plan_sha256=plan_identity(raw),
            )
            if restart
            else None
        ),
        backend=raw.get("backend", "host"),
    )


def plan_identity(raw: Mapping[str, Any]) -> str:
    """Return the hash of a plan that its restart files carry (spec/tape.md §6).

    It leaves out what may differ between the jobs of one run: `restart.from`, and the hash of
    the run configuration's file, which changes with it.
    """
    plan = copy.deepcopy(dict(raw))
    plan.get("restart", {}).pop("from", None)
    plan["inputs"]["run_config"].pop("sha256", None)
    compact = json.dumps(plan, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(compact.encode()).hexdigest()


def _output(raw: Json) -> Output:
    return Output(
        times=tuple(raw["times"]),
        stream_only=raw["stream_only"],
        time_units=raw["time_units"],
        sinks=tuple(
            OutputSink(
                path=sink["path"],
                group=sink["group"],
                times=tuple(sink["times"]),
                axes={
                    name: OutputAxis(
                        node=axis["node"],
                        length=axis["length"],
                        values=tuple(axis["values"]) if "values" in axis else None,
                        attrs=axis.get("attrs", {}),
                    )
                    for name, axis in sink["axes"].items()
                },
                variables={
                    name: OutputVariable(
                        node=variable["node"],
                        axes=tuple(variable["axes"]),
                        units=variable.get("units"),
                    )
                    for name, variable in sink["variables"].items()
                },
            )
            for sink in raw["sinks"]
        ),
    )


# What this runtime can run


def _low_precision(node: SplitExplicitNode, config: RunConfig) -> bool:
    return any(
        config.precision.get(name, PrecisionRoles()) != PrecisionRoles()
        for name in ("default", node.id, *node.operators)
    )


type _Item = Any
"""A node of the schedule, or the whole `RunConfig`."""


def _applies(test: Callable[[SolveNode], bool]) -> Callable[[_Item, RunConfig], bool]:
    return lambda node, _: test(node)


_NOT_SUPPORTED: tuple[
    tuple[type | tuple[type, ...], str, Callable[[_Item, RunConfig], bool]], ...
] = (
    # What it is about, its name in an error (`{0}` is the node), and whether it is there.
    (CoupledNode, FROZEN_OF_COUPLED, lambda node, _: bool(node.frozen)),
    (
        CoupledNode,
        UNKNOWNS_WITHOUT_MACRO_STEP,
        lambda node, config: takes_the_macro_steps(node, config.step),
    ),
    (CoupledNode, GMRES_OF_COUPLED, lambda node, _: solved_by_gmres(node)),
    (
        SubcycleNode,
        "a subcycle with tolerance.locate",
        lambda node, _: node.tolerance is not None and bool(node.tolerance.locate),
    ),
    (
        SubcycleNode,
        "a subcycle with tolerance.reuse_jacobian 'trial'",
        lambda node, _: node.tolerance is not None and node.tolerance.reuse_jacobian == "trial",
    ),
    (
        SubcycleNode,
        "an abstol that names a model value",
        lambda node, _: node.tolerance is not None and names_a_value(node.tolerance.abstol),
    ),
    (SubcycleNode, "a subcycle with group", lambda node, _: bool(node.group)),
    (EveryNode, "an every node with hold 'tendency'", lambda node, _: node.hold != "none"),
    *((SolveNode, construct, _applies(test)) for construct, test in UNSUPPORTED_OPTIONS),
    *(
        (
            CoupledNode,
            f"initialize: {construct}".replace("{0.method.", "{0.initialize."),
            lambda node, _, test=test: (solve := node.initialization) is not None and test(solve),
        )
        for construct, test in UNSUPPORTED_OPTIONS
        # `check_coupled` refuses this one, which the specification does not allow there.
        if test is not keeps_jacobian_through_subcycle
    ),
    (
        StepOptions,
        "jacobian {0.jacobian!r}",
        lambda leaf, _: leaf.linsolve is not None and leaf.jacobian != "symbolic",
    ),
    *(
        (
            StepOptions,
            construct.replace("{0.", "{0.linsolve."),
            lambda leaf, _, applies=applies: leaf.linsolve is not None and applies(leaf.linsolve),
        )
        for construct, applies in UNSUPPORTED_SOLVERS
    ),
    (
        StepOptions,
        "dt_scope {0.control.dt_scope!r} of a leaf that chooses its own steps",
        lambda leaf, _: leaf.is_adaptive and leaf.control.dt_scope != "global",
    ),
    (
        StepOptions,
        "an abstol that names a model value",
        lambda leaf, _: names_a_value(leaf.control.abstol),
    ),
    (
        StepOptions,
        "domain.check_stages of a method that is not a Rosenbrock method",
        lambda leaf, _: (
            bool(leaf.domain.nonnegative)
            and leaf.domain.check_stages
            and tableau(leaf.alg).family != "rosenbrock"
        ),
    ),
    (SplitExplicitNode, "a precision other than f64", _low_precision),
    *(
        (
            StepOptions,
            construct,
            lambda leaf, config, applies=applies: applies(leaf, config.precision),
        )
        for construct, applies in UNSUPPORTED_PRECISIONS
    ),
    *(
        (
            RunConfig,
            construct,
            lambda config, _, present=present: integrates(config) and present(config),
        )
        for construct, present in UNSUPPORTED_INTEGRALS
    ),
    (
        RunConfig,
        "restart files of a run without step.dt or step.limits",
        lambda config, _: config.restart is not None and not (config.step.dt or config.step.limits),
    ),
)
"""Every construct that parses and that the runtime does not implement, in the order in
which it is looked for. Implementing one means deleting its line. The increment of an array
is the one construct not here, because it needs the shapes of the states."""


def require_supported(config: RunConfig, layout: StateLayout | None = None) -> None:
    """Raise `UnsupportedError` for the first construct this runtime cannot run.

    Nodes are checked in tree order, then the macro step, then the other settings. One
    table in this module says what is not supported. With the `layout` of the problem's
    states, the increments of `uses_increment` are checked too: only those of scalar
    states are supported.
    """
    for item in (*walk(config.schedule), config):
        node_id = getattr(item, "id", None)
        for kind, construct, present in _NOT_SUPPORTED:
            if isinstance(item, kind) and present(item, config):
                raise UnsupportedError(construct.format(item), node_id)
        if layout is not None:
            for binding in getattr(item, "uses_increment", ()):
                if any(layout.positions(state).size != 1 for state in binding.states.values()):
                    raise UnsupportedError("uses_increment of a state that is an array", node_id)


def build_run(
    problem: Problem,
    run_config: Mapping[str, Any],
    tspan: tuple[float, float] | None = None,
    *,
    saveat: Sequence[float] | None = None,
    options: RunOptions | None = None,
) -> RunSpec:
    """Return a run of a hand-written problem, ready for `run`.

    Parameters
    ----------
    problem:
        What `toy_problem` returns, or a `Problem` made by the caller.
    run_config:
        A run configuration as parsed from JSON.
    tspan:
        The run interval in seconds. By default the run configuration's `time`, else the
        problem's interval.
    saveat:
        The times at which to report the state. Times outside (t0, t_f] are dropped, and
        the rest are sorted and made unique. By default the end of the interval alone.
    options:
        Options of this runtime.

    Raises
    ------
    ConfigError
        The run configuration is malformed, or JAX's 64-bit mode is off.
    UnsupportedError
        The run configuration asks for something this runtime does not implement.
    """
    require_64_bit()
    config = parse_run_config(run_config, problem)
    require_supported(config, problem.layout)
    if tspan is None:
        tspan = parse_time(run_config["time"]) if "time" in run_config else problem.tspan
    t0, tf = (float(t) for t in tspan)
    times = np.unique(np.asarray([tf] if saveat is None else saveat, dtype=np.float64))
    return RunSpec(
        problem=problem,
        config=config,
        tspan=(t0, tf),
        output_times=times[(times > t0) & (times <= tf)],
        options=options or RunOptions(),
    )
