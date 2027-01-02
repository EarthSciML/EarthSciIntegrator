"""The run configuration, resolved: one frozen dataclass per construct.

This module holds the data that `parse_schedule` produces and that the runtime reads. It
has every schedule node of spec/run-config.md §4, supported or not, and no behaviour
beyond walking the tree. The values are resolved, as in a plan (spec/plan.md §7):

- Every node has its id.
- Durations are seconds. No duration is a string or the name of a parameter.
- A choice left out or given as `"auto"` has been made.
- Operator lists are tuples of names, in the order written, which is the order in which
  their contributions are added.

A mapping is keyed by the qualified name of a variable or parameter unless its
description says otherwise, and must not be modified.
"""

import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

type StepSize = Literal["leaf", "node", "macro"]
"""What `bind_dt` binds a parameter to (spec/run-config.md §4.4)."""

type Bindings = Mapping[str, StepSize]
"""The parameters of a `bind_dt`, each with the step size it takes."""

type Tolerances = float | str | Mapping[str, float | str]
"""One absolute tolerance, or one per state. A string names a model value
(spec/run-config.md §4.2)."""


def names_a_value(abstol: Tolerances) -> bool:
    """Return whether an absolute tolerance names a model value."""
    values = abstol.values() if isinstance(abstol, Mapping) else (abstol,)
    return any(isinstance(value, str) for value in values)


# Step limits (spec/run-config.md §3.4)


@dataclass(frozen=True)
class ObservedLimit:
    """The value of an observed of the model is the largest admissible step."""

    observed: str

    @property
    def source(self) -> str:
        """The name that a tape has for it, as for the other kinds of limits."""
        return self.observed


@dataclass(frozen=True)
class MaximumLimit:
    """A constant largest step, written `{"max": ...}`."""

    seconds: float

    @property
    def source(self) -> str:
        return "max"


@dataclass(frozen=True)
class ExpressionLimit:
    """An expression over the model's names gives the largest admissible step."""

    name: str
    expression: Any
    """The esm expression, as parsed from JSON."""

    @property
    def source(self) -> str:
        return self.name


type StepLimit = ObservedLimit | MaximumLimit | ExpressionLimit


# Linear and nonlinear solves


@dataclass(frozen=True, kw_only=True)
class LinsolveSpec:
    """A linear solver with its options. An option its kind does not have is `None`."""

    kind: Literal[
        "dense_lu",
        "block_lu",
        "sparse_block_lu",
        "static_block_lu",
        "banded",
        "block_tridiagonal",
        "gmres",
        "bicgstab",
        "matrix_free",
    ]
    pivot: bool | None = None
    refine: int | None = None
    restart: int | None = None
    rtol: float | None = None
    maxiter: int | None = None
    precond: str | None = None
    fallback: str | None = None
    automatic: bool = False
    """Whether nobody named the solver. The runtime may then use one that finds the same
    solution from the entries that may be nonzero (spec/operator-interface.md §8.3)."""


@dataclass(frozen=True, kw_only=True)
class Newton:
    """Newton's method (spec/methods.md §15.3)."""

    inexact: bool = False
    chord: bool | Literal["subcycle"] = False
    """Whether a solve keeps its Jacobian from one iteration to the next, or `"subcycle"` for
    one that the solves of an invocation of the subcycle around the node keep."""
    shift: float | None = None


@dataclass(frozen=True)
class Picard:
    """Fixed-point iteration (spec/methods.md §15.5)."""

    freeze: tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class PseudoTransient:
    """Pseudo-transient continuation, written `ptc` (spec/methods.md §15.4)."""

    dt0: float = 1e-3
    growth: float | Literal["uncapped"] = 2.0
    dt_min: float | None = None
    step_limit: float | None = None


@dataclass(frozen=True, kw_only=True)
class Relax:
    """Explicit relaxation of each element (spec/methods.md §15.9)."""

    capacity: Mapping[str, str]
    measure: Mapping[str, str] = field(default_factory=dict)
    snap: Mapping[str, str] = field(default_factory=dict)
    stop: Mapping[str, str] = field(default_factory=dict)
    last_pass: Mapping[str, str] = field(default_factory=dict)
    group: tuple[str, ...] = ()
    group_dims: Mapping[str, tuple[int, ...]] = field(default_factory=dict)
    """Per unknown, the positions in its shape of the `group` index sets, from 1."""


@dataclass(frozen=True, kw_only=True)
class Converged:
    """When a solve has converged: a residual bound, or a relative change with `tol`."""

    residual: float | None = None
    rel_change: str | None = None
    tol: float | None = None
    l1_by: str | None = None
    """The index set of the norm `{"l1_by": ...}`, or `None` for the 2-norm."""
    l1_stride: int | None = None
    l1_count: int | None = None


@dataclass(frozen=True)
class Underrelax:
    """Retry with every update scaled by `factor`."""

    factor: float


@dataclass(frozen=True)
class UnderrelaxFrozen:
    """Retry with the updates of frozen observeds scaled, each by its own factor."""

    factors: Mapping[str, float]


@dataclass(frozen=True)
class ScaleParameter:
    """Retry with a parameter multiplied by `by`, up to `max` times."""

    name: str
    by: float
    max: int = 1


@dataclass(frozen=True)
class RevertWarmStart:
    """Retry from the model's initial values of the unknowns."""


@dataclass(frozen=True, kw_only=True)
class AlternateMethod:
    """Retry with another method."""

    iteration: Newton | PseudoTransient
    linesearch: Literal["none", "backtracking"] = "none"
    maxiter: int = 100


_ACTION_NAMES = {
    Underrelax: "underrelax",
    UnderrelaxFrozen: "underrelax_frozen",
    ScaleParameter: "scale_param",
    RevertWarmStart: "revert_warm_start",
    AlternateMethod: "method",
}

type RecoverAction = (
    Underrelax | UnderrelaxFrozen | ScaleParameter | RevertWarmStart | AlternateMethod
)


@dataclass(frozen=True, kw_only=True)
class NonlinearMethod:
    """The method of a `solve` node or of a `coupled` node's initialization."""

    iteration: Newton | Picard | PseudoTransient | Relax
    converged: Converged = Converged(residual=1e-10)
    linsolve: LinsolveSpec | None = None
    linesearch: Literal["none", "backtracking", "strong_wolfe"] = "none"
    anderson: int = 0
    maxiter: int = 100
    on_maxiter: Literal["fail", "accept"] = "fail"
    scale: Mapping[str, float | str] = field(default_factory=dict)
    """Per unknown, a number or the name of a parameter or observed."""
    step_scope: Literal["global", "block"] = "global"
    recover: tuple[RecoverAction, ...] = ()


# Options of the nodes that take steps


@dataclass(frozen=True, kw_only=True)
class Control:
    """Step-size control (spec/run-config.md §4.2, spec/methods.md §8)."""

    reltol: float = 1e-3
    abstol: Tolerances = 1e-6
    dt0: float | None = None
    dtmin: float = 0.0
    dtmax: float | None = None
    """`None`: the length of the leaf's current interval."""
    controller: Literal["PI", "I", "PID", "KPP"] = "PI"
    dt_scope: Literal["global", "shard", "cell"] = "global"
    maxiters: int | None = None
    """`None`: 1,000,000 step attempts for an adaptive leaf, no limit at a fixed step."""
    error_outputs: bool = False
    uncontrolled: tuple[str, ...] = ()
    """The states left out of the error norm."""


@dataclass(frozen=True, kw_only=True)
class Domain:
    """The states that must stay nonnegative (spec/methods.md §11)."""

    nonnegative: Literal["all"] | tuple[str, ...] = ()
    on_violation: Literal["reject", "clip"] = "reject"
    check_stages: bool = False

    @property
    def clips(self) -> bool:
        """Whether a negative state is set to zero."""
        return bool(self.nonnegative) and self.on_violation == "clip"


@dataclass(frozen=True)
class ImexPartition:
    """The operators of each part of an implicit-explicit step."""

    explicit: tuple[str, ...]
    implicit: tuple[str, ...]


@dataclass(frozen=True)
class FrozenOperator:
    """An operator evaluated once per step and added to every stage.

    With a `period`, it is evaluated again only on the steps in which it fires, and its
    tendency is held in between (spec/run-config.md §4.6).
    """

    operator: str
    period: float | None = None
    phase: float = 0.0


@dataclass(frozen=True)
class IncrementBinding:
    """Parameters that hold what an earlier child changed (spec/run-config.md §4.12)."""

    source: str
    """The id of the child whose increment is read, written `from`."""
    states: Mapping[str, str]
    """The state each parameter takes its increment from."""


@dataclass(frozen=True, kw_only=True)
class LeafPartition:
    """How a leaf's cells are divided (spec/partitioning.md §10)."""

    shards: int | None = None
    shard_size: int | None = None
    lanes: int | None = None
    reshard_every: int | None = None
    """`None`: the shards keep their cells."""


# Schedule nodes (spec/run-config.md §4)


@dataclass(frozen=True, kw_only=True)
class StepOptions:
    """What a `leaf` and a `coupled` node have in common."""

    id: str
    operators: tuple[str, ...]
    alg: str
    dt: float | Literal["step", "accumulated"] | None = None
    """`None`: the node chooses its steps from an error estimate."""
    control: Control = Control()
    theta: float | None = None
    implicit_solve: Literal["converged", "linearized"] = "converged"
    jacobian: Literal["symbolic", "ad", "fd"] = "symbolic"
    linsolve: LinsolveSpec | None = None
    """`None` for a method that forms no Jacobian."""
    imex: ImexPartition | None = None
    domain: Domain = Domain()
    frozen: tuple[FrozenOperator, ...] = ()
    freeze: tuple[str, ...] = ()
    bind_dt: Bindings = field(default_factory=dict)
    uses_increment: tuple[IncrementBinding, ...] = ()

    @property
    def is_adaptive(self) -> bool:
        """Whether the node chooses its step sizes from an error estimate."""
        return self.dt is None

    @property
    def locates_surfaces(self) -> bool:
        """Whether it steps to the switching surfaces of its operators rather than across them
        (spec/methods.md §16.3)."""
        return self.is_adaptive and self.control.dt_scope == "global"

    @property
    def takes_one_step(self) -> bool:
        """Whether every invocation of the node is one step (§4.2)."""
        return self.dt in ("step", "accumulated")

    @property
    def evaluated(self) -> tuple[str, ...]:
        """Every operator it evaluates: those it advances and then its frozen ones."""
        return (*self.operators, *(entry.operator for entry in self.frozen))


@dataclass(frozen=True, kw_only=True)
class LeafNode(StepOptions):
    """Advances the sum of its operators with one method (§4.2)."""

    partition: LeafPartition = LeafPartition()


@dataclass(frozen=True, kw_only=True)
class CoupledNode(StepOptions):
    """Advances states and algebraic unknowns together (§4.3)."""

    initialize: NonlinearMethod | None = None
    """`None` when the node has no algebraic operator."""
    algebraic: tuple[str, ...] = ()
    """Those of its operators that are algebraic, in the node's order."""

    @property
    def locates_surfaces(self) -> bool:
        return self.initialize is None and super().locates_surfaces

    @property
    def initialization(self) -> "SolveNode | None":
        """The solve that makes the unknowns consistent at the start of an invocation, if the
        node has unknowns."""
        if not self.algebraic:
            return None
        assert self.initialize is not None
        return SolveNode(
            id=self.id,
            operator=self.algebraic[0],
            solved_with=self.algebraic[1:],
            unknowns=(),
            method=self.initialize,
            uses_increment=self.uses_increment,
        )


@dataclass(frozen=True, kw_only=True)
class SequenceNode:
    """Runs its children in order, each over the whole interval (§4.7)."""

    id: str
    children: tuple["ScheduleNode", ...]


@dataclass(frozen=True, kw_only=True)
class StrangNode:
    """Runs its children symmetrically: all but the last over each half (§4.7)."""

    id: str
    children: tuple["ScheduleNode", ...]


@dataclass(frozen=True, kw_only=True)
class SubcycleTolerance:
    """Substeps chosen by step doubling (spec/methods.md §18.3)."""

    reltol: float = 1e-3
    abstol: Tolerances = 1e-6
    hold: tuple[str, ...] = ()
    locate: tuple[str, ...] = ()
    switching: tuple[str, ...] = ()
    """The located regime of each switching function, in the switching document's order."""
    reuse_jacobian: bool | Literal["trial"] = False
    """`True` allows a step to use the Jacobian of another from the same state and time, which
    this runtime forms again. `"trial"` asks for that of the trial's start in all its steps."""
    first_step: float | None = None
    """The first pair's size in seconds; `None` estimates it."""
    error_outputs: bool = False
    uncontrolled: tuple[str, ...] = ()

    @property
    def switching_entries(self) -> tuple[str, ...]:
        """A name for each entry of the switching document (spec/plan.md §6.10): the located
        regimes, then the switching functions."""
        functions = range(1, len(self.switching) + 1)
        return (*self.locate, *(f"switching_{number}" for number in functions))


@dataclass(frozen=True, kw_only=True)
class SubcycleNode:
    """Runs its child over several substeps of its interval (§4.8).

    `n` gives equal substeps. Otherwise `limits`, `tolerance` or both choose them.
    """

    id: str
    child: "ScheduleNode"
    n: int | None = None
    limits: tuple[StepLimit, ...] = ()
    resolution: float | None = None
    """The floor of a substep under `limits`, with the macro step's used where the node
    gives none. `None`: no floor."""
    after: str | None = None
    group: tuple[str, ...] = ()
    group_dims: Mapping[str, tuple[int, ...]] = field(default_factory=dict)
    """Per variable the child writes, the positions in its shape of the `group` index
    sets, from 1."""
    tolerance: SubcycleTolerance | None = None


@dataclass(frozen=True, kw_only=True)
class EveryNode:
    """Runs its child only in the intervals in which it fires (§4.9)."""

    id: str
    child: "ScheduleNode"
    period: float
    phase: float = 0.0
    hold: Literal["none", "tendency"] = "none"


@dataclass(frozen=True, kw_only=True)
class MapNode:
    """Applies a map operator at the start of its interval (§4.10)."""

    id: str
    operator: str
    bind_dt: Bindings = field(default_factory=dict)
    uses_increment: tuple[IncrementBinding, ...] = ()


@dataclass(frozen=True, kw_only=True)
class SolveNode:
    """Solves an algebraic operator for its unknowns (§4.10)."""

    id: str
    operator: str
    unknowns: tuple[str, ...]
    """Empty for all that the operators solve for."""
    method: NonlinearMethod
    warm_start: Literal["previous", "initial"] = "previous"
    uses_increment: tuple[IncrementBinding, ...] = ()
    solved_with: tuple[str, ...] = ()
    """Further algebraic operators of the same system, in a `coupled` node's initialization."""

    @property
    def operators(self) -> tuple[str, ...]:
        return (self.operator, *self.solved_with)

    @property
    def bind_dt(self) -> Bindings:
        """Such a node has no steps whose size a parameter could hold."""
        return {}

    @property
    def last_pass(self) -> tuple[tuple[str, str], ...]:
        """The states that a `relax` method sets, and the observed each takes, by name."""
        iteration = self.method.iteration
        return tuple(sorted(iteration.last_pass.items())) if isinstance(iteration, Relax) else ()

    @property
    def recovery_actions(self) -> tuple[str, ...]:
        """The name of the action before each further attempt, in order (spec/tape.md §5)."""
        names: list[str] = []
        for action in self.method.recover:
            repeats = action.max if isinstance(action, ScaleParameter) else 1
            names += [_ACTION_NAMES[type(action)]] * repeats
        return tuple(names)


@dataclass(frozen=True, kw_only=True)
class ForwardBackward:
    """How a `split_explicit` node's fast operators take their substeps."""

    vertical: Literal["implicit", "explicit"] = "implicit"
    epssm: float = 0.1
    implicit_solve: Literal["converged", "linearized"] = "converged"
    jacobian: Literal["substep", "stage"] = "substep"


@dataclass(frozen=True)
class ImplicitAfter:
    """An operator applied implicitly right after a fast operator's substep."""

    operator: str
    after: str
    reform: tuple[str, ...] = ()


@dataclass(frozen=True, kw_only=True)
class SplitExplicitNode:
    """Takes one three-stage step with acoustic substeps inside each stage (§4.11)."""

    id: str
    slow: tuple[str, ...]
    fast: tuple[str, ...]
    substeps: int
    alg: Literal["WRF_RK3"] = "WRF_RK3"
    fast_alg: ForwardBackward = ForwardBackward()
    frozen: tuple[FrozenOperator, ...] = ()
    frozen_first: tuple[str, ...] = ()
    scalar: tuple[str, ...] = ()
    scalar_last: tuple[str, ...] = ()
    finish_last: tuple[str, ...] = ()
    stage_map: tuple[str, ...] = ()
    implicit_after: tuple[ImplicitAfter, ...] = ()
    hold: tuple[str, ...] = ()
    hold_first: tuple[str, ...] = ()
    lag: tuple[str, ...] = ()
    carry: tuple[str, ...] = ()
    average: tuple[str, ...] = ()
    step_start: tuple[str, ...] = ()
    bind_dt: Bindings = field(default_factory=dict)
    scalar_bind_dt: Mapping[str, Bindings] = field(default_factory=dict)
    """This and the next three are keyed by operator name."""
    finish_bind_dt: Mapping[str, Bindings] = field(default_factory=dict)
    stage_map_bind_dt: Mapping[str, Bindings] = field(default_factory=dict)
    implicit_after_bind_dt: Mapping[str, Bindings] = field(default_factory=dict)

    @property
    def roles(self) -> dict[str, tuple[str, ...]]:
        """The term operators of each of the node's lists, by the list's name."""
        return {
            "slow": self.slow,
            "fast": self.fast,
            "frozen": tuple(entry.operator for entry in self.frozen),
            "frozen_first": self.frozen_first,
            "scalar": self.scalar,
            "scalar_last": self.scalar_last,
            "finish_last": self.finish_last,
            "implicit_after": tuple(entry.operator for entry in self.implicit_after),
        }

    @property
    def operators(self) -> tuple[str, ...]:
        """All its term operators, each once."""
        return tuple(dict.fromkeys(name for names in self.roles.values() for name in names))


type ScheduleNode = (
    LeafNode
    | CoupledNode
    | SequenceNode
    | StrangNode
    | SubcycleNode
    | EveryNode
    | MapNode
    | SolveNode
    | SplitExplicitNode
)


def children(node: ScheduleNode) -> tuple[ScheduleNode, ...]:
    """Return a node's children in written order."""
    match node:
        case SequenceNode() | StrangNode():
            return node.children
        case SubcycleNode() | EveryNode():
            return (node.child,)
        case _:
            return ()


def matches(pattern: str, name: str) -> bool:
    """Return whether a name fits a pattern of `adjoint.wrt`, in which a `*` stands for any
    characters."""
    return re.fullmatch(".*".join(map(re.escape, pattern.split("*"))), name, re.S) is not None


def walk(node: ScheduleNode, *, into_groups: bool = True) -> Iterator[ScheduleNode]:
    """Yield a node and everything below it, a node before its children.

    Without `into_groups` nothing below a `subcycle` node with `group` is yielded.
    """
    yield node
    if isinstance(node, SubcycleNode) and node.group and not into_groups:
        return
    for child in children(node):
        yield from walk(child, into_groups=into_groups)


# The rest of the run configuration


@dataclass(frozen=True, kw_only=True)
class MacroStep:
    """The macro step (spec/run-config.md §5).

    With neither `dt` nor `limits`, the accepted steps of the root leaf are the macro
    steps.
    """

    dt: float | None = None
    limits: tuple[StepLimit, ...] = ()
    hit: tuple[Literal["forcing_refresh", "output", "restart", "events"], ...] = ()
    hit_multiples: float | None = None
    resolution: float | None = None
    after: str | None = None


@dataclass(frozen=True, kw_only=True)
class PrecisionRoles:
    """The element type of each role (spec/run-config.md §7.1)."""

    state: Literal["f32", "f64"] = "f64"
    rhs: Literal["f32", "f64"] = "f64"
    jacobian: Literal["f16", "bf16", "f32", "f64"] = "f64"
    factors: Literal["f16", "bf16", "f32", "f64"] = "f64"
    tables: Literal["f16", "bf16", "f32", "f64"] = "f64"


@dataclass(frozen=True, kw_only=True)
class Functional:
    """The scalar an adjoint run differentiates (spec/run-config.md §7.2)."""

    reduction: Literal["mean", "sum"]
    variable: str
    over: Literal["time", "final", "saveat"]
    where: Mapping[str, int | tuple[int, int]] = field(default_factory=dict)
    """Per index set, one index or an inclusive range, from 1."""
    integrate_in: str | None = None


@dataclass(frozen=True, kw_only=True)
class CheckpointOptions:
    """Where and how often an adjoint run stores checkpoints."""

    every: int = 1
    """Macro steps between checkpoints."""
    store: tuple[Literal["memory", "disk"], ...] = ("memory",)
    schedule: Literal["all", "revolve", "multilevel"] = "all"
    snapshots: int | None = None


@dataclass(frozen=True, kw_only=True)
class Adjoint:
    """What an adjoint run differentiates, and with respect to what."""

    functional: Functional
    wrt: tuple[str, ...]
    checkpoint: CheckpointOptions = CheckpointOptions()


@dataclass(frozen=True, kw_only=True)
class GradientOutput:
    """Where the derivatives by data go, as a plan resolves it (spec/plan.md §7.6)."""

    path: str
    time_units: str
    stores: Mapping[str, tuple[str, ...]]
    """The data-fed parameters of each Zarr store, by its path in `path`."""


@dataclass(frozen=True, kw_only=True)
class OutputAxis:
    """One dimension of an output stream."""

    node: str
    length: int
    values: tuple[float, ...] | None = None
    attrs: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True)
class OutputVariable:
    """One variable of an output stream."""

    node: str
    axes: tuple[str, ...]
    units: str | None = None


@dataclass(frozen=True, kw_only=True)
class OutputSink:
    """One output stream, as a plan resolves it (spec/plan.md §7.3)."""

    path: str
    group: str
    times: tuple[float, ...]
    axes: Mapping[str, OutputAxis]
    """Keyed by the axis's name in the store."""
    variables: Mapping[str, OutputVariable]
    """Keyed by the variable's qualified name."""


@dataclass(frozen=True, kw_only=True)
class Output:
    """The output times and streams of a plan."""

    times: tuple[float, ...]
    stream_only: bool
    time_units: str
    sinks: tuple[OutputSink, ...]


@dataclass(frozen=True, kw_only=True)
class Restart:
    """The restart files a run writes and starts from (spec/run-config.md §7.3)."""

    path: str
    times: tuple[float, ...] = ()
    start_from: str | None = None
    """The file to resume, or `"latest"`. Written `from`."""
    plan_sha256: str | None = None
    """The identity of the plan, which its restart files carry (spec/tape.md §6)."""


@dataclass(frozen=True, kw_only=True)
class RunConfig:
    """What the runtime needs of a run configuration or of a plan's resolved settings.

    The keys that only the planner reads (`operators`, `axes`, `inline`,
    `sampling_scale`, `passes`) are not here.
    """

    model: str
    schedule: ScheduleNode
    step: MacroStep = MacroStep()
    precision: Mapping[str, PrecisionRoles] = field(default_factory=dict)
    """Keyed by operator name, node id or `"default"`."""
    adjoint: Adjoint | None = None
    gradient_output: GradientOutput | None = None
    output: Output | None = None
    restart: Restart | None = None
    backend: Literal["host", "xla_step"] = "host"
    """Accepted and otherwise ignored: this runtime has one stepper."""
