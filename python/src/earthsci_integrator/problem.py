"""What is integrated, and the options of a run."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, get_args

import jax
import numpy as np

from .errors import ConfigError
from .forcing import DataBuffer, Epochs
from .operators.interface import (
    AlgebraicEquations,
    DataWindow,
    HandedObserveds,
    InitialState,
    KeptObserveds,
    MapOperator,
    Operator,
    StepLimitValue,
    SwitchingValues,
)
from .output_checks import check_output, check_restart
from .schedule import RunConfig

if TYPE_CHECKING:
    from .operators.groups import AtCell, GroupFrame


@dataclass(frozen=True)
class StateVariable:
    """One state of the model: a scalar, or an array stored column-major."""

    name: str
    offset: int
    """The canonical position of its first element."""
    shape: tuple[int, ...] = ()
    index_sets: tuple[str, ...] = ()
    """The name of each dimension, or nothing when the problem does not name them."""

    @property
    def size(self) -> int:
        return int(np.prod(self.shape, dtype=np.int64))


@dataclass(frozen=True)
class StateLayout:
    """The canonical order of the model state: its variables one after another."""

    variables: tuple[StateVariable, ...]

    def __post_init__(self) -> None:
        offset = 0
        for variable in self.variables:
            if variable.offset != offset:
                raise ConfigError(
                    f"state {variable.name!r} starts at {variable.offset}, not at {offset}"
                )
            offset += variable.size

    @classmethod
    def of(cls, shapes: Mapping[str, tuple[int, ...]]) -> "StateLayout":
        """Return the layout of states with these shapes, in the mapping's order."""
        variables = []
        offset = 0
        for name, shape in shapes.items():
            variables.append(StateVariable(name, offset, tuple(shape)))
            offset += variables[-1].size
        return cls(tuple(variables))

    @property
    def size(self) -> int:
        """The number of degrees of freedom."""
        return sum(variable.size for variable in self.variables)

    def positions(self, name: str) -> np.ndarray:
        """Return the canonical positions of one state's elements."""
        for variable in self.variables:
            if variable.name == name:
                return np.arange(variable.offset, variable.offset + variable.size)
        raise ConfigError(f"the problem has no state {name!r}")


@dataclass(frozen=True, kw_only=True, eq=False)
class Problem:
    """A model: its operators, its layout, and its default state and parameters."""

    name: str
    layout: StateLayout
    u0: np.ndarray
    param_names: tuple[str, ...]
    p: np.ndarray
    tspan: tuple[float, float]
    operators: Mapping[str, Operator]
    """The term operators, and the residuals of the algebraic ones."""
    algebraic: Mapping[str, AlgebraicEquations] = field(default_factory=dict)
    """What a `solve` node needs besides, for each algebraic operator."""
    maps: Mapping[str, MapOperator] = field(default_factory=dict)
    limits: Mapping[str, StepLimitValue] = field(default_factory=dict)
    """The step limits that `limits` entries name, by observed or by the entry's own name."""
    switching: Mapping[str, SwitchingValues] = field(default_factory=dict)
    """What each `subcycle` node with `tolerance.locate` compares, by its id."""
    invariants: tuple[np.ndarray, ...] | Callable[[np.ndarray], np.ndarray] = ()
    """Weight vectors or a function evaluating conserved quantities along the last axis."""
    documents: tuple[str, ...] = ()
    """The name of each document, indexed by the number a `DocumentFault` carries."""
    explain_check: Callable[[int, int, np.ndarray], str] | None = None
    """From the document, check and details of a `DocumentFault` to its message."""
    fixed_parameters: Mapping[str, float] = field(default_factory=dict)
    """The parameters whose values the operators hold as constants. A run cannot change them."""
    fields: Mapping[str, tuple[int, tuple[int, ...]]] = field(default_factory=dict)
    """The array parameters whose elements are among the parameters, one after another and
    column-major: for each, the position of its first element and its shape."""
    initial_parameters: frozenset[str] = frozenset()
    """The parameters, fields and data that the equations of the initial state `u0` read."""
    initial_state: InitialState | None = None
    """Those equations, where a gradient goes through them."""
    forcing: tuple[DataBuffer, ...] = ()
    """What the operators read of each data-fed parameter, in the order of their buffers."""
    windows: tuple[DataWindow, ...] = ()
    """What the operators have derivatives by of the data-fed parameters."""
    kept: KeptObserveds | None = None
    """What the operators read of the observeds that depend on the parameters alone."""
    handed: tuple[HandedObserveds, ...] = ()
    """What `sequence` nodes evaluate for the maps of several of their children."""
    surfaces: int = 0
    """The switching surfaces of all the operators, two that share one counting it once."""
    explain_surface: Callable[[int], str] | None = None
    """From the number of a surface, counted from 0, to what is compared there."""
    groups: Mapping[str, "Problem"] = field(default_factory=dict)
    """For each `subcycle` node with `group`, by its id, what one of its groups integrates."""
    frame: "GroupFrame | None" = None
    """For one of those, where its states are in the state of the whole model."""
    own_surfaces: "AtCell | None" = None
    """For one of those, which of the surfaces of the whole model it has."""
    compared: tuple[np.ndarray, ...] = ()
    """For one of those whose node locates regime switches, bool[groups, elements] for each of
    `SubcycleTolerance.switching_entries`: which of the elements each group compares."""

    def invariant_values(self, u: np.ndarray) -> np.ndarray:
        """Evaluate the invariants of one state or a batch of states."""
        if callable(self.invariants):
            return self.invariants(u)
        return u @ np.asarray(self.invariants).reshape(len(self.invariants), self.layout.size).T

    def __post_init__(self) -> None:
        if self.u0.shape != (self.layout.size,):
            raise ConfigError(
                f"problem {self.name!r}: the initial state has shape {self.u0.shape}, "
                f"and its layout has {self.layout.size} degrees of freedom"
            )
        if not np.issubdtype(self.u0.dtype, np.floating):
            raise ConfigError(f"problem {self.name!r}: the initial state is not floating-point")
        if self.p.shape != (len(self.param_names),):
            raise ConfigError(
                f"problem {self.name!r}: {self.p.size} parameter values "
                f"for {len(self.param_names)} parameters"
            )


@dataclass(frozen=True, kw_only=True)
class Capacities:
    """The sizes of a program's fixed arrays. `None`: the runtime chooses.

    Programs of different sizes agree to the tolerances of spec/device.md §15, not bit for
    bit. Those of records matter only to a run that keeps its history, because no other has
    any.
    """

    macro_steps: int | None = None
    """Macro steps one program call can take. Those that limits choose need no data from the
    host, so without a history a call takes all of them up to the next stop."""
    accepted_steps: int | None = None
    """Step records one program call can keep."""
    intervals: int | None = None
    """Records of macro steps and substeps, those that limits or a tolerance choose, that one
    program call can keep."""
    recoveries: int | None = None
    """Records of recovered solves one program call can keep."""
    checkpoints: int | None = None
    """Checkpoints one program call can keep, in a run that keeps its history."""
    lanes: int | None = None
    """Cells, shards or groups advanced together."""

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if value is not None and value < 1:
                raise ConfigError(f"the capacity {name} must be at least 1, not {value}")


type Rounding = Literal["fast", "reproducible"]


@dataclass(frozen=True, kw_only=True)
class RunOptions:
    """Options of this runtime. None of them is part of a run configuration or a plan."""

    device: jax.Device | None = None
    """`None`: JAX's default device."""
    capacities: Capacities = Capacities()
    history: bool = False
    """Whether to keep the whole tape and a checkpoint at every macro-step boundary."""
    checkpoint_dir: Path | None = None
    """An existing directory for the checkpoints. `None`: they are kept in memory."""
    accepted_states: bool = False
    """Whether to keep the model state after every accepted step of every leaf too, in a run that
    keeps its history. It is for the comparison of a run with its replay."""
    rounding: Rounding = "fast"
    """`"fast"`: the compiler rounds a step by what surrounds it in the program, so different
    programs of a run, such as the run and its replay, agree to the tolerances of
    spec/device.md §15. `"reproducible"`: a step is the same machine code in a run and in its
    replay, which then agree bit for bit on the CPU. Loops over small arrays are slower there.
    Either way the same program gives the same bits again."""
    compile_size: Literal["auto", "unrolled", "loop"] = "auto"
    """Whether repeated parts of a schedule are written out or compiled as loops."""
    disable_jit: bool = False
    """Run the same functions without compiling them, for debugging."""
    correct_stages: Callable[..., Any] | None = None
    """A `kernels.newton.StageCorrection` for every implicit stage. It is for the checks of a
    gradient, and a run has none."""
    correct_solves: Callable[..., Any] | None = None
    """A `kernels.linearized.SolveCorrection` for every linear system of a leaf that is solved by
    iteration or with factors in single precision, for the same checks."""

    def __post_init__(self) -> None:
        if self.rounding not in get_args(Rounding.__value__):
            raise ConfigError(f"no rounding {self.rounding!r}: it is 'fast' or 'reproducible'")
        if self.accepted_states and not self.history:
            raise ConfigError("accepted_states needs a run that keeps its history")


@dataclass(frozen=True, kw_only=True)
class DataOptions:
    """How a plan finds the data its model reads."""

    cache_dir: Path | None = None
    url_overrides: Mapping[str, str] = field(default_factory=dict)
    model: Path | None = None
    """The model file, when it is not where the plan says."""
    passes: Mapping[str, bool] = field(default_factory=dict)
    """The optimization passes of the document compiler to turn on or off."""


@dataclass(frozen=True, kw_only=True, eq=False)
class RunSpec:
    """Everything that defines a run except the state and parameters it starts from."""

    problem: Problem
    config: RunConfig
    tspan: tuple[float, float]
    output_times: np.ndarray
    """The times at which the state is reported, ascending, in (t0, t_f]. The streams of
    `config.output` have times of their own."""
    options: RunOptions = RunOptions()

    def __post_init__(self) -> None:
        t0, tf = self.tspan
        if not t0 < tf:
            raise ConfigError(f"the run interval [{t0}, {tf}] is empty")
        times = self.output_times
        if np.any(np.diff(times) <= 0) or np.any(times <= t0) or np.any(times > tf):
            raise ConfigError(f"output_times must increase and lie in ({t0}, {tf}]")
        if self.config.output is not None:
            check_output(self.config.output, self.problem.layout, self.tspan)
        if self.config.restart is not None:
            check_restart(self.config.restart, self.config, self.tspan)

    @cached_property
    def epochs(self) -> Epochs:
        """The epochs of the run's data."""
        return Epochs.of(self.problem.forcing, self.tspan)

    @property
    def forcing_times(self) -> np.ndarray:
        """The times at which data changes, ascending, in (t0, t_f]."""
        return self.epochs.starts[1:]
