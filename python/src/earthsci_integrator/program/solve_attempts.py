"""The attempts of a solve: its bounds, its equations and its recovery ladder.

The solve is that of a `solve` node, or the one that makes the unknowns of a `coupled` node
consistent, which can have the equations of several operators.

An invocation makes one attempt after another, in one loop over the rows of a table that is
fixed when the program is built: the node's own method, and then each recovery action. The
loop ends at the first attempt that converges (spec/methods.md §15.7).
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from math import prod
from typing import NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..errors import ConfigError, UnsupportedError
from ..kernels.algebraic import (
    ActiveSet,
    AlgebraicSystem,
    Attempt,
    Blocks,
    Box,
    KeptRows,
    PerUnknown,
    SolveWork,
    Start,
    active_set,
    add_work,
    exactly_at_bounds,
    more_work,
    no_work,
    same_bits,
)
from ..kernels.explicit import RightHandSide, first_failed
from ..kernels.iteration import (
    Convergence,
    NewtonStep,
    PseudoTimeStep,
    RelativeChange,
    iterate,
    stopping_blocks,
)
from ..kernels.linear.krylov import GMRES, DiagonalPreconditioner
from ..kernels.linear.rows import BlockLayout, by_row
from ..kernels.relaxation import Relaxation, relax
from ..numerics import call_operator
from ..operators.interface import (
    AlgebraicEquations,
    ArrayAtGroup,
    Bound,
    DocumentFault,
    Evaluation,
    Forcing,
    FrozenSamples,
    HoldingOperator,
    Operator,
    no_document_fault,
)
from ..problem import Problem, StateVariable
from ..schedule import (
    AlternateMethod,
    Newton,
    NonlinearMethod,
    Picard,
    PseudoTransient,
    Relax,
    RevertWarmStart,
    ScaleParameter,
    SolveNode,
    Underrelax,
    UnderrelaxFrozen,
)
from .bindings import as_index
from .carry import KeptJacobian
from .context import BuildContext, keeps_jacobian
from .linearization import BLOCK_SOLVERS, SOLVE_LINSOLVES, Linearization, build_solve_linearization
from .storage import cell_numbers, group_numbers


def _any_method(node: SolveNode, has: Callable[[NonlinearMethod | AlternateMethod], bool]) -> bool:
    """Return whether the node's method, or one that it recovers with, has an option."""
    others = (action for action in node.method.recover if isinstance(action, AlternateMethod))
    return has(node.method) or any(map(has, others))


def keeps_jacobian_through_subcycle(node: SolveNode) -> bool:
    """Return whether an iteration of the node has `newton.chord: "subcycle"`."""
    return _any_method(node, keeps_jacobian)


UNSUPPORTED_OPTIONS: tuple[tuple[str, Callable[[SolveNode], bool]], ...] = (
    (
        "linsolve {0.method.linsolve.kind!r} of a solve node",
        lambda node: (
            node.method.linsolve is not None and node.method.linsolve.kind not in SOLVE_LINSOLVES
        ),
    ),
    (
        "linsolve {0.method.linsolve.kind!r} with precond {0.method.linsolve.precond!r} of a "
        "solve node",
        lambda node: (
            (spec := node.method.linsolve) is not None
            and spec.precond not in (None, "bjacobi_ilu0", "none")
        ),
    ),
    (
        "linsolve {0.method.linsolve.kind!r} with a fallback of a solve node",
        lambda node: (spec := node.method.linsolve) is not None and spec.fallback is not None,
    ),
    (
        "linsolve {0.method.linsolve.kind!r} with iterative refinement of a solve node",
        lambda node: node.method.linsolve is not None and bool(node.method.linsolve.refine),
    ),
    (
        "newton.shift with newton.inexact",
        lambda node: _any_method(
            node,
            lambda method: (
                isinstance(method.iteration, Newton)
                and method.iteration.inexact
                and method.iteration.shift is not None
            ),
        ),
    ),
    (
        "linesearch 'strong_wolfe'",
        lambda node: _any_method(node, lambda method: method.linesearch == "strong_wolfe"),
    ),
    ("anderson acceleration", lambda node: node.method.anderson > 0),
)
"""What a `solve` node cannot use yet, each with whether a node uses it."""

# Bounds and scales

type _Values = Mapping[str, jax.Array]


@dataclass(frozen=True, eq=False)
class Quantity:
    """A bound or a scale of each unknown."""

    parts: tuple[tuple[int, Bound | np.ndarray | slice | ArrayAtGroup], ...]
    """For each state, its size and where the value of its elements comes from. A slice is of the
    parameters of the run."""
    absent: float
    """The value where there is none."""
    parameters: Mapping[str, int]

    def __call__(self, p: jax.Array, values: _Values, forcing: Forcing) -> jax.Array:
        found = []
        for size, source in self.parts:
            value: jax.Array | np.ndarray | float
            if source is None:
                value = self.absent
            elif isinstance(source, slice):
                value = p[source]
            elif callable(source):
                value = source(forcing)
            elif not isinstance(source, str):
                value = source
            else:
                value = p[self.parameters[source]] if source in self.parameters else values[source]
            found.append(jnp.broadcast_to(jnp.asarray(value, jnp.float64), size))
        return jnp.concatenate(found)

    def names(self) -> set[str]:
        """Return the observeds it reads."""
        named = {source for _, source in self.parts if isinstance(source, str)}
        return named - self.parameters.keys()


def _quantity(
    sources: Mapping[str, Bound],
    absent: float,
    states: Sequence[StateVariable],
    equations: AlgebraicEquations,
    problem: Problem,
    node: str,
) -> Quantity:
    """Resolve what `sources` names. A parameter comes before an observed, and that before an
    array parameter (spec/run-config.md §4.10)."""
    parameters = problem.param_names
    sizes = equations.observeds.sizes if equations.observeds is not None else {}
    parts: list[tuple[int, Bound | np.ndarray | slice | ArrayAtGroup]] = []
    for state in states:
        source: Bound | np.ndarray | slice | ArrayAtGroup = sources.get(state.name)
        if isinstance(source, str) and source not in parameters:
            if source in sizes:
                size = sizes[source]
            elif source in problem.fields:
                start, shape = problem.fields[source]
                size = prod(shape)
                source = slice(start, start + size)
            elif source in equations.arrays:
                source = equations.arrays[source]
                size = source.size
            else:
                raise ConfigError(f"schedule node {node!r}: nothing gives {source!r} a value")
            if size not in (1, state.size):
                raise ConfigError(
                    f"schedule node {node!r}: a bound or a scale of {state.name!r} has {size} "
                    f"elements, not {state.size}"
                )
        parts.append((state.size, source))
    return Quantity(tuple(parts), absent, {name: i for i, name in enumerate(parameters)})


class _Limits(NamedTuple):
    """What an invocation takes from its parameters before an attempt."""

    box: Box
    scale: jax.Array
    invalid: jax.Array
    """int64: what is wrong with it, by its number in `Status.details`, or 0 for nothing."""
    element: jax.Array
    """int64: the unknown at which it is wrong."""
    fault: DocumentFault
    """That of the evaluation which gives the bounds and the scales."""


# The attempts


class _Known(NamedTuple):
    """An evaluation that need not be made again at the same unknowns and parameters."""

    z: jax.Array
    g: jax.Array
    values: _Values
    has_g: jax.Array
    has_values: jax.Array
    fault: DocumentFault


type _Attempted = tuple[Attempt, _Known, KeptRows | None]
"""An attempt, what is known after it, and the Jacobian kept."""


class _Ladder(NamedTuple):
    """What the loop over the attempts carries."""

    row: jax.Array
    p: jax.Array
    limits: _Limits
    known: _Known
    attempt: Attempt
    work: SolveWork
    latest: KeptRows | None


class Solved(NamedTuple):
    """The result of an invocation. Unless it converged, the other values mean nothing."""

    converged: jax.Array
    z: jax.Array
    last_pass: jax.Array
    active: ActiveSet
    iterations: jax.Array
    actions: jax.Array
    invalid: jax.Array
    element: jax.Array
    work: SolveWork
    fault: DocumentFault
    latest: KeptRows | None
    """What a solve that keeps its Jacobian has formed or was given."""


@dataclass(frozen=True, kw_only=True)
class _Row:
    """An attempt, and how it differs from the first."""

    method: int = 0
    underrelax: float = 1.0
    frozen: Mapping[str, float] | None = None
    scales: ScaleParameter | None = None
    from_initial: bool = False
    keeps: bool = False
    """Whether what it forms outlives it, for a solve that keeps its Jacobian."""


def _rows(node: SolveNode) -> tuple[list[_Row], list[NonlinearMethod]]:
    """Return the attempts in order, and the methods that they number."""
    initial = node.warm_start == "initial"
    rows, methods = [_Row(from_initial=initial, keeps=True)], [node.method]
    for action in node.method.recover:
        row = _Row(from_initial=initial)
        match action:
            case Underrelax():
                rows.append(replace(row, underrelax=action.factor))
            case UnderrelaxFrozen():
                rows.append(replace(row, frozen=action.factors))
            case ScaleParameter():
                rows += [replace(row, scales=action)] * action.max
            case RevertWarmStart():
                rows.append(_Row(from_initial=True))
            case AlternateMethod():
                rows.append(replace(row, method=len(methods)))
                methods.append(
                    replace(
                        node.method,
                        iteration=action.iteration,
                        linesearch=action.linesearch,
                        maxiter=action.maxiter,
                        on_maxiter="fail",
                        recover=(),
                    )
                )
    return rows, methods


@dataclass(frozen=True, eq=False)
class Invocation:
    """What the invocations of a node have in common."""

    node: SolveNode
    context: BuildContext
    operators: tuple[Operator, ...]
    """One, or several of which `equations` then says nothing."""
    equations: AlgebraicEquations
    states: tuple[StateVariable, ...]
    lower: Quantity
    upper: Quantity
    scale: Quantity

    @classmethod
    def of(cls, node: SolveNode, context: BuildContext) -> "Invocation":
        for construct, uses in UNSUPPORTED_OPTIONS:
            if uses(node):
                raise UnsupportedError(construct.format(node), node.id)
        problem = context.problem
        for name in node.operators:
            if name not in problem.algebraic:
                raise ConfigError(
                    f"schedule node {node.id!r}: operator {name!r} has no algebraic equations"
                )
        equations = AlgebraicEquations()
        if not node.solved_with:
            equations = problem.algebraic[node.operator]
        states = context.states(node)
        if node.unknowns and {state.name for state in states} != set(node.unknowns):
            raise ConfigError(
                f"schedule node {node.id!r}: the unknowns {sorted(node.unknowns)} are not those "
                f"of operator {node.operator!r}"
            )
        lower = {name: below for name, (below, _) in equations.bounds.items()}
        upper = {name: above for name, (_, above) in equations.bounds.items()}
        shared = states, equations, problem, node.id
        return cls(
            node,
            context,
            tuple(problem.operators[name] for name in node.operators),
            equations,
            states,
            _quantity(lower, -np.inf, *shared),
            _quantity(upper, np.inf, *shared),
            _quantity(node.method.scale, 1.0, *shared),
        )

    @cached_property
    def _bounded(self) -> bool:
        return any(source is not None for x in (self.lower, self.upper) for _, source in x.parts)

    @cached_property
    def _needs_values(self) -> bool:
        """Whether a bound or a scale reads an observed."""
        return any(x.names() for x in (self.lower, self.upper, self.scale))

    @cached_property
    def _snapped(self) -> np.ndarray:
        """bool: the unknowns that a `relax` method can set to their lower bound."""
        iteration = self.node.method.iteration
        names = iteration.snap if isinstance(iteration, Relax) else {}
        return np.concatenate([np.full(state.size, state.name in names) for state in self.states])

    def _limits(
        self, p: jax.Array, values: _Values, forcing: Forcing, fault: DocumentFault
    ) -> _Limits:
        """Return the bounds and the scales, and the first thing that is wrong with them."""
        box = Box(self.lower(p, values, forcing), self.upper(p, values, forcing))
        scale = self.scale(p, values, forcing)
        wrong = jnp.stack(
            [
                ~(jnp.isfinite(scale) & (scale > 0)),
                box.lower > box.upper,
                self._snapped & ~jnp.isfinite(box.lower),
            ]
        )
        first = jnp.argmax(jnp.any(wrong, axis=1))
        positions = jnp.asarray(self.context.positions(self.node))
        return _Limits(
            box,
            scale,
            invalid=jnp.where(jnp.any(wrong) & (fault.check < 0), first + 1, 0).astype(jnp.int64),
            element=positions[jnp.argmax(wrong[first])].astype(jnp.int64),
            fault=fault,
        )

    def solve(
        self,
        u: jax.Array,
        p: jax.Array,
        t: jax.Array,
        forcing: Forcing,
        initial: jax.Array,
        ready: jax.Array,
        kept: KeptJacobian | None = None,
    ) -> Solved:
        """Solve at the model state `u`, or do nothing unless `ready`.

        With `kept` the first attempt starts with the Jacobian there. If it then fails it is made
        again with Jacobians of its own, before any recovery action (spec/methods.md §15.3).
        """
        node, equations = self.node, self.equations
        rows, methods = _rows(node)
        actions = list(range(len(rows)))
        """The recovery actions up to each attempt."""
        if kept is not None:
            rows.insert(1, rows[0])
            actions.insert(1, 0)
        start_fault = no_document_fault()
        held: _Values = {}
        if equations.invariant is not None:
            made_once = call_operator(equations.invariant, u, p, t, forcing)
            start_fault, held = made_once.fault, made_once.values
        systems = [self._system(method, u, t, forcing, held) for method in methods]
        names = [name for _, name in node.last_pass]
        warm = u[as_index(self.context.positions(node))].astype(jnp.float64)
        frozen = sorted({name for row in rows for name in row.frozen or {}})
        # The table of the attempts, one column for each thing in which they differ.
        method_of = jnp.array([row.method for row in rows])
        underrelax = jnp.array([row.underrelax for row in rows])
        factors = {
            name: jnp.array([(row.frozen or {}).get(name, 1.0) for row in rows]) for name in frozen
        }
        from_initial = jnp.array([row.from_initial for row in rows])
        scales = [
            (self.context.problem.param_names.index(row.scales.name), row.scales.by)
            if row.scales is not None
            else (-1, 1.0)
            for row in rows
        ]
        scaled, multiplier = jnp.array([i for i, _ in scales]), jnp.array([x for _, x in scales])

        def begin(row: jax.Array, state: _Ladder) -> _Ladder:
            """Return the parameters of an attempt, and the bounds and scales that they give."""
            own = (
                p
                if all(i < 0 for i, _ in scales)
                else jnp.where(
                    scaled[row] >= 0,
                    state.p.at[scaled[row]].multiply(multiplier[row]),
                    state.p,
                )
            )
            # Both hold while the parameters do.
            known, work = state.known._replace(has_g=jnp.bool_(False)), no_work()
            known = known._replace(has_values=jnp.bool_(False), z=start_of(jnp.int32(0)))
            if self._needs_values:
                known, work = _evaluated(systems[0], known, known.z, own, g=False, values=True)
            return state._replace(
                p=own,
                limits=self._limits(own, known.values, forcing, known.fault),
                known=known._replace(fault=no_document_fault()),
                work=add_work(state.work, work),
            )

        keeps = jnp.array([row.keeps for row in rows])
        if kept is not None:
            layout, blocks = self._keeping

        def start_of(row: jax.Array) -> jax.Array:
            return jnp.where(from_initial[row], initial, warm)

        def attempt_with(number: int) -> Callable[[_Ladder], _Attempted]:
            method, system = methods[number], systems[number]
            run = self._method(method, system)
            reads = isinstance(method.iteration, Relax) or method.converged.rel_change is not None

            def attempt(state: _Ladder) -> _Attempted:
                row, limits = state.row, state.limits
                z = limits.box.project(start_of(row))
                known, work = _evaluated(system, state.known, z, state.p, g=True, values=reads)
                made = run(
                    Start(
                        z=z,
                        g=known.g,
                        values=known.values if reads else {},
                        fault=known.fault,
                        p=state.p,
                        box=limits.box,
                        scale=limits.scale,
                        underrelax=underrelax[row],
                        frozen_factors={name: factor[row] for name, factor in factors.items()},
                        kept=(
                            kept.start._replace(has=kept.start.has & (row == 0))
                            if kept is not None and number == 0
                            else None
                        ),
                    )
                )
                latest = state.latest
                if latest is not None and number == 0:
                    assert isinstance(made.formed, KeptRows)
                    formed = made.formed.has & keeps[row]
                    new = by_row(layout, blocks.spread(formed))
                    latest = KeptRows(
                        jnp.where(new, made.formed.jacobian, latest.jacobian), latest.has | formed
                    )
                made = made._replace(formed=())
                made = made._replace(work=more_work(add_work(work, made.work), attempts=1))
                if names and not isinstance(method.iteration, Relax):
                    made = _with_report(system, made, state.p, names)
                # Only an attempt that took no iteration made its last evaluation here.
                stays = (made.iterations == 0) & (known.fault.check < 0)
                known = known._replace(
                    has_g=known.has_g & stays,
                    has_values=known.has_values & stays,
                    fault=no_document_fault(),
                )
                return made, known, latest

            return attempt

        attempts = [attempt_with(number) for number in range(len(methods))]

        def climb(state: _Ladder) -> _Ladder:
            row = state.row
            state = lax.cond(
                (row == 0) | (scaled[row] >= 0),
                lambda state: begin(row, state),
                lambda state: state,
                state,
            )
            # Nothing is attempted with bounds or scales that make no sense.
            made, known, latest = lax.cond(
                (state.limits.invalid == 0) & (state.limits.fault.check < 0),
                lambda state: lax.switch(method_of[row], attempts, state),
                lambda state: (
                    state.attempt._replace(work=no_work(), fault=state.limits.fault),
                    state.known,
                    state.latest,
                ),
                state,
            )
            if kept is not None:
                # Without a kept Jacobian the first attempt is not made again.
                row += (row == 0) & ~jnp.any(kept.start.has)
            return _Ladder(
                row=row + 1,
                p=state.p,
                limits=state.limits,
                known=known,
                attempt=made,
                work=add_work(state.work, made.work),
                latest=latest,
            )

        def keep_going(state: _Ladder) -> jax.Array:
            return (
                ready
                & (start_fault.check < 0)
                & (state.row < len(rows))
                & ~state.attempt.converged
                & (state.limits.invalid == 0)
            )

        sizes = equations.observeds.sizes if equations.observeds is not None else {}
        z = jnp.zeros_like(warm)
        nothing = jnp.bool_(False)
        end = lax.while_loop(
            keep_going,
            climb,
            _Ladder(
                row=jnp.int32(0),
                p=p,
                limits=_Limits(Box(z, z), z, jnp.int64(0), jnp.int64(0), no_document_fault()),
                known=_Known(
                    z=z,
                    g=z,
                    values={name: jnp.zeros(size) for name, size in sizes.items()},
                    has_g=nothing,
                    has_values=nothing,
                    fault=no_document_fault(),
                ),
                attempt=Attempt(
                    z=z,
                    g=z,
                    converged=nothing,
                    iterations=jnp.int32(0),
                    report=tuple(jnp.zeros(sizes[name]) for name in names),
                    work=no_work(),
                    fault=start_fault,
                ),
                work=no_work(),
                latest=None if kept is None else kept.latest,
            ),
        )
        made, box = end.attempt, end.limits.box
        solution = made.z
        if isinstance(node.method.iteration, Relax):
            active = exactly_at_bounds(solution, box)
        else:
            tolerance = node.method.converged.residual or 0.0
            active = active_set(solution, made.g, box, tolerance)
            solution = jnp.where(
                active.lower, box.lower, jnp.where(active.upper, box.upper, solution)
            )
        return Solved(
            converged=made.converged,
            z=solution,
            last_pass=jnp.concatenate([jnp.zeros(0), *made.report]),
            active=active,
            iterations=made.iterations,
            actions=jnp.array(actions, jnp.int32)[end.row - 1],
            invalid=end.limits.invalid,
            element=end.limits.element,
            work=end.work,
            fault=made.fault,
            latest=end.latest,
        )

    # The equations and the methods

    def on_active_set(
        self,
        u: jax.Array,
        p: jax.Array,
        t: jax.Array,
        forcing: Forcing,
        lower: jax.Array,
        upper: jax.Array,
    ) -> RightHandSide:
        """Return the equations of the solution whose unknowns `lower` and `upper` are at their
        bounds (spec/adjoint.md §4.6), as `residual` does. `p` is as the recovery scaled it."""
        system = self._system(self.node.method, u, t, forcing, {})

        def equations(z: jax.Array, _: jax.Array) -> Evaluation:
            made = system.residual(z, p)
            values: _Values = {}
            if self._needs_values:
                assert system.observeds is not None
                values = system.observeds(z, p).values
            below, above = z - self.lower(p, values, forcing), z - self.upper(p, values, forcing)
            return made._replace(value=jnp.where(lower, below, jnp.where(upper, above, made.value)))

        return equations

    def residual(self, u: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> RightHandSide:
        """Return the equations at a model state as a function of the unknowns and the time `t`."""
        system = self._system(self.node.method, u, t, forcing, {})
        return lambda z, _: system.residual(z, p)

    def _system(
        self,
        method: NonlinearMethod,
        u: jax.Array,
        t: jax.Array,
        forcing: Forcing,
        held: _Values,
    ) -> AlgebraicSystem:
        """Return the equations at the model state `u`, as a method solves them.

        `held` has the values of the observeds that the solve does not change.
        """
        node, observeds = self.node, self.equations.observeds
        operators = self.operators
        if held:
            operators = tuple(cast(HoldingOperator, each).given(held) for each in operators)
            observeds = None if observeds is None else observeds.given(held)
        operator = operators[0]
        unknowns = as_index(self.context.positions(node))
        parts = [
            as_index(np.searchsorted(self.context.positions(node), each.writes))
            for each in operators
        ]

        def place(z: jax.Array) -> jax.Array:
            return u.at[unknowns].set(z.astype(u.dtype))

        def in_f64(made: Evaluation) -> Evaluation:
            """Return an evaluation as `f64`, with no numbers where a check failed."""
            value = jnp.where(made.fault.check >= 0, jnp.nan, made.value.astype(jnp.float64))
            return Evaluation(value, made.fault)

        def residual(z: jax.Array, p: jax.Array) -> Evaluation:
            model = place(z)
            if len(operators) == 1:
                return in_f64(call_operator(operator.rhs, model, p, t, forcing))
            value, fault = jnp.zeros(self._whole.number.size), no_document_fault()
            for each, part in zip(operators, parts, strict=True):
                made = in_f64(call_operator(each.rhs, model, p, t, forcing))
                value = value.at[part].set(made.value)
                fault = first_failed(fault, made.fault)
            return Evaluation(value, fault)

        def sample(z: jax.Array, p: jax.Array) -> FrozenSamples:
            assert observeds is not None
            made: FrozenSamples = call_operator(observeds.sample, place(z), p, t, forcing)
            values = {name: value.astype(jnp.float64) for name, value in made.values.items()}
            g = None if made.residual is None else made.residual.astype(jnp.float64)
            return FrozenSamples(values, g, made.fault)

        system = AlgebraicSystem(
            residual=residual,
            jacobian=lambda z, p, values: residual(z, p),
            observeds=None if observeds is None else sample,
            layout=None,
            solver=None,
            linear_blocks=self._whole,
            block_solve=False,
            independent=False,
            bounded=self._bounded,
        )
        if isinstance(method.iteration, Relax):
            return system  # It solves no linear system.

        if (linsolve := method.linsolve) is None:
            raise ConfigError(f"schedule node {node.id!r}: the method needs a linsolve")
        freezes = isinstance(method.iteration, Picard)
        if freezes and (observeds is None or observeds.frozen is None):
            raise ConfigError(
                f"schedule node {node.id!r}: operator {operator.name!r} has no Jacobian with "
                "frozen observeds"
            )
        differentiated = operators
        if freezes:
            assert observeds is not None and observeds.frozen is not None
            differentiated = (observeds.frozen,)
        if method is node.method and keeps_jacobian(method):
            formed, blocks, independent = self._kept_linearization
            if held:
                formed = formed.given({each.name: held for each in self.operators})
        else:
            formed, blocks, independent = self._linearization(method, differentiated)

        def jacobian(z: jax.Array, p: jax.Array, values: _Values) -> Evaluation:
            linear = formed.given({operator.name: values}) if freezes else formed
            return in_f64(linear.jacobian(place(z), p, t, forcing))

        return replace(
            system,
            jacobian=jacobian,
            layout=cast(BlockLayout, formed.layout),
            solver=formed.solver,
            linear_blocks=blocks,
            block_solve=linsolve.kind in BLOCK_SOLVERS,
            independent=independent,
        )

    def _linearization(
        self, method: NonlinearMethod, operators: tuple[Operator, ...]
    ) -> tuple[Linearization, Blocks, bool]:
        """Return the matrix and solver, their blocks and whether those are independent."""
        linsolve = method.linsolve
        if linsolve is None:
            raise ConfigError(f"schedule node {self.node.id!r}: the method needs a linsolve")
        formed = build_solve_linearization(self.node, linsolve, self.context, operators)
        by_cell = linsolve.kind in BLOCK_SOLVERS
        cells = cell_numbers(self.operators[0], self.states) if by_cell else None
        blocks = self._whole if cells is None else Blocks.of(cells)
        inexact = isinstance(method.iteration, Newton) and method.iteration.inexact
        if inexact and not isinstance(formed.solver, GMRES):
            solver = GMRES(
                cast(BlockLayout, formed.layout),
                formed.solver if by_cell else DiagonalPreconditioner(),
            )
            formed = replace(formed, solver=solver)
        return formed, blocks, by_cell and not inexact and self._cells_are_independent

    @cached_property
    def _whole(self) -> Blocks:
        return Blocks.whole(self.context.positions(self.node).size)

    @cached_property
    def _kept_linearization(self) -> tuple[Linearization, Blocks, bool]:
        return self._linearization(self.node.method, self.operators)

    @cached_property
    def _cells_are_independent(self) -> bool:
        """Whether the residual in a cell reads the unknowns of that cell only."""
        (operator,) = self.operators
        couplings = getattr(operator, "couplings", None)
        if couplings is None or self.equations.is_local_to is None:
            return couplings is None and cell_numbers(operator, self.states) is not None
        if couplings.cell_axes is None:
            return False
        return self.equations.is_local_to(couplings.cell_axes or self.states[0].index_sets)

    def _method(
        self, method: NonlinearMethod, system: AlgebraicSystem
    ) -> Callable[[Start], Attempt]:
        """Return the kernel of a method with its options."""
        iteration, converged = method.iteration, method.converged
        if isinstance(iteration, Relax):
            options = Relaxation(
                capacity=self._per_unknown(iteration.capacity),
                measure=self._per_unknown(iteration.measure),
                snap=self._per_unknown(iteration.snap),
                stop=self._per_unknown(iteration.stop),
                reported=tuple(name for _, name in self.node.last_pass),
                blocks=self._relaxed_blocks(iteration),
                tolerance=converged.residual or 0.0,
                maxiter=method.maxiter,
                accepts=method.on_maxiter == "accept",
            )
            return lambda start: relax(system, options, start)
        step, test = self._iteration(method)
        return lambda start: iterate(system, step, test, start)

    @cached_property
    def _keeping(self) -> tuple[BlockLayout, Blocks]:
        """Return the layout of the Jacobian that the node's own method forms, and the blocks
        that stop on their own, each of which keeps its rows of it."""
        formed, blocks, independent = self._kept_linearization
        stopping = stopping_blocks(blocks, independent, *self._iteration(self.node.method))
        return cast(BlockLayout, formed.layout), stopping

    def no_jacobian(self) -> KeptRows:
        """Return what a solve that keeps its Jacobian has before it formed any."""
        layout, blocks = self._keeping
        return KeptRows(jnp.zeros(layout.shape), jnp.zeros(blocks.count, bool))

    def _iteration(
        self, method: NonlinearMethod
    ) -> tuple[NewtonStep | PseudoTimeStep, Convergence]:
        """Return the step of an iterative method, and when it has converged."""
        iteration, converged = method.iteration, method.converged
        change = None
        if converged.rel_change is not None:
            slices = None
            if converged.l1_by is not None:
                if converged.l1_stride is None or converged.l1_count is None:
                    raise UnsupportedError(
                        "the norm l1_by without its slices, which the planner finds", self.node.id
                    )
                slices = converged.l1_stride, converged.l1_count
            change = RelativeChange(converged.rel_change, converged.tol or 0.0, slices)
        test = Convergence(
            residual=np.inf if converged.residual is None else converged.residual,
            change=change,
            maxiter=method.maxiter,
            by_block=method.step_scope == "block",
        )
        step: NewtonStep | PseudoTimeStep
        backtracking = method.linesearch == "backtracking"
        match iteration:
            case Newton():
                step = NewtonStep(
                    backtracking=backtracking,
                    chord=bool(iteration.chord),
                    shift=iteration.shift,
                    inexact=iteration.inexact,
                )
            case Picard():
                relaxes = any(isinstance(a, UnderrelaxFrozen) for a in method.recover)
                step = NewtonStep(
                    backtracking=backtracking, frozen=iteration.freeze, relaxes_frozen=relaxes
                )
            case PseudoTransient():
                growth = np.inf if iteration.growth == "uncapped" else iteration.growth
                step = PseudoTimeStep(
                    dt0=iteration.dt0,
                    growth=growth,
                    dt_min=iteration.dt_min or 0.0,
                    step_limit=iteration.step_limit,
                )
            case _:
                raise AssertionError(f"{type(iteration).__name__} does not iterate this way")
        return step, test

    def _per_unknown(self, names: Mapping[str, str]) -> PerUnknown:
        """Return where the observed that `names` gives each unknown holds its values."""
        assert self.equations.observeds is not None
        sizes = self.equations.observeds.sizes
        parts = []
        for state in self.states:
            name = names.get(state.name)
            elements = np.arange(state.size)
            if name is not None and sizes[name] != state.size:
                if sizes[name] != 1:
                    raise ConfigError(
                        f"schedule node {self.node.id!r}: {name!r} has {sizes[name]} elements, "
                        f"and {state.name!r} has {state.size}"
                    )
                elements = np.zeros(state.size, np.int64)
            parts.append((name, elements))
        return PerUnknown(tuple(parts))

    def _relaxed_blocks(self, method: Relax) -> Blocks:
        """Return the unknowns that stop together in a `relax` method."""
        (operator,) = self.operators
        if method.group:
            return Blocks.of(group_numbers(self.states, method.group_dims))
        cells = cell_numbers(operator, self.states)
        return Blocks.whole(operator.writes.size) if cells is None else Blocks.of(cells)


def _evaluated(
    system: AlgebraicSystem,
    known: _Known,
    z: jax.Array,
    p: jax.Array,
    *,
    g: bool,
    values: bool,
) -> tuple[_Known, SolveWork]:
    """Return what is known at `z`, with G and the observeds if they are asked for.

    What `known` has at the same unknowns is not evaluated again.
    """
    same = same_bits(z, known.z)
    known = known._replace(
        z=z,
        has_g=known.has_g & same,
        has_values=known.has_values & same,
        fault=jax.tree.map(lambda a, b: jnp.where(same, a, b), known.fault, no_document_fault()),
    )
    work = no_work()

    def with_values(known: _Known) -> tuple[_Known, SolveWork]:
        assert system.observeds is not None
        made = system.observeds(z, p)
        known = known._replace(
            values=made.values,
            has_values=jnp.bool_(True),
            fault=first_failed(known.fault, made.fault),
        )
        if made.residual is not None:
            known = known._replace(g=made.residual, has_g=jnp.bool_(True))
        return known, more_work(work, observeds=1)

    def with_g(known: _Known) -> tuple[_Known, SolveWork]:
        made = system.residual(z, p)
        fault = first_failed(known.fault, made.fault)
        return (
            known._replace(g=made.value, has_g=jnp.bool_(True), fault=fault),
            more_work(work, residuals=1),
        )

    total = work
    for asked, has, evaluate in (
        (values, "has_values", with_values),
        (g, "has_g", with_g),
    ):
        if asked:
            known, more = lax.cond(
                getattr(known, has), lambda known: (known, no_work()), evaluate, known
            )
            total = add_work(total, more)
    return known, total


def _with_report(
    system: AlgebraicSystem, made: Attempt, p: jax.Array, names: Sequence[str]
) -> Attempt:
    """Return an attempt that made no passes with the observeds of `last_pass` at its solution."""

    def evaluate(made: Attempt) -> Attempt:
        assert system.observeds is not None
        samples = system.observeds(made.z, p)
        return made._replace(
            report=tuple(samples.values[name] for name in names),
            work=more_work(made.work, observeds=1),
            fault=samples.fault,
            converged=samples.fault.check < 0,
        )

    assert system.observeds is not None
    sizes = jax.eval_shape(system.observeds, made.z, p).values
    made = made._replace(report=tuple(jnp.zeros(sizes[name].shape) for name in names))
    return lax.cond(made.converged, evaluate, lambda made: made, made)
