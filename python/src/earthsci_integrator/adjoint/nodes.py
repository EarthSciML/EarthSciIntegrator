"""The reverse of each schedule node (spec/adjoint.md §5).

A reverse function takes the cotangents after an invocation of its node to those before it. The
nodes run in the opposite order of the run, so every cursor counts down from where the replay
left it.
"""

from collections.abc import Callable
from typing import NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..errors import UnsupportedError
from ..kernels.explicit import first_failed
from ..numerics import call_operator
from ..operators.interface import AdjointMapOperator, AdjointOperator, no_document_fault
from ..program.bindings import as_index
from ..program.carry import Interval, SegmentInputs, make_interval
from ..program.composite import compiles_children_once, run_visits, strang_visits
from ..program.context import BuildContext
from ..program.linearization import BLOCK_SOLVERS, build_solve_linearization
from ..program.records import Kept
from ..program.step_start import held_observeds
from ..program.switching import Switching
from ..schedule import (
    CoupledNode,
    EveryNode,
    LeafNode,
    LinsolveSpec,
    MapNode,
    ScaleParameter,
    ScheduleNode,
    SequenceNode,
    SolveNode,
    SplitExplicitNode,
    StepOptions,
    StrangNode,
    SubcycleNode,
)
from .equations import AdjointEquations, Cotangents, Unsolved, first_unsolved
from .rosenbrock import transposed_solver
from .steps import adjoint_method, adjoint_operators

_NOT_IMPLEMENTED = {
    EveryNode: "every",
    SolveNode: "solve",
    SplitExplicitNode: "split_explicit",
}


class ReverseCarry(NamedTuple):
    """What the reverse sweep passes from one macro step to the one before."""

    cotangents: Cotangents
    """Those of the model state and of the parameters."""
    cursors: jax.Array
    """`Carry.cursors` at the end of the macro steps not reversed yet."""
    unsolved_in: "LeafStep"
    """The step in which `Cotangents.unsolved` was found. It means nothing without one."""


class LeafStep(NamedTuple):
    """One step of a leaf, or the solve at the start of an invocation of a `coupled` node."""

    node: jax.Array
    """int32: `BuildContext.node_numbers`."""
    t: jax.Array
    h: jax.Array
    """The size of the step. That of the solve is zero."""


def first_unsolved_in(
    before: jax.Array | np.int32, after: jax.Array | np.int32, here: LeafStep, there: LeafStep
) -> LeafStep:
    """Return `here` if an `Unsolved` that was `NONE` before it no longer is, and else `there`."""
    found = (jnp.asarray(before) == Unsolved.NONE) & (jnp.asarray(after) != Unsolved.NONE)
    return jax.tree.map(lambda new, old: jnp.where(found, new, old), here, there)


class ReverseInputs(NamedTuple):
    """What the reverse of one span reads."""

    segment: SegmentInputs
    """The inputs of the span's replay."""
    p: jax.Array
    """The parameters, which no covered node changes."""
    cursors: jax.Array
    """Those the replay ended with."""
    kept: Kept
    masks: tuple[jax.Array, ...]
    """`Records.masks` of the replay."""
    outputs: jax.Array
    """f64[M]: how often the functional reads the state at the end of each macro step."""


type ReverseFunction = Callable[[ReverseCarry, Interval, ReverseInputs], ReverseCarry]
"""Takes the cotangents back over an interval. Every covered node becomes one."""


def build_reverse(node: ScheduleNode, context: BuildContext, wants_p: bool) -> ReverseFunction:
    """Return the reverse of a node and everything below it.

    Raises `UnsupportedError`, naming the construct and the node, for what has no adjoint here.
    """
    if isinstance(node, StepOptions | MapNode):
        _refuse_options(node, context)
    match node:
        case LeafNode() | CoupledNode():
            return _leaf(node, context, wants_p)
        case SequenceNode():
            return _sequence(node, context, wants_p)
        case StrangNode():
            return _strang(node, context, wants_p)
        case SubcycleNode() if node.n is not None:
            return _subcycle(node, context, wants_p)
        case SubcycleNode():
            raise UnsupportedError("the adjoint of a subcycle that chooses its substeps", node.id)
        case MapNode():
            return _map(node, context, wants_p)
        case _:
            raise UnsupportedError(
                f"the adjoint of the {_NOT_IMPLEMENTED[type(node)]} node", node.id
            )


def _refuse_options(node: StepOptions | MapNode, context: BuildContext) -> None:
    if isinstance(node, MapNode):
        operator = context.problem.maps[node.operator]
        if operator.param_writes.size > 0:
            raise UnsupportedError("the adjoint of a map that sets parameters", node.id)
        if not hasattr(operator, "map_vjp"):
            raise UnsupportedError(
                f"the adjoint of map {node.operator!r}, which has no map_vjp (a plan holds no "
                "derivatives of a map's formulas)",
                node.id,
            )
    for option in ("bind_dt", "uses_increment", "frozen", "freeze"):
        if getattr(node, option, None):
            raise UnsupportedError(f"the adjoint of the option {option}", node.id)
    if isinstance(node, MapNode):
        return
    if held_observeds(node, context):
        raise UnsupportedError("the adjoint of observeds held during a step", node.id)
    if node.domain.clips and not node.is_adaptive:
        raise UnsupportedError("the adjoint of clipping to the domain at a fixed step", node.id)
    if Switching.of(node, context) is not None:
        raise UnsupportedError("the adjoint of a leaf that locates switching surfaces", node.id)


def _sequence(node: SequenceNode, context: BuildContext, wants_p: bool) -> ReverseFunction:
    functions = [build_reverse(child, context, wants_p) for child in node.children]

    def reverse(carry: ReverseCarry, interval: Interval, inputs: ReverseInputs) -> ReverseCarry:
        for function in reversed(functions):
            carry = function(carry, interval, inputs)
        return carry

    return reverse


def _strang(node: StrangNode, context: BuildContext, wants_p: bool) -> ReverseFunction:
    functions = [build_reverse(child, context, wants_p) for child in node.children]

    def reverse(carry: ReverseCarry, interval: Interval, inputs: ReverseInputs) -> ReverseCarry:
        return run_visits(
            [
                lambda carry, part, function=function: function(carry, part, inputs)
                for function in functions
            ],
            carry,
            strang_visits(len(functions), interval)[::-1],
            # As in the run, though the sizes are those of the right-hand sides.
            once=compiles_children_once(
                node,
                context,
                context.problem.u0,
                inputs.p,
                interval.t0,
                inputs.segment.buffers,
            ),
        )

    return reverse


def _subcycle(node: SubcycleNode, context: BuildContext, wants_p: bool) -> ReverseFunction:
    function = build_reverse(node.child, context, wants_p)
    n = node.n
    assert n is not None  # such a node is numbered
    table_number = len(context.table_numbers) + context.subcycle_numbers[node.id]

    def reverse(carry: ReverseCarry, interval: Interval, inputs: ReverseInputs) -> ReverseCarry:
        starts = inputs.segment.tables[table_number].t
        cursors = carry.cursors.at[table_number].add(-jnp.array([1, n], jnp.int32))
        first = cursors[table_number, 1]

        def substep(done: jax.Array, carry: ReverseCarry) -> ReverseCarry:
            row = first + (n - 1 - done)
            end = jnp.where(done == 0, interval.t1, starts[row + 1])
            return function(carry, make_interval(starts[row], end, interval.macro_dt), inputs)

        return lax.fori_loop(0, n, substep, carry._replace(cursors=cursors))

    return reverse


def _map(node: MapNode, context: BuildContext, wants_p: bool) -> ReverseFunction:
    operator = context.problem.maps[node.operator]
    products = cast("AdjointMapOperator", operator).map_vjp
    writes = as_index(operator.writes)
    number = context.map_numbers[node.id]
    decides = list(context.decisions).index(node.id) if node.id in context.decisions else None

    def reverse(carry: ReverseCarry, interval: Interval, inputs: ReverseInputs) -> ReverseCarry:
        place = context.map_cursors + number, 0
        cursors = carry.cursors.at[place].add(-1)
        row = cursors[place]
        after = carry.cotangents
        made = call_operator(
            products,
            inputs.kept.states[number][row],
            inputs.p,
            interval.t0,
            interval.dt,
            inputs.segment.buffers,
            jnp.zeros(0, jnp.uint8) if decides is None else inputs.masks[decides][row],
            after.u[writes],
        )
        before = after._replace(
            u=after.u.at[writes].set(0.0) + made.u,
            p=after.p + made.p if wants_p else after.p,
            fault=first_failed(after.fault, made.fault),
        )
        return carry._replace(cotangents=before, cursors=cursors)

    return reverse


def _leaf(node: LeafNode | CoupledNode, context: BuildContext, wants_p: bool) -> ReverseFunction:
    """Return the reverse of a leaf: its steps, the last first, with the tape's sizes.

    A state that a step clipped passes no cotangent through. Those of the states that the leaf
    does not advance pass through the leaf unchanged, which is right only if its operators do
    not read them.
    """
    positions = context.positions(node)
    _refuse_outside_reads(node, context, positions)
    method = adjoint_method(node, context, positions, wants_p)
    operators = adjoint_operators(node, context)
    parts = tuple(as_index(np.searchsorted(positions, op.writes)) for op in operators)
    states = as_index(positions)
    size, dtype = context.problem.u0.size, context.problem.u0.dtype
    table_number, number = context.table_numbers[node.id], context.node_numbers[node.id]
    before_steps = None
    if isinstance(node, CoupledNode):
        before_steps = _initialization(node, context, wants_p)
    of_leaf = outside = None
    if context.integrand is not None:
        of_integral = context.integrand.gradient(size)
        of_leaf = of_integral[positions]
        outside = np.where(np.isin(np.arange(size), positions), 0.0, of_integral)

    def reverse(carry: ReverseCarry, interval: Interval, inputs: ReverseInputs) -> ReverseCarry:
        table = inputs.segment.tables[table_number]
        steps = table.steps[carry.cursors[table_number, 0] - 1]
        used = jnp.stack([jnp.int32(1), steps])
        cursors = carry.cursors.at[table_number].add(-used)
        first = cursors[table_number, 1]
        equations = AdjointEquations(
            operators=operators,
            parts=parts,
            states=states,
            model=jnp.zeros(size, dtype),
            p=inputs.p,
            forcing=inputs.segment.stage_forcing,
            wants_p=wants_p,
            integrand=None if of_leaf is None else jnp.asarray(of_leaf),
        )

        def step(done: jax.Array, state: tuple[Cotangents, LeafStep]) -> tuple:
            after, unsolved_in = state
            row = first + (steps - 1 - done)
            t, h = table.t[row], table.h[row]
            w = after.u
            if table.clip is not None and table.clipped is not None:
                entry = table.clip[row]
                clipped = jnp.unpackbits(table.clipped[entry], count=positions.size)
                w = jnp.where((entry >= 0) & (clipped != 0), 0.0, w)
            kept = jax.tree.map(lambda x: x[row], inputs.kept.steps[table_number])
            made = lax.cond(
                h != 0.0,  # a stop step too short to compute left the state as it was
                lambda: method.step(equations, kept, t, h, w),
                lambda: Cotangents(
                    w, jnp.zeros_like(after.p), no_document_fault(), jnp.int32(Unsolved.NONE)
                ),
            )
            unsolved = first_unsolved(after.fault, after.unsolved, made.unsolved)
            here = LeafStep(jnp.int32(number), t, h)
            unsolved_in = first_unsolved_in(after.unsolved, unsolved, here, unsolved_in)
            fault = first_failed(after.fault, made.fault)
            return Cotangents(made.u, after.p + made.p, fault, unsolved), unsolved_in

        after = carry.cotangents
        own = after._replace(u=after.u[states])
        before, unsolved_in = lax.fori_loop(0, steps, step, (own, carry.unsolved_in))
        u = after.u.at[states].set(before.u)
        if outside is not None and outside.any():
            u = u + interval.dt * outside
        carry = ReverseCarry(before._replace(u=u), cursors, unsolved_in)
        if before_steps is None:
            return carry
        if (part := inputs.segment.parts) is None:
            return before_steps(carry, interval, inputs)
        return lax.cond(
            part.continues,
            lambda carry: carry,
            lambda carry: before_steps(carry, interval, inputs),
            carry,
        )

    return reverse


def _initialization(
    node: CoupledNode, context: BuildContext, wants_p: bool
) -> ReverseFunction | None:
    """Return the reverse of the solve at the start of a node's invocations, or `None` for a node
    without unknowns (spec/adjoint.md §5.10).

    With g(y) = 0 the equations and y the model state after the solve, it solves
    -(dg/dz)ᵀ m = (cotangent of the unknowns z) and adds (dg/dy)ᵀ m to the cotangent of the
    state and (dg/dp)ᵀ m to that of the parameters. That of the unknowns becomes zero, because
    the solve only started from them.
    """
    if (solve := node.initialization) is None:
        return None
    if any(isinstance(action, ScaleParameter) for action in solve.method.recover):
        raise UnsupportedError(
            "the adjoint of an initialize that recovers with scale_param, which the tape does "
            "not say was used",
            node.id,
        )
    unknowns = context.positions(solve)
    linsolve = solve.method.linsolve
    if linsolve is None or linsolve.kind not in BLOCK_SOLVERS:
        linsolve = LinsolveSpec(kind="dense_lu")
    operators = tuple(context.problem.operators[name] for name in solve.operators)
    linearization = build_solve_linearization(solve, linsolve, context, operators)
    size, number = context.problem.u0.size, context.map_numbers[node.id]
    node_number = context.node_numbers[node.id]

    def reverse(carry: ReverseCarry, interval: Interval, inputs: ReverseInputs) -> ReverseCarry:
        place = context.map_cursors + number, 0
        cursors = carry.cursors.at[place].add(-1)
        u = inputs.kept.states[number][cursors[place]]
        after = carry.cotangents
        equations = AdjointEquations(
            operators=cast("tuple[AdjointOperator, ...]", operators),
            parts=tuple(as_index(np.searchsorted(unknowns, op.writes)) for op in operators),
            states=slice(0, size),
            model=u,
            p=inputs.p,
            forcing=inputs.segment.stage_forcing,
            wants_p=wants_p,
        )
        solve_transposed, matrix = transposed_solver(
            linearization, equations, u, interval.t0, jnp.float64(0.0)
        )
        m, missed = solve_transposed(after.u[unknowns])
        made = equations.vjp(u, interval.t0, m)
        fault = first_failed(after.fault, matrix.fault)
        unsolved = first_unsolved(after.fault, after.unsolved, matrix.unsolved)
        unsolved = first_unsolved(fault, unsolved, missed)
        before = Cotangents(
            (after.u + made.u).at[unknowns].set(0.0),
            after.p + made.p,
            first_failed(fault, made.fault),
            unsolved,
        )
        here = LeafStep(jnp.int32(node_number), interval.t0, jnp.float64(0.0))
        unsolved_in = first_unsolved_in(after.unsolved, unsolved, here, carry.unsolved_in)
        return ReverseCarry(before, cursors, unsolved_in)

    return reverse


def _refuse_outside_reads(node: StepOptions, context: BuildContext, positions: np.ndarray) -> None:
    for name in node.operators:
        reads = context.problem.operators[name].reads
        if positions.size < context.problem.u0.size and (
            reads is None or not np.isin(reads, positions).all()
        ):
            raise UnsupportedError(
                f"the adjoint of a leaf whose operator {name!r} may read states that the leaf "
                "does not advance",
                node.id,
            )
