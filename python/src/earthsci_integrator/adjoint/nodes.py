"""The reverse of each schedule node (spec/adjoint.md §5).

A reverse function takes the cotangents after an invocation of its node to those before it. The
nodes run in the opposite order of the run, so every cursor counts down from where the replay
left it.
"""

from dataclasses import replace
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..errors import UnsupportedError
from ..kernels.explicit import first_failed
from ..numerics import call_operator
from ..operators.interface import AdjointMapOperator, no_document_fault
from ..program.bindings import as_index
from ..program.carry import Interval, make_interval
from ..program.composite import compiles_children_once, run_visits, strang_visits
from ..program.context import BuildContext
from ..program.step_start import held_observeds
from ..schedule import (
    CoupledNode,
    EveryNode,
    LeafNode,
    MapNode,
    ScheduleNode,
    SequenceNode,
    SolveNode,
    SplitExplicitNode,
    StepOptions,
    StrangNode,
    SubcycleNode,
)
from .algebraic import reverse_initialization, reverse_solve
from .bindings import ReverseBinding
from .carry import LeafStep, ReverseCarry, ReverseFunction, ReverseInputs, first_unsolved_in
from .equations import AdjointEquations, Cotangents, Unsolved, Wanted, first_unsolved
from .steps import adjoint_method, adjoint_operators

_NOT_IMPLEMENTED = {
    EveryNode: "every",
    SplitExplicitNode: "split_explicit",
}


def build_reverse(node: ScheduleNode, context: BuildContext, wanted: Wanted) -> ReverseFunction:
    """Return the reverse of a node and everything below it.

    Raises `UnsupportedError`, naming the construct and the node, for what has no adjoint here.
    """
    if isinstance(node, StepOptions | MapNode | SolveNode):
        _refuse_options(node, context)
    match node:
        case LeafNode() | CoupledNode():
            return _leaf(node, context, wanted)
        case SequenceNode():
            return _sequence(node, context, wanted)
        case StrangNode():
            return _strang(node, context, wanted)
        case SubcycleNode():
            return _subcycle(node, context, wanted)
        case MapNode():
            return _map(node, context, wanted)
        case SolveNode():
            return reverse_solve(node, context, wanted)
        case _:
            raise UnsupportedError(
                f"the adjoint of the {_NOT_IMPLEMENTED[type(node)]} node", node.id
            )


def _refuse_options(node: StepOptions | MapNode | SolveNode, context: BuildContext) -> None:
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
    for option in ("uses_increment", "frozen", "freeze"):
        if getattr(node, option, None):
            raise UnsupportedError(f"the adjoint of the option {option}", node.id)
    if not isinstance(node, StepOptions):
        return
    if held_observeds(node, context):
        raise UnsupportedError("the adjoint of observeds held during a step", node.id)


def build_reverse_root(context: BuildContext, wanted: Wanted) -> ReverseFunction:
    """Return the reverse of the whole schedule over a macro step."""
    step = context.config.step
    return _staged(context.config.schedule, step.after, context, wanted)


def _staged(
    node: ScheduleNode, after: str | None, context: BuildContext, wanted: Wanted
) -> ReverseFunction:
    """Return the reverse of a node whose children up to `after` ran before the size of its
    interval was known (`composite.Staged`)."""
    if after is None:
        return build_reverse(node, context, wanted)
    assert isinstance(node, SequenceNode)  # checked where the configuration is read
    functions = [build_reverse(child, context, wanted) for child in node.children]
    first = [child.id for child in node.children].index(after) + 1

    def reverse(carry: ReverseCarry, interval: Interval, inputs: ReverseInputs) -> ReverseCarry:
        for function in reversed(functions[first:]):
            carry = function(carry, interval, inputs)
        # As in the run, their interval has no length.
        at_start = make_interval(interval.t0, interval.t0)
        for function in reversed(functions[:first]):
            carry = function(carry, at_start, inputs)
        return carry

    return reverse


def _sequence(node: SequenceNode, context: BuildContext, wanted: Wanted) -> ReverseFunction:
    functions = [build_reverse(child, context, wanted) for child in node.children]

    def reverse(carry: ReverseCarry, interval: Interval, inputs: ReverseInputs) -> ReverseCarry:
        for function in reversed(functions):
            carry = function(carry, interval, inputs)
        return carry

    return reverse


def _strang(node: StrangNode, context: BuildContext, wanted: Wanted) -> ReverseFunction:
    functions = [build_reverse(child, context, wanted) for child in node.children]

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


def _subcycle(node: SubcycleNode, context: BuildContext, wanted: Wanted) -> ReverseFunction:
    """Return the reverse of a subcycle, of a given number of substeps or of those of the tape."""
    for option in ("group", "tolerance"):
        if getattr(node, option):
            raise UnsupportedError(
                f"unsupported_subcycle_adjoint: the adjoint of a subcycle with {option}", node.id
            )
    function = _staged(node.child, node.after, context, wanted)
    table_number = len(context.table_numbers) + context.subcycle_numbers[node.id]

    def reverse(carry: ReverseCarry, interval: Interval, inputs: ReverseInputs) -> ReverseCarry:
        table = inputs.segment.tables[table_number]
        starts = table.t
        chosen = table.steps[carry.cursors[table_number, 0] - 1]
        n = chosen if node.n is None else jnp.int32(node.n)
        used = jnp.stack([jnp.int32(1), n])
        cursors = carry.cursors.at[table_number].add(-used)
        first = cursors[table_number, 1]

        def substep(done: jax.Array, carry: ReverseCarry) -> ReverseCarry:
            row = first + (n - 1 - done)
            end = jnp.where(done == 0, interval.t1, starts[row + 1])
            return function(carry, make_interval(starts[row], end, interval.macro_dt), inputs)

        return lax.fori_loop(0, node.n or n, substep, carry._replace(cursors=cursors))

    return reverse


def _map(node: MapNode, context: BuildContext, wanted: Wanted) -> ReverseFunction:
    if wanted.windows:
        raise UnsupportedError(
            f"the adjoint of map operator {node.operator!r} in a gradient with respect to data",
            node.id,
        )
    operator = context.problem.maps[node.operator]
    products = cast("AdjointMapOperator", operator).map_vjp
    binding = ReverseBinding.of(node, context)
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
            binding.parameters(inputs.p, interval, interval.dt),
            interval.t0,
            interval.dt,
            inputs.segment.buffers,
            jnp.zeros(0, jnp.uint8) if decides is None else inputs.masks[decides][row],
            after.u[writes],
        )
        before = after._replace(
            u=after.u.at[writes].set(0.0) + made.u,
            p=after.p + binding.of_run(made.p) if wanted.parameters else after.p,
            fault=first_failed(after.fault, made.fault),
        )
        return carry._replace(cotangents=before, cursors=cursors)

    return reverse


def _leaf(node: LeafNode | CoupledNode, context: BuildContext, wanted: Wanted) -> ReverseFunction:
    """Return the reverse of a leaf: its steps, the last first, with the tape's sizes.

    A state that a step clipped passes no cotangent through. Those of the states that the leaf
    does not advance pass through the leaf unchanged, which is right only if its operators do
    not read them.
    """
    positions = context.positions(node)
    _refuse_outside_reads(node, context, positions)
    method = adjoint_method(node, context, positions, wanted)
    operators = adjoint_operators(node, context)
    parts = tuple(as_index(np.searchsorted(positions, op.writes)) for op in operators)
    states = as_index(positions)
    size, dtype = context.problem.u0.size, context.problem.u0.dtype
    table_number, number = context.table_numbers[node.id], context.node_numbers[node.id]
    binding = ReverseBinding.of(node, context)
    before_steps = None
    if isinstance(node, CoupledNode):
        before_steps = reverse_initialization(node, context, wanted)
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
            wanted=wanted,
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
            own = replace(equations, p=binding.parameters(inputs.p, interval, h))
            made = lax.cond(
                h != 0.0,  # a stop step too short to compute left the state as it was
                lambda: method.step(own, kept, t, h, w),
                lambda: Cotangents(w, wanted.none, no_document_fault(), jnp.int32(Unsolved.NONE)),
            )
            unsolved = first_unsolved(after.fault, after.unsolved, made.unsolved)
            here = LeafStep(jnp.int32(number), t, h)
            unsolved_in = first_unsolved_in(after.unsolved, unsolved, here, unsolved_in)
            fault = first_failed(after.fault, made.fault)
            of_parameters = after.p + binding.of_run(made.p)
            return Cotangents(made.u, of_parameters, fault, unsolved), unsolved_in

        after = carry.cotangents
        own = after._replace(u=after.u[states])
        before, unsolved_in = lax.fori_loop(0, steps, step, (own, carry.unsolved_in))
        u = after.u.at[states].set(before.u)
        if outside is not None and outside.any():
            u = u + (interval.t1 - interval.t0) * outside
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
