"""The reverse of a solve of algebraic equations, by the implicit function theorem
(spec/adjoint.md §4.6 and §5.10).

The solve is that of a `solve` node, or the one at the start of an invocation of a `coupled` node.
How it found its solution does not matter: the derivative is that of the solution itself.
"""

from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np

from ..errors import UnsupportedError
from ..kernels.explicit import first_failed
from ..numerics import call_operator
from ..operators.interface import AdjointObserveds, AdjointOperator
from ..program.bindings import as_index
from ..program.carry import Interval
from ..program.context import BuildContext
from ..program.forcing import ForcingEpochs
from ..program.linearization import (
    BLOCK_SOLVERS,
    build_solve_linearization,
    initialization_derivative,
)
from ..program.solve_attempts import Invocation, Quantity
from ..program.solve_node import active_sets, recovery_scaling
from ..schedule import CoupledNode, LinsolveSpec, Relax, ScaleParameter, SolveNode
from .bindings import ReverseBinding
from .carry import LeafStep, ReverseCarry, ReverseFunction, ReverseInputs, first_unsolved_in
from .equations import AdjointEquations, Cotangents, Wanted, first_unsolved
from .rosenbrock import transposed_solver

type _TransposedSolve = Callable[..., tuple[Cotangents, Cotangents]]


def _transposed_solve(
    solve: SolveNode, context: BuildContext, wanted: Wanted, *, holds_unknowns: bool
) -> _TransposedSolve:
    """Return the reverse of a solve at its solution.

    With 0 = g(y) the equations, y the model state after the solve and z the unknowns, it solves
    -(dg/dz)ᵀ m = (cotangent of z), and adds (dg/dy)ᵀ m to the cotangent of the state and
    (dg/dp)ᵀ m to that of the parameters. The rows of the unknowns that are `held` at a bound are
    those of the identity, so their m is the cotangent of the bound, and their equations have no
    part. The cotangent of the unknowns becomes zero, because the solve only started from them.

    The first of its results has the cotangent of the state and what is added to that of the
    parameters. The second has m, and what failed before the products.
    """
    unknowns = context.positions(solve)
    operators = tuple(context.problem.operators[name] for name in solve.operators)
    if holds_unknowns:
        # The rows of the held unknowns are changed in the blocks of the matrix.
        linsolve = solve.method.linsolve
        if linsolve is None or linsolve.kind not in BLOCK_SOLVERS:
            linsolve = LinsolveSpec(kind="dense_lu")
        linearization = build_solve_linearization(solve, linsolve, context, operators)
    else:
        linearization = initialization_derivative(solve, context, operators)
    size = context.problem.u0.size

    def take(
        w: jax.Array,
        u: jax.Array,
        p: jax.Array,
        t: jax.Array,
        forcing: ForcingEpochs,
        held: jax.Array | None = None,
    ) -> tuple[Cotangents, Cotangents]:
        equations = AdjointEquations(
            operators=cast("tuple[AdjointOperator, ...]", operators),
            parts=tuple(as_index(np.searchsorted(unknowns, op.writes)) for op in operators),
            states=slice(0, size),
            model=u,
            p=p,
            forcing=forcing,
            wanted=replace(wanted, windows=()),
        )
        solve_transposed, matrix = transposed_solver(
            linearization, equations, u, t, jnp.float64(0.0), held=held
        )
        m, missed = solve_transposed(w[as_index(unknowns)])
        unsolved = first_unsolved(matrix.fault, matrix.unsolved, missed)
        made = equations.vjp(u, t, m if held is None else jnp.where(held, 0.0, m))
        before = (w + made.u).at[as_index(unknowns)].set(0.0)
        return made._replace(u=before), Cotangents(m, matrix.p, matrix.fault, unsolved)

    return take


def _after_solve(
    carry: ReverseCarry,
    here: LeafStep,
    cursors: jax.Array,
    before: Cotangents,
    solved: Cotangents,
) -> ReverseCarry:
    """Return the carry before a solve. `before` and `solved` are what `_transposed_solve` made."""
    after = carry.cotangents
    unsolved = first_unsolved(after.fault, after.unsolved, solved.unsolved)
    fault = first_failed(first_failed(after.fault, solved.fault), before.fault)
    return ReverseCarry(
        Cotangents(before.u, after.p.at[: before.p.size].add(before.p), fault, unsolved),
        cursors,
        first_unsolved_in(after.unsolved, unsolved, here, carry.unsolved_in),
    )


def reverse_initialization(
    node: CoupledNode, context: BuildContext, wanted: Wanted
) -> ReverseFunction | None:
    """Return the reverse of the solve at the start of a node's invocations, or `None` for a node
    without unknowns."""
    if (solve := node.initialization) is None:
        return None
    if any(isinstance(action, ScaleParameter) for action in solve.method.recover):
        raise UnsupportedError(
            "the adjoint of an initialize that recovers with scale_param, which the tape does "
            "not say was used",
            node.id,
        )
    take = _transposed_solve(solve, context, wanted, holds_unknowns=False)
    binding = ReverseBinding.of(node, context)
    place = context.map_cursors + context.map_numbers[node.id], 0
    number, node_number = context.map_numbers[node.id], context.node_numbers[node.id]

    def reverse(carry: ReverseCarry, interval: Interval, inputs: ReverseInputs) -> ReverseCarry:
        cursors = carry.cursors.at[place].add(-1)
        u = inputs.kept.states[number][cursors[place]]
        before, solved = take(
            carry.cotangents.u,
            u,
            binding.parameters(inputs.p, interval, None),
            interval.t0,
            inputs.segment.stage_forcing,
        )
        here = LeafStep(jnp.int32(node_number), interval.t0, jnp.float64(0.0))
        before = before._replace(p=binding.of_run(before.p))
        return _after_solve(carry, here, cursors, before, solved)

    return reverse


def reverse_solve(node: SolveNode, context: BuildContext, wanted: Wanted) -> ReverseFunction:
    """Return the reverse of a `solve` node, with the unknowns that the tape has at a bound.

    The equations and the bounds are those at the parameters that the recorded recovery actions
    scaled. What a bound names gets the cotangent of the unknowns that it holds.
    """
    if isinstance(node.method.iteration, Relax):
        # Its solution depends on where the relaxation started.
        raise UnsupportedError("the adjoint of a solve by the method relax", node.id)
    invocation = Invocation.of(node, context)
    equations = invocation.equations
    if equations.invariant is not None:
        raise UnsupportedError("the adjoint of observeds that a solve evaluates once", node.id)
    _require_products(node, context, wanted)
    of_bounds = {name for each in (invocation.lower, invocation.upper) for name in each.names()}
    observeds = equations.observeds
    if of_bounds and not hasattr(observeds, "vjp_p"):
        raise UnsupportedError(
            f"the adjoint of a solve whose bounds are the observeds {sorted(of_bounds)}, without "
            "their products",
            node.id,
        )
    sizes = {} if observeds is None else observeds.sizes
    take = _transposed_solve(node, context, wanted, holds_unknowns=True)
    binding, scaling = ReverseBinding.of(node, context), recovery_scaling(node, context)
    unknowns = as_index(context.positions(node))
    size = context.positions(node).size
    kept, solution = context.map_numbers[node.id], context.solve_numbers[node.id]
    of_state, of_solution = (context.map_cursors + kept, 0), (context.solve_cursors + solution, 0)
    node_number = context.node_numbers[node.id]

    def reverse(carry: ReverseCarry, interval: Interval, inputs: ReverseInputs) -> ReverseCarry:
        cursors = carry.cursors.at[of_state].add(-1).at[of_solution].add(-1)
        row = cursors[of_solution]
        table = jax.tree.map(lambda x: x[row], inputs.segment.solutions[solution])
        u = inputs.kept.states[kept][cursors[of_state]].at[unknowns].set(table.z)
        p = binding.parameters(inputs.p, interval, interval.dt)
        p, scales = scaling(p, table.actions)
        lower, upper = active_sets(table.active, size)
        t, forcing = interval.t0, inputs.segment.stage_forcing
        before, solved = take(carry.cotangents.u, u, p, t, forcing, lower | upper)
        of_parameters, fault = before.p, before.fault
        if wanted.parameters:
            by_observed: dict[str, jax.Array] = {}
            for bound, held in ((invocation.lower, lower), (invocation.upper, upper)):
                w = jnp.where(held, solved.u, 0.0)
                of_parameters = of_parameters + _of_bounds(bound, w, p.size, sizes, by_observed)
            if by_observed:
                product = cast(AdjointObserveds, observeds).vjp_p
                made = call_operator(product, u, p, *forcing.at(t), by_observed)
                of_parameters = of_parameters + made.value
                fault = first_failed(fault, made.fault)
        before = before._replace(p=binding.of_run(of_parameters * scales), fault=fault)
        here = LeafStep(jnp.int32(node_number), t, jnp.float64(0.0))
        return _after_solve(carry, here, cursors, before, solved)

    return reverse


def _of_bounds(
    bound: Quantity,
    w: jax.Array,
    parameters: int,
    sizes: Mapping[str, int],
    by_observed: dict[str, jax.Array],
) -> jax.Array:
    """Return the cotangents of the parameters that are bounds, for the cotangent `w` of the
    bound of each unknown, and add those of the observeds that are bounds to `by_observed`.

    `sizes` are those of the observeds. An array parameter that is none of the run's is a constant.
    """
    result, start = jnp.zeros(parameters), 0
    for size, source in bound.parts:
        own, start = w[start : start + size], start + size
        if isinstance(source, slice):
            # One element can be the bound of all of a state's.
            result = result.at[source].add(own if source.stop - source.start == size else own.sum())
        elif not isinstance(source, str):
            continue
        elif source in bound.parameters:
            result = result.at[bound.parameters[source]].add(jnp.sum(own))
        else:
            own = own if sizes[source] == size else jnp.sum(own)[None]
            by_observed[source] = by_observed.get(source, 0.0) + own
    return result


def _require_products(node: SolveNode, context: BuildContext, wanted: Wanted) -> None:
    for name in node.operators:
        operator = context.problem.operators[name]
        if wanted.read_by(operator):
            raise UnsupportedError(
                f"the adjoint with respect to data that the solve of operator {name!r} reads",
                node.id,
            )
        for product in ("vjp_u", "vjp_p") if wanted.parameters else ("vjp_u",):
            if not hasattr(operator, product):
                raise UnsupportedError(
                    f"the adjoint of operator {name!r}, which has no {product}", node.id
                )
