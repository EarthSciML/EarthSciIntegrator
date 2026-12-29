"""The start of a `coupled` node's invocation, which makes its unknowns consistent.

A `coupled` node with algebraic operators integrates M y' = F(y, t) over its states and its
unknowns, where M is the identity without the rows of the unknowns (spec/methods.md §14). The
rows are `BuildContext.algebraic_rows`, and the steps are those of a leaf.
"""

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import jax.numpy as jnp
import numpy as np

from ..errors import ConfigError
from ..kernels.newton import Stage
from ..problem import Problem
from ..schedule import CoupledNode, MacroStep, Picard, Relax
from .bindings import as_index, bind_parameters
from .carry import Carry, Interval, Local, SegmentInputs, with_kept_state
from .context import BuildContext
from .linearization import BLOCK_SOLVERS, initialization_derivative
from .solve_attempts import Invocation, keeps_jacobian_through_subcycle
from .status import ReturnCode, first_document_fault, first_fault

METHODS = ("Rodas3", "Rodas4", "Rodas5P", "TRBDF2", "Kvaerno3", "Kvaerno4")
"""The methods that integrate algebraic equations (spec/run-config.md §4.3)."""

FROZEN_OF_COUPLED = "frozen of a coupled node"
UNKNOWNS_WITHOUT_MACRO_STEP = (
    "a step without dt or limits of a coupled node with algebraic operators (the specification "
    "does not say whether each of its steps makes the unknowns consistent)"
)
"""What a node with this construct is refused with. See `takes_the_macro_steps`."""
GMRES_OF_COUPLED = "linsolve 'gmres' of a coupled node"

type Initialization = Callable[[Carry, Local, Interval, SegmentInputs], Carry]


def takes_the_macro_steps(node: CoupledNode, step: MacroStep) -> bool:
    """Whether the node has unknowns and its own steps are the macro steps (spec/run-config.md §5)."""
    return node.initialization is not None and step.dt is None and not step.limits


def solved_by_gmres(node: CoupledNode) -> bool:
    """Whether the node's steps would solve by `gmres`, which is not among the solvers of
    spec/methods.md §14.5."""
    return node.linsolve is not None and node.linsolve.kind == "gmres"


def check_coupled(node: CoupledNode, problem: Problem) -> None:
    """Raise `ConfigError` for a node with algebraic operators that the specification refuses
    (spec/run-config.md §4.3)."""
    if (solve := node.initialization) is None:
        return

    def refuse(code: str, message: str) -> ConfigError:
        return ConfigError(f"schedule node {node.id!r}: {code}: {message}")

    if node.alg not in METHODS or node.imex is not None:
        what = "imex" if node.alg in METHODS else f"alg {node.alg!r}"
        raise refuse(
            "dae_method_invalid",
            f"algebraic operators need one of {', '.join(METHODS)}, not {what}",
        )
    if isinstance(solve.method.iteration, Relax):
        raise refuse("solve_relax_invalid", "relax is a method of a solve node alone")
    if keeps_jacobian_through_subcycle(solve):
        raise refuse(
            "solve_chord_invalid",
            "newton.chord 'subcycle' is an option of a solve node inside a subcycle alone",
        )
    for name in solve.operators:
        for unknown, limits in problem.algebraic[name].bounds.items():
            if limits != (None, None):
                raise refuse("unsupported_dae_bounds", f"the unknown {unknown!r} has a bound")
    if solve.method.scale:
        writes = [problem.operators[name].writes for name in solve.operators]
        unknowns = {
            state.name
            for state in problem.layout.variables
            if any(state.offset in positions for positions in writes)
        }
        for name in solve.method.scale:
            if name not in unknowns:
                raise refuse("name_wrong_kind", f"initialize.scale key {name!r} is not an unknown")
    if not solve.solved_with:
        return
    method = solve.method
    needs = {
        "picard": isinstance(method.iteration, Picard),
        "converged.rel_change": method.converged.rel_change is not None,
        "a scale that names a variable": any(isinstance(x, str) for x in method.scale.values()),
        "a block linsolve": method.linsolve is not None and method.linsolve.kind in BLOCK_SOLVERS,
    }
    for what, present in needs.items():
        if present:
            raise refuse(
                "unsupported_dae_initialize",
                f"initialize has {what}, and the node has more than one algebraic operator",
            )


def build_initialization(node: CoupledNode, context: BuildContext) -> Initialization | None:
    """Return the function that solves a node's algebraic equations for its unknowns, with its
    states as they are, or `None` for a node without unknowns.

    It starts from the unknowns that the invocation is handed. If it finds none it ends the run
    with `ReturnCode.InitialFailure`.
    """
    if (solve := node.initialization) is None:
        return None
    check_coupled(node, context.problem)
    invocation = Invocation.of(solve, context)
    unknowns = as_index(context.positions(solve))
    bind = bind_parameters(node, context)
    number = len(context.solves) + [each.id for each in context.initializations].index(node.id)
    node_number = context.node_numbers[node.id]

    def initialize(carry: Carry, local: Local, interval: Interval, inputs: SegmentInputs) -> Carry:
        # There is no step yet to which a parameter could be bound.
        p = bind(carry.p, local, interval, None)
        ready = carry.status.code == ReturnCode.Success
        solved = invocation.solve(
            carry.u, p, interval.t0, inputs.buffers, carry.warm[number], ready
        )
        if (correct := context.options.correct_stages) is not None:
            # The equations 0 = g(z), written as those of a stage.
            one, nothing = jnp.float64(1.0), jnp.zeros(context.positions(solve).size)
            stage = Stage(nothing, 1.0, interval.t0, one, one, jnp.zeros_like)
            f = invocation.residual(carry.u, p, interval.t0, inputs.buffers)
            formed = initialization_derivative(solve, context, invocation.operators)
            linear = formed.at_step(
                lambda z: carry.u.at[unknowns].set(z.astype(carry.u.dtype)),
                p,
                inputs.stage_forcing,
            )
            linear = replace(linear, algebraic=np.ones(nothing.size, dtype=bool))
            solved = solved._replace(z=correct(f, linear, stage, solved.z))
        where: dict[str, Any] = {
            "node": node_number,
            "macro_index": carry.clock.macro_index,
            "macro_t": carry.clock.t,
            "node_t": interval.t0,
        }
        status = first_document_fault(carry.status, solved.fault, **where)
        status = first_fault(
            status,
            ~solved.converged,
            code=ReturnCode.InitialFailure,
            element=solved.element,
            details=jnp.zeros(4, jnp.int64).at[0].set(solved.invalid),
            **where,
        )
        z = jnp.where(
            status.code == ReturnCode.Success, solved.z.astype(carry.u.dtype), carry.u[unknowns]
        )
        # spec/profile.md §3.3 counts neither of these for an initialization.
        work = solved.work._replace(jacobians=jnp.int64(0), factorizations=jnp.int64(0))
        carry = carry._replace(
            u=carry.u.at[unknowns].set(z),
            status=status,
            counts=carry.counts.with_solve(number, work),
        )
        if (kept := context.map_numbers.get(node.id)) is not None:
            carry = with_kept_state(carry, kept, context)
        return carry

    return initialize
