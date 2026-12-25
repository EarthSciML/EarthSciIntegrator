"""The invocation of a leaf: its states, its steps and their records."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..errors import UnsupportedError
from ..kernels.explicit import butcher_step, first_failed, shu_osher_step
from ..kernels.rosenbrock import rosenbrock_step
from ..numerics import call_operator
from ..operators.interface import DocumentFault, Evaluation, Forcing, no_document_fault
from ..schedule import LeafNode, PrecisionRoles
from ..tableau import tableau
from .bindings import as_index, bind_parameters
from .carry import Carry, Interval, Local, NodeFunction, SegmentInputs
from .context import BuildContext
from .linearization import build_linearization
from .records import Records, write_sample
from .status import ReturnCode, Status, first_document_fault, first_fault


class _Progress(NamedTuple):
    """What the loop over an invocation's steps carries."""

    done: jax.Array
    """int32: the steps taken."""
    u: jax.Array
    """The leaf's states."""
    records: Records
    status: Status


def build_leaf(node: LeafNode, context: BuildContext) -> NodeFunction:
    """Return the function of a `leaf` node.

    It gathers the states the leaf's operators write, takes the steps of the invocation
    and scatters the result into the model state. A leaf in `context.table_numbers`
    takes its steps from its table and advances its cursors, stores the samples the table
    asks for, and reports a state that is not finite, or a matrix that cannot be factored,
    as `ReturnCode.Unstable`.

    After a fault the leaf's states are those of the step that failed. They mean nothing,
    because the macro step is discarded.
    """
    _refuse_unsupported(node, context)
    tab = tableau(node.alg)
    take_step = butcher_step if tab.form == "butcher" else shu_osher_step
    stage_loop = context.options.compile_size == "loop"
    operators = [context.problem.operators[name] for name in node.operators]
    positions = np.unique(np.concatenate([operator.writes for operator in operators]))
    states = as_index(positions)
    linearization = None
    if tab.family == "rosenbrock":
        linearization = build_linearization(node, context, positions)
    parts = [as_index(np.searchsorted(positions, operator.writes)) for operator in operators]
    bind = bind_parameters(node, context)
    table_number = context.table_numbers[node.id]
    node_number = context.node_numbers[node.id]
    max_steps = node.control.maxiters

    def rhs(model: jax.Array, p: jax.Array, t: jax.Array, forcing: Forcing) -> Evaluation:
        """Return the sum of the operators at the leaf's states."""
        value = jnp.zeros(positions.size, model.dtype)
        fault = no_document_fault()
        for operator, part in zip(operators, parts, strict=True):
            evaluation = call_operator(operator.rhs, model, p, t, forcing)
            value = value.at[part].add(evaluation.value)
            fault = first_failed(fault, evaluation.fault)
        return Evaluation(value, fault)

    def advance(
        carry: Carry, local: Local, interval: Interval, inputs: SegmentInputs
    ) -> tuple[Carry, Local]:
        forcing = inputs.forcing.current
        if forcing:
            raise UnsupportedError("operators that read data", node.id)
        table = inputs.tables[table_number]
        invocation, first_row = carry.cursors[table_number]
        steps = table.steps[invocation]
        allowed = steps if max_steps is None else jnp.minimum(steps, max_steps)

        def keep_going(progress: _Progress) -> jax.Array:
            return (progress.done < allowed) & (progress.status.code == ReturnCode.Success)

        def step(progress: _Progress) -> _Progress:
            row = first_row + progress.done
            t, h = table.t[row], table.h[row]
            p = bind(carry.p, local, interval, h)

            def place(u: jax.Array) -> jax.Array:
                return carry.u.at[states].set(u)

            def computed(u: jax.Array) -> tuple[jax.Array, DocumentFault, jax.Array]:
                def f(stage_u: jax.Array, stage_t: jax.Array) -> Evaluation:
                    return rhs(place(stage_u), p, stage_t, forcing)

                if linearization is not None:
                    linear = linearization.at_step(place, p, forcing)
                    made = rosenbrock_step(tab, f, linear, u, t, h, stage_loop=stage_loop)
                    return made.u, made.fault, made.finite & made.usable
                result = take_step(tab, f, u, table.stage_t[row], h, stage_loop=stage_loop)
                return result.u, result.fault, result.finite

            def too_short(u: jax.Array) -> tuple[jax.Array, DocumentFault, jax.Array]:
                return u, no_document_fault(), jnp.bool_(True)

            u, fault, finite = lax.cond(h == 0.0, too_short, computed, progress.u)
            # A failed check comes before the code of the step it happened in.
            status = first_document_fault(
                progress.status,
                fault,
                node=node_number,
                macro_index=carry.clock.macro_index,
                macro_t=carry.clock.t,
                node_t=t,
            )
            status = first_fault(
                status,
                ~finite,
                code=ReturnCode.Unstable,
                node=node_number,
                macro_index=carry.clock.macro_index,
                macro_t=carry.clock.t,
                node_t=t,
            )
            slot = table.sample[row]
            records = lax.cond(
                slot >= 0,
                lambda records: write_sample(records, slot, carry.u.at[states].set(u)),
                lambda records: records,
                progress.records,
            )
            return _Progress(progress.done + 1, u, records, status)

        start = _Progress(jnp.int32(0), carry.u[states], carry.records, carry.status)
        end = lax.while_loop(keep_going, step, start)
        status = end.status
        if max_steps is not None:
            status = first_fault(
                status,
                steps > max_steps,
                code=ReturnCode.MaxIters,
                node=node_number,
                macro_index=carry.clock.macro_index,
                macro_t=carry.clock.t,
                node_t=table.t[first_row + end.done],
            )
        advanced = carry._replace(
            u=carry.u.at[states].set(end.u),
            cursors=carry.cursors.at[table_number].add(jnp.stack([jnp.int32(1), steps])),
            records=end.records,
            status=status,
        )
        return advanced, local

    return advance


def _refuse_unsupported(node: LeafNode, context: BuildContext) -> None:
    """Raise `UnsupportedError` for the first option of a leaf that is not implemented.

    A `dt_scope` is no such option: with steps from a table, every cell takes the same.
    """
    precision = context.config.precision
    refused = {
        f"alg {node.alg!r}": (tableau(node.alg).family not in ("explicit_rk", "rosenbrock")),
        "a leaf that chooses its own steps": node.is_adaptive,
        "a leaf whose interval depends on the state": node.id not in context.table_numbers,
        "the leaf option frozen": bool(node.frozen),
        "the leaf option freeze": bool(node.freeze),
        "the leaf option domain": bool(node.domain.nonnegative),
        "a precision other than f64": any(
            precision.get(name, PrecisionRoles()) != PrecisionRoles()
            for name in ("default", node.id, *node.operators)
        ),
    }
    for construct, present in refused.items():
        if present:
            raise UnsupportedError(construct, node.id)
