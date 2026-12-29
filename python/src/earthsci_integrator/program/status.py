"""The status word: how a program call went, in fixed-size integers and times.

A fault does not branch. Later nodes still run, on whatever values they get, and the
status keeps the first fault in execution order. Every loop also stops on a fault, and
the macro step that contains it is discarded.
"""

from enum import IntEnum
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..operators.interface import DocumentFault


class ReturnCode(IntEnum):
    """How a run ended. The names are those of spec/methods.md §12."""

    Success = 0
    MaxIters = 1
    DtLessThanMin = 2
    Unstable = 3
    DtNaN = 4
    ConvergenceFailure = 5
    InitialFailure = 6
    SolveFailure = 7
    DomainViolation = 8
    LocationFailure = 9
    Failure = 10
    """A check of a document failed. The specification calls this an error, not a code."""
    Unsupported = 11
    """The trajectory needs what this runtime does not implement: `Status.details` starts with a
    `switching.Obstacle` and the surfaces it is about. The host raises `UnsupportedError`."""


class Status(NamedTuple):
    """The first fault of a program call. Every field is a scalar unless noted.

    Numbers identify things by their load-time numbering, and -1 means "none".
    """

    code: jax.Array
    """int32: a `ReturnCode`. The other fields mean something only when it is not 0."""
    node: jax.Array
    """int32: `BuildContext.node_numbers`."""
    document: jax.Array
    """int32: the position in `Problem.documents`."""
    check: jax.Array
    """int32: the number of the failed check in the document."""
    unit: jax.Array
    """int64: the cell, shard or group, where the node has them."""
    element: jax.Array
    """int64: the state or the check's element."""
    details: jax.Array
    """int64[4]: the subscripts a document check reports."""
    macro_index: jax.Array
    """int64: the macro step in which the fault happened."""
    macro_t: jax.Array
    """f64: the start of that macro step."""
    node_t: jax.Array
    """f64: the end of the node's last accepted step, or the start of its interval."""


def no_fault() -> Status:
    """Return the status of a call that has met no fault."""
    none32, none64 = jnp.int32(-1), jnp.int64(-1)
    return Status(
        code=jnp.int32(ReturnCode.Success),
        node=none32,
        document=none32,
        check=none32,
        unit=none64,
        element=none64,
        details=jnp.zeros(4, jnp.int64),
        macro_index=none64,
        macro_t=jnp.float64(0.0),
        node_t=jnp.float64(0.0),
    )


def first_fault(
    status: Status,
    tripped: jax.Array,
    *,
    code: ReturnCode | jax.Array,
    node: int,
    macro_index: jax.Array,
    macro_t: jax.Array,
    node_t: jax.Array,
    document: int | jax.Array = -1,
    check: int | jax.Array = -1,
    unit: int | jax.Array = -1,
    element: int | jax.Array = -1,
    details: jax.Array | None = None,
) -> Status:
    """Return `status` with a fault recorded, if `tripped` and it holds none yet.

    Call it once per possible fault, in the order the specification tests them.
    """
    fault = Status(
        code=jnp.asarray(code, jnp.int32),
        node=jnp.int32(node),
        document=jnp.asarray(document, jnp.int32),
        check=jnp.asarray(check, jnp.int32),
        unit=jnp.asarray(unit, jnp.int64),
        element=jnp.asarray(element, jnp.int64),
        details=jnp.zeros(4, jnp.int64) if details is None else jnp.asarray(details, jnp.int64),
        macro_index=jnp.asarray(macro_index, jnp.int64),
        macro_t=jnp.asarray(macro_t, jnp.float64),
        node_t=jnp.asarray(node_t, jnp.float64),
    )
    take = jnp.logical_and(tripped, status.code == ReturnCode.Success)
    return jax.tree.map(lambda new, old: jnp.where(take, new, old), fault, status)


def first_document_fault(
    status: Status,
    fault: DocumentFault,
    *,
    node: int,
    macro_index: jax.Array,
    macro_t: jax.Array,
    node_t: jax.Array,
    unit: int | jax.Array = -1,
) -> Status:
    """Return `status` with the failed check of an operator call recorded, if any."""
    return first_fault(
        status,
        fault.check >= 0,
        code=ReturnCode.Failure,
        node=node,
        macro_index=macro_index,
        macro_t=macro_t,
        node_t=node_t,
        document=fault.document,
        check=fault.check,
        unit=unit,
        element=fault.element,
        details=fault.details,
    )
