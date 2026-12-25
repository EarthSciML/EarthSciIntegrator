"""The segment program: a loop over macro steps."""

import jax

from ..errors import UnsupportedError
from .carry import Carry, Interval, NodeFunction, SegmentInputs, SegmentProgram


def begin_segment(carry: Carry) -> Carry:
    """Return `carry` with everything that is counted per call at zero.

    These are `clock.done_in_segment`, `cursors`, `records.fill` and `records.full`.
    """
    raise UnsupportedError("the segment program")


def macro_interval(carry: Carry, inputs: SegmentInputs) -> Interval:
    """Return the interval of the next macro step."""
    raise UnsupportedError("the segment program")


def end_macro(carry: Carry, interval: Interval) -> Carry:
    """Return `carry` with its clock moved to the end of a macro step."""
    raise UnsupportedError("the segment program")


def commit(old: Carry, new: Carry) -> Carry:
    """Return the carry after a macro step was attempted.

    It is `new` when no fault occurred and every record fitted. Otherwise the macro step
    did not happen: it is `old`, with the status of `new`, `records.full` set when a
    record did not fit, and the record buffers of `new` with the counts of `old`, so that
    no buffer is copied.
    """
    raise UnsupportedError("the segment program")


def build_segment(root: NodeFunction) -> SegmentProgram:
    """Return the function that repeats the root node, not compiled.

    It stops after `inputs.macro_count` macro steps, at a fault, or when a record does not
    fit. The host tests them in the order fault, full record buffer, all steps done.
    """
    raise UnsupportedError("the segment program")


def compile_segment(
    segment: SegmentProgram,
    carry: Carry,
    inputs: SegmentInputs,
    *,
    device: jax.Device | None = None,
    disable_jit: bool = False,
) -> SegmentProgram:
    """Compile a segment for arguments of these shapes.

    The compiled program reuses the memory of the carry it is given, which the caller must
    not read again. With `disable_jit` the segment is returned to run uncompiled.
    """
    raise UnsupportedError("compiling the segment program")
