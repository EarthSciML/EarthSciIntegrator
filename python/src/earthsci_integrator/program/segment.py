"""The segment program: a loop over macro steps."""

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from ..problem import Rounding
from .carry import (
    Boundary,
    Carry,
    Interval,
    Local,
    MacroParts,
    MacroStepFunction,
    NodeFunction,
    SegmentInputs,
    SegmentProgram,
    make_interval,
)
from .records import write_checkpoint
from .status import ReturnCode


def begin_segment(carry: Carry) -> Carry:
    """Return `carry` with everything that is counted per call at zero.

    These are `clock.done_in_segment`, `cursors`, `invocations`, and the counts and the
    flag of `records`.
    """
    records = carry.records
    return carry._replace(
        clock=carry.clock._replace(done_in_segment=jnp.zeros_like(carry.clock.done_in_segment)),
        cursors=jnp.zeros_like(carry.cursors),
        invocations=jnp.zeros_like(carry.invocations),
        records=records._replace(
            fill=jnp.zeros_like(records.fill),
            needed=jnp.zeros_like(records.needed),
            full=jnp.zeros_like(records.full),
            groups=jax.tree.map(lambda rows: jnp.full_like(rows, -1), records.groups),
        ),
    )


def macro_interval(inputs: SegmentInputs, row: jax.Array) -> Interval:
    """Return the interval of a macro step of a call, or of a part of one."""
    interval = make_interval(inputs.macro_t0[row], inputs.macro_t1[row])
    if inputs.parts is None:
        return interval
    macro_dt = inputs.parts.macro_dt[row]
    return interval._replace(dt=macro_dt, macro_dt=macro_dt)


def end_macro(carry: Carry, interval: Interval, parts: MacroParts | None = None) -> Carry:
    """Return `carry` with its clock moved to the end of a macro step, or of a part of one."""
    clock = carry.clock
    completed = 1 if parts is None else parts.ends[clock.done_in_segment]
    return carry._replace(
        clock=clock._replace(
            macro_index=clock.macro_index + completed,
            t=interval.t1,
            done_in_segment=clock.done_in_segment + 1,
        )
    )


def commit(old: Carry, new: Carry) -> Carry:
    """Return the carry after a macro step was attempted.

    It is `new` when no fault occurred and every record fitted. Otherwise the macro step
    did not happen: it is `old`, with the status of `new`, `records.full` set when a
    record did not fit, and the record buffers of `new` with the counts of `old`, so that
    no buffer is copied. `records.needed` still counts the discarded records.
    """
    happened = (new.status.code == ReturnCode.Success) & ~new.records.full
    # The buffers are left out of the choice between the two.
    unbuffered = old._replace(status=new.status, records=new.records)
    kept = jax.tree.map(
        lambda after, before: after if after is before else jnp.where(happened, after, before),
        new,
        unbuffered,
    )
    fill = jnp.where(happened, new.records.fill, old.records.fill)
    return kept._replace(records=new.records._replace(fill=fill))


def with_host_bounds(root: NodeFunction) -> MacroStepFunction:
    """Return the function that runs the root node over the macro steps the host gives."""

    def advance(carry: Carry, inputs: SegmentInputs) -> tuple[Carry, Interval]:
        interval = macro_interval(inputs, carry.clock.done_in_segment)
        carry, _ = root(carry, Local(), interval, inputs)
        return carry, interval

    return advance


def build_segment(root: NodeFunction) -> SegmentProgram:
    """Return the function that repeats the root node over the macro steps the host gives."""
    return repeat_macro_step(with_host_bounds(root))


def repeat_macro_step(take: MacroStepFunction) -> SegmentProgram:
    """Return the function that repeats a macro step, not compiled.

    It stops after `inputs.macro_count` macro steps, at the time `inputs.until`, at a fault, or
    when a record does not fit. The host tests them in the order fault, full record buffer, all
    steps done.
    """

    def segment(carry: Carry, inputs: SegmentInputs) -> Carry:
        def keep_going(carry: Carry) -> jax.Array:
            more = (
                (carry.clock.done_in_segment < inputs.macro_count)
                & (carry.status.code == ReturnCode.Success)
                & ~carry.records.full
            )
            # The time is that of a stop, bit for bit, when it reaches one.
            return more if inputs.until is None else more & (carry.clock.t < inputs.until)

        def macro_step(carry: Carry) -> Carry:
            attempted, interval = take(carry, inputs)
            after = commit(carry, end_macro(attempted, interval, inputs.parts))
            if inputs.checkpoint_slot is None:
                return after
            row = carry.clock.done_in_segment
            happened = after.clock.done_in_segment > row
            slot = jnp.where(happened, inputs.checkpoint_slot[row], -1)
            return after._replace(records=write_checkpoint(after.records, slot, Boundary.of(after)))

        return lax.while_loop(keep_going, macro_step, begin_segment(carry))

    return segment


_COMPILER_OPTIONS: dict[Rounding, dict[str, str | bool]] = {
    "fast": {},
    "reproducible": {"xla_disable_hlo_passes": "small-while-loop-hoisting"},
}
"""What the compiler is told for each `RunOptions.rounding`.

On the CPU the pass compiles a loop over small arrays, with everything in it, as one
function. Which multiplications and additions of a step are then fused, and so how they are
rounded, depends on what else the loop does. Without the pass a step is the same machine code
in a run and in its replay."""


def compiler_options(platform: str, rounding: Rounding) -> dict[str, str | bool]:
    """Return what the compiler is told for a program on a kind of device.

    A program must give the same bits each time it runs (spec/device.md §15). On a GPU the
    compiler may add the terms of a scatter in the order its threads reach them, and may choose
    kernels by timing them, so that a resumed run's program is another one. There it is told to
    do neither.
    """
    repeatable = {"xla_gpu_exclude_nondeterministic_ops": True} if platform == "gpu" else {}
    return _COMPILER_OPTIONS[rounding] | repeatable


def compile_segment[C, I](
    segment: Callable[[C, I], C],
    carry: C,
    inputs: I,
    *,
    device: jax.Device | None = None,
    rounding: Rounding = "fast",
    disable_jit: bool = False,
) -> Callable[[C, I], C]:
    """Compile a segment, of a run or of an adjoint, for arguments of these shapes.

    `device` is where the arguments of its calls must be. By default it is JAX's default
    device. `rounding` is `RunOptions.rounding`. The compiled program reuses the memory of the
    carry it is given, which the caller must not read again, and no two arrays of which may
    share memory. With `disable_jit` the segment is returned to run uncompiled.
    """
    return compile_program(
        segment,
        carry,
        inputs,
        device=device,
        rounding=rounding,
        disable_jit=disable_jit,
        reuse_first=True,
    )


def compile_program[**P, R](
    program: Callable[P, R],
    *arguments: Any,
    device: jax.Device | None = None,
    rounding: Rounding = "fast",
    disable_jit: bool = False,
    reuse_first: bool = False,
) -> Callable[P, R]:
    """Compile any function that computes, as `compile_segment` does a segment.

    Only with `reuse_first` does the compiled program reuse the memory of its first argument.
    """
    if disable_jit:

        def uncompiled(*args: P.args, **kwargs: P.kwargs) -> R:
            with jax.disable_jit():
                return program(*args, **kwargs)

        return uncompiled
    platform = (device or jax.devices()[0]).platform
    sharding = None if device is None else jax.sharding.make_single_device_sharding(device)
    shapes = jax.tree.map(
        lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sharding), arguments
    )
    return (
        jax.jit(program, donate_argnums=(0,) if reuse_first else ())
        .lower(*shapes)
        .compile(compiler_options(platform, rounding))
    )
