"""The reverse sweep: spans of macro steps, each replayed and then reversed on the device.

A span is one call of the replay program, which keeps what the reverse of its steps reads, and
one call of the reverse program. Both have the same shapes for every span, so each is compiled
once. A span is as long as the memory for what is kept allows, so no buffer can overflow.
"""

from bisect import bisect_left, bisect_right
from collections.abc import Callable, Container, Iterator, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..clock import MacroSteps, RunClock, segment_inputs, table_sizes
from ..errors import RunError, UnsupportedError
from ..host.checkpoints import Checkpoints, boundary_now, carry_from, kept_boundaries
from ..host.driver import describe_failure
from ..host.forcing import DeviceForcing
from ..host.results import Checkpoint
from ..kernels.explicit import first_failed
from ..operators.interface import Forcing, InitialState, no_document_fault
from ..parts import Parts, decisive_times
from ..problem import RunSpec
from ..program.carry import (
    Carry,
    MacroParts,
    SegmentInputs,
    SegmentProgram,
    initial_cursors,
    record_buffers,
)
from ..program.composite import build_root
from ..program.context import BuildContext, build_context, visits_per_macro_step
from ..program.integrands import Integrand
from ..program.records import Kept
from ..program.segment import build_segment, compile_segment, macro_interval
from ..program.status import ReturnCode
from ..program.switching import Switching, Watch
from ..schedule import StepOptions, walk
from .carry import LeafStep, ReverseCarry, ReverseFunction, ReverseInputs
from .data import DataGradient
from .equations import Cotangents, Unsolved, Wanted
from .nodes import build_reverse_root
from .objective import adjoint_of
from .steps import adjoint_method

_MOST_MACRO_STEPS = 1024
"""The macro steps of one span at most, when `Capacities.macro_steps` does not say."""

_MOST_BYTES = 2**26
"""The memory for what one span keeps, when `Capacities.accepted_steps` does not say. There is
always room for one macro step."""


class _Start(NamedTuple):
    """What the equations of the initial state read."""

    u: jax.Array
    p: jax.Array
    t: jax.Array
    forcing: Forcing


type ReverseProgram = Callable[[ReverseCarry, ReverseInputs], ReverseCarry]
"""Takes the cotangents back over the macro steps of a span."""


def build_reverse_segment(
    root: ReverseFunction, output_gradient: np.ndarray | None
) -> ReverseProgram:
    """Return the function that takes the cotangents back over a span, not compiled.

    `output_gradient` is that of the functional with respect to the state at an output time, or
    `None` for one over time.
    """

    def segment(carry: ReverseCarry, inputs: ReverseInputs) -> ReverseCarry:
        def macro_step(done: jax.Array, after: ReverseCarry) -> ReverseCarry:
            row = inputs.segment.macro_count - 1 - done
            interval = macro_interval(inputs.segment, row)
            if output_gradient is not None:
                own = after.cotangents
                more = inputs.outputs[row] * output_gradient
                after = after._replace(cotangents=own._replace(u=own.u + more))
            if (parts := inputs.segment.parts) is None:
                return root(after, interval, inputs)
            own_part = MacroParts(*(entry[row] for entry in parts))
            return root(
                after, interval, inputs._replace(segment=inputs.segment._replace(parts=own_part))
            )

        start = carry._replace(cursors=inputs.cursors)
        return lax.fori_loop(0, inputs.segment.macro_count, macro_step, start)

    return segment


class Span(NamedTuple):
    """The macro steps from number `first` to `last - 1`."""

    first: int
    last: int


class Replayed(NamedTuple):
    """A span that was replayed."""

    span: Span
    start: Checkpoint
    watch: Watch | None
    """`Carry.watch` at its start, as arrays of the host."""
    carry: Carry
    """What the replay returned."""
    inputs: SegmentInputs
    """What it was given."""


@dataclass(frozen=True, kw_only=True, eq=False)
class SweepClock:
    """The macro steps of a sweep, which may be shorter than those of the run."""

    clock: RunClock
    boundaries: np.ndarray
    """int64: the sweep's number for each macro-step boundary of the run."""
    rows: MacroParts | None = None
    """Which steps go on with the invocation of the one before, and the length of that, if the
    leaf that is the whole schedule reads either."""

    def parts(self, span: "Span", capacity: int) -> MacroParts | None:
        """Return `SegmentInputs.parts` for a span."""
        parts = Parts(clock=self.clock, first=self.boundaries, rows=self.rows)
        return parts.of_call(span.first, span.last - span.first, capacity)


def sweep_clock(clock: RunClock, context: BuildContext) -> SweepClock:
    """Return the times of a sweep. `clock` has the steps of every leaf.

    Each step of a leaf that is the whole schedule becomes a macro step of its own. A span can
    then begin and end anywhere, however many steps the run took in one macro step, and every
    output time is the end of a macro step.
    """
    if not isinstance(context.config.schedule, StepOptions):
        return SweepClock(clock=clock, boundaries=np.arange(clock.macro.count + 1))
    (leaf,) = clock.leaves
    count = leaf.t.size
    bounds = np.append(leaf.t, clock.macro.bounds[-1])
    output_steps = leaf.first_step[clock.output_steps]
    landing = np.flatnonzero(leaf.output >= 0)
    output_steps[leaf.output[landing]] = landing + 1
    steps = replace(
        leaf,
        macro=np.arange(count),
        occurrence=np.zeros(count, int),
        t0=bounds[:-1],
        t1=bounds[1:],
        steps=np.ones(count, int),
        first_step=np.arange(count + 1),
        output=np.full(count, -1),
    )
    own = replace(
        clock,
        macro=MacroSteps(bounds=bounds, reasons=("step.dt",) * count),
        stops=np.empty(0),
        stop_is_output=np.empty(0, bool),
        leaves=(steps,),
        output_steps=output_steps,
        output_inside=np.zeros(clock.output_times.size, bool),
        changes=np.empty(0),
    )
    rows = None
    binds_interval = {"node", "macro"} & {*context.config.schedule.bind_dt.values()}
    if context.initializations or binds_interval or first_watch(context) is not None:
        as_array: Any = np.asarray
        lengths = np.repeat(np.diff(clock.macro.bounds)[leaf.macro], leaf.steps)
        continues = ~np.isin(np.arange(count), leaf.first_step)
        rows = MacroParts(
            continues=as_array(continues),
            ends=as_array(np.ones(count, bool)),
            macro_dt=as_array(lengths),
            taken=as_array(np.zeros(count, np.int32)),
            changes=as_array(np.zeros(count, bool)),
            keeps_mode=as_array(continues & ~np.isin(bounds[:-1], decisive_times(context))),
        )
    return SweepClock(clock=own, boundaries=leaf.first_step, rows=rows)


def first_watch(context: BuildContext) -> Watch | None:
    """Return `Carry.watch` for the start of a sweep's replay."""
    root = context.config.schedule
    surfaces = Switching.of(root, context) if isinstance(root, StepOptions) else None
    return None if surfaces is None else Watch.unset(surfaces)


def plan_spans(
    kept: np.ndarray, count: int, longest: int, changes: Sequence[int] = ()
) -> list[Span]:
    """Return the spans of `count` macro steps, in the run's order, of at most `longest` each.

    `kept` holds the boundaries with a checkpoint, ascending, the first of them 0. A span ends
    at the last of these within its reach, or, where there is none, as far as it can. None
    reaches past one of `changes`, the boundaries at which data changes, ascending.
    """
    cuts = [0]
    while cuts[-1] < count:
        after = bisect_right(changes, cuts[-1])
        reach = min(cuts[-1] + longest, count, *changes[after : after + 1])
        nearest = int(kept[np.searchsorted(kept, reach, side="right") - 1])
        cuts.append(reach if reach == count or nearest <= cuts[-1] else nearest)
    return [Span(first, last) for first, last in pairwise(cuts)]


class Sweep:
    """The replay and the reverse program of a run, compiled when they are first needed."""

    def __init__(self, spec: RunSpec, wanted: Wanted) -> None:
        """Build both programs. This raises `UnsupportedError` for what has no adjoint here."""
        # An operator reads both as data, so its derivatives would leave out what they depend on.
        if spec.problem.kept is not None:
            raise UnsupportedError("the adjoint of a plan with kept observeds")
        if spec.problem.handed:
            node = spec.problem.handed[0].node
            raise UnsupportedError("the adjoint of a plan with handed-on observeds", node)
        self._spec, self.wanted = spec, wanted
        self.context = context = build_context(spec, for_adjoint=True)
        functional = adjoint_of(spec).functional
        gradient = None
        if functional.over != "time":
            named = Integrand.named_by(functional, spec.problem)
            gradient = named.gradient(spec.problem.u0.size)
        self._over = functional.over
        self.output_gradient = gradient
        """That of the functional with respect to the state at an output time, or `None` for one
        over time."""
        self.reverse = build_reverse_segment(build_reverse_root(context, wanted), gradient)
        self.replay = build_segment(build_root(context))
        self._first_watch = first_watch(context)
        self._steps = tuple(
            adjoint_method(node, context, context.positions(node), wanted).kept(
                jax.ShapeDtypeStruct((context.positions(node).size,), spec.problem.u0.dtype)
            )
            for node in walk(spec.config.schedule)
            if isinstance(node, StepOptions)
        )
        self._replay_program: SegmentProgram | None = None
        self._reverse_program: ReverseProgram | None = None
        self.records: Any = None
        """The buffers of the last replay, once there was one."""
        self.compilations = 0
        self.spans: list[Span] = []
        """Those of the last call of `run`."""

    def run(
        self,
        clock: RunClock,
        checkpoints: Sequence[Checkpoint],
        initial_state: InitialState | None = None,
        stored: Container[str] = (),
    ) -> tuple[Cotangents, DataGradient]:
        """Return the gradient of the functional of a run, as arrays of the host.

        `clock` has the run's times with the steps of every leaf, and `checkpoints` are all of
        the run's. With `initial_state` the run started from what its equations gave, so the
        derivatives by what they read include those through the initial state. Those by the data
        that `stored` names go to the stores of the run configuration's `gradient_output`, if it
        has one.
        """
        self.begin(clock, checkpoints)
        carry = self.cotangents(np.zeros(self.context.problem.u0.size))
        of_data = DataGradient(self._spec, self.wanted.windows)
        if stored and (output := self._spec.config.gradient_output) is not None:
            of_data.write_to(output, stored)
        try:
            for replayed in self.backwards():
                carry = self.take_back(carry, replayed)
                if replayed.span.first == 0 and initial_state is not None:
                    carry = self._through(initial_state, carry, replayed)
                if self.wanted.windows:
                    epoch = self.epoch_of(replayed.span)
                    if replayed.span.first == self._forcing.rows[epoch]:
                        carry = self._data_taken(carry, epoch, of_data)
        finally:
            self._forcing.close()
        return self.on_host(carry), of_data

    def _through(
        self, initial_state: InitialState, carry: ReverseCarry, first: Replayed
    ) -> ReverseCarry:
        """Return the cotangents with those that the initial state takes to the inputs."""
        count = self.wanted.count

        def through(carry: ReverseCarry, inputs: _Start) -> ReverseCarry:
            own = carry.cotangents
            by_parameters, by_data = initial_state.vjp(*inputs, own.u)
            p, fault = own.p, own.fault
            if by_parameters is not None and self.wanted.parameters:
                p = p.at[:count].add(by_parameters.value)
                fault = first_failed(fault, by_parameters.fault)
            if by_data is not None and self.wanted.windows:
                p = p.at[count : count + self.wanted.size_of_data].add(by_data.value)
                fault = first_failed(fault, by_data.fault)
            return carry._replace(cotangents=own._replace(p=p, fault=fault))

        start = first.start
        u, p, t = jax.device_put(
            (start.u, start.p, np.float64(start.t)), self.context.options.device
        )
        inputs = _Start(u, p, t, first.inputs.buffers)
        return self._compile(through, carry, inputs)(carry, inputs)

    def _data_taken(self, carry: ReverseCarry, epoch: int, of_data: DataGradient) -> ReverseCarry:
        """Add the derivatives by the data to those by its records, after the steps of an epoch
        are reversed, and return the cotangents with zeros in their place."""
        own, count = carry.cotangents, self.wanted.count
        now, following = np.split(np.asarray(own.p[count:]), 2)
        of_data.add(epoch, now)
        of_data.add(epoch + 1, following)
        of_data.complete(epoch + 1 if epoch else 0)
        return carry._replace(cotangents=own._replace(p=own.p.at[count:].set(0.0)))

    def begin(self, clock: RunClock, checkpoints: Sequence[Checkpoint]) -> None:
        """Divide a run into spans. A sweep serves one run."""
        times = sweep_clock(clock, self.context)
        self._times, self.clock, count = times, times.clock, times.clock.macro.count
        self._output_steps = {
            "final": np.array([count]),
            "saveat": self.clock.output_steps[self.clock.reported],
        }.get(self._over, np.empty(0, int))
        self._longest = self._longest_span()
        kept = kept_boundaries(self.context.config, True, clock.macro.count)
        # Made one at a time when they are needed, because a run can have very many.
        self._checkpoints = checkpoints
        self._numbers = {
            first: number
            for number, first in enumerate(times.boundaries[np.flatnonzero(kept)[:-1]].tolist())
        }
        self._forcing = DeviceForcing(self._spec, times.clock.macro.bounds)
        changes = self._forcing.rows[1:].tolist()
        self.spans = plan_spans(np.array(list(self._numbers)), count, self._longest, changes)

    def cotangents(self, u: np.ndarray) -> ReverseCarry:
        """Return what `take_back` is given, for the cotangent `u` of the model state."""
        nothing = no_document_fault(), jnp.int32(Unsolved.NONE)
        own = Cotangents(jnp.asarray(u), self.wanted.none, *nothing)
        nowhere = LeafStep(jnp.int32(-1), jnp.float64(0.0), jnp.float64(0.0))
        carry = ReverseCarry(own, initial_cursors(self.context), nowhere)
        return _on_device(carry, self.context.options.device)

    def on_host(self, carry: ReverseCarry) -> Cotangents:
        """Return the cotangents of a carry, or raise `RunError` if they mean nothing."""
        made, step = jax.device_get((carry.cotangents, carry.unsolved_in))
        if made.unsolved != Unsolved.NONE:
            node = list(self.context.node_numbers)[int(step.node)]
            what = (
                "has a singular matrix"
                if made.unsolved == Unsolved.SINGULAR
                else "was not solved to its tolerance"
            )
            where = f"the step from t = {float(step.t)} of size {float(step.h)}"
            if step.h == 0.0:
                where = f"the solve for its unknowns at t = {float(step.t)}"
            raise RunError(
                f"a transposed linear system of the adjoint {what} in schedule node {node!r}, in "
                f"{where}"
            )
        if (check := int(made.fault.check)) >= 0:
            document = self.context.problem.documents[int(made.fault.document)]
            raise RunError(f"check {check} of document {document!r} failed in the adjoint")
        return made

    def epoch_of(self, span: Span) -> int:
        """Return the number of the epoch of the run's data that a span lies in."""
        return int(np.searchsorted(self._forcing.rows, span.first, side="right")) - 1

    def _longest_span(self) -> int:
        """Return the macro steps of the longest span."""
        capacities, clock = self.context.options.capacities, self.clock
        most_substeps = {steps.node: int(steps.steps.max()) for steps in clock.subcycles}
        visits = visits_per_macro_step(self.context.config.schedule, most_substeps)
        self._map_visits = [visits[node_id] for node_id in self.context.map_numbers]
        u0 = self.context.problem.u0

        def fits(macro_steps: int) -> bool:
            rows = self._rows(macro_steps)
            if capacities.accepted_steps is not None:
                return sum(rows) <= capacities.accepted_steps
            sizes = (count * _bytes(shape) for count, shape in zip(rows, self._steps, strict=True))
            return sum(sizes) + macro_steps * sum(self._map_visits) * u0.nbytes <= _MOST_BYTES

        most = min(capacities.macro_steps or _MOST_MACRO_STEPS, clock.macro.count)
        # The rows grow with the span, so this finds the first length that does not fit.
        return max(1, bisect_left(range(1, most + 1), True, key=lambda n: not fits(n)))

    def _rows(self, macro_steps: int) -> list[int]:
        """Return the most rows of each leaf that so many macro steps in a row have."""
        tables, _, _ = table_sizes(self.clock, macro_steps)
        return [rows for _, rows, _ in tables[: len(self._steps)]]

    def backwards(self) -> Iterator[Replayed]:
        """Replay every span, the last first. The next replay reuses the memory of the one before.

        Bisect gaps between saved checkpoints, replaying the right half first. Limit the
        depth so even a long gap keeps at most eight extra midpoint states on the host.
        """
        spans, numbers = self.spans, self._numbers

        type _Start = tuple[Checkpoint, Watch | None]

        def here(carry: Carry) -> _Start:
            return Checkpoints([boundary_now(carry)])[0], jax.device_get(carry.watch)

        def gap(start: _Start, first: int, end: int, depth: int) -> Iterator[Replayed]:
            while end - first > 1 and depth:
                middle = (first + end) // 2
                carry = self._at(*start)
                for k in range(first, middle):
                    carry, _ = self._replayed(carry, spans[k])
                midpoint = here(carry)
                del carry
                yield from gap(midpoint, middle, end, depth - 1)
                del midpoint
                end = middle
            # At the depth limit recompute each remaining start from the same checkpoint.
            for k in range(end - 1, first - 1, -1):
                carry = self._at(*start)
                for j in range(first, k):
                    carry, _ = self._replayed(carry, spans[j])
                own = start if k == first else here(carry)
                carry, inputs = self._replayed(carry, spans[k])
                yield Replayed(spans[k], *own, carry, inputs)

        end = len(spans)
        while end:
            begin = next(k for k in range(end - 1, -1, -1) if spans[k].first in numbers)
            first = spans[begin].first
            checkpoint = self._checkpoints[numbers[first]]
            start = replace(checkpoint, macro_index=first), self._first_watch
            yield from gap(start, begin, end, 8)
            end = begin

    def _at(self, checkpoint: Checkpoint, watch: Watch | None) -> Carry:
        """Return the carry that goes on from a checkpoint, with the buffers of the last replay."""
        context, longest = self.context, self._longest
        carry = carry_from(context, checkpoint)._replace(watch=watch)
        if self.records is None:
            visits = dict(zip(context.map_numbers, self._map_visits, strict=True))
            records = record_buffers(
                context, carry, masks=tuple(visits[i] * longest for i in context.decisions)
            )
            kept = Kept(
                steps=tuple(
                    jax.tree.map(lambda x, rows=rows: jnp.zeros((rows, *x.shape), x.dtype), shape)
                    for rows, shape in zip(self._rows(longest), self._steps, strict=True)
                ),
                states=tuple(
                    jnp.zeros((count * longest, carry.u.size), carry.u.dtype)
                    for count in self._map_visits
                ),
            )
            self.records = _on_device(records._replace(kept=kept), context.options.device)
        return _on_device(carry, context.options.device)._replace(records=self.records)

    def _replayed(self, carry: Carry, span: Span) -> tuple[Carry, SegmentInputs]:
        """Replay a span and return the carry at its end and the inputs that were used."""
        context, options = self.context, self.context.options
        start, end = self.clock.macro.bounds[[span.first, span.last]].tolist()
        inputs = jax.device_put(
            segment_inputs(
                self.clock,
                context,
                span.first,
                span.last - span.first,
                capacity=self._longest,
                forcing=self._forcing.of_call(start, end, backwards=True),
            )._replace(parts=self._times.parts(span, self._longest)),
            options.device,
        )
        if self._replay_program is None:
            self._replay_program = self._compile(self.replay, carry, inputs)
        self.records = None  # the call reuses their memory
        carry = self._replay_program(carry, inputs)
        self.records = carry.records
        status = jax.device_get(carry.status)
        if status.code != ReturnCode.Success:
            raise RunError(f"in the replay, {describe_failure(status, context).message}")
        return carry, inputs

    def take_back(
        self, after: ReverseCarry, replayed: Replayed, *, with_outputs: bool = True
    ) -> ReverseCarry:
        """Return the cotangents at the start of a span from those at its end.

        It reuses the memory of `after`. The functional's terms at output times are left out
        unless `with_outputs` holds.
        """
        carry = replayed.carry
        assert carry.records.kept is not None  # `_at` made them
        outputs = self.outputs(replayed.span) * with_outputs
        inputs = ReverseInputs(
            segment=replayed.inputs,
            p=carry.p,
            cursors=carry.cursors,
            kept=carry.records.kept,
            masks=carry.records.masks,
            outputs=jax.device_put(outputs, self.context.options.device),
        )
        if self._reverse_program is None:
            self._reverse_program = self._compile(self.reverse, after, inputs)
        return self._reverse_program(after, inputs)

    def outputs(self, span: Span) -> np.ndarray:
        """Return `ReverseInputs.outputs` for a span."""
        result = np.zeros(self._longest)
        steps = self._output_steps
        first, last = np.searchsorted(steps, span, side="right")
        np.add.at(result, steps[first:last] - 1 - span.first, 1.0)
        return result

    def _compile[C, I](self, segment: Callable[[C, I], C], carry: C, inputs: I) -> Callable:
        options = self.context.options
        self.compilations += not options.disable_jit
        return compile_segment(
            segment,
            carry,
            inputs,
            device=options.device,
            rounding=options.rounding,
            disable_jit=options.disable_jit,
        )


def _bytes(shapes: Any) -> int:
    return sum(x.size * x.dtype.itemsize for x in jax.tree.leaves(shapes))


def _on_device[T](x: T, device: jax.Device | None) -> T:
    """Return copies on a device. A program that reuses memory takes no arrays that share it."""
    return jax.tree.map(lambda x: jax.device_put(jnp.array(x, copy=True), device), x)
