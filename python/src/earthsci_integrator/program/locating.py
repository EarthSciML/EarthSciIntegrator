"""Pairs of substeps that end where a regime switches (spec/methods.md §18.6).

The leaves of a `subcycle` node with `tolerance.locate` hold the located regimes over a trial at
their values at its start. A trial after which one has changed is not accepted. Its interval is
searched for the switch, and a shorter one that ends just past the switch takes its place.

A search is one device loop. Each iteration makes one run of the child, from one to five legs
long, and then decides what to run next. So the child is traced once, however many trials,
switches and sizes there are.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import IntEnum
from itertools import pairwise
from math import prod
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..errors import ConfigError
from ..kernels.location import (
    Location,
    entering_size,
    fine_tolerance,
    location_tolerance,
    size_past,
)
from ..kernels.norms import error_norm
from ..numerics import call_operator
from ..operators.interface import SwitchingValues
from ..schedule import SubcycleNode, walk
from ..time_arithmetic import midpoint, stop_rule
from .carry import Carry, Interval, Local, SegmentInputs, TrialHolds, make_interval
from .context import BuildContext
from .doubling import Pair, StepDoubling, restored
from .kept_jacobians import given_up
from .status import ReturnCode, Status, no_fault

if TYPE_CHECKING:
    from .composite import Passed

type Regimes = tuple[jax.Array, ...]
"""What the switching document gives at a state: the elements of each located regime, then those
of each switching function."""

type Live = tuple[jax.Array, ...]
"""bool: the elements of `Regimes` that are compared."""


class Begin(NamedTuple):
    """What a trial starts from, besides the carry."""

    passed: "Passed"
    """What the leading children passed on."""
    regimes: Regimes
    live: Live
    """An element that switches again right after an event is not compared from then on, to the
    end of the invocation."""
    follows_event: jax.Array
    """bool: whether the last accepted trial ended at a switch."""
    before_event: Regimes
    """The regimes at the start of that trial."""
    after_event: Regimes


class _Run(IntEnum):
    """What a run of the child is for."""

    ENTER = 0
    """Find the regimes that a trajectory enters from a threshold."""
    TRIAL = 1
    """Advance in one substep and in two halves, and estimate the error."""
    END = 2
    """Run the leading children after the two halves, for the next trial to start from."""
    ITERATE = 3
    """Try a size for the switch."""
    MARGIN = 4
    """See which regimes have switched a margin past the switch."""
    PROBE = 5
    """A trial that ends just before the switch and tests the error there."""
    ONE_SUBSTEP_END = 6
    """Run the leading children after the one substep of a probe that failed."""
    QUARTERS = 7
    """Estimate the error of the probe with four quarters instead."""
    EVENT = 8
    """Advance past the switch in two halves."""
    EVENT_END = 9


class _Leg(NamedTuple):
    """A part of a run. The times are quarters of its interval."""

    begins: int
    ends: int | None
    """`None` for the leading children alone."""
    leads: bool = False
    """Whether the leading children run first, and the regimes are evaluated after them."""
    again: bool = False
    """Whether it goes back to the start of the trial."""


_END = (_Leg(4, None, leads=True),)
_HALVES = (_Leg(0, 2), _Leg(2, 4, leads=True))
_WITH_ERROR = (_Leg(0, 4), _Leg(0, 2, again=True), _Leg(2, 4, leads=True))
_LEGS: Mapping[_Run, tuple[_Leg, ...]] = {
    _Run.ENTER: (_Leg(0, 4), *_END),
    _Run.TRIAL: _WITH_ERROR,
    _Run.END: _END,
    _Run.ITERATE: (*_HALVES, *_END),
    _Run.MARGIN: (*_HALVES, *_END),
    _Run.PROBE: _WITH_ERROR,
    _Run.ONE_SUBSTEP_END: _END,
    _Run.QUARTERS: (_Leg(0, 1), *(_Leg(i, i + 1, leads=True) for i in (1, 2, 3)), *_END),
    _Run.EVENT: _HALVES,
    _Run.EVENT_END: _END,
}
_MOST_LEGS = max(map(len, _LEGS.values()))


def _table[T](of_leg: Callable[[_Leg], T], otherwise: T) -> np.ndarray:
    """Return a value for each leg of each run, and `otherwise` for the legs it does not have."""
    return np.array(
        [
            [of_leg(leg) for leg in _LEGS[run]] + [otherwise] * (_MOST_LEGS - len(_LEGS[run]))
            for run in _Run
        ]
    )


_BEGINS = _table(lambda leg: leg.begins, 0)
_ENDS = _table(lambda leg: leg.ends or 0, 0)
_ADVANCES = _table(lambda leg: leg.ends is not None, False)
_LEADS = _table(lambda leg: leg.leads, False)
_AGAIN = _table(lambda leg: leg.again, False)


class _Done(NamedTuple):
    """What a run leaves."""

    carry: Carry
    passed: "Passed"
    """What the last leading children passed on."""
    u: jax.Array
    """The model state after the first leg, or after the fourth advance for QUARTERS."""
    p: jax.Array
    regimes: Regimes
    """Those at the start of each leg, or zero when no regimes were sampled."""

    def at(self, leg: int) -> Regimes:
        return tuple(each[leg] for each in self.regimes)


class _Search(NamedTuple):
    """The search for the next pair of substeps."""

    carry: Carry
    begin: Begin
    run: jax.Array
    """int32: the `_Run` that comes next."""
    middle: jax.Array
    """f64: where its interval is halved."""
    end: jax.Array
    trials: jax.Array
    """int32"""
    accepted: jax.Array
    """bool"""
    size: jax.Array
    """f64: that of the next trial."""
    rejected_end: jax.Array
    """f64: the end of the last rejected trial, or infinity."""
    error: jax.Array
    """f64: that of the last trial or probe."""
    halves: jax.Array
    """The states that the trials advance after its two halves."""
    one_u: jax.Array
    """The model state after its one substep."""
    one_p: jax.Array
    failure: Status
    """The fault that ended the last trial, if a leaf could not take its step."""
    entered: jax.Array
    """bool: whether the trials start in regimes entered from a threshold."""
    middle_regimes: Regimes
    """Those at the middle of the last trial."""
    crossed_end: jax.Array
    """f64: the end of the last trial after which a regime had switched."""
    crossed: Regimes
    """Those there."""
    location: Location
    signs: Regimes
    """For each element of the switching functions, its sign at the start if it tells where the
    switch is, and otherwise zero."""
    switched: Regimes
    """Those at the end of the smallest size known to be past the switch."""
    switched_middle: Regimes
    """Those at its middle."""


@dataclass(frozen=True, eq=False)
class Locating:
    """The trials of one `subcycle` node with `tolerance.locate`."""

    doubling: StepDoubling
    values: SwitchingValues
    entries: tuple[str, ...]
    count: int
    """The located regimes: the first of `entries`."""
    regime_of: tuple[int, ...]
    """For each switching function, the number of its regime."""
    held: Mapping[int, int]
    """From the entries of `Carry.trial` to the number of the regime that a leaf holds there."""
    reltol: float
    context: BuildContext

    @classmethod
    def of(cls, node: SubcycleNode, doubling: StepDoubling) -> "Locating":
        """Return the trials of a node. Raises `ConfigError` for a problem that does not have
        what they compare."""
        tolerance, context = node.tolerance, doubling.context
        assert tolerance is not None
        if node.id not in context.problem.switching:
            raise ConfigError(f"schedule node {node.id!r}: the problem has no switching functions")
        if unknown := sorted(set(tolerance.switching) - set(tolerance.locate)):
            raise ConfigError(
                f"schedule node {node.id!r}: tolerance.switching names {unknown}, which "
                "tolerance.locate does not"
            )
        leaves = {each.id for each in walk(node.child)}
        made = cls(
            doubling=doubling,
            values=context.problem.switching[node.id],
            entries=tolerance.switching_entries,
            count=len(tolerance.locate),
            regime_of=tuple(map(tolerance.locate.index, tolerance.switching)),
            held={
                number: tolerance.locate.index(name)
                for number, (leaf, name) in enumerate(context.trial_observeds)
                if leaf in leaves and name in tolerance.locate
            },
            reltol=tolerance.reltol,
            context=context,
        )
        shapes = list(context.trial_observeds.values())
        sizes = [each.size for each in made._shapes()]
        for number, regime in made.held.items():
            if prod(shapes[number].shape) != sizes[regime]:
                raise ConfigError(
                    f"schedule node {node.id!r}: a leaf reads {prod(shapes[number].shape)} "
                    f"elements of {tolerance.locate[regime]!r}, and the switching functions are "
                    f"evaluated with {sizes[regime]}"
                )
        return made

    def _shapes(self) -> tuple[jax.ShapeDtypeStruct, ...]:
        problem, t = self.context.problem, jax.ShapeDtypeStruct((), np.float64)
        made = jax.eval_shape(self.values, problem.u0, problem.p, t, self.context.buffer_shapes)
        return tuple(
            jax.ShapeDtypeStruct((prod(made.values[name].shape),), np.float64)
            for name in self.entries
        )

    def begin(
        self, carry: Carry, local: Local, t: jax.Array, inputs: SegmentInputs
    ) -> tuple[Carry, Begin]:
        """Run the leading children at the start of an invocation, and return what its first
        trial starts from."""
        carry, passed = self.doubling.staged.lead(carry, local, t, inputs)
        carry, regimes = self._regimes(carry, t, inputs)
        live = tuple(jnp.ones(each.shape, bool) for each in regimes)
        if (frame := self.context.problem.frame) is not None:
            group = frame.group(inputs.buffers[-1])
            live = tuple(jnp.asarray(each)[group] for each in self.context.problem.compared)
        return carry, Begin(passed, regimes, live, jnp.bool_(False), regimes, regimes)

    def _regimes(self, carry: Carry, t: jax.Array, inputs: SegmentInputs) -> tuple[Carry, Regimes]:
        made = call_operator(self.values, carry.u, carry.p, t, inputs.buffers)
        carry = self.doubling.limits.checked(carry, t, made.fault)
        return carry, tuple(
            jnp.ravel(made.values[name]).astype(jnp.float64) for name in self.entries
        )

    def accepted_pair(
        self,
        carry: Carry,
        proposal: jax.Array,
        local: Local,
        begin: Begin,
        t: jax.Array,
        most: jax.Array,
        interval: Interval,
        inputs: SegmentInputs,
        most_trials: jax.Array,
        *,
        is_first: jax.Array,
    ) -> tuple[Pair, Begin]:
        """Make trials from `t` until one is accepted, and return it and what the next starts
        from.

        `carry` is that after the leading children, and `is_first` says whether no trial of the
        invocation has been accepted. The search also ends at a fault, when a record does not
        fit, and after `most_trials`.
        """
        return _Pairs(self, carry, local, t, most, interval, inputs).search(
            proposal, begin, most_trials, is_first
        )

    # What the regimes at two states say

    def changed(self, a: Regimes, b: Regimes, live: Live) -> tuple[jax.Array, ...]:
        """Return for each regime whether a compared element is not the same, bit for bit."""
        return tuple(jnp.any(_differ(a[k], b[k]) & live[k]) for k in range(self.count))

    def any_changed(self, a: Regimes, b: Regimes, live: Live) -> jax.Array:
        return jnp.any(jnp.stack(self.changed(a, b, live)))

    def crosses_several(self, a: Regimes, at: tuple[Regimes, ...], live: Live) -> jax.Array:
        """Return whether more than one threshold is between `a` and the regimes `at` some states.

        It is so if more than one element of the regimes has changed. A regime of several values
        can also pass over one of them, and then more than one of its switching functions has
        another sign.
        """
        elements, passed_over = jnp.int32(0), jnp.bool_(False)
        for k in range(self.count):
            differs = jnp.zeros(a[k].shape, bool)
            for each in at:
                differs |= _differ(a[k], each[k])
            differs &= live[k]
            elements += jnp.sum(differs, dtype=jnp.int32)
            functions = jnp.int32(0)
            for j in self._functions_of(k):
                crossed = jnp.zeros(a[j].shape, bool)
                for each in at:
                    crossed |= _side(a[j]) != _side(each[j])
                own = differs if crossed.size == differs.size else jnp.any(differs)
                functions += jnp.any(crossed & live[j] & own)
            passed_over |= functions > 1
        return (elements > 1) | passed_over

    def without_repeats(self, begin: Begin, now: Regimes) -> Live:
        """Return the elements to compare without those that the event before switched and that
        have switched again since, with the elements of their switching functions."""
        live = list(begin.live)
        for k in range(self.count):
            repeated = _differ(begin.regimes[k], now[k])
            repeated &= _differ(begin.before_event[k], begin.after_event[k])
            for entry in (k, *self._functions_of(k)):
                if live[entry].size == repeated.size:
                    live[entry] &= ~(repeated & begin.follows_event)
        return tuple(live)

    def _functions_of(self, regime: int) -> list[int]:
        return [self.count + j for j, own in enumerate(self.regime_of) if own == regime]

    def on_threshold(self, begin: Begin) -> jax.Array:
        """Return whether a compared switching function is exactly zero."""
        functions = zip(begin.regimes[self.count :], begin.live[self.count :], strict=True)
        return jnp.any(jnp.array([jnp.any((g == 0.0) & live) for g, live in functions], bool))

    def signs(
        self, begin: Begin, changed: tuple[jax.Array, ...], ends: tuple[Regimes, ...]
    ) -> Regimes:
        """Return the sign at the start of each function's elements that monitor a switch.

        They are those of a regime that `changed` and whose sign is another at one of `ends`.
        """
        signs = []
        for j, regime in enumerate(self.regime_of, self.count):
            start = begin.regimes[j]
            sign = jnp.where(jnp.isnan(start), 0.0, jnp.sign(start))
            crosses = jnp.zeros(start.shape, bool)
            for end in ends:
                crosses |= sign * end[j] < 0.0
            signs.append(jnp.where(crosses & begin.live[j] & changed[regime], sign, 0.0))
        return tuple(signs)

    def least(self, signs: Regimes, *at: Regimes) -> jax.Array:
        """Return the smallest monitor at some states: infinity without monitors, and NaN if one
        is NaN."""
        least, undefined = jnp.float64(jnp.inf), jnp.bool_(False)
        for regimes in at:
            for sign, value in zip(signs, regimes[self.count :], strict=True):
                monitor = jnp.where(sign != 0.0, sign * value, jnp.inf)
                undefined |= jnp.any(jnp.isnan(monitor))
                least = jnp.minimum(least, jnp.min(monitor, initial=jnp.inf))
        return jnp.where(undefined, jnp.nan, least)


@dataclass(frozen=True, eq=False)
class _Pairs:
    """The trials from one start."""

    locating: Locating
    start: Carry
    local: Local
    t: jax.Array
    most: jax.Array
    interval: Interval
    inputs: SegmentInputs

    @property
    def doubling(self) -> StepDoubling:
        return self.locating.doubling

    def search(
        self, proposal: jax.Array, begin: Begin, most_trials: jax.Array, is_first: jax.Array
    ) -> tuple[Pair, Begin]:
        start, t, end = self.start, self.t, self.interval.t1
        size = jnp.minimum(proposal, self.most)
        _, lands = stop_rule(jnp, t, size, end)
        first_end = jnp.where(lands, end, t + size)
        entered = t + entering_size(t, size)
        enters = is_first & (entered < t + size) & self.locating.on_threshold(begin)
        trial_end = jnp.where(enters, entered, first_end)
        zero, nothing = jnp.float64(0.0), begin.regimes
        search = _Search(
            carry=start,
            begin=begin,
            run=jnp.where(enters, jnp.int32(_Run.ENTER), jnp.int32(_Run.TRIAL)),
            middle=midpoint(jnp, t, trial_end),
            end=trial_end,
            trials=jnp.int32(0),
            accepted=jnp.bool_(False),
            size=size,
            rejected_end=jnp.float64(jnp.inf),
            error=zero,
            halves=start.u[self.doubling.positions],
            one_u=start.u,
            one_p=start.p,
            failure=no_fault(),
            entered=jnp.bool_(False),
            middle_regimes=nothing,
            crossed_end=zero,
            crossed=nothing,
            location=Location.of(
                size, zero, zero, zero, zero, monitored=jnp.bool_(False), several=jnp.bool_(False)
            ),
            signs=nothing[self.locating.count :],
            switched=nothing,
            switched_middle=nothing,
        )
        steps: Mapping[_Run, Callable[[_Search, _Done], _Search]] = {
            _Run.ENTER: lambda search, done: self._entered(search, done, first_end),
            _Run.TRIAL: self._tried,
            _Run.END: self._ended,
            _Run.ITERATE: self._iterated,
            _Run.MARGIN: self._past,
            _Run.PROBE: self._probed,
            _Run.ONE_SUBSTEP_END: self._compared,
            _Run.QUARTERS: self._quartered,
            _Run.EVENT: self._advanced,
            _Run.EVENT_END: self._left,
        }

        def counted(run: jax.Array) -> jax.Array:
            return _is(run, _Run.TRIAL, _Run.PROBE, _Run.EVENT)

        def keep_going(search: _Search) -> jax.Array:
            carry = search.carry
            usable = (carry.status.code == ReturnCode.Success) & ~carry.records.full
            return (
                ~search.accepted & usable & (~counted(search.run) | (search.trials < most_trials))
            )

        def step(search: _Search) -> _Search:
            is_trial = counted(search.run)
            stuck = ~((t < search.middle) & (search.middle < search.end))
            stuck |= search.end >= search.rejected_end
            before = self.doubling.stopped(search.carry, t, is_trial & stuck, search.failure)
            search = search._replace(carry=before, trials=search.trials + is_trial)
            done = self._run(search)
            shorter, failure = self.doubling.without_unstable_step(done.carry, before)
            fails = is_trial & (failure.code != ReturnCode.Success)

            def again(search: _Search, _: _Done) -> _Search:
                search = search._replace(carry=shorter, error=jnp.float64(jnp.nan))
                return self._rejected(search)._replace(failure=failure)

            return lax.switch(
                jnp.where(fails, len(_Run), search.run),
                [*(steps[run] for run in _Run), again],
                search,
                done,
            )

        found = lax.while_loop(keep_going, step, search)
        pair = Pair(found.carry, found.end, found.size, found.trials, found.accepted, found.failure)
        return pair, found.begin

    def _run(self, search: _Search) -> _Done:
        """Make the next run of a search."""
        run, t, staged = search.run, self.t, self.doubling.staged
        start = given_up(self.start, search.entered)
        middle, end = search.middle, search.end
        times = jnp.stack([t, midpoint(jnp, t, middle), middle, midpoint(jnp, middle, end), end])
        carry = restored(search.carry, start, ~_is(run, _Run.END, _Run.EVENT_END))
        after_one = run == _Run.ONE_SUBSTEP_END
        carry = carry._replace(
            u=jnp.where(after_one, search.one_u, carry.u),
            p=jnp.where(after_one, search.one_p, carry.p),
            trial=self._holds(carry.trial, search.begin.regimes),
        )

        def leg(
            state: tuple[Carry, "Passed", jax.Array, jax.Array], which: tuple[jax.Array, ...]
        ) -> tuple[tuple[Carry, "Passed", jax.Array, jax.Array], Regimes]:
            number, begins, ends, leads, advances, again = which
            carry, passed, one_u, one_p = state
            carry = restored(carry, start, again)
            passed = jax.tree.map(lambda x, y: jnp.where(again, x, y), search.begin.passed, passed)

            carry, passed = lax.cond(
                leads,
                lambda carry: staged.lead(carry, self.local, begins, self.inputs),
                lambda carry: (carry, passed),
                carry,
            )
            # EVENT_END keeps the regimes found by the locator, even if a solve differs.
            carry, regimes = lax.cond(
                leads & (run != _Run.EVENT_END),
                lambda carry: self.locating._regimes(carry, begins, self.inputs),
                lambda carry: (carry, jax.tree.map(jnp.zeros_like, search.begin.regimes)),
                carry,
            )
            part = make_interval(begins, ends, self.interval.macro_dt)
            carry = lax.cond(
                advances,
                lambda carry: staged.rest(carry, self.local, passed, part, self.inputs),
                lambda carry: carry,
                carry,
            )
            save = number == jnp.where(run == _Run.QUARTERS, 3, 0)
            one_u = jnp.where(save, carry.u, one_u)
            one_p = jnp.where(save, carry.p, one_p)
            return (carry, passed, one_u, one_p), regimes

        def of_run(table: np.ndarray) -> jax.Array:
            return jnp.asarray(table)[run]

        legs = (
            jnp.arange(_MOST_LEGS),
            times[of_run(_BEGINS)],
            times[of_run(_ENDS)],
            *map(of_run, (_LEADS, _ADVANCES, _AGAIN)),
        )
        state = (carry, search.begin.passed, carry.u, carry.p)
        (carry, passed, one_u, one_p), regimes = lax.scan(leg, state, legs)
        return _Done(carry, passed, one_u, one_p, regimes)

    def _holds(self, trial: TrialHolds, regimes: Regimes) -> TrialHolds:
        """Return the holds of a new run, in which the leaves have the located regimes."""
        values, known = list(trial.values), list(trial.forgotten().known)
        for number, regime in self.locating.held.items():
            own = values[number]
            values[number] = regimes[regime].reshape(own.shape).astype(own.dtype)
            known[number] = jnp.bool_(True)
        return TrialHolds(tuple(values), tuple(known))

    # What follows each run

    def _entered(self, search: _Search, done: _Done, end: jax.Array) -> _Search:
        begin, regimes = search.begin, done.at(1)
        enters = self.locating.any_changed(begin.regimes, regimes, begin.live)
        search = search._replace(
            carry=done.carry,
            begin=begin._replace(regimes=_either(enters, regimes, begin.regimes)),
            entered=enters,
        )
        return self._next(search, _Run.TRIAL, end)

    def _tried(self, search: _Search, done: _Done) -> _Search:
        search = self._with_error(search, done)._replace(middle_regimes=done.at(2))
        return lax.cond(
            search.error <= 1.0,
            lambda search: self._recorded(search)._replace(run=jnp.int32(_Run.END)),
            self._rejected,
            search,
        )

    def _ended(self, search: _Search, done: _Done) -> _Search:
        locating, begin = self.locating, search.begin
        end, middle = done.at(0), search.middle_regimes
        switched = locating.any_changed(begin.regimes, end, begin.live)
        switched |= locating.any_changed(begin.regimes, middle, begin.live)
        begin = begin._replace(live=locating.without_repeats(begin, end))
        begin = begin._replace(live=locating.without_repeats(begin, middle))
        changed = tuple(
            a | b
            for a, b in zip(
                locating.changed(begin.regimes, end, begin.live),
                locating.changed(begin.regimes, middle, begin.live),
                strict=True,
            )
        )
        crosses = jnp.any(jnp.stack(changed))

        def crossed(search: _Search, done: _Done) -> _Search:
            size = search.end - self.t
            signs = locating.signs(begin, changed, (end, middle))
            has_monitors = [jnp.any(each != 0.0) for each in signs]
            location = Location.of(
                size,
                location_tolerance(self.t, size, locating.reltol),
                fine_tolerance(self.t, size, locating.reltol),
                locating.least(signs, begin.regimes),
                locating.least(signs, middle, end),
                monitored=jnp.any(jnp.array(has_monitors, bool)),
                several=locating.crosses_several(begin.regimes, (middle, end), begin.live),
            )
            search = search._replace(
                carry=done.carry,
                begin=begin,
                crossed_end=search.end,
                crossed=end,
                switched=end,
                switched_middle=middle,
                signs=signs,
            )
            return self._located(search, location)

        def accepted(search: _Search, done: _Done) -> _Search:
            last = search.end >= self.interval.t1
            # The next invocation runs the leading children at its own start.
            carry = _counted(restored(done.carry, search.carry, last), sliding=switched)
            return search._replace(
                carry=carry,
                begin=begin._replace(
                    passed=done.passed, regimes=end, follows_event=jnp.bool_(False)
                ),
                size=self.doubling.next_size(search.end - self.t, search.error),
                accepted=jnp.bool_(True),
            )

        return lax.cond(crosses, crossed, accepted, search, done)

    def _located(self, search: _Search, location: Location) -> _Search:
        """Try the next size of a location, or leave it."""
        location = location.without_doubt()
        whole = search.crossed_end - self.t
        size = size_past(location.hi.x, whole, location.fine)
        # The trial that crossed is the run past a switch at its end.
        ends = size >= whole
        closer = lax.cond(
            ends & location.found & ~location.is_fine,
            lambda: self._crosses_another(search, location, search.crossed),
            lambda: jnp.bool_(False),
        )
        location = jax.tree.map(lambda x, y: jnp.where(closer, x, y), location.closer(), location)
        search = search._replace(location=location)

        def attempt(search: _Search, run: _Run, size: jax.Array) -> _Search:
            return search._replace(
                run=jnp.int32(run), middle=self.t + size / 2.0, end=self.t + size
            )

        def failed(search: _Search) -> _Search:
            bracket = jnp.stack([self.t + location.lo.x, self.t + location.hi.x])
            details = jnp.concatenate([_bits(bracket), jnp.zeros(2, jnp.int64)])
            carry = self.doubling.limits.fault(
                search.carry, self.t, jnp.bool_(True), ReturnCode.LocationFailure, details
            )
            return search._replace(carry=carry)

        def past(search: _Search) -> _Search:
            return lax.cond(
                ends,
                lambda search: self._switches(search, size, search.crossed),
                lambda search: attempt(search, _Run.MARGIN, size),
                search,
            )

        which = jnp.select([location.goes_on, ~location.found], [0, 1], 2)
        return lax.switch(
            which,
            [
                lambda search: attempt(search, _Run.ITERATE, location.next_size()),
                failed,
                past,
            ],
            search,
        )

    def _iterated(self, search: _Search, done: _Done) -> _Search:
        locating, begin, signs = self.locating, search.begin, search.signs
        middle, end = done.at(1), done.at(2)
        switched = locating.any_changed(begin.regimes, middle, begin.live)
        switched |= locating.any_changed(begin.regimes, end, begin.live)
        search = search._replace(
            carry=_counted(done.carry, iterates=1),
            switched=_either(switched, end, search.switched),
            switched_middle=_either(switched, middle, search.switched_middle),
        )
        # The size is that of the run, which `end` has only to rounding.
        tried = search.location.next_size()
        location = search.location.tried(
            tried,
            switched,
            locating.least(signs, middle, end),
            locating.crosses_several(begin.regimes, (middle, end), begin.live),
        )
        return self._located(search, location)

    def _past(self, search: _Search, done: _Done) -> _Search:
        location, regimes = search.location, done.at(2)
        size = size_past(location.hi.x, search.crossed_end - self.t, location.fine)
        search = search._replace(carry=done.carry)
        return lax.cond(
            self._crosses_another(search, location, regimes),
            # Under the old rates the trial can cross a threshold that the switch would have
            # kept it from.
            lambda search: self._located(_with(search, iterates=1), location.closer()),
            lambda search: self._switches(_with(search, margins=1), size, regimes),
            search,
        )

    def _crosses_another(self, search: _Search, location: Location, regimes: Regimes) -> jax.Array:
        """Return whether the regimes a margin past the switch show several, which a narrower
        bracket can tell apart."""
        begin = search.begin
        at = (search.switched_middle, search.switched, regimes)
        several = self.locating.crosses_several(begin.regimes, at, begin.live)
        return ~location.is_fine & several

    def _switches(self, search: _Search, size: jax.Array, regimes: Regimes) -> _Search:
        """Choose the end of the event, which is `size` past the start if the regimes there have
        switched. The error is tested first just before the switch."""
        t, location, begin = self.t, search.location, search.begin
        beyond = self.locating.any_changed(begin.regimes, regimes, begin.live)
        size = jnp.where(beyond, size, location.hi.x)
        before = t + location.lo.x
        middle = midpoint(jnp, t, before)
        search = search._replace(
            carry=_counted(search.carry, switches=1),
            # Kept until the event is made.
            size=size,
            switched=_either(beyond, regimes, search.switched),
        )
        return lax.cond(
            (t < middle) & (middle < before),
            lambda search: self._next(search, _Run.PROBE, before),
            self._event,
            search,
        )

    def _event(self, search: _Search) -> _Search:
        whole = search.crossed_end - self.t
        end = jnp.where(search.size == whole, search.crossed_end, self.t + search.size)
        return self._next(search, _Run.EVENT, end)

    def _probed(self, search: _Search, done: _Done) -> _Search:
        search = self._with_error(search, done)
        estimate = jnp.isfinite(search.error) & (search.error > 1.0)
        return lax.cond(
            estimate,
            lambda search: search._replace(run=jnp.int32(_Run.ONE_SUBSTEP_END)),
            self._judged,
            search,
        )

    def _judged(self, search: _Search) -> _Search:
        """Go on to the event if the error before the switch is small enough."""
        return lax.cond(search.error <= 1.0, self._event, self._rejected, search)

    def _compared(self, search: _Search, done: _Done) -> _Search:
        """Use the quarters if the one substep of the probe ends past a switch."""
        begin = search.begin
        changed = self.locating.any_changed(begin.regimes, done.at(0), begin.live)
        succeeded = done.carry.status.code == ReturnCode.Success
        times = [self.t, search.middle, search.end]
        fits = jnp.bool_(True)
        for a, b in pairwise(times):
            between = midpoint(jnp, a, b)
            fits &= (a < between) & (between < b)
        # A failure in a run that only helps to estimate an error is not one of the trial.
        search = search._replace(carry=done.carry._replace(status=search.carry.status))
        return lax.cond(
            changed & succeeded & fits,
            lambda search: search._replace(run=jnp.int32(_Run.QUARTERS)),
            self._judged,
            search,
        )

    def _quartered(self, search: _Search, done: _Done) -> _Search:
        begin, doubling = search.begin, self.doubling
        usable = done.carry.status.code == ReturnCode.Success
        for leg in (1, 2, 3, 4):
            usable &= ~self.locating.any_changed(begin.regimes, done.at(leg), begin.live)
        quarters = done.u[doubling.positions]
        error = 2.0 * self._error(search.halves - quarters, search.halves)
        before = search.carry
        search = search._replace(
            # Neither the failure nor the work of these runs counts.
            carry=done.carry._replace(status=before.status, counts=before.counts),
            error=jnp.where(usable, error, search.error),
        )
        return self._judged(search)

    def _advanced(self, search: _Search, done: _Done) -> _Search:
        halves = done.carry.u[self.doubling.positions]
        search = search._replace(
            carry=done.carry, error=self._error(jnp.zeros_like(halves), halves)
        )

        def accepted(search: _Search) -> _Search:
            search, begin = self._recorded(search), search.begin
            return search._replace(
                carry=given_up(search.carry, jnp.bool_(True)),
                begin=begin._replace(
                    # A solve can find another regime this close to the switch.
                    regimes=search.switched,
                    follows_event=jnp.bool_(True),
                    before_event=begin.regimes,
                    after_event=search.switched,
                ),
                size=search.crossed_end - self.t,
                accepted=search.end >= self.interval.t1,
                run=jnp.int32(_Run.EVENT_END),
            )

        return lax.cond(search.error <= 1.0, accepted, self._rejected, search)

    def _left(self, search: _Search, done: _Done) -> _Search:
        return search._replace(
            carry=done.carry,
            begin=search.begin._replace(passed=done.passed),
            accepted=jnp.bool_(True),
        )

    # Parts of these

    def _next(self, search: _Search, run: _Run, end: jax.Array) -> _Search:
        return search._replace(
            run=jnp.int32(run), middle=midpoint(jnp, self.t, end), end=jnp.asarray(end)
        )

    def _rejected(self, search: _Search) -> _Search:
        size = self.doubling.next_size(search.end - self.t, search.error)
        size = jnp.minimum(size, self.most)
        # The landing tolerance could take a shorter trial back to the end of the last.
        search = search._replace(size=size, rejected_end=search.end, failure=no_fault())
        return self._next(search, _Run.TRIAL, self.t + size)

    def _with_error(self, search: _Search, done: _Done) -> _Search:
        """Return the search after one substep and two halves over the same interval."""
        positions = self.doubling.positions
        halves = done.carry.u[positions]
        return search._replace(
            carry=done.carry,
            error=self._error(halves - done.u[positions], halves),
            halves=halves,
            one_u=done.u,
            one_p=done.p,
        )

    def _error(self, difference: jax.Array, halves: jax.Array) -> jax.Array:
        doubling = self.doubling
        return error_norm(difference, self.start.u[doubling.positions], halves, doubling.tolerances)

    def _recorded(self, search: _Search) -> _Search:
        times = self.t, search.middle, search.end
        last = search.end >= self.interval.t1
        records = self.doubling.recorded(search.carry.records, times, last)
        return search._replace(carry=search.carry._replace(records=records))


def _is(run: jax.Array, *kinds: _Run) -> jax.Array:
    return jnp.any(run == jnp.array(kinds, jnp.int32))


def _bits(x: jax.Array) -> jax.Array:
    return lax.bitcast_convert_type(x, jnp.int64)


def _differ(a: jax.Array, b: jax.Array) -> jax.Array:
    return _bits(a) != _bits(b)


def _side(x: jax.Array) -> jax.Array:
    """Return the sign, zero for NaN too."""
    return (x > 0.0).astype(jnp.int8) - (x < 0.0).astype(jnp.int8)


def _either(which: jax.Array, a: Regimes, b: Regimes) -> Regimes:
    return tuple(jnp.where(which, x, y) for x, y in zip(a, b, strict=True))


def _with(search: _Search, **more: jax.Array | int) -> _Search:
    return search._replace(carry=_counted(search.carry, **more))


def _counted(carry: Carry, **more: jax.Array | int) -> Carry:
    counts = carry.counts
    return carry._replace(counts=counts._replace(locations=counts.locations.with_more(**more)))
