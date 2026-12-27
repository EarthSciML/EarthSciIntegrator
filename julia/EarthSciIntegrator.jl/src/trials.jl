# The control of a grouped subcycle's step-doubling trials (spec/methods.md
# §18.3, §18.6) as a state machine over scalars: which run a group makes
# next, over which interval, and what a run's outcome changes. The runs
# themselves, and the values they leave, are group_trials.jl's.
#
# Every update makes a new `Trials` from the old one with selects in place of
# branches on its values, so that it is the same for every group, whatever
# each is doing.

const _GROUP_GAMMA = 0.9
const _GROUP_QMIN = 0.2
const _GROUP_QMAX = 10.0

"""
The location share of spec/methods.md §18.6: the least share of a trial that
an event trial ends past its located switch (D303).
"""
const LOCATION_SHARE = 1.0e-8

"""
    location_tol(a, b, reltol) -> Float64

The location tolerance of a trial from `a` to `b` under the subcycle's
relative tolerance `reltol` (spec/methods.md §18.6): the share `reltol`
of the trial, but no finer than `4 eps(T)`, `T = max(|a|, |b|)`, the
resolution of the times there.
"""
location_tol(a, b, reltol) = max(reltol * (b - a), 4 * eps(max(abs(a), abs(b))))

function fine_location_tol(a, b)
    e = eps(max(abs(a), abs(b)))
    return max(min(100 * e, LOCATION_SHARE * (b - a)), 4 * e)
end

"""
    start_run_size(a, h) -> Float64

The size of the run that finds the regimes just after the start of an
invocation at `a` whose first trial has the size `h` (spec/methods.md §18.6,
D315): [`LOCATION_SHARE`](@ref) of the trial, but no less than the resolution
of the times there.
"""
start_run_size(a, h) = max(LOCATION_SHARE * h, 4 * eps(max(abs(a), abs(a + h))))

"""
What a group does next:

- `START`: the leading nodes and the limits at the trial's start.
- `ENTER`: the short run that finds the regimes an invocation starting on a
  threshold enters (D315).
- `WHOLE`: the trial's one substep; `FIRST`, `SECOND`: its two halves.
- `WHOLE_END`: the leading nodes at the end of the one substep (D223);
  `QUARTER`: one of the four quarters (D223).
- `ENDED`: the leading nodes at the end of the halves (D212).
- `TRY_FIRST`, `TRY_SECOND`: the halves of a location iterate, or of the run
  past the switch (D303).
- `DONE`: the invocation's end is reached; `TOO_SHORT`: the trial cannot be
  made shorter.
"""
@enum TrialPhase START ENTER WHOLE FIRST SECOND WHOLE_END QUARTER ENDED TRY_FIRST TRY_SECOND DONE TOO_SHORT

"""
One group's trials over an invocation that ends at `t1`: the `phase`, the
trial `[a, b]` with its midpoint `m`, and the scalars that decide the next
one. A time or size that is not set is NaN, which every comparison takes for
"no".
"""
struct Trials
    phase::TrialPhase
    a::Float64
    b::Float64
    m::Float64
    h::Float64          # the size asked for
    t1::Float64
    lim::Float64        # the start's limit
    proposal::Float64   # the next trial's size, as the last accepted one gives it
    expo::Float64       # 1 / (order + 1), D210
    locates::Bool       # trials are tested for crossing a switch
    rejected::Float64   # the end of the last rejected trial from this start
    stop::Float64       # an event trial's end
    probe::Float64      # the end of the trial that checks the error before a switch, until it has
    crossed::Float64    # the size of the trial that crossed
    k::Int              # the quarter in progress
    x::Float64          # the size of the location run in progress
end

function Trials(
        t::Trials; phase = t.phase, a = t.a, b = t.b, m = t.m, h = t.h, lim = t.lim, proposal = t.proposal,
        rejected = t.rejected, stop = t.stop, probe = t.probe, crossed = t.crossed, k = t.k, x = t.x
    )
    return Trials(phase, a, b, m, h, t.t1, lim, proposal, t.expo, t.locates, rejected, stop, probe, crossed, k, x)
end

"""The trials of an invocation over `[ta, tb]`, for a child of order `order`."""
Trials(ta::Float64, tb::Float64, order::Int, locates::Bool) = Trials(
    ta == tb ? DONE : START, ta, ta, ta, NaN, tb, Inf, NaN, 1 / (order + 1), locates, NaN, NaN, NaN, NaN, 0, NaN
)

"""Whether the trial in progress ends at a located switch."""
is_event(t::Trials) = !isnan(t.stop)
"""Whether it checks the error just before one."""
is_probe(t::Trials) = !isnan(t.probe)
"""Whether the next run is a trial's first."""
opens_trial(t::Trials) = t.phase === WHOLE || (t.phase === FIRST && is_event(t) && !is_probe(t))
"""Whether the first pair's size must be estimated at this start (D211)."""
needs_first_pair(t::Trials) = isnan(t.proposal)
"""Whether the trial's end is tested for crossing a switch."""
is_tested(t::Trials) = t.locates && !is_event(t)

"""The most a trial from `a` may take under the limit `lim`."""
trial_room(t::Trials, lim) = min(lim, t.t1 - t.a)

# The boundaries of the trial's quarters.
_quarter_times(t::Trials) = (t.a, t.a + (t.m - t.a) / 2, t.m, t.m + (t.b - t.m) / 2, t.b)

"""The interval of the run in progress."""
function run_span(t::Trials)
    q, k = _quarter_times(t), clamp(t.k, 1, 4)
    mid, last = t.a + t.x / 2, t.a + t.x
    p = t.phase
    p === START && return t.a, t.a
    p === FIRST && return t.a, t.m
    p === SECOND && return t.m, t.b
    p === QUARTER && return q[k], q[k + 1]
    p === ENTER && return t.a, last
    p === TRY_FIRST && return t.a, mid
    p === TRY_SECOND && return mid, last
    return t.a, t.b
end

# A trial of size `h` from `a`, or to where the location put it. A retry must
# shorten the interval, even within the landing tolerance.
function _begin(t::Trials)
    lands = isnan(t.rejected) & last(stop_rule(t.a, t.h, t.t1))
    b = ifelse(is_probe(t), t.probe, ifelse(is_event(t), t.stop, ifelse(lands, t.t1, t.a + t.h)))
    m = t.a + (b - t.a) / 2
    fits = (t.a < m) & (m < b) & (isnan(t.rejected) | (b < t.rejected))
    # An event trial takes its halves alone.
    first_run = ifelse(is_event(t) & !is_probe(t), FIRST, WHOLE)
    return Trials(t; b, m, phase = ifelse(fits, first_run, TOO_SHORT))
end

"""
The leading nodes ran at `a`, with the limit `lim`; `pair` is the first
pair's size where [`needs_first_pair`](@ref). A start on a threshold
(`on_threshold`) is entered by a short run first, where that is shorter than
the trial (D315).
"""
function started(t::Trials, lim, pair, on_threshold::Bool)
    proposal = ifelse(needs_first_pair(t), pair, t.proposal)
    h = min(proposal, lim, t.t1 - t.a)
    x = start_run_size(t.a, h)
    s = _begin(Trials(t; lim, proposal, h, x, rejected = NaN, stop = NaN, probe = NaN))
    enters = on_threshold & needs_first_pair(t) & (t.a + x < t.a + h)
    return Trials(s; phase = ifelse(enters, ENTER, s.phase))
end

entered(t::Trials) = _begin(t)
ran_whole(t::Trials) = Trials(t; phase = FIRST)
ran_first(t::Trials) = Trials(t; phase = SECOND)

"""
The halves ran, with the error `E`. A failed check before a switch is looked
at again, since the comparison can span a jump (D223).
"""
compared(t::Trials, E) = ifelse(is_probe(t) & isfinite(E) & (E > 1), Trials(t; phase = WHOLE_END), judged(t, E))

"""
The leading nodes ran at the end of the one substep, whose error is `E`: four
quarters follow when it ended in another regime than the trial's start
(`crossed`) and the times resolve them.
"""
function whole_ended(t::Trials, crossed::Bool, E)
    q = _quarter_times(t)
    resolved = (q[1] < q[2]) & (q[2] < q[3]) & (q[3] < q[4]) & (q[4] < q[5])
    return ifelse(crossed & resolved, Trials(t; phase = QUARTER, k = 1), judged(t, E))
end

"""A quarter before the last ran in the starting regime."""
ran_quarter(t::Trials) = Trials(t; k = t.k + 1)

_growth(t::Trials, E) = clamp(E^t.expo / _GROUP_GAMMA, 1 / _GROUP_QMAX, 1 / _GROUP_QMIN)

# The trial is accepted.
function _taken(t::Trials, E)
    q = ifelse(E == 0, 1 / _GROUP_QMAX, _growth(t, E))
    return Trials(
        t; proposal = ifelse(is_event(t), t.crossed, (t.b - t.a) / q),
        a = t.b, phase = ifelse(t.b == t.t1, DONE, START)
    )
end

"""
The trial's error `E` is known: the trial is taken, tested for crossing, made
again up to its switch once the check before it passed, or rejected.
"""
function judged(t::Trials, E)
    ok = E <= 1
    size = t.b - t.a
    h = ifelse(isfinite(E), size / _growth(t, E), size * _GROUP_QMIN)
    again = _begin(Trials(t; h = min(h, t.lim, t.t1 - t.a), rejected = t.b, stop = NaN, probe = NaN))
    passed = ifelse(is_tested(t), Trials(t; phase = ENDED), _taken(t, E))
    return ifelse(!ok, again, ifelse(is_probe(t), _begin(Trials(t; probe = NaN)), passed))
end

"""The leading nodes ran at the end of a tested trial of error `E` that did not cross."""
not_crossed(t::Trials, E) = _taken(t, E)

"""The next location run has the size `x`."""
try_size(t::Trials, x) = Trials(t; x, phase = TRY_FIRST)
tried_first(t::Trials) = Trials(t; phase = TRY_SECOND)

"""
The switch lies past the size `lo` and the event trial has the size `hi`: the
trial before the switch is checked first, where the times resolve it.
"""
function located(t::Trials, lo, hi)
    size = t.b - t.a
    stop = ifelse(hi == size, t.b, t.a + hi)
    left = t.a + lo
    mid = t.a + (left - t.a) / 2
    probe = ifelse((t.a < mid) & (mid < left), left, NaN)
    return _begin(Trials(t; stop, probe, crossed = size, h = stop - t.a))
end
