# A group of a grouped subcycle under `tolerance` (spec/methods.md §18.3,
# §18.6): the runs that its control ([`Trials`](@ref)) asks for, one at a
# time, and the values they leave. Every run is one or two passes of the same
# two pieces, the rest of the child over an interval and then its leading
# nodes at the interval's end.

"""
A trial's start: what every run of the trial begins from and what a discarded
one gives back. `y` holds the group's elements, `leading` the range of the
leading nodes' records there, as (before, last).
"""
mutable struct TrialStart
    const y::AbstractVector
    const history::Any
    const leading::Tuple{Int, Int}
    regime::Any
    # D212: every leaf holds the located regimes at their values here.
    preset::Dict{String, LocatedPreset}
    const controllers::Dict{String, ControllerState}
    const held::Vector{Any}
    const occ::Dict{String, Int}
    const pcur::Union{Nothing, Vector{Float64}}
    const counts::NTuple{4, Any}
    const outputs::Int
end

"""A location in progress (spec/methods.md §18.6, D212, D214, D215)."""
mutable struct TrialLocation
    const locator::SwitchLocator
    const monitors::Vector{Tuple{Int, Int, Float64}}
    # The regime at the end of the trial that crossed, and of the last
    # switched iterate (the trial's while none switched).
    const crossed::Any
    switched::Any
    switched_mid::Any
    const coarse::Float64
    const fine::Float64
    several::Bool
    close::Bool
    # The run in progress is the one past the switch (D303).
    margin::Bool
end

"""
One group's trials over an invocation: their `control`, what they read and
never change, and the values their runs leave.

The group's states (its start, whole step, halves, location iterates) are its
written elements `W` (D278, spec/methods.md §18.4). A run starts from one
placed in the state the group owns ([`_place!`](@ref)), and what it leaves is
taken back ([`_take!`](@ref)); the group's nodes write nothing outside `W`,
so the rest of that state stays the invocation's.
"""
mutable struct TrialLane
    control::Trials
    const run::Run
    const ctx::ExecCtx
    const node::GroupedSubcycleNode
    const group::Int
    const child::Node
    const W::Vector{Int}
    # Over the model state, and over `W`.
    const tol::Tolerances
    const tolW::Tolerances
    const frozen::Vector{Any}
    const kept::Union{Nothing, KeptChords}
    own::AbstractVector
    # The state the next trial starts from, before its leading nodes, or
    # after them when the last trial's end ran them (`carried`: their
    # history, records and regime).
    y::AbstractVector
    carried::Any
    # D212: the elements of the switching document's entries compared.
    masks::Any
    # The regimes at the start and the end of the trial that crossed: of the
    # event trial in progress, and of the one just accepted.
    event_from::Any
    pre_event::Any
    start::Union{Nothing, TrialStart}
    location::Union{Nothing, TrialLocation}
    # The run in progress: its context (the group's, or one off the tape),
    # the state and history it goes on from, and the regime at its end.
    at::ExecCtx
    u::AbstractVector
    history::Any
    regime::Any
    # What the trial's runs left: the one substep and its parameters, the
    # regime at the midpoint, the halves, their error, and the range of the
    # records of the leading nodes at the midpoint.
    y1::Union{Nothing, AbstractVector}
    p1::Union{Nothing, Vector{Float64}}
    middle::Any
    y2::AbstractVector
    E::Float64
    second::Tuple{Int, Int}
    # The records before the leading nodes in progress, and what else those
    # at a tested trial's end change.
    before::Int
    before_end::Any
    # What the runs share: the trial's held observeds (D209), the Jacobians
    # from one start point (D219, D273), a probe's quarters' own (D223), and
    # the pair of halves (D273).
    holds::Union{Nothing, TrialHolds}
    jacobians::Union{Nothing, TrialJacobians}
    quarters::Union{Nothing, TrialJacobians}
    pair::Int
    substeps::Int
    trials::Int
    rejected::Int
    unstable::Union{Nothing, RunFailure}
end

function TrialLane(run, ctx, node::GroupedSubcycleNode, γ, u, ta, tb, kept)
    child, (reltol, abstol, nameds) = node.children[γ], node.tol
    # A named tolerance's values are those at each trial's start, set in the
    # group's own vector (spec/run-config.md §4.2).
    tol = Tolerances(
        reltol, nameds[γ] === nothing ? abstol : copy(abstol), node.errdofs[γ], nothing, node.skipdofs[γ], nameds[γ]
    )
    # Without `group` the child may write anywhere, and `W` is every element.
    W = isempty(node.writes) ? collect(eachindex(u)) : node.writes[γ]
    posW = Dict(d => i for (i, d) in enumerate(W))
    inW(dofs) = Int[get(() -> throw(ArgumentError("subcycle $(node.id): error element $d is not written by group $γ")), posW, d) for d in dofs]
    tolW = Tolerances(reltol, abstol[W], inW(tol.dofs), nothing, inW(tol.skipped))
    frozen = collect(Any, Iterators.flatten(values(frozen_operators(run, allnodes(child)))))
    y = u[W]
    return TrialLane(
        Trials(ta, tb, node.order, node.locate !== nothing), run, ctx, node, γ, child, W, tol, tolW, frozen, kept,
        u, y, nothing, node.locate === nothing ? nothing : locate_masks(node.locate), nothing, nothing, nothing, nothing,
        ctx, u, nothing, nothing, nothing, nothing, nothing, y, NaN, (0, 0), 0, nothing,
        nothing, nothing, nothing, 0, 0, 0, 0, nothing
    )
end

"""The state the group owns, with `s` at the group's elements."""
_place!(l::TrialLane, s) = (l.own[l.W] = s; l.own)
"""The group's elements of the state `r` a run left, which the group owns from here on."""
_take!(l::TrialLane, r) = (l.own = r; r[l.W])

_records(l::TrialLane) = length(l.ctx.mode.tape.records)
_counts(run) = (run.accepted, run.rejected, run.nf, run.q)

"""
Group `γ`'s substeps by step doubling (spec/methods.md §18.3): from `a`, the
pair of one substep over `[a, b]` and two over its halves, accepted when the
scaled RMS of their difference over the error elements is at most 1. The
single substep runs on a scratch tape, and a rejected pair's records are
removed; their changes to persistent state and run statistics are discarded.
"""
function _group_tolerance!(run, ctx, node::GroupedSubcycleNode, γ, u, ta, tb, profiled, failed, kept)
    l = TrialLane(run, ctx, node, γ, u, ta, tb, kept)
    return _group_tolerance!(l, profiled, failed)
end

function _group_tolerance!(l::TrialLane, profiled, failed)
    γ = l.group
    try
        while l.control.phase !== DONE
            failed !== nothing && γ > failed[] && return nothing
            trial_run!(l)
        end
    finally
        _profile_group_count(profiled, γ, (l.substeps, l.rejected, l.trials))
    end
    return _place!(l, l.y), l.substeps
end

"""Makes the run the group's control asks for, and takes the control to the next."""
function trial_run!(l::TrialLane)
    _open_run!(l)
    mode, quarter = l.node.reuse_jacobian, l.control.phase === QUARTER
    # A probe's quarters each factor their own matrix, even inside another pair.
    go() = quarter && mode === :trial ? task_local_storage(() -> _run_pieces!(l), :esi_trial_role, nothing) : _run_pieces!(l)
    mode === :off ? go() : task_local_storage(go, :esi_jac_reuse, quarter && mode === :start ? l.quarters : l.jacobians)
    return nothing
end

_new_jacobians(l::TrialLane) = l.node.reuse_jacobian === :off ? nothing :
    TrialJacobians(l.control.a, l.W, l.node.reuse_jacobian === :trial)
_new_holds(l::TrialLane) = trial_holds(l.node.hold, l.start.preset)

"""A context off the tape, from the trial's start."""
function _scratch(l::TrialLane)
    c = l.ctx
    return ExecCtx(
        c.k, c.Δmacro, copy(l.start.occ), ForwardMode(Tape(), l.node.controllers[l.group]),
        c.increment_params, nothing, c.min_map_time
    )
end

"""The run in progress begins at the trial's start."""
_from_start!(l::TrialLane) = (l.u = _place!(l, l.start.y); l.history = l.start.history; nothing)

# What precedes a run's first node.
function _open_run!(l::TrialLane)
    t, phase = l.control, l.control.phase
    if opens_trial(t)
        l.trials += 1
        # D209: the trial's held observeds, from its first step on.
        l.holds = _new_holds(l)
    end
    if phase === START
        l.unstable = nothing
        l.at, l.start, l.location, l.event_from = l.ctx, nothing, nothing, nothing
        # Kept until an accepted pair moves the start.
        l.jacobians = _new_jacobians(l)
        l.y1 = l.p1 = l.middle = nothing
        l.u = _place!(l, l.y)
    elseif phase === WHOLE
        l.at = _scratch(l)
        _from_start!(l)
    elseif phase === FIRST
        l.at, l.pair = l.ctx, new_pair()
        _from_start!(l)
    elseif phase === ENTER || phase === TRY_FIRST
        l.at, l.pair, l.holds = _scratch(l), new_pair(), _new_holds(l)
        _from_start!(l)
    elseif phase === WHOLE_END
        _discard!(l)
        l.run.pcur = l.p1
        l.at = _scratch(l)
        l.u = _place!(l, l.y1)
    elseif phase === QUARTER && t.k == 1
        l.at, l.holds = _scratch(l), _new_holds(l)
        l.quarters = _new_jacobians(l)
        _from_start!(l)
    elseif phase === ENDED
        l.before_end = (copy(l.ctx.occ), l.run.pcur, _counts(l.run), length(l.run.pending_outputs), _records(l))
        l.u = _place!(l, l.y2)
    elseif phase === TOO_SHORT
        l.unstable === nothing || throw(l.unstable)
        throw(RunFailure("DtLessThanMin", "subcycle $(l.node.id): cannot bisect a shorter trial at t = $(t.a) with h = $(t.h)"))
    end
    return nothing
end

"""Whether the run in progress evaluates the located regimes after its leading nodes."""
function _wants_regime(l::TrialLane)
    phase = l.control.phase
    l.node.locate === nothing && return false
    # After an event, the regime of the switched iterate the event trial
    # repeats: its end is in it by construction, which a fresh evaluation need
    # not confirm where the regime comes of a solve converged only to its
    # tolerance.
    phase === START && return l.pre_event === nothing
    phase === FIRST && return is_tested(l.control)
    # Only the bracket search needs the midpoint's regime.
    phase === TRY_FIRST && return !l.location.margin
    return true
end

function _run_pieces!(l::TrialLane)
    run, node, child, phase = l.run, l.node, l.child, l.control.phase
    a, b = run_span(l.control)
    ran = try
        if !(phase in (START, WHOLE_END, ENDED))
            role = phase === FIRST || phase === TRY_FIRST ? :first : phase === SECOND || phase === TRY_SECOND ? :second : :none
            l.u = with_trial_holds(l.holds) do
                # D273: the second half takes the first's factors.
                with_trial_role(() -> _rest(run, l.at, node, child, l.history, l.u, a, b), node.reuse_jacobian === :trial && role !== :none, role, l.pair)
            end
            _rested!(l)
        end
        l.before = _records(l)
        if !(phase in (WHOLE, SECOND)) && !(phase === START && l.carried !== nothing)
            with_trial_holds(l.holds) do
                l.u, l.history = _lead(run, l.at, node, child, l.u, b)
                l.regime = _wants_regime(l) ? locate_eval(node.locate, l.u, _params(run, l.ctx.mode), b) : nothing
            end
        end
        true
    catch err
        # A non-finite leaf step rejects the pair like a non-finite error
        # (spec/methods.md §18.3).
        if phase in (WHOLE, FIRST, SECOND) && err isa RunFailure && err.fixed_step && err.retcode == "Unstable"
            return _judge!(l, judged(l.control, Inf), err)
        end
        # Where the error of a check before a switch is looked at again, a
        # failure only leaves the question open.
        phase in (WHOLE_END, QUARTER) && err isa Union{RunFailure, DomainError} || rethrow()
        false
    end
    _close_run!(l, ran)
    return nothing
end

# The rest of the child ran: what a run leaves before its leading nodes, and
# the end of the trial's holds.
function _rested!(l::TrialLane)
    phase = l.control.phase
    if phase === WHOLE
        l.y1 = _take!(l, l.u)
    elseif phase === SECOND
        l.y2 = _take!(l, l.u)
    elseif phase === QUARTER && l.control.k == 4
        l.y1 = _take!(l, l.u)
    end
    (phase in (SECOND, ENTER, TRY_SECOND) || phase === QUARTER && l.control.k == 4) && (l.holds = nothing)
    return nothing
end

"""Whether the regime `r` differs from the trial's start's where the group compares them."""
_changed(l::TrialLane, r) = any(locate_changed(l.node.locate, l.masks, l.start.regime, r))

# The run ended (`ran`: without a failure that leaves its question open): what
# its outcome changes.
function _close_run!(l::TrialLane, ran::Bool)
    t, phase = l.control, l.control.phase
    if phase === START
        _start_trial!(l)
    elseif phase === ENTER
        _discard!(l)
        if _changed(l, l.regime)
            l.start.regime = l.regime
            l.start.preset = locate_presets(l.node.locate, l.regime)
            # The Jacobians of the run are those of the regimes left, and so
            # are the solves' kept ones (spec/methods.md §18.3).
            clear_chords!(l.kept)
            l.jacobians = _new_jacobians(l)
        end
        l.control = entered(t)
    elseif phase === WHOLE
        # Compared with the halves. Before a switch they are compared on its
        # near side.
        is_probe(t) && (l.p1 = l.run.pcur)
        _restore!(l)
        l.control = ran_whole(t)
    elseif phase === FIRST
        # D215: a trial tested for crossing is tested at its midpoint too,
        # after the leading nodes there.
        l.second, l.middle = (l.before, _records(l)), l.regime
        l.control = ran_first(t)
    elseif phase === SECOND
        s = l.start
        # Near a switch at the trial's start, the regime labels can differ
        # even when the states agree to tolerance.
        l.E = l.y1 !== nothing ? error_norm(_pair_difference(l.y2, l.y1), s.y, l.y2, l.tolW) :
            all(j -> isfinite(l.y2[j]), l.tolW.dofs) && all(j -> isfinite(l.y2[j]), l.tolW.skipped) ? 0.0 : NaN
        _judge!(l, compared(t, l.E))
    elseif phase === WHOLE_END
        # D223: a failed comparison across regimes can include a jump.
        # Estimate the error of the two halves against four quarters in the
        # starting regime. Passing probes do not need the extra leading solve
        # on the coarse endpoint.
        to = whole_ended(t, ran && _changed(l, l.regime), l.E)
        to.phase === QUARTER && _discard!(l)
        _judge!(l, to)
    elseif phase === QUARTER
        # Only when every boundary remains in that regime do they say
        # anything.
        in_regime = ran && !_changed(l, l.regime)
        if in_regime && t.k < 4
            l.control = ran_quarter(t)
        else
            in_regime && (l.E = 2 * error_norm(_pair_difference(l.y1, l.y2), l.start.y, l.y2, l.tolW))
            _judge!(l, judged(t, l.E))
        end
    elseif phase === ENDED
        _test_crossing!(l)
    elseif phase === TRY_FIRST
        l.middle = l.regime
        l.control = tried_first(t)
    elseif phase === TRY_SECOND
        _discard!(l)
        w = l.location
        if w.margin
            _located!(l, t.x, l.regime)
        else
            # D215: switched at its midpoint or its end.
            switched = _changed(l, l.middle) || _changed(l, l.regime)
            locator_update!(w.locator, t.x, switched, run_phi(w.monitors, l.middle, l.regime))
            if switched
                w.switched_mid, w.switched = l.middle, l.regime
                w.several = _several_switched(l.node.locate, l.masks, l.start.regime, (l.middle, l.regime))
            end
            _next_location!(l)
        end
    end
    return nothing
end

# The leading nodes ran at `a`, unless the accepted trial that ended there ran
# them: the trials from there begin.
function _start_trial!(l::TrialLane)
    run, node, loc, a = l.run, l.node, l.node.locate, l.control.a
    if l.carried === nothing
        y, history, leading = _take!(l, l.u), l.history, (l.before, _records(l))
        accept_chords!(l.kept)
        regime = loc === nothing ? nothing : l.pre_event === nothing ? l.regime : deepcopy(l.pre_event[2])
    else
        y = l.y
        history, leading, regime = l.carried
        l.carried = nothing
    end
    p = _params(run, l.ctx.mode)
    lim = first(limit_value(node.probs[l.group], node.limits[l.group], _place!(l, y), p, a))
    if l.tol.named !== nothing
        fill_named!(l.tol, _place!(l, y), p, a)
        l.tolW.abstol .= view(l.tol.abstol, l.W)
    end
    # Estimate the first pair after the leading nodes unless configured.
    first_trial = needs_first_pair(l.control)
    pair = NaN
    if first_trial
        most = trial_room(l.control, lim)
        pair = node.first_step === nothing ? _first_pair(run, l.ctx, l.child, _place!(l, y), p, a, most, l.tol, node.order) :
            _first_pair_size(a, min(node.first_step, most), most)
    end
    l.start = TrialStart(
        y, history, leading, regime, loc === nothing ? Dict{String, LocatedPreset}() : locate_presets(loc, regime),
        Dict{String, ControllerState}(k => copy(v) for (k, v) in node.controllers[l.group]), Any[copy(f.held) for f in l.frozen],
        # Parameter maps replace the current vector, so rollback can retain it.
        copy(l.ctx.occ), run.pcur, _counts(run), length(run.pending_outputs)
    )
    # D315: an invocation that starts on a threshold takes the regimes the
    # solution enters, those after a short run.
    l.control = started(l.control, lim, pair, first_trial && loc !== nothing && locate_on_threshold(loc, l.masks, regime))
    return nothing
end

"""The leaves' persistent state and the parameters are the trial's start's."""
function _restore!(l::TrialLane)
    s, ctrls = l.start, l.node.controllers[l.group]
    empty!(ctrls)
    for (k, v) in s.controllers
        ctrls[k] = copy(v)
    end
    for (f, v) in zip(l.frozen, s.held)
        copyto!(f.held, v)
        fill!(f.pending, nothing)
    end
    l.run.pcur = s.pcur
    # D310: what a discarded run formed is given up.
    discard_chords!(l.kept)
    return nothing
end

"""Nothing of a trial remains: rejected, crossed, or a location iterate."""
function _discard!(l::TrialLane)
    s, run = l.start, l.run
    truncate_tape!(l.ctx.mode.tape, s.leading[2])
    empty!(l.ctx.occ)
    merge!(l.ctx.occ, s.occ)
    _restore!(l)
    run.accepted, run.rejected, run.nf, run.q = s.counts
    resize!(run.pending_outputs, s.outputs)
    return nothing
end

"""The leading nodes' records of the trial `t` take their substeps' Δ (D182)."""
function _stamp_trial!(l::TrialLane, t::Trials)
    tape = l.ctx.mode.tape
    _solve_dt!(tape, l.start.leading..., t.b - t.a)
    _solve_dt!(tape, l.second..., t.b - t.m)
    l.substeps += 2
    return nothing
end

# A trial was judged, and its control is now `to`: what the outcome changes
# besides it.
function _judge!(l::TrialLane, to::Trials, unstable = nothing)
    was, l.control = l.control, to
    if to.phase === START || to.phase === DONE
        # Accepted, without a test for crossing.
        _stamp_trial!(l, was)
        l.y, l.pre_event = l.y2, l.event_from
        # D310: past a located switch the solves' equations are others; each
        # forms its own Jacobian again.
        l.pre_event === nothing ? accept_chords!(l.kept) : clear_chords!(l.kept)
    elseif !(to.phase in (WHOLE_END, QUARTER, ENDED))
        # The check before a switch passed, or the trial was rejected.
        _discard!(l)
        l.y1 = nothing
        if !is_event(to)
            l.unstable = unstable
            l.rejected += 1
            l.event_from = nothing
        end
    end
    return nothing
end

# D212: a trial not located is tested for crossing at its end, after the
# leading nodes the next trial starts from, and (D215) at its midpoint: a
# trial whose midpoint is past a switch can end in the regime it started in,
# its maps and solves having taken the new one at the midpoint and its leaves
# the held one after it.
function _test_crossing!(l::TrialLane)
    t, run, loc, ra = l.control, l.run, l.node.locate, l.start.regime
    yb, rb = _take!(l, l.u), l.regime
    # Right after an event, the elements it changed that change again are
    # taken held, for the rest of the invocation.
    l.masks, all_changed, changed = locate_trial_changes(loc, l.masks, l.pre_event, ra, rb, l.middle)
    if any(changed)
        # It crossed: located, neither accepted nor rejected.
        _discard!(l)
        mon = locate_monitors(loc, l.masks, changed, ra, rb, l.middle)
        coarse = location_tol(t.a, t.b, first(l.node.tol))
        fine = min(coarse, fine_location_tol(t.a, t.b))
        several = _several_switched(loc, l.masks, ra, (l.middle, rb))
        sl = SwitchLocator(t.b - t.a, coarse, located_phi(mon, ra), run_phi(mon, l.middle, rb), !isempty(mon))
        l.location = TrialLocation(sl, mon, rb, rb, l.middle, coarse, fine, several, false, false)
        return _next_location!(l)
    end
    # Not crossed, or, right after an event, crossed only the switches it took
    # again: back (a sliding surface, where both regimes drive the state to
    # the switch) or once more (a switch the event did not take, as where the
    # regime comes of a solve converged only to its tolerance). That trial is
    # taken held, as without `locate` (D209).
    any(all_changed) && Threads.atomic_add!(LOCATE_STATS[2], 1)
    _stamp_trial!(l, t)
    l.control = not_crossed(t, l.E)
    occ, pcur, counts, outputs, records = l.before_end
    if l.control.phase === DONE
        # No trial follows in this invocation: the state at the end is the
        # halves', as without `locate`, and the run of the leading nodes there
        # is dropped (the next invocation runs them at its own start).
        truncate_tape!(l.ctx.mode.tape, records)
        empty!(l.ctx.occ)
        merge!(l.ctx.occ, occ)
        run.pcur = pcur
        run.accepted, run.rejected, run.nf, run.q = counts
        resize!(run.pending_outputs, outputs)
        l.y = l.y2
    else
        l.y, l.carried = yb, (l.history, (records, _records(l)), rb)
    end
    accept_chords!(l.kept)
    l.pre_event = nothing
    return nothing
end

"""
    _next_location!(l::TrialLane)

The next run of a location (spec/methods.md §18.6, D212, D214, D215): an
iterate of the bracket `(lo, hi]` of trial sizes, at most
[`location_tol`](@ref) wide at the end, such that the second run of a trial
of size `lo` is in the regime of its start at its midpoint and its end and
that of size `hi` is not. Each iterate runs the two halves from the trial's
start off the tape under the trial holds, evaluates the switching document
after the leading nodes at its midpoint and at its end, and is discarded.
`SwitchLocator` picks the iterates from `φ` over the monitors, the bracket
kept by whether the regime changed. One more run, [`LOCATION_SHARE`](@ref) of
the trial past the bracket, then resolves the switches that rounding splits
at its end (D303). A bracket still wider than the tolerance after the
locator's 200 iterates ends the run with `LocationFailure` (spec/methods.md
§12).
"""
function _next_location!(l::TrialLane)
    t, w = l.control, l.location
    sl = w.locator
    lo, hi = sl.lo[1], sl.hi[1]
    # Refine until the bracket isolates one switch. A second switch in
    # the margin requires the fine width throughout (spec/methods.md §18.6).
    if w.several && hi - lo <= w.coarse && sl.tol > w.fine
        locator_tighten!(sl, w.fine)
    end
    tol = w.several || w.close ? sl.tol : w.coarse
    x = hi - lo > tol ? locator_next(sl) : nothing
    if x !== nothing
        Threads.atomic_add!(LOCATE_STATS[3], 1)
        l.control = try_size(t, x)
        return nothing
    end
    hi - lo > tol && throw(
        RunFailure(
            "LocationFailure",
            "subcycle $(l.node.id): the switch of a trial from t = $(t.a) to $(t.b) is bracketed in ($(t.a + lo), $(t.a + hi)] after $(locator_iterates(sl)) iterates, wider than $tol (spec/methods.md §18.6)"
        )
    )
    # D303: at `hi` rounding decides which of the switches of one quantity
    # have switched. Past it by the margin all have, and the event trial ends
    # there.
    h = t.b - t.a
    x = hi + max(LOCATION_SHARE * h, w.fine)
    x < h || return _located!(l, h, w.crossed)
    w.margin = true
    l.control = try_size(t, x)
    return nothing
end

"""
The run past the switch, of size `x`, ended in the regime `past`: the event
trial takes its size, or, back in the start's regime there, that of the
switched iterate.
"""
function _located!(l::TrialLane, x, past)
    w = l.location
    sl = w.locator
    if sl.hi[1] - sl.lo[1] > w.fine &&
            _several_switched(l.node.locate, l.masks, l.start.regime, (w.switched_mid, w.switched, past))
        w.margin && Threads.atomic_add!(LOCATE_STATS[3], 1)
        w.close, w.margin = true, false
        locator_tighten!(sl, w.fine)
        return _next_location!(l)
    end
    w.margin && Threads.atomic_add!(LOCATE_STATS[4], 1)
    hi, regime = _changed(l, past) ? (x, past) : (sl.hi[1], l.location.switched)
    Threads.atomic_add!(LOCATE_STATS[1], 1)
    # The error just before the switch is verified before the event pair
    # across it is taken.
    l.event_from = (l.start.regime, regime)
    l.y1 = nothing
    l.control = located(l.control, sl.lo[1], hi)
    return nothing
end

"""
`a .- b` taken element by element where it is read, not formed: the error
norm of a pair reads it only at the group's error elements.
"""
_pair_difference(a, b) = Broadcast.instantiate(Broadcast.broadcasted(-, a, b))
