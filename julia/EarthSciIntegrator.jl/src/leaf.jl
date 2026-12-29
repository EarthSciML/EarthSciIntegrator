# A leaf invocation: the step loop of spec/methods.md §8–§12 (forward), and
# its replay from the tape (spec/tape.md §3).

"""
    stop_rule(t, h, ts) -> (h′, isstop)

spec/methods.md §10: with `d = ts - t` and `tol = 100 eps(max(|t|, |ts|))`, the
step is ordinary when `h + tol < d`; otherwise it is a stop step of size
`min(h, d)` whose end time is `ts` exactly.
"""
@inline function stop_rule(t::Float64, h::Float64, ts::Float64)
    d = ts - t
    tol = 100 * eps(max(abs(t), abs(ts)))
    h + tol < d && return h, false
    return min(h, d), true
end

# A step size with a tangent (spec/adjoint.md §2.3): a stop step ends at `ts`,
# whatever its start, so its size moves against the start.
@inline function stop_rule(t::T, h::T, ts::Float64) where {T <: ForwardDiff.Dual}
    v, isstop = stop_rule(_f64(t), _f64(h), ts)
    return isstop ? T(v, ForwardDiff.partials(ts - t)) : h, isstop
end

"""
    at_recorded(h, t, steps, n) -> h

`h`, the size of an attempt that may become accepted step `n`, with the value
recorded in `steps` when the two agree to a relative 1e-6, or to the
tolerance a crossing is located to (spec/methods.md §16.6), its tangent kept.
A document's dual evaluation may differ from the run's in the last bits
(spec/operator-interface.md §9), and so may the sizes computed from it; this
keeps the difference from growing over the steps.
"""
at_recorded(h, t, ::Nothing, n) = h
function at_recorded(h::T, t, steps, n) where {T <: ForwardDiff.Dual}
    n <= length(steps) || return h
    v = steps[n][2]
    return abs(_f64(h) - v) <= max(1.0e-6 * abs(v), 100 * eps(abs(_f64(t)))) ? T(v, ForwardDiff.partials(h)) : h
end

"""The first stop strictly after `t`; `stops` is sorted and ends with the interval end."""
@inline function next_stop(stops::Vector{Float64}, t::Float64)
    for s in stops
        s > t && return s
    end
    return last(stops)
end

"""Fixed substep size of a non-adaptive leaf over an interval of length `Δ`."""
fixed_dt(leaf::LeafNode, Δ) = leaf.dt isa Float64 ? leaf.dt : Δ

"""
    proposal_base(hc, h, isstop, prev_accepted, t, dtmin, dtmax) -> size

The step size the controller's proposal after an accepted step is computed
from (spec/methods.md §8.6, D61). For a stop step shortened from the
controller's size `hc` to `h`, it is `h` raised to `max(dtmin, eps(t))` when
the leaf's previous attempt was accepted, and `hc` when this attempt is the
leaf's first of the run or follows a rejection. OrdinaryDiffEqCore 4.19.0
restores the size `modify_dt_for_tstops!` saved; after an accepted step that
function runs twice (`apply_step!`, then `loopheader!` after
`fix_dt_at_bounds!`), so the second call saves the shortened, clamped size.
"""
proposal_base(hc, h, isstop::Bool, prev_accepted::Bool, t, dtmin, dtmax) =
    !isstop ? h : prev_accepted ? fix_dt_at_bounds(h, t, dtmin, dtmax) : hc

"""
    LeafOutcome

A forward leaf invocation's result: end state, its tape record, the number of
right-hand-side evaluations, and the states at interior stops.
"""
struct LeafOutcome{T <: Real}
    u::Vector{T}
    record::LeafRecord
    nf::Int
    interior::Vector{Tuple{Float64, Vector{T}}}
    q::T                # the increment of the integrated functional over the invocation (0 without one)
end

_domain_violation(leaf::LeafNode, u) = any(j -> u[j] < 0, leaf.nonnegative)

"""Clip the listed DOFs at zero; returns the ascending 0-based indices of the DOFs clipped."""
function _clip!(leaf::LeafNode, u)
    clipped = Int[]
    for j in leaf.nonnegative
        if u[j] < 0
            push!(clipped, j - 1)
            u[j] = zero(eltype(u))
        end
    end
    return sort!(clipped)
end

"""
    method_step(leaf, f!, p, u, t, h, k1, adaptive, hist, sw; estimate = adaptive) -> StepResult

One forward step attempt with the leaf's method: [`erk_step`](@ref),
[`rosenbrock_step`](@ref), [`sdirk_step`](@ref) or [`one_stage_step`](@ref)
(θ-method, IMEX Euler). `hist` is BackwardEuler's previous accepted step. `f!(out, u, t)` is the right-hand side with the
step's parameters `p`. `adaptive` sets the stages and the Newton mode;
`estimate` whether the error estimate is formed (not on a location step,
spec/methods.md §16.6).
"""
function method_step(leaf::LeafNode, f!, p, u, t, h, k1, adaptive::Bool, hist = nothing, sw = nothing; estimate::Bool = adaptive, workspace = nothing, end_value::Bool = true)
    m = leaf.method
    m isa RosenbrockMethod &&
        return rosenbrock_step(m, rosenbrock_context(leaf, sw), u, p, t, h, k1, adaptive, leaf.tol; ψ = leaf.ψ, estimate, workspace, end_value)
    m isa SDIRKMethod && return sdirk_step(m, implicit_context(leaf, sw), u, p, t, h, adaptive, hist; ψ = leaf.ψ, estimate)
    m isa Union{ThetaMethod, IMEXEulerMethod} && return one_stage_step(m, implicit_context(leaf, sw), u, p, t, h; ψ = leaf.ψ)
    m isa ShuOsherERK && return erk_step(m, f!, u, t, h, k1, adaptive, leaf.tol; ψ = leaf.ψ, estimate, workspace, end_value)
    return erk_step(m, f!, u, t, h, k1, adaptive, leaf.tol; ψ = leaf.ψ, estimate, end_value)
end

# The switched operator and linear solver are fixed across attempts in a leaf.
function forward_attempt(ctx, leaf, fsw, p, u, t, h, k1, adaptive, hist, sw, estimate, workspace, end_value::Bool = true, kept = nothing)
    prev = set_step_start!(t)
    try
        if ctx isa RosenbrockContext
            return rosenbrock_step(leaf.method, ctx, u, p, t, h, k1, adaptive, leaf.tol; ψ = leaf.ψ, estimate, workspace, end_value, kept)
        end
        return method_step(leaf, fsw(p), p, u, t, h, k1, adaptive, hist, sw; estimate, workspace, end_value)
    finally
        set_step_start!(prev)
    end
end

"""
    leaf_switching(leaf, p) -> Union{Nothing, SwitchState}

The switching state of an invocation of `leaf` (spec/methods.md §16): an
adaptive leaf over the whole state's operators, not a DAE's, whose
operators have switching surfaces; `nothing` otherwise. `p` is the plan's
parameter vector, whose length says where the shifts go.
"""
function leaf_switching(leaf::LeafNode, p)
    (is_adaptive(leaf) && leaf.dae === nothing && leaf.scope === nothing) || return nothing
    return SwitchState(leaf.ops, length(p), !(leaf.method isa RosenbrockMethod))
end

"""
The monitors after an accepted step from `ta` of size `h` that ends at `(u, t)`
(spec/methods.md §16.6): when a monitor crossed, the decisions there.
Returns the monitors at `(u, t)` in the (new) mode and whether the mode
changed, which drops the stored first-same-as-last value.
"""
function sw_after_step!(sw::SwitchState, mon, u, p, ta, t, h)
    return with_step_start(ta) do
        stop = monitors(sw, u, p, t)
        sw_crossed(mon, stop) || return stop, false
        before = sw.mode
        sw_after!(sw, mon, stop, u, p, t)
        return monitors(sw, u, p, t), !(sw.mode == before)
    end
end

"""The mode and monitors at the start of an invocation (spec/methods.md §16.3, §16.6)."""
function sw_begin!(sw::SwitchState, u, p, ta, Δ)
    return with_step_start(ta) do
        sw.scale = Δ
        sw_start!(sw, u, p, ta)
        monitors(sw, u, p, ta)
    end
end

"""
    needs_end_value(leaf, isroot) -> Bool

Whether a step of `leaf` evaluates the end-of-step value f(u_{n+1}, tₙ + h)
of a first-same-as-last method (spec/methods.md §3.3, D263): not on a leaf
that takes exactly one step per invocation (`dt: "step"` or `"accumulated"`)
and is not the schedule's root, the only leaf given interior stops. Such a
leaf never takes a second step in an invocation and forms no error estimate,
so nothing reads the value. A property of the plan, fixed when it is loaded.
"""
needs_end_value(leaf::LeafNode, isroot::Bool) = isroot || !(leaf.dt === :step || leaf.dt === :accumulated)

# A vector's values, for the switching decisions, which are taken on them.
_values(x) = eltype(x) <: Float64 ? x : map(primal, x)

"""
    crossing_size(leaf, sw, mon, u, p, t, hi, step) -> h

The size `hi` of an event step (spec/methods.md §16.6) with its tangent
(spec/adjoint.md §2.3). The step from `(u, t)` ends where the switching
function `g` of the surface it reaches is 0, so with `τ = t + h` its end,
`dτ = -(dg at τ held) / (dg/dτ)`, both through the step, and `dh = dτ - dt`.
Where no moving input reaches `g` at a held `τ`, the crossing's time is fixed,
whatever its rate. `step(u, p, x)` takes the step of size `x`.
"""
function crossing_size(leaf, sw, mon, u::Vector{T}, p, t::T, hi::Float64, step) where {T <: ForwardDiff.Dual}
    ended = -ForwardDiff.partials(t)
    refuse(why) = throw(
        UnsupportedError(
            "sensitivities with dt_tangents = true: the time at which leaf $(leaf.id) crosses a switching surface " *
                "after t = $(_f64(t)) has no derivative: $why (spec/adjoint.md §2.3)"
        )
    )
    function g(u, p, t, h)
        end_ = step(u, p, t, h)
        end_ === nothing && refuse("the step to it fails")
        return with_step_start(() -> switching_values(sw, end_, p, t + h), t)
    end
    held = g(u, p, t, T(hi, ended))
    # The surface reached first, the smallest monitor (§16.6).
    at = [i for i in eachindex(held) if mon[i] >= 0]
    i = argmin(i -> sw.mode.side[i] * _f64(held[i]), at)
    moved = ForwardDiff.partials(held[i])
    iszero(moved) && return T(hi, ended)
    # The size alone moves: no tangent in the state, parameters, data or start.
    still(x) = T.(_values(x))
    alone = T(hi, ForwardDiff.Partials(ntuple(_ -> 1.0, Val(ForwardDiff.npartials(T)))))
    rate = task_local_storage(FORCING_TANGENT_KEY, nothing) do
        task_local_storage(:esi_crossing_rate, true) do
            ForwardDiff.partials(g(still(u), still(p), T(_f64(t)), alone)[i])[1]
        end
    end
    (iszero(rate) || !isfinite(rate)) && refuse("the switching function's rate there is $rate")
    return T(hi, ended - moved / rate)
end

"""
    leaf_forward(leaf, cs, u, p, ta, tb, path, Δmacro, stops; sample, end_value, step_params, recorded) -> LeafOutcome

Advance `leaf` over `[ta, tb]` from `u` with its controller (state `cs`,
persistent across invocations). `stops` are the stops inside the interval,
sorted, ending with `tb` (spec/methods.md §10). `p` already has the `node` and
`macro` bindings applied. When supplied, `step_params(h)` provides the
parameters with the leaf step binding for an attempt of size `h`.

With `cs`, `u0` and `p` in dual numbers, the step sizes, the times and the
controller carry tangents: the adaptive map of spec/adjoint.md §2.3. Every
decision is taken on the values, so the steps are the ones of the run in f64,
whose accepted steps `recorded` gives ([`at_recorded`](@ref)).
"""
function leaf_forward(
        leaf::LeafNode, cs::StepController{T}, u0::Vector{T}, p, ta::Float64, tb::Float64,
        path::String, Δmacro::Float64, stops::Vector{Float64}; sample = nothing, end_value::Bool = true, step_params = nothing,
        recorded = nothing
    ) where {T <: Real}
    held = any(holds, leaf.ops.ops)
    function advance(workspace)
        integrate() = _leaf_forward(leaf, cs, u0, p, ta, tb, path, Δmacro, stops, held, workspace, sample, end_value, step_params, recorded)
        return held ? with_held_inputs(integrate) : integrate()
    end
    m = leaf.method
    if T === Float64 && (m isa ShuOsherERK || (m isa RosenbrockMethod && leaf.linsolve.kind in (:block_lu, :static_block_lu) && structure(leaf.ops) isa Union{BlockDiagonalStructure, CellBlockStructure} && eltype(p) === Float64))
        return with_workspace(advance, m)
    end
    return advance(nothing)
end

function _leaf_forward(leaf, cs::StepController{T}, u0, p, ta, tb, path, Δmacro, stops, held, workspace, sample, end_value::Bool, step_params, recorded) where {T}
    tab = leaf.tab
    adaptive = is_adaptive(leaf)
    cc = tab.controller
    Δ = tb - ta
    dtmax = something(leaf.dtmax, Δ)
    dtmin = leaf.dtmin
    rec = LeafRecord(path, ta, Δ, NTuple{2, Float64}[], 0, 0, "Success", Pair{Int, Vector{Int}}[])
    interior = Tuple{Float64, Vector{T}}[]
    u = copy(u0)
    t = convert(T, ta)
    nf = 0
    qint = zero(T)      # the integrated functional's increment (`q` is the controller's factor below)
    # spec/methods.md §3.3: the stored first-same-as-last value f(u_{n+1}) is
    # invalid at entry to every invocation. It was evaluated with the "leaf"
    # bindings of the step that produced it (size `fsal_h`), so with any such
    # binding only a step of that same size reuses it, as in the Rust
    # implementation; leaf_replay makes the same choice.
    fsal = nothing
    fsal_h = convert(T, NaN)
    lb = filter(b -> b.second === :leaf, leaf.bindings)
    leaf_bound = !isempty(lb)
    pstep(h) = step_params === nothing ? apply_bindings(p, lb, h, 0.0, 0.0) : step_params(h)
    reuse_stage = !held && !has_frozen(leaf.ops)
    # Switching surfaces (spec/methods.md §16): the leaf's mode, its
    # operators in that mode, and the monitors at the current state.
    sw = leaf_switching(leaf, p)
    ctx = leaf.method isa RosenbrockMethod ? rosenbrock_context(leaf, sw) : nothing
    swops = sw === nothing ? leaf.ops : Switched(leaf.ops, sw)
    fsw(pp) = (out, x, τ) -> eval_rhs!(out, swops, x, pp, τ)
    local mon
    # The mode at the start of the invocation is decided once, before its first
    # evaluation. Which `every` entries a frozen sum evaluates anew depends on
    # the step's size (§4.6 of spec/run-config.md), so a leaf with frozen
    # operators decides again at every attempt at its first step.
    decided = false
    redecide = sw !== nothing && has_frozen(leaf.ops)
    # Only a leaf binding or an `every` firing can change an ordinary
    # frozen sum between trials. Held inputs still refresh on each trial.
    refresh_trial = held || (
        redecide && (
            leaf_bound ||
                any(op -> op isa FrozenTendency && any(!isnothing, op.every), leaf.ops.ops)
        )
    )
    # A located crossing (§16.6): the step's start and the bracket (lo, hi]
    # of sizes its first crossing lies in.
    event = nothing
    # KPP's rule (spec/methods.md §8.7, D222): KPP's INTEGRATE starts every call
    # afresh, from Hstart and with no rejection history, so every invocation does.
    kpp_rule = adaptive && leaf.controller == KPP_CONTROLLER
    if kpp_rule
        cs.h = NaN
        cs.accepted_any = false
        cs.reject_last = false
        cs.reject_more = false
    end
    if adaptive && isnan(cs.h)
        if leaf.dt0 !== nothing
            cs.h = fix_dt_at_bounds(leaf.dt0, t, dtmin, dtmax)
        elseif kpp_rule
            # KPP's own Hstart without RCNTRL(3): MAX(Hmin, DeltaMin), DeltaMin = 1e-5.
            cs.h = fix_dt_at_bounds(max(dtmin, 1.0e-5), t, dtmin, dtmax)
        else
            # dtmax capped at the first stop, as OrdinaryDiffEqCore's
            # _determine_initdt does (spec/methods.md §9), from the field in
            # the leaf's mode at the start (§16.3).
            # Its evaluations belong to the first step, which starts at t (§8.4.1).
            # (`let`: a closure over the loop's reassigned `u` and `t` would
            # box them for the whole function.)
            cs.h, n0 = let u = u, t = t
                # With the step's bound parameters, as each step's (a "leaf"
                # binding is refused here, spec/methods.md §9).
                freeze!(leaf.ops, u, pstep(0.0), t, min(dtmax, stops[1] - t))
                if sw !== nothing
                    mon = sw_begin!(sw, _values(u), _values(p), ta, Δ)
                    T === Float64 || check_differentiable_mode(sw)
                    decided = true
                end
                with_step_start(t) do
                    initial_step(fsw(p), u, t, tab.order, leaf.tol, dtmin, min(dtmax, stops[1] - t))
                end
            end
            nf += n0
        end
    end
    hctrl = adaptive ? cs.h : convert(T, NaN)
    iter = 0
    # Whether the leaf's previous attempt was accepted. An invocation ends on an
    # accepted step, so at entry this is whether the leaf has accepted a step:
    # the first attempt of the run counts as following a rejection, as in
    # OrdinaryDiffEq (its `accept_step` starts false).
    prev_accepted = cs.accepted_any
    # BackwardEuler's divided-difference estimate reads the previous accepted step
    # (u_{n-1}, t_{n-1}) of this invocation (spec/methods.md §5.5), the state as
    # accepted (after any clip); it resets with every invocation and after a
    # skipped tiny stop step.
    hist = nothing
    # A Jacobian formed at (u, t) serves the attempt after a rejection too,
    # unless a parameter is bound to the attempt's own size. Not with switching
    # surfaces, whose crossings are located by further steps, nor within a
    # trial, which has its own reuse.
    kept = ctx isa RosenbrockContext && adaptive && sw === nothing && !leaf_bound && _trial_reuse(u) === nothing ?
        KeptJacobian(false, nothing) : nothing
    istop = 1
    while true
        # Record states at interior stops already reached.
        while istop < length(stops) && stops[istop] <= _f64(t)
            if stops[istop] == _f64(t)
                sample === nothing ? push!(interior, (_f64(t), copy(u))) : sample(_f64(t), u)
            end
            istop += 1
        end
        _f64(t) >= tb && break
        ts = stops[istop]
        hc0 = adaptive ? fix_dt_at_bounds(hctrl, t, dtmin, dtmax) : convert(T, fixed_dt(leaf, Δ))
        # After a located crossing, the step from its start is at most the
        # bracket's end; one longer than its start is the event step.
        ev = (event !== nothing && event[1] == _f64(t) && event[3] <= hc0) ? event : nothing
        hc = ev === nothing ? hc0 : convert(T, ev[3])
        h, isstop = stop_rule(t, hc, ts)
        is_event = ev !== nothing && h > ev[2]
        h = at_recorded(h, t, recorded, rec.accepted + 1)
        iter += 1
        # Limits and return codes (spec/methods.md §12), checked before the attempt
        # in OrdinaryDiffEq's order (SciMLBase `check_error`). A step sized by
        # a located crossing's bracket is not held to dtmin (§16.6).
        # KPP may start an invocation at exactly dtmin (§8.7).
        if isnan(h)
            rec.retcode = "DtNaN"
            break
        elseif iter > leaf.maxiters
            rec.retcode = "MaxIters"
            break
        elseif adaptive && ev === nothing && dtmin > 0 && h <= dtmin &&
                !(kpp_rule && iter == 1 && _f64(h) == dtmin) && (!prev_accepted || t + h < ts)
            rec.retcode = "DtLessThanMin"
            break
        elseif adaptive && !prev_accepted && h <= eps(abs(t))
            rec.retcode = "Unstable"
            break
        end
        tiny = isstop && h < eps(abs(t))
        starting = sw !== nothing && (!decided || (redecide && rec.accepted == 0))
        if !tiny || starting
            pp = pstep(h)
            freeze!(leaf.ops, u, pp, t, h)
        end
        if starting
            decided = true
            mon = sw_begin!(sw, _values(u), _values(p), ta, Δ)
            T === Float64 || check_differentiable_mode(sw)
        end
        if tiny
            # A stop step shorter than eps(|t|) is accepted without computing it.
            push!(rec.steps, (_f64(t), _f64(h)))
            rec.accepted += 1
            if sw !== nothing
                mon, _ = sw_after_step!(sw, mon, _values(u), _values(p), _f64(t), ts, _f64(h))
                T === Float64 || check_differentiable_mode(sw)
            end
            t = convert(T, ts)
            fsal = nothing
            hist = nothing
            kept === nothing || (kept.held = false)
            prev_accepted = true
            continue
        end
        # A frozen sum or held input can change at the step boundary.
        k1 = (reuse_stage && fsal !== nothing && (!leaf_bound || _f64(fsal_h) == _f64(h))) ? fsal : nothing
        begin_attempt!(leaf.tol)
        res = forward_attempt(ctx, leaf, fsw, pp, u, t, h, k1, adaptive, hist, sw, adaptive, workspace, end_value, kept)
        # Until the step is accepted, below.
        kept === nothing || (kept.held = true)
        nf += res.nf
        # A shard unit's re-sharding signal (spec/partitioning.md §6.2): the
        # ratios of the attempt's error estimate, when it has a finite one.
        adaptive && !res.newton_fail && !res.singular && add_cell_ratios!(leaf.tol, _f64(res.E))
        unew = res.u
        # A negative stage state under domain.check_stages is a violation whatever
        # on_violation says, since a stage cannot be clipped (spec/methods.md §11).
        violation = (leaf.on_violation === :reject && _domain_violation(leaf, unew)) || res.stage_violation
        if res.newton_fail
            # spec/methods.md §5.2 step 8, §8.5: h ← h/failfactor; at fixed dt the
            # leaf ends with ConvergenceFailure (§12).
            if !adaptive
                rec.retcode = "ConvergenceFailure"
                break
            end
            hctrl = h / cc.failfactor
            rec.rejected += 1
            prev_accepted = false
            continue
        end
        if adaptive
            E = res.E
            if !isfinite(E) || violation
                # spec/methods.md §7 and §8.5: h ← h·qmin.
                hctrl = h * cc.qmin
                rec.rejected += 1
                prev_accepted = false
                continue
            end
            q = controller_factor!(cs, leaf.controller, cc, E, tab)
            # A singular W rejects as if E were 2 (spec/methods.md §4.2, §8.5),
            # whatever the PID factor for E = 2 would say.
            if !res.singular && accepts(leaf.controller, cc, E, q)
                tnew = isstop ? convert(T, ts) : t + h
                if sw !== nothing && !is_event &&
                        sw_crossed(mon, with_step_start(() -> monitors(sw, _values(unew), _values(p), _f64(tnew)), t))
                    # spec/methods.md §16.6: the step crosses a switching
                    # surface. It is not taken; the crossing is located and
                    # the next attempt ends there.
                    # With tangents it is located on the values, as the run
                    # did, and the end of the bracket then gets its own.
                    lo, hi = let u = u, t = t, hist = hist, fsal = fsal, fsal_h = fsal_h
                        function step(u, p, t, x, stored)
                            kx = (reuse_stage && stored !== nothing && (!leaf_bound || _f64(fsal_h) == _f64(x))) ? stored : nothing
                            px = step_params === nothing ? apply_bindings(p, lb, x, 0.0, 0.0) : step_params(x)
                            # The frozen sum of a step of this size, as the next
                            # attempt takes it: a shorter step may leave out a
                            # firing (§4.6 of spec/run-config.md).
                            refresh_trial && freeze!(leaf.ops, u, px, t, x)
                            r = forward_attempt(ctx, leaf, fsw, px, u, t, x, kx, adaptive, hist, sw, false, workspace, end_value)
                            nf += r.nf
                            return r.newton_fail || r.singular ? nothing : r.u
                        end
                        uv, pv, kv = _values(u), _values(p), fsal === nothing ? nothing : _values(fsal)
                        lo, hi = with_step_start(() -> sw_locate(sw, mon, pv, _f64(h), _f64(t), x -> step(uv, pv, _f64(t), x, kv)), t)
                        T === Float64 || (hi = crossing_size(leaf, sw, mon, u, p, t, hi, (u, p, t, x) -> step(u, p, t, x, nothing)))
                        lo, hi
                    end
                    event = (_f64(t), lo, hi)
                    continue
                end
                # The event step of a located crossing (§16.6) proposes from
                # the controller's size before it was shortened.
                hb = is_event ? hc0 : proposal_base(hc, h, isstop, prev_accepted, t, dtmin, dtmax)
                hhat = controller_accept!(cs, leaf.controller, cc, E, q, hb)
                cs.accepted_any = true
                hctrl = propose(hhat, tnew, dtmin, dtmax)
            else
                hctrl = if res.singular
                    _profile_leaf_count(:singular)
                    controller_rejection_size(cs, leaf.controller, cc, h, tab)
                else
                    controller_reject(cs, leaf.controller, cc, h, tab)
                end
                rec.rejected += 1
                prev_accepted = false
                continue
            end
        else
            # A singular W at fixed dt: the step's solve would divide by a zero
            # pivot, so it ends the leaf like a non-finite state (spec/methods.md §12).
            if res.singular || !all(x -> isfinite(x), unew)
                rec.retcode = "Unstable"
                break
            end
            if violation
                rec.retcode = "DomainViolation"
                break
            end
        end
        # Accept.
        commit_frozen!(leaf.ops)
        tnew = isstop ? convert(T, ts) : t + h
        push!(rec.steps, (_f64(t), _f64(h)))
        rec.accepted += 1
        clipped = false
        if leaf.on_violation === :clip && _domain_violation(leaf, unew)
            unew = copy(unew)
            push!(rec.clips, (length(rec.steps) - 1) => _clip!(leaf, unew))
            clipped = true
        end
        # First same as last: reuse f(u_{n+1}, tₙ + h) unless the state was clipped
        # (spec/methods.md §3.3). It is reused even when tₙ₊₁ was snapped to a
        # stop, as OrdinaryDiffEq does; replay reproduces this (leaf_replay).
        fsal = (res.fsal !== nothing && !clipped) ? res.fsal : nothing
        # Never reused across a forcing epoch boundary (spec/operator-interface.md §8.4.1, D88).
        forcing_boundary(leaf.ops, _f64(tnew)) && (fsal = nothing)
        fsal_h = h
        hist = (u, t)
        res.dq === nothing || (qint = qint + res.dq)
        u = unew
        if sw !== nothing
            mon, changed = sw_after_step!(sw, mon, _values(u), _values(p), _f64(t), _f64(tnew), _f64(h))
            T === Float64 || check_differentiable_mode(sw)
            changed && (fsal = nothing)
        end
        t = tnew
        kept === nothing || (kept.held = false)
        prev_accepted = true
    end
    adaptive && (cs.h = hctrl)
    return LeafOutcome(u, rec, nf, interior, qint)
end

"""
    moving_leaf(leaf, controllers, u, p, rec, tb, path, Δmacro, stops; visit, end_value, qacc, qheld) -> u

A leaf invocation of the adaptive map (spec/adjoint.md §2.3): the leaf's
step loop again ([`leaf_forward`](@ref)) in the dual numbers of `u` and `p`,
its controller in `controllers`, so the step sizes move with the inputs. The
rejected attempts, which the tape does not hold and later sizes depend on,
are taken again. The steps, rejections and clips must be the record's.
"""
function moving_leaf(
        leaf::LeafNode, controllers::Dict{String, StepController{T}}, u, p, rec::LeafRecord, tb::Float64, path, Δmacro, stops;
        visit = nothing, end_value::Bool = true, qacc = nothing, qheld = nothing
    ) where {T}
    cs = get!(() -> StepController{T}(leaf.tab.controller), controllers, leaf.id)
    sample = visit === nothing ? Returns(nothing) : visit
    out = leaf_forward(leaf, cs, convert(Vector{T}, u), p, rec.t, tb, path, Δmacro, stops; sample, end_value, recorded = rec.steps)
    new = out.record
    (new.retcode == "Success" && new.steps == rec.steps && new.rejected == rec.rejected && new.clips == rec.clips) ||
        throw(
        ReplayMismatchError(
            "leaf $(leaf.id) ($path): with step sizes that move, the steps are not the recorded ones " *
                "($(new.accepted) accepted, $(new.rejected) rejected, $(new.retcode); recorded $(rec.accepted), $(rec.rejected))" *
                step_difference(new.steps, rec.steps)
        )
    )
    qacc === nothing || leaf.ψ === nothing || (qacc[] = qacc[] + (qheld === nothing ? out.q : out.q + qheld))
    return out.u
end

function step_difference(a, b)
    k = findfirst(i -> a[i] != b[i], 1:min(length(a), length(b)))
    return k === nothing ? "" : "; step $k is $(a[k]), recorded $(b[k])"
end

"""
    StepParams(p, pp, bindings, shifts)

The parameters a recorded step's evaluations saw (spec/adjoint.md §3, D279):
the invocation's vector `p`, held by every step without a copy, the entries
the step bound (`pp` at the `bindings`' indices, D132), and the switching
shifts of the mode it was taken in, after `p` (spec/methods.md §16.7, D254).
It is indexed as that vector; [`with_step_params`](@ref) hands it on as one.
`StepParams(q)` holds a whole vector `q`.
"""
struct StepParams{T, P <: AbstractVector} <: AbstractVector{T}
    p::P
    bound::Vector{Pair{Int, T}}
    shifts::Vector{Float64}
end

function StepParams(p::AbstractVector, pp::AbstractVector, bindings, shifts::Vector{Float64})
    T = eltype(pp)
    bound = Pair{Int, T}[i => pp[i] for (i, _) in bindings]
    return StepParams{T, typeof(p)}(p, bound, shifts)
end

StepParams(q::AbstractVector) = StepParams{eltype(q), typeof(q)}(q, Pair{Int, eltype(q)}[], Float64[])

Base.size(s::StepParams) = (length(s.p) + length(s.shifts),)

function Base.getindex(s::StepParams{T}, i::Int) where {T}
    n = length(s.p)
    i > n && return convert(T, s.shifts[i - n])
    for k in reverse(eachindex(s.bound))
        first(s.bound[k]) == i && return last(s.bound[k])
    end
    return convert(T, s.p[i])
end

const STEP_PARAMS_KEY = :EarthSciIntegrator_step_params

"""
    with_step_params(f, s::StepParams)

`f` of the step's parameters as one vector: `s.p` itself when the step bound
nothing and holds no shifts, else a buffer of the task's that holds `s.p`
(copied when it starts holding another vector) with the step's own entries
written, and put back after `f`. So a reverse pass copies `p` once, not once
per step or per group (D279).
"""
function with_step_params(f, s::StepParams{T}) where {T}
    isempty(s.bound) && isempty(s.shifts) && return f(s.p)
    tls = task_local_storage()
    held = get(tls, STEP_PARAMS_KEY, nothing)
    if held === nothing || held[1] !== s.p || !(held[2] isa Vector{T})
        held = (s.p, Vector{T}(s.p))
        tls[STEP_PARAMS_KEY] = held
    end
    buf = held[2]
    n = length(s.p)
    resize!(buf, n + length(s.shifts))
    for k in eachindex(s.shifts)
        buf[n + k] = s.shifts[k]
    end
    for (i, x) in s.bound
        buf[i] = x
    end
    try
        return f(buf)
    finally
        for (i, _) in s.bound
            buf[i] = s.p[i]
        end
    end
end

with_step_params(f, q::AbstractVector) = f(q)

"""
    leaf_replay(leaf, u, p, rec, stops; states=nothing, seeds=nothing) -> u

Re-execute a leaf invocation with the step sequence of its tape record
(spec/tape.md §3): no controller, each `hₙ` as recorded, recorded clip masks
applied. Generic over the element types of `u` and `p` (the frozen-tape
tangent pushes `Dual` numbers through it). With `states`, pushes
`(uₙ, tₙ, hₙ, pₙ, maskₙ, tₙ₊₁, t_K1, kept)` for every step, `kept` what its
adjoint can use again ([`KeptStep`](@ref)) or `nothing`, `t_K1` the time
stage 1 was evaluated at (`tₙ₋₁ + hₙ₋₁` when it was reused, spec/methods.md §3.3;
with a `bind_dt: "leaf"` parameter only when `hₙ = hₙ₋₁`, as in
[`leaf_forward`](@ref)); `visit(tₙ₊₁, uₙ₊₁)` is called
after every step. The record's clips are checked first ([`check_clips`](@ref)).
With `qacc`, the invocation's increment of the integrated functional, plus
`qheld` (its part over states the leaf does not advance) when given, is added
to `qacc[]`.
"""
function leaf_replay(
        leaf::LeafNode, u0, p, rec::LeafRecord, stops::Vector{Float64}; states = nothing, visit = nothing,
        qacc = nothing, qheld = nothing
    )
    held = any(holds, leaf.ops.ops)
    advance() = _leaf_replay(leaf, u0, p, rec, stops, held; states, visit, qacc, qheld)
    return held ? with_held_inputs(advance) : advance()
end

function _leaf_replay(leaf, u0, p, rec, stops, held; states, visit, qacc, qheld)
    check_clips(leaf, rec)
    u = copy(u0)
    clipmap = Dict(rec.clips)
    # Switching surfaces (spec/methods.md §16): the forward run's mode
    # decisions, taken again at the same states (their primal values, under
    # a tangent). On the frozen tape a located step is a recorded step, so
    # the adjoint and the tangent hold each step's mode (§16.7, D254): the
    # adjoint's steps record the parameters with the mode's shifts, and a
    # sliding step, which combines both sides, is refused.
    sw = leaf_switching(leaf, p)
    differentiating = states !== nothing || eltype(u) <: ForwardDiff.Dual || eltype(p) <: ForwardDiff.Dual
    local mon
    swops = sw === nothing ? leaf.ops : Switched(leaf.ops, sw)
    lb = filter(b -> b.second === :leaf, leaf.bindings)
    fsal_method = leaf.tab.first_same_as_last
    leaf_bound = !isempty(lb)
    reuse_stage = !held && !has_frozen(leaf.ops)
    tk1_next = nothing      # time of a reused first stage, as in leaf_forward
    # The integrated functional: summed per invocation, then added to `qacc`,
    # the grouping leaf_forward and forward! use, so replay reproduces q bitwise.
    qinv = qacc === nothing ? nothing : zero(qacc[])
    hprev = NaN             # size of the step that stored it
    room = states === nothing || eltype(u) <: ForwardDiff.Dual || eltype(p) <: ForwardDiff.Dual ? nothing : kept_room()
    for (n, (t, h)) in enumerate(rec.steps)
        ts = next_stop(stops, t)
        _, isstop = stop_rule(t, h, ts)
        tnew = isstop ? ts : t + h
        pp = apply_bindings(p, lb, h, 0.0, 0.0)
        tiny = isstop && h < eps(abs(t))
        starting = sw !== nothing && n == 1
        if !tiny || starting
            freeze!(leaf.ops, u, pp, t, h)
        end
        if starting
            mon = sw_begin!(sw, _values(u), _values(p), rec.t, rec.dt)
        end
        mask = get(clipmap, n - 1, nothing)    # 0-based clipped DOFs of this step
        tk1 = (reuse_stage && tk1_next !== nothing && (!leaf_bound || hprev == h)) ? tk1_next : t
        if states !== nothing
            # The step's parameters as the invocation's `p`, shared, with its
            # own entries (D279): no copy of `p` per step.
            sp = if sw !== nothing && differentiating
                eltype(p) <: Float64 ? StepParams(p, pp, lb, held_shifts(sw, length(pp))) :
                    StepParams(held_parameters(sw, _values(pp)))
            else
                StepParams(p, pp, lb, Float64[])
            end
            push!(states, (copy(u), t, h, sp, mask, tnew, tk1, nothing))
        elseif sw !== nothing && differentiating
            check_differentiable_mode(sw)
        end
        if tiny
            tk1_next = nothing
        else
            commit_frozen!(leaf.ops)
            keep = room === nothing || room.left == 0 ? nothing : KeptStep()
            if qacc !== nothing && leaf.ψ !== nothing
                u, dq = leaf_step(leaf, u, pp, t, h, mask, tk1; withq = true, sw, keep)
                qinv = qinv + dq
            else
                u = leaf_step(leaf, u, pp, t, h, mask, tk1; sw, keep)
            end
            if keep !== nothing
                saved = fit_kept!(room, keep)
                states[end] = (Base.front(states[end])..., saved)
                saved === nothing && (room = nothing)  # try again at the next invocation
            end
            tk1_next = fsal_method && mask === nothing && !forcing_boundary(leaf.ops, tnew) ? t + h : nothing
            hprev = h
        end
        if sw !== nothing
            mon, changed = sw_after_step!(sw, mon, _values(u), _values(p), t, tnew, h)
            changed && (tk1_next = nothing)
        end
        visit === nothing || visit(tnew, u)
    end
    qacc === nothing || leaf.ψ === nothing || (qacc[] = qacc[] + (qheld === nothing ? qinv : qinv + qheld))
    return u
end

"""
    check_clips(leaf, rec)

Check a leaf record's clips against the leaf and the record (spec/tape.md §2):
the leaf clips (`domain.on_violation: "clip"`), each step index names one of
the record's steps at most once, and each step's DOF indices are ascending,
distinct, and in the leaf's clip domain (`domain.nonnegative`). Anything else
is a [`ReplayMismatchError`](@ref), since replaying it would clip DOFs the
forward run could not have clipped.
"""
function check_clips(leaf::LeafNode, rec::LeafRecord)
    isempty(rec.clips) && return nothing
    leaf.on_violation === :clip ||
        throw(ReplayMismatchError("$(rec.path): the tape records clips, but leaf $(leaf.id) does not clip"))
    seen = Set{Int}()
    for (k, idx) in rec.clips
        0 <= k < length(rec.steps) ||
            throw(ReplayMismatchError("$(rec.path): clip at step $k, but the record has $(length(rec.steps)) steps"))
        k in seen && throw(ReplayMismatchError("$(rec.path): step $k has two clip entries"))
        push!(seen, k)
        isempty(idx) && throw(ReplayMismatchError("$(rec.path): clip entry of step $k lists no DOFs"))
        for (n, i) in enumerate(idx)
            n > 1 && i <= idx[n - 1] &&
                throw(ReplayMismatchError("$(rec.path): clipped DOFs of step $k are not ascending and distinct"))
            insorted(i + 1, leaf.nonnegative) ||
                throw(ReplayMismatchError("$(rec.path): step $k clips DOF $i, outside the clip domain of leaf $(leaf.id)"))
        end
    end
    return nothing
end

"""
    leaf_step(leaf, u, p, t, h, mask) -> u′

One replayed step (stages from `u`; `mask` is `nothing` or the 0-based
indices of the DOFs the step clipped, as recorded on the tape),
generic over element types; the frozen-tape step map `Φₙ` of spec/adjoint.md §1.
Its evaluations take `t` as the step's start (§8.4.1, [`with_step_start`](@ref)).
What its adjoint can use again goes to `keep` ([`KeptStep`](@ref)).
"""
function leaf_step(leaf::LeafNode, u, p, t, h, mask, tk1 = t; withq::Bool = false, sw = nothing, keep = nothing)
    # A recorded step's parameters, as one vector.
    p isa StepParams && return with_step_params(q -> leaf_step(leaf, u, q, t, h, mask, tk1; withq, sw, keep), p)
    return with_step_start(() -> _leaf_step(leaf, u, p, t, h, mask, tk1, withq, sw, keep), t)
end

function _leaf_step(leaf::LeafNode, u, p, t, h, mask, tk1, withq::Bool, sw = nothing, keep = nothing)
    ψ = withq ? leaf.ψ : nothing
    dq = nothing
    u1 = if leaf.method isa RosenbrockMethod
        keep === nothing || clear_bands!(leaf.ops)
        st = rosenbrock_stages(leaf.method, rosenbrock_context(leaf, sw), u, p, t, h, nothing; tk1)
        if keep !== nothing
            _keep_stages!(keep, (; st.singular, st.nf, st.ft, st.F, st.U, st.k))
            take_bands!(keep.bands, leaf.ops)
        end
        st.singular && throw(ReplayMismatchError("W is singular on replay of the step at t = $t, h = $h of leaf $(leaf.id)"))
        ψ === nothing || (dq = rosenbrock_dq(leaf.method, st, ψ, u, h))
        st.u1
    else
        r = if leaf.method isa SDIRKMethod
            # The Newton iteration's first-iteration test depends on whether the
            # leaf is adaptive (sdirk.jl), so replay passes the leaf's own flag.
            st = sdirk_stages(leaf.method, implicit_context(leaf, sw), u, p, t, h, is_adaptive(leaf))
            _keep_stages!(keep, (; st.singular, st.newton_fail, st.nf, st.Z, st.σ))
            st.singular || st.newton_fail ? StepResult(u, NaN, nothing, st.nf, st.singular, false, nothing, st.newton_fail) :
                StepResult(st.u1, NaN, nothing, st.nf, false, false, ψ === nothing ? nothing : sdirk_dq(leaf.method, st, ψ, h), false)
        elseif leaf.method isa ImplicitMethod
            one_stage_step(leaf.method, implicit_context(leaf, sw), u, p, t, h; ψ, keep)
        else
            ops = sw === nothing ? leaf.ops : Switched(leaf.ops, sw)
            f! = (out, x, τ) -> eval_rhs!(out, ops, x, p, τ)
            erk_step(leaf.method, f!, u, t, h, nothing, false, nothing; tk1, ψ, end_value = false, keep)
        end
        (r.newton_fail || r.singular) &&
            throw(ReplayMismatchError("the implicit solve fails on replay of the step at t = $t, h = $h of leaf $(leaf.id)"))
        dq = r.dq
        r.u
    end
    if mask !== nothing
        u1 = copy(u1)
        for i in mask
            u1[i + 1] = zero(eltype(u1))
        end
    end
    withq && return u1, (dq === nothing ? zero(eltype(u1)) : dq)
    return u1
end

"""
    leaf_step_adjoint(leaf, u, p, t, h, mask, λ) -> (λₙ, p̄)

The adjoint of [`leaf_step`](@ref): the clip mask first (spec/adjoint.md §5.7),
then the method's adjoint step. A skipped (sub-eps) stop step is the identity.
The adjoint step re-evaluates the step's stages with `t` as the step's start,
so they take the forcing buffers the forward step took (spec/operator-interface.md
§8.4.1, D88; [`with_step_start`](@ref)). For switching replay, `np` is the
number of parameters before the recorded shifts in `p`. `kept` is what the
replay left of the step ([`KeptStep`](@ref)); the step is computed again without it.
"""
function leaf_step_adjoint(leaf::LeafNode, u, p, t, h, mask, λ, skipped::Bool = false, tk1 = t; np = length(p), kept = nothing)
    # A recorded step's parameters, as one vector.
    p isa StepParams && return with_step_params(q -> leaf_step_adjoint(leaf, u, q, t, h, mask, λ, skipped, tk1; np, kept), p)
    return with_step_start(() -> _leaf_step_adjoint(leaf, u, p, t, h, mask, λ, skipped, tk1, np, kept), t)
end

function _leaf_step_adjoint(leaf::LeafNode, u, p, t, h, mask, λ, skipped::Bool, tk1, np, kept)
    if mask !== nothing
        λ = copy(λ)
        for i in mask
            λ[i + 1] = 0.0
        end
    end
    skipped && return copy(λ), zeros(np)
    λn, p̄, _ = if leaf.method isa RosenbrockMethod
        rosenbrock_adjoint_step(leaf.method, rosenbrock_context(leaf), u, p, t, h, λ; tk1, ψ = leaf.ψ, np, kept)
    elseif leaf.method isa SDIRKMethod
        sdirk_adjoint_step(leaf.method, implicit_context(leaf), u, p, t, h, λ; ψ = leaf.ψ, adaptive = is_adaptive(leaf), np, kept)
    elseif leaf.method isa ImplicitMethod
        one_stage_adjoint(leaf.method, implicit_context(leaf), u, p, t, h, λ; ψ = leaf.ψ, np, kept)
    else
        erk_adjoint_step(leaf.method, leaf.ops, u, p, t, h, λ; tk1, ψ = leaf.ψ, np, kept)
    end
    return λn, p̄
end
