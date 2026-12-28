# Error norm, step-size controllers and the first step (spec/methods.md §7–§9).

"""
    primal(x)

The value of `x` with any tangent stripped. Error norms and controllers act on
primal values only (spec/methods.md §7, spec/adjoint.md §2.3 with
`dt_tangents = false`); a `ForwardDiff.Dual`'s partials are stripped.
"""
primal(x::Real) = x
primal(x::ForwardDiff.Dual) = primal(ForwardDiff.value(x))
_f64(x) = Float64(primal(x))

"""
    wide(x)

`x` in f64 with its tangent kept: the arithmetic of the error estimate's norm,
the controllers and the first step (spec/methods.md §7) for a step size that
carries a tangent (spec/adjoint.md §2.3, `dt_tangents = true`). A comparison
of two such numbers that decides anything compares their `_f64`, since `==`
on `ForwardDiff.Dual`s compares the partials too.
"""
wide(x::Real) = Float64(x)
wide(x::ForwardDiff.Dual) = x

"""`sqrt(s)`, with no tangent at 0, where it has no derivative: a zero error norm is a kink."""
_root(s) = iszero(_f64(s)) ? zero(s) : sqrt(s)

"""
    CellRatios(m)

A `dt_scope: shard` unit's re-sharding signal (spec/partitioning.md §6.2) over
its `m` cells (the unit's DOF `j` in cell `(j - 1) % m + 1`): `sq`, each
cell's sum of squared ratios of the attempt's error estimate, in species
order; `fresh`, whether the attempt in progress has computed that estimate;
and `acc`, each cell's `R_c`, to which each attempt adds its `sq`, in attempt
order.
"""
mutable struct CellRatios
    sq::Vector{Float64}
    acc::Vector{Float64}
    fresh::Bool
end
CellRatios(m::Integer) = CellRatios(zeros(m), zeros(m), false)

"""
    Tolerances(reltol, abstol, dofs=eachindex(abstol))

`reltol` is a scalar; `abstol` holds one absolute tolerance per entry of the
state vector; `dofs` are the (1-based, ascending) DOFs the leaf's operators
write, over which the error norm and the first step sum (spec/methods.md §7, §9).
`skipped` are the DOFs the leaf writes that it leaves out of them, its pure
outputs (D213): a non-finite error or new value there still makes the error
norm NaN.
"""
struct Tolerances
    reltol::Float64
    abstol::Vector{Float64}
    dofs::Vector{Int}
    # A `dt_scope: shard` unit's [`CellRatios`](@ref); `nothing` otherwise.
    cells::Union{Nothing, CellRatios}
    skipped::Vector{Int}
    # What a named `abstol` gives of `abstol` (named_abstol.jl), evaluated at
    # each invocation's start; `nothing` once it has its values.
    named::Any
end
Tolerances(reltol, abstol, dofs, cells, skipped) = Tolerances(reltol, abstol, dofs, cells, skipped, nothing)
Tolerances(reltol, abstol, dofs, cells) = Tolerances(reltol, abstol, dofs, cells, Int[])
Tolerances(reltol, abstol, dofs) = Tolerances(reltol, abstol, dofs, nothing)
Tolerances(reltol, abstol) = Tolerances(reltol, abstol, collect(eachindex(abstol)))

"""
    error_norm(e, un, un1, tol) -> Float64

spec/methods.md §7: `sqrt(Σⱼ (eⱼ/scⱼ)² / N)` with `scⱼ = abstolⱼ + reltol·max(|u_{n,j}|, |u_{n+1,j}|)`,
over the `N` DOFs the leaf writes (`tol.dofs`), in f64 whatever the state type,
summed sequentially in ascending DOF order with no fused multiply-add.
A norm that is not the step's error estimate (a Newton increment's, the
first step's) is this one; the estimate is [`estimate_norm`](@ref).
"""
function error_norm(e, un, un1, tol::Tolerances)
    _skipped_finite(e, un1, tol) || return NaN
    N = length(tol.dofs)
    s = 0.0
    @inbounds for j in tol.dofs
        sc = tol.abstol[j] + tol.reltol * max(abs(_f64(un[j])), abs(_f64(un1[j])))
        r = _f64(e[j]) / sc
        s = s + r * r
    end
    return sqrt(s / N)
end

# D213: whether the error and the new value are finite at every left-out DOF.
_skipped_finite(e, un1, tol::Tolerances) = all(j -> isfinite(_f64(e[j])) && isfinite(_f64(un1[j])), tol.skipped)

"""
    estimate_norm(e, un, un1, tol) -> E

The [`error_norm`](@ref) of a step attempt's error estimate, the norm the
controller accepts or rejects the attempt on, with the tangent of its
arguments when they carry one ([`wide`](@ref)). In a `dt_scope: shard` unit it
also keeps each cell's sum of squared ratios, in species order, for the
re-sharding signal (spec/partitioning.md §6.2), and marks the attempt as
having an estimate.
"""
function estimate_norm(e, un, un1, tol::Tolerances)
    cr = tol.cells
    cr === nothing && return _tangent_norm(e, un, un1, tol)
    _skipped_finite(e, un1, tol) || return NaN
    N = length(tol.dofs)
    s = 0.0
    cq = cr.sq
    fill!(cq, 0.0)
    m = length(cq)
    @inbounds for j in tol.dofs
        sc = tol.abstol[j] + tol.reltol * max(abs(_f64(un[j])), abs(_f64(un1[j])))
        r = _f64(e[j]) / sc
        s = s + r * r
        c = (j - 1) % m + 1
        cq[c] = cq[c] + r * r
    end
    cr.fresh = true
    return sqrt(s / N)
end

function _tangent_norm(e, un, un1, tol::Tolerances)
    s = 0.0 * wide(zero(eltype(e)))
    _skipped_finite(e, un1, tol) || return oftype(s, NaN)
    @inbounds for j in tol.dofs
        sc = tol.abstol[j] + tol.reltol * max(abs(wide(un[j])), abs(wide(un1[j])))
        r = wide(e[j]) / sc
        s = s + r * r
    end
    return _root(s / length(tol.dofs))
end

"""A step attempt starts: it has no error estimate yet (spec/partitioning.md §6.2). Nothing without a [`CellRatios`](@ref)."""
function begin_attempt!(tol::Union{Nothing, Tolerances})
    (tol === nothing || tol.cells === nothing) && return nothing
    tol.cells.fresh = false
    return nothing
end

"""
Add the attempt's per-cell squared ratios to each cell's `R_c`
(spec/partitioning.md §6.2): only when the attempt computed its error
estimate `E` with [`estimate_norm`](@ref) and `E` is finite; an attempt with
no estimate (a singular iteration matrix, a failed Newton iteration, a first
step estimated without a norm) adds nothing. Nothing without a
[`CellRatios`](@ref).
"""
function add_cell_ratios!(tol::Union{Nothing, Tolerances}, E::Float64)
    (tol === nothing || tol.cells === nothing) && return nothing
    cr = tol.cells
    (cr.fresh && isfinite(E)) || return nothing
    @inbounds for c in eachindex(cr.acc)
        cr.acc[c] = cr.acc[c] + cr.sq[c]
    end
    return nothing
end

"""The controllers of spec/methods.md §8 (KPP's own rule: §8.7, D222)."""
@enum ControllerKind PI_CONTROLLER I_CONTROLLER PID_CONTROLLER KPP_CONTROLLER

function controller_kind(s::AbstractString)
    s == "PI" && return PI_CONTROLLER
    s == "I" && return I_CONTROLLER
    s == "PID" && return PID_CONTROLLER
    s == "KPP" && return KPP_CONTROLLER
    throw(ConfigError("unknown controller '$s' (PI, I, PID or KPP)"))
end

"""
    ControllerState

`StepController{Float64}`, a leaf's controller state in a run. With
`dt_tangents = true` (spec/adjoint.md §2.3) a replay keeps one in dual numbers.

    StepController{T}

The persistent state of one leaf's controller (spec/methods.md §8.6): the
proposed next step, the error history (`Eold` for PI, the PID `ε₂`, `ε₃`),
and whether the leaf has accepted a step. The Newton iteration keeps no state
across step attempts (spec/methods.md §5.2, D63). It persists
across the leaf's invocations and macro steps.
"""
mutable struct StepController{T <: Real}
    h::T                    # proposal; NaN before the first step is chosen
    Eold::T                 # PI error history
    q11::T                  # PI: E^β₁ of the last attempt (used on rejection)
    q::T                    # I: the last attempt's factor (used on rejection)
    pid_eps::NTuple{3, T}
    dt_factor::T            # PID: the last attempt's factor
    accepted_any::Bool
    reject_last::Bool       # KPP: the previous attempt was rejected (RejectLastH)
    reject_more::Bool       # KPP: the two previous attempts were rejected (RejectMoreH)
end

const ControllerState = StepController{Float64}

function StepController{T}(cc::Union{Nothing, ControllerConstants}) where {T}
    qoldinit = cc === nothing ? 1.0e-4 : cc.qoldinit
    return StepController{T}(NaN, qoldinit, 1.0, 1.0, (1.0, 1.0, 1.0), 1.0, false, false, false)
end

Base.copy(s::StepController{T}) where {T} = StepController{T}(
    s.h, s.Eold, s.q11, s.q, s.pid_eps, s.dt_factor, s.accepted_any, s.reject_last, s.reject_more
)
function Base.:(==)(a::StepController, b::StepController)
    return all(f -> isequal(getfield(a, f), getfield(b, f)), fieldnames(ControllerState))
end

_qmax(cs::StepController, cc::ControllerConstants) = cs.accepted_any ? cc.qmax : cc.qmax_first_step

"""
    controller_factor!(cs, kind, cc, E, tab) -> q

The controller's factor for scaled error `E` (finite): for PI and I the `q`
that divides `h` (§8.2, §8.3), for PID the `φ` that multiplies it (§8.4).
Arithmetic follows OrdinaryDiffEqCore `src/integrators/controllers.jl`.
"""
function controller_factor!(cs::StepController, kind::ControllerKind, cc::ControllerConstants, E::Real, tab::Tableau)
    if kind == PI_CONTROLLER
        qmax = _qmax(cs, cc)
        if iszero(_f64(E))
            q = inv(qmax)
        else
            q11 = E^cc.beta1
            q = q11 / cs.Eold^cc.beta2
            cs.q11 = q11
            q = clamp(q / cc.gamma, inv(qmax), inv(cc.qmin))
        end
        return q
    elseif kind == KPP_CONTROLLER
        # rosenbrock.f90:631-633: Fac = MIN(FacMax, MAX(FacMin, FacSafe/Err^(1/ros_ELO))),
        # the factor that MULTIPLIES h; E = 0 gives FacMax.
        facmin, facmax, _, facsafe, elo = tab.kpp
        fac = iszero(_f64(E)) ? oftype(cs.dt_factor, facmax) : min(facmax, max(facmin, facsafe / E^(1 / elo)))
        cs.dt_factor = fac
        return fac
    elseif kind == I_CONTROLLER
        qmax = _qmax(cs, cc)
        if iszero(_f64(E))
            q = inv(qmax)
        else
            expo = 1 / (something(tab.embedded_order) + 1)
            qtmp = E^expo / cc.gamma
            q = max(inv(qmax), min(inv(cc.qmin), qtmp))
            cs.q = q
        end
        return q
    else
        Ep = max(E, eps(Float64))
        ε1 = inv(Ep)
        _, ε2, ε3 = cs.pid_eps
        cs.pid_eps = (ε1, ε2, ε3)
        k = min(tab.order, something(tab.embedded_order)) + 1
        φ = ε1^(cc.beta1 / k) * ε2^(cc.beta2 / k) * ε3^(cc.pid_beta3 / k)
        φ = 1 + atan(φ - 1)
        cs.dt_factor = φ
        return φ
    end
end

"""Whether the controller accepts a step with scaled error `E` and factor `q` (§8.1)."""
accepts(kind::ControllerKind, cc::ControllerConstants, E, q) =
    kind == PID_CONTROLLER ? q >= cc.pid_accept_safety : E <= 1

"""
    controller_accept!(cs, kind, cc, E, q, h) -> ĥ

On acceptance: the dead band, the error history update, and the raw proposal
(before §8.6's rounding and bounds). `h` is the controller's own size, the
unshortened one for a stop step (§8.6).
"""
function controller_accept!(cs::StepController, kind::ControllerKind, cc::ControllerConstants, E, q, h)
    if kind == KPP_CONTROLLER
        # rosenbrock.f90:640-648: H·Fac, no larger than H right after a rejection.
        hn = h * q
        cs.reject_last && (hn = min(hn, h))
        cs.reject_last = false
        cs.reject_more = false
        return hn
    elseif kind == PID_CONTROLLER
        φ = q
        if cc.qsteady_min <= inv(φ) <= cc.qsteady_max
            φ = one(φ)
        end
        ε1, ε2, _ = cs.pid_eps
        cs.pid_eps = (ε1, ε1, ε2)
        return h * φ
    else
        if cc.qsteady_min <= q <= cc.qsteady_max
            q = one(q)
        end
        if kind == PI_CONTROLLER
            cs.Eold = max(E, cc.qoldinit)
        end
        return h / q
    end
end

"""The next size after a rejection, without advancing the controller history (§8.5)."""
function controller_rejection_size(cs::StepController, kind::ControllerKind, cc::ControllerConstants, h, tab::Tableau)
    if kind == KPP_CONTROLLER
        # rosenbrock.f90:650-656: H·Fac, or H·FacRej from the third rejection in a row on.
        return cs.reject_more ? h * tab.kpp[3] : h * cs.dt_factor
    elseif kind == PI_CONTROLLER
        return h / min(inv(cc.qmin), cs.q11 / cc.gamma)
    elseif kind == I_CONTROLLER
        return h / cs.q
    else
        return h * cs.dt_factor
    end
end

"""On an error-test rejection: the next attempt's size (§8.2–§8.4, §8.7)."""
function controller_reject(cs::StepController, kind::ControllerKind, cc::ControllerConstants, h, tab::Tableau)
    hn = controller_rejection_size(cs, kind, cc, h, tab)
    if kind == KPP_CONTROLLER
        cs.reject_more = cs.reject_last
        cs.reject_last = true
    end
    return hn
end

"""
    propose(ĥ, t1, dtmin, dtmax) -> h

§8.6: `ĥ ← (t₁ + ĥ) - t₁`, then clamped to `[max(dtmin, eps(t₁)), dtmax]`
(OrdinaryDiffEqCore `calc_dt_propose!`).
"""
function propose(hhat, t1, dtmin, dtmax)
    hhat = abs(hhat)
    hhat = (t1 + hhat) - t1
    h = min(dtmax, hhat)
    return max(h, max(eps(t1), dtmin))
end

"""Clamp an attempt's size to `[max(dtmin, eps(t)), dtmax]` (OrdinaryDiffEqCore `fix_dt_at_bounds!`)."""
fix_dt_at_bounds(h, t, dtmin, dtmax) = max(min(dtmax, h), max(eps(t), dtmin))

"""
    initial_step(f!, u0, t0, order, tol, dtmin, dtmax; small = 1.0e-6) -> (h, nf)

spec/methods.md §9, OrdinaryDiffEqCore `_ode_initdt_oop` in f64. `f!(out, u, t)`
overwrites `out` with the leaf's right-hand side. Returns `(h, nf)` with `nf`
the number of right-hand-side evaluations made. `small` is the size below
which `d0/d1` is not trusted (steps 2 and 6): `1e-6`, a time, for a leaf, as
in OrdinaryDiffEqCore; a grouped subcycle's first pair scales it by its
interval (§18.3, D211). A NaN in the second evaluation makes `h` NaN, as
OrdinaryDiffEqCore's `max` and `min` propagate it (step 6).
"""
function initial_step(f!, u0, t0::Real, order::Integer, tol::Tolerances, dtmin::Float64, dtmax::Real; small::Float64 = 1.0e-6)
    N = length(u0)
    D = tol.dofs                 # the DOFs the leaf writes (spec/methods.md §9 with §7)
    dtmin_ = nextfloat(max(dtmin, eps(_f64(t0))))
    smalldt = max(dtmin_, small)
    # With a tangent in the state the step has one too (spec/adjoint.md §2.3).
    sk = zeros(typeof(wide(zero(eltype(u0)))), N)
    for j in D
        sk[j] = tol.abstol[j] + abs(wide(u0[j])) * tol.reltol
    end
    rms(x) = (
        s = zero(eltype(x)); for v in x
            s = s + v * v
        end; _root(s / length(x))
    )
    d0 = rms([wide(u0[j]) / sk[j] for j in D])
    f0 = similar(u0)
    f!(f0, u0, t0)
    nf = 1
    any(j -> isnan(_f64(f0[j])), D) && return dtmin_, nf
    d1 = rms([wide(f0[j]) / sk[j] for j in D])
    isnan(d1) && return dtmin_, nf
    if d0 < 1.0e-5 || d1 < 1.0e-5
        h0 = smalldt
    else
        h0 = (d0 / d1) / 100
    end
    h0 = min(h0, dtmax)
    u1 = [u0[j] + h0 * f0[j] for j in 1:N]
    f1 = similar(u0)
    f!(f1, u1, t0 + h0)
    nf += 1
    all(j -> _f64(f1[j]) == _f64(f0[j]), D) && return max(dtmin_, 100 * h0), nf
    d2 = rms([(wide(f1[j]) - wide(f0[j])) / sk[j] for j in D]) / h0
    # max(d1, NaN) is NaN, and so is the step (the Rust runtime's f64::max
    # would drop it, so it returns NaN here explicitly).
    isnan(d2) && return NaN, nf
    m = max(d1, d2)
    if m <= 1.0e-15
        h1 = max(smalldt, h0 * 0.001)
    else
        h1 = 10.0^(-(2 + log10(m)) / order)
    end
    return max(dtmin_, min(100 * h0, h1, dtmax)), nf
end
