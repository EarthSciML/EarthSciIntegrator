# The Rosenbrock family (spec/methods.md §4, spec/adjoint.md §4.2).
#
# Arithmetic of the transformed form (ROS2, ROS3P, Rodas3/4/5P, the KPP
# methods), following OrdinaryDiffEqRosenbrock 2.7.5's out-of-place generic
# step (`src/rosenbrock_perform_step.jl:431-540`), and agreed with the Rust
# implementation:
# - J and f_t at (uₙ, tₙ); Ŵ = I/(hγ) - J with 1/(hγ) = `inv(h*γ)`, the
#   diagonal formed as `inv(h*γ) - J_ii` in one rounding (linsolve.jl).
# - Uᵢ = uₙ + A_i1 k₁ + A_i2 k₂ + …, left to right from uₙ.
# - rᵢ = (f(Uᵢ, tₙ + cᵢh) + (h dᵢ) f_t) + sᵢ with sᵢ = (C_i1/h) k₁ + (C_i2/h) k₂
#   + … summed left to right from zero; the coefficient of kⱼ is `C[i,j] / h`
#   (OrdinaryDiffEq's `dtC = C ./ dt`), that of f_t is `h * d[i]`
#   (`dtd = dt .* d`). The f_t term is omitted when dᵢ = 0 or f_t is not
#   formed (spec/methods.md §4.2).
# - kᵢ = Ŵ⁻¹ rᵢ; u_{n+1} = uₙ + b₁k₁ + b₂k₂ + …; e = b̃₁k₁ + b̃₂k₂ + … starting
#   from the first non-zero term.
# - Zero coefficients skip their term everywhere (as spec/methods.md §3.1 says
#   for explicit methods). OrdinaryDiffEq multiplies zeros through in its stage
#   sums; the values agree except for the sign of a zero.
# - From the second stage on, a stage whose row of A and cᵢ equal the previous
#   stage's reuses its state and f value (D264, spec/methods.md §4.1). This
#   applies to stage two of Rodas3 and KPP_Rodas3, stage three of ROS3P and
#   KPP_Ros3, and stage four of KPP_Ros4.
# *Deviation:* OrdinaryDiffEq writes the step under `@muladd`, and its in-place
# step sums rᵢ flat (`_stage_rhs!`, `:645-663`); both agree with this form to
# roundoff only.
#
# Rosenbrock23 (the ode23s step, spec/adjoint.md §4.2 and spec/methods.md §4.3)
# with dtγ = h·d and σ = 1/dtγ = `inv(h*d)`, in OrdinaryDiffEq's arithmetic
# (`:249-330`) with the sign flipped: M = σI - J is factored (OrdinaryDiffEq's
# W = J - σI negated) and each solve is multiplied by σ, so (M⁻¹r)·σ is the
# spec's Ŵ⁻¹r with Ŵ = I - dtγ J:
#   k₁ = (M⁻¹(f₀ + dtγ f_t))·σ,  U₂ = uₙ + (h/2) k₁,  f₁ = f(U₂, tₙ + h/2),
#   k₂ = (M⁻¹(f₁ - k₁))·σ + k₁,  u_{n+1} = uₙ + h k₂,  f₂ = f(u_{n+1}, tₙ + h),
#   k₃ = (M⁻¹(((f₂ - c₃₂(k₂ - f₁)) - 2(k₁ - f₀)) + h d f_t))·σ,
#   e = (h/6)((k₁ - 2k₂) + k₃),
# with h/2 and h/6 formed as `h / 2` and `h / 6` (OrdinaryDiffEq's `dto2`,
# `dto6`). The adjoint's transposed solves are (M⁻ᵀb)·σ.

struct BlockRosenbrockWorkspace
    jacobian::Vector{Float64}
    iteration_matrix::Vector{Float64}
    permutation::Vector{Int}
    inverse_pivots::Vector{Float64}
    solve_rhs::Vector{Float64}
    original_matrix::Vector{Float64}
    ft::Vector{Float64}
    f0::Vector{Float64}
    f1::Vector{Float64}
    stage::Vector{Float64}
    k1::Vector{Float64}
    k2::Vector{Float64}
    error::Vector{Float64}
    row_scales::Vector{Float64}
    row_ranges::Vector{Tuple{Float64, Float64}}
    static_factors::Vector{Float64}   # `static_block_lu`'s factors (D246)
end

# A forward block solve owns its workspace until the leaf returns. Tangent
# and adjoint stage reconstruction uses independent arrays of its scalar type.
stage_buffer(::Nothing, field, ::Type{T}, n) where {T} = Vector{T}(undef, n)
stage_buffer(ws::BlockRosenbrockWorkspace, field, ::Type{Float64}, n) = resize!(getproperty(ws, field), n)
# Without Float64 scratch, multiplication may promote the solve's element type.
scale_stage(x, σ, ::Nothing) = x .* σ
scale_stage(x, σ, ::BlockRosenbrockWorkspace) = (x .*= σ)
stage_solve!(F, x, ::Nothing) = lu_solve(F, x)
stage_solve!(F::Union{BlockLU, CellBlockLU}, x, ws::BlockRosenbrockWorkspace) = lu_solve!(F, x; scratch = ws.solve_rhs)
stage_solve!(F::StaticBlockLU, x, ::BlockRosenbrockWorkspace) = lu_solve!(F, x)

# A forward workspace's Jacobian and factors of W, cleared unless `clear` is
# false (block_diagonal storage, or cell_block storage, D179).
function workspace_jacobian(s::BlockDiagonalStructure, workspace, pattern, clear = true)
    n = pattern === nothing ? s.n^2 : length(pattern)
    data = resize!(workspace.jacobian, s.ncells * n)
    clear && fill!(data, 0.0)
    return pattern === nothing ? BlockJacobian(s.ncells, s.n, data) : StaticBlockJacobian(s.ncells, pattern, data)
end
function workspace_jacobian(s::CellBlockStructure, workspace, pattern, clear = true)
    data = resize!(workspace.jacobian, storage_length(s))
    clear && fill!(data, 0.0)
    return CellBlockJacobian{Float64}(s, data)
end

"""
The Jacobian of a leaf's last attempt. `held`: that attempt was rejected, so
the next one starts at the same point and takes it (spec/methods.md §4.2).
"""
mutable struct KeptJacobian
    held::Bool
    J::Any
end
function workspace_factor(J::BlockJacobian, α, ctx, workspace)
    W = BlockJacobian(J.ncells, J.n, resize!(workspace.iteration_matrix, length(J.data)))
    return lu_factor!(
        form_W!(W, J, α, ctx.mass), ctx.ls.pivot, workspace.permutation, workspace.inverse_pivots;
        original_buffer = workspace.original_matrix, row_scales = workspace.row_scales, row_ranges = workspace.row_ranges,
    )
end
workspace_factor(J::StaticBlockJacobian, α, ctx, workspace) =
    lu_factor_static(J, α; mass = ctx.mass, factors = workspace.static_factors)

function workspace_factor(J::CellBlockJacobian, α, ctx, workspace)
    W = CellBlockJacobian{Float64}(J.s, resize!(workspace.iteration_matrix, length(J.data)))
    return lu_factor!(form_W!(W, J, α, ctx.mass), ctx.ls.pivot, workspace.permutation; original_buffer = workspace.original_matrix)
end


"""A Rosenbrock method: the transformed form or Rosenbrock23's ode23s form."""
struct RosenbrockMethod <: AbstractMethod
    tab::Tableau
    form::Symbol                 # :transformed or :rosenbrock23
    s::Int
    A::Matrix{Float64}
    C::Matrix{Float64}
    b::Vector{Float64}
    btilde::Vector{Float64}
    c::Vector{Float64}
    d::Vector{Float64}           # for Rosenbrock23, d[1] is the scalar d
    gamma::Float64
    c32::Float64
    reuse_f::Vector{Bool}        # stage i reuses stage i-1's f value
    uses_ft::Bool                # some dᵢ ≠ 0
    workspaces::ForwardWorkspacePool{BlockRosenbrockWorkspace}
end

new_workspace(::RosenbrockMethod) =
    BlockRosenbrockWorkspace(Float64[], Float64[], Int[], ntuple(_ -> Float64[], 11)..., Tuple{Float64, Float64}[], Float64[])

function RosenbrockMethod(tab::Tableau, workspaces = ForwardWorkspacePool{BlockRosenbrockWorkspace}())
    if tab.form === :rosenbrock23
        d = something(tab.d)::Float64
        return RosenbrockMethod(
            tab, :rosenbrock23, 2, zeros(0, 0), zeros(0, 0), Float64[], Float64[],
            [0.0, 0.5], [d], d, something(tab.c32), [false, false], d != 0, workspaces
        )
    end
    A, C, b, c = something(tab.A), something(tab.C), something(tab.b), something(tab.c)
    d = something(tab.d)::Vector{Float64}
    bt = tab.btilde === nothing ? zeros(length(b)) : tab.btilde
    s = length(b)
    # Stage i ≥ 2 takes stage i − 1's f value when its time and state are that
    # stage's: cᵢ = cᵢ₋₁ and Aᵢⱼ = Aᵢ₋₁,ⱼ for every j < i (so Aᵢ,ᵢ₋₁ = 0). Both
    # states are formed by the same operations (zero coefficients are skipped;
    # stage 1's state is uₙ itself), so they are equal bit for bit
    # (spec/methods.md §4.1, D264).
    reuse = [i > 1 && c[i] == c[i - 1] && all(j -> A[i, j] == A[i - 1, j], 1:(i - 1)) for i in 1:s]
    return RosenbrockMethod(
        tab, :transformed, s, A, C, b, bt, c, d, something(tab.gamma), NaN, reuse,
        any(!iszero, d), workspaces
    )
end

# The step functions do not know the types of what the linear solver returns, so
# the loops over its vectors are functions of their own, not inlined: one
# dynamic call for each, and none for an element.

# `acc .= acc + coef * x` with the coefficient converted to the element type.
@noinline function _addto!(acc, coef, x)
    ct = convert(eltype(acc), coef)
    @inbounds for k in eachindex(acc)
        acc[k] = acc[k] + ct * x[k]
    end
    return acc
end

# `y .= y * σ + x`
@noinline function _scale_add!(y, σ, x)
    @inbounds for j in eachindex(y)
        y[j] = y[j] * σ + x[j]
    end
    return y
end

# `out .= (a - b) + coef * x`
@noinline function _difference_add!(out, a, b, coef, x)
    @inbounds for j in eachindex(out)
        out[j] = (a[j] - b[j]) + coef * x[j]
    end
    return out
end

"""The context a Rosenbrock step needs: the leaf's operators, linear solver, and whether f_t is formed."""
struct RosenbrockContext{O, S <: Structure}
    ops::O
    ls::LinsolveSpec
    structure::S
    depends_on_t::Bool
    check_stages::Vector{Int}    # DOFs whose stage values must be ≥ 0 (domain.check_stages), else empty
    mass::Union{Nothing, BitVector} # an index-1 DAE's algebraic rows (spec/methods.md §14.2), else nothing
end
RosenbrockContext(ops, ls, s, dt, cs) = RosenbrockContext(ops, ls, s, dt, cs, nothing)

"""Whether f_t is formed for this method and leaf (spec/methods.md §4.2)."""
forms_ft(m::RosenbrockMethod, ctx::RosenbrockContext) = m.uses_ft && ctx.depends_on_t

# ---- Jacobian reuse over a grouped trial's start point (D219) ----------------

"""
The Rosenbrock methods whose order holds with any Jacobian approximation
(W-methods), which `tolerance.reuse_jacobian` allows (spec/methods.md §18.3,
D219).
"""
const W_METHODS = ("ROS2",)

"""
A Jacobian and the point it was formed at (D219): the leaf, its model state
outside the step (the invocation's background), the step's state and time,
the parameters before the step's `bind_dt` bindings, and the effective held
inputs, in a group at the elements the leaf reads, compared bit for bit.
"""
struct JacAt
    model::Vector{Float64}
    u::Vector{Float64}
    t::Float64
    p::Vector{Float64}
    held::Union{Nothing, IdDict}
    J::Any
end

"""
The Jacobians of the trials from one start point of a grouped subcycle with
`tolerance.reuse_jacobian` (D219): per leaf, the first formed at the start
(kept through the second half, for the retries) and the most recent. With
`"trial"` (D273, `trial`), every step of the trial uses the start's, and
`factors` keeps per leaf the factors of W the first run of a pair formed, by
the pair and the step's index in the run, until the second run ends.
"""
struct TrialJacobians
    start::Float64
    writes::Union{Nothing, Vector{Int}}  # mutable entries of the invocation's background
    trial::Bool
    leaves::Dict{String, Vector{Union{Nothing, JacAt}}}
    factors::Dict{String, Dict{Tuple{Int, Int}, Any}}
end
TrialJacobians(start::Float64, writes = nothing, trial::Bool = false) =
    TrialJacobians(start, writes, trial, Dict{String, Vector{Union{Nothing, JacAt}}}(), Dict{String, Dict{Tuple{Int, Int}, Any}}())

const _NEXT_PAIR = Threads.Atomic{Int}(0)

"""A new pair of runs for [`with_trial_role`](@ref) (D273)."""
new_pair() = Threads.atomic_add!(_NEXT_PAIR, 1)

"""
The process's counts of W factorizations under `reuse_jacobian: "trial"`
(D273): by the first run of a pair, taken by the second, and formed by the
second (its first run's step failed or took fewer steps).
"""
const TRIAL_FACTOR_STATS = (Threads.Atomic{Int}(0), Threads.Atomic{Int}(0), Threads.Atomic{Int}(0), Threads.Atomic{Int}(0), Threads.Atomic{Int}(0))

# D273: whether a step from `t` of size `h` may take the factors formed for a
# step from `tf` of size `hf`: the sizes agree to the rounding of the times
# they are computed from, 2ε·max(|t| + |h|, |tf| + |hf|) (the halves of
# [a, b], m − a and b − m, differ by twice the rounding of m), and nothing else.
_same_trial_step_size(t, h, tf, hf) = abs(h - hf) <= 2 * eps(Float64) * max(abs(t) + abs(h), abs(tf) + abs(hf))

"""
`f()` as the first (`role = :first`) or the second (`:second`) run of the
pair `pair` of a trial under `reuse_jacobian: "trial"` when `on` (D273): the
second run's steps take the factors of the first's step of the same index.
"""
function with_trial_role(f, on::Bool, role::Symbol, pair::Int)
    on || return f()
    tls = task_local_storage()
    outer = get(tls, :esi_trial_role, nothing)
    cache = get(tls, :esi_jac_reuse, nothing)
    task_local_storage(:esi_trial_role, (role, pair, Dict{String, Int}()))
    try
        return f()
    finally
        if role === :second && cache !== nothing
            for kept in values(cache.factors)
                isempty(kept) || filter!(entry -> first(entry.first) != pair, kept)
            end
        end
        task_local_storage(:esi_trial_role, outer)
    end
end

"""The run's role, its pair and the index of the leaf `id`'s step in it; `nothing` outside a pair."""
function _trial_role_step(id)
    r = get(task_local_storage(), :esi_trial_role, nothing)
    r === nothing && return nothing
    role, pair, steps = r
    k = get(steps, id, 0)
    steps[id] = k + 1
    return role, pair, k
end

"""
`tolerance.reuse_jacobian`'s value as a mode: `false` → `:off`, `true` →
`:start` (D219), `"trial"` → `:trial` (D273); `nothing` for another value.
"""
jacobian_reuse_mode(v) = v === false ? :off : v === true ? :start : v == "trial" ? :trial : nothing


"""The process's counts of Rosenbrock Jacobians in trials that reuse them (D219): formed, reused."""
const JAC_REUSE_STATS = (Threads.Atomic{Int}(0), Threads.Atomic{Int}(0))

_same_bits(a::AbstractVector, b::AbstractVector) =
    a === b || (length(a) == length(b) && all(i -> reinterpret(UInt64, Float64(a[i])) == reinterpret(UInt64, Float64(b[i])), eachindex(a, b)))

function _same_trial_holds(a, b)
    a === b && return true
    (a === nothing || b === nothing || length(a) != length(b)) && return false
    return all(a) do (input, x)
        y = get(b, input, nothing)
        y !== nothing && length(x) == length(y) && all(i -> _same_bits(x[i], y[i]), eachindex(x))
    end
end

_matches(j::JacAt, model, u, t, p, held) =
    reinterpret(UInt64, j.t) == reinterpret(UInt64, Float64(t)) && _same_bits(j.u, u) && _same_bits(j.p, p) &&
    _same_bits(j.model, model) && _same_trial_holds(j.held, held)

"""Whether a leaf's step from `u` runs in a trial that reuses Jacobians (D219)."""
_in_trial(u) = eltype(u) === Float64 && get(task_local_storage(), :esi_jac_reuse, nothing) !== nothing &&
    get(task_local_storage(), :esi_jac_leaf, nothing) !== nothing

"""
The trial cache, leaf's point and held inputs for a reusable step (D219); else
`nothing`. Only same-point reuse needs a held-input key ([`held_inputs_keyed`](@ref)).
"""
function _trial_reuse(u)
    _in_trial(u) || return nothing
    tls = task_local_storage()
    cache, leaf = tls[:esi_jac_reuse], tls[:esi_jac_leaf]
    held = get(tls, :esi_held_inputs, nothing)
    return (cache.trial || held_inputs_keyed(held)) ? (cache, leaf, held) : nothing
end

function _trial_jacobian((cache, (id, model, p), held), u, t)
    entry = get(cache.leaves, id, nothing)
    entry === nothing && return nothing
    for j in entry
        j !== nothing && _matches(j, model, u, t, p, held) && return j
    end
    return nothing
end

function _save_trial_jacobian!((cache, (id, model, p), held), u, t, J)
    entry = get!(() -> Union{Nothing, JacAt}[nothing, nothing], cache.leaves, id)
    # hold! replaces entries in the invocation's dictionary with new samples.
    at = JacAt(model, copy(u), Float64(t), p, held === nothing ? nothing : copy(held), _jac_snapshot(J))
    t == cache.start && entry[1] === nothing && (entry[1] = at)
    entry[2] = at
    return nothing
end

_jac_snapshot(J::DenseJacobian) = DenseJacobian(copy(J.A))
_jac_snapshot(J::BlockJacobian) = BlockJacobian(J.ncells, J.n, copy(J.data))
_jac_snapshot(J::StaticBlockJacobian) = StaticBlockJacobian(J.ncells, J.pattern, copy(J.data))
_jac_snapshot(J::BandedJacobian) = BandedJacobian(J.s, J.m, J.ld, copy(J.data))
_jac_snapshot(J::CellBlockJacobian{T}) where {T} = CellBlockJacobian{T}(J.s, copy(J.data))
_jac_snapshot(J) = deepcopy(J)

_jac_copy!(J::DenseJacobian, S::DenseJacobian) = copyto!(J.A, S.A)
_jac_copy!(J::Union{BlockJacobian, StaticBlockJacobian, BandedJacobian, CellBlockJacobian}, S) = copyto!(J.data, S.data)

"""
    rosenbrock_linearization(m, ctx, u, p, t, h) -> (J, ft, F)

J(uₙ) and f_t(uₙ) at `(u, p, t)` and the factors of Ŵ (spec/methods.md §4.2).
`ft` is `nothing` when it is not formed.
"""
function rosenbrock_linearization(m::RosenbrockMethod, ctx::RosenbrockContext, u, p, t, h, workspace = nothing)
    J, ft, F, _ = _rosenbrock_linearization(m, ctx, u, p, t, h, workspace)
    return J, ft, F
end

function _rosenbrock_linearization(m, ctx, u, p, t, h, workspace, kept = nothing)
    T = promote_type(eltype(u), eltype(p))
    N = length(u)
    # Operators add their entries into J, so it is cleared unless it is held.
    fresh(clear = true) = workspace === nothing ? jacobian_storage(ctx.ls, ctx.structure, T, N) :
        workspace_jacobian(ctx.structure, workspace, ctx.ls.pattern, clear)
    held = kept !== nothing && kept.held
    # D219: within a grouped trial, a Jacobian formed at the same point.
    reuse = _trial_reuse(u)
    # D273: every step of the trial uses the start's Jacobian and the
    # factors from it for a step of its size.
    if reuse !== nothing && reuse[1].trial
        out = _trial_linearization(m, ctx, reuse, u, p, t, h, workspace)
        out === nothing || return (out..., true)
    end
    J = held && workspace === nothing ? kept.J : fresh(!held)
    cached = reuse === nothing ? nothing : _trial_jacobian(reuse, u, t)
    if held
        # Formed by the attempt just rejected.
    elseif cached === nothing
        jac!(ctx.ops, J, u, p, t)
        _profile_leaf_count(:jacobians)
        reuse === nothing || _save_trial_jacobian!(reuse, u, t, J)
        # Counted too where the held inputs give no key.
        _in_trial(u) && Threads.atomic_add!(JAC_REUSE_STATS[1], 1)
    else
        _jac_copy!(J, cached.J)
        _profile_leaf_count(:jacobian_reuses)
        Threads.atomic_add!(JAC_REUSE_STATS[2], 1)
    end
    kept === nothing || (kept.J = J)
    ft = nothing
    if forms_ft(m, ctx)
        ft = fill!(stage_buffer(workspace, :ft, T, N), zero(T))
        ft!(ctx.ops, ft, u, p, t)
    end
    α = m.form === :rosenbrock23 ? inv(h * m.d[1]) : inv(h * m.gamma)
    function factor(J)
        _profile_leaf_count(:factorizations)
        return workspace === nothing ? factor_W(J, α, ctx.ls; mass = ctx.mass) : workspace_factor(J, α, ctx, workspace)
    end
    F = factor(J)
    # A W singular with a reused Jacobian: form this step's and factor again.
    if cached !== nothing && !issuccess_lu(F)
        J = fresh()
        jac!(ctx.ops, J, u, p, t)
        _profile_leaf_count(:jacobians)
        _save_trial_jacobian!(reuse, u, t, J)
        Threads.atomic_add!(JAC_REUSE_STATS[1], 1)
        F = factor(J)
        cached = nothing
    end
    return J, ft, F, cached !== nothing && reuse[1].trial
end

"""
D273: `(J, ft, F)` from the leaf's Jacobian at the trial start; the second
run of a pair takes the factors of W of the first's step of the same index
when they were formed for a step of its size (`_same_trial_step_size`), and
factors its own otherwise. `nothing` when the leaf has no Jacobian at the
start yet or W is singular with it (the step then forms its own, D219). The
kept factors own their storage, never a workspace's.
"""
function _trial_linearization(m::RosenbrockMethod, ctx::RosenbrockContext, reuse, u, p, t, h, workspace)
    cache, (id, _, _), _ = reuse
    entry = get(cache.leaves, id, nothing)
    start = entry === nothing ? nothing : entry[1]
    start === nothing && return nothing
    T = promote_type(eltype(u), eltype(p))
    N = length(u)
    role = _trial_role_step(id)
    F = nothing
    if role !== nothing && role[1] === :second
        kept = get(cache.factors, id, nothing)
        got = kept === nothing ? nothing : pop!(kept, (role[2], role[3]), nothing)
        if got !== nothing
            if _same_trial_step_size(t, h, got[3], got[2])
                F = got[1]
            else
                Threads.atomic_add!(TRIAL_FACTOR_STATS[4], 1)
            end
        end
    end
    if F === nothing
        α = m.form === :rosenbrock23 ? inv(h * m.d[1]) : inv(h * m.gamma)
        _profile_leaf_count(:factorizations)
        F = factor_W(start.J, α, ctx.ls; mass = ctx.mass)
        issuccess_lu(F) || return nothing
        if role !== nothing && role[1] === :first
            kept = get!(() -> Dict{Tuple{Int, Int}, Any}(), cache.factors, id)
            kept[(role[2], role[3])] = (F, h, t)
            Threads.atomic_add!(TRIAL_FACTOR_STATS[1], 1)
        elseif role !== nothing
            Threads.atomic_add!(TRIAL_FACTOR_STATS[3], 1)
        end
    else
        Threads.atomic_add!(TRIAL_FACTOR_STATS[2], 1)
    end
    _profile_leaf_count(:jacobian_reuses)
    Threads.atomic_add!(JAC_REUSE_STATS[2], 1)
    ft = nothing
    if forms_ft(m, ctx)
        ft = fill!(stage_buffer(workspace, :ft, T, N), zero(T))
        ft!(ctx.ops, ft, u, p, t)
    end
    return start.J, ft, F
end

# Whether the first run of a pair left the factors `F` for the second (D273).
function _trial_keeps(F)
    role = get(task_local_storage(), :esi_trial_role, nothing)
    (role === nothing || role[1] !== :first) && return false
    cache = get(task_local_storage(), :esi_jac_reuse, nothing)
    cache === nothing && return false
    leaf = get(task_local_storage(), :esi_jac_leaf, nothing)
    leaf === nothing && return false
    id = first(leaf)
    kept = get(cache.factors, id, nothing)
    kept === nothing && return false
    # _trial_role_step has advanced this leaf's counter past the current step.
    entry = get(kept, (role[2], get(role[3], id, 0) - 1), nothing)
    return entry !== nothing && first(entry) === F
end

_stage_violation(ctx::RosenbrockContext, U) = any(j -> U[j] < 0, ctx.check_stages)

"""
    rosenbrock_stages(m, ctx, u, p, t, h, k1, tk1) -> NamedTuple

Every stage of one step from `(u, t)` (generic over element types): stage
states `U`, values `f`, increments `k`, the end state, the linearization, the
number of f evaluations, and whether W was singular or a stage state violated
`domain.check_stages`. For Rosenbrock23 `k1` is a valid stored f(uₙ) (first
same as last, evaluated at `tk1`) or `nothing`.
"""
function rosenbrock_stages(m::RosenbrockMethod, ctx::RosenbrockContext, u, p, t, h, k1 = nothing; tk1 = t, workspace = nothing, kept = nothing)
    st, reused = _rosenbrock_stages(m, ctx, u, p, t, h, k1; tk1, workspace, kept)
    # D273: retake a non-finite step that used the trial matrix or its factors.
    if reused && st.u1 !== nothing && !all(isfinite, st.u1)
        Threads.atomic_add!(TRIAL_FACTOR_STATS[5], 1)
        retake, _ = task_local_storage(:esi_jac_reuse, nothing) do
            _rosenbrock_stages(m, ctx, u, p, t, h, k1; tk1, workspace)
        end
        return merge(retake, (; nf = st.nf + retake.nf))
    end
    return st
end

function _rosenbrock_stages(m::RosenbrockMethod, ctx::RosenbrockContext, u, p, t, h, k1 = nothing; tk1 = t, workspace = nothing, kept = nothing)
    T = promote_type(eltype(u), eltype(p))
    J, ft, F, reused = _rosenbrock_linearization(m, ctx, u, p, t, h, workspace, kept)
    N = length(u)
    nf = 0
    if !issuccess_lu(F)
        return (; singular = true, violation = false, nf, J, ft, F, U = nothing, fv = nothing, k = nothing, u1 = nothing), reused
    end
    violation = false
    if m.form === :rosenbrock23
        dtγ = h * m.d[1]
        σ = inv(dtγ)
        f0 = if k1 === nothing
            out = fill!(stage_buffer(workspace, :f0, T, N), zero(T))
            rhs!(ctx.ops, out, u, p, tk1)
            nf += 1
            out
        else
            k1
        end
        r1 = workspace === nothing ? copy(f0) : copyto!(stage_buffer(workspace, :k1, T, N), f0)
        ft === nothing || _addto!(r1, dtγ, ft)
        kk1 = scale_stage(stage_solve!(F, r1, workspace), σ, workspace)
        U2 = copyto!(stage_buffer(workspace, :stage, T, N), u)
        _addto!(U2, h / 2, kk1)
        violation |= _stage_violation(ctx, u) || _stage_violation(ctx, U2)
        f1 = fill!(stage_buffer(workspace, :f1, T, N), zero(T))
        rhs!(ctx.ops, f1, U2, p, t + h / 2)
        nf += 1
        r2 = if workspace === nothing
            f1 .- kk1
        else
            dest = stage_buffer(workspace, :k2, T, N)
            @. dest = f1 - kk1
        end
        kk2 = stage_solve!(F, r2, workspace)
        _scale_add!(kk2, σ, kk1)
        u1 = convert(Vector{T}, copy(u))
        _addto!(u1, h, kk2)
        return (;
                singular = false, violation, nf, J, ft, F, U = [convert(Vector{T}, u), U2], fv = [f0, f1],
                k = [kk1, kk2], u1,
            ), reused
    end
    s = m.s
    U = Vector{Vector{T}}(undef, s)
    fv = Vector{Vector{T}}(undef, s)
    k = Vector{Vector{T}}(undef, s)
    for i in 1:s
        if m.reuse_f[i]
            U[i] = U[i - 1]
            fv[i] = fv[i - 1]
        else
            Ui = convert(Vector{T}, copy(u))
            for j in 1:(i - 1)
                a = m.A[i, j]
                a == 0 || _addto!(Ui, a, k[j])
            end
            U[i] = Ui
            violation |= _stage_violation(ctx, Ui)
            fv[i] = zeros(T, N)
            rhs!(ctx.ops, fv[i], Ui, p, t + m.c[i] * h)
            nf += 1
        end
        r = copy(fv[i])
        ft === nothing || m.d[i] == 0 || _addto!(r, h * m.d[i], ft)
        if i > 1
            si = zeros(T, N)
            for j in 1:(i - 1)
                cij = m.C[i, j]
                cij == 0 || _addto!(si, cij / h, k[j])
            end
            # M sᵢ: the term is dropped on an algebraic row (§14.2).
            ctx.mass === nothing || (si[ctx.mass] .= 0)
            r .= r .+ si
        end
        k[i] = lu_solve(F, r)
    end
    u1 = convert(Vector{T}, copy(u))
    for i in 1:s
        m.b[i] == 0 || _addto!(u1, m.b[i], k[i])
    end
    return (; singular = false, violation, nf, J, ft, F, U, fv, k, u1), reused
end

# Dispatch on the stage data before doing the per-element error arithmetic.
function rosenbrock23_error_norm(m, st, f2, u, h, tol, workspace)
    kk1, kk2 = st.k
    f0, f1 = st.fv
    c32 = m.c32
    r3 = stage_buffer(workspace, :error, eltype(f2), length(f2))
    @inbounds for j in eachindex(r3)
        r3[j] = (f2[j] - c32 * (kk2[j] - f1[j])) - 2 * (kk1[j] - f0[j])
    end
    # h d f_t keeps the estimate third order; OrdinaryDiffEq adds h f_t, which makes it
    # second order when f depends on t (spec/methods.md §4.3, D62).
    st.ft === nothing || _addto!(r3, h * m.d[1], st.ft)
    kk3 = scale_stage(stage_solve!(st.F, r3, workspace), inv(h * m.d[1]), workspace)
    dto6 = h / 6
    e = workspace === nothing ? similar(f2) : kk3
    @inbounds for j in eachindex(e)
        e[j] = dto6 * ((kk1[j] - 2 * kk2[j]) + kk3[j])
    end
    return estimate_norm(e, u, st.u1, tol)
end

"""
    rosenbrock_step(m, ctx, u, p, t, h, k1, adaptive, tol; tk1, estimate = adaptive) -> StepResult

One forward step attempt, its error estimate formed when `estimate`. A singular W gives `E = 2` (spec/methods.md §4.2)
and the unchanged state; the caller distinguishes it by `singular`.
"""
function rosenbrock_step(
        m::RosenbrockMethod, ctx::RosenbrockContext, u, p, t, h, k1, adaptive::Bool, tol; tk1 = t,
        ψ = nothing, estimate::Bool = adaptive, workspace = nothing, end_value::Bool = true, kept = nothing
    )
    st = rosenbrock_stages(m, ctx, u, p, t, h, k1; tk1, workspace, kept)
    result = _rosenbrock_result(m, ctx, st, u, p, t, h, adaptive, tol, ψ, estimate, workspace, end_value)
    _trial_keeps(st.F) || release_factors!(ctx.ls, st.F)
    return result
end

function _rosenbrock_result(m, ctx, st, u, p, t, h, adaptive, tol, ψ, estimate, workspace, end_value)
    if st.singular
        return StepResult(u, 2.0, nothing, st.nf, true, false)
    end
    dq = ψ === nothing ? nothing : rosenbrock_dq(m, st, ψ, u, h)
    nf = st.nf
    u1 = st.u1
    E = NaN
    fsal = nothing
    if m.form === :rosenbrock23 && (estimate || end_value)
        # f(u_{n+1}, tₙ + h): the error estimate's f₂ and the next step's f₀
        # (§3.3); not evaluated when neither can use it (D263).
        f2 = zeros(eltype(u1), length(u1))
        rhs!(ctx.ops, f2, u1, p, t + h)
        nf += 1
        fsal = f2
        estimate && (E = rosenbrock23_error_norm(m, st, f2, u, h, tol, workspace))
    elseif estimate
        m.tab.error_estimate === :embedded ||
            throw(ConfigError("method $(m.tab.name) has no error estimate; give the leaf a dt (D52)"))
        e = nothing
        for i in 1:m.s
            bt = m.btilde[i]
            bt == 0 && continue
            if e === nothing
                e = convert(eltype(u1), bt) .* st.k[i]
            else
                _addto!(e, bt, st.k[i])
            end
        end
        E = e === nothing ? 0.0 : estimate_norm(e, u, u1, tol)
    end
    return StepResult(u1, E, fsal, nf, false, st.violation, dq)
end

"""
    rosenbrock_dq(m, st, ψ, u, h) -> Δq

The increment of the integrated functional q (q' = ψ(u), ψ linear and
time-independent, spec/adjoint.md §2.1): the method applied to the augmented
state (u, q), whose Ŵ has the extra row (-s∇ψᵀ, α). With σ = 1/(hγ), the
transformed form has k_{q,i} = ((ψ(Uᵢ) + Σⱼ (C_ij/h) k_{q,j}) + ψ(kᵢ)) / σ (the
sum from zero, ascending) and Δq = Σ bᵢ k_{q,i}; Rosenbrock23, with
dtγ = h d, has k_{q,1} = ψ(uₙ) + dtγ ψ(k₁),
k_{q,2} = ((ψ(U₂) - k_{q,1}) + dtγ (ψ(k₂) - ψ(k₁))) + k_{q,1} and
Δq = h k_{q,2}. These are the Rust implementation's forms.
"""
function rosenbrock_dq(m::RosenbrockMethod, st, ψ, u, h)
    if m.form === :rosenbrock23
        dtγ = h * m.d[1]
        kk1, kk2 = st.k
        ψk1 = ψ(kk1)
        kq1 = ψ(u) + dtγ * ψk1
        kq2 = ((ψ(st.U[2]) - kq1) + dtγ * (ψ(kk2) - ψk1)) + kq1
        return h * kq2
    end
    σ = inv(h * m.gamma)
    kq = Vector{Any}(undef, m.s)
    for i in 1:m.s
        sq = zero(eltype(st.k[i]))
        for j in 1:(i - 1)
            m.C[i, j] == 0 || (sq = sq + (m.C[i, j] / h) * kq[j])
        end
        kq[i] = ((ψ(st.U[i]) + sq) + ψ(st.k[i])) / σ
    end
    dq = zero(eltype(st.k[1]))
    for i in 1:m.s
        m.b[i] == 0 || (dq = dq + m.b[i] * kq[i])
    end
    return dq
end

"""
    rosenbrock_adjoint_step(m, ctx, u, p, t, h, λ; tk1) -> (λₙ, p̄, nf)

The discrete adjoint of one step (spec/adjoint.md §4.2), with the stages
taken from the replay (`kept`, [`KeptStep`](@ref)) or recomputed from `u`,
and the forward factorization of Ŵ reused for
the transposed solves. Transformed form: k̄ᵢ = bᵢλ; for i = s..1,
μᵢ = Ŵ⁻ᵀk̄ᵢ, σᵢ = J(Uᵢ)ᵀμᵢ, k̄ⱼ += Aᵢⱼσᵢ + (Cᵢⱼ/h)μᵢ for j < i; then
λₙ = λ + Σσᵢ + ∇ᵤΣμᵢᵀJ(u)kᵢ + ∇ᵤ(νᵀf_t), ν = Σ (h dᵢ) μᵢ, and
p̄ = Σ f_p(Uᵢ)ᵀμᵢ + ∇ₚΣμᵢᵀJkᵢ + ∇ₚ(νᵀf_t). Rosenbrock23: the pairs are
(μ₁, dtγ k₁), (μ₂, dtγ (k₂ - k₁)) and ν = dtγ μ₁. Sums run over ascending
stages (spec/adjoint.md §6.4).
"""
function rosenbrock_adjoint_step(m::RosenbrockMethod, ctx::RosenbrockContext, u, p, t, h, λ; tk1 = t, ψ = nothing, np = length(p), kept = nothing)
    # The Jacobian values at (u, t), of the replay's stages or of these.
    kept === nothing && (kept = KeptStep())
    if kept.stages === nothing
        clear_bands!(ctx.ops)
        kept.stages = rosenbrock_stages(m, ctx, u, p, t, h, nothing; tk1)
        take_bands!(kept.bands, ctx.ops)
    end
    st = kept.stages
    st.singular && throw(ReplayMismatchError("rosenbrock adjoint: W is singular on replay at t = $t, h = $h"))
    N, P = length(u), np
    ops = ctx.ops
    F = st.F
    if m.form === :rosenbrock23
        kk1, kk2 = st.k
        U2 = st.U[2]
        dtγ = h * m.d[1]
        σ = inv(dtγ)
        kb2 = h .* λ
        # With the integrated functional (q̄ = 1): the augmented Ŵᵀ has the
        # extra column -dtγ∇ψ and k̄_{q,2} = h, so μ_{q,2} = h, μ_{q,1} = 0.
        rhs2 = ψ === nothing ? kb2 : kb2 .+ (dtγ * h) .* ψ.w
        μ2 = lu_solve_transpose(F, rhs2) .* σ
        σ2 = zeros(N)
        vjp_u!(ops, σ2, U2, p, t + h / 2, μ2)
        ψ === nothing || _addto!(σ2, h, ψ.w)
        kb1 = _difference_add!(similar(kb2), kb2, μ2, h / 2, σ2)
        μ1 = lu_solve_transpose(F, kb1) .* σ
        σ1 = zeros(N)
        put_bands!(kept.bands, p)
        vjp_u!(ops, σ1, u, p, tk1, μ1)
        pairs = [(μ1, dtγ .* kk1), (μ2, dtγ .* (kk2 .- kk1))]
        λn = copy(λ)
        λn .+= σ1
        λn .+= σ2
        hu = zeros(N)
        hess_u!(ops, hu, u, p, t, pairs)
        λn .+= hu
        p̄ = zeros(P)
        vjp_p!(ops, p̄, u, p, tk1, μ1)
        vjp_p!(ops, p̄, U2, p, t + h / 2, μ2)
        hess_p!(ops, p̄, u, p, t, pairs)
        if st.ft !== nothing
            ν = dtγ .* μ1
            fu = zeros(N)
            ft_vjp_u!(ops, fu, u, p, t, ν)
            λn .+= fu
            ft_vjp_p!(ops, p̄, u, p, t, ν)
        end
        return λn, p̄, st.nf
    end
    s = m.s
    kb = Vector{Union{Nothing, Vector{Float64}}}(nothing, s)
    for i in 1:s
        m.b[i] == 0 || (kb[i] = m.b[i] .* λ)
    end
    μ = Vector{Union{Nothing, Vector{Float64}}}(nothing, s)
    σ = Vector{Union{Nothing, Vector{Float64}}}(nothing, s)
    pc = Vector{Union{Nothing, Vector{Float64}}}(nothing, s)
    # The integrated functional (q̄ = 1): k̄_{q,i} = bᵢ + Σ_{l>i} (C_li/h) μ_{q,l},
    # μ_{q,i} = k̄_{q,i}/σ, μᵢ = Ŵ⁻ᵀ(k̄ᵢ + μ_{q,i}∇ψ), and Uᵢ's cotangent gains μ_{q,i}∇ψ.
    σW = inv(h * m.gamma)
    kbq = ψ === nothing ? zeros(s) : copy(m.b)
    for i in s:-1:1
        μq = ψ === nothing ? 0.0 : kbq[i] / σW
        (kb[i] === nothing && μq == 0) && continue
        rhs = kb[i] === nothing ? zeros(N) : kb[i]
        μq == 0 || (rhs = rhs .+ μq .* ψ.w)
        μ[i] = lu_solve_transpose(F, rhs)
        τ = t + m.c[i] * h
        σ[i] = zeros(N)
        st.U[i] === st.U[1] && put_bands!(kept.bands, p)
        vjp_u!(ops, σ[i], st.U[i], p, τ, μ[i])
        μq == 0 || _addto!(σ[i], μq, ψ.w)
        pc[i] = zeros(P)
        vjp_p!(ops, pc[i], st.U[i], p, τ, μ[i])
        for j in 1:(i - 1)
            a, cij = m.A[i, j], m.C[i, j]
            (a == 0 && cij == 0) && continue
            kb[j] === nothing && (kb[j] = zeros(N))
            a == 0 || _addto!(kb[j], a, σ[i])
            # The forward step adds M sᵢ, dropped on an algebraic row, so the
            # reverse adds (Cᵢⱼ/h) M μᵢ (spec/adjoint.md §5.10, D127).
            if cij != 0
                μm = μ[i]
                ctx.mass === nothing || (μm = copy(μm); μm[ctx.mass] .= 0)
                _addto!(kb[j], cij / h, μm)
            end
            cij == 0 || μq == 0 || (kbq[j] += (cij / h) * μq)
        end
    end
    λn = copy(λ)
    p̄ = zeros(P)
    pairs = Tuple{Vector{Float64}, Vector{Float64}}[]
    ν = nothing
    for i in 1:s
        μ[i] === nothing && continue
        λn .+= σ[i]
        p̄ .+= pc[i]
        push!(pairs, (μ[i], st.k[i]))
        if st.ft !== nothing && m.d[i] != 0
            ν === nothing ? (ν = (h * m.d[i]) .* μ[i]) : _addto!(ν, h * m.d[i], μ[i])
        end
    end
    hu = zeros(N)
    hess_u!(ops, hu, u, p, t, pairs)
    λn .+= hu
    hess_p!(ops, p̄, u, p, t, pairs)
    if ν !== nothing
        fu = zeros(N)
        ft_vjp_u!(ops, fu, u, p, t, ν)
        λn .+= fu
        ft_vjp_p!(ops, p̄, u, p, t, ν)
    end
    return λn, p̄, st.nf
end
