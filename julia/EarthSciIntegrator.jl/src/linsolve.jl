# Linear solves with W (spec/methods.md §4.2, operator-interface.md §4,
# run-config.md §4.2 `linsolve`): `dense_lu`, an LU of the whole N × N system
# (toy problems and tests only), and `block_lu`, a batched LU of the
# block-diagonal layout, every operation applied across all lanes (cells) at
# a time with the lane index innermost.
#
# Arithmetic, fixed so the two implementations can reproduce it:
# - W is formed from J as `W_ii = α - J_ii`, `W_ij = -J_ij` (i ≠ j), with
#   α = 1/(hγ) for the transformed Rosenbrock form (Ŵ = I/(hγ) - J) and
#   α = 1/(h d) for Rosenbrock23 (whose solves are then scaled by 1/(h d),
#   rosenbrock.jl). This is OrdinaryDiffEq's `W = J - I/(hγ)` negated, which
#   is exact.
# - Factorization: Julia's `LinearAlgebra.generic_lufact!` (the same
#   arithmetic as the Rust implementation): right-looking (k, then rows i > k,
#   then columns j > k) Gaussian elimination, `l_ik = a_ik · (1/a_kk)`,
#   `a_ij ← a_ij - l_ik·a_kj`. Each
#   entry's update sequence over k is fixed, so the order of the i, j loops
#   does not change the result. With pivoting, row k is swapped with the first
#   row p ≥ k whose |a_pk| is largest (ties to the lowest index) before the
#   elimination of column k. A pivot that is zero or NaN makes W singular
#   (spec/methods.md §4.2); for `block_lu` one singular lane makes W singular.
# - Solves are column oriented: the row swaps applied in order k = 1..N; then
#   forward substitution over ascending columns j, `y_i ← y_i - l_ij y_j` for
#   i > j; then back substitution over descending columns j, `x_j = y_j / u_jj`
#   and `y_i ← y_i - u_ij x_j` for i < j. So `y_i` subtracts its terms in
#   ascending j and `x_i` in descending j. The transposed solve (`solve_Wt`,
#   spec/adjoint.md §3) with the same factors: Uᵀ by ascending columns,
#   `w_j = b_j / u_jj` and `b_i ← b_i - u_ji w_j` for i > j; Lᵀ by
#   descending columns, `z_i ← z_i - l_ji z_j` for i < j; then the swaps
#   undone in order k = N..1.
# - No fused multiply-adds. Generic over the element type, so `Dual` numbers
#   pass through for the frozen-tape tangent; pivots are chosen on primal values.
# - Row equilibration (D194): before the factorization, each row of W is
#   scaled by `_row_scale` of the row's largest primal magnitude, a power of
#   two that puts the scaled row's largest magnitude in [1, 2), so
#   `D W = L U` with the pivots chosen on `D W`. A solve scales `b` by `D`
#   first; a transposed solve scales its result by `D` last. The scales are
#   powers of two, so the scaling is exact.

# The arrays of one sparse factorization (sparse_block.jl, `SparseBlockLU`).
struct FactorArrays{T, R}
    rs::Vector{R}
    perm::Vector{Int}
    diag::Vector{T}
    lptr::Vector{Int}
    lidx::Vector{Int}
    lval::Vector{T}
    uptr::Vector{Int}
    uidx::Vector{Int}
    uval::Vector{T}
end
FactorArrays{T, R}() where {T, R} = FactorArrays{T, R}(R[], Int[], T[], Int[], Int[], T[], Int[], Int[], T[])

# What a factorization needs only while it runs: the rows' ranges, and by
# position in a block's order of elimination the rows and columns.
struct FactorScratch
    ranges::Vector{Tuple{Float64, Float64}}
    rowat::Vector{Int}
    rows::Vector{Int}
    cols::Vector{Int}
end
FactorScratch() = FactorScratch(Tuple{Float64, Float64}[], Int[], Int[], Int[])

# The arrays of a leaf's sparse Jacobians and factors that nothing reads any
# more, for its next step. An array belongs to one matrix from the time it is
# taken until it is given back, so the lanes of a grouped subcycle, each a task
# of its own, share them; each grows to the largest size met and stays.
struct SpareArrays
    entries::Vector{Vector{Float64}}     # of Jacobians while entries are added
    matrices::Vector{Vector{Float64}}    # the stored entries of a W
    factors::Vector{FactorArrays{Float64, Float64}}
    scratch::Vector{FactorScratch}
end
SpareArrays() = SpareArrays(Vector{Float64}[], Vector{Float64}[], FactorArrays{Float64, Float64}[], FactorScratch[])

# The stored patterns a leaf's `sparse_block_lu` has met, with their orders of
# elimination (D276, `SparseBlockPattern`), shared by its factorizations.
struct SparseBlockOrderCache
    lock::ReentrantLock
    patterns::Vector{Any}
    spare::SpareArrays
end
SparseBlockOrderCache() = SparseBlockOrderCache(ReentrantLock(), Any[], SpareArrays())

_owned_bytes(::SparseBlockOrderCache) = 0

"""Which linear solver a leaf uses for W, and its options."""
struct LinsolveSpec
    kind::Symbol      # :dense_lu, :block_lu, :sparse_block_lu, :static_block_lu or :banded
    pivot::Bool
    # `static_block_lu`'s block pattern (D246), set when the leaf is built
    # ([`static_block_pattern`](@ref)); `nothing` for the other solvers.
    pattern::Union{Nothing, StaticBlockPattern}
    sparse_order::Union{Nothing, SparseBlockOrderCache}
end
LinsolveSpec(kind::Symbol, pivot::Bool, pattern) =
    LinsolveSpec(kind, pivot, pattern, kind === :sparse_block_lu ? SparseBlockOrderCache() : nothing)
LinsolveSpec(kind::Symbol, pivot::Bool) = LinsolveSpec(kind, pivot, nothing)

"""
    parse_linsolve(x, structure, id) -> LinsolveSpec

The leaf's `linsolve` option. `"auto"` (or absent) is `block_lu` on a
block-diagonal leaf and `dense_lu` otherwise. `block_lu.pivot` defaults to
`true` (spec/run-config.md does not give a default; see the stage report).
"""
function parse_linsolve(x, s::Structure, id; has_w = true)
    kind, opts = if x === nothing || x == "auto"
        (s isa BlockDiagonalStructure ? "block_lu" : "dense_lu"), Dict{String, Any}()
    elseif x isa AbstractString
        String(x), Dict{String, Any}()
    elseif x isa AbstractDict && length(x) == 1
        k, v = only(x)
        String(k), v
    else
        throw(ConfigError("leaf $id: linsolve $(repr(x))"))
    end
    if kind == "dense_lu"
        isempty(opts) || throw(ConfigError("leaf $id: dense_lu takes no options"))
        return LinsolveSpec(:dense_lu, true)
    elseif kind in ("block_lu", "sparse_block_lu")
        s isa Union{BlockDiagonalStructure, CellBlockStructure} ||
            throw(ConfigError("leaf $id: linsolve $kind needs a block_diagonal or cell_block leaf (operator-interface.md §4, §8.3); its operators' structure is dense"))
        if kind == "sparse_block_lu"
            all(==("refine"), keys(opts)) || throw(ConfigError("leaf $id: sparse_block_lu takes only the refine option"))
            refine = get(opts, "refine", 0)
            refine isa Integer && !(refine isa Bool) && refine >= 0 ||
                throw(ConfigError("leaf $id: sparse_block_lu.refine must be a non-negative integer"))
            iszero(refine) || throw(UnsupportedError("leaf $id: sparse_block_lu.refine needs low-precision factors"))
            return LinsolveSpec(:sparse_block_lu, true)
        end
        for k in keys(opts)
            k in ("pivot", "refine") || throw(UnsupportedError("leaf $id: block_lu option '$k' is not implemented in this stage"))
        end
        # A plan writes every option explicitly (spec/plan.md §7.1), refine 0 included.
        get(opts, "refine", 0) == 0 ||
            throw(UnsupportedError("leaf $id: block_lu refine = $(opts["refine"]) (iterative refinement) is not implemented in this stage"))
        return LinsolveSpec(:block_lu, Bool(get(opts, "pivot", true)))
    elseif kind == "static_block_lu"
        (!has_w || s isa BlockDiagonalStructure) ||
            throw(ConfigError("leaf $id: static_block_lu needs a block_diagonal leaf (operator-interface.md §8.3, D246)"))
        isempty(opts) || throw(ConfigError("leaf $id: static_block_lu takes no options"))
        return LinsolveSpec(:static_block_lu, false)
    elseif kind == "banded"
        s isa ColumnStructure || throw(
            ConfigError(
                "leaf $id: linsolve banded needs column storage (operator-interface.md §4, §8.3: " *
                    "the states its own operators write, each whole, holding the vertical axis of its column operators or a face set of it at one dimension at most, " *
                    "over the same horizontal index sets, one of them holding the axis)"
            )
        )
        isempty(opts) || throw(ConfigError("leaf $id: banded takes no options"))
        return LinsolveSpec(:banded, true)
    else
        throw(UnsupportedError("leaf $id: linsolve '$kind' is not implemented in this stage (dense_lu, block_lu, sparse_block_lu, static_block_lu and banded are)"))
    end
end

"""The Jacobian storage the leaf's linear solver owns (operator-interface.md §4)."""
jacobian_storage(ls::LinsolveSpec, s::Structure, ::Type{T}, N) where {T} =
    ls.kind === :static_block_lu ? StaticBlockJacobian{T}(s.ncells, ls.pattern) :
    ls.kind === :block_lu ? (s isa CellBlockStructure ? CellBlockJacobian{T}(s) : BlockJacobian{T}(s.ncells, s.n)) :
    ls.kind === :sparse_block_lu ? SparseBlockJacobian{T}(s, N, ls.sparse_order) :
    ls.kind === :banded ? BandedJacobian{T}(s) : DenseJacobian{T}(N)

_singular_pivot(x) = (v = primal(x); iszero(v) || isnan(v))

# Row equilibration (D194, spec/methods.md §4.2).
"""The floating-point type under an element type (`Float64` for a `Dual` of `Float64`)."""
_scale_float(::Type{T}) where {T} = typeof(primal(zero(T)))

"""
    _row_scale(R, (mx, mn)) -> R

The scale of a row whose largest magnitude is `mx` and smallest nonzero one
`mn`: `2^s` with `s = -exponent(mx)`, so the scaled row's largest magnitude
lies in [1, 2); `s` is raised so that `mn` stays a normal `R`, lowered so
that `mx` does not overflow, then clamped so that the scale itself is a
normal `R`, so the scaling is exact. A zero or non-finite row keeps 1
(linalg.rs's `row_scale`).
"""
function _row_scale(::Type{R}, r::Tuple{Float64, Float64}) where {R}
    mx, mn = r
    (mx > 0 && isfinite(mx)) || return one(R)
    lo, hi = R === Float32 ? (-126, 127) : (-1022, 1023)
    emax, emin = exponent(mx), exponent(mn)
    s = clamp(min(max(-emax, lo - emin), hi - emax), lo, hi)
    return R(ldexp(1.0, s))
end

# The type `R` is an argument: a closure over it is not compiled for it.
function _row_scales!(rs::Vector{R}, ranges) where {R}
    for i in eachindex(rs, ranges)
        rs[i] = _row_scale(R, ranges[i])
    end
    return rs
end

"""`(max, smallest nonzero)` of a row's primal magnitudes with `v` taken in; a NaN changes neither."""
function _keeprange(r::Tuple{Float64, Float64}, v)
    a = Float64(abs(primal(v)))
    mx, mn = r
    return (a > mx ? a : mx, (a > 0 && a < mn) ? a : mn)
end
const _NOROW = (0.0, Inf)

# A subnormal transpose intermediate may have lost precision before the
# final multiply. Forward scaling can likewise lose a nonzero RHS entry.
_normal_or_zero(x) = true
_normal_or_zero(x::AbstractFloat) = iszero(x) || abs(x) >= floatmin(typeof(x))
_normal_or_zero(x::ForwardDiff.Dual) = _normal_or_zero(ForwardDiff.value(x)) && all(_normal_or_zero, ForwardDiff.partials(x))
_finite_solve_value(x) = isfinite(x)
_finite_solve_value(x::ForwardDiff.Dual) = _finite_solve_value(ForwardDiff.value(x)) && all(_finite_solve_value, ForwardDiff.partials(x))
_nonzero_components_preserved(x, y) = iszero(x) || !iszero(y)
_lost_factor_multiple(entry, multiple) = !iszero(primal(entry)) && iszero(primal(multiple))
function _lost_division(entry, quotient)
    return !iszero(primal(entry)) && (iszero(primal(quotient)) || !_normal_or_zero(primal(quotient)))
end
_lu_multiple(entry, pivot, inverse) = _finite_solve_value(inverse) ? entry * inverse : entry / pivot

function _nonzero_components_preserved(x::ForwardDiff.Dual, y::ForwardDiff.Dual)
    return _nonzero_components_preserved(ForwardDiff.value(x), ForwardDiff.value(y)) &&
        all(_nonzero_components_preserved(a, b) for (a, b) in zip(ForwardDiff.partials(x), ForwardDiff.partials(y)))
end

_matrix_scale_in_range(v, scaled, scale) = true
function _matrix_scale_in_range(v::ForwardDiff.Dual, scaled::ForwardDiff.Dual, scale)
    return isone(scale) || (_finite_solve_value(scaled) && _normal_or_zero(scaled) && _nonzero_components_preserved(v, scaled))
end

"""Scale a leaf-order vector and report whether scaling stayed in range."""
function _scale_rows!(x::AbstractVector, rs::AbstractVector; transpose = false, perm = nothing)
    exact = true
    @inbounds for i in eachindex(rs)
        s = rs[perm === nothing ? i : perm[i]]
        isone(s) && continue
        v = x[i]
        scaled = v * s
        x[i] = scaled
        exact &= _finite_solve_value(scaled) && _normal_or_zero(transpose ? v : scaled) &&
            _nonzero_components_preserved(v, scaled)
    end
    return exact
end

_copy_W(W::Matrix) = copy(W)
_copy_matrix_entries(data, buffer::Nothing) = copy(data)
_copy_matrix_entries(data, buffer) = copyto!(resize!(buffer, length(data)), data)
_copy_W(W::BlockJacobian, buffer = nothing) = BlockJacobian(W.ncells, W.n, _copy_matrix_entries(W.data, buffer))
_copy_W(W::BandedJacobian{T}) where {T} = BandedJacobian{T}(W.s, W.m, W.ld, copy(W.data))
_copy_W(W::CellBlockJacobian{T}, buffer = nothing) where {T} = CellBlockJacobian{T}(W.s, _copy_matrix_entries(W.data, buffer))

function _solve_with_retry(solve, F, b)
    return first(_solve_with_retry_status(solve, F, b))
end

function _solve_with_retry_status(solve, F, b)
    x, exact = solve(F, b)
    if F.original !== nothing && (!exact || !all(_finite_solve_value, x))
        W, pivot = F.original
        G = lu_factor(_copy_W(W), pivot; equilibrate = false)
        if issuccess_lu(G)
            y, retry_exact = solve(G, b)
            all(_finite_solve_value, y) && return y, retry_exact
        end
        return x, false
    end
    return x, exact
end

function _solve_with_retry!(solve!, F, x, scratch)
    F.original === nothing && (solve!(F, x); return x)
    b = scratch === nothing ? copy(x) : copyto!(resize!(scratch, length(x)), x)
    exact = solve!(F, x)
    if !exact || !all(_finite_solve_value, x)
        W, pivot = F.original
        G = lu_factor(_copy_W(W), pivot; equilibrate = false)
        if issuccess_lu(G)
            solve!(G, b)
            all(_finite_solve_value, b) && copyto!(x, b)
        end
    end
    return x
end

_finite_factors(F) = all(_finite_solve_value, F.F)

function _factor_with_retry(F, args...)
    # Reserve the input matrix before scaling. The arithmetic starts again
    # from that input if scaling causes a lost or nonfinite pivot.
    if F.original !== nothing && (!F.ok || !_finite_factors(F))
        original, pivot = F.original
        if isempty(args)
            return lu_factor(original, pivot; equilibrate = false)
        end
        return lu_factor!(original, pivot, args...; equilibrate = false)
    end
    return F
end

# ---------------------------------------------------------------------------
# Dense

"""LU factors of a dense W with row swaps `perm` (row k was swapped with row perm[k])."""
struct DenseLU{T, R}
    F::Matrix{T}
    perm::Vector{Int}
    rs::Vector{R}   # the row scales (D194)
    ok::Bool
    original::Union{Nothing, Tuple{Matrix{T}, Bool}}
end

"""`W = α I - J` as a new dense matrix (see the file header for the arithmetic)."""
function form_W(J::DenseJacobian, α, mass = nothing)
    A = J.A
    N = size(A, 1)
    T = promote_type(eltype(A), typeof(α))
    W = Matrix{T}(undef, N, N)
    # With a mass mask (an index-1 DAE, spec/methods.md §14), an algebraic
    # row's diagonal is -J_ii: W = αM - J.
    @inbounds for j in 1:N, i in 1:N
        W[i, j] = i == j && (mass === nothing || !mass[i]) ? α - A[i, j] : -A[i, j]
    end
    return W
end

function lu_factor(W::Matrix{T}, pivot::Bool; equilibrate = true) where {T}
    N = size(W, 1)
    perm = collect(1:N)
    R = _scale_float(T)
    rs = ones(R, N)
    if equilibrate
        amax = fill(_NOROW, N)
        @inbounds for j in 1:N, i in 1:N
            amax[i] = _keeprange(amax[i], W[i, j])
        end
        _row_scales!(rs, amax)
    end
    original = all(isone, rs) ? nothing : (_copy_W(W), pivot)
    if original !== nothing
        @inbounds for j in 1:N, i in 1:N
            v = W[i, j]
            scaled = v * rs[i]
            _matrix_scale_in_range(v, scaled, rs[i]) || return _factor_with_retry(DenseLU(W, perm, rs, false, original))
            W[i, j] = scaled
        end
    end
    @inbounds for k in 1:N
        if pivot
            p = k
            best = abs(primal(W[k, k]))
            for i in (k + 1):N
                a = abs(primal(W[i, k]))
                if a > best
                    best, p = a, i
                end
            end
            perm[k] = p
            if p != k
                for j in 1:N
                    W[k, j], W[p, j] = W[p, j], W[k, j]
                end
            end
        end
        piv = W[k, k]
        _singular_pivot(piv) && return _factor_with_retry(DenseLU(W, perm, rs, false, original))
        pinv = inv(piv)
        for i in (k + 1):N
            entry = W[i, k]
            multiple = _lu_multiple(entry, piv, pinv)
            if original !== nothing && _lost_factor_multiple(entry, multiple)
                return _factor_with_retry(DenseLU(W, perm, rs, false, original))
            end
            W[i, k] = multiple
        end
        for j in (k + 1):N
            akj = W[k, j]
            for i in (k + 1):N
                W[i, j] = W[i, j] - W[i, k] * akj
            end
        end
    end
    return _factor_with_retry(DenseLU(W, perm, rs, true, original))
end

"""`W⁻¹ b` (`solve_W`)."""
function _solve_scaled(F::DenseLU, b::AbstractVector)
    A = F.F
    N = length(b)
    T = promote_type(eltype(A), eltype(b))
    x = Vector{T}(undef, N)
    copyto!(x, b)
    exact = _scale_rows!(x, F.rs)
    @inbounds for k in 1:N
        p = F.perm[k]
        p != k && ((x[k], x[p]) = (x[p], x[k]))
    end
    @inbounds for j in 1:N, i in (j + 1):N
        x[i] = x[i] - A[i, j] * x[j]
    end
    @inbounds for j in N:-1:1
        x[j] = x[j] / A[j, j]
        for i in 1:(j - 1)
            x[i] = x[i] - A[i, j] * x[j]
        end
    end
    return x, exact
end

"""`W⁻ᵀ b` (`solve_Wt`) with the same factors."""
function _solve_transpose_scaled(F::DenseLU, b::AbstractVector)
    exact = F.original === nothing || all(_normal_or_zero, b)
    A = F.F
    N = length(b)
    T = promote_type(eltype(A), eltype(b))
    x = Vector{T}(undef, N)
    copyto!(x, b)
    @inbounds for j in 1:N
        quotient = x[j] / A[j, j]
        exact &= !_lost_division(x[j], quotient)
        x[j] = quotient
        for i in (j + 1):N
            x[i] = x[i] - A[j, i] * x[j]
        end
    end
    @inbounds for j in N:-1:2, i in 1:(j - 1)
        x[i] = x[i] - A[j, i] * x[j]
    end
    @inbounds for k in N:-1:1
        p = F.perm[k]
        p != k && ((x[k], x[p]) = (x[p], x[k]))
    end
    return x, _scale_rows!(x, F.rs; transpose = true) & exact
end

# ---------------------------------------------------------------------------
# Block diagonal, lane-innermost: entry (i, j) (0-based) of cell c is at
# 0-based offset (i*n + j)*ncells + c; DOF i of cell c is at i*ncells + c.

"""Batched LU factors of a block-diagonal W, `perm[k*ncells + c + 1]` the row swapped with row k in cell c."""
struct BlockLU{T, R}
    ncells::Int
    n::Int
    F::Vector{T}
    perm::Vector{Int}
    rs::Vector{R}   # the row scales (D194), DOF i of cell c at i*ncells + c
    ok::Bool
    original::Union{Nothing, Tuple{BlockJacobian{T}, Bool}}
end

function form_W(J::BlockJacobian, α, mass = nothing)
    nc, n = J.ncells, J.n
    T = promote_type(eltype(J.data), typeof(α))
    W = BlockJacobian(nc, n, Vector{T}(undef, length(J.data)))
    return form_W!(W, J, α, mass)
end

function form_W!(W::BlockJacobian, J::BlockJacobian, α, mass)
    nc, n = J.ncells, J.n
    @inbounds for i in 0:(n - 1), j in 0:(n - 1)
        base = (i * n + j) * nc
        for c in 1:nc
            W.data[base + c] = i == j && (mass === nothing || !mass[i * nc + c]) ? α - J.data[base + c] : -J.data[base + c]
        end
    end
    return W
end

lu_factor(W::BlockJacobian{T}, pivot::Bool; equilibrate = true) where {T} =
    lu_factor!(W, pivot, Int[], Vector{Base.promote_op(inv, T)}(); equilibrate)
function lu_factor!(
        W::BlockJacobian{T}, pivot::Bool, perm::Vector{Int}, pinv::Vector;
        equilibrate = true, original_buffer = nothing, row_scales = nothing, row_ranges = nothing,
    ) where {T}
    nc, n = W.ncells, W.n
    a = W.data
    at(i, j) = (i * n + j) * nc          # 0-based (i, j) → offset of lane 0, minus 1
    resize!(perm, n * nc)
    resize!(pinv, nc)
    ok = true
    R = _scale_float(T)
    rs = row_scales === nothing ? Vector{R}(undef, n * nc) : resize!(row_scales, n * nc)
    if equilibrate
        amax = row_ranges === nothing ? fill(_NOROW, n * nc) : fill!(resize!(row_ranges, n * nc), _NOROW)
        @inbounds for i in 0:(n - 1), j in 0:(n - 1), c in 1:nc
            amax[i * nc + c] = _keeprange(amax[i * nc + c], a[at(i, j) + c])
        end
        _row_scales!(rs, amax)
    else
        fill!(rs, one(R))
    end
    original = all(isone, rs) ? nothing : (_copy_W(W, original_buffer), pivot)
    if original !== nothing
        @inbounds for i in 0:(n - 1), j in 0:(n - 1), c in 1:nc
            v = a[at(i, j) + c]
            scaled = v * rs[i * nc + c]
            _matrix_scale_in_range(v, scaled, rs[i * nc + c]) || return _factor_with_retry(BlockLU(nc, n, a, perm, rs, false, original), perm, pinv)
            a[at(i, j) + c] = scaled
        end
    end
    @inbounds for k in 0:(n - 1)
        if pivot
            for c in 1:nc
                p = k
                best = abs(primal(a[at(k, k) + c]))
                for i in (k + 1):(n - 1)
                    v = abs(primal(a[at(i, k) + c]))
                    if v > best
                        best, p = v, i
                    end
                end
                perm[k * nc + c] = p
                if p != k
                    for j in 0:(n - 1)
                        a[at(k, j) + c], a[at(p, j) + c] = a[at(p, j) + c], a[at(k, j) + c]
                    end
                end
            end
        else
            for c in 1:nc
                perm[k * nc + c] = k
            end
        end
        for c in 1:nc
            _singular_pivot(a[at(k, k) + c]) && (ok = false)
        end
        ok || return _factor_with_retry(BlockLU(nc, n, a, perm, rs, false, original), perm, pinv)
        for c in 1:nc
            pinv[c] = inv(a[at(k, k) + c])
        end
        for i in (k + 1):(n - 1)
            for c in 1:nc
                entry = a[at(i, k) + c]
                multiple = _lu_multiple(entry, a[at(k, k) + c], pinv[c])
                if original !== nothing && _lost_factor_multiple(entry, multiple)
                    return _factor_with_retry(BlockLU(nc, n, a, perm, rs, false, original), perm, pinv)
                end
                a[at(i, k) + c] = multiple
            end
            for j in (k + 1):(n - 1)
                for c in 1:nc
                    a[at(i, j) + c] = a[at(i, j) + c] - a[at(i, k) + c] * a[at(k, j) + c]
                end
            end
        end
    end
    return _factor_with_retry(BlockLU(nc, n, a, perm, rs, true, original), perm, pinv)
end

function _solve_scaled(F::BlockLU, b::AbstractVector)
    T = promote_type(eltype(F.F), eltype(b))
    x = copyto!(Vector{T}(undef, length(b)), b)
    return x, _solve_scaled!(F, x)
end

function _solve_scaled!(F::BlockLU, x::AbstractVector)
    nc, n, a = F.ncells, F.n, F.F
    at(i, j) = (i * n + j) * nc
    exact = _scale_rows!(x, F.rs)
    @inbounds for k in 0:(n - 1), c in 1:nc
        p = F.perm[k * nc + c]
        p != k && ((x[k * nc + c], x[p * nc + c]) = (x[p * nc + c], x[k * nc + c]))
    end
    @inbounds for j in 0:(n - 2), i in (j + 1):(n - 1), c in 1:nc
        x[i * nc + c] = x[i * nc + c] - a[at(i, j) + c] * x[j * nc + c]
    end
    @inbounds for j in (n - 1):-1:0
        for c in 1:nc
            x[j * nc + c] = x[j * nc + c] / a[at(j, j) + c]
        end
        for i in 0:(j - 1), c in 1:nc
            x[i * nc + c] = x[i * nc + c] - a[at(i, j) + c] * x[j * nc + c]
        end
    end
    return exact
end

function _solve_transpose_scaled(F::BlockLU, b::AbstractVector)
    exact = F.original === nothing || all(_normal_or_zero, b)
    nc, n, a = F.ncells, F.n, F.F
    at(i, j) = (i * n + j) * nc
    T = promote_type(eltype(a), eltype(b))
    x = Vector{T}(undef, length(b))
    copyto!(x, b)
    @inbounds for j in 0:(n - 1)
        for c in 1:nc
            quotient = x[j * nc + c] / a[at(j, j) + c]
            exact &= !_lost_division(x[j * nc + c], quotient)
            x[j * nc + c] = quotient
        end
        for i in (j + 1):(n - 1), c in 1:nc
            x[i * nc + c] = x[i * nc + c] - a[at(j, i) + c] * x[j * nc + c]
        end
    end
    @inbounds for j in (n - 1):-1:1, i in 0:(j - 1), c in 1:nc
        x[i * nc + c] = x[i * nc + c] - a[at(j, i) + c] * x[j * nc + c]
    end
    @inbounds for k in (n - 1):-1:0, c in 1:nc
        p = F.perm[k * nc + c]
        p != k && ((x[k * nc + c], x[p * nc + c]) = (x[p * nc + c], x[k * nc + c]))
    end
    return x, _scale_rows!(x, F.rs; transpose = true) & exact
end

# ---------------------------------------------------------------------------
# Banded, per column (`banded`, D131): `dense_lu`'s arithmetic on each column's
# level-major matrix, restricted to the band (spec/methods.md §4.2). As in
# LAPACK's gbtrf/gbtrs, a row exchange at column k swaps columns k onward only;
# the multipliers of earlier columns stay where they were computed, and the
# forward solve applies exchange k just before eliminating column k. The
# factors and the solve then give each entry the same operations in the same
# order as `dense_lu`, which applies every exchange to the whole row and then
# solves; only skipped exact zeros differ. The transposed solve is its own
# (spec/methods.md §4.2): Uᵀ by ascending columns as `dense_lu`'s, then for
# j = m-1, …, 0, `y_j ← y_j - l_ij y_i` over ascending i in j+1..j+kl, then
# exchange j undone.
#
# A column with a border (D191) is [[A, B], [C, D]], solved through the Schur
# complement of A: the factorization replaces B by Z = A⁻¹B (one banded solve
# per border column) and factors S = D − C Z (each entry D_ij − Σ_l C_il Z_lj,
# l ascending) by `dense_lu`; the solve takes y = A⁻¹ b_A, solves
# S x_B = b_B − C y and sets x_A = y − Z x_B; the transposed solve solves
# Sᵀ y_B = b_B − Zᵀ b_A, then Aᵀ y_A = b_A − Cᵀ y_B.
# If either factorization fails, partial pivoting on the original full
# column can use a border row as a pivot instead.
#
# The decoupled DOFs of a column structure (D153) make W = [[W_c, B], [0, D]],
# D diagonal: the solve divides the decoupled entries by D, subtracts each
# coupling's B_rc x_c from its row in ascending coupling order, then solves
# the columns; the transposed solve solves the columns transposed, subtracts
# each coupling's B_rc y_r from c's entry, then divides by D.

"""
Per-column LU factors of a banded W. `perm[col*m + k + 1]` is the local row
swapped with row k of column col (0-based). A bordered column has either a
factored Schur complement in `schur[col + 1]` or full factors in `dense_columns[col]`.
"""
struct BandedLU{T, R}
    s::ColumnStructure
    m::Int
    ld::Int
    F::Vector{T}
    perm::Vector{Int}
    schur::Vector{DenseLU{T, R}}
    dense_columns::Dict{Int, DenseLU{T, R}}
    rs::Vector{R}
    ok::Bool
    original::Union{Nothing, Tuple{BandedJacobian{T}, Bool}}
end

function form_W(J::BandedJacobian, α, mass = nothing)
    s, m, ld = J.s, J.m, J.ld
    T = promote_type(eltype(J.data), typeof(α))
    W = Vector{T}(undef, length(J.data))
    @inbounds for x in eachindex(W)
        W[x] = -J.data[x]
    end
    @inbounds for col in 0:(s.ncols - 1), c in 0:(m - 1)
        if mass === nothing || !mass[column_dof(s, col, c) + 1]
            o = _band_at(J, col, c, c) + 1
            W[o] = α - J.data[o]
        end
    end
    @inbounds for col in 0:(s.ncols - 1), i in 0:(s.nbd - 1)
        if mass === nothing || !mass[column_border_dof(s, col, i) + 1]
            o = _d_at(s, col, i, i) + 1
            W[o] = α - J.data[o]
        end
    end
    nb = _nband(s)
    @inbounds for (k, d) in enumerate(s.decoupled)
        if mass === nothing || !mass[d + 1]
            W[nb + k] = α - J.data[nb + k]
        end
    end
    return BandedJacobian{T}(s, m, ld, W)
end

# Column `col`'s banded A y = y in place, from the factors `a` and exchanges `perm`.
function _band_solve!(y, a, perm, s::ColumnStructure, ld, col)
    m, kl, ku = s.m, s.kl, s.ku
    at(r, c) = col * ld * m + c * ld + kl + ku + r - c + 1
    @inbounds for k in 0:(m - 1)
        p = perm[col * m + k + 1]
        p != k && ((y[k + 1], y[p + 1]) = (y[p + 1], y[k + 1]))
        for i in (k + 1):min(k + kl, m - 1)
            y[i + 1] = y[i + 1] - a[at(i, k)] * y[k + 1]
        end
    end
    @inbounds for j in (m - 1):-1:0
        y[j + 1] = y[j + 1] / a[at(j, j)]
        for i in max(0, j - kl - ku):(j - 1)
            y[i + 1] = y[i + 1] - a[at(i, j)] * y[j + 1]
        end
    end
    return y
end

# Column `col`'s banded Aᵀ y = y in place.
function _band_solve_transpose!(y, a, perm, s::ColumnStructure, ld, col)
    m, kl, ku = s.m, s.kl, s.ku
    at(r, c) = col * ld * m + c * ld + kl + ku + r - c + 1
    exact = true
    # Uᵀ by ascending columns.
    @inbounds for j in 0:(m - 1)
        value = y[j + 1] / a[at(j, j)]
        exact &= !_lost_division(y[j + 1], value)
        y[j + 1] = value
        for i in (j + 1):min(j + kl + ku, m - 1)
            y[i + 1] = y[i + 1] - a[at(j, i)] * y[j + 1]
        end
    end
    # Lᵀ by descending columns, each exchange undone after its column.
    @inbounds for j in (m - 1):-1:0
        for i in (j + 1):min(j + kl, m - 1)
            y[j + 1] = y[j + 1] - a[at(i, j)] * y[i + 1]
        end
        p = perm[col * m + j + 1]
        p != j && ((y[j + 1], y[p + 1]) = (y[p + 1], y[j + 1]))
    end
    return exact
end

function _factor_column_band!(W::BandedJacobian, perm, col, pivot, scaled)
    s, m, ld = W.s, W.m, W.ld
    kl, ku = s.kl, s.ku
    a = W.data
    at(r, c) = _band_at(W, col, r, c) + 1
    @inbounds for k in 0:(m - 1)
        rmax, cmax = min(k + kl, m - 1), min(k + kl + ku, m - 1)
        p = k
        if pivot
            best = abs(primal(a[at(k, k)]))
            for i in (k + 1):rmax
                v = abs(primal(a[at(i, k)]))
                if v > best
                    best, p = v, i
                end
            end
        end
        perm[col * m + k + 1] = p
        if p != k
            for j in k:cmax
                a[at(k, j)], a[at(p, j)] = a[at(p, j)], a[at(k, j)]
            end
        end
        piv = a[at(k, k)]
        _singular_pivot(piv) && return false
        pinv = inv(piv)
        for i in (k + 1):rmax
            entry = a[at(i, k)]
            multiple = _lu_multiple(entry, piv, pinv)
            scaled && _lost_factor_multiple(entry, multiple) && return false
            a[at(i, k)] = multiple
        end
        for j in (k + 1):cmax
            akj = a[at(k, j)]
            for i in (k + 1):rmax
                a[at(i, j)] = a[at(i, j)] - a[at(i, k)] * akj
            end
        end
    end
    width = m * ld
    return !scaled || all(_finite_solve_value, view(a, (col * width + 1):((col + 1) * width)))
end

function _factor_column_schur!(W::BandedJacobian{T}, perm, col, pivot, equilibrate, Z) where {T}
    s, m, a = W.s, W.m, W.data
    nbd = s.nbd
    # Keep the original B until the Schur factorization succeeds.
    for j in 0:(nbd - 1)
        y = view(Z, :, j + 1)
        copyto!(y, 1, a, _b_at(s, col, 0, j) + 1, m)
        _band_solve!(y, a, perm, s, W.ld, col)
    end
    all(_finite_solve_value, Z) || return nothing
    S = Matrix{T}(undef, nbd, nbd)
    @inbounds for j in 0:(nbd - 1), i in 0:(nbd - 1)
        v = a[_d_at(s, col, i, j) + 1]
        for l in 0:(m - 1)
            v = v - a[_c_at(s, col, i, l) + 1] * Z[l + 1, j + 1]
        end
        S[i + 1, j + 1] = v
    end
    all(_finite_solve_value, S) || return nothing
    F = lu_factor(S, pivot; equilibrate)
    F.ok && _finite_factors(F) || return nothing
    copyto!(a, _b_at(s, col, 0, 0) + 1, Z, 1, length(Z))
    return F
end

function _factor_dense_column(W::BandedJacobian{T}, col, original_band, pivot, equilibrate) where {T}
    s, m, ld, a = W.s, W.m, W.ld, W.data
    nbd = s.nbd
    dense = zeros(T, m + nbd, m + nbd)
    @inbounds for c in 0:(m - 1)
        for r in max(0, c - s.ku):min(m - 1, c + s.kl)
            dense[r + 1, c + 1] = original_band[c * ld + s.kl + s.ku + r - c + 1]
        end
        for i in 0:(nbd - 1)
            dense[m + i + 1, c + 1] = a[_c_at(s, col, i, c) + 1]
        end
    end
    @inbounds for j in 0:(nbd - 1)
        for r in 0:(m - 1)
            dense[r + 1, m + j + 1] = a[_b_at(s, col, r, j) + 1]
        end
        for i in 0:(nbd - 1)
            dense[m + i + 1, m + j + 1] = a[_d_at(s, col, i, j) + 1]
        end
    end
    all(_finite_solve_value, dense) || return nothing
    F = lu_factor(dense, pivot; equilibrate)
    return F.ok && _finite_factors(F) ? F : nothing
end

"""Visit each stored entry with its row in leaf order."""
function _column_row_entries(f, W::BandedJacobian)
    s, m = W.s, W.m
    @inbounds for col in 0:(s.ncols - 1), c in 0:(m - 1), r in max(0, c - s.ku):min(c + s.kl, m - 1)
        f(_band_at(W, col, r, c) + 1, column_dof(s, col, r) + 1)
    end
    @inbounds for col in 0:(s.ncols - 1), j in 0:(s.nbd - 1)
        for l in 0:(m - 1)
            f(_b_at(s, col, l, j) + 1, column_dof(s, col, l) + 1)
            f(_c_at(s, col, j, l) + 1, column_border_dof(s, col, j) + 1)
        end
        for i in 0:(s.nbd - 1)
            f(_d_at(s, col, i, j) + 1, column_border_dof(s, col, i) + 1)
        end
    end
    nb, nd = _nband(s), length(s.decoupled)
    @inbounds for (k, d) in enumerate(s.decoupled)
        f(nb + k, d + 1)
    end
    @inbounds for (j, (r, _)) in enumerate(s.couplings)
        f(nb + nd + j, r + 1)
    end
    return nothing
end

function lu_factor(W::BandedJacobian{T}, pivot::Bool; equilibrate = true) where {T}
    s, m, ld = W.s, W.m, W.ld
    nbd = s.nbd
    a = W.data
    perm = Vector{Int}(undef, m * s.ncols)
    R = _scale_float(T)
    schur = Vector{DenseLU{T, R}}(undef, nbd > 0 ? s.ncols : 0)
    dense_columns = Dict{Int, DenseLU{T, R}}()
    rs = ones(R, length(s.slot))
    if equilibrate
        ranges = fill(_NOROW, length(rs))
        _column_row_entries((offset, row) -> (ranges[row] = _keeprange(ranges[row], a[offset])), W)
        _row_scales!(rs, ranges)
    end
    scaled = !all(isone, rs)
    original = scaled ? (_copy_W(W), pivot) : nothing
    result(ok) = _factor_with_retry(BandedLU(s, m, ld, a, perm, schur, dense_columns, rs, ok, original))
    if scaled
        in_range = true
        _column_row_entries(W) do offset, row
            value = a[offset] * rs[row]
            in_range &= _matrix_scale_in_range(a[offset], value, rs[row])
            a[offset] = value
        end
        in_range && all(_finite_solve_value, a) || return result(false)
    end
    nb = _nband(s)
    for k in eachindex(s.decoupled)
        _singular_pivot(a[nb + k]) && return result(false)
    end
    original_band = Vector{T}(undef, nbd > 0 ? m * ld : 0)
    Z = Matrix{T}(undef, m, nbd)
    for col in 0:(s.ncols - 1)
        if nbd == 0
            _factor_column_band!(W, perm, col, pivot, scaled) || return result(false)
            continue
        end
        copyto!(original_band, 1, a, col * m * ld + 1, length(original_band))
        if _factor_column_band!(W, perm, col, pivot, scaled)
            F = _factor_column_schur!(W, perm, col, pivot, equilibrate, Z)
            if F !== nothing
                schur[col + 1] = F
                continue
            end
        end
        F = _factor_dense_column(W, col, original_band, pivot, equilibrate)
        F === nothing && return result(false)
        dense_columns[col] = F
        copyto!(a, col * m * ld + 1, original_band, 1, length(original_band))
    end
    return result(true)
end

function _solve_dense_column!(solve, x, F, b, s, col)
    dofs = [
        [column_dof(s, col, l) + 1 for l in 0:(s.m - 1)]
        [column_border_dof(s, col, j) + 1 for j in 0:(s.nbd - 1)]
    ]
    values, exact = _solve_with_retry_status(solve, F, b[dofs])
    x[dofs] = values
    return exact
end

function _solve_scaled(F::BandedLU, b::AbstractVector)
    s, m, a, nbd = F.s, F.m, F.F, F.s.nbd
    T = promote_type(eltype(a), eltype(b))
    x = Vector{T}(undef, length(b))
    y = Vector{T}(undef, m)
    z = Vector{T}(undef, nbd)
    nb, nd = _nband(s), length(s.decoupled)
    # The decoupled DOFs, then the couplings, into a copy of b.
    bb = copyto!(similar(x), b)
    exact = _scale_rows!(bb, F.rs)
    @inbounds for (k, d) in enumerate(s.decoupled)
        bb[d + 1] = bb[d + 1] / a[nb + k]
        x[d + 1] = bb[d + 1]
    end
    @inbounds for (j, (r, c)) in enumerate(s.couplings)
        bb[r + 1] = bb[r + 1] - a[nb + nd + j] * bb[c + 1]
    end
    @inbounds for col in 0:(s.ncols - 1)
        dense = get(F.dense_columns, col, nothing)
        if dense !== nothing
            exact &= _solve_dense_column!(_solve_scaled, x, dense, bb, s, col)
            continue
        end
        for l in 0:(m - 1)
            y[l + 1] = bb[column_dof(s, col, l) + 1]
        end
        _band_solve!(y, a, F.perm, s, F.ld, col)
        if nbd > 0
            for i in 0:(nbd - 1)
                v = bb[column_border_dof(s, col, i) + 1]
                for l in 0:(m - 1)
                    v = v - a[_c_at(s, col, i, l) + 1] * y[l + 1]
                end
                z[i + 1] = v
            end
            xb, schur_exact = _solve_with_retry_status(_solve_scaled, F.schur[col + 1], z)
            exact &= schur_exact
            for l in 0:(m - 1), j in 0:(nbd - 1)
                y[l + 1] = y[l + 1] - a[_b_at(s, col, l, j) + 1] * xb[j + 1]
            end
            for i in 0:(nbd - 1)
                x[column_border_dof(s, col, i) + 1] = xb[i + 1]
            end
        end
        for l in 0:(m - 1)
            x[column_dof(s, col, l) + 1] = y[l + 1]
        end
    end
    return x, exact
end

function _solve_transpose_scaled(F::BandedLU, b::AbstractVector)
    s, m, a, nbd = F.s, F.m, F.F, F.s.nbd
    T = promote_type(eltype(a), eltype(b))
    x = Vector{T}(undef, length(b))
    y = Vector{T}(undef, m)
    z = Vector{T}(undef, nbd)
    exact = F.original === nothing || all(_normal_or_zero, b)
    @inbounds for col in 0:(s.ncols - 1)
        dense = get(F.dense_columns, col, nothing)
        if dense !== nothing
            exact &= _solve_dense_column!(_solve_transpose_scaled, x, dense, b, s, col)
            continue
        end
        for l in 0:(m - 1)
            y[l + 1] = b[column_dof(s, col, l) + 1]
        end
        if nbd > 0
            for j in 0:(nbd - 1)
                v = b[column_border_dof(s, col, j) + 1]
                for l in 0:(m - 1)
                    v = v - a[_b_at(s, col, l, j) + 1] * y[l + 1]
                end
                z[j + 1] = v
            end
            yb, schur_exact = _solve_with_retry_status(_solve_transpose_scaled, F.schur[col + 1], z)
            exact &= schur_exact
            for l in 0:(m - 1), i in 0:(nbd - 1)
                y[l + 1] = y[l + 1] - a[_c_at(s, col, i, l) + 1] * yb[i + 1]
            end
            for j in 0:(nbd - 1)
                x[column_border_dof(s, col, j) + 1] = yb[j + 1]
            end
        end
        exact &= _band_solve_transpose!(y, a, F.perm, s, F.ld, col)
        for l in 0:(m - 1)
            x[column_dof(s, col, l) + 1] = y[l + 1]
        end
    end
    nb, nd = _nband(s), length(s.decoupled)
    @inbounds for d in s.decoupled
        x[d + 1] = b[d + 1]
    end
    @inbounds for (j, (r, c)) in enumerate(s.couplings)
        x[c + 1] = x[c + 1] - a[nb + nd + j] * x[r + 1]
    end
    @inbounds for (k, d) in enumerate(s.decoupled)
        value = x[d + 1] / a[nb + k]
        exact &= !_lost_division(x[d + 1], value)
        x[d + 1] = value
    end
    return x, _scale_rows!(x, F.rs; transpose = true) & exact
end

# ---------------------------------------------------------------------------
# Cell blocks (`block_lu` on `cell_block` storage, D179): `dense_lu`'s
# arithmetic on each cell block's matrix in turn, with partial pivoting unless
# `pivot` is false (spec/methods.md §4.2). The blocks' matrices lie in one
# vector (`CellBlockStructure`); the factorization is done in place on it, and
# the solves work on each block's entries of the right-hand side where they
# lie, through the block's leaf DOFs, so neither gathers nor allocates per
# block. With a forward workspace (rosenbrock.jl) the Jacobian, W and the row
# exchanges reuse its vectors.

"""Per-block LU factors of a `cell_block` W, in place in `F` (laid out as the storage); `perm[start[k] + i]` the row of block `k` swapped with its row `i`."""
struct CellBlockLU{T, R}
    s::CellBlockStructure
    F::Vector{T}
    perm::Vector{Int}
    rs::Vector{R}   # the row scales (D194), in leaf order
    ok::Bool
    original::Union{Nothing, Tuple{CellBlockJacobian{T}, Bool}}
end

function form_W(J::CellBlockJacobian, α, mass = nothing)
    T = promote_type(eltype(J.data), typeof(α))
    return form_W!(CellBlockJacobian{T}(J.s, Vector{T}(undef, length(J.data))), J, α, mass)
end

function form_W!(W::CellBlockJacobian, J::CellBlockJacobian, α, mass)
    s = J.s
    @inbounds for (k, b) in enumerate(s.blocks)
        n, o = length(b), s.offset[k]
        for j in 1:n, i in 1:n
            A = J.data[o + (j - 1) * n + i]
            W.data[o + (j - 1) * n + i] = i == j && (mass === nothing || !mass[b[i]]) ? α - A : -A
        end
    end
    return W
end

lu_factor(W::CellBlockJacobian, pivot::Bool; equilibrate = true) = lu_factor!(W, pivot, Int[]; equilibrate)
function lu_factor!(W::CellBlockJacobian{T}, pivot::Bool, perm::Vector{Int}; equilibrate = true, original_buffer = nothing) where {T}
    s, a = W.s, W.data
    resize!(perm, length(s.of))
    # Row equilibration (D194), block by block.
    R = _scale_float(T)
    rs = ones(R, length(s.of))
    if equilibrate
        @inbounds for (blk, b) in enumerate(s.blocks)
            n, o = length(b), s.offset[blk]
            for i in 1:n
                m = _NOROW
                for j in 1:n
                    m = _keeprange(m, a[o + (j - 1) * n + i])
                end
                rs[b[i]] = _row_scale(R, m)
            end
        end
    end
    original = all(isone, rs) ? nothing : (_copy_W(W, original_buffer), pivot)
    if original !== nothing
        @inbounds for (blk, b) in enumerate(s.blocks)
            n, o = length(b), s.offset[blk]
            for j in 1:n, i in 1:n
                v = a[o + (j - 1) * n + i]
                scaled = v * rs[b[i]]
                _matrix_scale_in_range(v, scaled, rs[b[i]]) || return _factor_with_retry(CellBlockLU(s, a, perm, rs, false, original), perm)
                a[o + (j - 1) * n + i] = scaled
            end
        end
    end
    @inbounds for (blk, b) in enumerate(s.blocks)
        n, o, p0 = length(b), s.offset[blk], s.start[blk]
        at(i, j) = o + (j - 1) * n + i
        for k in 1:n
            perm[p0 + k] = k
        end
        for k in 1:n
            if pivot
                p = k
                best = abs(primal(a[at(k, k)]))
                for i in (k + 1):n
                    v = abs(primal(a[at(i, k)]))
                    if v > best
                        best, p = v, i
                    end
                end
                perm[p0 + k] = p
                if p != k
                    for j in 1:n
                        a[at(k, j)], a[at(p, j)] = a[at(p, j)], a[at(k, j)]
                    end
                end
            end
            piv = a[at(k, k)]
            _singular_pivot(piv) && return _factor_with_retry(CellBlockLU(s, a, perm, rs, false, original), perm)
            pinv = inv(piv)
            for i in (k + 1):n
                entry = a[at(i, k)]
                multiple = _lu_multiple(entry, piv, pinv)
                if original !== nothing && _lost_factor_multiple(entry, multiple)
                    return _factor_with_retry(CellBlockLU(s, a, perm, rs, false, original), perm)
                end
                a[at(i, k)] = multiple
            end
            for j in (k + 1):n
                akj = a[at(k, j)]
                for i in (k + 1):n
                    a[at(i, j)] = a[at(i, j)] - a[at(i, k)] * akj
                end
            end
        end
    end
    return _factor_with_retry(CellBlockLU(s, a, perm, rs, true, original), perm)
end

function _solve_scaled(F::CellBlockLU, b::AbstractVector)
    T = promote_type(eltype(F.F), eltype(b))
    x = copyto!(Vector{T}(undef, length(b)), b)
    return x, _solve_scaled!(F, x)
end

"""`W⁻¹ x` in place: `dense_lu`'s solve on each block's entries of `x`."""
function _solve_scaled!(F::CellBlockLU, x::AbstractVector)
    s, a = F.s, F.F
    exact = _scale_rows!(x, F.rs)
    @inbounds for (blk, b) in enumerate(s.blocks)
        n, o, p0 = length(b), s.offset[blk], s.start[blk]
        at(i, j) = o + (j - 1) * n + i
        for k in 1:n
            p = F.perm[p0 + k]
            p != k && ((x[b[k]], x[b[p]]) = (x[b[p]], x[b[k]]))
        end
        for j in 1:n, i in (j + 1):n
            x[b[i]] = x[b[i]] - a[at(i, j)] * x[b[j]]
        end
        for j in n:-1:1
            x[b[j]] = x[b[j]] / a[at(j, j)]
            for i in 1:(j - 1)
                x[b[i]] = x[b[i]] - a[at(i, j)] * x[b[j]]
            end
        end
    end
    return exact
end

function _solve_transpose_scaled(F::CellBlockLU, b::AbstractVector)
    T = promote_type(eltype(F.F), eltype(b))
    x = copyto!(Vector{T}(undef, length(b)), b)
    return x, _solve_transpose_scaled!(F, x)
end

"""`W⁻ᵀ x` in place: `dense_lu`'s transposed solve on each block's entries of `x`."""
function _solve_transpose_scaled!(F::CellBlockLU, x::AbstractVector)
    exact = F.original === nothing || all(_normal_or_zero, x)
    s, a = F.s, F.F
    @inbounds for (blk, b) in enumerate(s.blocks)
        n, o, p0 = length(b), s.offset[blk], s.start[blk]
        at(i, j) = o + (j - 1) * n + i
        for j in 1:n
            quotient = x[b[j]] / a[at(j, j)]
            exact &= !_lost_division(x[b[j]], quotient)
            x[b[j]] = quotient
            for i in (j + 1):n
                x[b[i]] = x[b[i]] - a[at(j, i)] * x[b[j]]
            end
        end
        for j in n:-1:2, i in 1:(j - 1)
            x[b[i]] = x[b[i]] - a[at(j, i)] * x[b[j]]
        end
        for k in n:-1:1
            p = F.perm[p0 + k]
            p != k && ((x[b[k]], x[b[p]]) = (x[b[p]], x[b[k]]))
        end
    end
    return _scale_rows!(x, F.rs; transpose = true) & exact
end

const DirectLU = Union{DenseLU, BlockLU, BandedLU, CellBlockLU}
lu_solve(F::DirectLU, b::AbstractVector) = _solve_with_retry(_solve_scaled, F, b)
lu_solve_transpose(F::DirectLU, b::AbstractVector) = _solve_with_retry(_solve_transpose_scaled, F, b)
lu_solve!(F::Union{BlockLU, CellBlockLU}, x::AbstractVector; scratch = nothing) =
    _solve_with_retry!(_solve_scaled!, F, x, scratch)
lu_solve_transpose!(F::CellBlockLU, x::AbstractVector) =
    _solve_with_retry!(_solve_transpose_scaled!, F, x, nothing)

issuccess_lu(F::Union{DenseLU, BlockLU, BandedLU, CellBlockLU}) = F.ok

"""
    factor_W(J, α, ls) -> factors

Form `W = α I - J` from the Jacobian storage and factor it with the leaf's
linear solver. Check `issuccess_lu` before solving.
"""
factor_W(J::Union{DenseJacobian, BlockJacobian, BandedJacobian, CellBlockJacobian}, α, ls::LinsolveSpec; mass = nothing) =
    lu_factor(form_W(J, α, mass), ls.pivot)
factor_W(J::StaticBlockJacobian, α, ::LinsolveSpec; mass = nothing) = lu_factor_static(J, α; mass)
