# Sparse leaf Jacobians and pivoted LU. The entries of a leaf's Jacobian are
# kept by column in flat vectors over a stored pattern, and each cell block is
# eliminated in a dense work matrix of the block's size, whose nonzero entries
# become the factors.

"""
The pattern of a sparse leaf Jacobian and what follows from it alone (D276).
`is`/`js` are the entries in the order they were added, `slot` each one's
place among the stored entries; column `j` stores the rows
`rowval[colptr[j]:(colptr[j + 1] - 1)]`, ascending, its diagonal always among
them. `elim` is the order of elimination of the places; `seq` the same order
cell block by cell block, block `b` being `seq[bptr[b]:(bptr[b + 1] - 1)]`.
`loc` is each stored entry's index in its block's matrix, whose rows and
columns are in the order of elimination, and `byleaf` the positions within
each block in leaf order.
"""
struct SparseBlockPattern{S}
    structure::S
    is::Vector{Int}
    js::Vector{Int}
    slot::Vector{Int}
    colptr::Vector{Int}
    rowval::Vector{Int}
    elim::Vector{Int}
    seq::Vector{Int}
    bptr::Vector{Int}
    loc::Vector{Int}
    byleaf::Vector{Int}
end

_owned_bytes(::SparseBlockPattern) = 0

_block_of(s::BlockDiagonalStructure, i) = mod(i - 1, s.ncells) + 1
_block_of(s::CellBlockStructure, i) = first(s.of[i])
_block_count(s::BlockDiagonalStructure) = s.ncells
_block_count(s::CellBlockStructure) = length(s.blocks)

function SparseBlockPattern(structure, n::Int, is::Vector{Int}, js::Vector{Int})
    rows = [Int[j] for j in 1:n]
    for (i, j) in zip(is, js)
        push!(rows[j], i)
    end
    foreach(r -> unique!(sort!(r)), rows)
    colptr = cumsum([1; length.(rows)])
    slot = Int[colptr[j] - 1 + searchsortedfirst(rows[j], i) for (i, j) in zip(is, js)]
    rowval = isempty(rows) ? Int[] : reduce(vcat, rows)
    # D276: first the places whose row or column holds the diagonal alone, in
    # leaf order, then the others.
    in_row = zeros(Int, n)
    foreach(i -> in_row[i] += 1, rowval)
    lone = [length(rows[a]) == 1 || in_row[a] == 1 for a in 1:n]
    elim = [findall(lone); findall(!, lone)]
    # The order of elimination block by block.
    members = [Int[] for _ in 1:_block_count(structure)]
    foreach(k -> push!(members[_block_of(structure, k)], k), elim)
    seq = isempty(members) ? Int[] : reduce(vcat, members)
    bptr = cumsum([1; length.(members)])
    at = zeros(Int, n)
    foreach(m -> at[m] = eachindex(m), members)
    loc = Int[
        at[rowval[q]] + (at[j] - 1) * length(members[_block_of(structure, j)])
            for j in 1:n for q in colptr[j]:(colptr[j + 1] - 1)
    ]
    byleaf = isempty(members) ? Int[] : reduce(vcat, sortperm.(members))
    return SparseBlockPattern(structure, copy(is), copy(js), slot, colptr, rowval, elim, seq, bptr, loc, byleaf)
end

"""
A leaf's Jacobian, or its `W`, by its stored entries. While entries are added
they are kept in order (`vs`, with their rows and columns in `is` and `js`
unless they follow `tracked`, a pattern of the cache); [`seal!`](@ref) sums
them into `nz` over `pattern`.
"""
mutable struct SparseBlockJacobian{T, S <: Union{BlockDiagonalStructure, CellBlockStructure}} <: JacobianStorage
    const structure::S
    const n::Int
    const cache::Union{Nothing, SparseBlockOrderCache}
    is::Vector{Int}
    js::Vector{Int}
    vs::Vector{T}
    tracked::Union{Nothing, SparseBlockPattern{S}}
    pattern::Union{Nothing, SparseBlockPattern{S}}
    nz::Vector{T}
end

function SparseBlockJacobian{T}(s::S, n, cache = nothing) where {T, S}
    tracked = _tracked_pattern(cache, s, n)
    vs = T[]
    tracked === nothing || sizehint!(vs, length(tracked.is))
    return SparseBlockJacobian{T, S}(s, n, cache, Int[], Int[], vs, tracked, nothing, T[])
end

"""A sealed matrix of the entries `nz` over `pattern`."""
_sealed(pattern::SparseBlockPattern{S}, nz::Vector{T}, cache) where {S, T} =
    SparseBlockJacobian{T, S}(pattern.structure, length(pattern.colptr) - 1, cache, Int[], Int[], T[], nothing, pattern, nz)

_same_block(s, i, j) = _block_of(s, i) == _block_of(s, j)

@inline function addentry!(J::SparseBlockJacobian{T}, i::Integer, j::Integer, v) where {T}
    J.pattern === nothing || _reopen!(J)
    p = J.tracked
    if p !== nothing
        k = length(J.vs) + 1
        if k <= length(p.is) && @inbounds(p.is[k] == i && p.js[k] == j)
            push!(J.vs, v)
            return J
        end
        _untrack!(J)
    end
    _same_block(J.structure, i, j) ||
        throw(ArgumentError("sparse Jacobian entry ($i, $j) crosses cell blocks"))
    push!(J.is, i)
    push!(J.js, j)
    push!(J.vs, v)
    return J
end

# The entries no longer follow the tracked pattern: write out those that did.
@noinline function _untrack!(J::SparseBlockJacobian{T, S}) where {T, S}
    p = J.tracked::SparseBlockPattern{S}
    k = length(J.vs)
    J.is, J.js, J.tracked = p.is[1:k], p.js[1:k], nothing
    return J
end

# More entries after the matrix was read: its stored ones come first.
@noinline function _reopen!(J::SparseBlockJacobian{T, S}) where {T, S}
    p = J.pattern::SparseBlockPattern{S}
    J.is, J.vs, J.tracked, J.pattern = copy(p.rowval), J.nz, nothing, nothing
    J.js = Int[j for j in 1:J.n for _ in p.colptr[j]:(p.colptr[j + 1] - 1)]
    J.nz = T[]
    return J
end

"""The pattern of `J`, its entries summed in the order they were added."""
function seal!(J::SparseBlockJacobian{T, S}) where {T, S}
    J.pattern === nothing || return J.pattern::SparseBlockPattern{S}
    p = J.tracked
    if p !== nothing && length(J.vs) != length(p.is)
        _untrack!(J)
        p = nothing
    end
    p === nothing && (p = _cached_pattern(J.cache, J.structure, J.n, J.is, J.js))
    nz = zeros(T, length(p.rowval))
    slot, vs = p.slot, J.vs
    @inbounds for k in eachindex(slot, vs)
        nz[slot[k]] += vs[k]
    end
    J.nz, J.pattern = nz, p
    return p
end

# The patterns a leaf's solver has met, the latest first; a Jacobian is
# compared with them entry by entry, so sharing one never changes a result.
const _KEPT_PATTERNS = 8

_tracked_pattern(::Nothing, s, n) = nothing
function _tracked_pattern(cache::SparseBlockOrderCache, s::S, n) where {S}
    p = lock(() -> isempty(cache.patterns) ? nothing : first(cache.patterns), cache.lock)
    return p isa SparseBlockPattern{S} && length(p.colptr) == n + 1 && _same_structure(p.structure, s) ? p : nothing
end
_same_structure(a, b) = a === b || a == b

_cached_pattern(::Nothing, s, n, is, js) = SparseBlockPattern(s, n, is, js)
_cached_pattern(cache::SparseBlockOrderCache, s::S, n, is, js) where {S} =
    _keep_pattern!(() -> SparseBlockPattern(s, n, is, js), cache, SparseBlockPattern{S}) do p
    length(p.colptr) == n + 1 && p.is == is && p.js == js && _same_structure(p.structure, s)
end

"""The first of the cache's patterns that `same` accepts, else `build()`'s, moved to the front."""
function _keep_pattern!(same, build, cache::SparseBlockOrderCache, ::Type{P}) where {P}
    return lock(cache.lock) do
        ps = cache.patterns
        k = findfirst(p -> p isa P && same(p), ps)
        p = k === nothing ? build() : popat!(ps, k)
        pushfirst!(ps, p)
        length(ps) > _KEPT_PATTERNS && pop!(ps)
        return p::P
    end
end

# The kept pattern that stores the same entries as `p`, so that one order of
# elimination serves both.
_shared_pattern(::Nothing, p) = p
_shared_pattern(cache::SparseBlockOrderCache, p::P) where {P <: SparseBlockPattern} =
    _keep_pattern!(() -> p, cache, P) do q
    q === p || (q.colptr == p.colptr && q.rowval == p.rowval && _same_structure(q.structure, p.structure))
end

function _entry(J::SparseBlockJacobian{T}, i, j) where {T}
    p = seal!(J)
    q = searchsortedfirst(view(p.rowval, p.colptr[j]:(p.colptr[j + 1] - 1)), i) + p.colptr[j] - 1
    return q < p.colptr[j + 1] && p.rowval[q] == i ? J.nz[q] : zero(T)
end
_eltype(::SparseBlockJacobian{T}) where {T} = T

_jac_snapshot(J::SparseBlockJacobian) = (p = seal!(J); _sealed(p, copy(J.nz), J.cache))
function _jac_copy!(J::SparseBlockJacobian, S::SparseBlockJacobian)
    p = seal!(S)
    J.is, J.js, J.vs, J.tracked = Int[], Int[], eltype(J.vs)[], nothing
    J.pattern, J.nz = p, copy(S.nz)
    return J
end

function form_W(J::SparseBlockJacobian{T}, α, mass = nothing; order_cache = nothing) where {T}
    p = seal!(J)
    W = Vector{promote_type(T, typeof(α))}(undef, length(J.nz))
    nz = J.nz
    @inbounds for j in 1:J.n, q in p.colptr[j]:(p.colptr[j + 1] - 1)
        W[q] = p.rowval[q] == j && (mass === nothing || !mass[j]) ? α - nz[q] : -nz[q]
    end
    return _sealed(_shared_pattern(order_cache, p), W, order_cache)
end

"""
Sparse factors of `P W = L U`. Rows pivot within their original cell block.
The places are eliminated in the order `elim` (D276): those whose row or
column holds the diagonal alone, in leaf order, then the others in leaf
order, an order fixed by the pattern alone. `perm[k]` is the row eliminated
at place `k`. The columns of `L` and the rows of `U` are stored one after
another in the order `seq`, block by block: those of the `e`th place are
`lptr[e]:(lptr[e + 1] - 1)` of `lidx`/`lval` and `uptr` of `uidx`/`uval`.
"""
struct SparseBlockLU{T, R, W}
    rs::Vector{R}   # the row scales (D194, linsolve.jl), in leaf order
    perm::Vector{Int}
    diag::Vector{T}
    lptr::Vector{Int}
    lidx::Vector{Int}
    lval::Vector{T}
    uptr::Vector{Int}
    uidx::Vector{Int}
    uval::Vector{T}
    ok::Bool
    original::Union{Nothing, Tuple{W, Bool}}
    seq::Vector{Int}
    elim::Vector{Int}
end

_copy_W(W::SparseBlockJacobian) = _jac_snapshot(W)
_finite_factors(F::SparseBlockLU) = all(_finite_solve_value, F.diag)

# A block's work matrix: a task's own buffer for Float64.
_block_work(::Type{T}, n) where {T} = Vector{T}(undef, n)
function _block_work(::Type{Float64}, n)
    A = get!(() -> Float64[], task_local_storage(), :esi_sparse_block_work)::Vector{Float64}
    length(A) < n && resize!(A, n)
    return A
end

function lu_factor(W::SparseBlockJacobian{T}, pivot_rows::Bool; equilibrate = true) where {T}
    p = seal!(W)
    n, nz, rowval = W.n, W.nz, p.rowval
    # Row equilibration (D194, linsolve.jl).
    R = _scale_float(T)
    rs = ones(R, n)
    if equilibrate
        amax = fill(_NOROW, n)
        @inbounds for q in eachindex(rowval, nz)
            amax[rowval[q]] = _keeprange(amax[rowval[q]], nz[q])
        end
        map!(x -> _row_scale(R, x), rs, amax)
    end
    # The factorization leaves W as it is, so a retry can start from it.
    original = all(isone, rs) ? nothing : (W, pivot_rows)
    perm, diag = zeros(Int, n), Vector{T}(undef, n)
    lptr, uptr = ones(Int, n + 1), ones(Int, n + 1)
    lidx, uidx, lval, uval = Int[], Int[], T[], T[]
    foreach(v -> sizehint!(v, length(nz)), (lidx, uidx, lval, uval))
    ok = _factor_blocks!(p, nz, rs, original !== nothing, perm, diag, lptr, lidx, lval, uptr, uidx, uval)
    # Julia 1.10 does not expose backing storage to the replay budget.
    if !isdefined(Core, :Memory) && kept_room() !== nothing
        lidx, uidx, lval, uval = copy(lidx), copy(uidx), copy(lval), copy(uval)
    end
    return _factor_with_retry(
        SparseBlockLU{T, R, typeof(W)}(rs, perm, diag, lptr, lidx, lval, uptr, uidx, uval, ok, original, p.seq, p.elim)
    )
end

function _factor_blocks!(p::SparseBlockPattern, nz::Vector{T}, rs, scaled::Bool, perm, diag, lptr, lidx, lval, uptr, uidx, uval) where {T}
    seq, bptr, loc, colptr, rowval, byleaf = p.seq, p.bptr, p.loc, p.colptr, p.rowval, p.byleaf
    widest = maximum(diff(bptr); init = 0)
    A = _block_work(T, widest^2)
    rowat = Vector{Int}(undef, widest)      # by position in the order of elimination: the row there
    rows, cols = Vector{Int}(undef, widest), Vector{Int}(undef, widest)
    @inbounds for b in 1:(length(bptr) - 1)
        first_, m = bptr[b] - 1, bptr[b + 1] - bptr[b]
        fill!(view(A, 1:(m * m)), zero(T))
        for c in 1:m
            j = seq[first_ + c]
            rowat[c] = c
            for q in colptr[j]:(colptr[j + 1] - 1)
                v, s = nz[q], rs[rowval[q]]
                if scaled
                    x = v * s
                    _matrix_scale_in_range(v, x, s) || return false
                    v = x
                end
                A[loc[q]] = v
            end
        end
        for c in 1:m
            at = (c - 1) * m
            pivot, best = c, zero(primal(zero(T)))
            for e in c:m
                magnitude = abs(primal(A[at + rowat[e]]))
                isfinite(magnitude) || return false
                magnitude > best && ((pivot, best) = (e, magnitude))
            end
            iszero(best) && return false
            rowat[c], rowat[pivot] = rowat[pivot], rowat[c]
            r = rowat[c]
            diagonal = A[at + r]
            inverse = inv(diagonal)
            use_inverse = isfinite(primal(inverse))
            nu = 0
            for j in (c + 1):m
                u = A[(j - 1) * m + r]
                iszero(u) && continue
                # A nonfinite entry of U fails the factorization (D276).
                isfinite(primal(u)) || return false
                cols[nu += 1] = j
            end
            nl = 0
            for e in (c + 1):m
                i = rowat[e]
                value = A[at + i]
                iszero(value) && continue
                multiple = use_inverse ? value * inverse : value / diagonal
                scaled && _lost_factor_multiple(value, multiple) && return false
                A[at + i] = multiple
                iszero(multiple) || (rows[nl += 1] = i)
            end
            for x in 1:nu
                to = (cols[x] - 1) * m
                u = A[to + r]
                for y in 1:nl
                    i = rows[y]
                    A[to + i] -= A[at + i] * u
                end
            end
        end
        # The factors without their exact zeros (D276), L's columns in leaf
        # order and U's rows in the order of elimination.
        for c in 1:m
            k = seq[first_ + c]
            perm[k] = seq[first_ + rowat[c]]
            diag[k] = A[(c - 1) * m + rowat[c]]
            for q in (first_ + 1):(first_ + m)
                e = byleaf[q]
                e > c || continue
                l = A[(c - 1) * m + rowat[e]]
                iszero(l) || (push!(lidx, seq[first_ + e]); push!(lval, l))
            end
            lptr[first_ + c + 1] = length(lidx) + 1
            for e in (c + 1):m
                u = A[(e - 1) * m + rowat[c]]
                iszero(u) || (push!(uidx, seq[first_ + e]); push!(uval, u))
            end
            uptr[first_ + c + 1] = length(uidx) + 1
        end
    end
    return true
end

function _solve_scaled(F::SparseBlockLU{T}, b::AbstractVector) where {T}
    x = Vector{promote_type(T, eltype(b))}(b[F.perm])
    exact = _scale_rows!(x, F.rs; perm = F.perm)
    seq = F.seq
    @inbounds for e in eachindex(seq)
        y = x[seq[e]]
        for q in F.lptr[e]:(F.lptr[e + 1] - 1)
            x[F.lidx[q]] -= F.lval[q] * y
        end
    end
    @inbounds for e in reverse(eachindex(seq))
        k = seq[e]
        y = x[k]
        for q in (F.uptr[e + 1] - 1):-1:F.uptr[e]
            y -= F.uval[q] * x[F.uidx[q]]
        end
        x[k] = y / F.diag[k]
    end
    return x, exact
end

function _solve_transpose_scaled(F::SparseBlockLU{T}, b::AbstractVector) where {T}
    exact = F.original === nothing || all(_normal_or_zero, b)
    x = Vector{promote_type(T, eltype(b))}(b)
    seq = F.seq
    @inbounds for e in eachindex(seq)
        k = seq[e]
        quotient = x[k] / F.diag[k]
        exact &= !_lost_division(x[k], quotient)
        x[k] = quotient
        for q in F.uptr[e]:(F.uptr[e + 1] - 1)
            x[F.uidx[q]] -= F.uval[q] * quotient
        end
    end
    @inbounds for e in reverse(eachindex(seq))
        y = x[seq[e]]
        for q in (F.lptr[e + 1] - 1):-1:F.lptr[e]
            y -= F.lval[q] * x[F.lidx[q]]
        end
        x[seq[e]] = y
    end
    y = place!(similar(x), F.perm, x)
    return y, _scale_rows!(y, F.rs; transpose = true) & exact
end

lu_solve(F::SparseBlockLU, b::AbstractVector) = _solve_with_retry(_solve_scaled, F, b)
lu_solve_transpose(F::SparseBlockLU, b::AbstractVector) = _solve_with_retry(_solve_transpose_scaled, F, b)

issuccess_lu(F::SparseBlockLU) = F.ok
factor_W(J::SparseBlockJacobian, α, ls::LinsolveSpec; mass = nothing) =
    lu_factor(form_W(J, α, mass; order_cache = ls.sparse_order), ls.pivot)
