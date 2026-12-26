# `static_block_lu` (D246, spec/methods.md §4.2): the LU factorization of
# independent per-cell blocks over a fixed sparsity pattern, in a fixed
# elimination order, without pivoting. linalg.rs's `static_block` module is the
# same algorithm; the two agree bit for bit.
#
# Every cell's block has the same structural nonzeros (the union over the
# leaf's operators of the entries their Jacobians can fill, plus the diagonal)
# and is eliminated in the same order (the one the plan records for the
# operators' `structure.block`). The fill is worked out once, symbolically, so
# a factorization is the same sequence of operations for every cell and every
# call: nothing in it depends on the values but the decision that it failed,
# which is what lets a device batch the cells as one program.
#
# The arithmetic is `block_lu`'s with `pivot: false` on the block with its rows
# and columns taken in the elimination order, restricted to the factors'
# pattern: `l_ik = a_ik · (1/a_kk)` (`_lu_multiple`), `a_ij ← a_ij − l_ik·a_kj`
# in ascending k for each entry, column-oriented triangular solves. Every
# skipped operation would subtract a product with an exact zero, so with finite
# values the factors and the solution equal that dense elimination's bit for
# bit (a zero may differ in sign). The rows are not equilibrated (D194):
# without pivoting a power-of-two row scale scales the factors exactly and
# leaves the solution unchanged.

"""
The symbolic factorization of one block of `n` variables (0-based, leaf order):
its elimination order and its factors' pattern, laid out for the numerical
factorization and the solves. Slots are 0-based; `entries[s + 1]` is slot `s`'s
entry `(row, col)` as `row·n + col`.
"""
struct StaticBlockPattern
    n::Int
    order::Vector{Int}
    entries::Vector{Int}
    slots::Dict{Int, Int}
    diag::Vector{Int}
    lower_start::Vector{Int}
    lower_row::Vector{Int}
    lower_slot::Vector{Int}
    upper_start::Vector{Int}
    upper_col::Vector{Int}
    upper_slot::Vector{Int}
    update::Vector{Int}
    ucol_start::Vector{Int}
    ucol_row::Vector{Int}
    ucol_slot::Vector{Int}
    lrow_start::Vector{Int}
    lrow_col::Vector{Int}
    lrow_slot::Vector{Int}
end

_owned_bytes(::StaticBlockPattern) = 0

Base.length(s::StaticBlockPattern) = length(s.entries)

"""
    StaticBlockPattern(n, order, edges)

The symbolic factorization of an `n × n` block whose structural nonzeros are
`edges` (0-based pairs `(row, col)`; the diagonal is always included),
eliminated in `order` (each of `0:n-1` once). Throws an `ArgumentError` when
`order` is not a permutation or an entry is outside the block.
"""
function StaticBlockPattern(n::Integer, order::AbstractVector{<:Integer}, edges)
    length(order) == n ||
        throw(ArgumentError("the elimination order has $(length(order)) entries, the block $n variables"))
    position = fill(-1, n)
    for (p, v) in enumerate(order)
        (0 <= v < n && position[v + 1] < 0) ||
            throw(ArgumentError("the elimination order is not a permutation of 0:$(n - 1)"))
        position[v + 1] = p - 1
    end
    rows = [BitSet(p) for p in 0:(n - 1)]
    for (i, j) in edges
        (0 <= i < n && 0 <= j < n) || throw(ArgumentError("the entry ($i, $j) is outside the $n × $n block"))
        push!(rows[position[i + 1] + 1], position[j + 1])
    end
    # Symbolic elimination: row i takes pivot k's row beyond k whenever it has
    # an entry in column k (k < i), in ascending k.
    for i in 0:(n - 1)
        row = rows[i + 1]
        k = 0
        while true
            r = filter(x -> k <= x < i, row)
            isempty(r) && break
            kk = first(r)
            union!(row, filter(>(kk), rows[kk + 1]))
            k = kk + 1
        end
    end
    slot = Dict{Tuple{Int, Int}, Int}()
    entries = Int[]
    for i in 0:(n - 1), j in rows[i + 1]
        slot[(i, j)] = length(entries)
        push!(entries, order[i + 1] * n + order[j + 1])
    end
    columns = [Int[] for _ in 1:n]
    for i in 0:(n - 1), j in rows[i + 1]
        j < i && push!(columns[j + 1], i)
    end
    s = StaticBlockPattern(
        n, collect(Int, order), entries, Dict(e => k - 1 for (k, e) in enumerate(entries)),
        [slot[(p, p)] for p in 0:(n - 1)],
        [0], Int[], Int[], [0], Int[], Int[], Int[], [0], Int[], Int[], [0], Int[], Int[]
    )
    for p in 0:(n - 1)
        right = [j for j in rows[p + 1] if j > p]
        for i in columns[p + 1]
            push!(s.lower_row, order[i + 1])
            push!(s.lower_slot, slot[(i, p)])
        end
        push!(s.lower_start, length(s.lower_row))
        for j in right
            push!(s.upper_col, order[j + 1])
            push!(s.upper_slot, slot[(p, j)])
        end
        push!(s.upper_start, length(s.upper_col))
        for i in columns[p + 1], j in right
            push!(s.update, slot[(i, j)])
        end
        for i in 0:(p - 1)
            if p in rows[i + 1]
                push!(s.ucol_row, order[i + 1])
                push!(s.ucol_slot, slot[(i, p)])
            end
        end
        push!(s.ucol_start, length(s.ucol_row))
        for j in rows[p + 1]
            j < p || continue
            push!(s.lrow_col, order[j + 1])
            push!(s.lrow_slot, slot[(p, j)])
        end
        push!(s.lrow_start, length(s.lrow_col))
    end
    return s
end

"""The entries `(row, col)` (0-based, leaf order) of the factors, in slot order."""
static_entries(s::StaticBlockPattern) = [(divrem(e, s.n)...,) for e in s.entries]

"""Jacobian entries in the static factor layout, with the cell index innermost."""
struct StaticBlockJacobian{T} <: JacobianStorage
    ncells::Int
    pattern::StaticBlockPattern
    data::Vector{T}
end
StaticBlockJacobian{T}(nc, s) where {T} = StaticBlockJacobian(nc, s, zeros(T, nc * length(s)))

@inline function addentry!(J::StaticBlockJacobian, i::Integer, j::Integer, v)
    nc, s = J.ncells, J.pattern
    ri, ci = divrem(i - 1, nc)
    rj, cj = divrem(j - 1, nc)
    ci == cj || throw(ArgumentError("entry ($i, $j) couples cells $ci and $cj of a block-diagonal Jacobian"))
    slot = get(s.slots, ri * s.n + rj, -1)
    if 0 <= ri < s.n && 0 <= rj < s.n && slot >= 0
        J.data[slot * nc + ci + 1] += v
    elseif !(0 <= ri < s.n && 0 <= rj < s.n && iszero(v))
        throw(ArgumentError("block-diagonal entry ($i, $j) is outside its pattern"))
    end
    return J
end

"""`static_block_lu`'s factors of `ncells` blocks, cell innermost: slot `s` of cell `c` at `s·ncells + c`."""
struct StaticBlockLU{T}
    ncells::Int
    pattern::StaticBlockPattern
    F::Vector{T}
    ok::Bool
end

"""
    lu_factor_static(W::BlockJacobian, pattern; factors = nothing) -> StaticBlockLU

Factor every block of `W` over `pattern` (entries of `W` outside it are not
read). The result is unsuccessful when a pivot of any cell is zero, or any
entry of the factors is not finite (a non-finite pivot, or a tiny pivot whose
multipliers overflow). `factors` is an optional buffer for the factors.
"""
function lu_factor_static(W::BlockJacobian{T}, s::StaticBlockPattern; factors = nothing) where {T}
    nc, n = W.ncells, W.n
    n == s.n || throw(ArgumentError("static_block_lu: blocks of $n, pattern of $(s.n)"))
    a = W.data
    F = factors === nothing ? Vector{T}(undef, length(s) * nc) : resize!(factors, length(s) * nc)
    @inbounds for (k, e) in enumerate(s.entries), c in 1:nc
        F[(k - 1) * nc + c] = a[e * nc + c]
    end
    return _factor_static!(F, nc, s)
end

"""Load σM − J directly into the factor slots and factor it in place."""
function lu_factor_static(J::StaticBlockJacobian, σ; mass = nothing, factors = nothing)
    nc, s = J.ncells, J.pattern
    T = promote_type(eltype(J.data), typeof(σ))
    F = factors === nothing ? Vector{T}(undef, length(J.data)) : resize!(factors, length(J.data))
    @inbounds for k in eachindex(F, J.data)
        F[k] = -J.data[k]
    end
    @inbounds for (slot, row) in zip(s.diag, s.order), c in 1:nc
        if mass === nothing || !mass[row * nc + c]
            k = slot * nc + c
            F[k] = σ - J.data[k]
        end
    end
    return _factor_static!(F, nc, s)
end

function _factor_static!(F, nc, s)
    n = s.n
    u = 0
    @inbounds for p in 0:(n - 1)
        d = s.diag[p + 1] * nc
        for c in 1:nc
            iszero(primal(F[d + c])) && return StaticBlockLU(nc, s, F, false)
        end
        below = (s.lower_start[p + 1] + 1):s.lower_start[p + 2]
        for k in below
            l = s.lower_slot[k] * nc
            for c in 1:nc
                piv = F[d + c]
                F[l + c] = _lu_multiple(F[l + c], piv, inv(piv))
            end
        end
        right = (s.upper_start[p + 1] + 1):s.upper_start[p + 2]
        for k in below
            l = s.lower_slot[k] * nc
            for kk in right
                u += 1
                t, r = s.update[u] * nc, s.upper_slot[kk] * nc
                for c in 1:nc
                    F[t + c] = F[t + c] - F[l + c] * F[r + c]
                end
            end
        end
    end
    return StaticBlockLU(nc, s, F, all(_finite_solve_value, F))
end

issuccess_lu(F::StaticBlockLU) = F.ok

"""`W⁻¹ x` in place (x species-major, `x[i·ncells + c]`)."""
function lu_solve!(F::StaticBlockLU, x::AbstractVector; scratch = nothing)
    nc, s, a = F.ncells, F.pattern, F.F
    @inbounds for p in 0:(s.n - 1)
        j = s.order[p + 1] * nc
        for k in (s.lower_start[p + 1] + 1):s.lower_start[p + 2]
            i, l = s.lower_row[k] * nc, s.lower_slot[k] * nc
            for c in 1:nc
                x[i + c] = x[i + c] - a[l + c] * x[j + c]
            end
        end
    end
    @inbounds for q in (s.n - 1):-1:0
        j, d = s.order[q + 1] * nc, s.diag[q + 1] * nc
        for c in 1:nc
            x[j + c] = x[j + c] / a[d + c]
        end
        for k in (s.ucol_start[q + 1] + 1):s.ucol_start[q + 2]
            i, us = s.ucol_row[k] * nc, s.ucol_slot[k] * nc
            for c in 1:nc
                x[i + c] = x[i + c] - a[us + c] * x[j + c]
            end
        end
    end
    return x
end

"""`W⁻ᵀ x` in place with the same factors: `Uᵀ` over ascending pivot columns, then `Lᵀ` over descending ones."""
function lu_solve_transpose!(F::StaticBlockLU, x::AbstractVector)
    nc, s, a = F.ncells, F.pattern, F.F
    @inbounds for p in 0:(s.n - 1)
        j, d = s.order[p + 1] * nc, s.diag[p + 1] * nc
        for c in 1:nc
            x[j + c] = x[j + c] / a[d + c]
        end
        for k in (s.upper_start[p + 1] + 1):s.upper_start[p + 2]
            i, us = s.upper_col[k] * nc, s.upper_slot[k] * nc
            for c in 1:nc
                x[i + c] = x[i + c] - a[us + c] * x[j + c]
            end
        end
    end
    @inbounds for q in (s.n - 1):-1:0
        j = s.order[q + 1] * nc
        for k in (s.lrow_start[q + 1] + 1):s.lrow_start[q + 2]
            i, l = s.lrow_col[k] * nc, s.lrow_slot[k] * nc
            for c in 1:nc
                x[i + c] = x[i + c] - a[l + c] * x[j + c]
            end
        end
    end
    return x
end

lu_solve(F::StaticBlockLU, b::AbstractVector) = lu_solve!(F, copyto!(Vector{promote_type(eltype(F.F), eltype(b))}(undef, length(b)), b))
lu_solve_transpose(F::StaticBlockLU, b::AbstractVector) =
    lu_solve_transpose!(F, copyto!(Vector{promote_type(eltype(F.F), eltype(b))}(undef, length(b)), b))

"""
    static_block_pattern(jac_ops, st::BlockDiagonalStructure, id, patterns) -> StaticBlockPattern

`static_block_lu`'s symbolic factorization of a `block_diagonal` leaf whose
Jacobian the bound planned operators `jac_ops` form (D246): the entries of a
cell's block that their Jacobians can fill, eliminated in the order the plan
records for their `structure.block`. Every operator must record one, and each,
restricted to the leaf's variables, must be the same and hold every one of them.
"""
function static_block_pattern(jac_ops, st::BlockDiagonalStructure, id, patterns)
    nc, n = st.ncells, st.n
    isempty(jac_ops) && throw(ConfigError("leaf $id: static_block_lu with no operator whose Jacobian it factors (D246)"))
    order = nothing
    first_name = ""
    edges = Set{Tuple{Int, Int}}()
    for o in jac_ops
        (o isa LeafOperator && !isempty(o.op.block_order)) || throw(
            ConfigError("leaf $id: static_block_lu needs every operator it factors to record a block_diagonal elimination order (structure.block), and operator $(opname(o)) does not (spec/methods.md §4.2, D246)")
        )
        L, dofs = o.op.layout, o.leaf.dofs
        oo = Int[]
        for x in o.op.block_order
            haskey(L.offset, x) || continue
            range = _var_dofs(L, x)
            k = searchsortedfirst(dofs, first(range))
            k <= length(dofs) && dofs[k] <= last(range) || continue
            push!(oo, (k - 1) ÷ nc)
        end
        if order === nothing
            order, first_name = oo, opname(o)
        elseif order != oo
            throw(ConfigError("leaf $id: static_block_lu needs one elimination order, and operators $first_name and $(opname(o)) record different orders of the leaf's variables (D246)"))
        end
        for (_, r, c) in o.points
            push!(edges, ((r - 1) ÷ nc, (c - 1) ÷ nc))
        end
    end
    return try
        projected = sort!(collect(edges))
        get!(patterns, (n, order, projected)) do
            StaticBlockPattern(n, order, projected)
        end
    catch e
        e isa ArgumentError || rethrow()
        throw(ConfigError("leaf $id: static_block_lu: operator $first_name's recorded elimination order does not cover the leaf's $n variables: $(e.msg) (D246)"))
    end
end
