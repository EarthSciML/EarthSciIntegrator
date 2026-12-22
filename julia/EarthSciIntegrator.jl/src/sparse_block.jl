# Sparse leaf Jacobians and pivoted LU. A column stores only its diagonal,
# assembled band points, and (during factorization) elimination fill.

struct SparseBlockJacobian{T, S <: Union{BlockDiagonalStructure, CellBlockStructure}} <: JacobianStorage
    structure::S
    columns::Vector{Dict{Int, T}}
end

function SparseBlockJacobian{T}(s, n) where {T}
    return SparseBlockJacobian(s, [Dict(i => zero(T)) for i in 1:n])
end

_same_block(s::BlockDiagonalStructure, i, j) = mod(i - j, s.ncells) == 0
_same_block(s::CellBlockStructure, i, j) = first(s.of[i]) == first(s.of[j])

@inline function addentry!(J::SparseBlockJacobian{T}, i::Integer, j::Integer, v) where {T}
    _same_block(J.structure, i, j) ||
        throw(ArgumentError("sparse Jacobian entry ($i, $j) crosses cell blocks"))
    col = J.columns[j]
    col[i] = get(col, i, zero(T)) + v
    return J
end

_entry(J::SparseBlockJacobian{T}, i, j) where {T} = get(J.columns[j], i, zero(T))
_eltype(::SparseBlockJacobian{T}) where {T} = T

function form_W(J::SparseBlockJacobian{T}, α, mass = nothing) where {T}
    W = SparseBlockJacobian{promote_type(T, typeof(α))}(J.structure, length(J.columns))
    for (j, col) in enumerate(J.columns), (i, v) in col
        W.columns[j][i] = i == j && (mass === nothing || !mass[i]) ? α - v : -v
    end
    return W
end

"""
Sparse factors of `P W = L U`. Rows pivot within their original cell block.
The places are eliminated in the order `elim` (D276): those whose row or
column holds the diagonal alone, in leaf order, then the others in leaf
order, an order fixed by the pattern alone. `perm[k]` is the row eliminated
at place `k`.
"""
struct SparseBlockLU{T, R}
    rs::Vector{R}   # the row scales (D194, linsolve.jl), in leaf order
    perm::Vector{Int}
    diag::Vector{T}
    lower::Vector{Vector{Tuple{Int, T}}}
    upper::Vector{Vector{Tuple{Int, T}}}
    ok::Bool
    original::Union{Nothing, Tuple{SparseBlockJacobian{T}, Bool}}
    elim::Vector{Int}
end

_copy_W(W::SparseBlockJacobian) = SparseBlockJacobian(W.structure, copy.(W.columns))
_finite_factors(F::SparseBlockLU) = all(_finite_solve_value, F.diag)

"""
D276: the order of elimination of the places of the pattern `columns`: those
whose row or column holds the diagonal alone (cell blocks never share an
entry, so this is each block's), in leaf order, then the others.
"""
function elimination_order(columns)
    n = length(columns)
    rows = zeros(Int, n)
    for col in columns, i in keys(col)
        rows[i] += 1
    end
    single(a) = (has = haskey(columns[a], a); length(columns[a]) == has || rows[a] == has)
    lone = [single(a) for a in 1:n]
    return [findall(lone); findall(!, lone)]
end

function lu_factor(W::SparseBlockJacobian{T}, pivot_rows::Bool; equilibrate = true) where {T}
    columns = W.columns
    n = length(columns)
    elim = elimination_order(columns)
    rank = invperm(elim)
    # Row equilibration (D194, linsolve.jl).
    R = _scale_float(T)
    rs = ones(R, n)
    if equilibrate
        amax = fill(_NOROW, n)
        for col in columns, (i, v) in col
            amax[i] = _keeprange(amax[i], v)
        end
        map!(x -> _row_scale(R, x), rs, amax)
    end
    original = all(isone, rs) ? nothing : (_copy_W(W), pivot_rows)
    row_columns = [Int[] for _ in 1:n]
    for (j, col) in enumerate(columns), i in keys(col)
        push!(row_columns[i], j)
    end
    # By position in the order of elimination: the row there, and a row's.
    perm, position = copy(elim), copy(rank)
    diag = Vector{T}(undef, n)
    lower = [Tuple{Int, T}[] for _ in 1:n]
    upper = [Tuple{Int, T}[] for _ in 1:n]
    failed() = _factor_with_retry(SparseBlockLU(rs, perm, diag, lower, upper, false, original, elim))
    if original !== nothing
        for col in columns, (i, v) in col
            scaled = v * rs[i]
            _matrix_scale_in_range(v, scaled, rs[i]) || return failed()
            col[i] = scaled
        end
    end
    for e in 1:n
        k = elim[e]
        # Active columns use physical row indices. Remove each pivot row
        # from the trailing columns so the next search sees only live rows.
        col = columns[k]
        pivot, best = perm[e], zero(primal(zero(T)))
        for (i, value) in col
            magnitude = abs(primal(value))
            isfinite(magnitude) || return failed()
            if magnitude > best || (magnitude == best && position[i] < position[pivot])
                pivot, best = i, magnitude
            end
        end
        iszero(best) && return failed()

        displaced, p = perm[e], position[pivot]
        perm[e], perm[p] = pivot, displaced
        position[pivot], position[displaced] = e, p
        diagonal = pop!(col, pivot)
        diag[k] = diagonal
        inverse = inv(diagonal)
        use_inverse = isfinite(primal(inverse))

        for j in row_columns[pivot]
            rank[j] > e || continue
            entry = pop!(columns[j], pivot)
            # A nonfinite entry of U fails the factorization (D276).
            isfinite(primal(entry)) || return failed()
            push!(upper[k], (j, entry))
        end
        sort!(upper[k]; by = e -> rank[first(e)])

        for (i, value) in col
            multiple = use_inverse ? value * inverse : value / diagonal
            original !== nothing && _lost_factor_multiple(value, multiple) && return failed()
            iszero(multiple) || push!(lower[k], (i, multiple))
            for (j, u) in upper[k]
                a = get!(columns[j], i) do
                    push!(row_columns[i], j)
                    zero(T)
                end
                columns[j][i] = a - multiple * u
            end
        end
        # Exact zeros are left out of the factors (D276).
        filter!(e -> !iszero(e[2]), upper[k])
    end

    # Triangular solves work in the final pivoted row order, by place.
    for col in lower
        map!(e -> (elim[position[e[1]]], e[2]), col, col)
        sort!(col; by = first)
    end
    rowat = similar(perm)
    for e in 1:n
        rowat[elim[e]] = perm[e]
    end
    return _factor_with_retry(SparseBlockLU(rs, rowat, diag, lower, upper, true, original, elim))
end

function _solve_scaled(F::SparseBlockLU{T}, b::AbstractVector) where {T}
    x = Vector{promote_type(T, eltype(b))}(b[F.perm])
    exact = _scale_rows!(x, F.rs; perm = F.perm)
    for k in F.elim, (i, l) in F.lower[k]
        x[i] -= l * x[k]
    end
    for k in Iterators.reverse(F.elim)
        y = x[k]
        for (j, u) in Iterators.reverse(F.upper[k])
            y -= u * x[j]
        end
        x[k] = y / F.diag[k]
    end
    return x, exact
end

function _solve_transpose_scaled(F::SparseBlockLU{T}, b::AbstractVector) where {T}
    exact = F.original === nothing || all(_normal_or_zero, b)
    x = Vector{promote_type(T, eltype(b))}(b)
    for k in F.elim
        quotient = x[k] / F.diag[k]
        exact &= !_lost_division(x[k], quotient)
        x[k] = quotient
        for (j, u) in F.upper[k]
            x[j] -= u * x[k]
        end
    end
    for k in Iterators.reverse(F.elim), (i, l) in Iterators.reverse(F.lower[k])
        x[k] -= l * x[i]
    end
    y = place!(similar(x), F.perm, x)
    return y, _scale_rows!(y, F.rs; transpose = true) & exact
end

lu_solve(F::SparseBlockLU, b::AbstractVector) = _solve_with_retry(_solve_scaled, F, b)
lu_solve_transpose(F::SparseBlockLU, b::AbstractVector) = _solve_with_retry(_solve_transpose_scaled, F, b)

issuccess_lu(F::SparseBlockLU) = F.ok
factor_W(J::SparseBlockJacobian, α, ls::LinsolveSpec; mass = nothing) = lu_factor(form_W(J, α, mass), ls.pivot)
