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

"""Sparse factors of `P W = L U`. Rows pivot within their original cell block."""
struct SparseBlockLU{T, R}
    rs::Vector{R}   # the row scales (D193, linsolve.jl), in leaf order
    perm::Vector{Int}
    diag::Vector{T}
    lower::Vector{Vector{Tuple{Int, T}}}
    upper::Vector{Vector{Tuple{Int, T}}}
    ok::Bool
end

function lu_factor(W::SparseBlockJacobian{T}, ::Bool) where {T}
    columns = W.columns
    n = length(columns)
    # Row equilibration (D193, linsolve.jl).
    R = _scale_float(T)
    amax = fill(_NOROW, n)
    for col in columns, (i, v) in col
        amax[i] = _keeprange(amax[i], v)
    end
    rs = R[_row_scale(R, x) for x in amax]
    for col in columns, (i, v) in col
        col[i] = v * rs[i]
    end
    row_columns = [Int[] for _ in 1:n]
    for (j, col) in enumerate(columns), i in keys(col)
        push!(row_columns[i], j)
    end
    perm, position = collect(1:n), collect(1:n)
    diag = Vector{T}(undef, n)
    lower = [Tuple{Int, T}[] for _ in 1:n]
    upper = [Tuple{Int, T}[] for _ in 1:n]
    for k in 1:n
        # Active columns use physical row indices. Remove each pivot row
        # from the trailing columns so the next search sees only live rows.
        col = columns[k]
        pivot, best = perm[k], zero(primal(zero(T)))
        for (i, value) in col
            magnitude = abs(primal(value))
            isfinite(magnitude) || return SparseBlockLU(rs, perm, diag, lower, upper, false)
            if magnitude > best || (magnitude == best && position[i] < position[pivot])
                pivot, best = i, magnitude
            end
        end
        iszero(best) && return SparseBlockLU(rs, perm, diag, lower, upper, false)

        displaced, p = perm[k], position[pivot]
        perm[k], perm[p] = pivot, displaced
        position[pivot], position[displaced] = k, p
        diagonal = pop!(col, pivot)
        diag[k] = diagonal
        inverse = inv(diagonal)
        use_inverse = isfinite(primal(inverse))

        for j in row_columns[pivot]
            j > k && push!(upper[k], (j, pop!(columns[j], pivot)))
        end
        sort!(upper[k]; by = first)

        for (i, value) in col
            multiple = use_inverse ? value * inverse : value / diagonal
            push!(lower[k], (i, multiple))
            for (j, u) in upper[k]
                a = get!(columns[j], i) do
                    push!(row_columns[i], j)
                    zero(T)
                end
                columns[j][i] = a - multiple * u
            end
        end
    end

    # Triangular solves work in the final pivoted row order.
    for col in lower
        map!(e -> (position[e[1]], e[2]), col, col)
        sort!(col; by = first)
    end
    return SparseBlockLU(rs, perm, diag, lower, upper, true)
end

function lu_solve(F::SparseBlockLU{T}, b::AbstractVector) where {T}
    x = Vector{promote_type(T, eltype(b))}(b[F.perm])
    @inbounds for k in eachindex(x)
        x[k] = x[k] * F.rs[F.perm[k]]
    end
    for (k, col) in enumerate(F.lower), (i, l) in col
        x[i] -= l * x[k]
    end
    for k in reverse(eachindex(x))
        y = x[k]
        for (j, u) in Iterators.reverse(F.upper[k])
            y -= u * x[j]
        end
        x[k] = y / F.diag[k]
    end
    return x
end

function lu_solve_transpose(F::SparseBlockLU{T}, b::AbstractVector) where {T}
    x = Vector{promote_type(T, eltype(b))}(b)
    for (k, row) in enumerate(F.upper)
        x[k] /= F.diag[k]
        for (j, u) in row
            x[j] -= u * x[k]
        end
    end
    for k in reverse(eachindex(x)), (i, l) in Iterators.reverse(F.lower[k])
        x[k] -= l * x[i]
    end
    return _scale_rows!(place!(similar(x), F.perm, x), F.rs)
end

issuccess_lu(F::SparseBlockLU) = F.ok
factor_W(J::SparseBlockJacobian, α, ls::LinsolveSpec; mass = nothing) = lu_factor(form_W(J, α, mass), ls.pivot)
