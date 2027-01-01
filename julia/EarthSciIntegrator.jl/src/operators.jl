# The operator interface (spec/operator-interface.md).
#
# Binding (operator-interface.md §5): the spec's calls are Julia methods on an
# operator type, with a `!` because they write into `out`:
#
#   spec name                  Julia method
#   rhs(out, u, p, t)          rhs!(op, out, u, p, t)
#   jvp_u(out, u, p, t, v)     jvp_u!(op, out, u, p, t, v)
#   vjp_u(out, u, p, t, w)     vjp_u!(op, out, u, p, t, w)
#   vjp_p(out, u, p, t, w)     vjp_p!(op, out, u, p, t, w)
#   jac(out, u, p, t)          jac!(op, out::JacobianStorage, u, p, t)
#   ft(out, u, p, t)           ft!(op, out, u, p, t)
#   hess_u(out, u, p, t, μ)    hess_u!(op, out, u, p, t, μ)   μ: a vector of (μᵢ, wᵢ) pairs
#   hess_p(out, u, p, t, μ)    hess_p!(op, out, u, p, t, μ)
#   ft_vjp_u(out, u, p, t, ν)  ft_vjp_u!(op, out, u, p, t, ν)
#   ft_vjp_p(out, u, p, t, ν)  ft_vjp_p!(op, out, u, p, t, ν)
#   apply(out, u, p, t, Δ)     apply!(op, out, mask, u, p, t, Δ)        (maps, §7)
#   map_vjp(...)               map_vjp!(op, out_u, out_p, u, p, t, Δ, mask, w)
#   map_jvp(...)               map_jvp!(op, out, u, p, t, Δ, mask, v_u, v_p)
#
# Every call except `apply!` accumulates into `out` (§3). The methods are
# generic over the element types of `u` and `p`, so `ForwardDiff.Dual` numbers
# can be pushed through them for the frozen-tape tangent (spec/adjoint.md §2.3).

"""Supertype of term operators: an additive contribution `f_k(u, p, t)` to a leaf's right-hand side."""
abstract type AbstractOperator end

"""Supertype of map operators (operator-interface.md §7)."""
abstract type AbstractMapOperator end

"""Layout and Jacobian structure of an operator or a leaf (operator-interface.md §2)."""
abstract type Structure end

"""No structure promised; DOF order is the operator set's own."""
struct DenseStructure <: Structure end

"""
    BlockDiagonalStructure(ncells, n)

`ncells` independent cells of `n` DOFs each, species-major: DOF `i` of cell
`c` (both 0-based) is at 0-based index `i*ncells + c`.
"""
struct BlockDiagonalStructure <: Structure
    ncells::Int
    n::Int
end

Base.:(==)(a::BlockDiagonalStructure, b::BlockDiagonalStructure) = a.ncells == b.ncells && a.n == b.n

"""
    CellBlockStructure

The `cell_block` storage of a leaf (operator-interface.md §4, D179): the
leaf's DOFs partitioned into independent blocks, one per cell of its
operators' cell axes, each block's DOFs in ascending leaf order. `blocks[k]`
holds block `k`'s 1-based leaf DOFs; `of[d]` is `(k, i)`, the block and the
1-based place in it of leaf DOF `d`. The blocks' matrices lie one after
another in one vector, each column-major: entry `(i, j)` of block `k` is at
`offset[k] + (j - 1) * length(blocks[k]) + i`; `start[k] + i` is the place of
block `k`'s row `i` among all the blocks' rows.
"""
struct CellBlockStructure <: Structure
    blocks::Vector{Vector{Int}}
    of::Vector{Tuple{Int, Int}}
    offset::Vector{Int}
    start::Vector{Int}
end

Base.:(==)(a::CellBlockStructure, b::CellBlockStructure) = a.blocks == b.blocks

"""
    cell_block_layout(n, blocks) -> CellBlockStructure or String

The `cell_block` storage of a leaf of `n` DOFs with `blocks` (1-based leaf
DOFs, each ascending), or why it has none: a DOF in two blocks, in none, or
outside the leaf.
"""
function cell_block_layout(n, blocks)
    of = fill((0, 0), n)
    for (k, b) in enumerate(blocks), (i, d) in enumerate(b)
        (1 <= d <= n && of[d] == (0, 0)) || return "leaf DOF $d is in two cell blocks or outside the leaf"
        issorted(b) || return "cell block $k is not in ascending order"
        of[d] = (k, i)
    end
    d = findfirst(==((0, 0)), of)
    d === nothing || return "leaf DOF $d is in no cell block"
    offset = cumsum([0; [length(b)^2 for b in blocks]])
    start = cumsum([0; [length(b) for b in blocks]])
    return CellBlockStructure(blocks, of, offset[1:(end - 1)], start[1:(end - 1)])
end

"""The length of the vector that holds every block's matrix ([`CellBlockStructure`](@ref))."""
storage_length(s::CellBlockStructure) = isempty(s.blocks) ? 0 : s.offset[end] + length(s.blocks[end])^2

"""
    ColumnVar(start, dims)
    ColumnVar(start, nv, stride, ncols)

One state variable of a [`ColumnStructure`](@ref) (D153, D191): its DOFs
are contiguous in the leaf's state from the 0-based index `start`,
column-major over its shape, whose dimensions have the extents and roles
`dims`, each `(extent, role)` with `role` `:horizontal`, `:vertical` (the
column axis or a face set of it) or `:other` (an other axis, spec/plan.md
§5.2.1). A variable with a vertical dimension (at most one) is a column
variable, one without a border variable. The horizontal dimensions, in
order, give the column, the same for every variable of a structure.

The four-argument form is a column variable without other axes: its
vertical dimension has extent `nv` and is preceded by horizontal dimensions
whose extents multiply to `stride`, `ncols` horizontal positions in all.
"""
struct ColumnVar
    start::Int
    dims::Vector{Tuple{Int, Symbol}}
end
ColumnVar(start::Integer, nv::Integer, stride::Integer, ncols::Integer) =
    ColumnVar(start, [(Int(stride), :horizontal), (Int(nv), :vertical), (div(ncols, max(stride, 1)), :horizontal)])

"""The extent of `v`'s vertical dimension, `nothing` for a border variable."""
function column_nv(v::ColumnVar)
    i = findfirst(d -> d[2] === :vertical, v.dims)
    return i === nothing ? nothing : v.dims[i][1]
end
_column_product(v::ColumnVar, role) = prod((d[1] for d in v.dims if d[2] === role); init = 1)
"""`v`'s elements in a level of a column, or in a column's border: the product of its other axes' extents."""
column_width(v::ColumnVar) = _column_product(v, :other)

"""The 0-based DOF of `v` at column `col`, level `k` (ignored for a border variable) and element `e` (column-major over its other axes)."""
function column_var_dof(v::ColumnVar, col, k, e)
    d, stride = v.start, 1
    for (n, role) in v.dims
        if role === :horizontal
            col, i = divrem(col, n)
        elseif role === :vertical
            i = k
        else
            e, i = divrem(e, n)
        end
        d += i * stride
        stride *= n
    end
    return d
end

"""
    ColumnStructure

The `column` storage of a leaf (operator-interface.md §4, D131, D153, D191):
`ncols` columns, each of `m` banded DOFs and `nbd` border DOFs, and some
decoupled DOFs.

- Columns. Each column [`ColumnVar`](@ref) has `nv_i` levels in every column
  and `w_i` elements in each (its other axes), `m = Σ nv_i w_i`. Inside a
  column the DOFs are level-major: level `k` holds, in the variables' order,
  every variable with more than `k` levels, each its `w_i` elements in turn,
  so a variable on a face set adds its elements at the top. A column
  without a border uses variable-major order (each variable's levels in
  turn) when it gives a smaller `2kl + ku + 1`, and element-major order
  (each variable's elements in turn, each over its levels) when that gives
  a smaller one still without increasing estimated LU work (ties keep the
  earlier order: level-major, then variable-major).
  Columns with a border keep level-major order to preserve the order of
  the sums in the bordered solve. `kl` and `ku` are the half-bandwidths
  of each column's band in local indices.
- Border: the border variables' elements at the column's horizontal
  position, `nbd = Σ w_i` in the variables' order. The column's matrix is
  `[[A, B], [C, D]]`, `B`, `C` and `D` dense.
- Decoupled DOFs: every leaf DOF no variable holds, the states only frozen
  operators write (D145), whose rows of `J` are zero and of `W` diagonal.
  Only their diagonal and the couplings, the entries `(row, col)` from a
  column's DOF into a decoupled one, are stored, so `W` is solved block
  triangularly.

`dof[col*m + l + 1]` is the 0-based leaf DOF of local index `l` of column
`col`, `dof[ncols*m + col*nbd + j + 1]` that of border entry `j`; `slot[d +
1]` is the 0-based index into `dof` of DOF `d`, or `ncols*(m + nbd) + k` for
the `k`-th (0-based) decoupled DOF; `decoupled` (0-based, ascending) and
`couplings` (0-based `(row, col)`, ascending).
"""
struct ColumnStructure <: Structure
    ncols::Int
    m::Int
    nbd::Int
    kl::Int
    ku::Int
    dof::Vector{Int}
    slot::Vector{Int}
    decoupled::Vector{Int}
    couplings::Vector{Tuple{Int, Int}}
end

Base.:(==)(a::ColumnStructure, b::ColumnStructure) =
    (a.ncols, a.m, a.nbd, a.kl, a.ku) == (b.ncols, b.m, b.nbd, b.kl, b.ku) && a.dof == b.dof && a.slot == b.slot &&
    a.decoupled == b.decoupled && a.couplings == b.couplings

"""
Where the 0-based leaf DOF `d` is in `s`: `(:band, col, l)`, `(:border, col,
j)` or `(:decoupled, k, 0)`, all 0-based.
"""
@inline function column_place(s::ColumnStructure, d::Integer)
    x = s.slot[d + 1]
    nb = s.ncols * s.m
    x < nb && return (:band, divrem(x, s.m)...)
    x < nb + s.ncols * s.nbd && return (:border, divrem(x - nb, s.nbd)...)
    return (:decoupled, x - nb - s.ncols * s.nbd, 0)
end

"""
    column_layout(n, ncols, vars, entries) -> ColumnStructure or String

The column storage of a leaf of `n` DOFs whose columns hold `vars` (in the
leaf's order: column and border variables), `ncols` columns each; every
other DOF is decoupled. `entries` are the 0-based `(row, col)` leaf indices
the leaf's Jacobian may add: those inside the bands set `kl` and `ku`, those
from a column's row into a decoupled DOF are the couplings. Why it has none,
as a string, when an entry couples two columns or lies in a decoupled row
off its diagonal.
"""
function column_layout(n, ncols, vars, entries)
    vars = [v for v in vars if prod((d[1] for d in v.dims); init = 1) > 0]
    for v in vars
        h = _column_product(v, :horizontal)
        h == ncols || return "the variable at DOF $(v.start) has $h horizontal positions, not the columns' $ncols"
    end
    column = [(v, column_nv(v)) for v in vars if column_nv(v) !== nothing]
    border = [v for v in vars if column_nv(v) === nothing]
    m = sum((nv * column_width(v) for (v, nv) in column); init = 0)
    nbd = sum((column_width(v) for v in border); init = 0)
    nmax = maximum((nv for (_, nv) in column); init = 0)
    s = _column_tables(n, ncols, m, nbd, nmax, column, border, :level)
    s isa String && return s
    variable = length(column) > 1
    element = any(column_width(v) > 1 for (v, _) in column)
    try_others = nbd == 0 && (variable || element)
    band_entries = Tuple{Int, Int}[]
    w = _column_widths(s, entries, try_others ? band_entries : nothing)
    w isa String && return w
    kl, ku, couplings = w
    best = ColumnStructure(ncols, m, nbd, kl, ku, s.dof, s.slot, s.decoupled, couplings)
    # Keep the order of the sums in a bordered solve. A diagonal band
    # is already as narrow as possible.
    # The element order differs from the variable order only when a
    # variable has other axes; ties keep the earlier order.
    if try_others && (kl != 0 || ku != 0)
        for (order, useful) in ((:variable, variable), (:element, element))
            useful || continue
            v = _column_tables(n, ncols, m, nbd, nmax, column, border, order)
            # Only distances within a band can change after validation.
            vkl = vku = 0
            for (r, c) in band_entries
                a, b = v.slot[r + 1], v.slot[c + 1]
                vkl, vku = max(vkl, a - b), max(vku, b - a)
            end
            # Updates per interior pivot. Keep the D230 variable-major rule.
            if 2 * vkl + vku < 2 * best.kl + best.ku &&
                    (order !== :element || widemul(vkl, vkl + vku) <= widemul(best.kl, best.kl + best.ku))
                best = ColumnStructure(ncols, m, nbd, vkl, vku, v.dof, v.slot, v.decoupled, couplings)
            end
        end
    end
    return best
end

"""
The tables of a column layout in the level-major order (`order` `:level`),
the variable-major one (`:variable`) or the element-major one (`:element`:
each variable's elements in turn, each over its levels), with no bandwidths
or couplings yet; a string when the variables overlap or leave the leaf's
state.
"""
function _column_tables(n, ncols, m, nbd, nmax, column, border, order)
    nb = ncols * m
    ncol = ncols * (m + nbd)
    dof = zeros(Int, ncol)
    slot = fill(-1, n)
    for col in 0:(ncols - 1)
        l = 0
        places = if order === :variable
            ((k, v, e) for (v, nv) in column for k in 0:(nv - 1) for e in 0:(column_width(v) - 1))
        elseif order === :element
            ((k, v, e) for (v, nv) in column for e in 0:(column_width(v) - 1) for k in 0:(nv - 1))
        else
            ((k, v, e) for k in 0:(nmax - 1) for (v, nv) in column if k < nv for e in 0:(column_width(v) - 1))
        end
        for (k, v, e) in places
            d = column_var_dof(v, col, k, e)
            (d < n && slot[d + 1] < 0) || return "the column variables overlap or leave the leaf's state at DOF $d"
            dof[col * m + l + 1] = d
            slot[d + 1] = col * m + l
            l += 1
        end
        j = 0
        for v in border, e in 0:(column_width(v) - 1)
            d = column_var_dof(v, col, 0, e)
            (d < n && slot[d + 1] < 0) || return "the column variables overlap or leave the leaf's state at DOF $d"
            dof[nb + col * nbd + j + 1] = d
            slot[d + 1] = nb + col * nbd + j
            j += 1
        end
    end
    decoupled = Int[]
    for d in 0:(n - 1)
        if slot[d + 1] < 0
            slot[d + 1] = ncol + length(decoupled)
            push!(decoupled, d)
        end
    end
    return ColumnStructure(ncols, m, nbd, 0, 0, dof, slot, decoupled, Tuple{Int, Int}[])
end

"""`(kl, ku, couplings)` of `entries` in the order of `s`, or why `s` cannot hold them.
Save off-diagonal band entries in `band_entries` when supplied."""
function _column_widths(s::ColumnStructure, entries, band_entries = nothing)
    kl = ku = 0
    couplings = Tuple{Int, Int}[]
    for entry in entries
        r, c = convert(Tuple{Int, Int}, entry)
        (pr, ci, a), (pc, cj, b) = column_place(s, r), column_place(s, c)
        if pr === :decoupled
            r == c || return "entry ($r, $c) is in the row of a DOF only frozen operators write"
        elseif pc === :decoupled
            push!(couplings, (r, c))
        else
            ci == cj || return "entry ($r, $c) couples columns $ci and $cj"
            if pr === :band && pc === :band
                kl, ku = max(kl, a - b), max(ku, b - a)
                band_entries !== nothing && r != c && push!(band_entries, (r, c))
            end
        end
    end
    return (kl, ku, unique!(sort!(couplings)))
end

"""
    ColumnStructure(ncols, n, nv, stride, kl, ku)

`n` variables of one shape (vertical extent `nv`, `stride` before it), `ncols`
columns, no decoupled DOFs: DOF `i*ncols*nv + c` is variable `i` at cell `c`,
local index `level*n + i` (D131).
"""
function ColumnStructure(ncols::Integer, n::Integer, nv::Integer, stride::Integer, kl::Integer, ku::Integer)
    s = column_layout(ncols * n * nv, ncols, [ColumnVar(i * ncols * nv, nv, stride, ncols) for i in 0:(n - 1)], ())
    return ColumnStructure(s.ncols, s.m, s.nbd, kl, ku, s.dof, s.slot, s.decoupled, s.couplings)
end

"""`(column, local)` (both 0-based) of the 0-based leaf DOF `d` in its column's band, `nothing` when it is in a border or decoupled."""
@inline function column_local(s::ColumnStructure, d::Integer)
    x = s.slot[d + 1]
    return x < s.ncols * s.m ? divrem(x, s.m) : nothing
end

"""`(column, border entry)` (both 0-based) of the 0-based leaf DOF `d`, `nothing` when it is not in a border."""
@inline function column_border_local(s::ColumnStructure, d::Integer)
    p, c, j = column_place(s, d)
    return p === :border ? (c, j) : nothing
end

"""The 0-based leaf DOF of local index `l` of column `col` (both 0-based)."""
@inline column_dof(s::ColumnStructure, col::Integer, l::Integer) = s.dof[col * s.m + l + 1]

"""The 0-based leaf DOF of border entry `j` of column `col` (both 0-based)."""
@inline column_border_dof(s::ColumnStructure, col::Integer, j::Integer) = s.dof[s.ncols * s.m + col * s.nbd + j + 1]

"""The coarsest structure shared by the items in `ss` after applying `get_structure` (operator-interface.md §2)."""
function leaf_structure(ss, get_structure = identity)
    s1 = get_structure(first(ss))
    shared = s1 isa Union{BlockDiagonalStructure, ColumnStructure, CellBlockStructure}
    for item in Iterators.drop(ss, 1)
        # Read every declaration, even after a mismatch.
        s = get_structure(item)
        shared = shared && s == s1
    end
    return shared ? s1 : DenseStructure()
end

# Declarations every operator makes (§3). Defaults are the conservative ones.
"""`structure(op)`: the operator's [`Structure`](@ref)."""
function structure end
"""`depends_on_t(op)`: whether `f_k` depends on `t` explicitly."""
depends_on_t(::AbstractOperator) = true
"""`linear_in_u(op)`: whether `J_k` is independent of `u`."""
linear_in_u(::AbstractOperator) = false
"""
`writes(op, N)`: the 1-based indices of the DOFs of an `N`-vector state that the
operator writes (its `f_k` can be nonzero there). Default: all of them. A leaf's
error norm and first step sum over the union of its operators' (spec/methods.md §7).
"""
writes(::AbstractOperator, N) = collect(1:N)
"""`opname(op)`: the operator's name, as a run config's schedule names it."""
function opname end

"""
    rhs!(op, out, u, p, t)

`out += f_k(u, p, t)`: the operator's contribution to the right-hand side.

Operator calls are methods of these generic functions on an operator type (operator-interface.md §5). The term-operator calls accumulate into `out`; [`apply!`](@ref) overwrites it.
"""
function rhs! end
"""
    jvp_u!(op, out, u, p, t, v)

`out += J_k(u) v`: the Jacobian-vector product.
"""
function jvp_u! end
"""
    vjp_u!(op, out, u, p, t, w)

`out += J_k(u)ᵀ w`: the vector-Jacobian product with respect to the state.
"""
function vjp_u! end
"""
    state_product!(op, out, u, p, t, w)

[`vjp_u!`](@ref) at a state where the caller formed no Jacobian: an operator
with a cheaper way to the product than through its Jacobian takes it here
(spec/operator-interface.md §8.3).
"""
state_product!(op::AbstractOperator, out, u, p, t, w) = vjp_u!(op, out, u, p, t, w)
"""
    vjp_p!(op, out, u, p, t, w)

`out += f_{k,p}(u)ᵀ w`: the vector-Jacobian product with respect to the parameters.
"""
function vjp_p! end
"""
    jac!(op, out::JacobianStorage, u, p, t)

`J_k(u)` accumulated into the leaf's matrix storage (operator-interface.md §4).
"""
function jac! end
"""
    ft!(op, out, u, p, t)

`out += ∂f_k/∂t`: the explicit time derivative. Zero when [`depends_on_t`](@ref) is false.
"""
function ft! end
"""
    hess_u!(op, out, u, p, t, μ)

`out += ∇_u Σᵢ μᵢᵀ J_k(u) wᵢ`, for `μ` a vector of `(μᵢ, wᵢ)` pairs. Zero when [`linear_in_u`](@ref) is true.
"""
function hess_u! end
"""
    hess_p!(op, out, u, p, t, μ)

`out += ∇_p Σᵢ μᵢᵀ J_k(u) wᵢ`, for `μ` a vector of `(μᵢ, wᵢ)` pairs.
"""
function hess_p! end
"""
    ft_vjp_u!(op, out, u, p, t, ν)

`out += ∇_u (νᵀ ∂f_k/∂t)`.
"""
function ft_vjp_u! end
"""
    ft_vjp_p!(op, out, u, p, t, ν)

`out += ∇_p (νᵀ ∂f_k/∂t)`.
"""
function ft_vjp_p! end
"""
    apply!(op, out, mask, u, p, t, Δ)

Apply the map operator: `out = M(u, p, t, Δ)`, recording in `mask` (one byte per decision) the discrete decisions taken; the adjoint holds them fixed (operator-interface.md §7).
"""
function apply! end
"""`param_writes(op)`: the scalar parameter indices a map operator writes (D146); none by default."""
param_writes(::AbstractMapOperator) = Int[]
"""`apply_params!(op, pout, u, p, t, Δ)`: the new values of `param_writes(op)` into `pout`, evaluated at the pre-map state (D146)."""
apply_params!(::AbstractMapOperator, pout, u, p, t, Δ) = pout

"""
    map_vjp!(op, out_u, out_p, u, p, t, Δ, mask, w)

Accumulate the vector-Jacobian product of a map operator, with the decisions in `mask` held fixed, into `out_u` and `out_p` (operator-interface.md §7).
"""
function map_vjp! end
"""
    map_jvp!(op, out, u, p, t, Δ, mask, v_u, v_p)

The Jacobian-vector product `(∂M/∂u) v_u + (∂M/∂p) v_p` of a map operator, with the decisions in `mask` held fixed, written to `out`, for tangent checks (operator-interface.md §7).
"""
function map_jvp! end

"""
    holds(op) -> Bool

Whether `op` has held inputs (spec/plan.md §5.4.1, D165): observeds held at
the start of each step of the node that advances it ([`hold!`](@ref)).
"""
holds(::AbstractOperator) = false

"""
    hold!(op, u, p, t)

Evaluate `op`'s held inputs at the state `u` and hold them for the calls that
follow; a no-op without held inputs. A leaf calls it at the start of each of
its steps, before its frozen operators.
"""
hold!(::AbstractOperator, u, p, t) = nothing

"""Whether `op`'s right-hand side has switching surfaces that are not located (an operator with held inputs, spec/plan.md §5.4.1): an adaptive leaf that advances it is refused."""
unlocated_switching(::AbstractOperator) = false

"""
    provides(op, call::Symbol) -> Bool

Whether `op` implements `call` (one of `:rhs, :jvp_u, :vjp_u, :vjp_p, :jac,
:ft, :hess_u, :hess_p, :ft_vjp_u, :ft_vjp_p`). A leaf whose method or adjoint
needs a call its operators do not provide is refused when the leaf is built
(operator-interface.md §3).
"""
function provides(op::AbstractOperator, call::Symbol)
    f = getfield(@__MODULE__, Symbol(call, "!"))
    nargs = call in (:rhs, :jac, :ft) ? 4 : 5
    return hasmethod(f, Tuple{typeof(op), ntuple(_ -> Any, nargs)...})
end

"""The first requested parameter a compiled VJP omits, if any."""
missing_parameter_column(::AbstractOperator, wrt_p) = nothing

"""
    rosenbrock_needs_ft(method, op) -> Bool

Whether a leaf advancing `op` with `method` needs `op`'s `ft` (§3): a
Rosenbrock method that forms f_t (some dᵢ ≠ 0) on an operator that depends on
t. [`ft_refused_on_rosenbrock`](@ref) operators need it under any Rosenbrock
method.
"""
rosenbrock_needs_ft(method, op) =
    method isa RosenbrockMethod && depends_on_t(op) && (method.uses_ft || ft_refused_on_rosenbrock(op))

"""
    ft_refused_on_rosenbrock(op) -> Bool

Whether a Rosenbrock leaf on `op` is refused when `op` depends on t and does
not provide `ft`, even under a method whose dᵢ are all zero. False for
operators written by hand; true for the operators a plan supplies
(operator-interface.md §8.3).
"""
ft_refused_on_rosenbrock(op) = false

"""
    forcing_boundary(op, t) -> Bool

Whether `t` is the start of one of `op`'s forcing epochs other than the first
(spec/operator-interface.md §8.4.1, D88): a step that starts there does not
reuse the first-same-as-last stage of the step that ended there. `false` for
an operator that reads no data.
"""
forcing_boundary(op, t) = false

"""
    set_step_start!(t) -> previous

Make `t` the start of the step whose stages are evaluated next, until
`set_step_start!(previous)`: the time that picks the epoch of the one-record
data-fed parameters at a stage on the step's right end
(spec/operator-interface.md §8.4.1, D88). `nothing` clears it.
"""
function set_step_start!(t)
    tls = task_local_storage()
    prev = get(tls, :esi_step_start, nothing)
    t === nothing ? delete!(tls, :esi_step_start) : (tls[:esi_step_start] = _f64(t))
    return prev
end

"""The start of the step being evaluated, or `t` itself outside one."""
function step_start(t)
    # No dynamic call on the task-local value: it would box `t`.
    s = get(task_local_storage(), :esi_step_start, nothing)
    return s === nothing ? _f64(t) : s::Float64
end

"""
    with_step_start(f, t)

`f()` with `t` the start of the step being evaluated ([`set_step_start!`](@ref)),
restored afterwards. Every evaluation that belongs to a step goes through it:
the forward step and the first-step estimate ([`leaf_forward`](@ref)), the
replayed step ([`leaf_step`](@ref)) and the adjoint step
([`leaf_step_adjoint`](@ref)), so a stage at the step's right end takes the
same forcing buffers in all three (spec/operator-interface.md §8.4.1, D88).
"""
function with_step_start(f, t)
    prev = set_step_start!(t)
    try
        return f()
    finally
        set_step_start!(prev)
    end
end

"""
    forcing_epochs(op) -> Vector{Float64}

The starts of the forcing epochs of the data `op` reads, other than the
first (spec/operator-interface.md §8.4.3): the times no step may cross. Empty
for an operator that reads no discrete data.
"""
forcing_epochs(op) = Float64[]

# ---------------------------------------------------------------------------
# Matrix storage (operator-interface.md §4)

"""Storage that `jac!` accumulates into; the leaf's linear solver owns it."""
abstract type JacobianStorage end

"""An `N × N` column-major matrix (toy problems and tests only)."""
struct DenseJacobian{T} <: JacobianStorage
    A::Matrix{T}
end
DenseJacobian{T}(N::Integer) where {T} = DenseJacobian{T}(zeros(T, N, N))

"""
    BlockJacobian(ncells, n)

`ncells` dense `n × n` blocks stored lane-innermost: entry `(i, j)` (0-based) of
cell `c` is at 0-based offset `(i*n + j)*ncells + c`.
"""
struct BlockJacobian{T} <: JacobianStorage
    ncells::Int
    n::Int
    data::Vector{T}
end
BlockJacobian{T}(ncells::Integer, n::Integer) where {T} = BlockJacobian{T}(ncells, n, zeros(T, n * n * ncells))

"""
    addentry!(S, i, j, v)

Accumulate `v` into Jacobian entry `(i, j)`, with `i` and `j` 1-based indices
into the leaf's state vector. For [`BlockJacobian`](@ref) both must lie in the
same cell.
"""
@inline addentry!(S::DenseJacobian, i::Integer, j::Integer, v) = (S.A[i, j] += v; S)
@inline function addentry!(S::BlockJacobian, i::Integer, j::Integer, v)
    si, ci = divrem(i - 1, S.ncells)
    sj, cj = divrem(j - 1, S.ncells)
    ci == cj || throw(ArgumentError("entry ($i, $j) couples cells $ci and $cj of a block-diagonal Jacobian"))
    S.data[(si * S.n + sj) * S.ncells + ci + 1] += v
    return S
end

"""
    BandedJacobian(s::ColumnStructure)

`column` storage (operator-interface.md §4, D131, D153, D191): per column of
`s`, LAPACK band storage of its `m × m` matrix with room for pivoting's fill,
`ld = 2kl + ku + 1` rows by `m` columns, column-major, local entry `(r, c)`
(0-based) of column `col` at 0-based offset `col*ld*m + c*ld + kl + ku + r -
c`; then the diagonal of the decoupled DOFs, in their order; then the
couplings, in theirs; then each column's border blocks `B` (`m × nbd`), `C`
(`nbd × m`) and `D` (`nbd × nbd`), each dense and column-major.
"""
struct BandedJacobian{T} <: JacobianStorage
    s::ColumnStructure
    m::Int
    ld::Int
    data::Vector{T}
end
_nband(s::ColumnStructure) = s.ncols * s.m * (2 * s.kl + s.ku + 1)
_border_base(s::ColumnStructure) = _nband(s) + length(s.decoupled) + length(s.couplings)
_border_block(s::ColumnStructure) = s.nbd * (2 * s.m + s.nbd)
_column_storage_length(s::ColumnStructure) = _border_base(s) + s.ncols * _border_block(s)
function BandedJacobian{T}(s::ColumnStructure) where {T}
    ld = 2 * s.kl + s.ku + 1
    return BandedJacobian{T}(s, s.m, ld, zeros(T, _column_storage_length(s)))
end

"""0-based offset of local entry `(r, c)` of column `col` in [`BandedJacobian`](@ref) storage."""
@inline _band_at(S::BandedJacobian, col, r, c) = col * S.ld * S.m + c * S.ld + S.s.kl + S.s.ku + r - c
"""0-based offsets of `B[r, j]`, `C[i, c]` and `D[i, j]` of column `col` (all 0-based)."""
@inline _b_at(s::ColumnStructure, col, r, j) = _border_base(s) + col * _border_block(s) + j * s.m + r
@inline _c_at(s::ColumnStructure, col, i, c) = _border_base(s) + col * _border_block(s) + s.m * s.nbd + c * s.nbd + i
@inline _d_at(s::ColumnStructure, col, i, j) = _border_base(s) + col * _border_block(s) + 2 * s.m * s.nbd + j * s.nbd + i

"""The 1-based storage index of the entry at 1-based leaf indices `(i, j)`; throws an `ArgumentError` when it has none."""
@inline function _offset(S::BandedJacobian, i::Integer, j::Integer)
    s = S.s
    (pr, ci, r), (pc, cj, c) = column_place(s, i - 1), column_place(s, j - 1)
    if pr === :decoupled
        i == j || throw(ArgumentError("entry ($i, $j) is in the row of a DOF only frozen operators write"))
        return _nband(s) + ci + 1
    end
    if pc === :decoupled
        k = searchsortedfirst(s.couplings, (i - 1, j - 1))
        (k <= length(s.couplings) && s.couplings[k] == (i - 1, j - 1)) ||
            throw(ArgumentError("entry ($i, $j) is not a coupling the leaf's operators declared"))
        return _nband(s) + length(s.decoupled) + k
    end
    ci == cj || throw(ArgumentError("entry ($i, $j) couples columns $ci and $cj of a column Jacobian"))
    if pr === :band && pc === :band
        -s.ku <= r - c <= s.kl ||
            throw(ArgumentError("entry ($i, $j) lies outside its column's band (kl = $(s.kl), ku = $(s.ku))"))
        return _band_at(S, ci, r, c) + 1
    end
    pr === :band && return _b_at(s, ci, r, c) + 1
    pc === :band && return _c_at(s, ci, r, c) + 1
    return _d_at(s, ci, r, c) + 1
end

@inline function addentry!(S::BandedJacobian, i::Integer, j::Integer, v)
    S.data[_offset(S, i, j)] += v
    return S
end

"""
    CellBlockJacobian(s::CellBlockStructure)

`cell_block` storage (operator-interface.md §4, D179): one dense matrix per
cell block of `s`, its rows and columns the block's DOFs in order, laid out
in `data` as [`CellBlockStructure`](@ref) says.
"""
struct CellBlockJacobian{T} <: JacobianStorage
    s::CellBlockStructure
    data::Vector{T}
end
CellBlockJacobian{T}(s::CellBlockStructure) where {T} = CellBlockJacobian{T}(s, zeros(T, storage_length(s)))

@inline function addentry!(S::CellBlockJacobian, i::Integer, j::Integer, v)
    (ki, a), (kj, b) = S.s.of[i], S.s.of[j]
    ki == kj || throw(ArgumentError("entry ($i, $j) couples cell blocks $ki and $kj of a cell block Jacobian"))
    k = S.s.offset[ki] + (b - 1) * length(S.s.blocks[ki]) + a
    S.data[k] += v
    return S
end

"""Dense `N × N` copy of a Jacobian storage, for tests."""
todense(S::DenseJacobian) = copy(S.A)
function todense(S::BlockJacobian{T}) where {T}
    N = S.ncells * S.n
    A = zeros(T, N, N)
    for c in 0:(S.ncells - 1), i in 0:(S.n - 1), j in 0:(S.n - 1)
        A[i * S.ncells + c + 1, j * S.ncells + c + 1] = S.data[(i * S.n + j) * S.ncells + c + 1]
    end
    return A
end
function todense(S::CellBlockJacobian{T}) where {T}
    N = length(S.s.of)
    A = zeros(T, N, N)
    for (k, b) in enumerate(S.s.blocks)
        n = length(b)
        A[b, b] .= reshape(view(S.data, S.s.offset[k] .+ (1:(n * n))), n, n)
    end
    return A
end
function todense(S::BandedJacobian{T}) where {T}
    s = S.s
    N = length(s.slot)
    A = zeros(T, N, N)
    for col in 0:(s.ncols - 1), c in 0:(S.m - 1), r in max(0, c - s.ku):min(S.m - 1, c + s.kl)
        A[column_dof(s, col, r) + 1, column_dof(s, col, c) + 1] = S.data[_band_at(S, col, r, c) + 1]
    end
    nb = _nband(s)
    for (k, d) in enumerate(s.decoupled)
        A[d + 1, d + 1] = S.data[nb + k]
    end
    for (k, (r, c)) in enumerate(s.couplings)
        A[r + 1, c + 1] = S.data[nb + length(s.decoupled) + k]
    end
    for col in 0:(s.ncols - 1), i in 0:(s.nbd - 1)
        bi = column_border_dof(s, col, i) + 1
        for l in 0:(s.m - 1)
            dl = column_dof(s, col, l) + 1
            A[dl, bi] = S.data[_b_at(s, col, l, i) + 1]
            A[bi, dl] = S.data[_c_at(s, col, i, l) + 1]
        end
        for j in 0:(s.nbd - 1)
            A[bi, column_border_dof(s, col, j) + 1] = S.data[_d_at(s, col, i, j) + 1]
        end
    end
    return A
end

"""The matrix storage a leaf of this structure owns (operator-interface.md §4)."""
jacobian_storage(::DenseStructure, ::Type{T}, N) where {T} = DenseJacobian{T}(N)
# A column leaf's storage is `column` only under `banded` (linsolve.jl); for
# any other caller it is dense.
jacobian_storage(::ColumnStructure, ::Type{T}, N) where {T} = DenseJacobian{T}(N)
# Likewise a cell block leaf's storage is `cell_block` only under `block_lu`.
jacobian_storage(::CellBlockStructure, ::Type{T}, N) where {T} = DenseJacobian{T}(N)
jacobian_storage(s::BlockDiagonalStructure, ::Type{T}, N) where {T} = BlockJacobian{T}(s.ncells, s.n)

# ---------------------------------------------------------------------------
# A leaf's sum of operators. The leaf zeroes an output once and calls each
# operator in its declared order (operator-interface.md §3), which makes the sum
# bitwise reproducible (D10).

"""
    OperatorSum(ops)

The sum `f = Σ_k f_k` of a leaf's operators, in declared order.

`forms_p` records, once, whether the sum forms each parameter cotangent
(`vjp_p`, `hess_p`, `ft_vjp_p`): whether every operator that the call reaches
provides it. A sum that does not form one writes NaN to its output instead
(see the parameter calls below).
"""
struct OperatorSum
    # Untyped elements: as a tuple, the sum's type named every operator's,
    # and each combination of operators compiled every method's step again.
    # A call dispatches at run time once per operator and evaluation.
    ops::Vector{Any}
    forms_p::NamedTuple{(:vjp_p, :hess_p, :ft_vjp_p), NTuple{3, Bool}}
    function OperatorSum(ops::Union{Tuple, AbstractVector})
        forms_p = (
            vjp_p = all(op -> provides(op, :vjp_p), ops),
            hess_p = all(op -> provides(op, :hess_p), ops),
            ft_vjp_p = all(op -> !depends_on_t(op) || provides(op, :ft_vjp_p), ops),
        )
        return OperatorSum(ops, forms_p)
    end
    # The same operators bound afresh (`with_background`) form the same cotangents.
    function OperatorSum(ops::Union{Tuple, AbstractVector}, forms_p::NamedTuple)
        return OperatorSum(copyto!(Vector{Any}(undef, length(ops)), ops), forms_p, Val(:owned))
    end
    function OperatorSum(ops::Vector{Any}, forms_p::NamedTuple, ::Val{:owned})
        return new(ops, forms_p)
    end
end

forcing_boundary(s::OperatorSum, t) = any(op -> forcing_boundary(op, t), s.ops)
forcing_epochs(s::OperatorSum) = sort!(unique!(reduce(vcat, (forcing_epochs(op) for op in s.ops); init = Float64[])))

structure(s::OperatorSum) = leaf_structure(s.ops, structure)
writes(s::OperatorSum, N) = sort!(unique!(reduce(vcat, (writes(op, N) for op in s.ops); init = Int[])))
depends_on_t(s::OperatorSum) = any(depends_on_t, s.ops)
linear_in_u(s::OperatorSum) = all(linear_in_u, s.ops)

for call in (:rhs!, :jac!)
    @eval function $call(s::OperatorSum, out, u, p, t)
        for op in s.ops
            $call(op, out, u, p, t)
        end
        return out
    end
end
for call in (:jvp_u!, :vjp_u!, :state_product!)
    @eval function $call(s::OperatorSum, out, u, p, t, x)
        for op in s.ops
            $call(op, out, u, p, t, x)
        end
        return out
    end
end
# f_t and its cotangents are zero for an operator that does not depend on t,
# which need not provide ft, ft_vjp_u or ft_vjp_p (operator-interface.md §3).
function ft!(s::OperatorSum, out, u, p, t)
    for op in s.ops
        depends_on_t(op) && ft!(op, out, u, p, t)
    end
    return out
end
function ft_vjp_u!(s::OperatorSum, out, u, p, t, x)
    for op in s.ops
        depends_on_t(op) && ft_vjp_u!(op, out, u, p, t, x)
    end
    return out
end
# hess_u is zero for an operator linear in u, which need not provide it (§3).
function hess_u!(s::OperatorSum, out, u, p, t, x)
    for op in s.ops
        linear_in_u(op) || hess_u!(op, out, u, p, t, x)
    end
    return out
end
# The parameter cotangents. The method adjoints form them whatever the run's
# wrt, and an adjoint with respect to p is refused when the run is built
# unless every operator provides the calls it needs (§3). A sum whose
# operators do not all provide a call (planned operators at M2, §8.3) is
# therefore in an adjoint with respect to u0 only. It writes NaN rather than
# leaving out the operators that do not provide the call, so that a parameter
# cotangent it cannot form is never mistaken for one it formed.
#
# Each call also adds the operators' forcing cotangents into the run's record
# accumulators when the run takes a forcing gradient (spec/adjoint.md §6.3,
# D286), whatever the sum forms for p.
for (call, name, kind) in ((:vjp_p!, :vjp_p, :vjp), (:hess_p!, :hess_p, :hess))
    @eval function $call(s::OperatorSum, out, u, p, t, x)
        for op in s.ops
            forcing_active(op) && forcing_cotangent!(op, $(QuoteNode(kind)), u, p, t, x)
        end
        s.forms_p.$name || return fill!(out, NaN)
        for op in s.ops
            $call(op, out, u, p, t, x)
        end
        return out
    end
end
function ft_vjp_p!(s::OperatorSum, out, u, p, t, x)
    for op in s.ops
        depends_on_t(op) && forcing_active(op) && forcing_cotangent!(op, :ft, u, p, t, x)
    end
    s.forms_p.ft_vjp_p || return fill!(out, NaN)
    for op in s.ops
        depends_on_t(op) && ft_vjp_p!(op, out, u, p, t, x)
    end
    return out
end

"""
    forcing_active(op) -> Bool

Whether a reverse pass takes a forcing gradient through operator `op` now
(spec/adjoint.md §6.3, D286): then [`forcing_cotangent!`](@ref) adds its
forcing cotangents. A hand-written operator reads no data.
"""
forcing_active(op) = false

"""
    forcing_cotangent!(op, kind, u, p, t, x)

Adds the forcing cotangent of operator `op`'s call `kind` (`:vjp` with the
cotangent `x`, `:hess` with the stage pairs `x`, `:ft` with the time
cotangent `x`) at the state `u` into the run's record accumulators
(spec/adjoint.md §6.3, D286).
"""
forcing_cotangent!(op, kind, u, p, t, x) = nothing

"""`f!(out, s, u, p, t)`: overwrite `out` with the leaf's right-hand side."""
function eval_rhs!(out, s::OperatorSum, u, p, t)
    fill!(out, zero(eltype(out)))
    return rhs!(s, out, u, p, t)
end
