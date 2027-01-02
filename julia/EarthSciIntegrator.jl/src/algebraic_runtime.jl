# The runtime of algebraic equations: `solve` nodes and the consistent
# initialization of index-1 DAEs (spec/methods.md §14, §15; spec/run-config.md
# §4.3, §4.10; D95, D120–D122).

"""
    AlgebraicInfo

What the runtime knows of an algebraic operator beyond its documents: its
unknowns' DOFs (canonical order) and, per DOF, its lower and upper bound
sources (spec/plan.md §5.9.7): `(:const, v)`, `(:param, i)` (index into the
parameter vector) or `(:stored, a, j)` (element `j` of a [`StoredArray`](@ref),
read at each solve; no gradient target, as a constant), `nothing` for an
unbounded side; its frozen documents
(`FrozenDocs`), when the plan has them; and its blocks, when the plan gives
its structure a `block` (spec/plan.md §5.4): per cell, the positions among
the unknowns of the block's elements in the block's order.
"""
struct AlgebraicInfo
    dofs::Vector{Int}
    names::Vector{String}            # the unknown variable of each DOF
    lower::Vector{Any}
    upper::Vector{Any}
    frozen::Any                      # FrozenDocs or nothing
    blocks::Union{Nothing, Vector{Vector{Int}}}
    doc::Any                         # the residual document's JSON (an array parameter's default), or nothing
    extents::Dict{String, Vector{Int}}   # each unknown variable's extents
    vjp::Vector{Any}                 # the parameter products of the residual documents (spec/plan.md §6.6), ParamProduct
    fvjp::Vector{Any}                # the parameter products of the frozen residual document
    # A solve restricted to a group of a subcycle (D196): each DOF's element
    # within its variable, 0-based column-major; `nothing` when the DOFs are
    # every element of each unknown in order.
    elems::Union{Nothing, Vector{Int}}
    # The group's model DOFs (D196), whose elements a relax method's
    # `last_pass` targets are written at (D221); `nothing` outside a group.
    keep::Union{Nothing, Set{Int}}
    # The array parameters held apart from the parameter vector (D218),
    # which a scale may name; `nothing` when the plan holds none.
    arrays::Union{Nothing, ArrayStore}
    # The residual document has a cell program over the block axes.
    independent::Bool
    # What the solves compute once from the fields above (`InfoMemo`).
    memo::Any
    # The evaluation at the cells of the blocks (`BlockCells`), or `nothing`.
    block_cells::Any
end
AlgebraicInfo(dofs, names, lower, upper, frozen, blocks, doc, extents, vjp, fvjp, elems, keep, independent::Bool, arrays = nothing, block_cells = nothing) =
    AlgebraicInfo(dofs, names, lower, upper, frozen, blocks, doc, extents, vjp, fvjp, elems, keep, arrays, independent, InfoMemo(), block_cells)
AlgebraicInfo(dofs, names, lower, upper) = AlgebraicInfo(dofs, names, lower, upper, nothing, nothing)
AlgebraicInfo(dofs, names, lower, upper, frozen) = AlgebraicInfo(dofs, names, lower, upper, frozen, nothing)
AlgebraicInfo(dofs, names, lower, upper, frozen, blocks) =
    AlgebraicInfo(dofs, names, lower, upper, frozen, blocks, nothing, Dict{String, Vector{Int}}())
AlgebraicInfo(dofs, names, lower, upper, frozen, blocks, doc, extents) =
    AlgebraicInfo(dofs, names, lower, upper, frozen, blocks, doc, extents, Any[], Any[])
AlgebraicInfo(dofs, names, lower, upper, frozen, blocks, doc, extents, vjp, fvjp) =
    AlgebraicInfo(dofs, names, lower, upper, frozen, blocks, doc, extents, vjp, fvjp, nothing)
AlgebraicInfo(dofs, names, lower, upper, frozen, blocks, doc, extents, vjp, fvjp, elems) =
    AlgebraicInfo(dofs, names, lower, upper, frozen, blocks, doc, extents, vjp, fvjp, elems, nothing)
AlgebraicInfo(dofs, names, lower, upper, frozen, blocks, doc, extents, vjp, fvjp, elems, keep) =
    AlgebraicInfo(dofs, names, lower, upper, frozen, blocks, doc, extents, vjp, fvjp, elems, keep, false)

const RelaxSlotTable = Vector{Union{Nothing, Tuple{Int, Int}}}

"""
What the solves of an algebraic operator compute once from its
[`AlgebraicInfo`](@ref) rather than at every attempt: each DOF's element, each
unknown's number of elements, and a `relax` method's tables of observed slots
by frozen documents and part (`_relax_slots`). Filled on first use, under
`lock`.
"""
mutable struct InfoMemo
    offsets::Union{Nothing, Vector{Int}}
    counts::Union{Nothing, Dict{String, Int}}
    # By the frozen documents' observed names and DOFs (identity of the
    # vectors) and part (by value: a recovery's method may build its parts
    # again).
    relax::IdDict{Any, Dict{Any, RelaxSlotTable}}
    # By a method's scale: the elements of the frozen observeds that the
    # bounds and that scale read (`box_reads`).
    box::IdDict{Any, Any}
    const lock::ReentrantLock
end
InfoMemo() = InfoMemo(nothing, nothing, IdDict{Any, Dict{Any, RelaxSlotTable}}(), IdDict{Any, Any}(), ReentrantLock())

"""Each DOF's element within its unknown variable, 0-based column-major."""
function element_offsets(info::AlgebraicInfo)
    info.elems === nothing || return info.elems
    m = info.memo::InfoMemo
    return lock(m.lock) do
        m.offsets === nothing || return m.offsets
        first = Dict{String, Int}()
        out = Int[]
        for (i, z) in enumerate(info.names)
            haskey(first, z) || (first[z] = i)
            push!(out, i - first[z])
        end
        m.offsets = out
    end
end

"""The number of elements of unknown variable `z` (all of them, also when `info` holds a group's, D196)."""
function element_count(info::AlgebraicInfo, z)
    info.elems === nothing || return prod(info.extents[z]; init = 1)
    m = info.memo::InfoMemo
    counts = lock(m.lock) do
        m.counts === nothing || return m.counts
        c = Dict{String, Int}()
        for x in info.names
            c[x] = get(c, x, 0) + 1
        end
        m.counts = c
    end
    return get(counts, z, 0)
end

"""
    FrozenDocs

An algebraic operator's frozen documents (spec/plan.md §6.5): the frozen
residual document `resid` and, for a `picard` node, the frozen Jacobian
document `jac` (else `nothing`), both bound to their own layout of `nf`
DOFs, the model's states and the frozen states `FrozenEval.frozen_m`. `tolf`
maps each model DOF to its DOF there, `fdofs[m]` lists the DOFs of
`FrozenEval.frozen_m`, and `points` the frozen Jacobian's band points whose
row and column are unknowns, as `(slot, row, col)`: the slot of the band
field in `jac`'s output, and the positions of the row and column among the
operator's unknowns. `gives_residual` means the evaluator includes the
residual in the unknowns' slots (`frozen_gives_residual` in the plan, D245).
`observeds` evaluates the frozen outputs alone.
"""
struct FrozenDocs
    names::Vector{String}            # the frozen observeds O_m, in order (the plan entry's `frozen`)
    resid::Any
    jac::Any
    nf::Int
    tolf::Vector{Int}
    fdofs::Vector{Vector{Int}}
    points::Vector{NTuple{3, Int}}
    gives_residual::Bool
    observeds::Any
end
FrozenDocs(names, resid, jac, nf, tolf, fdofs, points) =
    FrozenDocs(names, resid, jac, nf, tolf, fdofs, points, false, resid)

"""The frozen layout's state at the model state `x`, its frozen states zero."""
function frozen_state_vector(F::FrozenDocs, x)
    uf = zeros(F.nf)
    uf[F.tolf] = x
    return uf
end

"""The values of the frozen observeds `O_m` at the model state `x` (spec/plan.md §6.5), each column-major, or only those at the frozen DOFs `dofs`."""
function frozen_values(F::FrozenDocs, x, p, t, fs = nothing; at_cells = true, cell_program = nothing, dofs = F.fdofs)
    return evaluate_frozen(du -> _frozen_slots(du, F.observeds.perm, dofs), F, x, p, t, fs; at_cells, cell_program)
end

"""
    evaluate_frozen(f, F, x, p, t, fs = nothing; at_cells = true, document = F.observeds)

`f(du)` with `du` the output of `document` at the
frozen layout's state at the model state `x` ([`frozen_state_vector`](@ref)):
the model's states from `x`, the frozen states zero. With Float64 states and
parameters the document's buffer is filled from `x` through `F.tolf` and no
frozen-layout state is built ([`evaluate`](@ref)'s `model_to_layout`), so an
evaluation at a group's cells moves only those cells' elements.
"""
function evaluate_frozen(f, F::FrozenDocs, x, p, t, fs = nothing; at_cells = true, cell_program = nothing, document = F.observeds)
    if eltype(x) === Float64 && eltype(p) === Float64
        length(x) == length(F.tolf) ||
            throw(DimensionMismatch("the model state has $(length(x)) values for $(length(F.tolf)) model DOFs"))
        return evaluate(f, document, x, p, t, fs; model_to_layout = F.tolf, at_cells, cell_program)
    end
    return evaluate(f, document, frozen_state_vector(F, x), p, t, fs; at_cells)
end

# Each frozen observed's values from the frozen document's output `du`: a
# function barrier, as the document is untyped and its `perm` would otherwise be
# looked up once per element.
_frozen_slots(du, perm::Vector{Int}, fdofs) = [Float64[du[perm[k]] for k in ds] for ds in fdofs]

"""
    frozen_values_with_residual(F, x, p, t, dofs) -> (vals, g)

[`frozen_values`](@ref) at the model state `x` and, from the same evaluation
of the frozen residual document when it gives the residual (D245), `G` at
the model DOFs `dofs`, each row as the residual operator accumulates it;
`g` is `nothing` when the document does not give it.
"""
function frozen_values_with_residual(F::FrozenDocs, x, p, t, dofs; fdofs = F.fdofs)
    F.gives_residual || return frozen_values(F, x, p, t; dofs = fdofs), nothing
    return evaluate_frozen(du -> _frozen_and_residual(du, F.resid.perm, fdofs, F.tolf, dofs), F, x, p, t; document = F.resid)
end

# As `_frozen_slots`, with `G` at the model DOFs `dofs` from the unknowns' slots.
_frozen_and_residual(du, perm::Vector{Int}, fdofs, tolf::Vector{Int}, dofs) =
    (_frozen_slots(du, perm, fdofs), Float64[0.0 + du[perm[tolf[d]]] for d in dofs])

"""A step limit that samples data at the start of the step it sizes."""
struct PlannedLimit
    values::FrozenDocs
    forcing::ForcingRuntime
    cache::EpochSetRef
end

function frozen_values(l::PlannedLimit, u, p, t; kw...)
    fs = forcing_set_for(l.forcing, l.values.resid.prog, t, l.cache)
    return frozen_values(l.values, u, p, t, fs; kw...)
end
forcing_epochs(l::PlannedLimit) = discrete_epochs(l.forcing)

"""
The Jacobian over the unknowns with the frozen observeds held at their values
at `x` (spec/methods.md §15.5), or at `vals` when given (D139), dense.
"""
function frozen_jacobian(F::FrozenDocs, x, nz, p, t; vals = nothing)
    uf = frozen_state_vector(F, x)
    for (ds, v) in zip(F.fdofs, vals === nothing ? frozen_values(F, x, p, t) : vals)
        uf[ds] = v
    end
    A = Dict{Tuple{Int, Int}, Float64}()
    evaluate(F.jac, uf, p, t) do du
        for (s, r, c) in F.points
            A[(r, c)] = get(A, (r, c), 0.0) + du[s]
        end
    end
    return A
end

"""
The values of the frozen observeds of `info` at the model state `x` (D125), by
name: what a referenced bound or scale reads, once per invocation.
"""
function observed_values(info::AlgebraicInfo, x, p, t)
    F = info.frozen
    F === nothing && return Dict{String, Vector{Float64}}()
    return Dict(zip(F.names, frozen_values(F, x, p, t)))
end

"""
The bounds of `info` at the parameter vector `p` and the frozen observeds'
values `obs`: `(l, u)` with `-Inf`/`Inf` for an unbounded side.
"""
function bound_values(info::AlgebraicInfo, p, obs = Dict{String, Vector{Float64}}())
    return Float64[_bound_value(b, p, obs, -Inf) for b in info.lower], Float64[_bound_value(b, p, obs, Inf) for b in info.upper]
end

# One bound from its source; the sources of a vector differ in type, so each
# kind is narrowed before it is read.
function _bound_value(b, p, obs, inf::Float64)::Float64
    b === nothing && return inf
    if b isa Tuple{Symbol, Float64}
        return b[2]
    elseif b isa Tuple{Symbol, Int}
        return b[1] === :param ? p[b[2]] : b[2]
    elseif b isa Tuple{Symbol, StoredArray, Int}
        return b[2].values[b[3]]
    end
    name, e = b[2]::String, b[3]::Int
    v = obs[name]
    return length(v) == 1 ? v[1] : v[e]
end

"""
A frozen observed at the elements `at` (ascending) alone, `values` there,
read by element as the whole one of `n` elements is.
"""
struct ObservedElements <: AbstractVector{Float64}
    n::Int
    at::Vector{Int}
    values::Vector{Float64}
end
Base.size(o::ObservedElements) = (o.n,)
Base.copy(o::ObservedElements) = ObservedElements(o.n, o.at, copy(o.values))
function _taken_position(o::ObservedElements, e::Int)
    k = searchsortedfirst(o.at, e)
    k <= length(o.at) && o.at[k] == e || error("element $e of a frozen observed was not taken for the solve")
    return k
end
Base.getindex(o::ObservedElements, e::Int) = o.values[_taken_position(o, e)]
Base.setindex!(o::ObservedElements, v, e::Int) = (o.values[_taken_position(o, e)] = v)

"""
The elements of each frozen observed that a group's solves take (`at`,
ascending), with their frozen DOFs and the observed's number of elements.
"""
struct TakenElements
    at::Vector{Vector{Int}}
    dofs::Vector{Vector{Int}}
    sizes::Vector{Int}
end
TakenElements(F::FrozenDocs, at) = TakenElements(at, Vector{Int}[ds[e] for (ds, e) in zip(F.fdofs, at)], length.(F.fdofs))
taken_observeds(k::TakenElements, vals) = ObservedElements[ObservedElements(n, e, v) for (n, e, v) in zip(k.sizes, k.at, vals)]

"""
Per frozen observed of `info`, the elements its bounds and the scale of `m`
read ([`TakenElements`](@ref)), found once per group and scale: all that a
`newton` or `ptc` solve without `rel_change` reads of its frozen observeds, so
a group's solve takes these and not the observeds over the domain.
"""
function box_reads(info::AlgebraicInfo, m)
    F, memo = info.frozen::FrozenDocs, info.memo::InfoMemo
    eo = element_offsets(info)
    return lock(memo.lock) do
        get!(memo.box, m.scale) do
            out = [Int[] for _ in F.names]
            function read!(o, e)
                k = findfirst(==(o), F.names)
                k === nothing || push!(out[k], length(F.fdofs[k]) == 1 ? 1 : e)
                return nothing
            end
            for b in Iterators.flatten((info.lower, info.upper))
                b === nothing || b[1] in (:const, :param, :stored) || read!(b[2], b[3])
            end
            for (i, z) in enumerate(info.names)
                v = get(m.scale, z, nothing)
                v === nothing || v isa Real || read!(String(v), eo[i] + 1)
            end
            foreach(e -> unique!(sort!(e)), out)
            TakenElements(F, out)
        end
    end
end

"""
The scale of each unknown DOF of `info` under method `m` (spec/methods.md
§15.1, D125): 1 where `scale` names no unknown, else a number, a parameter,
an array parameter, or a frozen observed (scalar or one per
element). A scale that is not positive and finite fails the invocation.
"""
function scale_values(info::AlgebraicInfo, m, p, pnames, obs, id)
    d = ones(length(info.dofs))
    isempty(m.scale) && return d
    eo = element_offsets(info)
    for (z, v) in m.scale
        pos = findall(==(z), info.names)
        isempty(pos) && continue
        n = element_count(info, z)
        vals = if v isa Real
            Float64(v)
        else
            name = String(v)
            k = findfirst(==(name), pnames)
            if k !== nothing
                Float64(p[k])
            elseif haskey(obs, name)
                o = obs[name]
                length(o) == 1 ? o[1] : o
            else
                r = increment_range(pnames, name, n)
                a = info.arrays === nothing ? nothing : get(info.arrays, name, nothing)
                r !== nothing ? view(p, r) : a !== nothing ? a.values : array_default(info.doc, name, info.extents[z], id)
            end
        end
        # One number for every element.
        if vals isa Float64
            d[pos] .= vals
            continue
        end
        length(vals) == n || throw(ConfigError("solve node $id: the scale $v of $z has $(length(vals)) elements, $z $n"))
        for i in pos
            d[i] = vals[eo[i] + 1]
        end
    end
    bad = findfirst(x -> !(isfinite(x) && x > 0), d)
    bad === nothing || throw(
        RunFailure("SolveFailure", "solve node $id: the scale of $(info.names[bad]) element $(eo[bad] + 1) is $(d[bad]), not positive and finite (spec/methods.md §15.1)")
    )
    return d
end

"""
    algebraic_info(entry, L, pnames, docjson) -> AlgebraicInfo

From an algebraic operator's plan entry (`writes`, `bounds`), the layout, the
parameter names and its residual document as JSON (whose declarations give
an array parameter's elements, outermost index first).
"""
function algebraic_info(name, entry, L::DofLayout, pnames::Vector{String}, docjson)
    zs = String.(entry["writes"])
    dofs = Int[]
    names = String[]
    for z in zs, i in 1:prod(L.extents[z]; init = 1)
        push!(dofs, L.offset[z] + i)
        push!(names, z)
    end
    lower = Any[nothing for _ in dofs]
    upper = Any[nothing for _ in dofs]
    bounds = get(entry, "bounds", Dict{String, Any}())
    k = 0
    for z in zs
        n = prod(L.extents[z]; init = 1)
        b = get(bounds, z, Dict{String, Any}())
        for (key, dest) in (("lb", lower), ("ub", upper))
            haskey(b, key) || continue
            v = b[key]
            frozen = String.(get(entry, "frozen", Any[]))
            src = if v isa Real
                fill((:const, Float64(v)), n)
            else
                pn = String(v)
                i = findfirst(==(pn), pnames)
                # An observed bound reads the frozen residual
                # document once per invocation (D125).
                if i !== nothing
                    fill((:param, i), n)
                elseif pn in frozen
                    [(:obs, pn, e) for e in 1:n]
                else
                    r = increment_range(pnames, pn, n)
                    store = current_store()
                    a = store === nothing ? nothing : get(store, pn, nothing)
                    r !== nothing ? [(:param, j) for j in r] :
                        a !== nothing ? [(:stored, a, j) for j in 1:n] :
                        [(:const, x) for x in array_default(docjson, pn, L.extents[z], name)]
                end
            end
            dest[(k + 1):(k + n)] = src
        end
        k += n
    end
    return AlgebraicInfo(dofs, names, lower, upper)
end

"""The `default` of the parameter `name` declared in a derived document's JSON, at each element of extents `ext`, column-major."""
function array_default(doc, name::AbstractString, ext, opname)
    segs = split(name, '.')
    node = get(doc["models"], segs[1], nothing)
    for s in segs[2:(end - 1)]
        node === nothing && break
        node = get(get(node, "subsystems", Dict()), s, nothing)
    end
    v = node === nothing ? nothing : get(get(node, "variables", Dict()), segs[end], nothing)
    (v === nothing || !haskey(v, "default")) &&
        throw(ConfigError("operator '$opname': the bound parameter $name has no default in its residual document"))
    d = v["default"]
    d isa Real && return fill(Float64(d), prod(ext; init = 1))
    out = Float64[]
    for c in cells(ext)
        x = d
        for i in c
            x = x[i]
        end
        push!(out, Float64(x))
    end
    return out
end

# ---------------------------------------------------------------------------
# The solve (spec/methods.md §15)

"""A solve method as the resolved plan gives it (spec/plan.md §7.1)."""
struct SolveMethod
    kind::Symbol                     # :newton, :picard, :ptc, :relax
    dt0::Float64
    growth::Float64
    linesearch::Symbol
    tol::Float64                     # converged.residual; Inf when only rel_change is given
    relchange::Int                   # the rel_change observed's m among the frozen observeds (spec/plan.md §6.5); 0 for none
    rctol::Float64
    rcnorm::Any                      # converged.norm l1_by (D137): (stride, count); nothing for the 2-norm
    maxiter::Int
    recover::Vector{Any}
    pivot::Bool
    block::Bool                      # linsolve block_lu or sparse_block_lu: one LU per block of the plan's structure
    scale::Dict{String, Any}         # unknown => number or name (D125)
    inexact::Bool                    # newton.inexact: Newton–Krylov with Eisenstat–Walker forcing (D126)
    gmres::Any                       # linsolve gmres (D136): (precond, restart, rtol, maxiter), 0 for the defaults; else nothing
    per_block::Bool                  # step_scope block (D172): each block of the linsolve takes its own line search or pseudo-time step
    relax::Any                       # relax's observeds (D173): part => (unknown => observed); nothing for another method
    accept::Bool                     # on_maxiter accept (D173): an attempt that reaches maxiter keeps its last iterate
    step_limit::Float64              # ptc.step_limit (D313): the largest share of its box a step may move an unknown; 0 without it
    dt_min::Float64                  # ptc.dt_min (D234): the least pseudo-time step; 0 for no floor
    shift::Union{Nothing, Float64}   # newton.shift (D235): the factor of the residual-tied diagonal shift; nothing without it
    chord::Symbol                    # newton.chord: :off, or how long a formed Jacobian is kept: :solve (D220) or :subcycle (D310)
end

"""
`newton.shift` (D235): its factor, a positive number, or `nothing`; refused
with `newton.inexact`, whose Krylov step solves the unshifted system.
"""
function _shift(m::AbstractDict)
    n = get(m, "newton", nothing)
    (n isa AbstractDict && haskey(n, "shift")) || return nothing
    c = n["shift"]
    (c isa Real && !(c isa Bool) && isfinite(c) && c > 0) ||
        throw(ConfigError("solve: newton.shift $c is not a positive number (spec/methods.md §15.3)"))
    get(n, "inexact", false) === true &&
        throw(UnsupportedError("solve: newton.shift with newton.inexact is not implemented (spec/methods.md §15.3, D235)"))
    return Float64(c)
end

"""
The diagonal shift of `newton.shift` (spec/methods.md §15.3, D235), per
position: in each block of the linear solve, `c ρ_b`, `ρ_b` the block's
largest `|R̃_i| / (u_i − l_i)` over its DOFs with a finite, nonempty box,
or its largest `|R̃_i|` when the relative maximum is zero or absent.
With LU and a zero relative maximum, defer the absolute shift until
factorization fails or backtracking rejects the unshifted step.
"""
function _shift_sigma(c, r, l, h, B, direct)
    σ = zeros(length(r))
    fallback = Float64[]
    for (k, P) in enumerate(B.blocks)
        rel, ab = -Inf, 0.0
        for i in P
            w = h[i] - l[i]
            if isfinite(w) && w > 0
                rel = max(rel, abs(r[i]) / w)
            end
            ab = max(ab, abs(r[i]))
        end
        μ = c * (rel > 0 ? rel : ab)
        if direct && iszero(rel) && !iszero(μ)
            append!(fallback, zeros(k - length(fallback)))
            fallback[k] = μ
        else
            σ[P] .= μ
        end
    end
    return σ, fallback
end

"""A solve node's `gmres` linsolve options (spec/methods.md §15.3, D136), or `nothing` for a direct one."""
function _gmres_options(ls)
    (ls isa AbstractDict && haskey(ls, "gmres")) || return nothing
    o = ls["gmres"]
    for k in keys(o)
        k in ("precond", "restart", "rtol", "maxiter") ||
            throw(UnsupportedError("solve: gmres option '$k' is not implemented (spec/methods.md §15.3)"))
    end
    pc = String(get(o, "precond", "bjacobi_ilu0"))
    pc in ("bjacobi_ilu0", "none") || throw(UnsupportedError("solve: gmres precond '$pc' is not implemented (bjacobi_ilu0, none)"))
    return (
        precond = pc == "none" ? :none : :ilu0, restart = Int(get(o, "restart", 0)),
        rtol = Float64(get(o, "rtol", 1.0e-12)), maxiter = Int(get(o, "maxiter", 0)),
    )
end

function SolveMethod(m::AbstractDict, id)
    kind = haskey(m, "ptc") ? :ptc : haskey(m, "relax") ? :relax : haskey(m, "picard") ? :picard : :newton
    conv = get(m, "converged", Dict{String, Any}("residual" => 1.0e-10))
    # The frozen observeds, in the frozen documents' order (spec/plan.md §6.5):
    # picard's freeze list, then the rel_change observed if not among them.
    frozen = kind === :picard ? String.(m["picard"]["freeze"]) : String[]
    rc = 0
    if haskey(conv, "rel_change")
        o = String(conv["rel_change"])
        o in frozen || push!(frozen, o)
        rc = findfirst(==(o), frozen)
    end
    ls = get(m, "linsolve", Dict{String, Any}("dense_lu" => Dict{String, Any}()))
    # D246: static_block_lu factors a leaf's W; a solve node's blocks are
    # factored by block_lu, sparse_block_lu or dense_lu.
    (ls == "static_block_lu" || (ls isa AbstractDict && haskey(ls, "static_block_lu"))) &&
        throw(UnsupportedError("solve: linsolve static_block_lu factors a leaf's W only (spec/methods.md §4.2, D246)"))
    # block_lu and sparse_block_lu factor each block of the plan's structure
    # on its own; within a block both factor densely here.
    block = ls isa AbstractDict && (haskey(ls, "block_lu") || haskey(ls, "sparse_block_lu"))
    pivot = ls isa AbstractDict && haskey(ls, "block_lu") ? Bool(get(ls["block_lu"], "pivot", true)) : true
    p = get(m, "ptc", Dict{String, Any}())
    for a in get(m, "recover", Any[])
        a isa AbstractDict && haskey(a, "method") && _shift(a["method"])
    end
    return SolveMethod(
        kind, Float64(get(p, "dt0", 1.0e-3)), _growth(get(p, "growth", 2.0)),
        Symbol(get(m, "linesearch", "none")), Float64(get(conv, "residual", Inf)), rc,
        Float64(get(conv, "tol", 0.0)), _rel_norm(get(conv, "norm", "l2")), Int(get(m, "maxiter", 100)), collect(Any, get(m, "recover", Any[])), pivot, block,
        Dict{String, Any}(String(k) => v for (k, v) in get(m, "scale", Dict{String, Any}())),
        Bool(get(get(m, "newton", Dict{String, Any}()), "inexact", false)), _gmres_options(ls),
        get(m, "step_scope", "global") == "block",
        haskey(m, "relax") ? _relax_options(m["relax"]) : nothing,
        get(m, "on_maxiter", "fail") == "accept", Float64(get(p, "step_limit", 0.0)), Float64(get(p, "dt_min", 0.0)), _shift(m), _chord(m)
    )
end

"""
`newton.chord`: how long the Newton iteration keeps its last formed Jacobian:
not at all (`:off`), for the solve (`:solve`, `true`, D220) or for one
invocation of the subcycle around it (`:subcycle`, D310).
"""
function _chord(m::AbstractDict)
    c = get(get(m, "newton", Dict{String, Any}()), "chord", false)
    c isa Bool && return c ? :solve : :off
    c == "subcycle" && return :subcycle
    throw(ConfigError("solve: newton.chord $(repr(c)) is not true, false or \"subcycle\""))
end

"""
The least contraction of ‖R‖∞ per iteration for which `newton.chord` keeps
its Jacobian (spec/methods.md §15.3, D220).
"""
const CHORD_RATE = 0.5

"""`converged.norm` as the plan resolves it (spec/plan.md §7.1, D137): `nothing` for `l2`, else `(stride, count)`."""
# `stride` and `count` are written by the planner (spec/plan.md §7.1); they are
# not defaulted.
function _rel_norm(nm)
    nm isa AbstractDict || return nothing
    pos(k) = begin
        v = get(nm, k, nothing)
        v isa Integer && v >= 1 ||
            throw(ConfigError("solve: converged.norm $nm: $k is missing or not a positive integer (the planner writes it)"))
        Int(v)
    end
    return (pos("stride"), pos("count"))
end

"""A `relax` method's parts (D173), each unknown => observed, and with `group` its `group_dims` (D174), each unknown => 1-based positions."""
function _relax_options(r)
    out = Dict{String, Any}(
        part => Dict{String, String}(String(z) => String(o) for (z, o) in get(r, part, Dict{String, Any}()))
            for part in ("capacity", "measure", "snap", "stop")
    )
    # D221: target => observed, iterated in the targets' code-point order.
    lp = get(r, "last_pass", Dict{String, Any}())
    out["last_pass"] = [String(y) => String(lp[y]) for y in sort!(collect(keys(lp)))]
    haskey(r, "group_dims") && (out["group_dims"] = Dict{String, Vector{Int}}(String(z) => Int[Int(x) for x in v] for (z, v) in r["group_dims"]))
    haskey(r, "group") && (out["group"] = String[String(x) for x in r["group"]])
    return out
end

"""`ptc.growth`: a number, or `Inf` for "uncapped" (switched evolution relaxation, D125)."""
_growth(g) = g == "uncapped" ? Inf : Float64(g)

"""
The method of a `recover` step `{"method": M}` (spec/methods.md §15.7): `M`'s
kind, options, `linesearch` and `maxiter`, with the node's `converged`,
`linsolve` and `scale`.
"""
function recover_method(m::SolveMethod, mm::AbstractDict)
    kind = haskey(mm, "ptc") ? :ptc : :newton
    p = get(mm, "ptc", Dict{String, Any}())
    return SolveMethod(
        kind, Float64(get(p, "dt0", 1.0e-3)), _growth(get(p, "growth", 2.0)),
        Symbol(get(mm, "linesearch", "none")), m.tol, m.relchange, m.rctol, m.rcnorm, Int(get(mm, "maxiter", 100)),
        Any[], m.pivot, m.block, m.scale, Bool(get(get(mm, "newton", Dict{String, Any}()), "inexact", false)), m.gmres,
        # A recover step forms its own Jacobian and keeps it for its attempt.
        m.per_block, nothing, false, Float64(get(p, "step_limit", 0.0)), Float64(get(p, "dt_min", 0.0)), _shift(mm), _chord(mm) === :off ? :off : :solve
    )
end

"""The outcome of a solve: the converged unknowns, iterations, the recover actions taken, and the active set per bounded DOF."""
struct SolveOutcome
    z::Vector{Float64}
    ok::Bool
    iterations::Int
    recover::Vector{String}
    lower::Vector{Int}               # positions (1-based) into the unknowns at their lower bound
    upper::Vector{Int}
    degenerate::Vector{Int}
    # A relax method's `last_pass` observeds (D221), in its targets' order:
    # each observed's elements at the iterate each block's last pass started
    # from; empty without `last_pass`.
    last_pass::Vector{AbstractVector{Float64}}
end
SolveOutcome(z, ok, it, rec, lower, upper, degenerate) =
    SolveOutcome(z, ok, it, rec, lower, upper, degenerate, Vector{Float64}[])

"""`G(z)`: the residuals of `ops` at the model state `u` with its unknowns `dofs` set to `z` (§15.1)."""
function residual_at(ops, dofs, u, z, p, t)
    _state_owned(u) && return _owned_residual_at(ops, dofs, u, z, p, t)
    x = copy(u)
    x[dofs] = z
    out = zeros(length(u))
    for op in ops
        rhs!(op, out, x, p, t)
    end
    return out[dofs]
end

"""
Whether `u` is the model state a group owns (D278): inside a group, in
forward mode, a solve evaluates at the state itself with its unknowns set
for the length of each evaluation ([`with_z`](@ref)), rather than at a copy
of the whole state per evaluation.
"""
_state_owned(u) = u isa Vector{Float64} && get(task_local_storage(), :esi_group_owned, false)::Bool

"""
`f(x)`, with `x` the model state `u` with the unknowns `dofs` set to `z`: in
a group that owns `u` (D278), `u` itself, its unknowns put back after the
call; elsewhere a copy, optionally already provided in `scratch`. `f` keeps
nothing of `x` after it returns.
"""
function with_z(f, u, dofs, z; scratch = nothing)
    _state_owned(u) || return f(scratch === nothing ? _with_z(u, dofs, z) : _place_z!(scratch, dofs, z))
    saved = u[dofs]
    try
        _place_z!(u, dofs, z)
        return f(u)
    finally
        _place_z!(u, dofs, saved)
    end
end

# A task's residual accumulator over the model state, kept zero between
# evaluations: an evaluation clears the rows its operators wrote, or the
# whole buffer when an operator does not list them.
const _RESIDUAL_OUT = :esi_group_residual_out
_written_rows(op::PlannedOperator) = op.writes
_written_rows(o::LeafOperator) = o.writes
_written_rows(op) = nothing

function _residual_out(n)
    tls = task_local_storage()
    out = get(tls, _RESIDUAL_OUT, nothing)::Union{Nothing, Vector{Float64}}
    out !== nothing && length(out) == n && return out
    return tls[_RESIDUAL_OUT] = zeros(n)
end

function _owned_residual_at(ops, dofs, u, z, p, t)
    out = _residual_out(length(u))
    try
        with_z(u, dofs, z) do x
            for op in ops
                rhs!(op, out, x, p, t)
            end
        end
        return out[dofs]
    finally
        if all(op -> _written_rows(op) !== nothing, ops)
            for op in ops
                @inbounds for i in _written_rows(op)
                    out[i] = 0.0
                end
            end
        else
            fill!(out, 0.0)
        end
    end
end

"""
    SolveEvals()

A solve invocation's last whole-domain evaluation of `G` or of the frozen
observeds (spec/methods.md §15.10, D245): the unknowns `z` it was made at
and what it gave (`g`, `vals`, `nothing` where it gave none). When recovery
changes a parameter, the invocation discards the previous evaluation. `take`
is the elements of the frozen observeds an evaluation takes
([`TakenElements`](@ref)), `nothing` for all of them.
"""
mutable struct SolveEvals
    z::Union{Nothing, Vector{Float64}}
    g::Union{Nothing, Vector{Float64}}
    vals::Any                        # its element type follows the frozen documents
    take::Union{Nothing, TakenElements}
end
SolveEvals(take = nothing) = SolveEvals(nothing, nothing, nothing, take)

"""Evaluations from here on take the frozen observeds whole: an attempt by another method may read any element."""
function evals_whole!(E::SolveEvals)
    E.take === nothing || (E.take = E.vals = nothing)
    return E
end

# Equal element for element: a zero only to a zero of the same sign, any NaN
# to any NaN.
_same_values(a, b) = length(a) == length(b) && all(i -> isequal(a[i], b[i]), eachindex(a, b))

_evals_at(E::SolveEvals, z) = E.z !== nothing && _same_values(E.z, z)
_evals_have_frozen(E::SolveEvals, z) = E.vals !== nothing && _evals_at(E, z)

function _profile_frozen_eval(E::SolveEvals, z, counter)
    _profile_active() && !_evals_have_frozen(E, z) && _profile_solve_count(counter)
    return nothing
end

function _evals_keep!(E::SolveEvals, z, g, vals)
    if _evals_at(E, z)
        E.g === nothing && (E.g = g)
        E.vals === nothing && (E.vals = vals)
    else
        E.z, E.g, E.vals = copy(z), g, vals
    end
    return nothing
end

"""
Whether the frozen documents `F` give `G` as the residual operator of `ops`
does (D245): the frozen residual document gives the residual, and one plain
planned operator (no switching surfaces, held inputs or data) is evaluated
on Float64 values.
"""
function _one_document(ops, F, p)
    (F isa FrozenDocs && F.gives_residual && length(ops) == 1 && eltype(p) <: Float64) || return false
    op = only(ops)
    return op isa PlannedOperator && op.sw === nothing && op.held === nothing && op.rhs.held === nothing &&
        op.forcing === nothing
end

"""`G(z)` (§15.1), from the invocation's last evaluation when it was at `z` and `p` (D245)."""
function eval_residual!(E::SolveEvals, ops, dofs, u, z, p, t)
    _evals_at(E, z) && E.g !== nothing && return copy(E.g)
    g = residual_at(ops, dofs, u, z, p, t)
    _evals_keep!(E, z, copy(g), nothing)
    return g
end

"""The frozen observeds at `z`, at the elements `take`, and `G` when `residual` and the same evaluation gives it (D245), else `nothing`."""
function _eval_taken(ops, F, dofs, u, z, p, t, take::Union{Nothing, TakenElements}, residual::Bool)
    fdofs = take === nothing ? F.fdofs : take.dofs
    vals, g = with_z(u, dofs, z) do x
        residual && _one_document(ops, F, p) ? frozen_values_with_residual(F, x, p, t, dofs; fdofs) :
            (frozen_values(F, x, p, t; dofs = fdofs), nothing)
    end
    return take === nothing ? vals : taken_observeds(take, vals), g
end

"""The frozen observeds at `z`, from the invocation's last evaluation when it was at `z` and `p`, keeping `G` when the frozen residual document gives it (D245)."""
function eval_frozen!(E::SolveEvals, ops, F, dofs, u, z, p, t; observeds_only = false)
    _evals_have_frozen(E, z) && return map(copy, E.vals)
    vals, g = _eval_taken(ops, F, dofs, u, z, p, t, E.take, !observeds_only)
    _evals_keep!(E, z, g, map(copy, vals))
    return vals
end

"""
The frozen observeds at `z` by name, for a solve's bounds and scale. A method
that reads its frozen observeds again takes them with [`eval_frozen!`](@ref);
the others in a group take the elements of [`box_reads`](@ref), and `G` is kept when the
same evaluation gives it (D245).
"""
function box_observeds(E::SolveEvals, ops, info::AlgebraicInfo, m::SolveMethod, u, z, p, t)
    F, dofs = info.frozen, info.dofs
    F === nothing && return Dict{String, Vector{Float64}}()
    F isa FrozenDocs && m.kind in (:newton, :ptc) && m.relchange == 0 && !_evals_have_frozen(E, z) ||
        return Dict(zip(F.names, eval_frozen!(E, ops, F, dofs, u, z, p, t)))
    take = info.keep === nothing ? nothing : box_reads(info, m)
    vals, g = _eval_taken(ops, F, dofs, u, z, p, t, take, true)
    g === nothing || _evals_keep!(E, z, g, nothing)
    return Dict(zip(F.names, vals))
end

"""The frozen observeds and `G` at `z`: one evaluation of the frozen residual document when it gives the residual, else one of each document (D245)."""
function eval_both!(E::SolveEvals, ops, F, dofs, u, z, p, t)
    vals = eval_frozen!(E, ops, F, dofs, u, z, p, t)
    return vals, eval_residual!(E, ops, dofs, u, z, p, t)
end

"""
Jacobian storage that keeps the entries whose row and column are both
unknowns, by their positions among the unknowns (`pos`, model DOF to
position), so a solve never forms a matrix over the model state.
"""
struct EntryJacobian <: JacobianStorage
    pos::Dict{Int, Int}
    A::Dict{Tuple{Int, Int}, Float64}
end
@inline function addentry!(S::EntryJacobian, i::Integer, j::Integer, v)
    pi, pj = get(S.pos, i, 0), get(S.pos, j, 0)
    (pi > 0 && pj > 0) && add_entry_at_position!(S, pi, pj, v)
    return S
end

@inline function add_entry_at_position!(S::EntryJacobian, pi, pj, v)
    S.A[(pi, pj)] = get(S.A, (pi, pj), 0.0) + v
    return S
end

function entry_point_indices(op, pts, pos)
    # Scan in band order for broad solves or when row searches would cost
    # at least a scan. A row can have several band points.
    n = length(pos)
    if n >= cld(length(op.writes), 2) || n * ndigits(length(pts); base = 2) >= length(pts)
        return eachindex(pts)
    end
    by_row = resolve(op.by_row)
    ks = Int[]
    for r in keys(pos)
        for k in row_points(by_row, r)
            haskey(pos, pts[k][3]) && push!(ks, k)
        end
    end
    return sort!(ks)
end

function scatter_entries!(out, pts, ks, vals, slot)
    for k in ks
        s, r, c = pts[k]
        pi, pj = get(out.pos, r, 0), get(out.pos, c, 0)
        (pi > 0 && pj > 0) && add_entry_at_position!(out, pi, pj, vals[slot(k, s)])
    end
    return out
end

# Keep the band order so duplicate entries are summed in the usual order.
function jac!(op::PlannedOperator, out::EntryJacobian, u, p, t)
    if length(out.pos) == length(u)
        return invoke(jac!, Tuple{PlannedOperator, Any, Any, Any, Any}, op, out, u, p, t)
    end
    pts = op.points isa DeferredPoints ? resolve(op.points.data) : op.points
    ks = entry_point_indices(op, pts, out.pos)
    on_miss(du) = scatter_entries!(out, pts, ks, du, (_, s) -> s)
    return with_band_values(op, u, p, t, on_miss) do vals
        scatter_entries!(out, pts, ks, vals, (k, _) -> k)
    end
end

"""`G_z` over the unknowns, as entries `(row, col) => value` by position."""
function residual_jacobian(ops, dofs, u, z, p, t)
    J = EntryJacobian(Dict(d => i for (i, d) in enumerate(dofs)), Dict{Tuple{Int, Int}, Float64}())
    if _state_owned(u)
        with_z(u, dofs, z) do x
            for op in ops
                jac!(op, J, x, p, t)
            end
        end
        return J.A
    end
    x = copy(u)
    x[dofs] = z
    for op in ops
        jac!(op, J, x, p, t)
    end
    return J.A
end

"""
    BlockCells

The evaluation of a solve's residual and Jacobian documents at the cells of
its blocks (D256): the cell axes `sets`, each block's cell (a column of
`cells`), and the documents' cell programs over the axes, which the groups of
a subcycle share. `reads` and `entries` hold, per block and found on first
use under `lock`, the state slots each document's program reads at the
block's cell and the block's Jacobian entries `(output slot, row, column)`,
the row and column as positions among the unknowns.
"""
struct BlockCells
    sets::Vector{String}
    cells::Matrix{Int32}
    rhs::Any                         # a SharedCellProgram
    jac::Any                         # a SharedCellProgram
    reads::NTuple{2, Vector{Union{Nothing, Vector{Tuple{Int, Int}}}}}
    entries::Vector{Union{Nothing, Vector{NTuple{3, Int}}}}
    lock::ReentrantLock
end
function BlockCells(sets, cells, rhs, jac)
    n = size(cells, 2)
    none() = Union{Nothing, Vector{Tuple{Int, Int}}}[nothing for _ in 1:n]
    return BlockCells(sets, cells, rhs, jac, (none(), none()), Union{Nothing, Vector{NTuple{3, Int}}}[nothing for _ in 1:n], ReentrantLock())
end

"""The evaluation at the cells of the blocks `sel` alone (positions into `bc`), sharing the programs."""
restrict_block_cells(::Nothing, sel) = nothing
restrict_block_cells(bc::BlockCells, sel) = BlockCells(bc.sets, bc.cells[:, sel], bc.rhs, bc.jac)

"""
The solve's [`BlockCells`](@ref) when an evaluation at the state `u` and the
parameters `p` can use it, else `nothing`: inside a group that owns its state,
on Float64 values. Outside a group the documents are evaluated over the whole
domain.
"""
function usable_block_cells(info::AlgebraicInfo, ops, u, p)
    bc = info.block_cells
    (bc === nothing || length(ops) != 1 || !_state_owned(u) || eltype(p) !== Float64) && return nothing
    get(task_local_storage(), :esi_group_cells, nothing) === nothing && return nothing
    return bc::BlockCells
end

# `f` of the output of the document `d` (`which`: 1 the residual, 2 the
# Jacobian) at the state `x`, evaluated at the cells of the blocks `sel` only.
function _evaluate_blocks(f, bc::BlockCells, op::PlannedOperator, which::Int, sel::Vector{Int}, x, p, t)
    d = which == 1 ? op.rhs : op.jac
    reads = bc.reads[which]
    shared = which == 1 ? bc.rhs : bc.jac
    lock(bc.lock) do
        for b in sel
            if reads[b] === nothing
                one = GroupCellProgram(shared, bc.sets, bc.cells[:, b:b], [])
                reads[b] = group_cell_slots(one, d)
            end
        end
    end
    # Each cached vector is sorted by slot and has a stable identity for group_held_reads.
    batches = (reads[b]::Vector{Tuple{Int, Int}} for b in sel)
    at = (; shared, sets = bc.sets, cells = view(bc.cells, :, sel), batches)
    fs = which == 1 ? _doc_forcing(op, d, op.rhs_fs, t) : _doc_forcing(op, d, op.jac_fs, t)
    return evaluate(f, d, x, p, t, fs; cell_program = at)
end

"""
`G(z)` of a solve whose blocks are independent, evaluated at the cells of the
blocks whose unknowns differ from the invocation's last evaluation; the other
blocks keep its values (D256, D245).
"""
function eval_block_residual!(E::SolveEvals, bc::BlockCells, blocks, ops, dofs, u, z, p, t)
    lastz, lastg = E.z, E.g
    known = lastz !== nothing && lastg !== nothing
    g = known ? copy(lastg) : zeros(length(z))
    sel = known ? _changed_blocks(blocks, lastz, z) : collect(eachindex(blocks))
    isempty(sel) && return g
    op = only(ops)::PlannedOperator
    perm = op.rhs.perm
    with_z(u, dofs, z) do x
        _evaluate_blocks(bc, op, 1, sel, x, p, t) do du
            _block_residuals!(g, du, blocks, sel, perm, dofs)
        end
    end
    _evals_keep!(E, z, copy(g), nothing)
    return g
end

_changed_blocks(blocks, last, z) =
    Int[b for (b, P) in enumerate(blocks) if any(i -> !isequal(last[i], z[i]), P)]

function _block_residuals!(g, du, blocks, sel, perm, dofs)
    for b in sel, i in blocks[b]
        g[i] = 0.0 + du[perm[dofs[i]]]
    end
    return nothing
end

"""The entries of [`residual_jacobian`](@ref) in the rows of the blocks `sel`, evaluated at their cells only (D256)."""
function block_residual_jacobian(bc::BlockCells, blocks, sel::Vector{Int}, ops, dofs, u, z, p, t; any_order = false)
    op = only(ops)::PlannedOperator
    J = EntryJacobian(Dict{Int, Int}(), Dict{Tuple{Int, Int}, Float64}())
    entries = lock(bc.lock) do
        map(sel) do b
            e = bc.entries[b]
            e === nothing || return e
            pos = Dict(dofs[i] => i for i in blocks[b])
            pts = op.points isa DeferredPoints ? resolve(op.points.data) : op.points
            return bc.entries[b] = NTuple{3, Int}[
                (pts[k][1], pos[pts[k][2]], pos[pts[k][3]]) for k in entry_point_indices(op, pts, pos)
                    if haskey(pos, pts[k][2]) && haskey(pos, pts[k][3])
            ]
        end
    end
    any_order && sizehint!(J.A, sum(length, entries; init = 0))
    with_z(u, dofs, z) do x
        _evaluate_blocks(bc, op, 2, sel, x, p, t) do du
            for e in entries, (s, r, c) in e
                add_entry_at_position!(J, r, c, du[s])
            end
        end
    end
    return J.A
end

"""
The blocks of a solve's linear systems (spec/methods.md §15.3): with
`block_lu`, the plan's blocks (`info.blocks`), else one block of every
unknown. Each block is a list of positions among the unknowns, `of[i]` the
block and place of position `i`.
"""
struct SolveBlocks
    blocks::Vector{Vector{Int}}
    of::Vector{Tuple{Int, Int}}
end
"""
The blocks of a `relax` method with `group` (spec/methods.md §15.9, D174):
the elements of every unknown that share their indices on the group's sets,
one block per combination, in order of first appearance over the unknowns'
positions. An unknown's elements are laid out first index fastest.
"""
function _relax_groups(info::AlgebraicInfo, dims)
    eo = element_offsets(info)
    key_of = Dict{Vector{Int}, Int}()
    blocks = Vector{Vector{Int}}()
    for (i, z) in enumerate(info.names)
        haskey(dims, z) || throw(ConfigError("solve: relax group_dims gives no positions for the unknown $z"))
        ext = get(info.extents, z, Int[])
        rem = eo[i]
        idx = Int[]
        for e in ext
            push!(idx, rem % max(e, 1))
            rem ÷= max(e, 1)
        end
        key = Int[]
        for p in dims[z]
            1 <= p <= length(idx) || throw(ConfigError("solve: relax group_dims position $p is outside the shape of $z"))
            push!(key, idx[p])
        end
        b = get!(key_of, key) do
            push!(blocks, Int[])
            length(blocks)
        end
        push!(blocks[b], i)
    end
    return blocks
end

function SolveBlocks(info::AlgebraicInfo, m::SolveMethod)
    nz = length(info.dofs)
    blocks = if m.kind === :relax && haskey(m.relax, "group_dims")
        # relax with group (D174): the groups of the named index sets.
        _relax_groups(info, m.relax["group_dims"])
    elseif m.kind === :relax
        # relax stops block by block (§15.9): the plan's blocks, else one
        # block of every unknown.
        info.blocks === nothing ? [collect(1:nz)] : info.blocks
    elseif m.block
        info.blocks === nothing && throw(
            UnsupportedError("solve: a block linsolve, but the operator's plan entry gives no block structure (spec/plan.md §5.4)")
        )
        info.blocks
    else
        [collect(1:nz)]
    end
    of = fill((0, 0), nz)
    for (k, P) in enumerate(blocks), (i, q) in enumerate(P)
        of[q] = (k, i)
    end
    any(==((0, 0)), of) && throw(ConfigError("solve: the plan's blocks do not cover every unknown"))
    return SolveBlocks(blocks, of)
end

"""
Solve `(σI − A) x = b`, with the rows `held` replaced by the identity's,
block by block: one LU per block (spec/methods.md §15.3, §15.4). Records any
fallback shift used in `σ`. Returns `nothing` when a block remains singular.
Shifted block solves can take a zero step
on a block with an exactly zero RHS.
"""
function _linsolve(A::AbstractDict, σ, held, b, B::SolveBlocks, pivot::Bool; skip_zero_rhs = false, fallback = (), limit = (), on = nothing)
    Ms = _block_matrices(A, σ, held, B, on)
    x = zeros(length(b))
    for (k, P) in enumerate(B.blocks)
        # D256: a block that has converged takes no step.
        on === nothing || on[k] || continue
        skip_zero_rhs && all(i -> iszero(b[i]), P) && continue
        M = Ms[k]
        shift = get(fallback, k, 0.0)
        _profile_solve_count(:factorizations)
        F = lu_factor(iszero(shift) ? M : copy(M), pivot)
        if !issuccess_lu(F) && !iszero(shift)
            for (i, q) in enumerate(P)
                held[q] || (M[i, i] += shift)
                σ[q] = shift
            end
            _profile_solve_count(:factorizations)
            F = lu_factor(M, pivot)
        end
        if !issuccess_lu(F)
            # A zero step triggers the flow fallback for the whole group.
            isempty(limit) && return nothing
            all(isfinite, M) || return nothing
            length(limit) == 1 && limit[1] > 0 && return fill!(x, 0.0)
            length(limit) > 1 && limit[k] > 0 && continue
            return nothing
        end
        x[P] = lu_solve(F, b[P])
    end
    return x
end

"""The diagonal shift σ of position `i`: one number for every position, or one per position (a per-block pseudo-time step, D172)."""
_sig(σ::Number, i) = σ
_sig(σ::AbstractVector, i) = σ[i]

"""The matrix `σI − A`, with the rows `held` replaced by the identity's, block by block (`B`); with a mask `on`, the blocks it selects only (D256)."""
function _block_matrices(A::AbstractDict, σ, held, B::SolveBlocks, on = nothing)
    is_on(k) = on === nothing || on[k]
    Ms = [is_on(k) ? zeros(length(P), length(P)) : nothing for (k, P) in enumerate(B.blocks)]
    for ((r, c), v) in A
        (kr, ir), (kc, ic) = B.of[r], B.of[c]
        kr == kc || throw(ConfigError("solve: the Jacobian couples unknowns $r and $c of two blocks of the plan's block structure"))
        is_on(kr) || continue
        Ms[kr][ir, ic] -= v
    end
    for (k, P) in enumerate(B.blocks)
        is_on(k) || continue
        M = Ms[k]
        for (i, q) in enumerate(P)
            M[i, i] += _sig(σ, q)
            if held[q]
                M[i, :] .= 0.0
                M[i, i] = 1.0
            end
        end
    end
    return Ms
end

_norm2(v) = sqrt(sum(abs2, v))

"""
Substitute the exact held steps into the free rows before Krylov iteration.
Keeping the identity rows while removing their columns from the free rows
decouples the held components in both the system and its preconditioner.
"""
function _held_krylov_rhs!(A, held, b)
    any(held) || return b
    rhs = copy(b)
    removed = [(r, c) for (r, c) in keys(A) if held[r] || held[c]]
    for (r, c) in sort!(removed)
        v = pop!(A, (r, c))
        # D = -A on a free row, so b - D * s_held adds this entry.
        held[r] || (rhs[r] += v * b[c])
    end
    rhs[held] .= 0.0
    return rhs
end

"""
    _krylov_step(A, held, b, B, m, tolerance) -> s or nothing

The inexact Newton–Krylov step of spec/methods.md §15.3 (D126): GMRES on
`D P⁻¹ y = b`, `s = P⁻¹ y`, with `D = −A` and the rows `held` the identity's;
right-preconditioned, unrestarted, at most N iterations, zero initial guess,
modified Gram–Schmidt with Givens rotations, stopping at `‖D s − b‖₂ ≤ tolerance`.
`P` is the per-cell block LU with a block linsolve, else the diagonal of `D`.
`nothing` when `P` is singular.
"""
function _krylov_step(A::AbstractDict, held, b, B::SolveBlocks, m::SolveMethod, tolerance)
    n = length(b)
    Dv(v) = begin
        out = zeros(n)
        for ((r, c), a) in A
            out[r] -= a * v[c]
        end
        for i in 1:n
            held[i] && (out[i] = v[i])
        end
        out
    end
    prec = if m.block
        Fs = [(_profile_solve_count(:factorizations); lu_factor(M, m.pivot)) for M in _block_matrices(A, 0.0, held, B)]
        all(issuccess_lu, Fs) || return nothing
        v -> begin
            out = zeros(n)
            for (k, P) in enumerate(B.blocks)
                out[P] = lu_solve(Fs[k], v[P])
            end
            out
        end
    else
        # Jacobi: the diagonal of D, −A_ii (1 on a held row; a zero taken as 1).
        d = zeros(n)
        for ((r, c), a) in A
            r == c && (d[r] -= a)
        end
        for i in 1:n
            (held[i] || d[i] == 0) && (d[i] = 1.0)
        end
        v -> v ./ d
    end
    β = _norm2(b)
    (β == 0 || β <= tolerance) && return zeros(n)
    V = Vector{Float64}[b ./ β]
    Z = Vector{Float64}[]
    H = zeros(n + 1, n)
    cs, sn = zeros(n), zeros(n)
    g = zeros(n + 1)
    g[1] = β
    k = 0
    for j in 1:n
        z = prec(V[j])
        push!(Z, z)
        w = Dv(z)
        for i in 1:j
            H[i, j] = sum(w .* V[i])
            w .-= H[i, j] .* V[i]
        end
        hnext = _norm2(w)
        H[j + 1, j] = hnext
        for i in 1:(j - 1)
            t = cs[i] * H[i, j] + sn[i] * H[i + 1, j]
            H[i + 1, j] = -sn[i] * H[i, j] + cs[i] * H[i + 1, j]
            H[i, j] = t
        end
        dj = hypot(H[j, j], H[j + 1, j])
        cs[j], sn[j] = dj == 0 ? (1.0, 0.0) : (H[j, j] / dj, H[j + 1, j] / dj)
        H[j, j] = dj
        H[j + 1, j] = 0.0
        g[j + 1] = -sn[j] * g[j]
        g[j] = cs[j] * g[j]
        k = j
        (abs(g[j + 1]) <= tolerance || hnext == 0) && break
        push!(V, w ./ hnext)
    end
    y = zeros(k)
    for i in k:-1:1
        acc = g[i]
        for c in (i + 1):k
            acc -= H[i, c] * y[c]
        end
        y[i] = H[i, i] == 0 ? 0.0 : acc / H[i, i]
    end
    s = zeros(n)
    for i in 1:k
        s .+= y[i] .* Z[i]
    end
    return s
end

"""
The compressed rows of `M = σI − A`, the rows `held` the identity's
(spec/methods.md §15.3, D136): per row, its pattern (the columns of its
entries and its diagonal, ascending) and values.
"""
function _csr(A::AbstractDict, σ, held, n)
    cols = [Int[i] for i in 1:n]
    for ((r, c), _) in A
        held[r] || c == r || push!(cols[r], c)
    end
    foreach(sort!, cols)
    vals = [zeros(length(c)) for c in cols]
    for ((r, c), v) in A
        held[r] && continue
        k = searchsortedfirst(cols[r], c)
        vals[r][k] = -v
    end
    for i in 1:n
        k = searchsortedfirst(cols[i], i)
        vals[i][k] = held[i] ? 1.0 : vals[i][k] + _sig(σ, i)
    end
    return cols, vals
end

"""ILU(0) of compressed rows `(cols, vals)` in place (spec/methods.md §15.3); `false` on a zero or non-finite pivot."""
function _ilu0!(cols, vals)
    n = length(cols)
    diag = [searchsortedfirst(cols[i], i) for i in 1:n]
    for i in 1:n
        ci, vi = cols[i], vals[i]
        for (p, k) in enumerate(ci)
            k < i || break
            piv = vals[k][diag[k]]
            (iszero(piv) || !isfinite(piv)) && return false
            vi[p] = vi[p] * (1 / piv)
            ck, vk = cols[k], vals[k]
            for q in (p + 1):length(ci)
                j = ci[q]
                j > k || continue
                r = searchsortedfirst(ck, j)
                (r <= length(ck) && ck[r] == j) || continue
                vi[q] = vi[q] - vi[p] * vk[r]
            end
        end
        piv = vi[diag[i]]
        (iszero(piv) || !isfinite(piv)) && return false
    end
    return true
end

"""`P⁻¹ v` with ILU(0) factors (spec/methods.md §15.3)."""
function _ilu0_solve(cols, vals, v)
    n = length(v)
    y = copy(v)
    for i in 1:n
        acc = y[i]
        for (p, k) in enumerate(cols[i])
            k < i || break
            acc = acc - vals[i][p] * y[k]
        end
        y[i] = acc
    end
    x = zeros(n)
    for i in n:-1:1
        acc = y[i]
        d = 0.0
        for (p, j) in enumerate(cols[i])
            if j > i
                acc = acc - vals[i][p] * x[j]
            elseif j == i
                d = vals[i][p]
            end
        end
        x[i] = acc / d
    end
    return x
end

"""
    _gmres(A, σ, held, b, o, η, original_rhs = b) -> s or nothing

`M s = b`, `M = σI − A` with the rows `held` the identity's, by restarted
right-preconditioned GMRES (spec/methods.md §15.3, D136): options `o`
(precond, restart, maxiter), tolerance `η ‖original_rhs‖₂`. `nothing` when the ILU(0)
preconditioner meets a zero pivot.
"""
function _gmres(A::AbstractDict, σ, held, b, o, η, original_rhs = b)
    n = length(b)
    cols, vals = _csr(A, σ, held, n)
    # Every sum left to right, in a fixed order (both runtimes alike).
    function Mv(v)
        out = zeros(n)
        for i in 1:n
            acc = 0.0
            for (p, j) in enumerate(cols[i])
                acc += vals[i][p] * v[j]
            end
            out[i] = acc
        end
        return out
    end
    function dot_(a, c)
        acc = 0.0
        for i in eachindex(a)
            acc += a[i] * c[i]
        end
        return acc
    end
    nrm(a) = sqrt(dot_(a, a))
    prec = if o.precond === :ilu0
        fc, fv = deepcopy(cols), deepcopy(vals)
        _ilu0!(fc, fv) || return nothing
        v -> _ilu0_solve(fc, fv, v)
    else
        identity
    end
    m = o.restart > 0 ? o.restart : n
    maxit = o.maxiter > 0 ? o.maxiter : n
    tolerance = η * nrm(original_rhs)
    s = zeros(n)
    all(iszero, b) && return s
    its = 0
    while its < maxit
        r = its == 0 ? copy(b) : b .- Mv(s)
        β = nrm(r)
        β <= tolerance && break
        V = Vector{Float64}[r ./ β]
        Z = Vector{Float64}[]
        H = zeros(m + 1, m)
        cs, sn = zeros(m), zeros(m)
        g = zeros(m + 1)
        g[1] = β
        k = 0
        done = false
        for j in 1:min(m, maxit - its)
            z = prec(V[j])
            push!(Z, z)
            w = Mv(z)
            for i in 1:j
                H[i, j] = dot_(w, V[i])
                w .-= H[i, j] .* V[i]
            end
            hnext = nrm(w)
            H[j + 1, j] = hnext
            for i in 1:(j - 1)
                t = cs[i] * H[i, j] + sn[i] * H[i + 1, j]
                H[i + 1, j] = -sn[i] * H[i, j] + cs[i] * H[i + 1, j]
                H[i, j] = t
            end
            dj = sqrt(H[j, j] * H[j, j] + H[j + 1, j] * H[j + 1, j])   # not hypot: the same bits in both runtimes
            cs[j], sn[j] = dj == 0 ? (1.0, 0.0) : (H[j, j] / dj, H[j + 1, j] / dj)
            H[j, j] = dj
            H[j + 1, j] = 0.0
            g[j + 1] = -sn[j] * g[j]
            g[j] = cs[j] * g[j]
            k = j
            its += 1
            if abs(g[j + 1]) <= tolerance || hnext == 0
                done = true
                break
            end
            push!(V, w ./ hnext)
        end
        y = zeros(k)
        for i in k:-1:1
            acc = g[i]
            for c in (i + 1):k
                acc -= H[i, c] * y[c]
            end
            y[i] = H[i, i] == 0 ? 0.0 : acc / H[i, i]
        end
        for i in 1:k
            s .+= y[i] .* Z[i]
        end
        done && break
    end
    return s
end

"""Eisenstat–Walker choice 2 (spec/methods.md §15.3, D126): the forcing term from the last two residual 2-norms and the previous term."""
function _forcing(nr, nr_prev, η_prev)
    nr_prev === nothing && return 0.5
    η = 0.9 * (nr / nr_prev)^2
    s = 0.9 * η_prev^2
    s > 0.1 && (η = max(η, s))
    return min(η, 0.9)
end

_mid(l, x, h) = min(max(x, l), h)
_proj(z, l, h) = Float64[_mid(l[i], z[i], h[i]) for i in eachindex(z)]
_R(z, G, l, h) = Float64[z[i] - _mid(l[i], z[i] + G[i], h[i]) for i in eachindex(z)]
_ninf(v) = isempty(v) ? 0.0 : maximum(abs, v)

# The loops of an attempt over the unknowns. The attempt assigns its iterate
# and residual again at every iteration, and Julia keeps such a variable in an
# untyped box once an inner function or a comprehension captures it, so they
# are passed as arguments here.
_scaled_residual(g::Vector{Float64}, d::Vector{Float64}) = g .* d
_trial_iterate(len, z, s, on, grp, l, h) =
    Float64[on[grp[i]] ? _mid(l[i], z[i] + len(i) * s[i], h[i]) : z[i] for i in eachindex(z)]
# Whether each row of R is the identity's: `mid` takes a bound (§15.3).
_takes_bound(z, g, l, h, i) = z[i] + g[i] <= l[i] || z[i] + g[i] >= h[i]
_bound_held(z, g, l, h) = _bits_of(i -> _takes_bound(z, g, l, h, i), length(z))
# Whether `_bound_held` would differ from `held`; it makes no list of its own.
_bound_held_changed(held, z, g, l, h) = any(i -> held[i] != _takes_bound(z, g, l, h, i), eachindex(z))
# Whether an outward rate holds each component at its bound (§15.4).
_rate_held(z, g, l, h) = _bits_of(i -> (z[i] <= l[i] && g[i] <= 0) || (z[i] >= h[i] && g[i] >= 0), length(z))
# `BitVector` of a list or a generator makes an array of `Bool`s on the way.
function _bits_of(test::F, n) where {F}
    bits = BitVector(undef, n)
    for i in 1:n
        bits[i] = test(i)
    end
    return bits
end


"""The model state `u` with the unknowns `dofs` set to `z`."""
function _with_z(u, dofs, z)
    x = Float64.(u)
    x[dofs] = z
    return x
end

"""`x` (a model state) with the unknowns `z` at their DOFs `dofs`, in place."""
function _place_z!(x::Vector{Float64}, dofs, z)
    @inbounds for (i, d) in enumerate(dofs)
        x[d] = z[i]
    end
    return x
end

"""The frozen documents of `info`, which a picard method or `converged.rel_change` needs (spec/plan.md §6.5)."""
function _frozen(info::AlgebraicInfo, m::SolveMethod)
    (m.kind === :picard || m.kind === :relax || m.relchange > 0) || return nothing
    F = info.frozen
    F === nothing && throw(ConfigError("solve: a picard or relax method or converged.rel_change needs the operator's frozen documents (spec/plan.md §6.5), which the plan does not have"))
    m.kind === :picard && F.jac === nothing &&
        throw(ConfigError("solve: a picard method needs the operator's frozen Jacobian document (spec/plan.md §6.5), which the plan does not have"))
    return F
end

"""
`converged.rel_change` (§15.2): `‖O_k − O_{k-1}‖ ≤ tol ‖O_k‖`, the 2-norm
over O's elements, or under an `l1_by` norm `(stride, count)` (D137) the
2-norm over the slices of each slice's 1-norm.
"""
_rel_met(o, oprev, tol, ::Nothing) = sqrt(sum(abs2, o .- oprev)) <= tol * sqrt(sum(abs2, o))
function _rel_met(o, oprev, tol, (stride, count)::Tuple{Int, Int})
    d = zeros(count)
    a = zeros(count)
    for i in eachindex(o)
        b = mod(div(i - 1, stride), count) + 1
        d[b] += abs(o[i] - oprev[i])
        a[b] += abs(o[i])
    end
    return sqrt(sum(abs2, d)) <= tol * sqrt(sum(abs2, a))
end

"""
Whether `m` allows independent blocks to converge separately (spec/methods.md
§15.2, D256): `newton` or `ptc` with `step_scope` `block`, a direct solve
of the blocks (no Krylov step) and the residual test alone.
"""
converges_per_block(m::SolveMethod) =
    m.per_block && m.kind in (:newton, :ptc) && !m.inexact && m.gmres === nothing && m.relchange == 0

# The step control of `ptc.step_limit` (§15.4, D313). Every rule is a
# comparison and a choice over arrays of fixed size.

"""Per unknown, the width of its box; infinite where the box is empty or not finite (such an unknown sets no limit)."""
_box_widths(l, h) = Float64[h[i] - l[i] > 0 ? h[i] - l[i] : Inf for i in eachindex(l)]

"""
Per group, the inverse pseudo-time step with which the flow alone (`s = G/σ`)
moves the unknown it moves farthest by its group's share; 0 for a group whose
free unknowns have no finite box or no rate.
"""
function _limit_sigma!(out, share, width, grp, g, held)
    fill!(out, 0.0)
    for (i, q) in enumerate(grp)
        held[i] || (out[q] = max(out[q], abs(g[i]) / (share[q] * width[i])))
    end
    return out
end

"""
Replace a step that runs against the residual by the flow's own, then shorten
each group's step to its share of the box.
"""
function _limit_step!(s, share, width, grp, g, d, held, σ, along, long)
    fill!(along, 0.0)
    for (i, q) in enumerate(grp)
        along[q] += s[i] * g[i] / d[i]
    end
    fill!(long, 1.0)
    for (i, q) in enumerate(grp)
        σ[q] > 0 && along[q] <= 0 && (s[i] = held[i] ? 0.0 : g[i] / σ[q])
        long[q] = max(long[q], abs(s[i]) / (share[q] * width[i]))
    end
    for (i, q) in enumerate(grp)
        s[i] /= long[q]
    end
    return s
end

"""Halve the share of each group whose residual at the new iterate points back along the step it took."""
function _limit_turn!(share, grp, z, znew, gnew, d, along)
    fill!(along, 0.0)
    for (i, q) in enumerate(grp)
        along[q] += (znew[i] - z[i]) * gnew[i] / d[i]
    end
    for q in eachindex(share)
        along[q] < 0 && (share[q] *= 0.5)
    end
    return share
end

"""
One attempt of a solve from `z0` (§15.2–§15.5); `ω` the under-relaxation,
`p` the parameters (possibly scaled). With `converged.rel_change` the
attempt converges when every criterion given is met; the change is measured
from the previous iterate, so the starting iterate cannot meet it. With
`chord_node`, the solve node's id, the attempt keeps the Jacobians it forms
for the subcycle around it (D310), and starts with those kept when
`start_held`.
"""
function solve_attempt(ops, info::AlgebraicInfo, u, z0, p, t, m::SolveMethod, l, h, ω, d = ones(length(info.dofs)); frelax = Tuple{Int, Float64}[], cells = nothing, last = nothing, evals = SolveEvals(), chord_node = nothing, start_held = true)
    dofs = info.dofs
    F = _frozen(info, m)
    _profile_solve_count(:attempts)
    m.kind === :relax && return relax_attempt(ops, info, F, u, z0, p, t, m, l, h; cells = cells, last = last, evals = evals)
    # The iteration works on the scaled residual D·G (§15.1, D125); the
    # convergence test on the unscaled one. An evaluation at the iterate of
    # the last one takes its values (D245).
    # D256: only the blocks whose unknowns changed are evaluated, when the
    # documents have an evaluation at the blocks' cells.
    bc = converges_per_block(m) && info.independent ? usable_block_cells(info, ops, u, p) : nothing
    G(z) = _scaled_residual(
        bc === nothing ? eval_residual!(evals, ops, dofs, u, z, p, t) :
            eval_block_residual!(evals, bc, info.blocks, ops, dofs, u, z, p, t), d
    )
    conv(z, g) = _ninf(_R(z, g ./ d, l, h))
    active = m.relchange == 0 ? nothing : group_convergence_elements(F, m.relchange)
    jac_observeds(z, x) = m.relchange == 0 ? frozen_values(F, x, p, t) : eval_frozen!(evals, ops, F, dofs, u, z, p, t)
    function O(z)
        values = eval_frozen!(evals, ops, F, dofs, u, z, p, t)[m.relchange]
        # Keep the indexing used by the l1_by norm.
        active === nothing || (values[.!active] .= 0)
        return values
    end
    z = _proj(z0, l, h)
    g = G(z)
    r = _R(z, g, l, h)
    n = _ninf(r)
    isfinite(n) || return z, false, 0
    m.relchange == 0 && conv(z, g) <= m.tol && return z, true, 0
    F !== nothing && m.relchange != 0 && _profile_frozen_eval(evals, z, :start_evaluations)
    o = m.relchange == 0 ? nothing : O(z)
    B = SolveBlocks(info, m)
    # The step's groups (D172): the linsolve's blocks under `step_scope`
    # `block`, else one group of every unknown.
    grp = m.per_block ? Int[B.of[i][1] for i in eachindex(z)] : ones(Int, length(z))
    ng = m.per_block ? length(B.blocks) : 1
    function gmax(v)
        out = zeros(ng)
        for i in eachindex(v)
            out[grp[i]] = max(out[grp[i]], abs(v[i]))
        end
        return out
    end
    function half_sq(v)
        m.per_block || return [0.5 * sum(abs2, v)]
        out = zeros(ng)
        for i in eachindex(v)
            out[grp[i]] += v[i] * v[i]
        end
        return 0.5 .* out
    end
    δ = fill(m.dt0, ng)
    # ptc.step_limit (D313): per group, the share of its box a step may move
    # an unknown.
    limited = m.kind === :ptc && m.step_limit > 0
    limit = limited ? zeros(ng) : ()
    if limited
        share = fill(m.step_limit, ng)
        width = _box_widths(l, h)
        along, long = zeros(ng), zeros(ng)
        m.per_block && (shifts = similar(z))
    end
    nr_prev, η_prev = nothing, 0.5
    obar = nothing
    # newton.chord (D220): the last formed Jacobian (scaled), and whether
    # this iteration forms a new one.
    chord = m.chord !== :off && m.kind === :newton
    # A direct solve places each entry by its position; a Krylov step sums
    # them in the table's order, which its size changes.
    any_order = m.gmres === nothing && !m.inexact
    kept = nothing
    fresh = true
    # D256: a block can stop independently only when its residual reads
    # its own block, including in branch conditions.
    blockwise = converges_per_block(m) && ng > 1 && info.independent
    gconv(z, g) = gmax(_R(z, g ./ d, l, h))
    on = blockwise ? gconv(z, g) .> m.tol : trues(ng)
    # The projected iterate after the step `s`, unknown `i`'s by the length `len(i)`.
    trial(len, z, s) = _trial_iterate(len, z, s, on, grp, l, h)
    fresh_b = trues(ng)
    # D310: the Jacobians the subcycle holds, scaled by this solve's `d`.
    held_blocks = chord && chord_node !== nothing && start_held ? held_chords(chord_node, blockwise ? ng : 1) : nothing
    if held_blocks !== nothing
        for (b, J) in enumerate(held_blocks)
            J === nothing && continue
            blockwise && !on[b] && continue
            kept === nothing && (kept = empty(J))
            for (rc, v) in J
                kept[rc] = v * d[rc[1]]
            end
            blockwise ? (fresh_b[b] = false) : (fresh = false)
        end
    end
    for k in 1:m.maxiter
        _profile_solve_count(:iterations)
        blockwise && _profile_solve_count(:blocks_iterated, count(on))
        # underrelax_frozen (D139): the picard step solves the frozen system
        # at Ō_k = ω O(z_k) + (1 − ω) Ō_{k−1} (Ō_1 = O(z_1)), its residual
        # G + (J(Ō_k) − J(O)) z, exact when the residual is affine in the
        # unknowns with the frozen observeds held.
        gk, rk = g, r
        if m.kind === :picard && !isempty(frelax)
            prev_obar = obar
            A, Ao, obar = let z = z
                with_z(u, dofs, z) do x
                    ov = jac_observeds(z, x)
                    ob = deepcopy(ov)
                    if prev_obar !== nothing
                        for (i, w) in frelax
                            ob[i] = w .* ov[i] .+ (1 - w) .* prev_obar[i]
                        end
                    end
                    frozen_jacobian(F, x, length(z), p, t; vals = ob), frozen_jacobian(F, x, length(z), p, t; vals = ov), ob
                end
            end
            _profile_solve_count(:jacobians, 2)
            sh = zeros(length(z))
            for ((rw, c), v) in A
                sh[rw] += v * z[c]
            end
            for ((rw, c), v) in Ao
                sh[rw] -= v * z[c]
            end
            gk = g .+ d .* sh
            rk = _R(z, gk, l, h)
        elseif blockwise
            # D256: the Jacobian rows of the blocks still iterating that form
            # one; every other block keeps its rows, which no step reads once
            # it has converged.
            need = Bool[on[b] && (!chord || fresh_b[b]) for b in 1:ng]
            if any(need)
                _profile_solve_count(:jacobians)
                formed = bc === nothing ? residual_jacobian(ops, dofs, u, z, p, t) :
                    block_residual_jacobian(bc, info.blocks, findall(need), ops, dofs, u, z, p, t; any_order)
                bc === nothing && filter!(e -> need[grp[e[1][1]]], formed)
                chord && chord_node !== nothing && keep_chords!(chord_node, grp, need, formed)
                for (rc, v) in formed
                    formed[rc] = v * d[rc[1]]
                end
                if chord && kept !== nothing
                    filter!(e -> !need[grp[e[1][1]]] && on[grp[e[1][1]]], kept)
                    merge!(kept, formed)
                else
                    kept = formed
                end
            end
            A = kept
        elseif chord && !fresh
            # A copy: a Krylov step removes the held rows' entries from A.
            A = copy(kept)
        else
            _profile_solve_count(:jacobians)
            if m.kind === :picard
                A = let z = z
                    with_z(u, dofs, z) do x
                        frozen_jacobian(F, x, length(z), p, t; vals = jac_observeds(z, x))
                    end
                end
            else
                A = residual_jacobian(ops, dofs, u, z, p, t)
            end
        end
        if !blockwise && (!chord || fresh)
            chord && chord_node !== nothing && keep_chords!(chord_node, ones(Int, length(z)), trues(1), A)
            for (rc, v) in A
                A[rc] = v * d[rc[1]]
            end
            chord && (kept = copy(A))
        end
        if m.kind === :ptc
            # A component held at a bound by an outward rate does not move (§15.4).
            held = _rate_held(z, g, l, h)
            b = copy(g)
            b[held] .= 0.0
            # D313: under step_limit a group with a finite box takes its σ
            # from the limit, not from δ.
            if limited
                _limit_sigma!(limit, share, width, grp, g, held)
                if m.per_block
                    for (i, q) in enumerate(grp)
                        shifts[i] = limit[q] > 0 ? limit[q] : 1 / δ[q]
                    end
                    σ = shifts
                else
                    σ = limit[1] > 0 ? limit[1] : 1 / δ[1]
                end
            else
                σ = m.per_block ? Float64[1 / δ[q] for q in grp] : 1 / δ[1]
            end
            mask = blockwise ? on : nothing
            s = m.gmres === nothing ? _linsolve(A, σ, held, b, B, m.pivot; limit, on = mask) : _gmres(A, σ, held, b, m.gmres, m.gmres.rtol)
            s === nothing && return z, false, k
            # A step that is not finite (a NaN or infinite Jacobian entry)
            # fails the attempt (§15.7).
            all(isfinite, s) || return z, false, k
            # A held component takes s_i = 0 exactly (D225): the pivoted,
            # row-scaled LU leaves a roundoff step on its identity row.
            s[held] .= 0.0
            limited && _limit_step!(s, share, width, grp, g, d, held, limit, along, long)
            znew = trial(i -> ω, z, s)
            gnew = G(znew)
            if blockwise
                # D256: a stopped block keeps its values.
                kept_g = .!on[grp]
                gnew[kept_g] .= g[kept_g]
            end
            rnew = _R(znew, gnew, l, h)
            nnew = _ninf(rnew)
            isfinite(nnew) || return z, false, k
            limited && _limit_turn!(share, grp, z, znew, gnew, d, along)
            # Each group's step grows with its own residual (D172).
            go, gn = gmax(r), gmax(rnew)
            for k in 1:ng
                on[k] || continue
                # Keep the shift for a zero-residual block while other blocks iterate.
                m.per_block && isinf(m.growth) && gn[k] == 0 && continue
                δ[k] *= gn[k] == 0 ? m.growth : min(m.growth, go[k] / gn[k])
                # D234: the step never falls below dt_min.
                δ[k] = max(δ[k], m.dt_min)
            end
            z, g, r, n = znew, gnew, rnew, nnew
        else
            # The generalized Jacobian of R (§15.3): an identity row where
            # `mid` takes a bound, else -G_z's row.
            held = _bound_held(z, gk, l, h)
            b = -rk
            # D235: (D + σI) s = -R on the free rows, σ tied to the residual;
            # 0 without newton.shift.
            σ, fallback = m.shift === nothing ? (0.0, ()) : _shift_sigma(m.shift, rk, l, h, B, m.gmres === nothing)
            η = if m.inexact
                # Newton–Krylov with Eisenstat–Walker forcing (§15.3, D126).
                nr = _norm2(rk)
                η = _forcing(nr, nr_prev, η_prev)
                nr_prev, η_prev = nr, η
                η
            else
                m.gmres === nothing ? nothing : m.gmres.rtol
            end
            skip_zero_rhs = m.block && m.shift !== nothing
            mask = blockwise ? on : nothing
            s = if η === nothing
                _linsolve(A, σ, held, b, B, m.pivot; skip_zero_rhs, fallback, on = mask)
            else
                rhs = _held_krylov_rhs!(A, held, b)
                all(isfinite, rhs) || return z, false, k
                m.gmres === nothing ?
                    _krylov_step(A, held, rhs, B, m, η * _norm2(b)) :
                    _gmres(A, σ, held, rhs, m.gmres, η, b)
            end
            s === nothing && return z, false, k
            all(isfinite, s) || return z, false, k
            # A held row is the identity's: s_i = -R_i exactly (D225).
            correct = blockwise ? held .& on[grp] : held
            s[correct] .= b[correct]
            s .*= ω
            # Each group's step length (D172): the first of 1, 1/2, …, 2^-10
            # that decreases its own merit, else the first of the step's
            # breakpoints that does (D271), else 2^-10.
            α = ones(ng)
            minimum_eval = nothing
            if m.linesearch === :backtracking
                φ = half_sq(r)
                # D256: a block that has converged takes no trial.
                done = .!on
                step = s
                trials = 11
                for j in 0:(2 * trials - 1)
                    if j == trials
                        retry = false
                        for (k, shift) in enumerate(fallback)
                            P = B.blocks[k]
                            if !iszero(shift) && iszero(σ[first(P)]) && !done[m.per_block ? k : 1]
                                σ[P] .= shift
                                retry = true
                            end
                        end
                        retry || break
                        shifted = _linsolve(A, σ, held, b, B, m.pivot; skip_zero_rhs, on = mask)
                        shifted !== nothing && all(isfinite, shifted) || break
                        shifted[correct] .= b[correct]
                        shifted .*= ω
                        accepted = done[grp]
                        shifted[accepted] .= s[accepted]
                        step = shifted
                    end
                    a = 2.0^-(j % trials)
                    zt = trial(i -> done[grp[i]] ? α[grp[i]] : a, z, step)
                    gt = G(zt)
                    if j == trials - 1
                        minimum_eval = (evals.z, evals.g, evals.vals)
                    end
                    if blockwise
                        decided = done[grp]
                        gt[decided] .= g[decided]
                    end
                    pt = half_sq(_R(zt, gt, l, h))
                    for k in 1:ng
                        if !done[k] && pt[k] <= (1 - 1.0e-4 * a) * φ[k]
                            α[k] = a
                            done[k] = true
                        end
                    end
                    all(done) && break
                end
                if step !== s
                    accepted = done[grp]
                    s[accepted] .= step[accepted]
                end
                if !all(done)
                    # D271: a group the ladder left undecided tries the
                    # breakpoints of its projected path Π(z + α s): the lengths α
                    # in (2^-10, 1) at which a free unknown reaches its bound
                    # along s, nearest first, at most `trials` of them, each by
                    # the ladder's test. A group the ladder decided takes no
                    # trial, so its iterates are unchanged.
                    smallest = 2.0^-(trials - 1)
                    breaks = [Float64[] for _ in 1:ng]
                    for i in eachindex(z)
                        (done[grp[i]] || held[i] || s[i] == 0) && continue
                        a = s[i] > 0 ? (h[i] - z[i]) / s[i] : (l[i] - z[i]) / s[i]
                        smallest < a < 1 || continue
                        v = breaks[grp[i]]
                        j = searchsortedfirst(v, a)
                        (j > trials || (j <= length(v) && v[j] == a)) && continue
                        length(v) == trials && pop!(v)
                        insert!(v, j, a)
                    end
                    for j in 1:trials
                        trying = Bool[!done[k] && j <= length(breaks[k]) for k in 1:ng]
                        any(trying) || break
                        zt = trial(i -> done[grp[i]] ? α[grp[i]] : trying[grp[i]] ? breaks[grp[i]][j] : 0.0, z, s)
                        gt = G(zt)
                        if blockwise
                            idle = .!trying[grp]
                            gt[idle] .= g[idle]
                        end
                        pt = half_sq(_R(zt, gt, l, h))
                        for k in 1:ng
                            if trying[k] && pt[k] <= (1 - 1.0e-4 * breaks[k][j]) * φ[k]
                                α[k] = breaks[k][j]
                                done[k] = true
                            end
                        end
                    end
                    α[.!done] .= smallest
                end
            end
            z = trial(i -> α[grp[i]], z, s)
            nb_prev = blockwise ? gmax(r) : nothing
            # D245: reuse a trial's G at the iterate it evaluated.
            if minimum_eval !== nothing && !_evals_at(evals, z) && _same_values(minimum_eval[1], z)
                evals.z, evals.g, evals.vals = minimum_eval
            end
            gz = G(z)
            if blockwise
                # D256: a stopped block keeps its values.
                stopped = .!on[grp]
                gz[stopped] .= g[stopped]
            end
            g = gz
            r = _R(z, g, l, h)
            n_prev = n
            n = _ninf(r)
            isfinite(n) || return z, false, k
            # D220: a new Jacobian after a cut step, a residual that did not
            # halve, or a change of the rows held at bounds (the free rows'
            # submatrix of the kept Jacobian can be singular there).
            if blockwise
                # D256: each block's own step length, contraction and held rows.
                nb = gmax(r)
                moved = falses(ng)
                for i in eachindex(z)
                    held[i] != _takes_bound(z, g, l, h, i) && (moved[grp[i]] = true)
                end
                for b in 1:ng
                    fresh_b[b] = chord && on[b] && (α[b] != 1.0 || nb[b] > CHORD_RATE * nb_prev[b] || moved[b])
                end
            else
                fresh = chord && (
                    any(!=(1.0), α) || !(n <= CHORD_RATE * n_prev) ||
                        _bound_held_changed(held, z, g, l, h)
                )
            end
        end
        if blockwise
            # D256: each block's own test; the attempt converges when every
            # block has.
            on .&= gconv(z, g) .> m.tol
            any(on) || return z, true, k
        elseif m.relchange == 0
            conv(z, g) <= m.tol && return z, true, k
        else
            onew = O(z)
            met = conv(z, g) <= m.tol && _rel_met(onew, o, m.rctol, m.rcnorm)
            o = onew
            met && return z, true, k
        end
    end
    return z, false, m.maxiter
end

"""
Per DOF of `info`, the frozen observed and element a `relax` part names for
its unknown (§15.9), `nothing` where the part names none. Computed once per
operator, frozen documents and part.
"""
function _relax_slots(info::AlgebraicInfo, F::FrozenDocs, part::AbstractDict)
    m = info.memo::InfoMemo
    return lock(m.lock) do
        # Kept by the two vectors of `F` the table reads: an `IdDict` keyed
        # by `F` itself would hash it, walking its documents' programs, at
        # every relax attempt.
        byF = get!(() -> Dict{Any, RelaxSlotTable}(), m.relax, (F.names, F.fdofs))
        get!(byF, part) do
            _relax_slots_uncached(info, F, part)
        end
    end
end

function _relax_slots_uncached(info::AlgebraicInfo, F::FrozenDocs, part::AbstractDict)
    eo = element_offsets(info)
    out = RelaxSlotTable()
    for (i, z) in enumerate(info.names)
        o = get(part, z, nothing)
        if o === nothing
            push!(out, nothing)
            continue
        end
        k = findfirst(==(o), F.names)
        k === nothing && throw(ConfigError("solve: the relax observed $o is not among the operator's frozen observeds (spec/plan.md §6.5)"))
        count = element_count(info, z)
        n = length(F.fdofs[k])
        (n == 1 || n == count) ||
            throw(ConfigError("solve: the relax observed $o of $z has $n elements, expected 1 or $count"))
        push!(out, (k, n == 1 ? 1 : eo[i] + 1))
    end
    return out
end

"""The active cells in `buf`, or `nothing` when every cell is active."""
function _relax_active_cells!(buf, on::BitVector)
    all(on) && return nothing
    empty!(buf)
    c = findnext(on, 1)
    while c !== nothing
        push!(buf, c)
        c = findnext(on, c + 1)
    end
    return buf
end

"""
One `relax` attempt (spec/methods.md §15.9, D173): MOSAIC's mesa_ptc. Every
pass evaluates the rate G and the relax observeds at the iterate, sets the
snapped elements to their lower bound, stops the blocks whose stop observed is
nonzero or whose measure is within `converged.residual`, and steps each
element of the others by a fraction of its capacity, the fraction adapted
from the measure's last two values. With an evaluation at cells (`cells`, a
[`RelaxCells`](@ref), D190) a pass evaluates the documents only at the cells
of the blocks still taking passes, to the same values. A pass evaluates the
frozen residual document once when it gives the residual (D245).
"""
function relax_attempt(ops, info::AlgebraicInfo, F, u, z0, p, t, m::SolveMethod, l, h; cells = nothing, last = nothing, evals = SolveEvals())
    dofs = info.dofs
    nz = length(z0)
    z = _proj(z0, l, h)
    _profile_frozen_eval(evals, z, :start_evaluations)
    # Step 1 of the first pass, over the whole domain: the invocation's
    # evaluation at the warm start when the projection changed nothing.
    vals, g = eval_both!(evals, ops, F, dofs, u, z, p, t)
    # D221: the frozen observed of each `last_pass` target, and the iterate
    # each block's last pass started from (before its snaps).
    reported = Int[]
    for (_, o) in m.relax["last_pass"]
        k = findfirst(==(o), F.names)
        k === nothing && throw(ConfigError("solve: the relax last_pass observed $o is not among the operator's frozen observeds (spec/plan.md §6.5)"))
        push!(reported, k)
    end
    zstart = copy(z)
    cap = _relax_slots(info, F, m.relax["capacity"])
    meas = _relax_slots(info, F, m.relax["measure"])
    snap = _relax_slots(info, F, m.relax["snap"])
    stop = _relax_slots(info, F, m.relax["stop"])
    tol = isfinite(m.tol) ? m.tol : 0.0
    B = SolveBlocks(info, m)
    stopped = falses(length(B.blocks))
    # D245: step 1's values at each cell are those at the start of its
    # block's last pass when every cell holds one block's elements (or there
    # is one block), so they serve the `last_pass` observeds.
    one_block_per_cell = if cells === nothing
        length(B.blocks) == 1
    else
        block_of = zeros(Int, size(cells.cells, 2))
        all(eachindex(cells.cell_of)) do i
            c, b = cells.cell_of[i], B.of[i][1]
            block_of[c] == 0 && (block_of[c] = b)
            block_of[c] == b
        end
    end
    both_at_cells = cells !== nothing && cells.rcp === nothing
    φold = zeros(nz)
    # The pass's rate and measure, written in place at each pass.
    rate = zeros(nz)
    φ = zeros(nz)
    act_buf = Int[]
    aold = zeros(nz)
    # Outside an owned state, reuse one copy across partial-cell passes.
    xz = nothing
    on = cells === nothing ? nothing : falses(size(cells.cells, 2))
    # The cells in which a pass snaps an unknown: elsewhere the snapped iterate
    # is step 1's, and so are its observeds.
    hit = cells === nothing ? nothing : falses(size(cells.cells, 2))
    hit_buf = Int[]
    cell_vals = nothing
    for k in 1:m.maxiter
        _profile_solve_count(:iterations)
        _profile_solve_count(:blocks_iterated, count(!, stopped))
        # D190: a pass evaluates the documents at the cells of the blocks
        # still taking passes, when that is not every cell; a stopped block's
        # values are never read again.
        act = nothing
        if cells !== nothing
            fill!(on, false)
            for i in 1:nz
                stopped[B.of[i][1]] || (on[cells.cell_of[i]] = true)
            end
            act = _relax_active_cells!(act_buf, on)
        end
        if act === nothing
            k > 1 && ((vals, g) = eval_both!(evals, ops, F, dofs, u, z, p, t))
        else
            xz === nothing && !_state_owned(u) && (xz = Float64.(u))
            let g = g, vals = vals, act = act
                with_z(u, dofs, z; scratch = xz) do x
                    if both_at_cells
                        relax_both!(g, vals, cells, x, p, t, act)
                    else
                        k > 1 && relax_frozen!(vals, cells, x, p, t, act)
                        relax_residual!(g, cells, x, p, t, act)
                    end
                end
            end
        end
        # The rate: G, zero where it points out of the box at a bound.
        _relax_rate!(rate, φ, z, l, h, g, vals, meas)
        all(i -> stopped[B.of[i][1]] || (isfinite(rate[i]) && isfinite(φ[i])), 1:nz) ||
            return z, false, k
        for i in 1:nz
            stopped[B.of[i][1]] || (zstart[i] = z[i])
        end
        hit === nothing || fill!(hit, false)
        snapped = _relax_snap!(z, rate, φ, l, vals, snap, stopped, B.of, hit, cells)
        # The capacity and stop observeds at the snapped iterate.
        cs = vals
        if snapped
            at = cells === nothing ? nothing : _relax_active_cells!(hit_buf, hit)
            if at === nothing
                cs = eval_frozen!(evals, ops, F, dofs, u, z, p, t; observeds_only = true)
            else
                cell_vals === nothing && (cell_vals = map(similar, vals))
                cs = (; vals, cell_vals, hit, cells)
                xz === nothing && !_state_owned(u) && (xz = Float64.(u))
                let svals = cell_vals
                    with_z(u, dofs, z; scratch = xz) do x
                        relax_frozen!(svals, cells, x, p, t, at)
                    end
                end
            end
        end
        _relax_stop!(stopped, B.blocks, cs, stop, φ, tol)
        if all(stopped)
            _relax_report!(last, reported, evals, ops, F, dofs, u, vals, zstart, p, t, one_block_per_cell)
            return z, true, k
        end
        _relax_steps!(z, φ, φold, aold, rate, l, h, cs, cap, stopped, B.of, k) || return z, false, k
    end
    m.accept && _relax_report!(last, reported, evals, ops, F, dofs, u, vals, zstart, p, t, one_block_per_cell)
    return z, m.accept, m.maxiter
end

# A relax pass's loops over the unknowns, behind function barriers: the
# observeds `vals` come from an evaluation whose type is not inferred.

# The value of a relax part's observed slot `s` among `vals`, or `nothing`.
_slot_value(vals, s) = s === nothing ? nothing : vals[s[1]][s[2]]

# The rate (G, zero where it points out of the box at a bound) and the measure.
function _relax_rate!(rate, φ, z, l, h, g, vals, meas)
    for i in eachindex(rate)
        rate[i] = ((z[i] <= l[i] && g[i] < 0) || (z[i] >= h[i] && g[i] > 0)) ? 0.0 : g[i]
        v = _slot_value(vals, meas[i])
        φ[i] = v === nothing ? rate[i] : v
    end
    return nothing
end

# The snaps of the blocks still taking passes; whether any unknown snapped, and
# with cells, in `hit`, the cells they are in.
function _relax_snap!(z, rate, φ, l, vals, snap, stopped, of, hit, cells)
    snapped = false
    for i in eachindex(z)
        stopped[of[i][1]] && continue
        v = _slot_value(vals, snap[i])
        if v !== nothing && v != 0 && z[i] > l[i]
            z[i] = l[i]
            rate[i] = 0.0
            φ[i] = 0.0
            snapped = true
            hit === nothing || (hit[cells.cell_of[i]] = true)
        end
    end
    return snapped
end

# Only hit cells have fresh values in the partial evaluation buffer.
_relax_values(cs, i) = cs
_relax_values(cs::NamedTuple, i) = cs.hit[cs.cells.cell_of[i]] ? cs.cell_vals : cs.vals

# Stop active blocks on a nonzero stop observed or convergence of every measure.
function _relax_stop!(stopped, blocks, cs, stop, φ, tol)
    for (b, blk) in enumerate(blocks)
        stopped[b] && continue
        halt = _relax_halts(cs, stop, blk)
        (halt || all(i -> abs(φ[i]) <= tol, blk)) && (stopped[b] = true)
    end
    return nothing
end

# Whether a stop observed of block `blk` is nonzero.
function _relax_halts(cs, stop, blk)
    for i in blk
        v = _slot_value(_relax_values(cs, i), stop[i])
        v !== nothing && v != 0 && return true
    end
    return false
end

# The pass's step of each unknown of the blocks still taking passes; false
# when a step is not finite.
function _relax_steps!(z, φ, φold, aold, rate, l, h, cs, cap, stopped, of, k)
    for i in eachindex(z)
        stopped[of[i][1]] && continue
        # The step fraction from the measure's last two values.
        ph = φ[i]
        bar = (k > 1 && ph * φold[i] > 0) ? (abs(ph) - abs(φold[i])) / aold[i] : 0.0
        α = bar < 0 ? min(3.0 * exp(max(bar, -10.0)) * abs(ph), 0.9) :
            bar > 0 ? min(abs(ph), 0.5) : min(abs(ph) / 3.0, 0.5)
        φold[i] = ph
        aold[i] = α
        fi = rate[i]
        c = _slot_value(_relax_values(cs, i), cap[i])
        step = if fi > 0
            τ = c / fi
            τ == 0 ? 0.0 : α * τ * fi
        elseif fi < 0
            τp = -c / fi
            τd = -(z[i] - l[i]) / fi
            (τp == 0 ? α * τd : α * min(τp, τd)) * fi
        else
            0.0
        end
        isfinite(step) || return false
        z[i] = min(max(z[i] + step, l[i]), h[i])
    end
    return true
end

"""
D221: the `last_pass` observeds (frozen observeds `reported`) at the state
whose unknowns are `zstart`, the iterate each block's last pass started from,
into `last`. With one block per cell (or one block) they are step 1's values
of each block's last pass, `vals` (D245); otherwise one more evaluation of the
frozen documents.
"""
function _relax_report!(last, reported, evals, ops, F, dofs, u, vals, zstart, p, t, one_block_per_cell)
    (last === nothing || isempty(reported)) && return nothing
    one_block_per_cell || _profile_frozen_eval(evals, zstart, :observed_evaluations)
    empty!(last)
    vv = one_block_per_cell ? vals : eval_frozen!(evals, ops, F, dofs, u, zstart, p, t)
    for k in reported
        push!(last, copy(vv[k]))
    end
    return nothing
end

"""
    with_invariants(f, ops, info, u, p, t)

`f()` with the invariant values of the operators `ops` (spec/plan.md §6.13,
D251) evaluated once, at the solve's state `u`, parameters `p` and time `t`,
and given to their residual and frozen residual documents for every
evaluation `f` makes (spec/operator-interface.md §8.8).
"""
function with_invariants(f, ops, info::AlgebraicInfo, u, p, t)
    invs = InvariantDoc[]
    reads(d) = d isa PlanDocument && d.handed !== nothing ? (x.source for x in d.handed if x.source isa InvariantDoc) : ()
    for op in ops
        op isa PlannedOperator && append!(invs, reads(op.rhs))
    end
    F = info.frozen
    F isa FrozenDocs && append!(invs, reads(F.resid))
    isempty(invs) && return f()
    outer = get(task_local_storage(), :esi_invariant_values, nothing)
    scope = outer === nothing ? IdDict{Any, Any}() : copy(outer)
    for inv in unique(invs)
        inv.F === nothing && throw(ConfigError("the invariant document of '$(inv.op)' is evaluated before it is bound"))
        inv.evaluations += 1
        fs = _doc_forcing(inv, inv.F.observeds, inv.fs, t)
        # D269: at a group's cells when every reader has a cell program over
        # its sets, over the whole domain otherwise.
        whole = get(task_local_storage(), :esi_group_cells, nothing) !== nothing &&
            !all(r -> group_cell_program(r) !== nothing, inv.readers)
        scope[inv] = if whole
            task_local_storage(() -> frozen_values(inv.F, u, p, t, fs), :esi_group_cells, nothing)
        else
            handed_values(inv.F, u, p, t, fs)
        end
    end
    return task_local_storage(f, :esi_invariant_values, scope)
end

"""
    run_solve(ops, info, u, p, t, m, warm, initial, pnames) -> SolveOutcome

A solve with its `recover` ladder (§15.7) and, at convergence, the active set
(spec/run-config.md §4.10): a component at a bound is set to it exactly.
`warm` is the starting iterate; `initial` the model's initial value of the
unknowns (`revert_warm_start`).
"""
function run_solve(ops, info::AlgebraicInfo, u, p, t, m::SolveMethod, warm, initial, pnames; id = "", cells = nothing, take = nothing)
    return with_invariants(ops, info, u, p, t) do
        _run_solve(ops, info, u, p, t, m, warm, initial, pnames; id, cells, take)
    end
end

function _run_solve(ops, info::AlgebraicInfo, u, p, t, m::SolveMethod, warm, initial, pnames; id = "", cells = nothing, take = nothing)
    # Referenced bounds and scales are evaluated once per invocation (D125),
    # and again from the scaled parameters after a scale_param action (§15.7).
    # D245: the invocation's whole-domain evaluations; the one at the warm
    # start serves an attempt's first iterate when projecting it onto the box
    # changes nothing.
    # A relax node in a group takes its own elements of the frozen observeds.
    evals = SolveEvals(take)
    function box(pv)
        # Names of its own: one it shared with the solve would be boxed.
        info.frozen === nothing || _profile_frozen_eval(evals, warm, :start_evaluations)
        obs = box_observeds(evals, ops, info, m, u, warm, pv, t)
        lo, hi = bound_values(info, pv, obs)
        crossed = findfirst(i -> lo[i] > hi[i], eachindex(lo))
        scale = scale_values(info, m, pv, pnames, obs, id)
        crossed === nothing || throw(
            ConfigError("solve: the lower bound of $(info.names[crossed]) exceeds its upper bound")
        )
        if m.kind === :relax
            snap = m.relax["snap"]
            bad = findfirst(i -> haskey(snap, info.names[i]) && !isfinite(lo[i]), eachindex(lo))
            bad === nothing || throw(
                RunFailure("SolveFailure", "solve node $id: relax.snap requires a finite lower bound for $(info.names[bad])")
            )
        end
        return lo, hi, scale
    end
    l, h, d = box(p)
    actions = String[]
    last = AbstractVector{Float64}[]
    chord_node = m.chord === :subcycle ? String(id) : nothing
    z, ok, it = solve_attempt(ops, info, u, warm, p, t, m, l, h, 1.0, d; cells = cells, last = last, evals = evals, chord_node)
    if !ok && chord_node !== nothing && (k = _current_chords()) !== nothing && any(!isnothing, get(k.at, chord_node, ()))
        # D310: an attempt that failed on a kept Jacobian is taken once more
        # with its own, before any recover step.
        z, ok, it = solve_attempt(ops, info, u, warm, p, t, m, l, h, 1.0, d; cells = cells, last = last, evals = evals, chord_node, start_held = false)
    end
    # The parameters of the recovery's attempts: `p` until a `scale_param`
    # action changes one, in a vector of its own.
    pp = p
    scaled = Dict{Int, Int}()
    for a in m.recover
        ok && break
        if a isa AbstractDict && haskey(a, "underrelax")
            push!(actions, "underrelax")
            z, ok, it = solve_attempt(ops, info, u, warm, pp, t, m, l, h, Float64(a["underrelax"]), d; cells = cells, last = last, evals = evals)
        elseif a isa AbstractDict && haskey(a, "underrelax_frozen")
            names = info.frozen === nothing ? String[] : info.frozen.names
            fr = Tuple{Int, Float64}[]
            for (o, w) in a["underrelax_frozen"]
                i = findfirst(==(String(o)), names)
                i === nothing && throw(ConfigError("solve: recover underrelax_frozen $o is not a frozen observed"))
                w isa Real && 0 < w < 1 ||
                    throw(ConfigError("solve: recover underrelax_frozen $o: factor $w is not a number strictly between 0 and 1"))
                push!(fr, (i, Float64(w)))
            end
            push!(actions, "underrelax_frozen")
            z, ok, it = solve_attempt(ops, info, u, warm, pp, t, m, l, h, 1.0, d; frelax = fr, cells = cells, last = last, evals = evals)
        elseif a isa AbstractDict && haskey(a, "scale_param")
            i = findfirst(==(String(a["scale_param"])), pnames)
            i === nothing && throw(ConfigError("solve: recover scale_param $(a["scale_param"]) is not a scalar parameter"))
            for _ in 1:Int(get(a, "max", 1))
                ok && break
                previous = pp[i]
                # A new vector: nothing writes into one the solve has
                # evaluated documents at (D261).
                pp = copy(pp)
                pp[i] *= Float64(a["by"])
                isequal(previous, pp[i]) || (evals.z = nothing)
                l, h, d = box(pp)
                push!(actions, "scale_param")
                z, ok, it = solve_attempt(ops, info, u, warm, pp, t, m, l, h, 1.0, d; cells = cells, last = last, evals = evals)
            end
        elseif a == "revert_warm_start" || (a isa AbstractDict && haskey(a, "revert_warm_start"))
            push!(actions, "revert_warm_start")
            z, ok, it = solve_attempt(ops, info, u, initial, pp, t, m, l, h, 1.0, d; cells = cells, last = last, evals = evals)
        elseif a isa AbstractDict && haskey(a, "method")
            # An attempt with another method from the warm start (D125).
            push!(actions, "method")
            evals_whole!(evals)
            z, ok, it = solve_attempt(ops, info, u, warm, pp, t, recover_method(m, a["method"]), l, h, 1.0, d; cells = cells, last = last, evals = evals)
        end
    end
    # D221: a `recover` attempt by another method has no passes; its
    # `last_pass` observeds are at its solution.
    if ok && isempty(last) && m.kind === :relax && !isempty(m.relax["last_pass"])
        F = _frozen(info, m)
        _profile_frozen_eval(evals, z, :observed_evaluations)
        vals = eval_frozen!(evals, ops, F, info.dofs, u, z, pp, t)
        for (_, o) in m.relax["last_pass"]
            k = findfirst(==(o), F.names)
            k === nothing && throw(ConfigError("solve: the relax last_pass observed $o is not among the operator's frozen observeds (spec/plan.md §6.5)"))
            push!(last, copy(vals[k]))
        end
    end
    lower, upper, degenerate = Int[], Int[], Int[]
    if ok && m.kind === :relax
        _relax_active!(lower, upper, z, l, h)
    elseif ok
        # D245: G at the solution is the attempt's last evaluation.
        g = eval_residual!(evals, ops, info.dofs, u, z, pp, t)
        _take_bounds!(lower, upper, degenerate, z, g, l, h, isfinite(m.tol) ? m.tol : 0.0)
    end
    return SolveOutcome(z, ok, it, actions, lower, upper, degenerate, ok ? last : Vector{Float64}[])
end

# A relax iterate is not moved: its active set is the elements at a bound,
# none degenerate (§15.9).
function _relax_active!(lower, upper, z, l, h)
    for i in eachindex(z)
        if isfinite(l[i]) && z[i] <= l[i]
            push!(lower, i)
        elseif isfinite(h[i]) && z[i] >= h[i]
            push!(upper, i)
        end
    end
    return nothing
end

# The active set of another method's solution; a component at a bound is set to it.
function _take_bounds!(lower, upper, degenerate, z, g, l, h, ε)
    for i in eachindex(z)
        (isfinite(l[i]) || isfinite(h[i])) || continue
        atl = isfinite(l[i]) && (z[i] + g[i] <= l[i] || (z[i] - l[i] <= ε && abs(g[i]) <= ε))
        atu = !atl && isfinite(h[i]) && (z[i] + g[i] >= h[i] || (h[i] - z[i] <= ε && abs(g[i]) <= ε))
        if atl
            z[i] = l[i]; push!(lower, i)
        elseif atu
            z[i] = h[i]; push!(upper, i)
        end
        (atl || atu) && abs(g[i]) <= ε && push!(degenerate, i)
    end
    return nothing
end

# ---------------------------------------------------------------------------
# The schedule node and its tape record (spec/tape.md §2)

"""A `solve` node (spec/run-config.md §4.10)."""
struct SolveNode <: Node
    id::String
    opname::String
    ops::Vector{AbstractOperator}
    info::AlgebraicInfo
    method::SolveMethod
    warm_start::Symbol
    # A relax node's evaluation at cells (D190), a `RelaxCells`; `nothing`
    # evaluates its documents over the whole domain.
    cells::Any
    # Frozen elements used by a grouped relaxation, even without cell programs.
    take::Base.RefValue{Union{Nothing, TakenElements}}
    # A relax method's `last_pass` targets (D221), in its order: each
    # target's element count and the (1-based element, model DOF) pairs the
    # node writes, at a subcycle's group (D196) only the group's.
    last_pass::Vector{Tuple{Int, Vector{Tuple{Int, Int}}}}
end
SolveNode(id, opname, ops, info, method, warm_start) = SolveNode(id, opname, ops, info, method, warm_start, nothing)
SolveNode(id, opname, ops, info, method, warm_start, cells) =
    SolveNode(id, opname, ops, info, method, warm_start, cells, Ref{Union{Nothing, TakenElements}}(nothing), Tuple{Int, Vector{Tuple{Int, Int}}}[])
children(::SolveNode) = Node[]
nodekind(::SolveNode) = "solve"

"""A `solve` invocation: the converged unknowns, iterations, recover actions and the active set per bounded unknown (positions into its elements)."""
struct SolveRecord <: TapeRecord
    path::String
    t::Float64
    dt::Float64
    z::Vector{Float64}
    iterations::Int
    recover::Vector{String}
    active::Dict{String, NTuple{3, Vector{Int}}}
    # A relax method's `last_pass` observeds (D221): each target's observed at
    # the elements the node sets (in a subcycle's group the group's, else
    # all), in the targets' code-point order.
    last_pass::Vector{Float64}
end
SolveRecord(path, t, dt, z, iterations, recover, active) =
    SolveRecord(path, t, dt, z, iterations, recover, active, Float64[])

stamp_dt(r::SolveRecord, dt) = SolveRecord(r.path, r.t, dt, r.z, r.iterations, r.recover, r.active, r.last_pass)

function build_solve(spec::AbstractDict, prob::ToyProblem, id::String)
    name = String(spec["solve"])
    haskey(prob.operators, name) || throw(ConfigError("solve node $id names '$name', which $(prob.name) does not define"))
    info = get(prob.algebraic, name, nothing)
    info === nothing && throw(ConfigError("solve node $id: '$name' is not an algebraic operator"))
    ws = Symbol(get(spec, "warm_start", "previous"))
    ws in (:previous, :initial) || throw(ConfigError("solve node $id: warm_start $ws"))
    method = SolveMethod(spec["method"], id)
    op = prob.operators[name]
    # A relax node evaluates its documents at the cells of the blocks still
    # taking passes (spec/methods.md §15.9, D190): the cells of its `group`
    # sets, else of its operator's block structure.
    cells = method.kind === :relax ? relax_cells(op, info, _relax_sets(method, op)) : nothing
    # D221: the DOFs of each `last_pass` target, at a group only the group's.
    last_pass = Tuple{Int, Vector{Tuple{Int, Int}}}[]
    if method.kind === :relax && !isempty(method.relax["last_pass"])
        L = problem_layout(prob, id)
        for (y, _) in method.relax["last_pass"]
            haskey(L.offset, y) || throw(ConfigError("solve node $id: the relax last_pass target $y is not a state of the problem"))
            n = prod(L.extents[y]; init = 1)
            pairs = Tuple{Int, Int}[(e, L.offset[y] + e) for e in 1:n]
            info.keep === nothing || filter!(q -> q[2] in info.keep, pairs)
            push!(last_pass, (n, pairs))
        end
    end
    take = Ref{Union{Nothing, TakenElements}}(nothing)
    if method.kind === :relax && info.keep !== nothing && info.frozen isa FrozenDocs
        take[] = relax_reads(cells, info, method, last_pass)
    end
    return SolveNode(id, name, AbstractOperator[op], info, method, ws, cells, take, last_pass)
end

"""The active set of an outcome per bounded unknown variable, element positions 0-based within the variable (spec/tape.md §2)."""
function active_sets(info::AlgebraicInfo, o::SolveOutcome)
    out = Dict{String, NTuple{3, Vector{Int}}}()
    eo = element_offsets(info)
    for (set, k) in ((o.lower, 1), (o.upper, 2), (o.degenerate, 3)), i in set
        z = info.names[i]
        e = get!(() -> (Int[], Int[], Int[]), out, z)
        push!(e[k], eo[i])
    end
    return out
end

_jline(io::IO, r::SolveRecord) = begin
    print(
        io, "{\"path\": ", _jstr(r.path), ", \"node\": \"solve\", \"t\": ", _jnum(r.t), ", \"dt\": ", _jnum(r.dt),
        ", \"z\": [", join(map(_jnum, r.z), ", "), "], \"iterations\": ", r.iterations,
        ", \"recover\": [", join(map(_jstr, r.recover), ", "), "]"
    )
    if !isempty(r.active)
        parts = String[]
        for z in sort!(collect(keys(r.active)))
            lo, up, dg = r.active[z]
            fields = String[]
            isempty(lo) || push!(fields, "\"lower\": [" * join(lo, ", ") * "]")
            isempty(up) || push!(fields, "\"upper\": [" * join(up, ", ") * "]")
            isempty(dg) || push!(fields, "\"degenerate\": [" * join(dg, ", ") * "]")
            isempty(fields) || push!(parts, _jstr(z) * ": {" * join(fields, ", ") * "}")
        end
        isempty(parts) || print(io, ", \"active\": {", join(parts, ", "), "}")
    end
    isempty(r.last_pass) || print(io, ", \"last_pass\": [", join(map(_jnum, r.last_pass), ", "), "]")
    print(io, "}")
end

"""
A `solve` node over `[ta, tb]` (spec/methods.md §15): forward, the solve from
its warm start, recorded on the tape; on replay, the tape's converged
unknowns. A solve that fails after its `recover` ladder ends the run with
`SolveFailure` (§12).
"""
function advance!(run::Run, ctx::ExecCtx, node::SolveNode, u, ta::Float64, tb::Float64)
    path = next_path!(ctx, node.id)
    mode = ctx.mode
    info = node.info
    # A group's solve writes into the state the group owns (D278), after the
    # solve has read `u`.
    out = node_output(ctx, u)
    if mode isa ForwardMode
        p = _params(run, ctx)
        init = run.u0[info.dofs]
        warm = node.warm_start === :initial ? init : Float64.(u[info.dofs])
        o = _profile_in_solve(node.id) do
            in_lane_solve() do
                run_solve(node.ops, info, u, p, ta, node.method, warm, init, run.prob.pnames; id = node.id, cells = node.cells, take = node.take[])
            end
        end
        o.ok || throw(RunFailure("SolveFailure", "solve node $(node.id) ($path) did not converge at t = $ta"))
        # Each target's values at the elements the node writes (spec/tape.md
        # §2), a subcycle's group's only.
        lp = Float64[v[e] for ((_, pairs), v) in zip(node.last_pass, o.last_pass) for (e, _) in pairs]
        push!(mode.tape, SolveRecord(path, ta, tb - ta, o.z, o.iterations, o.recover, active_sets(info, o), lp))
        out[info.dofs] = o.z
        _write_last_pass!(out, node, lp, path)
        return out
    end
    rec = tape_record(mode.tape, path, SolveRecord, ta, tb)
    z = rec.z
    if mode.trace !== nothing
        # The replay for the reverse pass: the tape's z, bit for bit (spec/adjoint.md §4.6).
        push!(mode.trace, (:solve, node, rec, Float64.(u), Float64.(_params(run, ctx)), ta))
    elseif NEWTON_TIGHT[]
        # At perturbed inputs: the tape's active set held, the free rows
        # converged to roundoff (spec/adjoint.md §4.6, §7.2; D127).
        held, up = held_set(info, rec.active)
        pp, _ = recorded_scaling(node.method, rec.recover, run.prob.pnames, Float64.(_params(run, ctx)))
        z = replay_held(node.ops, info, u, rec.z, pp, ta, held, up)
    end
    out[info.dofs] = z
    _write_last_pass!(out, node, rec.last_pass, path)
    return out
end

"""D221: each `last_pass` target of `node` from its observed's values `lp`, one per element the node writes, target after target."""
function _write_last_pass!(out, node::SolveNode, lp, path)
    sum(length(pairs) for (_, pairs) in node.last_pass; init = 0) == length(lp) ||
        throw(RunFailure("SolveFailure", "solve node $(node.id) ($path): the relax last_pass values are not one per element of its targets"))
    k = 0
    for (_, pairs) in node.last_pass, (_, j) in pairs
        out[j] = lp[k += 1]
    end
    return out
end

# ---------------------------------------------------------------------------
# Index-1 DAEs (spec/methods.md §14)

"""
    DAEInfo

A `coupled` node with algebraic operators: `mass`, its algebraic rows over
the leaf's state (true where `M` has a zero diagonal); `ops`, its algebraic
operators on the model state; `info`, their unknowns (no bounds: a bounded
unknown in a DAE is refused); `init`, the consistent-initialization method.
"""
struct DAEInfo
    mass::BitVector
    ops::Vector{AbstractOperator}
    info::AlgebraicInfo
    init::SolveMethod
end

const _DEFAULT_INITIALIZE = Dict{String, Any}(
    "newton" => Dict{String, Any}(), "linesearch" => "backtracking",
    "converged" => Dict{String, Any}("residual" => 1.0e-10), "maxiter" => 100
)

"""The DAEInfo of a `coupled` node with algebraic operators, else `nothing`."""
function dae_info(spec::AbstractDict, prob::ToyProblem, id, names, leafstate)
    haskey(spec, "coupled") || return nothing
    alg = [n for n in names if haskey(prob.algebraic, n)]
    isempty(alg) && return nothing
    infos = AlgebraicInfo[prob.algebraic[n] for n in alg]
    dofs = reduce(vcat, (i.dofs for i in infos))
    znames = reduce(vcat, (i.names for i in infos))
    any(i -> any(!isnothing, i.lower) || any(!isnothing, i.upper), infos) &&
        throw(ConfigError("coupled node $id: a bounded unknown in a DAE is not specified (unsupported_dae_bounds)"))
    # One algebraic operator's frozen documents serve a picard or rel_change
    # initialization (spec/plan.md §6.5). Block LU uses that operator's blocks
    # and their locality. With two or more algebraic operators the planner
    # refuses an initialize that needs them (unsupported_dae_initialize,
    # spec/plan.md §7.1).
    one = length(infos) == 1
    info = AlgebraicInfo(
        dofs, znames, Any[nothing for _ in dofs], Any[nothing for _ in dofs], one ? only(infos).frozen : nothing,
        one ? only(infos).blocks : nothing, nothing, Dict{String, Vector{Int}}(),
        reduce(vcat, (i.vjp for i in infos)), Any[], nothing, nothing, one && only(infos).independent,
        one ? only(infos).arrays : nothing
    )
    model_dofs = leafstate === nothing ? collect(1:prob.N) : leafstate.dofs
    zset = Set(dofs)
    mass = BitVector([d in zset for d in model_dofs])
    init = SolveMethod(get(spec, "initialize", _DEFAULT_INITIALIZE), id)
    return DAEInfo(mass, AbstractOperator[prob.operators[n] for n in alg], info, init)
end

"""
Consistent initialization (§14.4): `g(u, z) = 0` solved for `z` with `u`
held, from the current `z`, at the start of every invocation. A failure ends
the run with `InitialFailure`.
"""
function dae_initialize(run::Run, ctx::ExecCtx, node::LeafNode, u, ta::Float64)
    d = node.dae
    p = _params(run, ctx)
    # A group's state is read, not copied (D278); the replay's trace keeps a copy.
    uf = eltype(u) === Float64 && group_owned(ctx) ? u : Float64.(u)
    z0 = uf[d.info.dofs]
    o = _profile_in_solve(node.id) do
        run_solve(d.ops, d.info, uf, p, ta, d.init, z0, run.u0[d.info.dofs], run.prob.pnames; id = node.id)
    end
    o.ok || throw(RunFailure("InitialFailure", "the consistent initialization of $(node.id) did not converge at t = $ta"))
    z = o.z
    mode = ctx.mode
    if mode isa ReplayMode
        nz = length(z)
        if mode.trace !== nothing
            # The initialization's reverse is a §4.6 solve at the invocation's
            # start, after the leaf's steps (spec/adjoint.md §5.10, D127).
            push!(mode.trace, (:dae_init, node, z, uf, Float64.(p), ta))
        elseif NEWTON_TIGHT[]
            z = replay_held(d.ops, d.info, uf, z, Float64.(p), ta, falses(nz), falses(nz))
        end
    end
    out = node_output(ctx, u)
    out[d.info.dofs] = z
    return out
end

# ---------------------------------------------------------------------------
# Adjoints (spec/adjoint.md §4.6, §5.10; D127)

"""Adds `g_pᵀ w` (or the frozen residual's, or a right-hand side's `f_pᵀ w`) to `p̄`: product `P` at the source state `x` with cotangent `w` per source DOF, with the forcing set `fs` for a document that reads data."""
function product!(P::ParamProduct, p̄, x, p, t, w, fs = nothing)
    isempty(P.out) && return p̄
    with_zeros(P.scratch, P.n) do U
        U[P.src] = x
        for j in eachindex(w)
            (P.lam[j] > 0 && w[j] != 0) && (U[P.lam[j]] = w[j])
        end
        evaluate(P.doc, U, p, t, fs, P.shifts) do du
            for (k, o) in P.out
                p̄[k] += du[P.doc.perm[o]]
            end
        end
    end
    return p̄
end

"""The held positions of a solve record's active set (`active`, per unknown variable), and which of them are at their upper bound."""
function held_set(info::AlgebraicInfo, active)
    nz = length(info.dofs)
    held, up = falses(nz), falses(nz)
    first = Dict{String, Int}()
    for (i, z) in enumerate(info.names)
        haskey(first, z) || (first[z] = i)
    end
    for (z, (lo, upr, _)) in active, (set, isup) in ((lo, false), (upr, true)), e in set
        i = first[z] + e
        held[i] = true
        up[i] = isup
    end
    return held, up
end

"""The blocks of the adjoint's transposed solve: the plan's, else one block of every unknown (spec/adjoint.md §4.6)."""
function adjoint_blocks(info::AlgebraicInfo)
    nz = length(info.dofs)
    blocks = info.blocks === nothing ? [collect(1:nz)] : info.blocks
    of = fill((0, 0), nz)
    for (k, P) in enumerate(blocks), (i, q) in enumerate(P)
        of[q] = (k, i)
    end
    return SolveBlocks(blocks, of)
end

"""
The parameters a solve's residual was evaluated with: `p` with each
`scale_param` action the tape records applied (spec/adjoint.md §4.6), and
the factor per parameter.
"""
function recorded_scaling(m::SolveMethod, actions, pnames, p)
    s = ones(length(p))
    k = 1
    for a in m.recover
        k > length(actions) && break
        if a isa AbstractDict && haskey(a, "scale_param")
            i = findfirst(==(String(a["scale_param"])), pnames)
            for _ in 1:Int(get(a, "max", 1))
                (k <= length(actions) && actions[k] == "scale_param") || break
                s[i] *= Float64(a["by"])
                k += 1
            end
        else
            k += 1
        end
    end
    return p .* s, s
end

"""
    solve_adjoint(ops, info, u, z, p, t, held, up, λ, p̄; s) -> λₙ

The reverse of a solve (spec/adjoint.md §4.6, D127) at its converged `z`
with the active set `held` (`up`: at the upper bound): one transposed solve
with `g_z`'s held rows the identity's gives `−μ_I` and `b̄_A`; `λₙ` is `λ`
with the unknowns' cotangents zeroed (the warm start is not differentiated)
and `−g_uᵀμ` added on the other states, `p̄` gains `−g_pᵀμ` (times `s`, the
recorded scale of each parameter) and each referenced bound's cotangent (times `s`
likewise, since a bound is read at the scaled parameters).
"""
function solve_adjoint(ops, info::AlgebraicInfo, u, z, p, t, held, up, λ, p̄; s = nothing)
    dofs = info.dofs
    nz, N = length(dofs), length(u)
    x = _with_z(u, dofs, z)
    A = residual_jacobian(ops, dofs, x, z, p, t)
    B = adjoint_blocks(info)
    Ms = _block_matrices(A, 0.0, held, B)
    zb = Float64[λ[d] for d in dofs]
    ν = zeros(nz)
    for (k, P) in enumerate(B.blocks)
        F = lu_factor(Ms[k], true)
        issuccess_lu(F) || throw(ReplayMismatchError("solve adjoint: the free block of the residual's Jacobian is singular at t = $t"))
        ν[P] = lu_solve_transpose(F, zb[P])
    end
    w = zeros(N)
    for i in 1:nz
        held[i] || (w[dofs[i]] = ν[i])
    end
    gx = zeros(N)
    for op in ops
        vjp_u!(op, gx, x, p, t, w)
    end
    λn = Float64.(λ)
    zset = Set(dofs)
    for j in 1:N
        j in zset ? (λn[j] = 0.0) : (λn[j] += gx[j])
    end
    pc = zeros(length(p̄))
    for P in info.vjp
        product!(P, pc, x, p, t, w)
    end
    s === nothing ? (p̄ .+= pc) : (p̄ .+= pc .* s)
    fl = nothing
    for i in 1:nz
        held[i] || continue
        b = up[i] ? info.upper[i] : info.lower[i]
        b === nothing && throw(ReplayMismatchError("solve adjoint: $(info.names[i]) is recorded at a bound it does not have"))
        if b[1] === :param
            # A bound read at a scaled parameter (§15.7) carries its factor.
            p̄[b[2]] += s === nothing ? ν[i] : ν[i] * s[b[2]]
        elseif b[1] === :obs
            Fz = info.frozen
            fl === nothing && (fl = zeros(Fz.nf))
            ds = Fz.fdofs[findfirst(==(b[2]), Fz.names)]
            fl[length(ds) == 1 ? ds[1] : ds[b[3]]] += ν[i]
        end
    end
    if fl !== nothing
        xf = frozen_state_vector(info.frozen, x)
        pf = zeros(length(p̄))
        for P in info.fvjp
            product!(P, pf, xf, p, t, fl)
        end
        s === nothing ? (p̄ .+= pf) : (p̄ .+= pf .* s)
    end
    return λn
end

"""
    solve_tangent(ops, info, u, z, p, t, held, up, du, dp) -> dz

The implicit-function tangent of a solve (spec/adjoint.md §4.6, D127):
`dz_A = db_A`, `g_{I,z_I} dz_I = −(g_{I,u} du + g_{I,z_A} dz_A + g_{I,p} dp)`.
`g_u du` is the residual's Jacobian applied to `du`; `g_p dp` is formed from
the parameter products, one evaluation per free unknown (and per element
at an observed bound), which suits the tests it is for.
"""
function solve_tangent(ops, info::AlgebraicInfo, u, z, p, t, held, up, du, dp)
    dofs = info.dofs
    nz, N = length(dofs), length(u)
    x = _with_z(u, dofs, z)
    dz = zeros(nz)
    for i in 1:nz
        held[i] || continue
        b = up[i] ? info.upper[i] : info.lower[i]
        b[1] === :param && (dz[i] = dp[b[2]])
        if b[1] === :obs
            # db = (∂O/∂p) dp at the element, from the frozen residual's product.
            Fz = info.frozen
            ds = Fz.fdofs[findfirst(==(b[2]), Fz.names)]
            e = zeros(Fz.nf)
            e[length(ds) == 1 ? ds[1] : ds[b[3]]] = 1.0
            row = zeros(length(p))
            for P in info.fvjp
                product!(P, row, frozen_state_vector(Fz, x), p, t, e)
            end
            dz[i] = dot(row, dp)
        end
    end
    # (−g_z with the held rows the identity's) dz = (g_u du + g_p dp on the
    # free rows, dz_A on the held ones): the free rows are
    # −g_{I,z_I} dz_I − g_{I,z_A} dz_A = g_{I,u} du + g_{I,p} dp.
    v = Float64.(du)
    v[dofs] .= 0.0
    jv = zeros(N)
    for op in ops
        jvp_u!(op, jv, x, p, t, v)
    end
    rr = Float64[jv[d] for d in dofs]
    for i in 1:nz
        held[i] && (rr[i] = dz[i]; continue)
        e = zeros(N)
        e[dofs[i]] = 1.0
        row = zeros(length(p))
        for P in info.vjp
            product!(P, row, x, p, t, e)
        end
        rr[i] += dot(row, dp)
    end
    A = residual_jacobian(ops, dofs, x, z, p, t)
    s = _linsolve(A, 0.0, held, rr, adjoint_blocks(info), true)
    s === nothing && throw(ReplayMismatchError("solve_tangent: the free block is singular"))
    return s
end

"""
The frozen-tape replay of a solve at perturbed inputs (spec/adjoint.md §4.6,
D127): the active set held (`z_A = b_A` at `p`), Newton on the free rows from
`z0`, increments applied while they shrink.
"""
function replay_held(ops, info::AlgebraicInfo, u, z0, p, t, held, up)
    return with_invariants(ops, info, u, p, t) do
        _replay_held(ops, info, u, z0, p, t, held, up)
    end
end

function _replay_held(ops, info::AlgebraicInfo, u, z0, p, t, held, up)
    dofs = info.dofs
    uf = Float64.(u)
    obs = observed_values(info, _with_z(uf, dofs, z0), p, t)
    l, h = bound_values(info, p, obs)
    z = copy(z0)
    for i in eachindex(z)
        held[i] && (z[i] = up[i] ? h[i] : l[i])
    end
    B = adjoint_blocks(info)
    prev = Inf
    for _ in 1:100
        g = residual_at(ops, dofs, uf, z, p, t)
        g[held] .= 0.0
        A = residual_jacobian(ops, dofs, uf, z, p, t)
        s = _linsolve(A, 0.0, held, g, B, true)
        s === nothing && throw(ReplayMismatchError("solve replay: the free block is singular at t = $t"))
        ns = maximum(abs, s; init = 0.0)
        ns < prev || break
        z .+= s
        prev = ns
        ns == 0 && break
    end
    return z
end

# ---------------------------------------------------------------------------
# A relax node's documents at cells (spec/methods.md §15.9, D190)

"""
The most cells one call of a relax node's documents evaluates (D190), read
when the node is built. It never changes a value: a cell's results do not
depend on the cells it is evaluated with. More cells share the work a call
does ahead of its cells and make longer vector loops, but also need more
scratch: on the chemistry column 64 was faster than 16, 128 and 512.
"""
const RELAX_BATCH_CELLS = Ref(64)

"""
    CellReads

Where one document of a [`RelaxCells`](@ref) takes its state. `blocks`
describes the slots a cell program reads at a cell ([`cell_read_blocks`](@ref)).
`canonical` gives the model DOF of each slot (0 for a slot filled with zero).
Both are shared across solves using the same binding and cell sets. When
`blocks` is `nothing`, every slot is filled. `n` is the model state length.
"""
struct CellReads
    n::Int
    blocks::Union{Nothing, Vector{CellReadBlock}}
    canonical::Vector{Int}
end

"""
The [`CellReads`](@ref) of document `d` over the sets `sets`. Its permutation
binds the state buffer to the model state, through `model_to_layout` for a
frozen document (the model DOFs' indices in its frozen layout).
"""
function cell_reads(d::PlanDocument, model_to_layout, sets::Vector{String})
    n = model_to_layout === nothing ? length(d.perm) : length(model_to_layout)
    return CellReads(n, cell_read_blocks(d, sets), canonical_of_slots(d, model_to_layout))
end

"""Fill the slots of `U` that a cell program reads at the cells `act` (positions into a [`RelaxCells`](@ref)'s cells) from the model state `x`, as [`CellReads`](@ref) `r` lists them."""
function fill_cell_reads!(U::Vector{Float64}, x::AbstractVector{Float64}, r::CellReads, cells::Matrix{Int32}, act)
    length(x) == r.n || throw(DimensionMismatch("the model state has $(length(x)) values for $(r.n) model DOFs"))
    blocks, canonical = r.blocks, r.canonical
    if blocks === nothing
        @inbounds for s in eachindex(canonical)
            i = canonical[s]
            U[s] = i == 0 ? 0.0 : x[i]
        end
        return U
    end
    @inbounds for c in act, b in blocks
        shift = cell_read_shift(b, cells, c)
        for base in b.slots
            s = base + shift
            i = canonical[s]
            U[s] = i == 0 ? 0.0 : x[i]
        end
    end
    return U
end

"""
The buffers of one evaluation of a [`RelaxCells`](@ref) document: the cell
program's workspace, the document's state, output and parameter buffers,
its auxiliary buffer (zero: a cell program reads it and never writes it) and
the list of cells evaluated.
"""
mutable struct RelaxWorkspace
    const cw::Any                   # an EarthSciAST.CellWorkspace
    const U::Vector{Float64}
    const du::Vector{Float64}
    const P::Vector{Float64}
    const aux::Vector{Float64}
    cells::Matrix{Int32}
end

"""
    RelaxCells

A `relax` node's residual and frozen observeds evaluated at a list of cells
(spec/methods.md §15.9, D190): the residual operator's right-hand-side
document and the frozen residual document, each an EarthSciAST cell program
over the node's cell sets (API_SPEC §5.8, "Evaluation at cells"), every value
at an unknown on a listed cell equal bit for bit to the whole-domain
evaluation's. `cells` holds each cell's 1-based indices on the sets (a
column per cell), `cell_of` the cell of each unknown by position, `rslot` its
row's slot in the residual document's output (in the frozen residual
document's when that gives the residual, D245, and `rcp` is `nothing`: the
residual operator's document is not evaluated and `bcp` is used). An evaluation
at a list of cells moves only those cells' elements: `rreads` and `freads`
([`CellReads`](@ref)) list the state slots read at each cell by the residual
(or combined) program and the observeds-only program, respectively. `rat`
holds the unknowns on each cell (positions) and `fcat` the frozen observeds'
elements as `(observed, element, DOF)`. Workspaces are kept in the pools `rws` and `fws`, taken and
returned under `lock`.
"""
struct RelaxCells{O}
    op::O
    rcp::Any                        # cell programs, untyped as PlanDocument's `prog`
    fcp::Any
    bcp::Any
    F::FrozenDocs
    cells::Matrix{Int32}
    cell_of::Vector{Int}
    rslot::Vector{Int}
    lock::ReentrantLock
    rws::Vector{RelaxWorkspace}
    fws::Vector{RelaxWorkspace}
    rreads::CellReads
    freads::CellReads
    rat::Vector{Vector{Int}}
    fcat::Vector{Vector{NTuple{3, Int}}}
end

"""
The elements of the frozen observeds that the solves of a `relax` node in a
group read or write: those at the node's cells, those its bounds, its scale
and the parts of its method name, and those its `last_pass` targets take.
"""
function relax_reads(rc, info::AlgebraicInfo, m::SolveMethod, last_pass)
    F = info.frozen
    at = map(copy, box_reads(info, m).at)
    if rc !== nothing
        for els in rc.fcat, (k, e, _) in els
            push!(at[k], e)
        end
    end
    for part in ("capacity", "measure", "snap", "stop"), slot in _relax_slots(info, F, m.relax[part])
        slot === nothing || push!(at[slot[1]], slot[2])
    end
    for ((_, o), (_, pairs)) in zip(m.relax["last_pass"], last_pass)
        k = findfirst(==(o), F.names)
        k === nothing || append!(at[k], (e for (e, _) in pairs))
    end
    foreach(e -> unique!(sort!(e)), at)
    return TakenElements(F, at)
end

"""A relax node's cell sets (D190): its `group` sets, else its operator's `structure.block` cell axes, else none."""
function _relax_sets(m::SolveMethod, op)
    haskey(m.relax, "group") && return m.relax["group"]
    if op isa PlannedOperator && op.cellblock !== nothing && !isempty(first(op.cellblock))
        return first(op.cellblock)
    end
    return String[]
end

# The indices on `sets` of the element at slot `slot` of the layout `L`, or
# `nothing` when its block lacks a set.
function _slot_cell(L, slot::Int, sets::Vector{String})
    for b in L.u
        n = prod(length.(b.storage); init = 1)
        b.base <= slot < b.base + n || continue
        dims = Union{Nothing, Int}[findfirst(==(s), b.sets) for s in sets]
        any(isnothing, dims) && return nothing
        r = slot - b.base
        coords = Vector{Int}(undef, length(b.storage))
        for d in eachindex(b.storage)
            len = length(b.storage[d])
            coords[d] = first(b.storage[d]) + r % len
            r ÷= len
        end
        return Int32[coords[d] for d in dims]
    end
    return nothing
end

"""
    relax_cells(op, info, sets) -> Union{RelaxCells, Nothing}

The evaluation at the cells of `sets` of the residual operator `op` and the
frozen documents of `info` (D190), or `nothing` when a document is not a plain
one (switching surfaces, held inputs), a document has no cell program over the
sets (a rule reads another cell, or a state lacks a set), or an unknown or a
frozen observed does not carry every set: the node then evaluates them over
the whole domain.
"""
function relax_cells(op, info::AlgebraicInfo, sets::Vector{String})
    isempty(sets) && return nothing
    isdefined(EarthSciAST, :cell_program) || return nothing
    F = info.frozen
    (op isa PlannedOperator && F isa FrozenDocs) || return nothing
    (op.sw === nothing && op.held === nothing && op.rhs.held === nothing && F.resid.held === nothing) ||
        return nothing
    # D245: a frozen residual document that gives the residual serves both.
    one = _one_document(Any[op], F, Float64[])
    chunk = RELAX_BATCH_CELLS[]
    rcp, fcp, bcp = try
        (
            one ? nothing : EarthSciAST.cell_program(op.rhs.prog, sets; chunk),
            EarthSciAST.cell_program(F.observeds.prog, sets; chunk),
            one ? EarthSciAST.cell_program(F.resid.prog, sets; chunk) : nothing,
        )
    catch err
        err isa EarthSciAST.EarthSciASTError || rethrow()
        return nothing
    end
    RL = EarthSciAST.tile_layout(one ? F.resid.prog : op.rhs.prog)
    FL = EarthSciAST.tile_layout(F.observeds.prog)
    index = Dict{Vector{Int32}, Int}()
    cols = Vector{Int32}[]
    cell_of = Int[]
    rslot = Int[]
    for dof in info.dofs
        s = one ? F.resid.perm[F.tolf[dof]] : op.rhs.perm[dof]
        c = _slot_cell(RL, s, sets)
        c === nothing && return nothing
        k = get!(index, c) do
            push!(cols, c)
            length(cols)
        end
        push!(cell_of, k)
        push!(rslot, s)
    end
    cells = Int32[c[r] for r in eachindex(sets), c in cols]
    rat = [Int[] for _ in cols]
    for (i, c) in enumerate(cell_of)
        push!(rat[c], i)
    end
    fcat = [NTuple{3, Int}[] for _ in cols]
    for (k, ds) in enumerate(F.fdofs), (e, d) in enumerate(ds)
        c = _slot_cell(FL, F.observeds.perm[d], sets)
        c === nothing && return nothing
        j = get(index, c, 0)
        j > 0 && push!(fcat[j], (k, e, d))
    end
    rreads = one ? cell_reads(F.resid, F.tolf, sets) : cell_reads(op.rhs, nothing, sets)
    return RelaxCells(
        op, rcp, fcp, bcp, F, cells, cell_of, rslot, ReentrantLock(), RelaxWorkspace[], RelaxWorkspace[],
        rreads, cell_reads(F.observeds, F.tolf, sets), rat, fcat
    )
end

# A workspace for the cell program `cp` of the document `d`: one of `pool`, or
# a new one when all are in use.
function _relax_workspace(rc::RelaxCells, pool::Vector{RelaxWorkspace}, cp, d::PlanDocument)
    pooled = lock(rc.lock) do
        isempty(pool) ? nothing : pop!(pool)
    end
    pooled === nothing || return pooled
    return RelaxWorkspace(
        EarthSciAST.rhs_workspace(cp), zeros(d.nslots), zeros(d.nslots), zeros(length(d.pidx)),
        zeros(EarthSciAST.tile_layout(d.prog).n_aux), similar(rc.cells)
    )
end

# The cell program `cp` of the document `d` at the model state `x` on the
# cells `act` (sorted positions into `rc.cells`), with forcing set `fs`
# (`nothing`: the document's own); `f` of its program-layout output. Only the
# slots the cell program reads at those cells are filled (`reads`); the other
# slots of the pooled buffer hold values of earlier calls, which it does not
# read.
function _relax_cells_eval(f, rc::RelaxCells, pool::Vector{RelaxWorkspace}, cp, d::PlanDocument, reads::CellReads, x, p, t, fs, act)
    _check_f64(x, p)
    profiled = _profile_document_start()
    # Assigned once: a closure below captures it, and a second assignment would
    # box it and leave every buffer read from it untyped.
    w = _relax_workspace(rc, pool, cp, d)
    try
        U, P = w.U, w.P
        fill_cell_reads!(U, x, reads, rc.cells, act)
        d.handed === nothing || fill_handed!(U, d, reads.blocks, rc.cells, act)
        @inbounds for j in eachindex(d.pidx)
            P[j] = p[d.pidx[j]]
        end
        n = length(act)
        # A cell listed twice is evaluated twice, to the same values.
        n > size(w.cells, 2) && (w.cells = similar(rc.cells, size(rc.cells, 1), n))
        @inbounds for (l, c) in enumerate(act), r in axes(rc.cells, 1)
            w.cells[r, l] = rc.cells[r, c]
        end
        set = fs === nothing ? EarthSciAST.default_forcing_set(d.prog) : fs
        EarthSciAST.rhs!(
            w.du, cp, w.cw, U, w.aux, P, Float64(t), with_array_inputs(d.array_inputs, set, p),
            view(w.cells, :, 1:n)
        )
        return f(w.du)
    finally
        lock(rc.lock) do
            push!(pool, w)
        end
        _profile_document_stop(profiled, d.path, :cells, length(act))
    end
end

"""`G` at the model state `x`, written into `g` at each unknown on the cells `act` (D190); `g`'s other entries are left as they were."""
function relax_residual!(g, rc::RelaxCells, x, p, t, act)
    rc.rcp === nothing && return relax_both!(g, nothing, rc, x, p, t, act)
    op = rc.op
    fs = _doc_forcing(op, op.rhs, op.rhs_fs, t)
    _relax_cells_eval(rc, rc.rws, rc.rcp, op.rhs, rc.rreads, x, p, t, fs, act) do du
        _relax_write_residual!(g, rc, act, du)
    end
    return g
end

"""
`G` into `g` and the frozen observeds into `vals` (unless `nothing`) at the
model state `x` on the cells `act`: one evaluation of the frozen residual
document when it gives the residual (D245), else one of each document.
"""
function relax_both!(g, vals, rc::RelaxCells, x, p, t, act)
    if rc.rcp !== nothing
        vals === nothing || relax_frozen!(vals, rc, x, p, t, act)
        return relax_residual!(g, rc, x, p, t, act)
    end
    F = rc.F
    _relax_cells_eval(rc, rc.rws, rc.bcp, F.resid, rc.rreads, x, p, t, nothing, act) do du
        _relax_write_frozen!(vals, rc, act, du, F.resid.perm)
        _relax_write_residual!(g, rc, act, du)
    end
    return g
end

"""The frozen observeds at `x`, written into `vals` at each element on the cells `act` (D190); the other elements are left as they were."""
function relax_frozen!(vals, rc::RelaxCells, x, p, t, act)
    F = rc.F
    _relax_cells_eval(rc, rc.fws, rc.fcp, F.observeds, rc.freads, x, p, t, nothing, act) do du
        _relax_write_frozen!(vals, rc, act, du, F.observeds.perm)
    end
    return vals
end

# Scatter only the rows and observed elements written by the cell program.
function _relax_write_residual!(g, rc::RelaxCells, act, du)
    @inbounds for c in act, i in rc.rat[c]
        # As the residual operator accumulates its rows.
        g[i] = 0.0 + du[rc.rslot[i]]
    end
    return nothing
end

function _relax_write_frozen!(vals, rc::RelaxCells, act, du, perm::Vector{Int})
    vals === nothing && return nothing
    @inbounds for c in act, (k, e, d) in rc.fcat[c]
        vals[k][e] = du[perm[d]]
    end
    return nothing
end
