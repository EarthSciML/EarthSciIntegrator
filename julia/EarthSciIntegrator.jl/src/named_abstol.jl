# Named absolute tolerances (spec/run-config.md §4.2): the values of a
# `control.abstol` or a subcycle's `tolerance.abstol` that names a parameter or
# an observed, read from the plan's `abstol` documents (spec/plan.md §6.8).

"""
The entries of a tolerance vector that documents give: `docs` holds each
document's evaluator by the name of its value, `at` the
`(entry, model DOF, document, element of its value)` of each entry, and
`variables` the model's, for messages.
"""
struct NamedAbstol
    what::String
    docs::Vector{Pair{String, Any}}
    at::Vector{NTuple{4, Int}}
    variables::Vector{Pair{String, Vector{Int}}}
    dims::Dict{String, Vector{Pair{String, Int}}}
end

"""
    resolve_abstol(prob, at, dims, dofs, what) -> (abstol, named)

The absolute tolerances of the ascending model DOFs `dofs` that `at` gives, a
number, a name or an object keyed by state (1e-6 where it says nothing), and
what its names give, a [`NamedAbstol`](@ref) or `nothing`. An entry a name
gives is NaN until [`fill_named!`](@ref) sets it. `dims` is the plan's
`abstol_dims` (spec/plan.md §7.1).
"""
function resolve_abstol(prob::ToyProblem, at, dims, dofs, what)
    out = fill(at isa Real ? Float64(at) : 1.0e-6, length(dofs))
    at isa Real && return out, nothing
    docs = Pair{String, Any}[]
    entries = NTuple{4, Int}[]
    given = at isa AbstractDict ? [(String(s), v) for (s, v) in at] : [(s, at) for s in String.(collect(keys(dims)))]
    for (state, v) in given
        ds = variable_dofs(prob, state)
        if !(v isa AbstractString)
            for d in ds
                i = searchsortedfirst(dofs, d)
                i <= length(dofs) && dofs[i] == d && (out[i] = Float64(v))
            end
            continue
        end
        haskey(prob.abstols, v) || throw(
            ConfigError("$what: the absolute tolerance $v has no document; named tolerances come from a plan (spec/plan.md §6.8)")
        )
        haskey(dims, state) || throw(ConfigError("$what: abstol_dims does not place $v on $state (spec/plan.md §7.1)"))
        k = findfirst(d -> d.first == v, docs)
        k === nothing && (push!(docs, String(v) => prob.abstols[v]); k = length(docs))
        ext = Int[last(x) for x in get(prob.dims, state, Pair{String, Int}[])]
        all(d -> 1 <= d <= length(ext), Int.(dims[state])) || throw(ConfigError("$what: abstol_dims of $state lies outside its shape"))
        # A plan's state is contiguous: its elements among `dofs`, at their
        # indices, column-major.
        lo = first(ds)
        for i in searchsortedfirst(dofs, lo):searchsortedlast(dofs, last(ds))
            f = dofs[i] - lo
            element, stride = 1, 1
            for d in Int.(dims[state])
                element += f ÷ prod(ext[1:(d - 1)]; init = 1) % ext[d] * stride
                stride *= ext[d]
            end
            out[i] = NaN
            push!(entries, (i, dofs[i], k, element))
        end
    end
    isempty(entries) && return out, nothing
    return out, NamedAbstol(what, docs, sort!(entries), prob.variables, prob.dims)
end

function _describe_dof(n::NamedAbstol, d::Int)
    for (name, ds) in n.variables
        first(ds) <= d <= last(ds) || continue
        ext = Int[last(x) for x in get(n.dims, name, Pair{String, Int}[])]
        isempty(ext) && return name
        return "$name[$(join(Tuple(CartesianIndices(Tuple(ext))[d - first(ds) + 1]), ", "))]"
    end
    return "DOF $(d - 1)"
end

"""
    fill_named!(tol, u, p, t) -> tol

Sets the entries of `tol.abstol` the documents of `tol.named` give to their
values at the model state `u`. A value that is not positive and finite at an
entry of the norm ends the run.
"""
function fill_named!(tol::Tolerances, u, p, t)
    n = tol.named::NamedAbstol
    uf = eltype(u) === Float64 ? u : map(_f64, u)
    pf = eltype(p) === Float64 ? p : map(_f64, p)
    values = Vector{Float64}[only(frozen_values(ev, uf, pf, _f64(t))) for (_, ev) in n.docs]
    for (i, d, k, e) in n.at
        name = n.docs[k].first
        e <= length(values[k]) ||
            error("$(n.what): absolute tolerance $name: its document gives $(length(values[k])) values, none for $(_describe_dof(n, d))")
        v = values[k][e]
        (v > 0 && isfinite(v)) || !insorted(i, tol.dofs) || throw(
            RunFailure("InvalidTolerance", "$(n.what): absolute tolerance $name is $v at $(_describe_dof(n, d)) at t = $t; it must be positive and finite (spec/run-config.md §4.2)")
        )
        tol.abstol[i] = v
    end
    return tol
end

"""
    with_tolerances(leaf, u, p, t) -> leaf′

The leaf for one invocation that starts at `t` from the model state `u`: a
named absolute tolerance has its values there, held for the whole invocation
(spec/run-config.md §4.2). The leaf itself when it names none.
"""
function with_tolerances(l::LeafNode, u, p, t)
    (l.tol === nothing || l.tol.named === nothing) && return l
    tol = fill_named!(_own_abstol(l.tol), u, p, t)
    tol = Tolerances(tol.reltol, tol.abstol, tol.dofs, tol.cells, tol.skipped)
    return LeafNode(
        l.id, l.opnames, l.ops, l.tab, l.method, l.dt, tol, l.dt0,
        l.dtmin, l.dtmax, l.controller, l.maxiters, l.nonnegative, l.on_violation, l.bindings, l.linsolve, l.check_stages, l.ψ,
        l.imex, l.state, l.scope, l.dae
    )
end
_own_abstol(t::Tolerances) = Tolerances(t.reltol, copy(t.abstol), t.dofs, t.cells, t.skipped, t.named)
