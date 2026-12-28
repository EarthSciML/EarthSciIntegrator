# Named absolute tolerances (spec/run-config.md §4.2): a `control.abstol` or a
# subcycle's `tolerance.abstol` that names a parameter or an observed instead
# of giving a number.

"""
    named_abstol(n) -> Vector{Tuple{String, Union{Nothing, String}, String}}

The `abstol` entries of node `n`, a leaf's `control`'s or a subcycle's
`tolerance`'s, that name a model value: the entry's pointer, the state it is
the tolerance of (`nothing` for every one) and the name, states in code-point
order.
"""
function named_abstol(n::SNode)
    out = Tuple{String, Union{Nothing, String}, String}[]
    key = is_leaflike(n) ? "control" : n.kind == "subcycle" ? "tolerance" : return out
    a = get(get(n.spec, key, Dict{String, Any}()), "abstol", nothing)
    if a isa AbstractString
        push!(out, (nptr(n, key, "abstol"), nothing, String(a)))
    elseif a isa AbstractDict
        for k in sort!(String.(collect(keys(a))))
            a[k] isa AbstractString && push!(out, (nptr(n, key, "abstol", k), k, String(a[k])))
        end
    end
    return out
end

"""Every name an `abstol` of the nodes gives, in code-point order."""
abstol_names(nodes) = sort!(unique!(String[v for n in nodes for (_, _, v) in named_abstol(n)]))

"""Rule 2: each name `n`'s `abstol` gives is a parameter's or an observed's."""
function check_abstol_names(m::PlanModel, n::SNode)
    for (at, _, v) in named_abstol(n)
        k = name_kind(m, v)
        k === nothing && refuse("name_unresolved", at, "$v is not a name of the flattened model")
        k in (:parameter, :observed) ||
            refuse("name_wrong_kind", at, "$v is a $k; a named abstol is a parameter or an observed")
    end
    return nothing
end

"""The states a node's tolerance is measured on: a leaf's, or those a subcycle's child's leaves write."""
function abstol_states(ctx, n::SNode)
    out = Set{String}()
    for c in allnodes(n)
        is_leaflike(c) || continue
        for (o, _) in vcat(operator_refs(c), frozen_refs(c))
            haskey(ctx.ops, o) && union!(out, ctx.ops[o].writes)
        end
    end
    return sort!(String[s for s in out if name_kind(ctx.model, s) === :state])
end

"""
Each named entry's states: the entry's pointer, the name, the state, and the
dimensions (from 1) of the state's shape that hold the value's index sets, or
`nothing` when one is not held at exactly one dimension.
"""
function placed_abstol(ctx, n::SNode)
    m = ctx.model
    out = Tuple{String, String, String, Union{Nothing, Vector{Int}}}[]
    for (at, state, v) in named_abstol(n)
        shape = observed_shape(m, v)
        for s in (state === nothing ? abstol_states(ctx, n) : String[state])
            sh = get(m.shapes, s, String[])
            fits = all(x -> count(==(x), sh) == 1, shape)
            push!(out, (at, v, s, fits ? Int[findfirst(==(x), sh) for x in shape] : nothing))
        end
    end
    return out
end

"""
    check_abstol(ctx, nodes)

Rule 25 (`abstol_invalid`): every index set of a named value is an index set
of each state it is the tolerance of, at exactly one dimension.
"""
function check_abstol(ctx, nodes)
    for n in nodes, (at, v, s, dims) in placed_abstol(ctx, n)
        dims === nothing && refuse(
            "abstol_invalid", at,
            "the absolute tolerance $v is over $(observed_shape(ctx.model, v)), and $s does not hold each of these index sets at exactly one dimension"
        )
    end
    return nothing
end

"""
`abstol_dims` of a resolved `control` or `tolerance` (spec/plan.md §7.1), or
`nothing` when no entry is a name.
"""
function abstol_dims(ctx, n::SNode)
    placed = placed_abstol(ctx, n)
    isempty(placed) && return nothing
    return Dict{String, Any}(s => Any[dims...] for (_, _, s, dims) in placed)
end
