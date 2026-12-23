# Build-time positions (spec/plan.md §6.12, D280): the places of a derived
# document where EarthSciAST reads a value while it builds the document's
# program, and which a pass that turns an observed into run-time data (a
# forcing slot, §6.12; a state, §6.13) must therefore leave alone. The Rust
# planner's build_time.rs, whose header says where EarthSciAST requires them.

"""
The positions of a document's expressions, as `(kind, names)`:

- `:envelope`, an envelope factor of an `overlap` clause. EarthSciAST.jl has
  the values of a computed one only when its build-once stage fills them,
  which it does for what the build-once reductions of the same document read,
  so the definitions that read the factor stay with it;
- `:key`, a key column of an `on` clause;
- `:gated`, the names a subscript of an `index` inside a `faq` with a `join`
  reads;
- `:subscript`, those of a subscript under no `join`, a build-time position
  only where an operator reference puts it under one.

An operator reference is read through its definition: a position of the body
that names a parameter is a position of what the reference binds to it. `memo`
holds each definition's positions by name.
"""
struct BuildTimePositions
    operators::Dict{String, Any}
    memo::Dict{String, Set{Tuple{Symbol, Set{String}}}}
end

"""The positions' layer over the definitions the components of `doc` carry (§6.1.5)."""
function BuildTimePositions(doc::AbstractDict)
    ops = Dict{String, Any}()
    for (_, c) in get(doc, "models", Dict{String, Any}())
        merge!(ops, get(c, "operators", Dict{String, Any}()))
    end
    return BuildTimePositions(ops, Dict{String, Set{Tuple{Symbol, Set{String}}}}())
end

"""The positions of the expression `x`."""
build_time_positions(b::BuildTimePositions, x) = _positions!(Set{Tuple{Symbol, Set{String}}}(), b, x, false, String[])

"""The positions of definition `name`'s body that read its parameters, each with the parameters it reads."""
function _definition_positions(b::BuildTimePositions, name::String)
    haskey(b.memo, name) && return b.memo[name]
    b.memo[name] = Set{Tuple{Symbol, Set{String}}}()
    out = Set{Tuple{Symbol, Set{String}}}()
    d = get(b.operators, name, nothing)
    if d !== nothing
        params = Set{String}(get(d, "params", String[]))
        for (kind, names) in build_time_positions(b, get(d, "body", nothing))
            read = intersect(names, params)
            isempty(read) || push!(out, (kind, read))
        end
    end
    return b.memo[name] = out
end

"""The names `x` reads, without the index names `bound` around it."""
_reads_without(x, bound) = setdiff!(_read_strings!(Set{String}(), x), bound)

# `gated`: whether `x` is inside a `faq` with a `join`.
function _positions!(out, b::BuildTimePositions, x, gated::Bool, bound::Vector{String})
    if x isa AbstractVector
        foreach(v -> _positions!(out, b, v, gated, bound), x)
    elseif x isa AbstractDict
        op = get(x, "op", nothing)
        if op == APPLY_OPERATOR
            bindings = get(x, "bindings", Dict{String, Any}())
            for (kind, params) in _definition_positions(b, String(x["name"]))
                read = Set{String}()
                for p in params
                    haskey(bindings, p) && union!(read, _reads_without(bindings[p], bound))
                end
                push!(out, (kind === :subscript && gated ? :gated : kind, read))
            end
        elseif op == "faq"
            # A name the node binds is its index, not a variable
            # (CONFORMANCE_SPEC §5.5.6).
            own = String[s for s in something(get(x, "output_idx", nothing), Any[]) if s isa AbstractString]
            append!(own, String.(collect(keys(something(get(x, "ranges", nothing), Dict{String, Any}())))))
            clauses = something(get(x, "join", nothing), Any[])
            gated |= !isempty(clauses)
            for c in clauses, (k, kind) in ("on" => :key, "overlap" => :envelope)
                for n in _reads_without(get(c, k, nothing), own)
                    push!(out, (kind, Set{String}((n,))))
                end
            end
            bound = vcat(bound, own)
        elseif op == "index"
            for s in Iterators.drop(get(x, "args", Any[]), 1)
                push!(out, (gated ? :gated : :subscript, _reads_without(s, bound)))
            end
        end
        for (k, v) in x
            k == "join" || _positions!(out, b, v, gated, bound)
        end
    end
    return out
end
