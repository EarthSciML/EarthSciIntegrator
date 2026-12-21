# The solve-invariant observeds (spec/plan.md §6.13, D251): the observeds of
# an algebraic operator's residual and frozen residual documents that read
# none of its unknowns are evaluated once per invocation of a `solve` node,
# in the operator's invariant document, and those documents read their
# values instead of computing them again in every pass. The Rust planner's
# invariant.rs; both write the same bytes.
#
# A solve holds every value but its unknowns at the node's start, and its
# recovery may change only the parameters a `scale_param` action names, so
# an observed that reads, directly or through other observeds, none of the
# operator's unknowns and none of those parameters has one value over the
# invocation. The pass decides that from the definitions alone and moves
# definitions whole, as the pass of kept observeds does (§6.12).

"""The data source a document's invariant observeds name (§6.13)."""
const INVARIANT_SOURCE = "esm_integrator_invariant"
"""The URL template of the invariant data source's stub (§6.13)."""
const INVARIANT_STUB_URL = "{esm_integrator_invariant}"
"""The kinds of an operator's documents that read its invariant observeds (§6.13)."""
const INVARIANT_READERS = ("residual", "frozen_residual")

"""
Whether the pass runs for the run config `config`: its switch
`passes.solve_invariants` is `true` (spec/run-config.md §7.6), and it
has no `adjoint`.
"""
function invariant_enabled(config::AbstractDict)
    passes = get(config, "passes", nothing)
    switch = passes isa AbstractDict ? get(passes, "solve_invariants", false) : false
    return switch === true && !haskey(config, "adjoint")
end

"""
The algebraic operators the pass applies to (§6.13): those `solve` nodes of
the resolved schedule name outside grouped subcycles and which have no
grouped or coupled use. Records the parameters named by their
`scale_param` recovery actions.
"""
function solved_operators(schedule)
    solved = Dict{String, Set{String}}()
    excluded = Set{String}()
    function scale_params!(out, v)
        if v isa AbstractDict
            for (k, x) in v
                k == "scale_param" && x isa AbstractString && push!(out, String(x))
                scale_params!(out, x)
            end
        elseif v isa AbstractVector
            foreach(x -> scale_params!(out, x), v)
        end
        return out
    end
    function walk(v, grouped)
        if v isa AbstractDict
            grouped = grouped || (haskey(v, "subcycle") && (haskey(v, "group") || haskey(v, "tolerance")))
            op = get(v, "solve", nothing)
            if op isa AbstractString
                # Readers can reach other groups, and each forcing slot holds a full grid.
                if grouped
                    push!(excluded, String(op))
                else
                    scale_params!(get!(solved, String(op), Set{String}()), get(v, "method", nothing))
                end
            end
            c = get(v, "coupled", nothing)
            c isa AbstractString && push!(excluded, String(c))
            c isa AbstractVector && union!(excluded, String[String(x) for x in c if x isa AbstractString])
            foreach(x -> walk(x, grouped), values(v))
        elseif v isa AbstractVector
            foreach(x -> walk(x, grouped), v)
        end
        return nothing
    end
    walk(schedule, false)
    for o in excluded
        delete!(solved, o)
    end
    return solved
end

"""
The observeds of the flattened model that hold one value over an invocation
of a solve of `unknowns` whose recovery may scale `scaled` (§6.13): whose
definitions read, directly or through other observeds' definitions, none of
`unknowns` and `scaled` and no observed without a definition, and that no
`ic` equation reaches; without the parameter observeds `params`.
"""
function invariant_observeds(m::PlanModel, unknowns::Set{String}, scaled::Set{String}, params::Set{String})
    flat = m.flat
    reads = Dict{String, Set{String}}()
    for eq in flat.equations
        o = defined_observed(flat, eq)
        o === nothing && continue
        r = get!(reads, o, Set{String}())
        _read_strings!(r, _ser(eq.lhs))
        _read_strings!(r, _ser(eq.rhs))
        delete!(r, o)
    end
    out = Set{String}(
        o for (o, r) in reads if any(
                s -> s in unknowns || s in scaled || (haskey(flat.observed_variables, s) && !haskey(reads, s)), r
            )
    )
    while true
        grew = String[o for (o, r) in reads if !(o in out) && any(in(out), r)]
        isempty(grew) && break
        union!(out, grew)
    end
    ic = Set{String}()
    todo = Set{String}()
    for (_, e) in flat.field_ics
        _read_strings!(todo, _ser(e))
    end
    stack = collect(todo)
    while !isempty(stack)
        n = pop!(stack)
        n in ic && continue
        push!(ic, n)
        append!(stack, collect(get(reads, n, Set{String}())))
    end
    return Set{String}(o for o in keys(reads) if !(o in out) && !(o in ic) && !(o in params))
end

"""
    solve_invariants!(b, ctx, derived, schedule)

§6.13 (D251): rewrites each solved algebraic operator's residual and frozen
residual documents to read its invariant observeds from its invariant
document `derived/<op>.invariant.esm`, updates their hashes in `derived`,
adds the invariant document, and records the observeds in `b.invariant`.
"""
function solve_invariants!(b::DiffBackend, ctx, derived::AbstractDict, schedule, step = nothing)
    m = ctx.model
    invariant_enabled(ctx.config) || return nothing
    params = kept_enabled(ctx.config) ?
        parameter_observeds(m, changeable_parameters(m, ctx.config, schedule, ctx.maps)) : Set{String}()
    for (o, scaled) in sort!(collect(solved_operators(schedule)); by = first)
        op = get(ctx.ops, o, nothing)
        (op === nothing || !is_algebraic(op) || !haskey(b.ops, o)) && continue
        candidates = invariant_observeds(m, Set{String}(op.writes), scaled, params)
        isempty(candidates) && continue
        docs = Any[("derived/$o.residual.esm", () -> b.ops[o].rhs, d -> (b.ops[o].rhs = d))]
        if haskey(b.frozen, o)
            i = findfirst(x -> x[1] == "frozen_residual", b.frozen[o])
            i === nothing || push!(docs, ("derived/$o.frozen_residual.esm", () -> b.frozen[o][i][2], d -> (b.frozen[o][i] = ("frozen_residual", d))))
        end
        parsed = Any[]
        stop = false
        for (path, get_doc, set_doc) in docs
            doc = JSON.parse(get_doc().bytes)
            srcs = get(doc, "data_sources", nothing)
            if srcs isa AbstractDict && haskey(srcs, INVARIANT_SOURCE)
                stop = true
                break
            end
            f = kept_frontier(doc, candidates)
            isempty(f) || push!(parsed, (path, doc, f, set_doc))
        end
        (stop || isempty(parsed)) && continue
        all = sort!(collect(union((p[3] for p in parsed)...)))
        reference = kept_definitions(JSON.parse(observed_document(m, o, all).bytes), Set(all))
        used = Set{String}()
        for p in parsed
            own = kept_definitions(p[2], p[3])
            filter!(q -> get(own, q, nothing) == get(reference, q, nothing), p[3])
            union!(used, p[3])
        end
        isempty(used) && continue
        names = sort!(collect(used))
        shapes = Dict{String, Any}(q => Any[observed_shape(m, q)...] for q in names)
        for (path, doc, f, set_doc) in parsed
            isempty(f) && continue
            kept_rewrite!(m, doc, f, shapes; source = INVARIANT_SOURCE, stub = INVARIANT_STUB_URL)
            d = DerivedDocument(doc)
            set_doc(d)
            derived[path]["sha256"] = bytes2hex(sha256(Vector{UInt8}(d.bytes)))
        end
        d = observed_document(m, o, names)
        push!(get!(b.frozen, o, Tuple{String, Any}[]), ("invariant", d))
        derived["derived/$o.invariant.esm"] = Dict{String, Any}(
            "kind" => "invariant", "operator" => o, "sha256" => bytes2hex(sha256(Vector{UInt8}(d.bytes)))
        )
        b.invariant[o] = names
    end
    return nothing
end
