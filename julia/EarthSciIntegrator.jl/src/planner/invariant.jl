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

"""The kinds of an operator's documents that read its invariant observeds (§6.13)."""
const INVARIANT_READERS = ("residual", "frozen_residual")

"""
Whether the pass runs for the run config `config`: its switch
`passes.solve_invariants` is not `false` (spec/run-config.md §7.6), and it
has no `adjoint`.
"""
function invariant_enabled(config::AbstractDict)
    passes = get(config, "passes", nothing)
    switch = passes isa AbstractDict ? get(passes, "solve_invariants", true) : true
    return switch !== false && !haskey(config, "adjoint")
end

"""
The algebraic operators the pass applies to (§6.13, D269): those `solve`
nodes of the resolved schedule name and which have no coupled use, each
with the parameters named by its solves' `scale_param` recovery actions and
the `group` sets of every grouped subcycle one of its solves lies in, as
`(scaled, groups)`. A solve inside a subcycle with `group` or `tolerance` is
solved as any other; the group's sets restrict its invariant observeds
([`invariant_local_to_groups`](@ref)).
"""
function solved_operators(schedule)
    solved = Dict{String, Tuple{Set{String}, Set{Vector{String}}}}()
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
    function walk(v, groups)
        if v isa AbstractDict
            axes = get(v, "group", nothing)
            grouped = haskey(v, "subcycle") && axes isa AbstractVector && !isempty(axes)
            grouped && push!(groups, String[x for x in axes if x isa AbstractString])
            op = get(v, "solve", nothing)
            if op isa AbstractString
                s = get!(solved, String(op), (Set{String}(), Set{Vector{String}}()))
                scale_params!(s[1], get(v, "method", nothing))
                union!(s[2], groups)
            end
            c = get(v, "coupled", nothing)
            c isa AbstractString && push!(excluded, String(c))
            c isa AbstractVector && union!(excluded, String[String(x) for x in c if x isa AbstractString])
            foreach(x -> walk(x, groups), values(v))
            grouped && pop!(groups)
        elseif v isa AbstractVector
            foreach(x -> walk(x, groups), v)
        end
        return nothing
    end
    walk(schedule, Vector{String}[])
    for o in excluded
        delete!(solved, o)
    end
    return solved
end

"""
Whether band `b` reads its column at another element than its row's along a
set of `group` (§6.13, D269): for each set the column holds, the row must
hold it at exactly one dimension and read the column there at the same index
name (not contracted) or the same fixed integer.
"""
function band_reads_other_element(b::BandEntry, R, C, group)
    for x in group
        nc = count(==(x), C)
        nc == 0 && continue
        nc == 1 || return true
        count(==(x), R) == 1 || return true
        dr, dc = findfirst(==(x), R), findfirst(==(x), C)
        (dr > length(b.row_idx) || dc > length(b.col_idx)) && return true
        _same_group_index(b.row_idx[dr], b.col_idx[dc], b.contracted) || return true
    end
    return false
end

"""
The candidates of `candidates` whose definitions read no state at another
element along a set of `group` (§6.13, D269), from the structure of the
invariant document of all of them (§5.2.2): a row `FrozenEval.frozen_m`
that reads a column at another element leaves out the `m`-th candidate. Each
candidate is judged by its own row, so leaving one out changes the answer for
no other.
"""
function invariant_local_to_groups(m::PlanModel, op, candidates::Set{String}, group::Set{String})
    (isempty(group) || isempty(candidates)) && return candidates
    names = sort!(collect(candidates))
    @debug "Checking solve-invariant observeds for group locality" op names
    bands, _ = document_structure(observed_document(m, op, names), "the invariant document of $op")
    out = copy(candidates)
    prefix = "$(FROZEN_COMPONENT).frozen_"
    for b in bands
        b.argument && continue
        startswith(b.row, prefix) || continue
        k = tryparse(Int, b.row[(length(prefix) + 1):end])
        (k === nothing || !(1 <= k <= length(names))) && continue
        R = String[observed_shape(m, names[k])...]
        C = get(m.shapes, b.col, String[])
        band_reads_other_element(b, R, C, group) && delete!(out, names[k])
    end
    return out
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
    for e in start_expressions(flat)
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
The candidates of `candidates` that one of the documents `readers` defines:
those whose structure the pass asks for (§6.13), so that the work does not grow
with what the solve does not read. Not the frontiers alone: when an observed of
one fails the test, its definition stays in the reader, and what that reads
joins the frontier.
"""
invariant_defined(readers, candidates::Set{String}) =
    Set{String}(o for doc in readers for o in keys(kept_definitions(doc, candidates)))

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
    for (o, (scaled, groups)) in sort!(collect(solved_operators(schedule)); by = first)
        op = get(ctx.ops, o, nothing)
        (op === nothing || !is_algebraic(op) || !haskey(b.ops, o)) && continue
        candidates = invariant_observeds(m, Set{String}(op.writes), scaled, params)
        isempty(candidates) && continue
        docs = Any[("derived/$o.residual.esm", () -> b.ops[o].rhs, d -> (b.ops[o].rhs = d))]
        if haskey(b.frozen, o)
            i = findfirst(x -> x[1] == "frozen_residual", b.frozen[o])
            i === nothing || push!(docs, ("derived/$o.frozen_residual.esm", () -> b.frozen[o][i][2], d -> (b.frozen[o][i] = ("frozen_residual", d))))
        end
        readers = Any[(path, JSON.parse(get_doc().bytes), set_doc) for (path, get_doc, set_doc) in docs]
        # D269: inside a grouped subcycle, only observeds read at their own
        # group's elements.
        group = Set{String}(s for sets in groups for s in sets)
        candidates = invariant_local_to_groups(m, o, invariant_defined((r[2] for r in readers), candidates), group)
        parsed = Any[]
        for (path, doc, set_doc) in readers
            f = kept_frontier(m, doc, candidates)
            isempty(f) || push!(parsed, (path, doc, f, set_doc))
        end
        isempty(parsed) && continue
        frontier = sort!(collect(union((p[3] for p in parsed)...)))
        reference = kept_definitions(JSON.parse(observed_document(m, o, frontier).bytes), Set(frontier))
        used = Set{String}()
        for p in parsed
            own = kept_definitions(p[2], p[3])
            filter!(q -> get(own, q, nothing) == get(reference, q, nothing), p[3])
            union!(used, p[3])
        end
        isempty(used) && continue
        names = sort!(collect(used))
        # D269: each reader declares its frontier observeds as states with
        # the zero right-hand side, set at every evaluation, as handed values
        # are (§6.14).
        rewritten = map(filter(p -> !isempty(p[3]), parsed)) do (path, doc, f, set_doc)
            handed_rewrite!(m, doc, f)
            (path, DerivedDocument(doc), set_doc)
        end
        d = observed_document(m, o, names)
        all(
            sets -> supports_cells(d, ctx.time, sets) &&
                all(r -> supports_cells(r[2], ctx.time, sets), rewritten), groups
        ) || continue
        for (path, reader, set_doc) in rewritten
            set_doc(reader)
            derived[path]["sha256"] = bytes2hex(sha256(Vector{UInt8}(reader.bytes)))
        end
        push!(get!(b.frozen, o, Tuple{String, Any}[]), ("invariant", d))
        derived["derived/$o.invariant.esm"] = Dict{String, Any}(
            "kind" => "invariant", "operator" => o, "sha256" => bytes2hex(sha256(Vector{UInt8}(d.bytes)))
        )
        b.invariant[o] = names
    end
    return nothing
end
