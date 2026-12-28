# The kept observeds (spec/plan.md §6.12, D250): the observeds that depend on
# parameters only are evaluated once, in one document, and every other
# document reads their values instead of computing them again. The Rust
# planner's kept.rs; both write the same bytes.
#
# The pass runs after validation, on the documents as written, and decides
# from static information only. Template and operator references stay
# references: a document's definitions are removed or kept whole, and its
# `operators` blocks are written again from what it still references.

"""The kept document's path in a plan directory (§6.12)."""
const KEPT_DOCUMENT = "derived/kept.esm"
"""The data source a document's kept observeds name (§6.12)."""
const KEPT_SOURCE = "esm_integrator_kept"
"""The URL template of the kept data source's stub (§6.12)."""
const KEPT_STUB_URL = "{esm_integrator_kept}"
"""
The kinds of documents whose kept observeds are read from the kept document
(§6.12, D267). A derivative document reads a kept observed's value only: the
observed reads no state and no `t`, so its derivative is identically zero
and no derivative document holds one ([`kept_no_derivative`](@ref) checks
it). Parameter products are not eligible; state documents are evaluated once.
"""
const KEPT_ELIGIBLE = (
    "handed", "rhs", "residual", "frozen_residual", "map", "limit", "abstol", "held", "lagged", "averaged", "step_start", "invariant",
    "jacobian", "split_jacobian", "time_derivative", "switching",
)
"""The kinds of derivative documents (§6.6, §6.7)."""
const KEPT_DERIVATIVE = ("jacobian", "split_jacobian", "time_derivative")

"""
A derivative document's intermediates (`<scope>._du_<observed>_<k>`, `_df_`,
esm-jacobian-spec §4.6) stand for derivatives of observeds; one of a
parameter observed would be a derivative of a value that reads no state and
no `t`, identically zero. Its presence means the observed is not what §6.12
takes it for, and reading it as data would lose the term: an error.
Declarations already in the differentiated system keep their own meaning.
"""
function kept_no_derivative(doc, variables, params::Set{String})
    function walk(c, path)
        for v in keys(get(c, "variables", Dict()))
            n = "$path.$v"
            haskey(variables, n) && continue
            o = intermediate_observed(n)
            o != n && o in params &&
                error("the derivative document holds $n, a derivative of the parameter observed $o, which reads no state and no t (spec/plan.md §6.12)")
        end
        for (k, s) in get(c, "subsystems", Dict())
            walk(s, "$path.$k")
        end
        return nothing
    end
    for (k, m) in get(doc, "models", Dict())
        walk(m, k)
    end
    return nothing
end

"""
Whether the pass runs for the run config `config`: its switch
`passes.kept_observeds` is not `false` (spec/run-config.md §7.6), and it has
no `adjoint`.
"""
function kept_enabled(config::AbstractDict)
    passes = get(config, "passes", nothing)
    switch = passes isa AbstractDict ? get(passes, "kept_observeds", true) : true
    return switch !== false && !haskey(config, "adjoint")
end

"""
The changeable parameters (§6.12): every key of a `bind_dt` anywhere in the
run config or the resolved schedule, every parameter of a `uses_increment`
entry's `states`, every `scale_param` of a `recover` action, and every
parameter target of a map operator (D146).
"""
function changeable_parameters(m::PlanModel, config, schedule, maps)
    out = Set{String}()
    function walk(v)
        if v isa AbstractDict
            for (k, x) in v
                if k == "bind_dt" && x isa AbstractDict
                    union!(out, String.(collect(keys(x))))
                elseif k == "uses_increment" && x isa AbstractVector
                    for e in x
                        s = e isa AbstractDict ? get(e, "states", nothing) : nothing
                        s isa AbstractDict && union!(out, String.(collect(keys(s))))
                    end
                elseif k == "scale_param" && x isa AbstractString
                    push!(out, String(x))
                end
                walk(x)
            end
        elseif v isa AbstractVector
            foreach(walk, v)
        end
        return nothing
    end
    walk(config)
    walk(schedule)
    for (_, e) in maps
        mp = get(e, "map", nothing)
        mp isa AbstractDict || continue
        for k in keys(mp)
            haskey(m.flat.parameters, k) && push!(out, String(k))
        end
    end
    return out
end

"""
The parameter observeds (§6.12): the observeds of the flattened model whose
definitions read, directly or through other observeds' definitions, only
parameters that are neither data-fed nor changeable (no state, no `t`), and
that no `ic` equation reads, directly or through observeds' definitions.
"""
function parameter_observeds(m::PlanModel, changeable::Set{String})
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
    isname(s) = haskey(flat.state_variables, s) || haskey(flat.parameters, s) || haskey(flat.observed_variables, s)
    fixed(s) = haskey(flat.parameters, s) && !(s in changeable) && !haskey(m.forcing, s)
    out = Set{String}(
        o for (o, r) in reads if any(
                s -> s == "t" || (isname(s) && !fixed(s) && !haskey(flat.observed_variables, s)) ||
                (haskey(flat.observed_variables, s) && !haskey(reads, s)), r
            )
    )
    while true
        grew = String[o for (o, r) in reads if !(o in out) && any(in(out), r)]
        isempty(grew) && break
        union!(out, grew)
    end
    # The observeds the `ic` equations reach.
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
    return Set{String}(o for o in keys(reads) if !(o in out) && !(o in ic))
end

"""The name a serialized left-hand side defines: `v`, `index(v, …)`, or either inside a `faq`; `nothing` otherwise."""
function _wire_defined(lhs)
    lhs isa AbstractDict && get(lhs, "op", nothing) == "faq" && (lhs = get(lhs, "expr", lhs))
    lhs isa AbstractString && return String(lhs)
    if lhs isa AbstractDict && get(lhs, "op", nothing) == "index"
        a = get(lhs, "args", nothing)
        a isa AbstractVector && !isempty(a) && a[1] isa AbstractString && return String(a[1])
    end
    return nothing
end

"""One equation of a document: its component's path from `models`, its index, the name it defines, whether it is an `ic` equation, and what it reads."""
struct _KeptEquation
    component::Vector{String}
    index::Int
    defines::Union{Nothing, String}
    is_ic::Bool
    reads::Set{String}
end

function _kept_equations!(out, c, path)
    for (i, eq) in enumerate(get(c, "equations", Any[]))
        lhs = eq["lhs"]
        d = _wire_defined(lhs)
        r = Set{String}()
        _read_strings!(r, lhs)
        _read_strings!(r, eq["rhs"])
        d === nothing || delete!(r, d)
        is_ic = lhs isa AbstractDict && get(lhs, "op", nothing) == "ic"
        push!(out, _KeptEquation(copy(path), i, d, is_ic, r))
    end
    for (k, s) in get(c, "subsystems", Dict{String, Any}())
        _kept_equations!(out, s, vcat(path, String(k)))
    end
    return out
end

function _kept_equations(doc)
    out = _KeptEquation[]
    for (k, mdl) in get(doc, "models", Dict{String, Any}())
        _kept_equations!(out, mdl, String[String(k)])
    end
    return out
end

function _kept_component(models, path)
    c = models[path[1]]
    for k in path[2:end]
        c = c["subsystems"][k]
    end
    return c
end

"""Every equation of `doc` as JSON, in the order [`_kept_equations`](@ref) lists them."""
function _kept_equation_values(doc)
    out = Any[]
    function walk(c)
        append!(out, get(c, "equations", Any[]))
        foreach(walk, values(get(c, "subsystems", Dict{String, Any}())))
        return nothing
    end
    foreach(walk, values(get(doc, "models", Dict{String, Any}())))
    return out
end

"""
Whether the build of a document cannot know the value of `n` as a subscript
(§6.12): `t`, a state, a data-fed parameter, a scalar parameter (a run may
set it), an observed the document does not define, or a name whose
definitions there (`by_name`) read one.
"""
function _build_varies(m::PlanModel, by_name, n::String, memo::Dict{String, Bool})
    haskey(memo, n) && return memo[n]
    memo[n] = false
    flat = m.flat
    return memo[n] = if haskey(by_name, n)
        any(r -> _build_varies(m, by_name, r, memo), Iterators.flatten(e.reads for e in by_name[n]))
    elseif haskey(flat.parameters, n)
        s = flat.parameters[n].shape
        haskey(m.forcing, n) || s === nothing || isempty(s)
    else
        n == "t" || haskey(flat.state_variables, n) || haskey(flat.observed_variables, n)
    end
end

"""Index the definitions of parameter observeds by the names they read."""
function _param_reader_index(eqs, params)
    index = Dict{String, Vector{String}}()
    for e in eqs
        (e.defines !== nothing && e.defines in params) || continue
        for r in e.reads
            push!(get!(Vector{String}, index, r), e.defines)
        end
    end
    return index
end

"""Add the readers of `n` to `out`, sharing `seen` across envelopes and frontier rounds."""
function _param_readers!(out, by_read, seen, n::String)
    n in seen && return out
    push!(seen, n)
    stack = [n]
    while !isempty(stack)
        n = pop!(stack)
        for d in get(by_read, n, ())
            d in seen && continue
            push!(seen, d)
            push!(out, d)
            push!(stack, d)
        end
    end
    return out
end

"""
The frontier of `doc` (§6.12): the observeds `params` it reads outside their
own definitions, reached, through the definitions it holds, neither from an
`ic` equation nor from a build-time position (D280,
[`BuildTimePositions`](@ref)) of an equation it keeps, nor from one of
`params` that reads a computed envelope factor at such a position.
"""
function kept_frontier(m::PlanModel, doc, params::Set{String})
    eqs = _kept_equations(doc)
    eq_values = _kept_equation_values(doc)
    defined = Set{String}(e.defines for e in eqs if e.defines !== nothing && e.defines in params)
    by_name = Dict{String, Vector{_KeptEquation}}()
    for e in eqs
        e.defines === nothing || push!(get!(by_name, e.defines, _KeptEquation[]), e)
    end
    # The names reached from `roots` through the definitions, not past `stop`.
    function reach!(seen, roots, stop = ())
        stack = collect(String, roots)
        while !isempty(stack)
            n = pop!(stack)
            (n in stop || n in seen) && continue
            push!(seen, n)
            for e in get(by_name, n, _KeptEquation[])
                append!(stack, e.reads)
            end
        end
        return seen
    end
    # The names some definition gives other than as an array written out.
    computed = Set{String}(
        e.defines for (e, v) in zip(eqs, eq_values)
            if e.defines !== nothing && !(v["rhs"] isa AbstractDict && get(v["rhs"], "op", nothing) == "const")
    )
    positions = BuildTimePositions(doc)
    done = falses(length(eqs))
    known = Dict{String, Bool}()
    by_read = nothing
    readers_seen = Set{String}()
    # What an `ic` equation or a build-time position reaches keeps its
    # definitions.
    protected = reach!(Set{String}(), (s for e in eqs if e.is_ic for s in e.reads))
    isroot(e) = e.defines === nothing || !haskey(m.flat.observed_variables, e.defines)
    out = Set{String}()
    while true
        empty!(out)
        for e in eqs
            (e.is_ic || (e.defines !== nothing && e.defines in params)) && continue
            for s in e.reads
                s in defined && !(s in protected) && push!(out, s)
            end
        end
        isempty(out) && break
        # The equations the document keeps when it reads `out` as data: those
        # that define no observed, and the definitions they reach. A position
        # in a definition that goes with `out` holds nothing back.
        reached = reach!(Set{String}(), (s for e in eqs if isroot(e) for s in e.reads), out)
        seeds = Set{String}()
        for (i, e) in enumerate(eqs)
            (done[i] || !(isroot(e) || e.defines in reached)) && continue
            done[i] = true
            for (kind, names) in build_time_positions(positions, eq_values[i])
                kind === :subscript && continue
                kind === :gated && any(n -> _build_varies(m, by_name, n, known), names) && continue
                union!(seeds, (n for n in names if haskey(by_name, n)))
                kind === :envelope || continue
                for n in names
                    n in computed || continue
                    by_read === nothing && (by_read = _param_reader_index(eqs, params))
                    _param_readers!(seeds, by_read, readers_seen, n)
                end
            end
        end
        setdiff!(seeds, protected)
        isempty(seeds) && break
        reach!(protected, seeds)
    end
    return out
end

"""The defining equations of each of `names` in `doc`, with their components' paths, in document order."""
function kept_definitions(doc, names)
    out = Dict{String, Vector{Any}}()
    function walk(c, path)
        for eq in get(c, "equations", Any[])
            d = _wire_defined(eq["lhs"])
            d !== nothing && d in names && push!(get!(out, d, Any[]), (copy(path), eq))
        end
        for (k, s) in get(c, "subsystems", Dict{String, Any}())
            walk(s, vcat(path, String(k)))
        end
        return nothing
    end
    for (k, mdl) in get(doc, "models", Dict{String, Any}())
        walk(mdl, String[String(k)])
    end
    return out
end

"""`doc` reading the kept observeds `kept` (its frontier) from the kept data source (§6.12)."""
function kept_rewrite!(
        m::PlanModel, doc, kept::Set{String}, shapes::Dict{String, Any};
        source::AbstractString = KEPT_SOURCE, stub::AbstractString = KEPT_STUB_URL
    )
    models = doc["models"]
    for q in kept
        path, loc = rsplit(q, "."; limit = 2)
        vars = _kept_component(models, split(path, "."))["variables"]
        d = Dict{String, Any}("type" => "parameter", "default" => 0.0)
        s = shapes[q]
        isempty(s) || (d["shape"] = s)
        d["update"] = Dict{String, Any}(
            "kind" => "data", "source" => source, "from" => Dict{String, Any}("file_variable" => q)
        )
        vars[loc] = d
    end
    eqs = _kept_equations(doc)
    by_name = Dict{String, Vector{_KeptEquation}}()
    for e in eqs
        e.defines === nothing || push!(get!(by_name, e.defines, _KeptEquation[]), e)
    end
    reached = Set{String}()
    stack = String[s for e in eqs if e.defines === nothing for s in e.reads]
    while !isempty(stack)
        n = pop!(stack)
        (n in kept || n in reached) && continue
        push!(reached, n)
        for e in get(by_name, n, _KeptEquation[])
            append!(stack, collect(e.reads))
        end
    end
    isobs(d) = haskey(m.flat.observed_variables, d)
    gone = [
        (e.component, e.index) for e in eqs
            if e.defines !== nothing && (e.defines in kept || (!(e.defines in reached) && isobs(e.defines)))
    ]
    unreached = Set{String}(
        e.defines for e in eqs
            if e.defines !== nothing && !(e.defines in kept) && !(e.defines in reached) && isobs(e.defines)
    )
    sort!(gone; by = g -> (g[1], -g[2]))
    for (c, i) in gone
        deleteat!(_kept_component(models, c)["equations"], i)
    end
    for o in unreached
        path, loc = rsplit(o, "."; limit = 2)
        delete!(_kept_component(models, split(path, "."))["variables"], loc)
    end
    # A derivative or switching document holds definitions of its own
    # besides the model's (§6.1.5).
    own = Dict{String, Any}()
    for (_, c) in models
        merge!(own, get(c, "operators", Dict{String, Any}()))
    end
    attach_operators!(models, m.operators, own)
    sources = get!(doc, "data_sources", Dict{String, Any}())
    haskey(sources, source) && error("the document already has a data source $source")
    sources[source] = Dict{String, Any}("kind" => "static", "source" => Dict{String, Any}("url_template" => stub))
    return doc
end

"""The kept document of the observeds `kept`, in code-point order (§6.12): §6.8's document of the list."""
kept_document(m::PlanModel, kept::Vector{String}) = observed_document(m, "kept", kept)

"""
    keep_observeds!(b, ctx, derived, schedule)

§6.12 (D250): rewrites the eligible documents of the plan to read the kept
observeds from the kept document, updates their hashes in `derived`, adds the
kept document, and records the kept observeds in `b.kept`.
"""
function keep_observeds!(b::DiffBackend, ctx, derived::AbstractDict, schedule, step = nothing)
    m = ctx.model
    kept_enabled(ctx.config) || return nothing
    srcs = m.file.data_sources
    srcs !== nothing && haskey(srcs, KEPT_SOURCE) && return nothing
    params = parameter_observeds(m, changeable_parameters(m, ctx.config, schedule, ctx.maps))
    isempty(params) && return nothing
    # Every eligible document, with how to put its rewritten form back.
    docs = Any[]
    for (path, entry) in derived
        kind = entry["kind"]
        kind in KEPT_ELIGIBLE || continue
        o = get(entry, "operator", "")
        if kind in ("rhs", "residual")
            push!(docs, (path, kind, () -> b.ops[o].rhs, d -> (b.ops[o].rhs = d)))
        elseif kind in ("jacobian", "split_jacobian") && haskey(b.ops, o) && b.ops[o].jac !== nothing
            push!(docs, (path, kind, () -> b.ops[o].jac, d -> (b.ops[o].jac = d)))
        elseif kind == "time_derivative" && haskey(b.ops, o) && b.ops[o].time !== nothing
            push!(docs, (path, kind, () -> b.ops[o].time, d -> (b.ops[o].time = d)))
        elseif kind == "held" && haskey(b.ops, o) && b.ops[o].held !== nothing
            push!(docs, (path, kind, () -> b.ops[o].held, d -> (b.ops[o].held = d)))
        elseif kind in ("frozen_residual", "invariant")
            i = findfirst(x -> x[1] == kind, b.frozen[o])
            push!(docs, (path, kind, () -> b.frozen[o][i][2], d -> (b.frozen[o][i] = (kind, d))))
        elseif haskey(b.observed_docs, path)
            push!(docs, (path, kind, () -> b.observed_docs[path], d -> (b.observed_docs[path] = d)))
        end
    end
    sort!(docs; by = first)
    parsed = Any[]
    for (path, kind, get_doc, set_doc) in docs
        doc = JSON.parse(get_doc().bytes)
        kind in KEPT_DERIVATIVE && kept_no_derivative(doc, b.ops[derived[path]["operator"]].sv.variables, params)
        f = kept_frontier(m, doc, params)
        isempty(f) || push!(parsed, (path, doc, f, set_doc))
    end
    isempty(parsed) && return nothing
    union_kept = sort!(collect(union((p[3] for p in parsed)...)))
    reference = kept_definitions(JSON.parse(kept_document(m, union_kept).bytes), Set(union_kept))
    used = Set{String}()
    for p in parsed
        own = kept_definitions(p[2], p[3])
        filter!(q -> get(own, q, nothing) == get(reference, q, nothing), p[3])
        union!(used, p[3])
    end
    isempty(used) && return nothing
    kept = sort!(collect(used))
    shapes = Dict{String, Any}(q => Any[observed_shape(m, q)...] for q in kept)
    for (path, doc, f, set_doc) in parsed
        isempty(f) && continue
        kept_rewrite!(m, doc, f, shapes)
        d = DerivedDocument(doc)
        set_doc(d)
        derived[path]["sha256"] = bytes2hex(sha256(Vector{UInt8}(d.bytes)))
    end
    d = kept_document(m, kept)
    b.observed_docs[KEPT_DOCUMENT] = d
    derived[KEPT_DOCUMENT] = Dict{String, Any}("kind" => "kept", "sha256" => bytes2hex(sha256(Vector{UInt8}(d.bytes))))
    b.kept = kept
    return nothing
end
