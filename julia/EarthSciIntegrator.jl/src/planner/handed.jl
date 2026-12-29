# Handed-on observeds (spec/plan.md §6.14, D262): an observed that several
# documents of one `sequence` compute at states that agree on everything it
# reads is evaluated once, by a planner-built document, at the entry of the
# first child that reads it, and handed to the others as a state of theirs
# that the runtime fills. The Rust planner's handed.rs; both write the same
# bytes.
#
# Observeds are matched across documents by their structural identity: the
# definitions' trees, with each observed they read replaced by its own
# identity, never by name.

"""The handed documents' kind in `derived` (§7.7)."""
const HANDED_KIND = "handed"
"""The kinds of documents that read handed values (§6.14)."""
const HANDED_CONSUMERS = ("rhs", "map", "limit")

"""
Whether the pass runs for the run config `config`: its switch
`passes.handed_observeds` is not `false` (spec/run-config.md §7.6), and it
has no `adjoint`.
"""
function handed_enabled(config::AbstractDict)
    passes = get(config, "passes", nothing)
    switch = passes isa AbstractDict ? get(passes, "handed_observeds", true) : true
    return switch !== false && !haskey(config, "adjoint")
end

_handed_is_state(m::PlanModel, s) = is_state(m, s)

"""The strings `x` reads (a reference's `name` excepted), each replaced by `f(s)` when that is not `nothing`."""
function _map_read_strings(x, f)
    if x isa AbstractString
        y = f(String(x))
        return y === nothing ? String(x) : y
    elseif x isa AbstractVector
        return Any[_map_read_strings(v, f) for v in x]
    elseif x isa AbstractDict
        reference = get(x, "op", nothing) == APPLY_OPERATOR
        return Dict{String, Any}(
            String(k) => (reference && k == "name" ? v : _map_read_strings(v, f)) for (k, v) in x
        )
    end
    return x
end

"""Every equation of `doc` with its JSON: models in key order, a component's equations before its subsystems', subsystems in key order."""
function _handed_equations(doc)
    eqs = _KeptEquation[]
    vals = Any[]
    function walk(c, path)
        for (i, eq) in enumerate(get(c, "equations", Any[]))
            lhs = eq["lhs"]
            d = _wire_defined(lhs)
            r = Set{String}()
            _read_strings!(r, lhs)
            _read_strings!(r, eq["rhs"])
            d === nothing || delete!(r, d)
            is_ic = lhs isa AbstractDict && get(lhs, "op", nothing) == "ic"
            push!(eqs, _KeptEquation(copy(path), i, d, is_ic, r))
            push!(vals, eq)
        end
        subs = get(c, "subsystems", Dict{String, Any}())
        for k in sort!(String.(collect(keys(subs))))
            walk(subs[k], vcat(path, k))
        end
        return nothing
    end
    models = get(doc, "models", Dict{String, Any}())
    for k in sort!(String.(collect(keys(models))))
        walk(models[k], String[k])
    end
    return eqs, vals
end

"""
Whether a right-hand-side document may have switching surfaces (spec/methods.md §16.1): it has an
`ifelse`, whose condition the runtime takes as a switching site when it reads what varies (§6.14).
"""
_handed_may_switch(x) =
    x isa AbstractDict ? (get(x, "op", nothing) == "ifelse" || any(_handed_may_switch, values(x))) :
    x isa AbstractVector ? any(_handed_may_switch, x) : false

"""
    adaptive_operators(schedule) -> Set{String}

The operators that an adaptive `leaf` or `coupled` node (one with no `dt`) of the
resolved schedule names, its `frozen` and `imex` entries included: only such a leaf
locates switching surfaces, from their right-hand sides as written (§6.14,
spec/methods.md §16.1).
"""
function adaptive_operators(schedule)
    out = Set{String}()
    function walk(x)
        if x isa AbstractDict
            if (haskey(x, "leaf") || haskey(x, "coupled")) && !haskey(x, "dt")
                foreach(k -> _handed_strings!(out, get(x, k, nothing)), ("leaf", "coupled", "frozen", "imex"))
            end
            foreach(walk, values(x))
        elseif x isa AbstractVector
            foreach(walk, x)
        end
        return nothing
    end
    walk(schedule)
    return out
end

"""An observed's identity in a document, the states it reads, and whether it may be handed on (§6.14)."""
struct _HandedObserved
    id::String
    states::Set{String}
    handable::Bool
    blocked::Bool
end

struct _HandedParsed
    doc::Dict{String, Any}
    observeds::Dict{String, _HandedObserved}
    eqs::Vector{_KeptEquation}
end

function _handed_parse(m::PlanModel, changeable::Set{String}, doc)
    eqs, vals = _handed_equations(doc)
    flat = m.flat
    isobs(s) = haskey(flat.observed_variables, s)
    defs = Dict{String, Vector{Int}}()
    for (i, e) in enumerate(eqs)
        e.is_ic && continue
        e.defines !== nothing && isobs(e.defines) && push!(get!(defs, e.defines, Int[]), i)
    end
    protected = Set{String}()
    stack = String[s for e in eqs if e.is_ic for s in e.reads]
    while !isempty(stack)
        n = pop!(stack)
        n in protected && continue
        push!(protected, n)
        for i in get(defs, n, Int[])
            append!(stack, collect(eqs[i].reads))
        end
    end
    out = Dict{String, _HandedObserved}()
    visiting = Set{String}()
    function visit(o)
        haskey(out, o) && return out[o]
        o in visiting && return nothing
        push!(visiting, o)
        states = Set{String}()
        blocked = false
        ids = Dict{String, String}()
        for i in defs[o], s in eqs[i].reads
            if haskey(defs, s)
                x = visit(s)
                if x === nothing
                    blocked = true
                else
                    blocked |= x.blocked
                    union!(states, x.states)
                    ids[s] = x.id
                end
            elseif s == "t"
                blocked = true
            elseif _handed_is_state(m, s)
                push!(states, s)
            elseif haskey(flat.parameters, s)
                (haskey(m.forcing, s) || s in changeable) && (blocked = true)
            elseif isobs(s)
                blocked = true
            end
        end
        delete!(visiting, o)
        canonical = Any[
            _map_read_strings(vals[i], s -> s == o ? "" : haskey(ids, s) ? "#" * ids[s] : nothing) for i in defs[o]
        ]
        id = bytes2hex(sha256(Vector{UInt8}(codeunits(jcs(canonical)))))
        x = _HandedObserved(id, states, !blocked && !(o in protected) && !isempty(states), blocked)
        out[o] = x
        return x
    end
    for o in sort!(collect(keys(defs)))
        visit(o)
    end
    return _HandedParsed(doc, out, eqs)
end

"""The identities of the observeds `p` defines that the definitions of its observed `o` read, directly or through other observeds."""
function _handed_read_ids(p::_HandedParsed, o)
    out = Set{String}()
    seen = Set{String}()
    todo = String[o]
    while !isempty(todo)
        n = pop!(todo)
        for e in p.eqs
            (e.is_ic || e.defines != n) && continue
            for r in e.reads
                x = get(p.observeds, r, nothing)
                (x === nothing || r in seen) && continue
                push!(seen, r)
                push!(out, x.id)
                push!(todo, r)
            end
        end
    end
    return out
end

"""The frontier of `p` for the identities `ids` (§6.14)."""
function _handed_frontier(p::_HandedParsed, ids::Set{String})
    handed(n) = (x = get(p.observeds, n, nothing); x !== nothing && x.handable && x.id in ids)
    by_name = Dict{String, Vector{_KeptEquation}}()
    for e in p.eqs
        e.defines === nothing || push!(get!(by_name, e.defines, _KeptEquation[]), e)
    end
    out = Set{String}()
    seen = Set{String}()
    stack = String[
        s for e in p.eqs if !e.is_ic && (e.defines === nothing || !haskey(p.observeds, e.defines)) for s in e.reads
    ]
    while !isempty(stack)
        n = pop!(stack)
        n in seen && continue
        push!(seen, n)
        if handed(n)
            push!(out, n)
            continue
        end
        for e in get(by_name, n, _KeptEquation[])
            append!(stack, collect(e.reads))
        end
    end
    return out
end

function _handed_strings!(out, x)
    if x isa AbstractString
        push!(out, String(x))
    elseif x isa AbstractVector
        foreach(v -> _handed_strings!(out, v), x)
    elseif x isa AbstractDict
        # A frozen every entry names only its operator.
        get(x, "every", nothing) isa AbstractString && return _handed_strings!(out, x["every"])
        foreach(v -> _handed_strings!(out, v), values(x))
    end
    return out
end

"""Every key in `x`: a schedule node names states by key too, as a relax method's `last_pass` does the states it sets (spec/methods.md §15.9)."""
function _handed_keys!(out, x)
    if x isa AbstractVector
        foreach(v -> _handed_keys!(out, v), x)
    elseif x isa AbstractDict
        foreach(k -> push!(out, String(k)), keys(x))
        foreach(v -> _handed_keys!(out, v), values(x))
    end
    return out
end

"""The states a node may write (§6.14): those its subtree names, as a value or as a key, and those an operator or map it names writes."""
function _handed_node_writes(m::PlanModel, node, writes_of)
    names = _handed_keys!(_handed_strings!(Set{String}(), node), node)
    out = Set{String}()
    for n in names
        _handed_is_state(m, n) && push!(out, n)
        w = writes_of(n)
        w === nothing || union!(out, filter(s -> _handed_is_state(m, s), w))
    end
    return out
end

function _handed_names_at(node, key)
    v = get(node, key, nothing)
    v isa AbstractString && return String[v]
    v isa AbstractVector && return String[String(x) for x in v if x isa AbstractString]
    return String[]
end

"""The documents a child evaluates that may read handed values (§6.14), with whether each is evaluated only at its entry state."""
function _handed_node_docs(node, root::Bool)
    mp = get(node, "map", nothing)
    mp isa AbstractString && return Tuple{String, Bool}[("derived/$mp.map.esm", true)]
    haskey(node, "leaf") || return Tuple{String, Bool}[]
    scope = get(get(node, "control", Dict{String, Any}()), "dt_scope", nothing)
    plain = !any(k -> haskey(node, k), ("frozen", "freeze", "imex")) && (scope === nothing || scope == "global")
    # A method that forms the Jacobian differentiates the right-hand side:
    # its documents do not read handed values (§6.14).
    alg = get(node, "alg", nothing)
    explicit = alg isa AbstractString && haskey(TABLEAUS, alg) && !forms_jacobian(alg)
    (plain && explicit) || return Tuple{String, Bool}[]
    dt = get(node, "dt", nothing)
    start_only = !root && dt in ("step", "accumulated") && get(node, "alg", nothing) == "ForwardEuler"
    return Tuple{String, Bool}[("derived/$op.rhs.esm", start_only) for op in _handed_names_at(node, "leaf")]
end

"""The limit documents of `subcycle` and the child (0-based) at whose entry state they are evaluated."""
function _handed_limit_docs(subcycle, children)
    limits = get(subcycle, "limits", nothing)
    limits isa AbstractVector || return nothing
    after = get(subcycle, "after", nothing)
    at = 0
    if after isa AbstractString
        i = findfirst(c -> get(c, "id", nothing) == after, children)
        i === nothing && return nothing
        at = i
    end
    docs = String[]
    for l in limits
        n = l isa AbstractString ? l : l isa AbstractDict ? get(l, "name", nothing) : nothing
        n isa AbstractString && push!(docs, "derived/$n.limit.esm")
    end
    return (at, docs)
end

"""
Every place the schedule evaluates each document, in any role (§6.14): `(sequence, child)` (0-based) for
(part of) a child of a sequence, `nothing` elsewhere. A map node's map document, the right-hand-side
documents of every operator a node names, a subcycle's limit documents (at the child of its sequence
after `after`).
"""
function _handed_occurrences(schedule, step)
    out = Dict{String, Vector{Any}}()
    function walk(node, at)
        node isa AbstractDict || return
        docs = String[]
        mp = get(node, "map", nothing)
        mp isa AbstractString && push!(docs, "derived/$mp.map.esm")
        # Stage maps run at stage results, outside the sequence's entry-state evaluations.
        for mp in _handed_names_at(get(node, "split_explicit", Dict()), "stage_map")
            push!(get!(out, "derived/$mp.map.esm", Any[]), nothing)
        end
        names = String[]
        for (k, v) in node
            k in ("sequence", "strang", "subcycle", "every", "limits", "id", "map") && continue
            _handed_strings!(names, v)
        end
        append!(docs, ["derived/$n.rhs.esm" for n in names])
        for d in docs
            push!(get!(out, d, Any[]), at)
        end
        children = get(node, "sequence", nothing)
        if children isa AbstractVector
            id = String(get(node, "id", ""))
            for (k, c) in enumerate(children)
                walk(c, (id, k - 1))
            end
        end
        st = get(node, "strang", nothing)
        st isa AbstractVector && foreach(c -> walk(c, nothing), st)
        c = get(node, "subcycle", nothing)
        if c isa AbstractDict
            seq = get(c, "sequence", nothing)
            lims = _handed_limit_docs(node, seq isa AbstractVector ? seq : Any[])
            if lims !== nothing
                id = String(get(c, "id", ""))
                for d in lims[2]
                    push!(get!(out, d, Any[]), seq isa AbstractVector ? (id, lims[1]) : nothing)
                end
            end
            walk(c, nothing)
        end
        e = get(node, "every", nothing)
        e isa AbstractDict && walk(e, nothing)
        return
    end
    walk(schedule, nothing)
    limits = _handed_limit_docs(step, get(schedule, "sequence", Any[]))
    if limits !== nothing
        for d in limits[2]
            push!(get!(out, d, Any[]), nothing)
        end
    end
    return out
end

mutable struct _HandedSpan
    seq::String
    from::Int
    to::Int
    id::String
    docs::Set{String}
end

struct _HandedSequence
    id::String
    docs::Vector{Vector{Tuple{String, Bool}}}
    writes::Vector{Set{String}}
    limits::Dict{Int, Vector{String}}
    group_writes::Union{Nothing, Set{String}}
    group_sets::Vector{String}
    # The first child (0-based) after the leading children of an `after`:
    # no span holds children on both sides of it.
    boundary::Union{Nothing, Int}
end

"""The 0-based position of the child after the one `after` names among `children`."""
function _handed_boundary(after, children)
    after isa AbstractString || return nothing
    i = findfirst(c -> get(c, "id", nothing) == after, children)
    return i === nothing ? nothing : i
end

function _handed_sequences(m::PlanModel, schedule, step_after, writes_of)
    out = _HandedSequence[]
    function walk(node, parent_subcycle, after, group, sets)
        # Step doubling's trials evaluate the child's leaves outside the
        # child's run and hold observeds at a trial's start: nothing under a
        # subcycle with `tolerance` hands values on.
        haskey(node, "tolerance") && return nothing
        children = get(node, "sequence", nothing)
        if children isa AbstractVector
            limits = Dict{Int, Vector{String}}()
            if parent_subcycle !== nothing
                l = _handed_limit_docs(parent_subcycle, children)
                l === nothing || (limits[l[1]] = l[2])
            end
            push!(
                out, _HandedSequence(
                    String(get(node, "id", "")), [_handed_node_docs(c, false) for c in children],
                    [_handed_node_writes(m, c, writes_of) for c in children], limits, group, sets,
                    _handed_boundary(after, children)
                )
            )
        end
        for key in ("sequence", "strang")
            for c in get(node, key, Any[])
                walk(c, nothing, nothing, group, sets)
            end
        end
        for key in ("subcycle", "every")
            haskey(node, key) || continue
            c = node[key]
            sub = key == "subcycle"
            grouped = sub && haskey(node, "group")
            g = grouped ? _handed_node_writes(m, c, writes_of) : group
            axes = grouped ? String.(node["group"]) : sets
            walk(c, sub ? node : nothing, sub ? get(node, "after", nothing) : nothing, g, axes)
        end
        return nothing
    end
    walk(schedule, nothing, step_after, nothing, String[])
    return out
end

"""The handed document of sequence `seq`'s span from child `from` (§6.14)."""
handed_document(m::PlanModel, seq, from, names::Vector{String}) = observed_document(m, "$seq.$from.handed", names)

"""`doc` reading each of `names` as a state the runtime fills (§6.14)."""
function handed_rewrite!(m::PlanModel, doc, names::Set{String})
    models = doc["models"]
    for q in names
        path, loc = rsplit(q, "."; limit = 2)
        _kept_component(models, split(path, "."))["variables"][loc] = frozen_declaration(m, q)
    end
    eqs = _kept_equations(doc)
    isobs(d) = haskey(m.flat.observed_variables, d)
    by_name = Dict{String, Vector{_KeptEquation}}()
    for e in eqs
        e.defines === nothing || push!(get!(by_name, e.defines, _KeptEquation[]), e)
    end
    reached = Set{String}()
    stack = String[s for e in eqs if e.defines === nothing || !isobs(e.defines) for s in e.reads]
    while !isempty(stack)
        n = pop!(stack)
        (n in names || n in reached) && continue
        push!(reached, n)
        for e in get(by_name, n, _KeptEquation[])
            append!(stack, collect(e.reads))
        end
    end
    first = Dict{String, Tuple{Vector{String}, Int}}()
    gone = Tuple{Vector{String}, Int}[]
    for e in eqs
        d = e.defines
        (d === nothing || e.is_ic) && continue
        if d in names
            haskey(first, d) ? push!(gone, (e.component, e.index)) : (first[d] = (e.component, e.index))
        elseif !(d in reached) && isobs(d)
            push!(gone, (e.component, e.index))
        end
    end
    unreached = Set{String}(
        e.defines for e in eqs if e.defines !== nothing && !(e.defines in names) && !(e.defines in reached) && isobs(e.defines)
    )
    for (d, (c, i)) in first
        _kept_component(models, c)["equations"][i] = Dict{String, Any}(
            "lhs" => Dict{String, Any}("op" => "D", "args" => Any[d], "wrt" => "t"), "rhs" => frozen_zero(m, d)
        )
    end
    sort!(gone; by = g -> (g[1], -g[2]))
    for (c, i) in gone
        deleteat!(_kept_component(models, c)["equations"], i)
    end
    for o in unreached
        path, loc = rsplit(o, "."; limit = 2)
        delete!(_kept_component(models, split(path, "."))["variables"], loc)
    end
    # A data source read only by a moved definition belongs to the producer.
    for n in keys(m.forcing)
        (n in reached || !any(e -> n in e.reads, eqs)) && continue
        path, loc = rsplit(n, "."; limit = 2)
        vars = get(_kept_component(models, split(path, ".")), "variables", Dict())
        haskey(vars, loc) && delete!(vars[loc], "update")
    end
    attach_operators!(models, m.operators)
    return doc
end

"""
    hand_on_observeds!(b, ctx, derived, schedule, step)

§6.14 (D262): rewrites the documents that read an observed another document
of their sequence computes at a state that agrees on what it reads, adds the
handed documents to `derived`, and records the spans in `b.handed`.
"""
function hand_on_observeds!(b::DiffBackend, ctx, derived::AbstractDict, schedule, step)
    m = ctx.model
    handed_enabled(ctx.config) || return nothing
    changeable = changeable_parameters(m, ctx.config, schedule, ctx.maps)
    writes = Dict{String, Vector{String}}(n => String[op.writes...] for (n, op) in ctx.ops)
    for (n, e) in Iterators.flatten((ctx.maps, ctx.mapped))
        writes[n] = String[String(x) for x in get(e, "writes", Any[])]
    end
    writes_of(n) = get(writes, n, nothing)
    adaptive = adaptive_operators(schedule)
    access = Dict{String, Any}()
    for (path, entry) in derived
        kind = entry["kind"]
        kind in HANDED_CONSUMERS || continue
        o = get(entry, "operator", "")
        if kind == "rhs"
            # An operator of an adaptive leaf with switching surfaces and no held
            # inputs has switching documents built from its right-hand side.
            o in adaptive && b.ops[o].held === nothing && _handed_may_switch(JSON.parse(b.ops[o].rhs.bytes)) && continue
            access[path] = (() -> b.ops[o].rhs, d -> (b.ops[o].rhs = d))
        elseif haskey(b.observed_docs, path)
            access[path] = (() -> b.observed_docs[path], d -> (b.observed_docs[path] = d))
        end
    end
    seqs = _handed_sequences(m, schedule, get(step, "after", nothing), writes_of)
    isempty(seqs) && return nothing
    parsed = Dict{String, _HandedParsed}()
    function parse_doc(path)
        haskey(parsed, path) && return true
        haskey(access, path) || return false
        parsed[path] = _handed_parse(m, changeable, JSON.parse(access[path][1]().bytes))
        return true
    end
    spans = _HandedSpan[]
    for s in seqs
        at = Vector{Tuple{String, Bool}}[]
        for k in eachindex(s.docs)
            v = Tuple{String, Bool}[(d, true) for d in get(s.limits, k - 1, String[])]
            append!(v, s.docs[k])
            push!(at, filter(x -> parse_doc(x[1]), v))
        end
        ids = Dict{String, Set{String}}()
        for docs_at in at, (d, _) in docs_at, x in values(parsed[d].observeds)
            x.handable && union!(get!(ids, x.id, Set{String}()), x.states)
        end
        for id in sort!(collect(keys(ids)))
            reads = ids[id]
            s.group_writes !== nothing && isdisjoint(reads, s.group_writes) && continue
            open = nothing
            for (k, docs_at) in enumerate(at)
                if s.boundary == k - 1 && open !== nothing
                    push!(spans, open)
                    open = nothing
                end
                overlaps = !isdisjoint(reads, s.writes[k])
                for (d, start) in docs_at
                    reads_it = any(x -> x.handable && x.id == id, values(parsed[d].observeds))
                    if reads_it && (start || !overlaps)
                        open === nothing && (open = _HandedSpan(s.id, k - 1, k - 1, id, Set{String}()))
                        open.to = k - 1
                        push!(open.docs, d)
                    end
                end
                if overlaps && open !== nothing
                    push!(spans, open)
                    open = nothing
                end
            end
            open === nothing || push!(spans, open)
        end
    end
    # A document reads a span's values only when every place the schedule
    # evaluates it is a child of the span (a map named by several nodes, an
    # operator advanced by several leaves).
    occ = _handed_occurrences(schedule, step)
    for sp in spans
        filter!(sp.docs) do d
            all(o -> o !== nothing && o[1] == sp.seq && sp.from <= o[2] <= sp.to, get(occ, d, Any[nothing]))
        end
    end
    filter!(sp -> length(sp.docs) >= 2, spans)
    isempty(spans) && return nothing
    order = [s.id for s in seqs]
    groups = Dict{Tuple{String, Int}, Vector{_HandedSpan}}()
    for sp in spans
        push!(get!(groups, (sp.seq, sp.from), _HandedSpan[]), sp)
    end
    keys_sorted = sort!(collect(keys(groups)); by = k -> (findfirst(==(k[1]), order), k[2]))
    reads_of = Dict{String, Set{String}}()
    entries = Any[]
    for key in keys_sorted
        group = groups[key]
        local names, frontiers, docpath
        while true
            by_doc = Dict{String, Set{String}}()
            for sp in group, d in sp.docs
                push!(get!(by_doc, d, Set{String}()), sp.id)
            end
            frontiers = Dict{String, Set{String}}(d => _handed_frontier(parsed[d], ids) for (d, ids) in by_doc)
            taken = Dict{String, Set{String}}()
            for (d, f) in frontiers, o in f
                push!(get!(taken, parsed[d].observeds[o].id, Set{String}()), d)
            end
            # An identity two documents take is kept, and so is one that a
            # document takes when a kept identity reads it: the handed
            # document evaluates it anyway.
            core = Set(id for (id, ds) in taken if length(ds) >= 2)
            under = Set{String}()
            for (d, f) in frontiers, o in f
                parsed[d].observeds[o].id in core && union!(under, _handed_read_ids(parsed[d], o))
            end
            n0 = length(group)
            filter!(group) do sp
                ds = get(taken, sp.id, Set{String}())
                length(ds) >= 2 || (!isempty(ds) && sp.id in under)
            end
            length(group) != n0 && continue
            isempty(group) && break
            idname = Dict{String, String}()
            for (d, f) in frontiers, o in f
                id = parsed[d].observeds[o].id
                (!haskey(idname, id) || o < idname[id]) && (idname[id] = o)
            end
            list = sort!(unique(collect(values(idname))))
            hd = handed_document(m, key[1], key[2], list)
            hp = _handed_parse(m, changeable, hd.doc)
            n0 = length(group)
            filter!(sp -> (x = get(hp.observeds, idname[sp.id], nothing); x !== nothing && x.id == sp.id), group)
            length(group) != n0 && continue
            sets = seqs[findfirst(==(key[1]), order)].group_sets
            if !isempty(sets)
                local_to_group = supports_cells(hd, ctx.time, sets) && all(frontiers) do (d, f)
                    isempty(f) && return true
                    reader = deepcopy(parsed[d].doc)
                    handed_rewrite!(m, reader, union(f, get(reads_of, d, Set{String}())))
                    supports_cells(DerivedDocument(reader), ctx.time, sets)
                end
                if !local_to_group
                    empty!(group)
                    break
                end
            end
            docpath = "derived/$(key[1]).$(key[2]).handed.esm"
            b.observed_docs[docpath] = hd
            derived[docpath] = Dict{String, Any}("kind" => HANDED_KIND, "sha256" => bytes2hex(sha256(Vector{UInt8}(hd.bytes))))
            names = Dict{String, String}(id => n for (id, n) in idname if any(sp -> sp.id == id, group))
            break
        end
        isempty(group) && continue
        readers = Dict{String, Any}()
        for (d, f) in frontiers
            r = Dict{String, Any}()
            for o in f
                id = parsed[d].observeds[o].id
                haskey(names, id) || continue
                r[o] = names[id]
                push!(get!(reads_of, d, Set{String}()), o)
            end
            isempty(r) || (readers[d] = r)
        end
        push!(
            entries, Dict{String, Any}(
                "node" => key[1], "from" => key[2], "to" => maximum(sp.to for sp in group),
                "document" => docpath, "observeds" => sort!(unique(collect(values(names)))), "readers" => readers
            )
        )
    end
    isempty(entries) && return nothing
    for (d, names) in reads_of
        doc = parsed[d].doc
        handed_rewrite!(m, doc, names)
        dd = DerivedDocument(doc)
        access[d][2](dd)
        derived[d]["sha256"] = bytes2hex(sha256(Vector{UInt8}(dd.bytes)))
    end
    b.handed = entries
    return nothing
end

"""
The planner's optimization passes (spec/run-config.md §7.6), by their
`passes` name, in the order they run: each is `pass!(b, ctx, derived,
schedule, step)` and decides from the run config whether it runs.
"""
const PLANNER_PASSES = (
    ("handed_observeds", hand_on_observeds!),
    ("solve_invariants", solve_invariants!),
    ("kept_observeds", keep_observeds!),
)
