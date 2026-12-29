# Handed-on observeds at run time (spec/plan.md §6.14, D262); Rust's
# handed.rs. A plan's `handed` lists spans of a sequence: the span's handed
# document is evaluated at the entry state of child `from`, and until child
# `to` has run every evaluation of a reader document sets the reader's
# handed states to its values. The open spans' values are the current
# task's ([`handed_store`](@ref)).

"""One `handed` entry of a plan; `from` and `to` 0-based as the plan gives them, each reader's states with the 1-based position of the value it takes."""
struct HandedSpan
    node::String
    from::Int
    to::Int
    document::String
    observeds::Vector{String}
    readers::Dict{String, Vector{Tuple{String, Int}}}
end

"""The plan's `handed` entries, in order (a span's key is its position)."""
function parse_handed(plan)
    haskey(plan, "handed") || return HandedSpan[]
    out = HandedSpan[]
    for (k, e) in enumerate(plan["handed"])
        what(m) = ConfigError("plan.json: handed entry $k: $m")
        obs = String[String(x) for x in e["observeds"]]
        readers = Dict{String, Vector{Tuple{String, Int}}}()
        for (path, names) in e["readers"]
            v = Tuple{String, Int}[]
            for (q, o) in names
                i = findfirst(==(String(o)), obs)
                i === nothing && throw(what("$path reads $q as $o, which is not one of its observeds"))
                push!(v, (String(q), i))
            end
            readers[String(path)] = v
        end
        from, to = Int(e["from"]), Int(e["to"])
        to < from && throw(what("to is before from"))
        push!(out, HandedSpan(String(e["node"]), from, to, String(e["document"]), obs, readers))
    end
    return out
end

# Each cell-scoped value carries its 0-based offset within its observed's block.
const HandedCellValues = Vector{Vector{Tuple{Int, Float64}}}
const HandedValues = Union{Vector{Vector{Float64}}, HandedCellValues}

"""The open spans' values of a task, by key, the spans evaluated before their entry with the number of children run then, and that number."""
mutable struct HandedStore
    owner::Task
    spans::Dict{Int, HandedValues}
    pre::Dict{Int, Int}
    runs::Int
end
HandedStore() = HandedStore(current_task(), Dict{Int, HandedValues}(), Dict{Int, Int}(), 0)

"""
The current task's store. A task started with a copy of another's task-local
storage (a group's thread, D239) starts its own.
"""
function handed_store()
    tls = task_local_storage()
    s = get(tls, :esi_handed, nothing)
    if s === nothing || s.owner !== current_task()
        s = HandedStore()
        tls[:esi_handed] = s
    end
    return s::HandedStore
end

"""The spans of a run's schedule, by the ids of the children that open, close and hold them, with each span's handed document."""
struct HandedRuntime
    spans::Vector{HandedSpan}
    docs::Vector{Any}                    # FrozenDocs
    enter::Dict{String, Vector{Int}}
    leave::Dict{String, Vector{Int}}
    member::Dict{String, Vector{Int}}
    # Each span's reader documents: in a group the handed document is
    # evaluated at the group's cells only when each has a cell program, and
    # over the whole domain otherwise, so that a reader evaluated over the
    # whole domain (one reading another cell) finds its values there; at
    # the group's cells the two are the same bits (spec/methods.md §18.5).
    readers::Vector{Vector{PlanDocument}}
end

"""The sequence node `id` of the schedule below `n`, or `nothing`."""
_handed_find(n, id) = nothing
function _handed_find(n::Union{SequenceNode, StrangNode}, id)
    n isa SequenceNode && n.id == id && return n
    for c in n.children
        r = _handed_find(c, id)
        r === nothing || return r
    end
    return nothing
end
_handed_find(n::Union{SubcycleNode, AdaptiveSubcycleNode, EveryNode}, id) = _handed_find(n.child, id)
function _handed_find(n::GroupedSubcycleNode, id)
    for c in n.children
        r = _handed_find(c, id)
        r === nothing || return r
    end
    return nothing
end

"""The spans `spans` with their documents `docs` on the schedule `root`."""
function handed_runtime(spans, docs, readers, root)
    enter, leave, member = Dict{String, Vector{Int}}(), Dict{String, Vector{Int}}(), Dict{String, Vector{Int}}()
    for (key, s) in enumerate(spans)
        seq = _handed_find(root, s.node)
        seq === nothing && throw(ConfigError("plan.json: handed names the sequence $(s.node), which the schedule does not have"))
        ids = [c.id for c in seq.children]
        s.to < length(ids) ||
            throw(ConfigError("plan.json: handed's span of $(s.node) ends at child $(s.to), and it has $(length(ids)) children"))
        push!(get!(enter, ids[s.from + 1], Int[]), key)
        push!(get!(leave, ids[s.to + 1], Int[]), key)
        for id in ids[(s.from + 1):(s.to + 1)]
            push!(get!(member, id, Int[]), key)
        end
    end
    return HandedRuntime(spans, docs, enter, leave, member, readers)
end

"""Evaluate span `key`'s handed document at `u` and open it; `pre` when it is evaluated before its entry (at a subcycle's limits)."""
function handed_open!(h::HandedRuntime, key, u, p, t, pre)
    F = h.docs[key]
    whole = get(task_local_storage(), :esi_group_cells, nothing) !== nothing &&
        !all(r -> group_cell_program(r) !== nothing, h.readers[key])
    vals = if whole
        task_local_storage(:esi_group_cells, nothing) do
            frozen_values(F, u, p, t)
        end
    else
        handed_values(F, u, p, t)
    end
    s = handed_store()
    s.spans[key] = vals
    pre ? (s.pre[key] = s.runs) : delete!(s.pre, key)
    return nothing
end

"""Read only the slots written by a group's producer, with offsets relative to each frozen output block."""
function handed_values(F, u, p, t, fs = nothing)
    d = F.observeds
    gc = group_cell_program(d)
    gc === nothing && return frozen_values(F, u, p, t, fs)
    blocks = cell_state_blocks(d, gc.sets).all
    return evaluate_frozen(F, u, p, t, fs) do du
        map(F.fdofs) do ds
            isempty(ds) && return Tuple{Int, Float64}[]
            base = d.perm[first(ds)]
            i = findfirst(b -> b.base == base, blocks)
            i === nothing && return Tuple{Int, Float64}[]
            b = blocks[i]
            shift = cell_read_shift(b, gc.cells, 1)
            return Tuple{Int, Float64}[(s + shift - base, du[s + shift]) for s in b.slots]
        end
    end
end

"""Whether span `key` was evaluated before its entry with no child run since."""
function handed_take_pre!(key)
    s = handed_store()
    r = pop!(s.pre, key, -1)
    return r == s.runs && haskey(s.spans, key)
end

function handed_close!(key)
    s = handed_store()
    delete!(s.spans, key)
    delete!(s.pre, key)
    return nothing
end

"""Run child `child` of a sequence (`f()`) inside its spans: those that open at its entry, unless their limits evaluated them at this state; those it closes, after it; those it lies in, when it fails."""
function with_handed_spans(f, h, child_id, u, p, t)
    h === nothing && return f()
    for k in get(h.enter, child_id, ())
        handed_take_pre!(k) || handed_open!(h, k, u, p, t, false)
    end
    local out
    try
        out = f()
    catch
        for k in get(h.member, child_id, ())
            handed_close!(k)
        end
        handed_store().runs += 1
        rethrow()
    end
    handed_store().runs += 1
    for k in get(h.leave, child_id, ())
        handed_close!(k)
    end
    return out
end

"""Before the limits of a subcycle whose child is `child` (with `after` leading children): the spans that open at the entry of the child the limits are evaluated before, evaluated at `u`."""
function handed_before_limits!(h, child, after, u, p, t)
    h === nothing && return nothing
    child isa SequenceNode || return nothing
    after < length(child.children) || return nothing
    for k in get(h.enter, child.children[after + 1].id, ())
        handed_open!(h, k, u, p, t, true)
    end
    return nothing
end

"""
`d` reading the handed states `states` (`(span, value, name)`) the plan
lists for it: each one's slots, which [`evaluate`](@ref) fills from the open
span's values.
"""
function with_handed(d::PlanDocument, states, opname)
    isempty(states) && return d
    slots = map(states) do (key, idx, q)
        r = block_slots(d.slots, q)
        r === nothing &&
            throw(ConfigError("operator '$opname': the plan's handed lists $q for $(basename(d.path)), and it declares no state $q"))
        HandedRead(key, idx, collect(r))
    end
    return _with(d; handed = slots)
end

"""
`d` reading the invariant observeds of `inv` it declares as states
(spec/plan.md §6.13, D269): each one's slots, which [`evaluate`](@ref) fills
from the values of the solve the task is in. `d` unchanged when it declares
none.
"""
function with_invariant_states(d::PlanDocument, inv)
    states = HandedRead[]
    for (idx, q) in enumerate(inv.names)
        r = block_slots(d.slots, q)
        r === nothing || push!(states, HandedRead(inv, idx, collect(r)))
    end
    isempty(states) && return d
    any(r -> r.pool === d.pool, inv.readers) || push!(inv.readers, d)
    return _with(d; handed = d.handed === nothing ? states : vcat(d.handed, states))
end

"""The values of the solve the task is in of the invariant observeds of `inv` (§6.13), or an error."""
function invariant_values(inv, path)
    scope = get(task_local_storage(), :esi_invariant_values, nothing)
    vals = scope === nothing ? nothing : get(scope, inv, nothing)
    vals === nothing &&
        error("$(basename(path)): it reads the invariant observeds of operator $(inv.op) outside a solve (spec/plan.md §6.13)")
    return vals::HandedValues
end

"""
The handed states' values of `d` into `U` (§6.14), and its invariant states'
(§6.13); an error when a span is not open or no solve is, or when the values
were evaluated at a group's cells and `d` is not. When evaluating at
cells, copy only the slots the cell program reads there.
"""
function fill_handed!(U, d, blocks = nothing, cells = nothing, act = nothing)
    s = handed_store()
    for h in d.handed
        key, idx, sl = h.source, h.idx, h.slots
        vals = if key isa Integer
            v = get(s.spans, key, nothing)
            v === nothing &&
                error("$(basename(d.path)): its handed-on values were not evaluated at the entry of their span (spec/plan.md §6.14)")
            v
        else
            invariant_values(key, d.path)
        end
        if vals isa HandedCellValues
            cells !== nothing ||
                error("$(basename(d.path)): its handed-on values were evaluated at a group's cells, and it is evaluated over the whole domain (spec/plan.md §6.14)")
            for (offset, value) in vals[idx]
                U[first(sl) + offset] = value
            end
        elseif blocks === nothing
            U[sl] .= vals[idx]
        else
            base = first(sl)
            b = findfirst(b -> b.base == base, blocks)
            b === nothing && continue
            block = blocks[b]
            field = vals[idx]
            for c in act
                shift = cell_read_shift(block, cells, c)
                for offset in block.slots
                    slot = offset + shift
                    U[slot] = field[slot - base + 1]
                end
            end
        end
    end
    return U
end

"""Whether the document `doc` (its JSON) declares `q` as a state: an equation of its component has the left-hand side `D(q)`."""
function declares_state(doc, q::AbstractString)
    path, loc = rsplit(q, "."; limit = 2)
    c = get(doc, "models", Dict())
    for (i, k) in enumerate(split(path, "."))
        c = get(i == 1 ? c : get(c, "subsystems", Dict()), k, nothing)
        c === nothing && return false
    end
    for eq in get(c, "equations", Any[])
        lhs = eq["lhs"]
        if lhs isa AbstractDict && get(lhs, "op", nothing) == "D"
            a = get(lhs, "args", Any[])
            (a == Any[q] || a == Any[loc]) && return true
        end
    end
    return false
end
