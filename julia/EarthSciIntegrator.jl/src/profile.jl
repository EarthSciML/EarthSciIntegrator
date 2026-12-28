# The run profile (spec/profile.md, D247): counts and wall times by schedule
# node, derived document, solve, leaf and grouped subcycle, in the format the
# Rust runtime writes too.
#
# The profile is off unless switched on with `profile_enable!`; while it is
# off, every hook is one load of `_PROFILE_ON`. It counts the work of forward
# runs only. Counting changes nothing a run computes.

const PROFILE_FORMAT_VERSION = 1

# The counters of a leaf, solve or grouped subcycle (spec/profile.md §3), in
# the order of the Rust runtime's `profile::Counter`.
const _PROFILE_COUNTERS = (
    :steps, :rejected, :singular, :jacobians, :jacobian_reuses, :factorizations, :attempts, :iterations,
    :blocks_iterated, :start_evaluations, :observed_evaluations, :rounds, :round_lanes,
)
_counter_index(c::Symbol) = findfirst(==(c), _PROFILE_COUNTERS)::Int

mutable struct _ProfileNode
    invocations::Int
    seconds::Float64
    counters::Vector{Int}
    # A grouped subcycle's groups: accepted substeps, rejected trials, trials.
    groups::Vector{NTuple{3, Int}}
end
_ProfileNode() = _ProfileNode(0, 0.0, zeros(Int, length(_PROFILE_COUNTERS)), NTuple{3, Int}[])

mutable struct _ProfileDoc
    evaluations::Int
    served::Int
    seconds::Float64
    in_groups::Int                    # of `evaluations`, those over the whole domain inside a group
    reasons::Vector{String}           # why, each reason once (D288)
end

struct _ProfileLayout
    key::String
    order::Vector{NTuple{3, String}}  # id, path, kind, in schedule order
    nodes::Dict{String, _ProfileNode}
end

mutable struct _ProfileTable
    layouts::OrderedDict{String, _ProfileLayout}
    documents::Dict{Tuple{String, Symbol}, _ProfileDoc}
    runs::Int
    macro_steps::Int
    run_seconds::Float64
    allocated::Int
end
_ProfileTable() = _ProfileTable(
    OrderedDict{String, _ProfileLayout}(), Dict{Tuple{String, Symbol}, _ProfileDoc}(), 0, 0, 0.0, 0
)

const _PROFILE_ON = Ref(false)
const _PROFILE = Ref(_ProfileTable())
const _PROFILE_LOCK = ReentrantLock()

@inline function _profile_context()
    _PROFILE_ON[] || return nothing
    return get(task_local_storage(), :esi_profile_layout, nothing)::Union{Nothing, _ProfileLayout}
end

@inline _profile_active() = _profile_context() !== nothing

# The solves and the leaves whose work is counted, innermost last, per task.
_profile_stack(key::Symbol) = get!(() -> String[], task_local_storage(), key)::Vector{String}

"""
    profile_enable!(on = true)

Switch the run profile (spec/profile.md) on or off. What was counted is kept;
see [`profile_reset!`](@ref). With the profile on, every run counts and times
its schedule nodes, document evaluations, solves, leaves and grouped
subcycles; [`profile_report`](@ref) returns what was counted.
"""
profile_enable!(on::Bool = true) = (_PROFILE_ON[] = on; nothing)

"""Whether the run profile is on."""
profile_enabled() = _PROFILE_ON[]

"""Forget everything the run profile counted so far."""
profile_reset!() = lock(() -> (_PROFILE[] = _ProfileTable(); nothing), _PROFILE_LOCK)

_pnode(layout::_ProfileLayout, id::AbstractString) = get!(_ProfileNode, layout.nodes, String(id))

function _profile_register!(root)
    order = NTuple{3, String}[]
    bytes = IOBuffer()
    function go(n, prefix)
        path = isempty(prefix) ? n.id : prefix * "/" * n.id
        kind = n isa GroupedSubcycleNode ? "grouped_subcycle" : nodekind(n)
        push!(order, (n.id, path, kind))
        # Hash the preorder paths and kinds with UTF-8 byte lengths, as in Rust.
        print(bytes, ncodeunits(path), ":", path, ncodeunits(kind), ":", kind)
        for c in children(n)
            go(c, path)
        end
        return nothing
    end
    go(root, "")
    key = bytes2hex(sha256(take!(bytes)))
    return lock(_PROFILE_LOCK) do
        get!(() -> _ProfileLayout(key, order, Dict{String, _ProfileNode}()), _PROFILE[].layouts, key)
    end
end

"""Advance one schedule node, timing it during a profiled forward execution."""
@inline function advance_node!(run, ctx, node, u, ta::Float64, tb::Float64)
    GROUP_WRITE_CHECK[] && group_owned(ctx) && return _checked_group_advance!(run, ctx, node, u, ta, tb)
    return _advance_node_profiled!(run, ctx, node, u, ta, tb)
end

@inline function _advance_node_profiled!(run, ctx, node, u, ta::Float64, tb::Float64)
    layout = _profile_context()
    layout === nothing && return advance!(run, ctx, node, u, ta, tb)
    return _profiled_advance!(layout, run, ctx, node, u, ta, tb)
end

@noinline function _profiled_advance!(layout, run, ctx, node, u, ta, tb)
    t0 = _profile_node_start(layout, node.id)
    try
        return advance!(run, ctx, node, u, ta, tb)
    finally
        _profile_node_stop(layout, node.id, t0)
    end
end

function _profile_clock()
    lane = current_lane()
    return lane === nothing ? time_ns() : time_ns() - lane.paused
end

function _profile_node_start(layout, id)
    lock(() -> (_pnode(layout, id).invocations += 1), _PROFILE_LOCK)
    return _profile_clock()
end

function _profile_node_stop(layout, id, t0)
    dt = (_profile_clock() - t0) / 1.0e9
    lock(() -> (_pnode(layout, id).seconds += dt), _PROFILE_LOCK)
    return nothing
end

function _profile_forward(f, run)
    layout = _PROFILE_ON[] ? _profile_register!(run.root) : nothing
    return task_local_storage(:esi_profile_layout, layout) do
        layout === nothing && return f()
        lock(() -> (_PROFILE[].runs += 1), _PROFILE_LOCK)
        t0, b0 = time_ns(), Base.gc_bytes()
        try
            return f()
        finally
            dt = (time_ns() - t0) / 1.0e9
            bytes = Base.gc_bytes() - b0
            lock(_PROFILE_LOCK) do
                t = _PROFILE[]
                t.run_seconds += dt
                t.allocated += bytes
            end
        end
    end
end

_profile_macro_step() = (_profile_active() && lock(() -> (_PROFILE[].macro_steps += 1), _PROFILE_LOCK); nothing)

"""Add `n` to the counter `c` of the node `id`."""
function profile_count(id::AbstractString, c::Symbol, n::Integer = 1)
    layout = _profile_context()
    layout === nothing && return nothing
    k = _counter_index(c)
    lock(() -> (_pnode(layout, id).counters[k] += n), _PROFILE_LOCK)
    return nothing
end

"""The start of a document evaluation: its clock reading, `nothing` when the profile is off."""
@inline _profile_document_start() = _profile_active() ? _profile_clock() : nothing

"""Count the evaluation started at `t0` of the document at `path` at `at` (`:domain` or `:cells`) serving `served` cells; `whole` says why one inside a group covers the whole domain."""
@inline _profile_document_stop(::Nothing, path, at, served, whole = nothing) = nothing
@noinline function _profile_document_stop(t0::UInt64, path, at::Symbol, served::Integer, whole = nothing)
    dt = (_profile_clock() - t0) / 1.0e9
    name = _profile_name(path)
    lock(_PROFILE_LOCK) do
        d = get!(() -> _ProfileDoc(0, 0, 0.0, 0, String[]), _PROFILE[].documents, (name, at))
        d.evaluations += 1
        d.served += served
        d.seconds += dt
        if whole !== nothing
            d.in_groups += 1
            whole in d.reasons || push!(d.reasons, whole)
        end
    end
    return nothing
end

"""A document's name in the run profile (spec/profile.md §3.5): its plan file's name without `.esm`."""
function _profile_name(path::AbstractString)
    f = basename(path)
    return endswith(f, ".esm") ? f[1:(end - 4)] : String(f)
end

"""The grouped subcycle's counters, updated as work occurs, including before an error."""
function _profile_group(id, groups)
    layout = _profile_context()
    layout === nothing && return nothing
    return lock(_PROFILE_LOCK) do
        counts = _pnode(layout, id).groups
        length(counts) < groups && append!(counts, fill((0, 0, 0), groups - length(counts)))
        counts
    end
end

@inline _profile_group_count(::Nothing, γ, delta) = nothing
function _profile_group_count(counts, γ, delta)
    _PROFILE_ON[] || return nothing
    lock(() -> (counts[γ] = counts[γ] .+ delta), _PROFILE_LOCK)
    return nothing
end

"""`f()` with its solve counters going to the solve `id` (`_profile_solve_count`)."""
function _profile_in_solve(f, id)
    _profile_active() || return f()
    st = _profile_stack(:esi_profile_solves)
    push!(st, String(id))
    try
        return f()
    finally
        pop!(st)
    end
end

"""Add `n` to the counter `c` of the solve running now."""
function _profile_solve_count(c::Symbol, n::Integer = 1)
    _profile_active() || return nothing
    st = _profile_stack(:esi_profile_solves)
    isempty(st) || profile_count(last(st), c, n)
    return nothing
end

"""`f()` with its leaf counters going to the leaf `id` (`_profile_leaf_count`)."""
function _profile_in_leaf(f, id)
    _profile_active() || return f()
    st = _profile_stack(:esi_profile_leaves)
    push!(st, String(id))
    try
        return f()
    finally
        pop!(st)
    end
end

"""Add `n` to the counter `c` of the leaf running now."""
function _profile_leaf_count(c::Symbol, n::Integer = 1)
    _profile_active() || return nothing
    st = _profile_stack(:esi_profile_leaves)
    isempty(st) || profile_count(last(st), c, n)
    return nothing
end

"""
    profile_report() -> OrderedDict

The run profile's report (spec/profile.md §2) of what was counted, in the
form its JSON file takes; [`profile_write_json`](@ref) writes it and
[`profile_table`](@ref) prints it.
"""
function profile_report()
    return lock(_PROFILE_LOCK) do
        _profile_report(_PROFILE[])
    end
end

function _profile_report(t::_ProfileTable)
    nodes, leaves, solves, subcycles = Any[], Any[], Any[], Any[]
    for layout in values(t.layouts)
        zero = _ProfileNode()
        stats(id) = get(layout.nodes, id, zero)
        order = copy(layout.order)
        for id in sort!(collect(setdiff(keys(layout.nodes), first.(order))))
            push!(order, (id, id, ""))
        end
        # The time of a node's children, a child that was not invoked (whose parent runs its children itself)
        # counting its own children's.
        function children_seconds(path)
            s = 0.0
            for (id, p, _) in order
                if startswith(p, path * "/") && count(==('/'), p) == count(==('/'), path) + 1
                    s += stats(id).invocations > 0 ? stats(id).seconds : children_seconds(p)
                end
            end
            return s
        end
        for (id, path, layout_kind) in order
            kind = layout_kind == "grouped_subcycle" ? "subcycle" : layout_kind
            s = stats(id)
            push!(
                nodes, OrderedDict{String, Any}(
                    "layout" => layout.key, "path" => path, "kind" => kind, "invocations" => s.invocations,
                    "seconds" => s.seconds, "self_seconds" => s.invocations > 0 ? s.seconds - children_seconds(path) : 0.0,
                )
            )
            c(k) = s.counters[_counter_index(k)]
            has_solve = any(k -> c(k) > 0, (:attempts, :iterations, :start_evaluations))
            if kind == "leaf"
                push!(
                    leaves, OrderedDict{String, Any}(
                        "layout" => layout.key, "path" => path, "invocations" => s.invocations, "steps" => c(:steps), "rejected" => c(:rejected), "singular" => c(:singular),
                        "jacobians" => c(:jacobians), "jacobian_reuses" => c(:jacobian_reuses), "factorizations" => c(:factorizations),
                    )
                )
            end
            if kind == "solve" || has_solve
                push!(
                    solves, OrderedDict{String, Any}(
                        "layout" => layout.key, "path" => path, "invocations" => s.invocations, "attempts" => c(:attempts),
                        "iterations" => c(:iterations), "blocks_iterated" => c(:blocks_iterated),
                        "jacobians" => kind == "solve" ? c(:jacobians) : 0,
                        "factorizations" => kind == "solve" ? c(:factorizations) : 0,
                        "start_evaluations" => c(:start_evaluations), "observed_evaluations" => c(:observed_evaluations),
                    )
                )
            end
            if kind == "subcycle" && !isempty(s.groups)
                acc, rej, tri = getindex.(s.groups, 1), getindex.(s.groups, 2), getindex.(s.groups, 3)
                push!(
                    subcycles, OrderedDict{String, Any}(
                        "layout" => layout.key, "path" => path, "invocations" => s.invocations, "groups" => length(s.groups),
                        "substeps" => sum(acc), "rejected" => sum(rej), "trials" => sum(tri),
                        "rounds" => c(:rounds), "round_lanes" => c(:round_lanes),
                        "substeps_by_group" => acc, "rejected_by_group" => rej, "trials_by_group" => tri,
                    )
                )
            end
        end
    end
    documents = Any[]
    atname = Dict(:domain => "domain", :cells => "cells", :lanes => "lanes", :lane_build => "lane build")
    for ((name, at), d) in sort!(collect(t.documents); by = x -> (x[1][1], findfirst(==(x[1][2]), (:domain, :cells, :lanes, :lane_build))))
        row = OrderedDict{String, Any}(
            "document" => name, "at" => atname[at], "evaluations" => d.evaluations,
            "served" => d.served, "seconds" => d.seconds,
        )
        d.in_groups > 0 && (row["in_groups"] = d.in_groups; row["reason"] = join(d.reasons, "; "))
        push!(documents, row)
    end
    return OrderedDict{String, Any}(
        "format" => "earthsci-integrator profile",
        "version" => PROFILE_FORMAT_VERSION,
        "runtime" => "julia",
        "clock" => true,
        "run" => OrderedDict{String, Any}(
            "runs" => t.runs, "macro_steps" => t.macro_steps, "seconds" => t.run_seconds,
            "allocated_bytes" => t.allocated,
        ),
        "nodes" => nodes,
        "leaves" => leaves,
        "solves" => solves,
        "subcycles" => subcycles,
        "documents" => documents,
    )
end

"""
    profile_write_json(path, report = profile_report())

Write the run profile's report as JSON to `path` (spec/profile.md §2).
"""
function profile_write_json(path::AbstractString, r = profile_report())
    open(path, "w") do io
        JSON.print(io, r, 2)
    end
    return path
end

"""
    profile_table(io = stderr, report = profile_report())

Print the run profile's report as the table of spec/profile.md §4, the same
table the Rust runtime prints.
"""
function profile_table(io::IO = stderr, r = profile_report())
    f(x) = x === nothing ? nothing : Float64(x)
    run = r["run"]
    rs = f(run["seconds"])
    alloc = get(run, "allocated_bytes", nothing)
    println(
        io, "profile (", r["runtime"], " runtime): ", run["runs"], " runs, ", run["macro_steps"], " macro steps",
        rs === nothing ? "" : ", " * _fixed(rs, 3) * " s",
        alloc === nothing ? "" : ", " * _fixed(alloc / 1048576, 1) * " MiB allocated"
    )
    xla_runs = get(run, "xla_step_runs", nothing)
    xla_runs === nothing || println(io, "  $xla_runs xla_step runs included in totals only (detailed counters unavailable)")
    nodes = r["nodes"]
    layout(row) = get(row, "layout", "")
    label(row) = first(layout(row), 12)
    layouts = Set{String}()
    top = 0.0
    for root in nodes
        key = layout(root)
        key in layouts && continue
        push!(layouts, key)
        if root["invocations"] > 0
            top += something(f(root["seconds"]), 0.0)
        else
            rp = root["path"]
            top += sum(
                (
                    something(f(n["seconds"]), 0.0) for n in nodes if
                        layout(n) == key && startswith(n["path"], rp * "/") &&
                        count(==('/'), n["path"]) == count(==('/'), rp) + 1
                );
                init = 0.0,
            )
        end
    end
    if rs !== nothing && !isempty(nodes) && rs > 0
        println(io, "  schedule nodes account for ", _fixed(100 * top / rs, 1), "% of the runs' time")
    end
    show_layouts = length(layouts) > 1
    println(io, "\nschedule nodes")
    println(io, "  ", rpad("path", 52), " ", rpad("kind", 15), " ", lpad("invocations", 11), " ", lpad("seconds", 11), " ", lpad("self", 11), " ", lpad("share", 7))
    previous = nothing
    for n in nodes
        key = layout(n)
        if show_layouts && key != previous
            println(io, "  layout ", label(n))
            previous = key
        end
        path = n["path"]
        depth = count(==('/'), path)
        name = last(split(path, '/'))
        s = f(n["seconds"])
        share = (s === nothing || rs === nothing || rs <= 0) ? "-" : _fixed(100 * s / rs, 1) * "%"
        println(
            io, "  ", rpad("  "^depth * name, 52), " ", rpad(n["kind"], 15), " ", lpad(n["invocations"], 11), " ",
            lpad(s === nothing ? "-" : _fixed(s, 3), 11), " ", lpad(n["self_seconds"] === nothing ? "-" : _fixed(f(n["self_seconds"]), 3), 11), " ", lpad(share, 7)
        )
    end
    function section(title, key, cols)
        rows = r[key]
        isempty(rows) && return
        w = max(40, maximum(x -> length(x["path"]), rows))   # as wide as the longest path
        print(io, "\n", title, "\n  ", rpad("path", w))
        show_layouts && print(io, " ", rpad("layout", 12))
        for c in cols
            print(io, " ", lpad(c, max(length(c), 10)))
        end
        println(io)
        for row in rows
            print(io, "  ", rpad(row["path"], w))
            show_layouts && print(io, " ", rpad(label(row), 12))
            for c in cols
                print(io, " ", lpad(c == "singular" ? get(row, c, "N/A") : row[c], max(length(c), 10)))
            end
            println(io)
        end
        return
    end
    section("leaves", "leaves", ("invocations", "steps", "rejected", "singular", "jacobians", "jacobian_reuses", "factorizations"))
    section(
        "solves", "solves", (
            "invocations", "attempts", "iterations", "blocks_iterated", "jacobians", "factorizations",
            "start_evaluations", "observed_evaluations",
        )
    )
    section("grouped subcycles", "subcycles", ("invocations", "groups", "substeps", "rejected", "trials", "rounds", "round_lanes"))
    docs = r["documents"]
    if !isempty(docs)
        println(io, "\ndocuments")
        println(io, "  ", rpad("document", 36), " ", rpad("at", 10), " ", lpad("evaluations", 11), " ", lpad("served", 10), " ", lpad("seconds", 11), " ", lpad("ms each", 12))
        secs(d) = d["seconds"] === nothing ? 0.0 : f(d["seconds"])
        for d in sort(docs; lt = (a, b) -> (secs(a), b["document"], b["at"]) > (secs(b), a["document"], a["at"]))
            n = d["evaluations"]
            s = d["seconds"]
            println(
                io, "  ", rpad(d["document"], 36), " ", rpad(d["at"], 10), " ", lpad(n, 11), " ", lpad(d["served"], 10), " ",
                lpad(s === nothing ? "-" : _fixed(f(s), 3), 11), " ", lpad(s === nothing ? "-" : _fixed(1.0e3 * f(s) / max(n, 1), 4), 12)
            )
            haskey(d, "in_groups") && println(io, "    ", d["in_groups"], " inside groups: ", d["reason"])
        end
    end
    return nothing
end

# `x` with `d` digits after the point, as Rust's `{:.d}` prints it (no
# exponent; ties rounded to even on the scaled value).
function _fixed(x::Real, d::Int)
    isfinite(x) || return string(x)
    n = round(Int128, abs(Float64(x)) * 10.0^d)
    s = lpad(string(n), d + 1, '0')
    out = d == 0 ? s : s[1:(end - d)] * "." * s[(end - d + 1):end]
    return (x < 0 && n != 0) ? "-" * out : out
end
