# The schedule (spec/plan.md §7.1, §5.5.3–§5.5.5): the "auto" schedule,
# the checks of spec/run-config.md §8, the reference step, stiffness, the
# methods where alg is "auto", and the resolved tree.

const _NODE_KINDS = ("leaf", "coupled", "sequence", "strang", "subcycle", "every", "split_explicit", "map", "solve")
const _NODE_PATH_RE = r"^root(\.([0-9]+|subcycle|every))*\z"

"""
    SNode

A schedule node as the planner walks it: its run-config object, its kind,
its position path (`root`, `root.0`, `root.1.every`, spec/plan.md §7.1), the
JSON pointer of its object in the run config, its id, and its children. The
nodes of an `"auto"` schedule are the planner's (§5.5.5); every refusal about
them is reported at `/schedule`.
"""
mutable struct SNode
    spec::AbstractDict
    kind::String
    path::String
    ptr::String
    auto::Bool
    id::String
    children::Vector{SNode}
end

"""The pointer of a key of a node (`/schedule` itself for every node of an auto schedule)."""
nptr(n::SNode, toks...) = n.auto ? "/schedule" : jptr(n.ptr, toks...)

is_leaflike(n::SNode) = n.kind == "leaf" || n.kind == "coupled"
leaf_ops(n::SNode) = _as_list(n.spec[n.kind])

is_split(n::SNode) = n.kind == "split_explicit"

function split_refs(n::SNode, part)
    v = get(n.spec["split_explicit"], part, String[])
    at = nptr(n, "split_explicit", part)
    return v isa AbstractString ? [(String(v), at)] :
        [(String(x), jptr(at, i - 1)) for (i, x) in enumerate(v)]
end

function split_after_refs(n::SNode)
    at = nptr(n, "split_explicit", "implicit_after")
    return [(String(e["op"]), jptr(at, i - 1, "op")) for (i, e) in enumerate(split_after(n.spec["split_explicit"]))]
end

map_refs(n::SNode) = is_split(n) ? split_refs(n, "stage_map") :
    n.kind == "map" ? [(String(n.spec["map"]), nptr(n, "map"))] : Tuple{String, String}[]

function build_snode(spec::AbstractDict, path::String, ptr::String, auto::Bool)
    kind = only(k for k in _NODE_KINDS if haskey(spec, k))
    kids = SNode[]
    if kind == "sequence" || kind == "strang"
        for (i, c) in enumerate(spec[kind])
            push!(kids, build_snode(c, "$path.$(i - 1)", jptr(ptr, kind, i - 1), auto))
        end
    elseif kind == "subcycle" || kind == "every"
        push!(kids, build_snode(spec[kind], "$path.$kind", jptr(ptr, kind), auto))
    end
    return SNode(spec, kind, path, ptr, auto, haskey(spec, "id") ? String(spec["id"]) : path, kids)
end

"""All nodes of the tree, parents before children (tree order)."""
function allnodes(n::SNode, acc = SNode[])
    push!(acc, n)
    foreach(c -> allnodes(c, acc), n.children)
    return acc
end

"""
    auto_schedule(ops, splitting) -> Dict

spec/plan.md §5.5.5 (D21, D72): one leaf per non-empty locality class, its
operators sorted by name, in the order global, stencil, column, pointwise,
every option `"auto"` (omitted); one leaf is the root, two or more a
`sequence`, or a `strang` when the model's `solver.splitting` is `"strang"`;
none, in a model with no operator, the empty `sequence` (D226).
"""
function auto_schedule(ops::Dict{String, PlanOperator}, splitting)
    any(is_algebraic, values(ops)) && refuse(
        "auto_strategy_unavailable", "/schedule",
        "the model has algebraic equations; the \"auto\" schedule has no solve node or DAE (name one, spec/run-config.md §4.3, §4.10)"
    )
    leaves = Any[]
    for c in (:global, :stencil, :column, :pointwise)
        names = sort!([n for (n, op) in ops if need_locality(op) === c])
        isempty(names) || push!(leaves, Dict{String, Any}("leaf" => names, "alg" => "auto"))
    end
    length(leaves) == 1 && return leaves[1]
    return Dict{String, Any}((splitting == "strang" && length(leaves) > 1 ? "strang" : "sequence") => leaves)
end

# ---------------------------------------------------------------------------
# Checks (spec/plan.md §7.1)

"""Operator references of a node, with their pointers: its leaf (or coupled) list."""
function operator_refs(n::SNode)
    refs = Tuple{String, String}[]
    n.kind == "solve" && return [(String(n.spec["solve"]), nptr(n, "solve"))]
    if is_split(n)
        # scalar_last may repeat scalar operators within this invocation.
        return unique(first, vcat(reduce(vcat, (split_refs(n, part) for part in SPLIT_OPERATOR_PARTS)), split_after_refs(n)))
    end
    is_leaflike(n) || return refs
    v = n.spec[n.kind]
    if v isa AbstractString
        push!(refs, (String(v), nptr(n, n.kind)))
    else
        for (i, x) in enumerate(v)
            push!(refs, (String(x), nptr(n, n.kind, i - 1)))
        end
    end
    return refs
end

"""Operators advanced only by split nodes, implicit split uses, and implicit fast uses eligible for restricted Jacobians."""
function split_jacobian_uses(root::SNode, self_coupled)
    split, fast, after, ordinary = Set{String}(), Set{String}(), Set{String}(), Set{String}()
    for n in allnodes(root)
        if is_split(n)
            union!(split, first.(operator_refs(n)))
            body = n.spec["split_explicit"]
            if get(split_fast_algorithm(body), "vertical", "implicit") == "implicit"
                union!(fast, (o for (o, _) in split_refs(n, "fast") if self_coupled(o)))
            end
            union!(after, first.(split_after_refs(n)))
        else
            union!(ordinary, first.(operator_refs(n)))
        end
    end
    return setdiff(split, ordinary), union!(after, fast), fast
end

has_own_jacobian_column(writes, structure) = any(b -> b["col"] in writes, structure["bands"])

_names_in(v) = v === nothing ? String[] : v isa AbstractString ? [String(v)] : String[String(x) for x in v]

"""
    own_columns_only(node, op, writes) -> Bool

Whether every use of operator `op` that reads its Jacobian reads only the
columns of the states `op` writes (`writes`; §6.2, D257): a leaf that
advances `op` alone with no operator frozen into it, a `solve` of `op` whose
`unknowns` (all of `writes` when absent) are among `writes`, and an implicit
split's fast stage. A `coupled` node, a leaf that also advances or freezes
another operator, and an `implicit_after` entry read, or may read, other
columns, and so does a node of a kind this walk does not list that names
`op`. Uses that read no Jacobian (an explicit split's stages, a `frozen`
list) do not count; `false` when no use reads it. `node` is the written,
generated or resolved schedule (the Rust planner's `schedule::own_columns_only`).
"""
own_columns_only(node, op::AbstractString, writes) = _own_column_uses(node, String(op), Set{String}(writes)) === true

function _own_column_uses(node, op::String, writes::Set{String})
    node isa AbstractDict || return nothing
    leaf = _names_in(get(node, "leaf", nothing))
    if op in leaf
        return length(leaf) == 1 && isempty(get(node, "frozen", Any[]))
    end
    op in _names_in(get(node, "coupled", nothing)) && return false
    if op in _names_in(get(node, "solve", nothing))
        return all(in(writes), _names_in(get(node, "unknowns", nothing)))
    end
    if haskey(node, "split_explicit")
        body = node["split_explicit"]
        if op in _names_in(get(body, "fast", nothing))
            return get(split_fast_algorithm(body), "vertical", "implicit") == "explicit" ? nothing : true
        end
        any(e -> get(e, "op", nothing) == op, split_after(body)) && return false
        return nothing
    end
    for k in ("sequence", "strang")
        haskey(node, k) || continue
        uses = filter(!isnothing, Any[_own_column_uses(c, op, writes) for c in node[k]])
        return isempty(uses) ? nothing : all(==(true), uses)
    end
    for k in ("subcycle", "every")
        haskey(node, k) && return _own_column_uses(node[k], op, writes)
    end
    # A leaf, coupled node, solve or map that does not advance the operator
    # reads no Jacobian of it (a `frozen` list reads its right-hand side).
    any(k -> haskey(node, k), ("leaf", "coupled", "solve", "map")) && return nothing
    # A node of a kind this walk does not list that names the operator
    # anywhere: its use is not known, so it may read every column.
    return _names_anywhere(node, op) ? false : nothing
end

_names_anywhere(v::AbstractString, op) = v == op
_names_anywhere(v::AbstractVector, op) = any(x -> _names_anywhere(x, op), v)
_names_anywhere(v::AbstractDict, op) = any(x -> _names_anywhere(x, op), values(v))
_names_anywhere(v, op) = false

function frozen_refs(n::SNode)
    refs = Tuple{String, String}[]
    body = is_split(n) ? n.spec["split_explicit"] : n.spec
    at = is_split(n) ? nptr(n, "split_explicit", "frozen") : nptr(n, "frozen")
    for (i, f) in enumerate(get(body, "frozen", Any[]))
        f isa AbstractString ? push!(refs, (String(f), jptr(at, i - 1))) :
            push!(refs, (String(f["every"]), jptr(at, i - 1, "every")))
    end
    is_split(n) && append!(refs, split_refs(n, "frozen_first"))
    return refs
end

"""
    frozen_only(root) -> Set{String}

The operators the schedule runs only frozen (D145, D151, D186): each is named
by a `frozen` or `frozen_first` list and by no other advancing role. Such an
operator's tendency is a constant of each step it is added to, so nothing
reads its Jacobian.
"""
function frozen_only(root::SNode)
    frozen, advanced = Set{String}(), Set{String}()
    for n in allnodes(root)
        foreach(r -> push!(frozen, r[1]), frozen_refs(n))
        foreach(r -> push!(advanced, r[1]), operator_refs(n))
    end
    return setdiff(frozen, advanced)
end

"""
The operator names in a node's `imex`, with their pointers (§7.1 rule 3):
`explicit` before `implicit`, each in written order; a locality name is not
an operator name. A part written as a single string points at `P/imex/<part>`.
"""
function imex_refs(n::SNode)
    refs = Tuple{String, String}[]
    haskey(n.spec, "imex") || return refs
    for part in ("explicit", "implicit")
        haskey(n.spec["imex"], part) || continue
        v = n.spec["imex"][part]
        items = v isa AbstractString ? [(String(v), nptr(n, "imex", part))] :
            [(String(x), nptr(n, "imex", part, i - 1)) for (i, x) in enumerate(v)]
        for (x, p) in items
            Symbol(x) in LOCALITY_ORDER || push!(refs, (x, p))
        end
    end
    return refs
end

"""
    leaf_bindings(n, ops) -> Vector{Tuple{String, String, String}}

A leaf's or coupled node's bindings (spec/run-config.md §4.4), each
(parameter, kind, pointer of the `bind_dt` that gives it): its own `bind_dt`,
then each operator's it advances, in node order, then each operator's its
`frozen` list names, in written order; keys of each `bind_dt` in code-point
order.
"""
function leaf_bindings(n::SNode, ops)
    b = Tuple{String, String, String}[]
    function add(bd, at)
        bd === nothing && return
        for p in sort!(String.(collect(keys(bd))))
            push!(b, (p, String(bd[p]), at))
        end
        return
    end
    add(get(n.spec, "bind_dt", nothing), nptr(n, "bind_dt"))
    for o in vcat(leaf_ops(n), first.(frozen_refs(n)))
        op = get(ops, o, nothing)
        op === nothing || add(op.bind_dt, jptr(op.pointer, "bind_dt"))
    end
    return b
end

"""
    check_rule_24(ctx, nodes)

Rule 24 (spec/run-config.md §4.4), nodes in tree order: an operator with a
`bind_dt` that a `solve` node solves, or that a `split_explicit` node names in
`slow`, `fast`, `frozen` or `frozen_first` (`unsupported_operator_bind_dt`, at
the operator's `bind_dt`); then a parameter that a leaf's or coupled node's
bindings give two kinds (`bind_dt_conflict`, at the later binding's key).
"""
function check_rule_24(ctx, nodes)
    binds(o) = (op = get(ctx.ops, o, nothing); op !== nothing && op.bind_dt !== nothing && !isempty(op.bind_dt))
    for n in nodes
        named = if n.kind == "solve"
            _as_list(n.spec["solve"])
        elseif is_split(n)
            vcat(first.(split_refs(n, "slow")), first.(split_refs(n, "fast")), first.(frozen_refs(n)))
        else
            String[]
        end
        for o in named
            binds(o) && refuse(
                "unsupported_operator_bind_dt", jptr(ctx.ops[o].pointer, "bind_dt"),
                "operator $o has a bind_dt, and node $(n.id) runs it where no step size is specified for it"
            )
        end
        is_leaflike(n) || continue
        seen = Dict{String, Tuple{String, String}}()
        for (p, k, at) in leaf_bindings(n, ctx.ops)
            if haskey(seen, p)
                k0, at0 = seen[p]
                k0 == k || refuse(
                    "bind_dt_conflict", jptr(at, p),
                    "node $(n.id) binds $p to \"$k0\" ($at0) and to \"$k\" ($at); its operators share one parameter vector"
                )
            else
                seen[p] = (k, at)
            end
        end
    end
    return nothing
end

"""
    expand_imex(n, ops) -> (explicit, implicit)

A leaf's `imex` partition as operator-name lists in leaf order, locality
names expanded to the leaf's operators of that class (spec/plan.md §7.1),
`explicit` omitted meaning every other operator of the leaf;
`imex_partition_invalid` (rule 6) when an operator of the leaf is in neither
part or in both, an entry names an operator outside the leaf, or the
implicit part is empty.
"""
function expand_imex(n::SNode, ops)
    names = leaf_ops(n)
    spec = n.spec["imex"]
    function part(key)
        haskey(spec, key) || return nothing
        out = String[]
        for x in _as_list(spec[key])
            if Symbol(x) in LOCALITY_ORDER
                append!(out, [o for o in names if need_locality(ops[o]) === Symbol(x)])
            else
                x in names || refuse("imex_partition_invalid", nptr(n, "imex"), "imex names $x, which is not an operator of the leaf")
                push!(out, x)
            end
        end
        return out
    end
    impl = part("implicit")
    expl = part("explicit")
    isempty(impl) && refuse("imex_partition_invalid", nptr(n, "imex"), "the imex implicit part is empty")
    expl === nothing && (expl = [o for o in names if !(o in impl)])
    for o in names
        k = count(==(o), impl) + count(==(o), expl)
        k == 1 || refuse("imex_partition_invalid", nptr(n, "imex"), "imex puts operator $o in $k parts; every operator of the leaf must be in exactly one")
    end
    return [o for o in names if o in expl], [o for o in names if o in impl]
end

"""
    multiples_in(d, t0, tf) -> Vector{Float64}

Every `k·d` (`k` an integer, the binary64 product), counted from model time
zero, that lies in `(t₀, t_f]` (spec/plan.md §7.3, D83).
"""
function multiples_in(d::Float64, t0::Float64, tf::Float64)
    out = Float64[]
    k = floor(Int, t0 / d) - 1
    while true
        τ = k * d
        τ > tf && break
        τ > t0 && push!(out, τ)
        k += 1
    end
    return out
end

"""
    output_times(d, t0, tf) -> Vector{Float64}

The output times of an `output.saveat` duration `d` (spec/run-config.md §7.3,
D83): the multiples `k·d` from model time zero (binary64 products) in
`(t₀, t_f]`, except that a multiple within the landing tolerance of `t_f`
(`|τ − b| ≤ 100 ε(max(|τ|, |b|))`) is the output time `t_f` itself, and one
within it of `t₀` is excluded. So `d` = 0.1 on [0, 0.3] gives 0.1, 0.2, 0.3.
"""
function output_times(d::Float64, t0::Float64, tf::Float64)
    out = Float64[]
    k = floor(Int, t0 / d) - 1
    while true
        τ = k * d
        if lands_near(τ, tf)
            isempty(out) || last(out) != tf ? push!(out, tf) : nothing
        elseif τ > tf
            break
        elseif τ > t0 && !lands_near(τ, t0)
            push!(out, τ)
        end
        k += 1
    end
    return out
end

"""
    tstops_known(ctx) -> Vector{Tuple{Float64, String}}

The tstops M2 can know (spec/plan.md §7.3), each with the key that gave it:
the multiples of `step.hit_multiples` in `(t₀, t_f]`, then the adjoint's
observation times (`t_f` for `over: "final"`, none for `"time"`, and for
`"saveat"` the output times of `output.saveat` ([`output_times`](@ref)), or
`t_f` alone without it; D83).

Spec ambiguity: §7.3 refuses an observation time "at the adjoint's key"; the
key used is `/adjoint/functional/over`, the one that makes them observation
times.
"""
function tstops_known(ctx)
    m, config = ctx.model, ctx.config
    t0, tf = ctx.time
    step = get(config, "step", Dict{String, Any}())
    out = Tuple{Float64, String}[]
    if haskey(step, "hit_multiples")
        h = plan_duration(m, step["hit_multiples"], "/step/hit_multiples")
        append!(out, [(τ, "/step/hit_multiples") for τ in multiples_in(h, t0, tf)])
    end
    if haskey(config, "adjoint")
        over = config["adjoint"]["functional"]["over"]
        at = "/adjoint/functional/over"
        if over == "final"
            push!(out, (tf, at))
        elseif over == "saveat"
            out_cfg = get(config, "output", Dict{String, Any}())
            if haskey(out_cfg, "saveat")
                d = plan_duration(m, out_cfg["saveat"], "/output/saveat")
                append!(out, [(τ, at) for τ in output_times(d, t0, tf)])
            else
                push!(out, (tf, at))
            end
        end
    end
    for (d, at) in sink_cadences(m, get(config, "output", Dict()))
        append!(out, [(τ, at) for τ in output_times(d, t0, tf)])
    end
    return out
end

"""`λ(a, b)`: within spec/methods.md §10's landing tolerance, `|a − b| ≤ 100 ε(max(|a|, |b|))`."""
lands_near(a::Float64, b::Float64) = abs(a - b) <= 100 * eps(max(abs(a), abs(b)))

"""
    on_fixed_step(t0, tf, dt, τ) -> Bool

spec/plan.md §7.3's test, exactly: `λ(τ, t_f)`; or, with `r` the integer
nearest `(τ − t₀)/dt`, some `k ∈ {r − 1, r, r + 1}`, `k ≥ 1`, has
`b = t₀ + k·dt` with `λ(τ, b)`, and the macro step from `t₀ + (k − 1)·dt`
(`t₀` for `k = 1`) is not a stop step (spec/methods.md §10).
"""
function on_fixed_step(t0::Float64, tf::Float64, dt::Float64, τ::Float64)
    lands_near(τ, tf) && return true
    q = (τ - t0) / dt
    isfinite(q) || return false
    r = round(Int, q)
    for k in (r - 1, r, r + 1)
        k >= 1 || continue
        b = t0 + k * dt
        lands_near(τ, b) || continue
        _, isstop = stop_rule(k == 1 ? t0 : t0 + (k - 1) * dt, dt, tf)
        isstop || return true
    end
    return false
end

"""Refuse unless `name` is a `kind` (`:state`, `:parameter`, `:observed`) of the flattened model (rule 2)."""
function need_kind(m::PlanModel, name, kind::Symbol, at::AbstractString, what::AbstractString)
    k = name_kind(m, String(name))
    k === nothing && refuse("name_unresolved", at, "$what $name is not a name of the flattened model")
    k === kind || refuse("name_wrong_kind", at, "$what $name is a $k, not a $kind")
    return nothing
end

"""
The duration keys of a schedule node, with their pointers, in the order rule 2
checks them: `dt`, `control.dt0`, `dtmin`, `dtmax`, `period`, `phase`, each
`limits[i].max` in order, then each `frozen[i]`'s `period` and `phase` in
order (the order the Rust planner uses; §7.1 does not give one).
"""
function node_durations(n::SNode)
    out = Tuple{Any, String}[]
    spec = n.spec
    ctrl = is_leaflike(n) ? get(spec, "control", Dict{String, Any}()) : Dict{String, Any}()
    is_leaflike(n) && haskey(spec, "dt") && !(spec["dt"] in ("step", "accumulated")) && push!(out, (spec["dt"], nptr(n, "dt")))
    for k in ("dt0", "dtmin", "dtmax")
        haskey(ctrl, k) && push!(out, (ctrl[k], nptr(n, "control", k)))
    end
    n.kind == "every" && push!(out, (spec["period"], nptr(n, "period")))
    n.kind == "every" && haskey(spec, "phase") && spec["phase"] != 0 && push!(out, (spec["phase"], nptr(n, "phase")))
    if n.kind == "subcycle"
        for (i, l) in enumerate(get(spec, "limits", Any[]))
            l isa AbstractDict && haskey(l, "max") && push!(out, (l["max"], nptr(n, "limits", i - 1, "max")))
        end
    end
    body = is_split(n) ? spec["split_explicit"] : spec
    at = is_split(n) ? nptr(n, "split_explicit", "frozen") : nptr(n, "frozen")
    for (i, f) in enumerate(get(body, "frozen", Any[]))
        f isa AbstractDict || continue
        push!(out, (f["period"], jptr(at, i - 1, "period")))
        haskey(f, "phase") && f["phase"] != 0 && push!(out, (f["phase"], jptr(at, i - 1, "phase")))
    end
    return out
end

"""
    check_names(ctx, nodes)

Rule 2 as spec/plan.md §7.1 orders it, for the names §5.1.3 has not checked:
operators' `bind_dt` keys; the parameter-name durations of `step` and
`output`; per node in tree order its durations, `bind_dt` keys, per-variable
`control.abstol` keys, the names it gives and `domain.nonnegative` entries;
then the `precision` keys. Durations are read through [`plan_duration`](@ref), which also refuses
a parameter default that is not a positive finite number (`run_config_invalid`).

One node's own durations are checked in [`node_durations`](@ref)'s order.
"""
function check_names(ctx, nodes)
    m, ops, config = ctx.model, ctx.ops, ctx.config
    opdefs = get(config, "operators", Dict{String, Any}())
    for o in sort!(String.(collect(keys(opdefs))))
        bd = get(opdefs[o], "bind_dt", nothing)
        bd === nothing && continue
        for k in sort!(String.(collect(keys(bd))))
            need_kind(m, k, :parameter, jptr("/operators", o, "bind_dt", k), "bind_dt key")
        end
    end
    step = get(config, "step", Dict{String, Any}())
    haskey(step, "dt") && plan_duration(m, step["dt"], "/step/dt")
    for (i, l) in enumerate(get(step, "limits", Any[]))
        l isa AbstractDict && haskey(l, "max") && plan_duration(m, l["max"], jptr("/step/limits", i - 1, "max"))
    end
    haskey(step, "hit_multiples") && plan_duration(m, step["hit_multiples"], "/step/hit_multiples")
    haskey(step, "resolution") && plan_duration(m, step["resolution"], "/step/resolution")
    out = get(config, "output", Dict{String, Any}())
    haskey(out, "saveat") && plan_duration(m, out["saveat"], "/output/saveat")
    for (i, sk) in enumerate(get(out, "sinks", Any[]))
        haskey(sk, "saveat") && plan_duration(m, sk["saveat"], jptr("/output/sinks", i - 1, "saveat"))
    end
    for n in nodes
        for (d, at) in node_durations(n)
            plan_duration(m, d, at)
        end
        body = is_split(n) ? n.spec["split_explicit"] : n.spec
        at = is_split(n) ? nptr(n, "split_explicit", "bind_dt") : nptr(n, "bind_dt")
        if is_split(n) || is_leaflike(n)
            for k in sort!(collect(keys(get(body, "bind_dt", Dict()))))
                need_kind(m, k, :parameter, jptr(at, k), "bind_dt key")
            end
        end
        is_leaflike(n) || continue
        abstol = get(get(n.spec, "control", Dict{String, Any}()), "abstol", nothing)
        if abstol isa AbstractDict
            for k in sort!(String.(collect(keys(abstol))))
                need_kind(m, k, :state, nptr(n, "control", "abstol", k), "abstol key")
            end
        end
        check_abstol_names(m, n)
        nn = get(get(n.spec, "domain", Dict{String, Any}()), "nonnegative", nothing)
        if nn isa AbstractVector
            for (i, v) in enumerate(nn)
                need_kind(m, v, :state, nptr(n, "domain", "nonnegative", i - 1), "domain.nonnegative entry")
            end
        end
    end
    ids = Set(n.id for n in nodes)
    for k in sort!(String.(collect(keys(get(config, "precision", Dict{String, Any}())))))
        (k == "default" || haskey(ops, k) || k in ids) || refuse(
            "name_unresolved", jptr("/precision", k),
            "precision key $k names no operator, node or default"
        )
    end
    return nothing
end

"""Validate increment bindings against the earlier children of their sequence."""
function check_increments(ctx, n::SNode, earlier = SNode[])
    seen = Set{String}()
    m = ctx.model
    method = get(n.spec, n.kind == "solve" ? "method" : "initialize", Dict())
    recover = get(method, "recover", Any[])
    for (i, binding) in enumerate(get(n.spec, "uses_increment", Any[]))
        at = nptr(n, "uses_increment", i - 1)
        from = binding["from"]
        any(c -> c.id == from, earlier) || refuse(
            "increment_source_invalid", jptr(at, "from"), "$from is not an earlier child of the same sequence"
        )
        states = binding["states"]
        for param in sort!(String.(collect(keys(states))))
            loc = jptr(at, "states", param)
            state = String(states[param])
            need_kind(m, param, :parameter, loc, "increment parameter")
            need_kind(m, state, :state, loc, "increment state")
            step_bound = if n.kind == "map"
                haskey(get(ctx.maps[n.spec["map"]], "bind_dt", Dict()), param)
            elseif is_leaflike(n)
                any(b -> b[1] == param, leaf_bindings(n, ctx.ops))
            else
                false
            end
            (
                haskey(get(n.spec, "bind_dt", Dict()), param) || step_bound || param in seen || is_forcing(m, param) ||
                    get(m.shapes, param, String[]) != get(m.shapes, state, String[])
            ) && refuse(
                "increment_binding_invalid", loc,
                "increment $state needs a parameter $param with the same shape and no other binding in this node"
            )
            recovery_scales(recover, param) && refuse(
                "increment_binding_invalid", loc, "recover cannot scale the increment-bound parameter $param"
            )
            push!(seen, param)
        end
    end
    for (i, child) in enumerate(n.children)
        check_increments(ctx, child, n.kind == "sequence" ? view(n.children, 1:(i - 1)) : SNode[])
    end
    return nothing
end

"""
    check_schedule(ctx, root)

spec/plan.md §7.1: the schedule's unsupported constructs in tree order, then
observed `step.limits` entries in written order, then spec/run-config.md §8
rules 2, 3, 5–9, 12, 13, 15 and 19 in rule order.
"""
function check_schedule(ctx, root::SNode)
    m, ops, config = ctx.model, ctx.ops, ctx.config
    nodes = allnodes(root)
    # §7.1 (D132): an observed limit resolves to a scalar observed, and gets a
    # limit document (§6.8).
    function observed_limit(l, at)
        need_kind(m, l, :observed, at, "step limit")
        isempty(observed_shape(m, String(l))) ||
            refuse("name_wrong_kind", at, "step limit $l is an array observed; a limit is a scalar")
        String(l) in ctx.limits || push!(ctx.limits, String(l))
        return nothing
    end
    if haskey(config, "adjoint")
        for n in nodes
            haskey(n.spec, "uses_increment") && refuse(
                "unsupported_increment_adjoint", nptr(n, "uses_increment"), "an adjoint through a step increment is not implemented"
            )
        end
    end
    # Unsupported constructs, tree order (§0.1).
    for n in nodes
        n.kind == "map" && haskey(config, "adjoint") && refuse(
            "unsupported_map_adjoint", nptr(n),
            "the run config has adjoint and the schedule has a map node; a map's map_vjp needs its map document's Jacobian, which is not yet emitted (spec/plan.md §6.8)"
        )
        is_split(n) && haskey(config, "adjoint") && refuse(
            "unsupported_split_explicit", nptr(n), "the adjoint of split_explicit is not implemented (spec/adjoint.md §5.9)"
        )
        # D196: the reverse pass through each group's substeps is not specified.
        is_grouped_subcycle(n) && haskey(config, "adjoint") && refuse(
            "unsupported_subcycle_adjoint", nptr(n, haskey(n.spec, "group") ? "group" : "tolerance"),
            "subcycle $(n.id) has group or tolerance, and the run has an adjoint; the reverse pass through its groups' substeps is not implemented (D196)"
        )
        # §0.1, D97: column lane pools are specified but not yet implemented
        # (spec/partitioning.md §2.5).
        if n.kind == "leaf"
            scope = local_scope(n)
            scope !== nothing && leaf_class(ctx, n) === :column && refuse(
                "unsupported_dt_scope", nptr(n, "control", "dt_scope"),
                "leaf $(n.id): dt_scope \"$scope\" on a column leaf needs column lane pools, which are not yet implemented (spec/partitioning.md §2.5)"
            )
        end
        if n.kind == "subcycle" && haskey(n.spec, "limits")
            for (i, l) in enumerate(n.spec["limits"])
                l isa AbstractString && observed_limit(l, nptr(n, "limits", i - 1))
            end
        end
    end
    step = get(config, "step", Dict{String, Any}())
    for (i, l) in enumerate(get(step, "limits", Any[]))
        l isa AbstractString && observed_limit(l, jptr("/step/limits", i - 1))
    end
    sort!(ctx.limits)
    # §7.1 (D182): the expression limits, step.limits then the subcycles' in
    # tree order, entries in written order.
    seen = Set{String}()
    lists = Any[(get(step, "limits", Any[]), "/step/limits", String[])]
    for n in nodes
        n.kind == "subcycle" && haskey(n.spec, "limits") && push!(lists, (n.spec["limits"], nptr(n, "limits"), subcycle_group(n)))
    end
    for (list, base, G) in lists, (i, l) in enumerate(list)
        (l isa AbstractDict && haskey(l, "expr")) || continue
        at = jptr(base, i - 1)
        name = String(get(l, "name", ""))
        name in seen && refuse("limit_expr_invalid", jptr(at, "name"), "the expression limit name $name is used twice")
        push!(seen, name)
        r = expr_limit_top_shape(m, l["expr"], Set{String}())
        r isa Tuple && refuse(r[1], jptr(at, "expr"), r[2])
        # D196: an array limit of a grouped subcycle holds each group set once.
        why = grouped_limit_invalid(m, r, G)
        why === nothing || refuse("limit_expr_invalid", jptr(at, "expr"), why)
    end
    # Rule 2: names.
    check_names(ctx, nodes)
    # Rule 3: operator names, per node its leaf list, frozen entries, then imex
    # entries (every leaf, whatever its alg; §7.1).
    for n in nodes, (o, p) in vcat(operator_refs(n), frozen_refs(n), imex_refs(n))
        haskey(ctx.maps, o) && refuse(
            "operator_kind_mismatch", p, "operator $o is a map operator; only a map node applies it (spec/plan.md §5.1.5)"
        )
        haskey(ops, o) || refuse(
            "operator_undefined", p,
            "the schedule names operator $o, which is neither defined in the run config nor an existing default operator"
        )
    end
    # Rule 3 for a map node (D132) or a split node's stage map (D184).
    for n in nodes, (o, at) in map_refs(n)
        haskey(ctx.maps, o) && continue
        haskey(ops, o) && refuse("operator_kind_mismatch", at, "a map operator is required, and $o resolves to a term or algebraic operator")
        refuse("operator_undefined", at, "the run config does not define map operator $o")
    end
    for n in nodes
        is_split(n) || continue
        body = n.spec["split_explicit"]
        for key in ("scalar_bind_dt", "finish_bind_dt", "stage_map_bind_dt", "implicit_after_bind_dt")
            haskey(body, key) && refuse("run_config_invalid", nptr(n, "split_explicit", key), "$key is written by the planner")
        end
        for (o, at) in split_after_refs(n)
            is_algebraic(ops[o]) && refuse("operator_kind_mismatch", at, "implicit_after operator $o is algebraic")
        end
        for (o, at) in split_refs(n, "frozen_first")
            is_algebraic(ops[o]) && refuse("operator_kind_mismatch", at, "frozen_first operator $o is algebraic")
        end
        check_split_roles(body, o -> ops[o].writes) do msg, keys...
            refuse("split_explicit_invalid", nptr(n, "split_explicit", keys...), msg)
        end
        for (o, at) in split_refs(n, "frozen_first")
            haskey(ctx.held, o) && refuse("split_explicit_invalid", at, "frozen_first operator $o has held inputs in another node")
        end
    end
    # Rule 5 (§7.1, D84): advanced somewhere (a frozen entry counts), and named by
    # at most one leaf or coupled node (a frozen entry does not count); several
    # solve nodes may re-solve an algebraic operator (D201).
    advanced = Set{String}()
    for n in nodes, (o, _) in vcat(operator_refs(n), frozen_refs(n))
        push!(advanced, o)
    end
    mapped = Set{String}(o for n in nodes for (o, _) in map_refs(n))
    for o in sort!(vcat(collect(keys(ops)), collect(keys(ctx.maps))))
        haskey(ctx.maps, o) && (
            o in mapped || refuse(
                "operator_not_advanced", jptr("/operators", o), "map operator $o is applied by no map node of the schedule"
            )
        )
        haskey(ctx.maps, o) && continue
        # D200: maps provide a mapped operator's unknowns; it is not solved.
        haskey(get(get(config, "operators", Dict{String, Any}()), o, Dict{String, Any}()), "mapped") && continue
        o in advanced || refuse(
            "operator_not_advanced", isempty(ops[o].pointer) ? "/schedule" : ops[o].pointer,
            "operator $o is advanced by no node of the schedule"
        )
    end
    # D201: an algebraic operator may be named by several solve nodes, each a
    # re-solve, but not by a solve node and another node.
    named = Set{String}()
    solved = Set{String}()
    for n in nodes, (o, p) in operator_refs(n)
        n.kind == "solve" && o in solved && continue
        o in named && refuse("operator_advanced_twice", p, "operator $o is advanced twice in one invocation")
        push!(named, o)
        n.kind == "solve" && push!(solved, o)
    end
    # Rule 19 (spec/plan.md §7.1, §5.9.2), then rule 18's checks that need no derivative.
    check_algebraic_schedule(ctx, nodes)
    # Rule 6 (§7.1): the imex partition of a leaf whose written alg is IMEXEuler
    # (an "auto" leaf resolved to IMEXEuler is not checked here; an imex key on
    # a leaf of another method is ignored). Missing imex is refused at the
    # leaf's pointer, a bad partition at its /imex. Rule 3 has already checked
    # that its operator names are defined.
    for n in nodes
        is_leaflike(n) && get(n.spec, "alg", "auto") == "IMEXEuler" || continue
        haskey(n.spec, "imex") || refuse(
            "imex_partition_invalid", nptr(n),
            "an IMEXEuler leaf needs imex; there is no default partition"
        )
        expand_imex(n, ops)
    end
    # Rule 7: node ids.
    seen = Set{String}()
    for n in nodes
        if haskey(n.spec, "id")
            id = String(n.spec["id"])
            occursin(_NODE_PATH_RE, id) && id != n.path && refuse(
                "node_id_reserved", nptr(n, "id"),
                "id $id has the form of a node path, and this node's path is $(n.path)"
            )
            id in seen && refuse("duplicate_node_id", nptr(n, "id"), "two nodes have the id $id")
        end
        push!(seen, n.id)
    end
    # Rule 8: hold: tendency needs a single leaf child.
    for n in nodes
        n.kind == "every" && get(n.spec, "hold", "none") == "tendency" && n.children[1].kind != "leaf" &&
            refuse("hold_tendency_child_not_leaf", nptr(n, "every"), "an every with hold: tendency needs a single leaf as its child")
    end
    # Rule 9: tstops on a fixed step.dt (§7.3's test).
    if !isempty(sink_cadences(m, get(ctx.config, "output", Dict()))) && !("output" in get(step, "hit", []))
        refuse("run_config_invalid", "/step/hit", "configured sink times require output in step.hit")
    end
    # Restart times (D198) are tstops named by `restart` in step.hit, and a
    # restart is taken at a macro-step boundary, so under `dt` each falls on
    # one even when the root lands on stops itself.
    restart_every = get(get(ctx.config, "restart", Dict()), "every", nothing)
    if restart_every !== nothing && !("restart" in get(step, "hit", []))
        refuse("run_config_invalid", "/step/hit", "restart times require restart in step.hit")
    end
    if haskey(step, "dt") && restart_every !== nothing
        dt = plan_duration(m, step["dt"], "/step/dt")
        d = plan_duration(m, restart_every, "/restart/every")
        t0, tf = ctx.time
        for τ in output_times(d, t0, tf)
            on_fixed_step(t0, tf, dt, τ) || refuse(
                "tstop_off_fixed_step", "/restart/every",
                "restart time $τ s is off the fixed step $dt s"
            )
        end
    end
    if haskey(step, "dt")
        dt = plan_duration(m, step["dt"], "/step/dt")
        lands_inside = is_leaflike(root) && (!haskey(root.spec, "dt") || !(root.spec["dt"] in ("step", "accumulated")))
        if !lands_inside
            t0, tf = ctx.time
            for (τ, at) in tstops_known(ctx)
                on_fixed_step(t0, tf, dt, τ) || refuse(
                    "tstop_off_fixed_step", at,
                    "tstop $τ s is not t₀ plus a multiple of step.dt = $dt s, and the schedule root cannot land on it"
                )
            end
        end
    end
    # Rule 12: step control.
    if !haskey(step, "dt") && !haskey(step, "limits")
        (is_leaflike(root) && !haskey(root.spec, "dt")) || refuse(
            "step_control_missing", "/step",
            "step has neither dt nor limits, and the schedule root is not a single adaptive leaf or coupled node"
        )
    end
    # A leading node (D182, D196): a solve, or a map without a bind_dt (on
    # the node, its map operator's entry or the run config's operator), which
    # needs no step size.
    opdefs = get(config, "operators", Dict{String, Any}())
    nonempty(x) = x isa AbstractDict && !isempty(x)
    leading(c) = c.kind == "solve" || (
        c.kind == "map" && !nonempty(get(c.spec, "bind_dt", nothing)) &&
            !nonempty(get(get(ctx.maps, String(c.spec["map"]), Dict{String, Any}()), "bind_dt", nothing)) &&
            !nonempty(get(get(opdefs, String(c.spec["map"]), Dict{String, Any}()), "bind_dt", nothing))
    )
    # Rule 12 (D182): a subcycle's after names a child of its sequence, a
    # leading node with only leading nodes before it.
    for n in nodes
        (n.kind == "subcycle" && haskey(n.spec, "after")) || continue
        a, at, c1 = String(n.spec["after"]), nptr(n, "after"), n.children[1]
        j = c1.kind == "sequence" ? findfirst(c -> c.id == a, c1.children) : nothing
        j === nothing && refuse("step_after_invalid", at, "the subcycle's after $a is not a child of its sequence")
        for c in c1.children[1:j]
            leading(c) || refuse(
                "step_after_invalid", at,
                "node $(c.id), at or before the subcycle's after $a in its sequence, is not a solve node or a map node without bind_dt: it would run before its substep's size is known"
            )
        end
    end
    # Rule 12: step.after names a child of the root sequence, a leading node
    # with only leading nodes before it (D138).
    if haskey(step, "after")
        a = String(step["after"])
        j = root.kind == "sequence" ? findfirst(c -> c.id == a, root.children) : nothing
        j === nothing && refuse("step_after_invalid", "/step/after", "step.after $a is not a child of the schedule's root sequence")
        for c in root.children[1:j]
            leading(c) || refuse(
                "step_after_invalid", "/step/after",
                "node $(c.id), at or before step.after $a in the root sequence, is not a solve node or a map node without bind_dt: it would run before its step size is known"
            )
        end
    end
    # §7.3 (rule 17): an operator that reads a discrete data-fed parameter
    # needs forcing_refresh in step.hit, checked after rule 12.
    check_forcing_refresh(ctx, step)
    # Rule 13: adaptive leaves need an error estimate.
    for n in nodes
        is_leaflike(n) || continue
        alg = get(n.spec, "alg", "auto")
        (alg == "auto" || haskey(n.spec, "dt")) && continue
        # D166: BackwardEuler solved as one linearly implicit step has none.
        linearized = alg == "BackwardEuler" && get(n.spec, "implicit_solve", "converged") == "linearized"
        has_error_estimate(TABLEAUS[alg]) && !linearized || refuse(
            "adaptive_without_error_estimate", nptr(n, "alg"),
            "$alg has no embedded error estimate, so the leaf must give dt (D52)"
        )
    end
    # Rule 15: a "leaf" binding on an adaptive leaf needs control.dt0.
    for n in nodes
        is_leaflike(n) && !haskey(n.spec, "dt") || continue
        haskey(get(n.spec, "control", Dict{String, Any}()), "dt0") && continue
        for (p, k, at) in leaf_bindings(n, ops)
            k == "leaf" && refuse(
                "bind_dt_leaf_without_dt0", at,
                "parameter $p is bound to the leaf step on an adaptive leaf without control.dt0 (spec/methods.md §9)"
            )
        end
    end
    check_rule_19(ctx, nodes)
    check_rule_24(ctx, nodes)
    check_increments(ctx, root)
    # Rule 23 (D196), right after rule 21.
    check_groups(ctx, nodes)
    check_abstol(ctx, nodes)
    return nothing
end

"""A leaf's or coupled node's `control.dt_scope` when it is `cell` or `shard`, else `nothing`."""
function local_scope(n::SNode)
    s = get(get(n.spec, "control", Dict{String, Any}()), "dt_scope", nothing)
    return s in ("cell", "shard") ? String(s) : nothing
end

"""
The class of a leaf or coupled node (§5.5.3): the coarsest locality of its
operators. An operator the run config does not define (rule 3 refuses it)
is left out; `:pointwise` when none is defined.
"""
function leaf_class(ctx, n::SNode)
    cls = :pointwise
    for o in leaf_ops(n)
        haskey(ctx.ops, o) && (cls = coarser(cls, need_locality(ctx.ops[o])))
    end
    return cls
end

"""
The `structure.block` of each of a leaf's operators, or `nothing` when one
has none (only a test backend gives no structure; such an operator has no
block, as one without `structure.block`).
"""
function leaf_blocks(ctx, n::SNode)
    blocks = Any[]
    for o in leaf_ops(n)
        op = get(ctx.ops, o, nothing)
        op === nothing && return nothing
        s = op.structure
        (s === nothing || !haskey(s, "block")) && return nothing
        push!(blocks, s["block"])
    end
    return blocks
end

"""The states the leaf advances, including frozen-only writes, in code-point order."""
function leaf_written(ctx, n::SNode)
    names = vcat(leaf_ops(n), first.(frozen_refs(n)))
    return sort!(unique!(reduce(vcat, (ctx.ops[o].writes for o in names); init = String[])))
end

"""
    block_storage_kind(ctx, n) -> Symbol or nothing

The block storage a leaf's operators and states allow (spec/operator-interface.md
§8.3), whatever its class and kind: `:block_diagonal` when every operator has
a `structure.block` of class `block_diagonal` (one that names no cell axes)
and the leaf's states are all of one shape; else `:cell_block` (D179) when
every operator has a `structure.block`, those of class `cell_block` all name
the same cell axes (and there is at least one), and each of the leaf's
states holds every cell axis at exactly one dimension, with the same extents
along them; else `nothing`.
"""
function block_storage_kind(ctx, n::SNode)
    blocks = leaf_blocks(ctx, n)
    blocks === nothing && return nothing
    written = leaf_written(ctx, n)
    named = unique([String.(b["cell_axes"]) for b in blocks if haskey(b, "cell_axes")])
    if isempty(named)
        return length(unique([get(ctx.model.shapes, s, String[]) for s in written])) <= 1 ? :block_diagonal : nothing
    end
    length(named) == 1 || return nothing
    axes = only(named)
    exts = Set{Vector{Int}}()
    for x in written
        sh = get(ctx.model.shapes, x, String[])
        all(a -> count(==(a), sh) == 1, axes) || return nothing
        push!(exts, [ctx.model.sizes[a] for a in axes])
    end
    return length(exts) <= 1 ? :cell_block : nothing
end

"""
Whether a leaf's Jacobian storage is `block_diagonal`
(spec/operator-interface.md §8.3): a pointwise `leaf` (not `coupled`) of
[`block_storage_kind`](@ref) `:block_diagonal`.
"""
block_storage(ctx, n::SNode) = n.kind == "leaf" && leaf_class(ctx, n) === :pointwise && block_storage_kind(ctx, n) === :block_diagonal

"""Whether a leaf has a `bind_dt: "leaf"` parameter, its own or an operator's."""
binds_leaf_step(ctx, n::SNode) = any(b -> b[2] == "leaf", leaf_bindings(n, ctx.ops))

"""
The `dt_scope` an omitted or `"auto"` one resolves to (§5.5.3, D97): `cell`
for a leaf with `block_diagonal` storage and no `bind_dt: "leaf"` parameter
(one scalar cannot hold several cells' step sizes), `global` otherwise.
"""
function default_dt_scope(ctx, n::SNode)
    # D196: inside a subcycle with group or tolerance the group steps alone.
    n.path in ctx.grouped_leaves && return "global"
    any(o -> haskey(ctx.held, o), leaf_ops(n)) && return "global"
    any(r -> haskey(ctx.held, first(r)), frozen_refs(n)) && return "global"
    return block_storage(ctx, n) && !binds_leaf_step(ctx, n) && lanes_cover(ctx, n) && has_cells(ctx, n) ? "cell" : "global"
end

"""Whether the leaf's state variables have index sets, so that it has cells to step alone (D147); a leaf of scalars has none."""
function has_cells(ctx, n::SNode)
    written = unique!(reduce(vcat, (ctx.ops[o].writes for o in leaf_ops(n) if haskey(ctx.ops, o)); init = String[]))
    return any(x -> !isempty(get(ctx.model.shapes, x, String[])), written)
end

"""
Whether every array state of the model is over the index sets of the leaf's
state variables (D135): EarthSciAST's cell lanes need every state the
derived documents hold over the lane sets, and those hold every model state
(§6.1.2). The first array state over other index sets, or `nothing`.
"""
function lanes_uncovered(ctx, n::SNode)
    written = unique!(reduce(vcat, (ctx.ops[o].writes for o in leaf_ops(n) if haskey(ctx.ops, o)); init = String[]))
    isempty(written) && return nothing
    sets = get(ctx.model.shapes, first(written), String[])
    for s in sort(collect(ctx.model.states))
        sh = get(ctx.model.shapes, s, String[])
        (isempty(sh) || Set(sh) == Set(sets)) || return s
    end
    return nothing
end
lanes_cover(ctx, n::SNode) = lanes_uncovered(ctx, n) === nothing

"""
    check_rule_19(ctx, nodes)

spec/run-config.md §8 rule 19 (spec/partitioning.md §2.1, §6.2; D97, D104),
nodes in tree order, each checked for `dt_scope_not_local`, then
`dt_scope_bind_dt`, then `reshard_without_shard_scope`.
"""
function check_rule_19(ctx, nodes)
    for n in nodes
        is_leaflike(n) || continue
        scope = local_scope(n)
        at = nptr(n, "control", "dt_scope")
        if scope !== nothing
            cls = leaf_class(ctx, n)
            why = n.kind == "coupled" ? "a coupled node is not sharded" :
                cls in (:stencil, :global) ? "its cells read each other within a step" :
                cls === :pointwise && !block_storage(ctx, n) ? "its Jacobian storage is not block_diagonal, so it has no cells" :
                !lanes_cover(ctx, n) ? "the model's state $(lanes_uncovered(ctx, n)) is not over the leaf's cells, which cell lanes need (D135)" :
                nothing
            why === nothing || refuse("dt_scope_not_local", at, "node $(n.id): dt_scope \"$scope\": $why")
            binds_leaf_step(ctx, n) && refuse(
                "dt_scope_bind_dt", at,
                "leaf $(n.id): dt_scope \"$scope\" with a bind_dt \"leaf\" parameter, which cannot hold several step sizes at once"
            )
        end
        r = get(get(n.spec, "partition", Dict{String, Any}()), "reshard", "none")
        if r != "none"
            given = get(get(n.spec, "control", Dict{String, Any}()), "dt_scope", "auto")
            resolved = given == "auto" ? default_dt_scope(ctx, n) : String(given)
            resolved == "shard" || refuse(
                "reshard_without_shard_scope", nptr(n, "partition", "reshard"),
                "leaf $(n.id): partition.reshard needs dt_scope \"shard\", not \"$resolved\""
            )
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# The reference step (§5.5.4)

"""
    reference_steps(ctx, root) -> Dict{String, Float64}

Δ for every leaf and coupled node, by node id (spec/plan.md §5.5.4): the
root receives `step.dt` when fixed, else the smallest `{"max": d}` of
`step.limits`, else `t_f − t₀`; a `sequence` passes Δ on; a `strang` Δ/2 to
all children but the last, which gets Δ; a `subcycle` Δ/n, or with `limits`
the smaller of Δ and its smallest `{"max": d}`; an `every` its `period`. A
leaf's Δ is its numeric `dt` if it has one.
"""
function reference_steps(ctx, root::SNode)
    m = ctx.model
    step = get(ctx.config, "step", Dict{String, Any}())
    t0, tf = ctx.time
    maxes(ls, base) = [plan_duration(m, l["max"], jptr(base, i - 1, "max")) for (i, l) in enumerate(ls) if l isa AbstractDict && haskey(l, "max")]
    Δroot = if haskey(step, "dt")
        plan_duration(m, step["dt"], "/step/dt")
    elseif haskey(step, "limits") && !isempty(maxes(step["limits"], "/step/limits"))
        minimum(maxes(step["limits"], "/step/limits"))
    else
        tf - t0
    end
    out = Dict{String, Float64}()
    function walk(n::SNode, Δ)
        return if is_leaflike(n)
            dt = get(n.spec, "dt", nothing)
            out[n.id] = (dt === nothing || dt in ("step", "accumulated")) ? Δ : plan_duration(m, dt, nptr(n, "dt"))
        elseif n.kind == "sequence"
            foreach(c -> walk(c, Δ), n.children)
        elseif n.kind == "strang"
            for (i, c) in enumerate(n.children)
                walk(c, i == length(n.children) ? Δ : Δ / 2)
            end
        elseif n.kind == "subcycle"
            if haskey(n.spec, "n")
                walk(n.children[1], Δ / n.spec["n"])
            else
                ms = maxes(get(n.spec, "limits", Any[]), nptr(n, "limits"))
                walk(n.children[1], isempty(ms) ? Δ : min(Δ, minimum(ms)))
            end
        elseif n.kind == "every"
            walk(n.children[1], plan_duration(m, n.spec["period"], nptr(n, "period")))
        end
    end
    walk(root, Δroot)
    return out
end

# ---------------------------------------------------------------------------
# Stiffness (§5.5.2) and methods (§5.5.3)

const _FORMS_J = (:rosenbrock, :sdirk, :imex, :theta)

"""Whether a method forms a Jacobian (Rosenbrock, SDIRK, IMEXEuler, Theta): the stiff methods of §5.5.2 rule 1."""
forms_jacobian(alg::AbstractString) = TABLEAUS[alg].family in _FORMS_J

"""The leaf or coupled node that advances each operator (its leaf list or a frozen entry)."""
function advancing_leaf(root::SNode)
    out = Dict{String, SNode}()
    for n in allnodes(root)
        is_leaflike(n) || continue
        for (o, _) in vcat(operator_refs(n), frozen_refs(n))
            out[o] = n
        end
    end
    return out
end

"""
    operator_stiffness!(ctx, root, Δ)

spec/plan.md §5.5.2: per operator, `{class, source}` by the first rule that
applies: `run_config` (its leaf names a method), `reaction_systems` (a term
with a single component origin that is a reaction system), `solver_hint`
(pointwise and `solver.stiffness` `"high"`), `gershgorin` (`ρΔ ≥ 10`, the
bound from the backend).
"""
function operator_stiffness!(ctx, root::SNode, Δ::Dict{String, Float64})
    leaf_of = advancing_leaf(root)
    fonly = frozen_only(root)
    # D175: the operators a split node advances; its frozen operators are
    # classified as frozen (D151) below, as Rust's planner does.
    split_advanced = Set{String}(o for n in allnodes(root) if is_split(n) for (o, _) in operator_refs(n))
    hint = ctx.model.file.solver === nothing ? nothing : ctx.model.file.solver.stiffness
    stiff = Dict{String, Tuple{Symbol, String}}()
    for o in sort!(collect(keys(ctx.ops)))
        op = ctx.ops[o]
        is_algebraic(op) && continue            # an algebraic operator has no stiffness (§5.5.2)
        # A split advancing use takes precedence over a leaf's frozen reference.
        if o in split_advanced
            stiff[o] = (:nonstiff, "split_explicit")
            continue
        end
        if !haskey(leaf_of, o) && o in fonly
            stiff[o] = (:nonstiff, "frozen")       # D151, as below
            continue
        end
        n = leaf_of[o]
        alg = get(n.spec, "alg", "auto")
        stiff[o] = if alg != "auto"
            (forms_jacobian(alg) ? :stiff : :nonstiff, "run_config")
        elseif any(
                t -> length(t.origins) == 1 && t.origins[1].component !== nothing &&
                    t.origins[1].component in ctx.model.reaction_systems, op.terms
            )
            (:stiff, "reaction_systems")
        elseif need_locality(op) === :pointwise && hint == "high"
            (:stiff, "solver_hint")
        elseif o in fonly
            # D151: an operator run only frozen has no Jacobian, so no
            # Gershgorin bound; its tendency is an explicit constant of each
            # step, and no leaf's strategy reads its stiffness.
            (:nonstiff, "frozen")
        else
            rf = with_op_model(() -> jacobian_reads_forcing(ctx.backend, ctx, op), ctx, op.name)
            rf === nothing && throw(PlannerStageError("whether operator $o's Jacobian reads data needs its EarthSciASTDiff bands"))
            rf && refuse(
                "auto_stiffness_reads_forcing", nptr(n),
                "operator $o's stiffness would be classified by its Gershgorin bound, but its Jacobian reads a data-fed parameter, " *
                    "whose sampled values are synthetic; name the alg of the leaf that advances it (spec/plan.md §5.5.2, D87)"
            )
            ρ = gershgorin_bound(ctx.backend, ctx, op)
            ρ === nothing && throw(PlannerStageError("the Gershgorin bound of operator $o needs its EarthSciASTDiff Jacobian document"))
            (ρ * Δ[n.id] >= 10 ? :stiff : :nonstiff, "gershgorin")
        end
    end
    return stiff
end

"""
    leaf_block_size(ctx, n, at) -> Int

The number of scalar unknowns per block (§5.5.3). A block holds one element
per written state with block_diagonal storage, or every element of those
states at one cell of the shared cell axes with cell_block storage (D179).
"""
function leaf_block_size(ctx, n::SNode, at)
    for o in leaf_ops(n)
        s = ctx.ops[o].structure
        s === nothing && throw(PlannerStageError("the block size of leaf $(n.id) needs operator $o's structure (EarthSciASTDiff)"))
        haskey(s, "block") || refuse(
            "auto_strategy_unavailable", at,
            "operator $o has no structure.block, so leaf $(n.id) has no block_diagonal or cell_block storage for block_lu"
        )
    end
    storage = block_storage_kind(ctx, n)
    storage === nothing && refuse(
        "auto_strategy_unavailable", at,
        "leaf $(n.id)'s states are neither all scalars nor all arrays of one shape, nor all over its operators' cell axes, so it has no block_diagonal or cell_block storage for block_lu"
    )
    written = leaf_written(ctx, n)
    storage === :block_diagonal && return length(written)
    axes = first(b["cell_axes"] for b in leaf_blocks(ctx, n) if haskey(b, "cell_axes"))
    return sum(x -> prod((ctx.model.sizes[a] for a in ctx.model.shapes[x] if !(a in axes)); init = 1), written)
end

"""
A column leaf's `linsolve` by §5.5.3's table: the block row when every
operator has `structure.block` (its Jacobian keeps every coupling inside a
cell, D224: the leaf is column only by what it reads at other cells) and the
leaf's states allow block storage (D227); otherwise `banded`.
"""
function _column_linsolve(ctx, n::SNode, at)
    blocked = all(o -> ctx.ops[o].structure !== nothing && haskey(ctx.ops[o].structure, "block"), leaf_ops(n))
    blocked && block_storage_kind(ctx, n) !== nothing && return _pointwise_linsolve(leaf_block_size(ctx, n, at))
    return Dict{String, Any}("banded" => Dict{String, Any}())
end

_pointwise_linsolve(size::Int) = size <= 16 ? Dict{String, Any}("block_lu" => Dict{String, Any}("pivot" => true, "refine" => 0)) :
    Dict{String, Any}("sparse_block_lu" => Dict{String, Any}("refine" => 0))

"""The object form of a given `linsolve` with every option this spec defaults (§7.1)."""
function linsolve_object(ls)
    ls isa AbstractString && (ls = Dict{String, Any}(ls => Dict{String, Any}()))
    (k, v), = collect(ls)
    o = Dict{String, Any}(String(kk) => vv for (kk, vv) in v)
    if k == "block_lu"
        haskey(o, "pivot") || (o["pivot"] = true)
        haskey(o, "refine") || (o["refine"] = 0)
    elseif k == "sparse_block_lu"
        haskey(o, "refine") || (o["refine"] = 0)
    end
    return Dict{String, Any}(String(k) => o)
end

"""
    resolve_leaf(ctx, n, stiff) -> Dict

A leaf or coupled node written with exactly the keys of spec/plan.md §7.1,
`"auto"` resolved by §5.5.3.
"""
function resolve_leaf(ctx, n::SNode, stiff)
    m = ctx.model
    spec = n.spec
    names = leaf_ops(n)
    cls = reduce(coarser, (need_locality(ctx.ops[o]) for o in names))
    isstiff = any(o -> get(stiff, o, (:stiff, ""))[1] === :stiff, names)
    dae = is_solving(ctx, n)
    ctrl = get(spec, "control", Dict{String, Any}())
    given(d, k) = haskey(d, k) && d[k] != "auto"
    reltol = Float64(get(ctrl, "reltol", 1.0e-3))
    alg = get(spec, "alg", "auto")
    dae && alg == "auto" && (alg = "Rodas4")            # spec/run-config.md §4.3
    jac = given(spec, "jacobian") ? String(spec["jacobian"]) : nothing
    ls = given(spec, "linsolve") ? linsolve_object(spec["linsolve"]) : nothing
    imex = nothing
    at = nptr(n)
    if alg == "auto"
        if cls === :pointwise
            if isstiff
                # A Rosenbrock method takes `ft` from the operators'
                # time-derivative documents (§6.7, D102).
                alg = reltol >= 1.0e-3 ? "Rosenbrock23" : "Rodas4"
                jac === nothing && (jac = "symbolic")
                # The row needs block_diagonal or cell_block storage even
                # when linsolve is given.
                bsize = leaf_block_size(ctx, n, at)
                ls === nothing && (ls = _pointwise_linsolve(bsize))
            else
                alg = "Tsit5"
            end
        elseif cls === :column
            if isstiff
                alg = "TRBDF2"
                jac === nothing && (jac = "symbolic")
                ls === nothing && (ls = _column_linsolve(ctx, n, at))
            else
                alg = "Tsit5"
            end
        elseif cls === :stencil
            stiffcol = [o for o in names if need_locality(ctx.ops[o]) === :column && stiff[o][1] === :stiff]
            if isempty(stiffcol)
                alg = "SSPRK43"
            elseif haskey(spec, "dt")
                alg = "IMEXEuler"
                imex = ([o for o in names if !(o in stiffcol)], stiffcol)
                jac === nothing && (jac = "symbolic")
                ls === nothing && (ls = Dict{String, Any}("banded" => Dict{String, Any}()))
            else
                refuse(
                    "auto_strategy_unavailable", at,
                    "a stencil leaf with a stiff column operator and no dt has no M2 method (D71)"
                )
            end
        else
            isstiff && refuse("auto_strategy_unavailable", at, "a stiff global leaf has no M2 method (D71)")
            alg = "SSPRK43"
        end
    end
    formsJ = forms_jacobian(alg)
    # D143: an IMEXEuler leaf whose implicit part is column operators (with
    # any pointwise ones) defaults to the per-column banded solve.
    if formsJ && ls === nothing && alg == "IMEXEuler" && haskey(spec, "imex")
        impl = last(expand_imex(n, ctx.ops))
        locs = [need_locality(ctx.ops[o]) for o in impl]
        if any(==(:column), locs) && all(l -> l in (:column, :pointwise), locs)
            ls = Dict{String, Any}("banded" => Dict{String, Any}())
        end
    end
    if formsJ
        jac === nothing && (jac = "symbolic")
        if ls === nothing
            ls = cls === :pointwise ? _pointwise_linsolve(leaf_block_size(ctx, n, at)) :
                cls === :column ? _column_linsolve(ctx, n, at) :
                refuse(
                    "auto_strategy_unavailable", at,
                    "an implicit method on a $cls leaf with linsolve omitted has no M2 linear solver (D71)"
                )
        end
    end
    adaptive = !haskey(spec, "dt")
    out = Dict{String, Any}("id" => n.id, n.kind => names, "alg" => alg)
    if haskey(spec, "dt")
        out["dt"] = spec["dt"] in ("step", "accumulated") ? spec["dt"] : plan_duration(m, spec["dt"], nptr(n, "dt"))
    end
    c = Dict{String, Any}("reltol" => reltol)
    at_ = get(ctrl, "abstol", 1.0e-6)
    c["abstol"] = at_ isa AbstractDict ? Dict{String, Any}(String(k) => v for (k, v) in at_) : at_
    dims = abstol_dims(ctx, n)
    dims === nothing || (c["abstol_dims"] = dims)
    # `cell` for a pointwise leaf with block_diagonal storage and no bind_dt
    # "leaf" parameter (D17, D97), `global` for every other leaf; a given
    # scope is kept.
    c["dt_scope"] = given(ctrl, "dt_scope") ? ctrl["dt_scope"] : default_dt_scope(ctx, n)
    if adaptive
        c["controller"] = given(ctrl, "controller") ? ctrl["controller"] : "PI"
        c["maxiters"] = get(ctrl, "maxiters", 1000000)
        for k in ("dt0", "dtmin", "dtmax")
            haskey(ctrl, k) && (c[k] = plan_duration(m, ctrl[k], nptr(n, "control", k)))
        end
    else
        # §7.1: a leaf with a dt has no controller, dt0, dtmin or dtmax.
        haskey(ctrl, "maxiters") && (c["maxiters"] = ctrl["maxiters"])
    end
    out["control"] = c
    if formsJ
        out["jacobian"] = jac
        out["linsolve"] = ls
    end
    dom = get(spec, "domain", Dict{String, Any}())
    d = Dict{String, Any}("on_violation" => get(dom, "on_violation", "reject"), "check_stages" => get(dom, "check_stages", false))
    haskey(dom, "nonnegative") && (d["nonnegative"] = dom["nonnegative"])
    out["domain"] = d
    if alg == "IMEXEuler"
        # Rule 6 (check_schedule) has checked a written IMEXEuler leaf's imex.
        expl, impl = imex !== nothing ? imex : expand_imex(n, ctx.ops)
        out["imex"] = Dict{String, Any}("explicit" => expl, "implicit" => impl)
        out["implicit_solve"] = get(spec, "implicit_solve", "converged")
    end
    # D166, D199: a BackwardEuler or Theta leaf solved as one linearly implicit step says so.
    alg in ("BackwardEuler", "Theta") && haskey(spec, "implicit_solve") && (out["implicit_solve"] = spec["implicit_solve"])
    alg == "Theta" && (out["theta"] = spec["theta"])
    if haskey(spec, "frozen")
        out["frozen"] = Any[
            f isa AbstractString ? f : _frozen_entry(m, f, nptr(n, "frozen", i - 1))
                for (i, f) in enumerate(spec["frozen"])
        ]
    end
    # Its own bindings and its operators' (spec/run-config.md §4.4).
    bindings = leaf_bindings(n, ctx.ops)
    isempty(bindings) || (out["bind_dt"] = Dict{String, Any}(p => k for (p, k, _) in bindings))
    # D189, D210: its `freeze`, as given; a grouped subcycle's controller
    # reads it to find a lagged child.
    haskey(spec, "freeze") && (out["freeze"] = Any[String(o) for o in spec["freeze"]])
    if dae
        algs = node_algebraic_ops(ctx, n)
        meth = get(spec, "initialize", DEFAULT_INITIALIZE)
        # With several algebraic operators no one operator's structure
        # describes the initialization's system: "auto" is dense_lu (§7.1).
        if length(algs) > 1 && get(meth, "linsolve", "auto") == "auto"
            meth = merge(Dict{String, Any}(meth), Dict{String, Any}("linsolve" => "dense_lu"))
        end
        out["initialize"] = resolve_method(ctx, meth, ctx.ops[first(algs)])
    end
    return out
end

function _frozen_entry(m, f, at)
    e = Dict{String, Any}(String(k) => v for (k, v) in f)
    e["period"] = plan_duration(m, f["period"], jptr(at, "period"))
    if haskey(f, "phase")
        e["phase"] = f["phase"] == 0 ? 0 : plan_duration(m, f["phase"], jptr(at, "phase"))
    end
    return e
end

"""
    resolve_tree(ctx, n, stiff) -> Dict

The resolved schedule (spec/plan.md §7.1): every node with its `id`, leaves by
[`resolve_leaf`](@ref), `subcycle` with `n` or `limits` in seconds, `every`
with `period`, `phase` (default 0) and `hold` (default `none`).
"""
function resolve_tree(ctx, n::SNode, stiff)
    out = Dict{String, Any}("id" => n.id)
    if is_leaflike(n)
        out = resolve_leaf(ctx, n, stiff)
    elseif is_split(n)
        out["split_explicit"] = resolve_split(ctx, n)
    elseif n.kind == "solve"
        out = resolve_solve(ctx, n)
    elseif n.kind == "sequence" || n.kind == "strang"
        out[n.kind] = Any[resolve_tree(ctx, c, stiff) for c in n.children]
    elseif n.kind == "subcycle"
        out["subcycle"] = resolve_tree(ctx, n.children[1], stiff)
        if haskey(n.spec, "n")
            out["n"] = n.spec["n"]
        else
            haskey(n.spec, "limits") && (
                out["limits"] = Any[
                    l isa AbstractString ? String(l) : haskey(l, "expr") ? l :
                        Dict{String, Any}("max" => plan_duration(ctx.model, l["max"], nptr(n, "limits", i - 1, "max")))
                        for (i, l) in enumerate(n.spec["limits"])
                ]
            )
            resolve_subcycle_groups!(ctx, n, out)
            # Its leading solves (D182), as given.
            haskey(n.spec, "after") && (out["after"] = n.spec["after"])
            # Its own resolution (D142): seconds, or "none".
            if haskey(n.spec, "resolution")
                r = n.spec["resolution"]
                out["resolution"] = r == "none" ? "none" : plan_duration(ctx.model, r, nptr(n, "resolution"))
            end
        end
    elseif n.kind == "map"
        # §7.1 (D132): the operator's bind_dt on the node.
        o = String(n.spec["map"])
        out["map"] = o
        haskey(ctx.maps[o], "bind_dt") && (out["bind_dt"] = ctx.maps[o]["bind_dt"])
    elseif n.kind == "every"
        out["every"] = resolve_tree(ctx, n.children[1], stiff)
        out["period"] = plan_duration(ctx.model, n.spec["period"], nptr(n, "period"))
        ph = get(n.spec, "phase", 0)
        out["phase"] = ph == 0 ? 0 : plan_duration(ctx.model, ph, nptr(n, "phase"))
        out["hold"] = get(n.spec, "hold", "none")
    end
    haskey(n.spec, "uses_increment") && (out["uses_increment"] = n.spec["uses_increment"])
    return out
end

"""
    check_forcing_refresh(ctx, step)

spec/plan.md §7.3: a model in which some operator reads a data-fed
parameter of `discrete` cadence needs `forcing_refresh` in `step.hit`, else
`forcing_refresh_not_hit` at `/step/hit` (`/step` when `step` has no `hit`).
"""
function check_forcing_refresh(ctx, step::AbstractDict)
    m = ctx.model
    isempty(m.forcing) && return nothing
    hit = get(step, "hit", nothing)
    hit !== nothing && "forcing_refresh" in hit && return nothing
    for o in sort!(collect(keys(ctx.ops))), n in operator_forcing_reads(m, ctx.ops[o], get(ctx.held, o, nothing))
        m.forcing[n].cadence == "discrete" || continue
        refuse(
            "forcing_refresh_not_hit", hit === nothing ? "/step" : "/step/hit",
            "operator $o reads the time-varying data-fed parameter $n, so step.hit must name forcing_refresh: " *
                "a step must not cross a forcing epoch (spec/plan.md §7.3)"
        )
    end
    for (kind, readers) in (("step limit", limit_forcing(m, ctx.config)), ("map operator", map_forcing(m, ctx.config))), n in readers
        m.forcing[n].cadence == "discrete" || continue
        refuse(
            "forcing_refresh_not_hit", hit === nothing ? "/step" : "/step/hit",
            "a $kind reads the time-varying data-fed parameter $n, so step.hit must name forcing_refresh"
        )
    end
    return nothing
end


# ---------------------------------------------------------------------------
# Expression limits (spec/run-config.md §3.4, spec/plan.md §6.8, D182)

"""The limits of the macro step and every adaptive subcycle."""
limit_lists(config) = first.(limit_lists_grouped(config))

"""The limits of the macro step and every adaptive subcycle, each list with its subcycle's `group` sets (none for the step's)."""
function limit_lists_grouped(config)
    lists = Any[(get(get(config, "step", Dict{String, Any}()), "limits", Any[]), String[])]
    function walk(x)
        if x isa AbstractDict
            haskey(x, "subcycle") && haskey(x, "limits") &&
                push!(lists, (x["limits"], String[String(g) for g in get(x, "group", Any[])]))
            foreach(walk, values(x))
        elseif x isa AbstractVector
            foreach(walk, x)
        end
        return nothing
    end
    walk(get(config, "schedule", nothing))
    return lists
end

"""Every expression limit `(name, expr, group)` in code-point order of name, `group` its subcycle's group sets (D196; none for an ungrouped one)."""
function expr_limits(config)
    out = Dict{String, Any}()
    for (list, G) in limit_lists_grouped(config), l in list
        l isa AbstractDict && haskey(l, "expr") && (out[String(l["name"])] = (l["expr"], G))
    end
    return Tuple{String, Any, Vector{String}}[(k, out[k]...) for k in sort!(collect(keys(out)))]
end

"""Data-fed parameters used by observed or expression step limits."""
function limit_forcing(m::PlanModel, config)
    isempty(m.forcing) && return String[]
    refs = Set{String}()
    for list in limit_lists(config), l in list
        if l isa AbstractString
            push!(refs, String(l))
        elseif haskey(l, "expr")
            expression_refs = Set{String}()
            shape = expr_limit_top_shape(m, l["expr"], expression_refs)
            shape isa Tuple || union!(refs, expression_refs)
        end
    end
    return sort!(forcing_among(m, observed_closure(m, sort!(collect(refs)))))
end

"""
    expr_limit_shape(m, e, bound, refs) -> Vector{String} or (code, message)

The shape of an expression limit (D182), the model names it reads added to
`refs`: a number, `t` and an index name bound by an enclosing `faq` are
scalars; a model name has its variable's shape; `index` is a scalar; a `faq`
is one when it has no output indices (an array-valued `faq` is refused); any
other operator has the one shape of its array arguments, which must agree.
"""
function expr_limit_shape(m::PlanModel, e, bound::Set{String}, refs::Set{String})
    function name(s)
        (s in bound || s == "t") && return String[]
        name_kind(m, s) === nothing && return ("name_unresolved", "$s is not a name of the flattened model")
        push!(refs, s)
        return _name_shape(m, s)
    end
    e isa Number && return String[]
    e isa AbstractString && return name(String(e))
    e isa AbstractDict || return ("limit_expr_invalid", "$(JSON.json(e)) is not an expression")
    op = String(get(e, "op", ""))
    args = get(e, "args", Any[])
    if op == "index"
        if !isempty(args) && args[1] isa AbstractString
            r = name(String(args[1]))
            r isa Tuple && return r
        end
        for a in args[2:end]
            r = expr_limit_shape(m, a, bound, refs)
            r isa Tuple && return r
        end
        return String[]
    elseif op == "faq"
        isempty(get(e, "output_idx", Any[])) || return (
            "limit_expr_invalid",
            "an expression limit's faq has output indices; reduce it over every index (a limit is one value)",
        )
        b = union(bound, Set{String}(String.(collect(keys(get(e, "ranges", Dict{String, Any}()))))))
        for k in ("expr", "filter")
            haskey(e, k) || continue
            r = expr_limit_shape(m, e[k], b, refs)
            r isa Tuple && return r
        end
        return String[]
    elseif op == "makearray"
        return ("limit_expr_invalid", "an expression limit cannot contain makearray")
    end
    shape = String[]
    bindings = get(e, "bindings", Dict{String, Any}())
    for a in Iterators.flatten((args, values(bindings)))
        s = expr_limit_shape(m, a, bound, refs)
        s isa Tuple && return s
        isempty(s) && continue
        if isempty(shape)
            shape = s
        elseif shape != s
            return ("limit_expr_invalid", "an expression limit combines arrays of shapes $(repr(shape)) and $(repr(s)); its arrays must have one shape")
        end
    end
    return shape
end

"""
    expr_limit_top_shape(m, e, refs) -> Vector{String} or (code, message)

The shape of an expression limit (spec/run-config.md §3.4), the model names
it reads added to `refs`: [`expr_limit_shape`](@ref)'s, except that a `faq`
with output indices at the top (D196) has the shape of its output symbols'
index sets, each output symbol ranging `{"from": X}` over an index set, no
set twice.
"""
function expr_limit_top_shape(m::PlanModel, e, refs::Set{String})
    (e isa AbstractDict && get(e, "op", "") == "faq" && !isempty(get(e, "output_idx", Any[]))) ||
        return expr_limit_shape(m, e, Set{String}(), refs)
    bad(why) = ("limit_expr_invalid", "an expression limit's faq with output indices $why")
    ranges = get(e, "ranges", Dict{String, Any}())
    shape = String[]
    for s in e["output_idx"]
        s isa AbstractString || return bad("has the output index $(JSON.json(s)), not a symbol")
        r = get(ranges, s, nothing)
        (r isa AbstractDict && length(r) == 1 && get(r, "from", nothing) isa AbstractString && haskey(m.sizes, r["from"])) ||
            return bad("ranges its output index $s over $(JSON.json(r)), not {\"from\": X} over a whole index set")
        X = String(r["from"])
        X in shape && return bad("ranges two output indices over the index set $X")
        push!(shape, X)
    end
    inner = Dict{String, Any}(k => v for (k, v) in e)
    inner["output_idx"] = Any[]
    r = expr_limit_shape(m, inner, Set{String}(), refs)
    r isa Tuple && return r
    return shape
end

"""
    expr_limit_rhs(m, e, G = String[]) -> expression

`D(FrozenEval.frozen_1)` of an expression limit's document (§6.8, D182,
D196): the expression when it is a scalar; else the `faq` that takes the
minimum over the cells of its shape of the expression read cell by cell
(each array name outside an `index` or `faq` read at the cell), or, for a
`faq` with output indices, of that `faq` at each cell reduced over its
other ranges (with none left, its `expr`, its `filter` the outer one's). For the limit of a subcycle with group sets `G`, the `faq`
keeps the group sets as its output indices, in `G`'s order: the limit's
value at each group.
"""
function expr_limit_rhs(m::PlanModel, e, G::Vector{String} = String[])
    shape = expr_limit_top_shape(m, e, Set{String}())
    (shape isa Tuple || isempty(shape)) && return e
    if get(e, "op", "") == "faq"
        names = String[String(s) for s in e["output_idx"]]
        inner = Dict{String, Any}(k => v for (k, v) in e)
        inner["output_idx"] = Any[]
        inner["ranges"] = Dict{String, Any}(k => v for (k, v) in e["ranges"] if !(k in names))
        # With no range left, the expression itself, its filter the outer faq's.
        body = isempty(inner["ranges"]) ? e["expr"] : inner
        flt = isempty(inner["ranges"]) ? get(e, "filter", nothing) : nothing
    else
        names = ["_l$k" for k in eachindex(shape)]
        function at_cell(x)
            x isa AbstractString && !isempty(_name_shape(m, x)) && return Dict{String, Any}("op" => "index", "args" => Any[String(x), names...])
            x isa AbstractDict || return x
            op = get(x, "op", "")
            (op == "index" || op == "faq") && return x
            y = Dict{String, Any}(k => v for (k, v) in x)
            haskey(y, "args") && (y["args"] = Any[at_cell(a) for a in y["args"]])
            haskey(y, "bindings") && (y["bindings"] = Dict{String, Any}(k => at_cell(v) for (k, v) in y["bindings"]))
            return y
        end
        body = at_cell(e)
        flt = nothing
    end
    out = Dict{String, Any}(
        "op" => "faq", "args" => Any[], "output_idx" => Any[(names[findfirst(==(x), shape)] for x in G)...], "reduce" => "min",
        "ranges" => Dict{String, Any}(names[d] => Dict{String, Any}("from" => shape[d]) for d in eachindex(names)),
        "expr" => body
    )
    flt === nothing || (out["filter"] = flt)
    return out
end


"""Resolve the split node's ordered roles, defaults, durations and per-operator step bindings."""
function resolve_split(ctx, n::SNode)
    body = n.spec["split_explicit"]
    out = Dict{String, Any}(body)
    for part in (SPLIT_OPERATOR_PARTS..., "frozen_first")
        haskey(body, part) && (out[part] = first.(split_refs(n, part)))
    end
    fb = split_fast_algorithm(body)
    fbr = Dict{String, Any}("vertical" => get(fb, "vertical", "implicit"), "epssm" => get(fb, "epssm", 0.1))
    # D199: written only when given, so no existing golden changes.
    for k in ("implicit_solve", "jacobian")
        haskey(fb, k) && (fbr[k] = fb[k])
    end
    out["fast_alg"] = Dict("forward_backward" => fbr)
    if haskey(body, "frozen")
        out["frozen"] = Any[
            f isa AbstractString ? f : _frozen_entry(ctx.model, f, nptr(n, "split_explicit", "frozen", i - 1))
                for (i, f) in enumerate(body["frozen"])
        ]
    end
    for (key, parts) in (("scalar_bind_dt", ("scalar", "scalar_last")), ("finish_bind_dt", ("finish_last",)))
        binds = Dict(o => ctx.ops[o].bind_dt for part in parts for (o, _) in split_refs(n, part) if ctx.ops[o].bind_dt !== nothing)
        isempty(binds) || (out[key] = binds)
    end
    stage_maps = map_refs(n)
    isempty(stage_maps) || (out["stage_map"] = first.(stage_maps))
    stage_binds = Dict(o => ctx.maps[o]["bind_dt"] for (o, _) in stage_maps if haskey(ctx.maps[o], "bind_dt"))
    isempty(stage_binds) || (out["stage_map_bind_dt"] = stage_binds)
    after_binds = Dict(o => ctx.ops[o].bind_dt for (o, _) in split_after_refs(n) if ctx.ops[o].bind_dt !== nothing)
    isempty(after_binds) || (out["implicit_after_bind_dt"] = after_binds)
    return out
end
