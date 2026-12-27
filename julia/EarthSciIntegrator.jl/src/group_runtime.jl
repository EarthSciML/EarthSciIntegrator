# Subcycles with `group` or `tolerance` (spec/run-config.md §4.8,
# spec/methods.md §18, D196): one substep sequence per group, the child
# restricted to the group, its substeps under the limits at the group or by
# step doubling.

"""The expression limits of every subcycle with `group` in a resolved schedule: each holds one value per group (D196)."""
function grouped_limit_names(schedule)
    out = Set{String}()
    function walk(x)
        if x isa AbstractDict
            if haskey(x, "subcycle") && haskey(x, "group")
                for l in get(x, "limits", Any[])
                    l isa AbstractDict && haskey(l, "name") && push!(out, String(l["name"]))
                end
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

# ---------------------------------------------------------------------------
# The child at a group (spec/methods.md §18.1)

"""
    restrict_operator(op, writes)

A planned operator that writes only `writes`, some of its DOFs in its order:
its documents, caches and band points are the operator's own, so it
evaluates as the operator does, and a leaf or solve bound to it advances
only the group's elements. Another operator is returned as it is.
"""
function restrict_operator(op::PlannedOperator, writes::Vector{Int})
    field(f) = f === :writes ? writes : getfield(op, f)
    return PlannedOperator((field(f) for f in fieldnames(PlannedOperator))...)
end

"""
The operator restricted to each of `n` groups (D196), its writes visited once:
`group_of[d]` is the group of model DOF `d`, or zero outside the groups.
Another operator is returned as it is.
"""
restrict_to_groups(op, group_of, n) = [op for _ in 1:n]
function restrict_to_groups(op::PlannedOperator, group_of, n)
    writes = [Int[] for _ in 1:n]
    for d in op.writes
        γ = get(group_of, d, 0)
        γ == 0 || push!(writes[γ], d)
    end
    return [restrict_operator(op, w) for w in writes]
end

"""
    restrict_info(info, keep) -> AlgebraicInfo

A solve's unknowns restricted to the DOFs in `keep` (D196): the group's
elements of its unknowns, in their order, with their bounds, their element
within each variable, the blocks among them and the frozen Jacobian's points
among them.
"""
restrict_info(info::AlgebraicInfo, keep::Set{Int}) = only(restrict_infos(info, Dict(d => 1 for d in keep), [keep]))

"""
[`restrict_info`](@ref) for each group's DOFs `keeps[γ]`, with the solve's
unknowns, blocks and frozen points visited once: `group_of[d]` is the group
of model DOF `d`, or zero outside the groups.
"""
function restrict_infos(info::AlgebraicInfo, group_of, keeps::Vector{Set{Int}})
    n = length(keeps)
    of = Int[get(group_of, d, 0) for d in info.dofs]
    sel = [Int[] for _ in 1:n]
    pos = zeros(Int, length(of))         # each unknown's position in its group
    for (i, γ) in enumerate(of)
        γ == 0 && continue
        push!(sel[γ], i)
        pos[i] = length(sel[γ])
    end
    blocks, kept = nothing, [Int[] for _ in 1:n]
    if info.blocks !== nothing
        blocks = [Vector{Int}[] for _ in 1:n]
        last_block = zeros(Int, n)       # the block each group's last one comes from
        for (k, b) in enumerate(info.blocks), i in b
            γ = of[i]
            γ == 0 && continue
            last_block[γ] == k || (push!(blocks[γ], Int[]); push!(kept[γ], k); last_block[γ] = k)
            push!(last(blocks[γ]), pos[i])
        end
    end
    F = info.frozen
    pts = nothing
    if F isa FrozenDocs && !isempty(F.points)
        pts = [NTuple{3, Int}[] for _ in 1:n]
        for (s, r, c) in F.points
            γ = of[r]
            γ > 0 && of[c] == γ && push!(pts[γ], (s, pos[r], pos[c]))
        end
    end
    offsets = element_offsets(info)
    return map(1:n) do γ
        Fγ = pts === nothing ? F :
            FrozenDocs(F.names, F.resid, F.jac, F.nf, F.tolf, F.fdofs, pts[γ], F.gives_residual, F.observeds)
        at = sel[γ]
        AlgebraicInfo(
            info.dofs[at], info.names[at], info.lower[at], info.upper[at], Fγ, blocks === nothing ? nothing : blocks[γ], info.doc,
            info.extents, info.vjp, info.fvjp, offsets[at], keeps[γ], info.independent, info.arrays,
            restrict_block_cells(info.block_cells, kept[γ])
        )
    end
end

"""
A map operator restricted to a group (D196): it assigns the group's elements
of its targets (`keep`, model DOFs) and leaves the others as they are. For a
[`PlannedMap`](@ref), `writes` lists each assigned element as `(model DOF,
DOF of its value in the map document's frozen layout)`, in the order the map
assigns them, and only those elements are written; `nothing` for another map
operator, which is applied to a copy of the state.
"""
struct GroupMap{M <: AbstractMapOperator} <: AbstractMapOperator
    op::M
    keep::Vector{Int}
    writes::Union{Nothing, Vector{Tuple{Int, Int}}}
end
opname(g::GroupMap) = opname(g.op)
mask_length(g::GroupMap, N) = mask_length(g.op, N)
param_writes(::GroupMap) = Int[]
forcing_epochs(g::GroupMap) = forcing_epochs(g.op)
function apply!(g::GroupMap, out, mask, u, p, t, Δ)
    g.writes === nothing || return apply_group_writes!(g.op, g.writes, out, u, p, t)
    full = copy(out)
    apply!(g.op, full, mask, u, p, t, Δ)
    out[g.keep] = full[g.keep]
    return out
end

"""
The planned map's assignments for each group, in target and element order.
`group_of[d]` is the group of model DOF `d`, or zero outside the groups.
Each assignment pairs the target DOF with its frozen observed's element
(the same element for all assignments from a scalar). Return `nothing` for
other operators or a target whose length is incompatible with its source.
"""
group_map_writes(op, group_of, n) = nothing
function group_map_writes(op::PlannedMap, group_of, n)
    F = op.F::FrozenDocs
    out = [Tuple{Int, Int}[] for _ in 1:n]
    for (ds, fd) in zip(op.targets, F.fdofs)
        isempty(ds) && continue     # a parameter target writes no state (D146)
        (length(fd) == length(ds) || length(fd) == 1) || return nothing
        for (e, d) in enumerate(ds)
            γ = get(group_of, d, 0)
            γ == 0 || push!(out[γ], (d, fd[length(fd) == 1 ? 1 : e]))
        end
    end
    return out
end

"""Restrict the maps to all groups, visiting each planned map's targets once."""
function restrict_maps(maps, keeps)
    group_of = Dict{Int, Int}()
    if any(m -> m isa PlannedMap, values(maps))
        sizehint!(group_of, sum(length, keeps; init = 0))
        for (γ, keep) in enumerate(keeps), d in keep
            group_of[d] = γ
        end
    end
    out = [Dict{String, AbstractMapOperator}() for _ in keeps]
    for (name, op) in maps
        writes = group_map_writes(op, group_of, length(keeps))
        for (γ, keep) in enumerate(keeps)
            out[γ][name] = GroupMap(op, keep, writes === nothing ? nothing : writes[γ])
        end
    end
    return out
end

"""
[`apply!`](@ref) of the planned map `op` at a group's elements `writes`
([`GroupMap`](@ref)): the map document is evaluated at the model state `u`
(at the group's cells when it has a cell program, spec/methods.md §18.5) and
each listed element of `out` is set to its value, the same value the map's
whole assignment gives it. No other element of `out` is read or written.
"""
function apply_group_writes!(op::PlannedMap, writes::Vector{Tuple{Int, Int}}, out, u, p, t)
    eltype(u) === Float64 && eltype(p) === Float64 ||
        throw(UnsupportedError("map $(op.name): a planned map is evaluated in Float64 only"))
    F = op.F::FrozenDocs
    perm = F.resid.perm::Vector{Int}
    evaluate_frozen(F, u, p, t, map_forcing_set(op, t)) do du
        @inbounds for (d, k) in writes
            out[d] = du[perm[k]]
        end
    end
    return out
end

"""
A limit at group `γ` of `n` (spec/run-config.md §3.4, D196): a grouped array
limit's document holds the value at each group, in group order, and the
group reads its own; a scalar limit is every group's.
"""
struct GroupLimit
    inner::Any
    γ::Int
    n::Int
end
function frozen_values(g::GroupLimit, u, p, t)
    # A planned limit's document is read only at the group's value, not
    # collected over every group at each substep.
    l = g.inner
    l isa PlannedLimit && return _group_limit_value(g, l.values, u, p, t, forcing_set_for(l.forcing, l.values.resid.prog, t, l.cache))
    l isa FrozenDocs && return _group_limit_value(g, l, u, p, t, nothing)
    v = frozen_values(l, u, p, t)
    x = only(v)
    length(x) == 1 && return v
    length(x) == g.n || error("limit document holds $(length(x)) values for $(g.n) groups")
    return [Float64[x[g.γ]]]
end
forcing_epochs(g::GroupLimit) = forcing_epochs(g.inner)

"""The value at group `g` of the limit whose document is `F`: [`frozen_values`](@ref) of `F` read at the group's element alone."""
function _group_limit_value(g::GroupLimit, F::FrozenDocs, u, p, t, fs)
    ds = only(F.fdofs)
    length(ds) == 1 || length(ds) == g.n || error("limit document holds $(length(ds)) values for $(g.n) groups")
    k = length(ds) == 1 ? ds[1] : ds[g.γ]
    result(du) = [Float64[du[F.resid.perm[k]]]]
    if eltype(u) === Float64 && eltype(p) === Float64
        length(u) == length(F.tolf) ||
            throw(DimensionMismatch("grouped limit state has $(length(u)) values for $(length(F.tolf)) model DOFs"))
        return evaluate(result, F.resid, u, p, t, fs; model_to_layout = F.tolf)
    end
    return evaluate(result, F.resid, frozen_state_vector(F, u), p, t, fs)
end

"""
    restrict_problems(prob, keeps) -> Vector{ToyProblem}

The problem as the child at each group sees it (spec/methods.md §18.1): its
planned operators write the group's DOFs `keeps[γ]`, its solves' unknowns are
the group's, its maps assign the group's targets and its limits take their
values at the group.
"""
function restrict_problems(prob::ToyProblem, keeps::Vector{Vector{Int}})
    n = length(keeps)
    group_of = zeros(Int, prob.N)
    for (γ, keep) in enumerate(keeps)
        group_of[keep] .= γ
    end
    sets = Set{Int}.(keeps)
    ops = Dict(k => restrict_to_groups(o, group_of, n) for (k, o) in prob.operators)
    alg = Dict(k => restrict_infos(i, group_of, sets) for (k, i) in prob.algebraic)
    maps = restrict_maps(prob.maps, keeps)
    return map(1:n) do γ
        ToyProblem(
            prob.name, prob.N, prob.u0, prob.p, prob.pnames, prob.tspan,
            Dict{String, AbstractOperator}(k => o[γ] for (k, o) in ops), maps[γ], prob.variables,
            prob.invariants, prob.exact, prob.stiff, Dict{String, Any}(k => i[γ] for (k, i) in alg),
            Dict{String, Any}(k => GroupLimit(l, γ, n) for (k, l) in prob.limits), prob.switching, prob.dims, nothing, nothing, prob.abstols
        )
    end
end

"""The model's canonical layout, from its planned operators: a grouped subcycle runs on a plan."""
function problem_layout(prob::ToyProblem, id)
    for o in values(prob.operators)
        o isa PlannedOperator && return o.layout
    end
    throw(UnsupportedError("subcycle $id: group runs on a plan's operators (D196)"))
end

"""
    group_dofs(L, dims) -> (Vector{Vector{Int}}, sizes)

Each group's model DOFs, and the group sets' extents, groups in column-major order of the group sets
(spec/methods.md §18.1): of each variable of `dims` (the plan's `group_dims`),
the elements whose indices at the group positions are the group's.
"""
function group_dofs(L::DofLayout, dims::AbstractDict, id)
    sizes = nothing
    out = Vector{Vector{Int}}()
    for x in sort!(String.(collect(keys(dims))))
        haskey(L.offset, x) || throw(ConfigError("subcycle $id: group_dims names $x, which is not a state of the model"))
        ext, pos = L.extents[x], Int.(dims[x])
        all(p -> 1 <= p <= length(ext), pos) || throw(ConfigError("subcycle $id: group_dims of $x lies outside its shape"))
        s = ext[pos]
        sizes === nothing && (sizes = s; out = [Int[] for _ in 1:prod(s; init = 1)])
        s == sizes || throw(ConfigError("subcycle $id: the group sets have extents $s in $x and $sizes elsewhere"))
        for (f, c) in enumerate(cells(ext))
            g = 1
            stride = 1
            for (i, p) in enumerate(pos)
                g += (c[p] - 1) * stride
                stride *= s[i]
            end
            push!(out[g], L.offset[x] + f)
        end
    end
    sizes === nothing && throw(ConfigError("subcycle $id: group needs group_dims (the planner writes it)"))
    return [sort!(d) for d in out], sizes
end

"""
    GroupedSubcycleNode

An adaptive `subcycle` with `group` or `tolerance` (spec/run-config.md §4.8,
spec/methods.md §18, D196): per group, its child restricted to the group,
its limits at the group, the error elements (the group's elements of the
states its leaves write) and its leaves' controllers, which are the group's
own; `after`, `resolution` as an adaptive subcycle's; `tol` the
`(reltol, abstol per model DOF, per group what a named abstol gives of it)`
of `tolerance`, or `nothing`; `hold` its
trial-held observeds (D209), `locate` its located regimes (D212) or
`nothing`, and `order` the child's order ([`_child_order`](@ref), D210).
"""
mutable struct GroupedSubcycleNode <: Node
    id::String
    children::Vector{Node}
    probs::Vector{ToyProblem}
    limits::Vector{LimitSpec}
    resolution::Any
    keep_chords::Bool
    after::Int
    tol::Union{Nothing, Tuple{Float64, Vector{Float64}, Vector{Any}}}
    reuse_jacobian::Symbol           # tolerance.reuse_jacobian: :off, :start (D219) or :trial (D273)
    hold::Vector{String}
    locate::Any                      # a GroupLocate, or nothing
    order::Int
    errdofs::Vector{Vector{Int}}
    skipdofs::Vector{Vector{Int}}    # per group, the pure outputs left out of errdofs (D213)
    writes::Vector{Vector{Int}}      # the child's writes from the plan's group_dims
    controllers::Vector{Dict{String, ControllerState}}
    cells::Vector{Any}               # per group, its GroupCells; nothing without group or a cell program
    # D239: the executor threads its groups may run on (a run-time option,
    # `build_run`'s `threads`), and each group's wall time in the invocation
    # before, which hands the groups to the threads costliest first (D216).
    threads::Int
    costs::Vector{Float64}
end
# The groups' children have the same ids; the tree lists the first group's.
children(n::GroupedSubcycleNode) = Node[n.children[1]]

# Nested subcycles manage their own Jacobians.
_needs_chords(n::Node) = any(_needs_chords, children(n))
_needs_chords(n::SolveNode) = n.method.chord === :subcycle
_needs_chords(::Union{SubcycleNode, AdaptiveSubcycleNode, GroupedSubcycleNode}) = false
nodekind(::GroupedSubcycleNode) = "subcycle"

# ---------------------------------------------------------------------------
# The state a group owns (D278, spec/methods.md §18.4)

"""
    group_owned(ctx) -> Bool

Whether `ctx` runs a node for a group of a grouped subcycle in forward mode,
where the group owns the model state it runs on (D278). Such a node writes
its targets into the state it is handed and returns that state; every other
element stays as it was. Only [`_run_group`](@ref) sets it, and a grouped
subcycle runs only forward (D196). Outside a group, and in a replay, a node
returns a new state.
"""
group_owned(ctx) = ctx.mode isa ForwardMode && get(task_local_storage(), :esi_group_owned, false)::Bool

"""
    node_output(ctx, u) -> out

The state a node writes its targets into: `u` itself when its group owns it
(D278), otherwise a copy of `u`.
"""
node_output(ctx, u) = group_owned(ctx) ? u : copy(u)

"""
    place_targets(ctx, u, dofs, x) -> u′

`u` with `x` at the model DOFs `dofs`: written into `u` when its group owns
it (D278), otherwise into a new state.
"""
function place_targets(ctx, u, dofs, x)
    T = promote_type(eltype(u), eltype(x))
    group_owned(ctx) && T === eltype(u) && return place!(u, dofs, x)
    v = similar(u, T)
    return place!(copyto!(v, u), dofs, x)
end

"""
    group_bound_params(ctx, id, p, bindings, Δleaf, Δnode, Δmacro; step = false) -> p′

[`apply_bindings`](@ref) for node `id` run by a group (D278). Each task
copies `p` into a buffer for the node and updates its bound entries across
the groups of the subcycle. A leaf has a separate step buffer because it
can read the invocation parameters during an attempt. Bound buffers are
updated between evaluations and are never a macro step's scoped vector
(D261).
Outside a group, or before a subcycle has set up its vectors, it is
`apply_bindings`.
"""
function group_bound_params(ctx, id, p, bindings, Δleaf, Δnode, Δmacro; step = false)
    isempty(bindings) && return p
    vecs = group_owned(ctx) ? get(task_local_storage(), :esi_group_params, nothing) : nothing
    vecs === nothing && return apply_bindings(p, bindings, Δleaf, Δnode, Δmacro)
    key = (id, step)
    src, q = get(vecs, key, (nothing, nothing))
    if src !== p || eltype(q) !== eltype(p)
        q = copy(p)
        vecs[key] = (p, q)
    end
    for (i, kind) in bindings
        q[i] = kind === :leaf ? Δleaf : kind === :node ? Δnode : Δmacro
    end
    return q
end

"""
When set, every node a group runs is checked to have written only its
targets (D278): after the node, each element outside them is compared bit
for bit with its value before. For the tests; off otherwise.
"""
const GROUP_WRITE_CHECK = Ref(false)

"""The model DOFs `node` may write when a group runs it: its targets, its children's for a node that holds others."""
node_targets(node::LeafNode) = node.state === nothing ? nothing : node.state.dofs
function node_targets(node::MapNode)
    g = node.op
    g isa GroupMap || return nothing
    return g.writes === nothing ? g.keep : Int[d for (d, _) in g.writes]
end
function node_targets(node::SolveNode)
    out = copy(node.info.dofs)
    for (_, pairs) in node.last_pass, (_, j) in pairs
        push!(out, j)
    end
    return out
end
function node_targets(node::Node)
    out = Int[]
    for c in children(node)
        t = node_targets(c)
        t === nothing && return nothing
        append!(out, t)
    end
    return out
end

@noinline function _checked_group_advance!(run, ctx, node, u, ta, tb)
    before = copy(u)
    out = _advance_node_profiled!(run, ctx, node, u, ta, tb)
    # A node over the whole state (no `group`, spec/methods.md §18) has every
    # element among its targets.
    t = node_targets(node)
    t === nothing && return out
    outside = trues(length(u))
    outside[t] .= false
    for j in eachindex(u)
        outside[j] || continue
        reinterpret(UInt64, Float64(before[j])) == reinterpret(UInt64, Float64(out[j])) ||
            error("node $(node.id), run by a group, changed model DOF $j, which is not among its targets (D278)")
    end
    return out
end

const _GROUP_CHILD_NODES = Union{SequenceNode, StrangNode, LeafNode, SolveNode, MapNode, SubcycleNode}

"""The model DOFs the leaves of `n` write (the error elements of spec/methods.md §18.3), ascending."""
function _leaf_dofs(n::Node, N, acc = Set{Int}())
    n isa _GROUP_CHILD_NODES || throw(ConfigError("node $(n.id): a $(nodekind(n)) node is not allowed in a subcycle with group or tolerance (D196)"))
    if n isa LeafNode
        union!(acc, n.state === nothing ? (1:N) : n.state.dofs)
    end
    foreach(c -> _leaf_dofs(c, N, acc), children(n))
    return acc
end

"""
    _child_order(child, cspec, after, hold) -> Int

The order of a grouped subcycle's child for its step-doubling controller
(spec/methods.md §18.3, D210): its leaf's method's order when, after its
`after` leading nodes, the child is one leaf that freezes no operator
(`frozen`, D151) and no observed (`freeze`, D189) but the trial-held ones
(`hold`); otherwise 1, since a substep split among several nodes, or lagging
its leaf's own coefficients, is first order whatever the leaf's method is.
`cspec` is the child as the plan writes it, `child` as built.
"""
function _child_order(child, cspec, after, hold)
    rest = child isa SequenceNode ? child.children[(min(after, length(child.children)) + 1):end] : Node[child]
    specs = haskey(cspec, "sequence") ? cspec["sequence"][(min(after, length(cspec["sequence"])) + 1):end] : Any[cspec]
    (length(rest) == 1 && rest[1] isa LeafNode && length(specs) == 1) || return 1
    leaf = rest[1]
    freezes = any(o -> !(o in hold), String.(get(specs[1], "freeze", Any[])))
    frozen = any(op -> op isa FrozenTendency, leaf.ops.ops)
    return freezes || frozen ? 1 : max(1, leaf.tab.order)
end

"""
    build_grouped_subcycle(spec, prob, id, path, pools) -> GroupedSubcycleNode

A subcycle with `group` or `tolerance` (D196): its child built once per
group from the problem restricted to the group ([`restrict_problems`](@ref)),
or once over the whole model without `group`.
"""
function build_grouped_subcycle(spec::AbstractDict, prob::ToyProblem, id::String, path::String, pools)
    haskey(spec, "n") && throw(ConfigError("subcycle node $id: n with group or tolerance"))
    r = get(spec, "resolution", nothing)
    res = r === nothing ? nothing : r == "none" ? :none : parse_duration(r, prob, "subcycle $id: resolution")
    keeps, gcells = nothing, Any[nothing]
    if haskey(spec, "group")
        haskey(spec, "group_dims") || throw(ConfigError("subcycle $id: group needs group_dims (the planner writes it)"))
        L = problem_layout(prob, id)
        keeps, sizes = group_dofs(L, spec["group_dims"], id)
        cps = CellPrograms(String.(spec["group"]))
        gcells = Any[GroupCells(cps, c) for c in group_cells(sizes)]
    end
    ng = keeps === nothing ? 1 : length(keeps)
    probs = keeps === nothing ? [prob] : restrict_problems(prob, keeps)
    kids = Node[build_node(spec["subcycle"], probs[γ], "$path.subcycle", pools) for γ in 1:ng]
    keeps !== nothing && has_increments(allnodes(kids[1])) &&
        throw(ConfigError("subcycle $id: uses_increment inside a grouped subcycle (subcycle_group_invalid)"))
    after = haskey(spec, "after") ? after_count(kids[1], String(spec["after"]), "subcycle $id: after") : 0
    lims = LimitSpec[limit_spec(get(spec, "limits", Any[]), probs[γ], "subcycle $id") for γ in 1:ng]
    errdofs = Vector{Int}[]
    skipdofs = Vector{Int}[]
    for (γ, k) in enumerate(kids)
        d = sort!(collect(_leaf_dofs(k, prob.N)))
        keeps === nothing || issubset(d, keeps[γ]) ||
            throw(ConfigError("subcycle $id: a leaf of its child writes outside group $γ; group runs on a plan's operators (D196)"))
        push!(errdofs, d)
        push!(skipdofs, Int[])
    end
    tol, hold, locate, reuse = nothing, String[], nothing, :off
    if haskey(spec, "tolerance")
        t = spec["tolerance"]
        reltol = Float64(get(t, "reltol", 1.0e-3))
        at = get(t, "abstol", 1.0e-6)
        abstol, _ = resolve_abstol(prob, at, get(t, "abstol_dims", Dict{String, Any}()), 1:prob.N, "subcycle $id: tolerance")
        any(isempty, errdofs) && throw(ConfigError("subcycle $id: tolerance needs a leaf in its child (D196)"))
        nameds = Any[nothing for _ in 1:ng]
        tol = (reltol, abstol, nameds)
        # D213: the states the plan leaves out of the error elements, the
        # run's pure outputs; none when they would be all of them.
        unc = String.(get(t, "uncontrolled", Any[]))
        if !isempty(unc)
            out = Set{Int}(j for n in unc for j in variable_dofs(prob, n))
            for γ in eachindex(errdofs)
                kept = Int[j for j in errdofs[γ] if !(j in out)]
                isempty(kept) || ((errdofs[γ], skipdofs[γ]) = (kept, Int[j for j in errdofs[γ] if j in out]))
            end
        end
        # The named entries of `abstol` among each group's error elements.
        if haskey(t, "abstol_dims")
            for γ in eachindex(errdofs)
                _, named = resolve_abstol(prob, at, t["abstol_dims"], errdofs[γ], "subcycle $id: tolerance")
                named === nothing || (
                    nameds[γ] = NamedAbstol(named.what, named.docs, [(d, d, k, e) for (_, d, k, e) in named.at], named.variables, named.dims)
                )
            end
        end
        hold = String.(get(t, "hold", Any[]))
        rj = get(t, "reuse_jacobian", false)
        reuse = jacobian_reuse_mode(rj)
        reuse === nothing && throw(ConfigError("subcycle $id: tolerance.reuse_jacobian $rj"))
        # D219: a Jacobian reused over a trial's start point keeps the order
        # of a W-method only.
        if reuse !== :off
            for l in allnodes(kids[1])
                l isa LeafNode && l.method isa RosenbrockMethod || continue
                l.method.tab.name in W_METHODS || throw(
                    ConfigError(
                        "subcycle $id: tolerance.reuse_jacobian needs W-method Rosenbrock leaves ($(join(W_METHODS, ", "))); leaf $(l.id) uses $(l.method.tab.name)"
                    )
                )
            end
        end
        # D212: the located regimes, their switching document and the
        # regime of each switching function.
        located = String.(get(t, "locate", Any[]))
        if !isempty(located)
            haskey(prob.switching, id) || throw(
                ConfigError("subcycle $id: tolerance.locate without a switching document; located regimes come from a plan (spec/plan.md §6.10)")
            )
            of = map(String.(get(t, "switching", Any[]))) do o
                k = findfirst(==(o), located)
                k === nothing && throw(ConfigError("subcycle $id: tolerance.switching names $o, which tolerance.locate does not"))
                k
            end
            locate = GroupLocate(prob.switching[id], located, of, leaf_held_inputs(kids[1]))
        end
    end
    order = _child_order(kids[1], spec["subcycle"], after, hold)
    return GroupedSubcycleNode(
        id, kids, probs, lims, res, _needs_chords(kids[1]), after, tol, reuse, hold, locate, order, errdofs, skipdofs, something(keeps, Vector{Int}[]),
        [Dict{String, ControllerState}() for _ in 1:ng], gcells, 1, zeros(ng)
    )
end

# ---------------------------------------------------------------------------
# Evaluation at the group's cells (spec/methods.md §18.5)

"""
A program's cell program over a subcycle's group sets, shared by the groups:
the EarthSciAST cell program `cp`, its workspaces (taken and returned under
`lock`, as groups on threads, D239, evaluate it at once).
"""
struct SharedCellProgram
    cp::Any                          # an EarthSciAST.CellProgram, untyped as PlanDocument's `prog`
    pool::Vector{Any}
    lock::ReentrantLock
end

"""
The cell programs over a subcycle's group sets, by program (`nothing` for a
program that has none). The groups share the programs and their workspaces.
"""
struct CellPrograms
    sets::Vector{String}
    progs::IdDict{Any, Union{Nothing, SharedCellProgram}}
    # What each reader of held inputs reads of them, by program as `progs`
    # (`held_report`); `nothing` for a program without a report.
    reads::IdDict{Any, Any}
    # Why a program has no cell program, and what was warned of: a document's
    # name and a reason (a document and its shifted form share the name).
    refusals::IdDict{Any, String}
    reported::Set{Tuple{String, String}}
    lock::ReentrantLock
end
CellPrograms(sets) = CellPrograms(
    sets, IdDict{Any, Union{Nothing, SharedCellProgram}}(),
    IdDict{Any, Any}(), IdDict{Any, String}(), Set{Tuple{String, String}}(), ReentrantLock()
)

"""
    GroupCellProgram

A program at the cells a group evaluates ([`group_cell_program`](@ref)):
the shared [`SharedCellProgram`](@ref), the group sets, the cell coordinates
and, per binding of the program's state buffer, the slots the cell program
reads there, each with the canonical DOF that fills it
([`group_cell_slots`](@ref)). The slots are found at the group's first
evaluation with the binding and kept by the group, which runs on one task at
a time and reads them without a lock.
"""
struct GroupCellProgram
    shared::SharedCellProgram
    sets::Vector{String}
    cells::Matrix{Int32}
    slots::Vector{Tuple{Vector{Int}, Union{Nothing, Vector{Int}}, Vector{Tuple{Int, Int}}}}
end

"""
    GroupHeld

A held-input set sampled for one group (D281): the producer at the group's
cell and those the readers need besides, per held observed the sampled
positions, which are those read, and their DOFs, whether every one is at the
group's own cell, and where each cell program reads these values
([`group_held_reads`](@ref)).
"""
struct GroupHeld
    producer::GroupCellProgram
    elements::Vector{Vector{Int}}
    dofs::Vector{Vector{Int}}
    own::Bool
    reads::Vector{Tuple{Any, Vector{Tuple{Int, Int}}, Vector{NTuple{3, Int}}}}
end

"""
    LocateScope

Where a group evaluates its switching document and compares the regimes
(spec/methods.md §18.6, D290): the document's program at the group's cell and
the other cells whose regimes it reads, or `nothing` for the whole domain;
and per entry of the document the positions held, compared and monitored, or
`nothing` for all of them, with the document's DOFs there and the entry's
number of elements over the domain.
"""
struct LocateScope
    program::Union{Nothing, GroupCellProgram}
    elements::Vector{Union{Nothing, Vector{Int}}}
    dofs::Vector{Vector{Int}}
    sizes::Vector{Int}
end
LocateScope(program, elements, F::FrozenDocs) = LocateScope(
    program, elements, Vector{Int}[e === nothing ? ds : ds[e] for (e, ds) in zip(elements, F.fdofs)], length.(F.fdofs)
)

"""One group's cells: the shared [`CellPrograms`](@ref) and the group's one cell, its index on each group set."""
struct GroupCells
    programs::CellPrograms
    cells::Matrix{Int32}
    # The group's own programs at its cell, by program: a group runs on one
    # task at a time, so it reads this without the shared lock, which groups
    # on threads (D239) would otherwise take at every evaluation.
    memo::IdDict{Any, Union{Nothing, GroupCellProgram}}
    # Reasons for whole-domain evaluation, by program as in `memo`.
    reported::IdDict{Any, String}
    # What the group reads of each held-input set (`group_held_elements`) and
    # how it samples it (`group_held`).
    elements::IdDict{HeldInputs, Vector{Union{Nothing, Vector{Int}}}}
    held::IdDict{HeldInputs, Union{Nothing, GroupHeld}}
    # Per subcycle, by its located names, where it evaluates its switching
    # document (`locate_scope`).
    located::IdDict{Vector{String}, LocateScope}
end
GroupCells(programs::CellPrograms, cells::Matrix{Int32}) = GroupCells(
    programs, cells, IdDict{Any, Union{Nothing, GroupCellProgram}}(), IdDict{Any, String}(),
    IdDict{HeldInputs, Vector{Union{Nothing, Vector{Int}}}}(), IdDict{HeldInputs, Union{Nothing, GroupHeld}}(),
    IdDict{Vector{String}, LocateScope}()
)

"""
    group_cell_program(d::PlanDocument) -> Union{Nothing, GroupCellProgram}

Inside a group's run ([`GroupedSubcycleNode`](@ref)), the cell program of
the program of document `d` over the group sets at the group's cell, or
`nothing`: outside a group, or for a program with no cell program over the
sets (a rule that reads another cell along a set, a state the program writes
that lacks a set, or a state with a repeated group set). Those programs are
evaluated over the whole domain.

The programs are kept by the document's workspace pool, which a document
holds one to one with its program (the copies [`_with`](@ref) makes share
both). Keyed by the program itself, every lookup hashed it, and hashing an
immutable program walks all it holds (15 to 20 µs a lookup on the chemistry
column, at every evaluation at a group's cells).
"""
function group_cell_program(d::PlanDocument)::Union{Nothing, GroupCellProgram}
    gc = get(task_local_storage(), :esi_group_cells, nothing)
    (gc === nothing || !isdefined(EarthSciAST, :cell_program)) && return nothing
    return _group_cell_program(gc::GroupCells, d.prog, d.pool)
end

function _group_cell_program(gc::GroupCells, prog, key)
    cached = get(gc.memo, key, missing)
    cached === missing || return cached
    cps = gc.programs
    shared = lock(cps.lock) do
        get!(cps.progs, key) do
            # EarthSciAST's cell copy keeps one stride per group set and
            # would read or write the wrong slot if that set repeats.
            if repeats_cell_set(EarthSciAST.tile_layout(prog), cps.sets)
                cps.refusals[key] = "a state carries a group set more than once"
                return nothing
            end
            try
                # A group evaluates its one cell per call. A lane program
                # whose lane arrays pad a call to its whole chunk would
                # compute the default 64 lanes for that one.
                SharedCellProgram(EarthSciAST.cell_program(prog, cps.sets; chunk = 1), Any[], cps.lock)
            catch err
                err isa EarthSciAST.EarthSciASTError || rethrow()
                cps.refusals[key] = sprint(showerror, err)
                nothing
            end
        end
    end
    out = shared === nothing ? nothing :
        GroupCellProgram(shared, cps.sets, gc.cells, Tuple{Vector{Int}, Union{Nothing, Vector{Int}}, Vector{Tuple{Int, Int}}}[])
    gc.memo[key] = out
    return out
end

"""
Why document `d`, about to be evaluated over the whole domain, is not
evaluated at the group's cells; `nothing` outside a group. Warns the first
time for each document of the subcycle and reason (spec/methods.md §18.5,
D288).
"""
function group_refusal(d::PlanDocument)
    gc = get(task_local_storage(), :esi_group_cells, nothing)
    gc === nothing && return nothing
    reported = (gc::GroupCells).reported
    cached = get(reported, d.pool, nothing)
    cached === nothing || return cached
    cps = gc.programs
    name = _profile_name(d.path)
    refused, reason, first_time = lock(cps.lock) do
        refused = haskey(cps.refusals, d.pool)
        why = refused ? cps.refusals[d.pool] :
            "its values are used beyond the group's cells, or a document used with it has no evaluation there"
        seen = (name, why) in cps.reported
        seen || push!(cps.reported, (name, why))
        refused, why, !seen
    end
    first_time && @warn "$name is evaluated over the whole domain in every group of a subcycle over $(join(cps.sets, ", ")): $reason"
    # A generic reason is stable only once the cell program has been built.
    (refused || get(gc.memo, d.pool, nothing) !== nothing) && (reported[d.pool] = reason)
    return reason
end

"""Whether a state or auxiliary block of the tile layout `layout` carries one of the cell sets `sets` more than once."""
function repeats_cell_set(layout, sets)
    for blocks in (layout.u, layout.aux), block in blocks
        any(set -> count(==(set), block.sets) > 1, sets) && return true
    end
    return false
end

"""
The state blocks read by a document's cell program over `sets` (EarthSciAST
API_SPEC §5.8). A block carrying every cell set contributes its elements at
the selected cell. Cache the slots at coordinate zero and the cell strides
once for all evaluations and restricted solves using these sets. A repeated
cell set requires a whole-buffer fill (`nothing`).
"""
function cell_read_blocks(d::PlanDocument, sets::Vector{String})
    return lock(d.lock) do
        get!(d.cell_blocks, sets) do
            layout = EarthSciAST.tile_layout(d.prog)
            repeats_cell_set(layout, sets) && return nothing
            blocks = CellReadBlock[]
            for b in layout.u
                dims = [findfirst(==(s), b.sets) for s in sets]
                any(isnothing, dims) && continue
                strides = Int[b.strides[i] for i in dims]
                base = b.base - sum(first(b.storage[i]) * b.strides[i] for i in dims)
                slots = Int[base]
                for i in eachindex(b.sets)
                    i in dims && continue
                    slots = Int[s + j * b.strides[i] for j in 0:(length(b.storage[i]) - 1) for s in slots]
                end
                push!(blocks, CellReadBlock(b.base, slots, strides))
            end
            return blocks
        end
    end
end

@inline function cell_read_shift(b::CellReadBlock, cells::AbstractMatrix{Int32}, c::Integer)
    shift = 0
    @inbounds for k in eachindex(b.strides)
        shift += Int(cells[k, c]) * b.strides[k]
    end
    return shift
end

"""The canonical DOF that fills each slot of a state buffer of `n` slots bound by `perm` (and `model_to_layout`, see [`group_cell_slots`](@ref)); 0 for a slot no DOF fills."""
function canonical_of_slots(n::Int, perm::Vector{Int}, model_to_layout)
    canonical = zeros(Int, n)
    layout = model_to_layout === nothing ? eachindex(perm) : model_to_layout
    for (i, k) in enumerate(layout)
        canonical[perm[k]] = i
    end
    return canonical
end

"""The document's inverse state binding, shared by all evaluations at cells."""
function canonical_of_slots(d::PlanDocument, model_to_layout)::Vector{Int}
    return lock(d.lock) do
        for (m, canonical) in d.cell_bindings
            m === model_to_layout && return canonical
        end
        canonical = canonical_of_slots(d.nslots, d.perm, model_to_layout)
        push!(d.cell_bindings, (model_to_layout, canonical))
        return canonical
    end
end

function observed_block(F::FrozenDocs, observed::Int)
    slot = F.resid.perm[first(F.fdofs[observed])]
    for block in EarthSciAST.tile_layout(F.resid.prog).u
        block.base == slot && return block
    end
    return nothing
end

"""A mask of the convergence observed's elements that belong to the current group."""
function group_convergence_elements(F::FrozenDocs, observed::Int)
    gc = get(task_local_storage(), :esi_group_cells, nothing)
    gc === nothing && return nothing
    block = observed_block(F, observed)
    block === nothing && return nothing
    axes = Tuple{Int, Int, Int, Int}[]
    for (set, range, stride) in zip(block.sets, block.storage, block.strides)
        i = findfirst(==(set), gc.programs.sets)
        i === nothing || push!(axes, (stride, length(range), first(range), gc.cells[i]))
    end
    isempty(axes) && return nothing
    return [all(a -> a[3] + (e ÷ a[1]) % a[2] == a[4], axes) for e in 0:(length(F.fdofs[observed]) - 1)]
end

"""
The one-based positions of an observed's elements at the cells `cells` over
the index sets `sets`, ascending: those whose index on each of `sets` the
observed carries is a cell's; `nothing`, for all of them, when it carries none.
"""
function elements_at_cells(F::FrozenDocs, observed::Int, sets, cells::Matrix{Int32})
    block = observed_block(F, observed)
    block === nothing && return nothing
    any(in(sets), block.sets) || return nothing
    out = Int[]
    for c in axes(cells, 2)
        elements = Int[1]
        shift = 0
        for (set, range, stride) in zip(block.sets, block.storage, block.strides)
            axis = findfirst(==(set), sets)
            if axis === nothing
                elements = Int[e + j * stride for j in 0:(length(range) - 1) for e in elements]
            else
                coord = cells[axis, c]
                coord in range || (empty!(elements); break)
                shift += (coord - first(range)) * stride
            end
        end
        append!(out, elements .+ shift)
    end
    return sort!(unique!(out))
end

"""The cells over `sets` of an observed's elements `positions`, one per element, or `nothing` when it lacks one of `sets`."""
function element_cells(F::FrozenDocs, observed::Int, sets, positions)
    block = observed_block(F, observed)
    block === nothing && return nothing
    axes = [findfirst(==(s), block.sets) for s in sets]
    any(isnothing, axes) && return nothing
    return [
        Int32[first(block.storage[a]) + ((at - 1) ÷ block.strides[a]) % length(block.storage[a]) for a in axes]
            for at in positions
    ]
end

"""`own` and the cells `more` besides, each once: `own` itself when there are none."""
function with_cells(own::Matrix{Int32}, more)
    more = setdiff(more, eachcol(own))
    return isempty(more) ? own : hcat(own, sort!(more)...)
end

"""`producer`'s program at the cells `cells`."""
at_group_cells(producer::GroupCellProgram, cells) =
    cells === producer.cells ? producer : GroupCellProgram(producer.shared, producer.sets, cells, empty(producer.slots))

"""
What the rows of document `d` read of the held inputs `names`, by EarthSciAST's
report (`element_reads`, API_SPEC §5.8, D290), made once for the subcycle's
groups; `nothing` for a program without a report.
"""
function held_report(cps::CellPrograms, d::PlanDocument, names)
    return lock(cps.lock) do
        get!(cps.reads, d.pool) do
            try
                r = EarthSciAST.element_reads(d.prog)
                filter!(e -> e.variable in names, r.reads)
                r
            catch err
                err isa EarthSciAST.EarthSciASTError || rethrow()
                nothing
            end
        end
    end
end

"""
    group_held_elements(gc, h) -> Vector{Union{Nothing, Vector{Int}}}

Per held observed of `h`, the positions the group's leaves read (spec/methods.md
§18.5, D290): what the rows, at the group's cell, of the documents that count
as readers may depend on; `nothing` for every element.
"""
function group_held_elements(gc::GroupCells, h::HeldInputs)
    return get!(gc.elements, h) do
        found = Union{Nothing, Vector{Int}}[Int[] for _ in h.names]
        for (d, slots) in h.readers
            report = held_report(gc.programs, d, h.names)
            reads = report === nothing ? nothing : EarthSciAST.reads_at_cells(report, gc.programs.sets, gc.cells)
            for (i, o) in enumerate(h.names)
                (isempty(slots[i]) || found[i] === nothing) && continue
                if reads === nothing
                    found[i] = nothing
                elseif haskey(reads, o)
                    at = reads[o].at
                    found[i] = at === nothing ? nothing : append!(found[i], at)
                end
            end
        end
        foreach(e -> e === nothing || sort!(unique!(e)), found)
        found
    end
end

"""
How the current group samples the held inputs `h` ([`GroupHeld`](@ref)), found
at its first sample; `nothing` for a sample over the whole domain: outside a
group, for a leaf one of whose documents has no evaluation at cells and which
is therefore evaluated whole, for an input read at every element, and when the
held-values document has no evaluation at cells (spec/methods.md §18.5, D283).
"""
function group_held(h::HeldInputs)
    gc = get(task_local_storage(), :esi_group_cells, nothing)
    gc === nothing && return nothing
    return get!(gc.held, h) do
        F, sets = h.values, gc.programs.sets
        F isa FrozenDocs || return nothing
        any(r -> group_cell_program(r[1]) === nothing, h.readers) && return nothing
        producer = group_cell_program(F.observeds)
        producer === nothing && return nothing
        elements = group_held_elements(gc, h)
        any(isnothing, elements) && return nothing
        more = Vector{Int32}[]
        for (i, positions) in enumerate(elements)
            isempty(positions) && continue
            at = element_cells(F, i, sets, positions)
            at === nothing && return nothing
            append!(more, at)
        end
        cells = with_cells(gc.cells, more)
        return GroupHeld(
            at_group_cells(producer, cells), elements, Vector{Int}[ds[e] for (e, ds) in zip(elements, F.fdofs)],
            cells === gc.cells, Tuple{Any, Vector{Tuple{Int, Int}}, Vector{NTuple{3, Int}}}[]
        )
    end
end

"""
Whether a kept Jacobian's key can have the held inputs `held` of a leaf's step
(spec/methods.md §18.3, D284, D290): in a group, only where every sample is
the elements read, all at the group's own cell. A leaf whose sample is over
the whole domain, or at another group's cell too, forms its own Jacobian.
"""
function held_inputs_keyed(held)
    (held === nothing || get(task_local_storage(), :esi_group_cells, nothing) === nothing) && return true
    return all(keys(held)) do h
        g = group_held(h)
        g !== nothing && g.own
    end
end

"""
The held states a cell program fills from a group's sample: `(slot, observed,
position)`, for a document whose held states are at `slots` and which reads
`cell_slots` at the group's cell. Found at the document's first call in the
group.
"""
function group_held_reads(g::GroupHeld, slots, cell_slots)
    for (s, c, reads) in g.reads
        (s === slots && c === cell_slots) && return reads
    end
    reads = NTuple{3, Int}[]
    for (i, sl) in enumerate(slots)
        isempty(sl) && continue
        lo, e = first(sl), g.elements[i]
        for (s, _) in cell_slots_in(cell_slots, lo, last(sl))
            at = s - lo + 1
            k = searchsortedfirst(e, at)
            # The program's slots at the cell include elements that no rule
            # reads (D290), which the sample does not define.
            k <= length(e) && e[k] == at && push!(reads, (s, i, k))
        end
    end
    push!(g.reads, (slots, cell_slots, reads))
    return reads
end

"""Fill the held states a cell program reads from the group's sample `vals`."""
function _fill_group_held!(U, reads::Vector{NTuple{3, Int}}, vals::Vector{Vector{Float64}})
    @inbounds for (s, i, k) in reads
        U[s] = vals[i][k]
    end
    return U
end

# A regular group has one binding vector. A solve selection has one per block.
_cell_slot_batches(gc::GroupCellProgram, d, layout) = (group_cell_slots(gc, d, layout),)
_cell_slot_batches(gc::NamedTuple, d, layout) = gc.batches

"""The cell program of [`group_cell_program`](@ref) evaluated at its cell into `du`, from whole-domain buffers."""
function group_cells_rhs!(gc, du, U, aux, P, t, set)
    shared = gc.shared
    lk, pool = shared.lock, shared.pool
    cw = lock(lk) do
        isempty(pool) ? EarthSciAST.rhs_workspace(shared.cp) : pop!(pool)
    end
    try
        EarthSciAST.rhs!(du, shared.cp, cw, U, aux, P, t, set, gc.cells)
    finally
        lock(() -> push!(pool, cw), lk)
    end
    return du
end

"""
    group_cell_slots(gc, d, model_to_layout = nothing) -> Vector{Tuple{Int, Int}}

The slots of `d`'s state buffer that its cell program reads at the
group's cell ([`cell_read_blocks`](@ref)), each with the canonical DOF that
fills it (`perm[i]` is DOF `i`'s slot) or 0 for a slot no DOF fills. For a
frozen document reading the model state, `model_to_layout` maps model DOFs
to the frozen layout's DOFs before applying `perm`. Found at the group's
first call with the binding and kept by the group.
"""
function group_cell_slots(gc::GroupCellProgram, d::PlanDocument, model_to_layout = nothing)
    perm = d.perm
    for (q, m, slots) in gc.slots
        (q === perm && m === model_to_layout) && return slots
    end
    canonical = canonical_of_slots(d, model_to_layout)
    slots = Tuple{Int, Int}[]
    blocks = cell_read_blocks(d, gc.sets)::Vector{CellReadBlock}
    for c in axes(gc.cells, 2), b in blocks
        shift = cell_read_shift(b, gc.cells, c)
        for base in b.slots
            s = base + shift
            push!(slots, (s, canonical[s]))
        end
    end
    sort!(slots)
    push!(gc.slots, (perm, model_to_layout, slots))
    return slots
end

"""Each group's cell (its index on each group set, the first fastest) of groups of `sizes`."""
function group_cells(sizes::Vector{Int})
    out = Matrix{Int32}[]
    for c in cells(sizes)
        push!(out, reshape(Int32[c...], :, 1))
    end
    return out
end

# ---------------------------------------------------------------------------
# Running the groups (spec/methods.md §18.2–§18.4)

"""Remove the tape's records after the first `n`."""
function truncate_tape!(tape::Tape, n::Int)
    for i in (n + 1):length(tape.records)
        r = tape.records[i]
        delete!(tape.index, r isa MacroRecord ? "macro:" * r.path : r.path)
    end
    resize!(tape.records, n)
    return tape
end

"""The leading nodes' records since record `n0` with the substep's Δ (D182)."""
function _solve_dt!(tape::Tape, n0::Int, n1::Int, dt::Float64)
    for i in (n0 + 1):n1
        tape.records[i] = stamp_dt(tape.records[i], dt)
    end
    return tape
end

"""One substep of the child after its leading solves: the rest of its sequence (with `after`) or the child, over `[a, b]`."""
function _rest(run, ctx, node::GroupedSubcycleNode, child, history, u, a, b)
    node.after > 0 || return advance_node!(run, ctx, child, u, a, b)
    return advance_sequence!(run, ctx, child, (node.after + 1):length(child.children), copy(history), u, a, b)
end

"""The leading solves at `a` (with `after`), their sequence history."""
function _lead(run, ctx, node::GroupedSubcycleNode, child, u, a)
    history = Vector{eltype(u)}[]
    node.after > 0 && (u = advance_sequence!(run, ctx, child, 1:node.after, history, u, a, a))
    return u, history
end

function advance!(run::Run, ctx::ExecCtx, node::GroupedSubcycleNode, u, ta::Float64, tb::Float64)
    path = next_path!(ctx, node.id)
    mode = ctx.mode
    mode isa ForwardMode || throw(
        UnsupportedError("subcycle $(node.id): replaying a subcycle with group or tolerance is not implemented (unsupported_subcycle_adjoint, D196)")
    )
    profiled = _profile_group(node.id, length(node.children))
    if _groups_concurrent(run, ctx, node)
        u, counts = _advance_groups_threaded!(run, ctx, node, u, ta, tb; profiled)
    else
        # D278: the groups own one copy of the invocation's state, which
        # their nodes write their targets into, and share their leaves'
        # bound parameter vectors.
        u = copy(u)
        counts = Int[]
        task_local_storage(:esi_group_params, Dict{Tuple{String, Bool}, Tuple{Any, Any}}()) do
            for γ in eachindex(node.children)
                gctx = ExecCtx(ctx.k, ctx.Δmacro, ctx.occ, ForwardMode(mode.tape, node.controllers[γ]), ctx.increment_params, ctx.sample, ctx.min_map_time)
                u, n = _run_group(run, gctx, node, γ, u, ta, tb; profiled)
                push!(counts, n)
            end
        end
    end
    push!(mode.tape, SubcycleRecord(path, ta, tb - ta, sum(counts), counts))
    return u
end

"""Group `γ`'s substeps over `[ta, tb]` at its cells (§18.5): `(u, n)`, or `nothing` if an earlier group failed."""
function _run_group(run, gctx, node::GroupedSubcycleNode, γ, u, ta, tb, failed = nothing; profiled = nothing)
    run_γ() = with_kept_chords(node.keep_chords) do kept
        node.tol === nothing ? _group_limits!(run, gctx, node, γ, u, ta, tb, profiled, failed, kept) :
            _group_tolerance!(run, gctx, node, γ, u, ta, tb, profiled, failed, kept)
    end
    # D278: the group owns `u`; its nodes write their targets into it.
    go() = task_local_storage(run_γ, :esi_group_owned, true)
    return node.cells[γ] === nothing ? go() : task_local_storage(go, :esi_group_cells, node.cells[γ])
end

"""
    _groups_concurrent(run, ctx, node) -> Bool

Whether the groups of `node` run on threads (D239, Rust's D208): with more
than one executor thread and more than one group, when the child holds only
leaves without `dt_scope` (their own executors), solves, maps that write no
parameter (D146: the groups would share the parameters), sequences, Strang
splittings and fixed-`n` subcycles, and the run integrates no functional
(whose sum order would change), differentiates nothing and samples nothing
(spec/methods.md §18.4). Every group then starts
from the subcycle's start state and, by rule 23, reads nothing another group
writes, so the groups are independent work.
"""
function _groups_concurrent(run, ctx, node::GroupedSubcycleNode)
    (node.threads > 1 && length(node.children) > 1) || return false
    (ctx.sample === nothing && run.functional === nothing && !run.wrt_u0 && isempty(run.wrt_p)) || return false
    for c in node.children, n in allnodes(c)
        n isa _GROUP_CHILD_NODES || return false
        n isa LeafNode && n.scope !== nothing && return false
        n isa MapNode && !isempty(param_writes(n.op)) && return false
    end
    return true
end

"""
    _advance_groups_threaded!(run, ctx, node, u, ta, tb; profiled = nothing) -> (u, counts)

The groups of `node` over `[ta, tb]` on `node.threads` tasks (D239, Rust's
D208 and D216): the tasks take the groups from a shared counter, costliest
first by each group's wall time in the invocation before, the groups each
task runs sharing one copy of the start state `u` (D278), each group's
written elements put back after its run, with shared read-only parameters,
its own counters and tape, and the occurrence counters at the subcycle's start. The results are merged
in group order, so the run is bit for bit the run with the groups one after
another: each group's written elements, its statistics, its tape records
with each invocation path's occurrence number continued from the groups
before it (spec/tape.md §1), and the first error in group order.
"""
function _advance_groups_threaded!(run, ctx, node::GroupedSubcycleNode, u, ta, tb; profiled = nothing)
    G = length(node.children)
    occ0 = copy(ctx.occ)
    order = sortperm(node.costs; rev = true, alg = Base.Sort.DEFAULT_STABLE)
    results = Vector{Any}(nothing, G)
    next = Threads.Atomic{Int}(1)
    # Groups after the first failed group can stop at their next substep.
    failed = Threads.Atomic{Int}(G + 1)
    # A task starts with empty task-local storage; each takes the caller's
    # scopes (a group opens its own inside them).
    outer = copy(task_local_storage())
    # Workers share the profile layout and keep their own counter stacks.
    delete!(outer, :esi_profile_solves)
    delete!(outer, :esi_profile_leaves)
    # Each worker needs its own mutable LU scratch matrix.
    delete!(outer, :esi_sparse_block_work)
    nt = min(node.threads, G, Threads.nthreads())
    tasks = map(1:nt) do _
        Threads.@spawn begin
            tls = task_local_storage()
            for (k, v) in outer
                tls[k] = v
            end
            tls[:esi_executor_task] = true
            # Each thread keeps its own band values (`band_cache`).
            tls[:esi_group_threaded] = true
            # D278 (spec/methods.md §18.4): the groups this task runs share
            # one copy of the invocation's state. Each writes its own
            # elements there, which are put back after its run, so the next
            # group starts from the invocation's values as with a copy each.
            ut = copy(u)
            tls[:esi_group_params] = Dict{Tuple{String, Bool}, Tuple{Any, Any}}()
            while true
                i = Threads.atomic_add!(next, 1)
                i > G && break
                γ = order[i]
                γ > failed[] && continue
                t0 = time_ns()
                grun = _group_run(run)
                gtape = Tape()
                # A leaf counts its steps into the run where it records
                # on the run's tape (not in a trial's scratch context).
                ctx.mode.tape === run.tape && (grun.tape = gtape)
                gctx = ExecCtx(ctx.k, ctx.Δmacro, copy(occ0), ForwardMode(gtape, node.controllers[γ]), ctx.increment_params, ctx.sample, ctx.min_map_time)
                local group_err = nothing
                local group_values = nothing
                # The group's start values, from this task's copy (the start
                # state itself is read only once, by that copy).
                W = node.writes[γ]
                start_values = ut[W]
                result = nothing
                try
                    # The child writes no parameter, so a group's array
                    # parameters are fixed for its run, as a scoped leaf's
                    # are: its documents fill their array inputs once per
                    # forcing set, in a scope of the group's own, instead of
                    # comparing them at every call under one shared lock.
                    group = try
                        task_local_storage(:esi_scoped_array_inputs, ScopedArrayInputs()) do
                            _run_group(grun, gctx, node, γ, ut, ta, tb, failed; profiled)
                        end
                    finally
                        group_values = ut[W]
                        ut[W] = start_values
                    end
                    (group === nothing || γ > failed[]) && continue
                    uγ, n = group
                    result = (values = uγ === ut ? group_values : uγ[node.writes[γ]], n = n)
                catch e
                    group_err = e
                    Threads.atomic_min!(failed, γ)
                end
                results[γ] = (; result, tape = gtape, occ = gctx.occ, err = group_err, grun.accepted, grun.rejected, grun.nf, grun.pending_outputs)
                node.costs[γ] = (time_ns() - t0) / 1.0e9
            end
        end
    end
    foreach(wait, tasks)
    out = copy(u)
    counts = Int[]
    shift = Dict{String, Int}()
    tape = ctx.mode.tape
    merge_err = nothing
    first_failed = failed[]
    for γ in 1:min(G, first_failed)
        r = results[γ]
        if r.result !== nothing
            out[node.writes[γ]] = r.result.values
            push!(counts, r.result.n)
        end
        for rec in r.tape.records
            push!(tape, _shift_path(rec, shift))
        end
        γ == first_failed && (merge_err = _shift_failure(r.err, shift))
        for (id, c) in r.occ
            shift[id] = get(shift, id, 0) + c - get(occ0, id, 0)
        end
        run.accepted += r.accepted
        run.rejected += r.rejected
        run.nf += r.nf
        append!(run.pending_outputs, r.pending_outputs)
    end
    for (id, d) in shift
        ctx.occ[id] = get(occ0, id, 0) + d
    end
    first_failed <= G && throw(merge_err)
    return out, counts
end

"""A group's own run on a thread (D239): `run` with zero counters, no pending outputs and shared read-only parameters (and, set by the caller, its own tape)."""
function _group_run(run::Run)
    g = Run((getfield(run, f) for f in fieldnames(Run))...)
    g.accepted, g.rejected, g.nf, g.q = 0, 0, 0, 0.0
    g.pending_outputs = similar(run.pending_outputs, 0)
    return g
end

"""
The invocation `path` of a group run on a thread (D239) with its occurrence
number moved past the occurrences of the earlier groups (`shift`, by node id).
"""
function _shift_path(path::String, shift)
    slash = findfirst('/', path)
    rest = path[(slash + 1):end]
    m = match(r"^(.*)#(\d+)$", rest)
    id, occ = m === nothing ? (rest, 0) : (String(m.captures[1]), parse(Int, m.captures[2]))
    d = get(shift, id, 0)
    return d == 0 ? path : invocation_path(parse(Int, path[1:(slash - 1)]), id, occ + d)
end

function _shift_path(rec::TapeRecord, shift)
    np = _shift_path(rec.path, shift)
    np === rec.path && return rec
    if ismutable(rec)
        rec.path = np
        return rec
    end
    T = typeof(rec)
    return T((f === :path ? np : getfield(rec, f) for f in fieldnames(T))...)
end

_shift_failure(err, shift) = err
function _shift_failure(err::RunFailure, shift)
    # Leaf and solve failures prefix their diagnostic with the node and path.
    m = match(r"^(?:leaf|solve node) \S+ \((\d+/[^)]+)\)", err.msg)
    m === nothing && return err
    path = String(only(m.captures))
    shifted = _shift_path(path, shift)
    shifted === path && return err
    return RunFailure(err.retcode, replace(err.msg, "($path)" => "($shifted)"; count = 1), err.fixed_step)
end

"""Group `γ`'s substeps under its limits (spec/methods.md §18.2)."""
function _group_limits!(run, ctx, node::GroupedSubcycleNode, γ, u, ta, tb, profiled, failed, kept)
    child, prob, L, tape = node.children[γ], node.probs[γ], node.limits[γ], ctx.mode.tape
    a, n = ta, 0
    try
        while a != tb
            failed !== nothing && γ > failed[] && return nothing
            n0 = length(tape.records)
            u, history = _lead(run, ctx, node, child, u, a)
            handed_before_limits!(run.handed, child, node.after, u, _params(run, ctx.mode), a)
            h, _, isstop = limit_step(prob, L, u, _params(run, ctx.mode), a, tb, "remaining")
            b = isstop ? tb : a + h
            _solve_dt!(tape, n0, length(tape.records), b - a)
            u = _rest(run, ctx, node, child, history, u, a, b)
            accept_chords!(kept)
            a, n = b, n + 1
        end
    finally
        _profile_group_count(profiled, γ, (n, 0, 0))
    end
    return u, n
end

# `f()`, or the failure of a leaf in it whose step gave a non-finite state.
_unless_unstable(f) = try
    f()
catch err
    err isa RunFailure && err.fixed_step && err.retcode == "Unstable" ? err : rethrow()
end

const _GROUP_GAMMA = 0.9
const _GROUP_QMIN = 0.2
const _GROUP_QMAX = 10.0

"""
    _first_pair(run, ctx, child, u, p, a, hmax, tol, order) -> h

The size of a group's first step-doubling pair (spec/methods.md §18.3,
D211): the first step of spec/methods.md §9 over the error elements
`tol.dofs`, with the subcycle's tolerances and the child's `order`, its
right-hand side the sum of the child's leaves' at the model state with
only the error elements changed, each leaf's other states, held inputs and
frozen operators taken at `u` and its parameters bound for a node of Δ
`hmax`, the first pair's largest size. §9's `1e-6` floor is `1e-6 hmax`
here, relative to the interval. An estimate that is not finite, or too small
to halve, gives `hmax`.
"""
function _first_pair(run, ctx, child, u, p, a, hmax, tol, order)
    leaves = [l for l in allnodes(child) if l isa LeafNode]
    # The estimate's states are the leaves' DOFs `D`, ascending: its
    # right-hand side reads and writes no other element of the model state,
    # so a group's estimate holds the group's elements, not the whole state.
    # A leaf over the whole state takes every DOF.
    D = any(l -> l.state === nothing, leaves) ? collect(1:length(u)) :
        sort!(unique!(reduce(vcat, (l.state.dofs for l in leaves))))
    at(dofs) = Int[searchsortedfirst(D, j) for j in dofs]
    tolD = Tolerances(tol.reltol, tol.abstol[D], at(tol.dofs))
    return with_held_inputs() do
        evals = map(leaves) do leaf
            step = any(b -> b.second === :leaf, leaf.bindings)
            pl = group_bound_params(ctx, leaf.id, p, leaf.bindings, hmax, hmax, ctx.Δmacro; step)
            bound = with_background(leaf, u)
            S = leaf.state
            x = S === nothing ? copy(u) : u[S.dofs]
            with_step_start(a) do
                freeze!(bound.ops, x, pl, a, hmax)
            end
            # The leaf's DOFs as positions in `D`.
            (bound, S === nothing ? nothing : at(S.dofs), pl)
        end
        function f!(out, x, t)
            fill!(out, 0.0)
            with_step_start(a) do
                for (bound, pos, pl) in evals
                    xs = pos === nothing ? x : x[pos]
                    fl = zeros(length(xs))
                    eval_rhs!(fl, bound.ops, xs, pl, t)
                    if pos === nothing
                        out .+= fl
                    else
                        out[pos] .+= fl
                    end
                end
            end
            return out
        end
        h, nf = initial_step(f!, collect(Float64, view(u, D)), a, order, tolD, 0.0, hmax; small = 1.0e-6 * hmax)
        run.nf += nf * length(evals)
        _first_pair_size(a, h, hmax)
    end
end

"""
    _first_pair_size(a, h, hmax) -> Float64

The first pair's size from its estimate `h` (spec/methods.md §18.3, D211):
`h`, or `hmax` when `[a, a + h]` has no representable midpoint strictly
inside it (a NaN or infinite `h`, or one of about one machine epsilon of `a`,
which a NaN in the estimate's first evaluation gives). The pair is then
tried at the limit and shrunk as a rejection is.
"""
function _first_pair_size(a, h, hmax)
    b = a + h
    return a < a + (b - a) / 2 < b ? h : hmax
end

"""
Group `γ`'s substeps by step doubling (spec/methods.md §18.3): from `a`, the
pair of one substep over `[a, b]` and two over its halves, accepted when the
scaled RMS of their difference over the error elements is at most 1. The
single substep runs on a scratch tape, and a rejected pair's records are
removed; their changes to persistent state and run statistics are discarded.
"""
function _group_tolerance!(run, ctx, node::GroupedSubcycleNode, γ, u, ta, tb, profiled, failed, kept)
    child, prob, L, tape = node.children[γ], node.probs[γ], node.limits[γ], ctx.mode.tape
    reltol, abstol, nameds = node.tol
    # A named tolerance's values are those at each trial's start, set in the
    # group's own vector (spec/run-config.md §4.2).
    tol = Tolerances(
        reltol, nameds[γ] === nothing ? abstol : copy(abstol), node.errdofs[γ], nothing, node.skipdofs[γ], nameds[γ]
    )
    ctrls = node.controllers[γ]
    frozen = collect(Iterators.flatten(values(frozen_operators(run, allnodes(child)))))
    a, n, hhat = ta, 0, NaN
    trials, rejected = 0, 0
    expo = 1 / (node.order + 1)        # D210
    # D278 (spec/methods.md §18.4): the group's states in a trial (its start,
    # whole step, halves, location iterates) are its written elements `W`.
    # A run starts from one placed in the state the group owns (`at`), and
    # what it leaves is taken back (`take`); the group's nodes write nothing
    # outside `W`, so the rest of that state stays the invocation's. Without
    # `group` the child may write anywhere, and `W` is every element.
    W = isempty(node.writes) ? collect(eachindex(u)) : node.writes[γ]
    own = u
    at(s) = (own[W] = s; own)
    take(r) = (own = r; r[W])
    posW = Dict(d => i for (i, d) in enumerate(W))
    inW(dofs) = Int[get(() -> throw(ArgumentError("subcycle $(node.id): error element $d is not written by group $γ")), posW, d) for d in dofs]
    tolW = Tolerances(reltol, abstol[W], inW(tol.dofs), nothing, inW(tol.skipped))
    us = u[W]
    loc = node.locate
    # D212: the group's elements of the switching document's entries.
    masks = loc === nothing ? nothing : locate_masks(loc)
    # D212: the leading nodes' run at the end of an accepted trial that was
    # tested for crossing, which the next trial starts from: the state, their
    # history, their records' range and the regime they leave.
    carried = nothing
    # D212: after an accepted event trial, `(pre, post)`: the regime at the
    # start of the trial that crossed and that of the switched iterate the
    # event trial repeats; `nothing` otherwise.
    pre_event = nothing
    # D219: the Jacobians of the trials from one start point, kept until an
    # accepted pair moves it.
    outer_reuse = get(task_local_storage(), :esi_jac_reuse, nothing)
    cancelled() = failed !== nothing && γ > failed[]
    try
        while a != tb
            cancelled() && return nothing
            node.reuse_jacobian === :off || task_local_storage(:esi_jac_reuse, TrialJacobians(a, W, node.reuse_jacobian === :trial))
            if carried === nothing
                n0 = length(tape.records)
                r0, history = _lead(run, ctx, node, child, at(us), a)
                y = take(r0)
                nlead = length(tape.records)
                accept_chords!(kept)
                # After an event, the regime of the switched iterate the event
                # trial repeats: its end is in it by construction, which a fresh
                # evaluation need not confirm where the regime comes of a solve
                # converged only to its tolerance.
                regime = loc === nothing ? nothing :
                    pre_event !== nothing ? deepcopy(pre_event[2]) : locate_eval(loc, at(y), _params(run, ctx.mode), a)
            else
                y, history, n0, nlead, regime = carried
                carried = nothing
            end
            p = _params(run, ctx.mode)
            Lv = first(limit_value(prob, L, at(y), p, a))
            if tol.named !== nothing
                fill_named!(tol, at(y), p, a)
                tolW.abstol .= view(tol.abstol, W)
            end
            # D211: the first pair's size is estimated from the child's leaves
            # at the state the leading nodes leave.
            first_trial = isnan(hhat)
            first_trial && (hhat = _first_pair(run, ctx, child, at(y), p, a, min(Lv, tb - a), tol, node.order))
            h = min(hhat, Lv, tb - a)
            saved = Dict(k => copy(v) for (k, v) in ctrls)
            held = [copy(f.held) for f in frozen]
            # Parameter maps replace the current vector, so rollback can retain it.
            occ, pcur = copy(ctx.occ), run.pcur
            summary = (run.accepted, run.rejected, run.nf, run.q)
            outputs = length(run.pending_outputs)
            function restore_trial!()
                empty!(ctrls)
                for (k, v) in saved
                    ctrls[k] = copy(v)
                end
                for (f, v) in zip(frozen, held)
                    copyto!(f.held, v)
                    fill!(f.pending, nothing)
                end
                run.pcur = pcur
                # D310: what a discarded run formed is given up.
                discard_chords!(kept)
                return nothing
            end
            # Nothing of a trial remains: rejected, crossed, or a location iterate.
            function discard_trial!()
                truncate_tape!(tape, nlead)
                empty!(ctx.occ)
                merge!(ctx.occ, occ)
                restore_trial!()
                run.accepted, run.rejected, run.nf, run.q = summary
                resize!(run.pending_outputs, outputs)
                return nothing
            end
            scratch_ctx() = ExecCtx(ctx.k, ctx.Δmacro, copy(occ), ForwardMode(Tape(), ctrls), ctx.increment_params, nothing, ctx.min_map_time)
            # D212: every leaf holds the located regimes at their values at the
            # trial's start.
            preset = loc === nothing ? Dict{String, LocatedPreset}() : locate_presets(loc, regime)
            # D315: an invocation that starts on a threshold takes the regimes
            # the solution enters, those after a short run.
            if first_trial && loc !== nothing
                bs = a + start_run_size(a, h)
                if bs < a + h && locate_on_threshold(loc, masks, regime)
                    ctx_s = scratch_ctx()
                    ys = with_trial_holds(() -> _rest(run, ctx_s, node, child, history, at(y), a, bs), node.hold, preset)
                    ys, _ = _lead(run, ctx_s, node, child, ys, bs)
                    entered = locate_eval(loc, ys, _params(run, ctx.mode), bs)
                    discard_trial!()
                    if any(locate_changed(loc, masks, regime, entered))
                        regime, preset = entered, locate_presets(loc, entered)
                        # The Jacobians of the run are those of the regimes left,
                        # and so are the solves' kept ones (spec/methods.md §18.3).
                        clear_chords!(kept)
                        node.reuse_jacobian === :off || task_local_storage(:esi_jac_reuse, TrialJacobians(a, W, node.reuse_jacobian === :trial))
                    end
                end
            end
            rejected_end = nothing
            unstable = nothing         # the failure of the last trial with a non-finite state
            # Verify the error just before the switch before taking the event
            # pair across it.
            event = nothing
            event_from = nothing
            while true
                cancelled() && return nothing
                # A retry must shorten the interval, even within the landing
                # tolerance; an event trial ends where the location put it.
                probe = event !== nothing && event.probe !== nothing
                b = event !== nothing ? (probe ? event.probe : event.stop) :
                    rejected_end === nothing && last(stop_rule(a, h, tb)) ? tb : a + h
                m = a + (b - a) / 2
                (a < m < b && (rejected_end === nothing || b < rejected_end)) ||
                    throw(
                    something(
                        unstable, RunFailure("DtLessThanMin", "subcycle $(node.id): cannot bisect a shorter trial at t = $a with h = $h")
                    )
                )
                trials += 1
                # D215: a trial tested for crossing is tested at its midpoint
                # too, after the leading nodes there.
                tested = loc !== nothing && event === nothing
                # y₁, one substep over [a, b], off the tape. At a switch it
                # is compared to y₂ on the pre-switch side of the bracket.
                # D209: the trial's held observeds, from its first step on.
                # A leaf's step that gives a non-finite state rejects the
                # trial, as a non-finite error does (spec/methods.md §18.3).
                pairs = _unless_unstable() do
                    with_trial_holds(node.hold, preset) do
                        y1, p1 = nothing, nothing
                        if event === nothing || probe
                            y1 = take(_rest(run, scratch_ctx(), node, child, history, at(y), a, b))
                            probe && (p1 = run.pcur)
                            restore_trial!()
                        end
                        # y₂, two substeps over [a, m] and [m, b], on the tape;
                        # under D273 the second half takes the first's factors.
                        roles, pair = node.reuse_jacobian === :trial, new_pair()
                        ym = with_trial_role(() -> _rest(run, ctx, node, child, history, at(y), a, m), roles, :first, pair)
                        nm = length(tape.records)
                        ym, hist2 = _lead(run, ctx, node, child, ym, m)
                        nlead2 = length(tape.records)
                        rmid = tested ? locate_eval(loc, ym, _params(run, ctx.mode), m) : nothing
                        y2 = take(with_trial_role(() -> _rest(run, ctx, node, child, hist2, ym, m, b), roles, :second, pair))
                        y1, p1, y2, nm, nlead2, rmid
                    end
                end
                if pairs isa RunFailure
                    unstable = pairs
                    discard_trial!()
                    rejected += 1
                    rejected_end = b
                    event = nothing
                    event_from = nothing
                    h = min((b - a) * _GROUP_QMIN, Lv, tb - a)
                    continue
                end
                y1, p1, y2, nm, nlead2, rmid = pairs
                # Near a switch at the trial's start, the regime labels can
                # differ even when the states agree to tolerance.
                E = y1 !== nothing ? error_norm(_pair_difference(y2, y1), y, y2, tolW) :
                    all(j -> isfinite(y2[j]), tolW.dofs) && all(j -> isfinite(y2[j]), tolW.skipped) ? 0.0 : NaN
                # D223: a failed comparison across regimes can include a
                # jump. Estimate the error of the two halves against four
                # quarters in the starting regime. Passing probes do not
                # need the extra leading solve on the coarse endpoint.
                if probe && isfinite(E) && E > 1
                    discard_trial!()
                    y4 = try
                        run.pcur = p1
                        yb1, _ = _lead(run, scratch_ctx(), node, child, at(y1), b)
                        rb1 = locate_eval(loc, yb1, _params(run, ctx.mode), b)
                        discard_trial!()
                        any(locate_changed(loc, masks, regime, rb1)) ?
                            with_trial_jacobians(node.reuse_jacobian, a, W) do
                                _probe_quarters(run, scratch_ctx(), node, child, loc, masks, regime, at(y), history, a, b, preset, take)
                        end : nothing
                    catch err
                        err isa Union{RunFailure, DomainError} || rethrow()
                        nothing
                    finally
                        discard_trial!()
                    end
                    y4 === nothing || (E = 2 * error_norm(_pair_difference(y4, y2), y, y2, tolW))
                end
                if isfinite(E) && E <= 1
                    if probe
                        discard_trial!()
                        event = (stop = event.stop, crossed_size = event.crossed_size, probe = nothing)
                        continue
                    end
                    q = E == 0 ? 1 / _GROUP_QMAX : clamp(E^expo / _GROUP_GAMMA, 1 / _GROUP_QMAX, 1 / _GROUP_QMIN)
                    if tested
                        # D212: a trial not located is tested for crossing at
                        # its end, after the leading nodes the next trial starts
                        # from, and (D215) at its midpoint: a trial whose
                        # midpoint is past a switch can end in the regime it
                        # started in, its maps and solves having taken the new
                        # one at the midpoint and its leaves the held one after
                        # it.
                        # What the leading nodes at b change besides the state,
                        # to drop their run when no trial follows.
                        occ_b, p_b = copy(ctx.occ), run.pcur
                        summary_b, outputs_b = (run.accepted, run.rejected, run.nf, run.q), length(run.pending_outputs)
                        rb0 = length(tape.records)
                        rb_state, hb = _lead(run, ctx, node, child, at(y2), b)
                        rb1 = length(tape.records)
                        rb = locate_eval(loc, rb_state, _params(run, ctx.mode), b)
                        yb = take(rb_state)
                        # Right after an event, the elements it changed that
                        # change again are taken held, for the rest of the
                        # invocation.
                        masks, all_changed, changed = locate_trial_changes(loc, masks, pre_event, regime, rb, rmid)
                        if any(changed)
                            # It crossed: located, neither accepted nor rejected.
                            discard_trial!()
                            mon = locate_monitors(loc, masks, changed, regime, rb)
                            for x in locate_monitors(loc, masks, changed, regime, rmid)
                                any(y -> y[1] == x[1] && y[2] == x[2], mon) || push!(mon, x)
                            end
                            location = _locate_regime(
                                run, ctx, node, child, loc, masks, mon, regime, rmid, rb, () -> at(y), history, a, b, ctrls, preset,
                                discard_trial!, cancelled
                            )
                            location === nothing && return nothing
                            lo, hi, rhi = location
                            Threads.atomic_add!(LOCATE_STATS[1], 1)
                            stop = hi == b - a ? b : a + hi
                            left = a + lo
                            mid = a + (left - a) / 2
                            event = (stop = stop, crossed_size = b - a, probe = a < mid < left ? left : nothing)
                            event_from = (regime, rhi)
                            h = stop - a
                            continue
                        end
                        # Not crossed, or, right after an event, crossed only
                        # the switches it took again: back (a sliding surface,
                        # where both regimes drive the state to the switch) or
                        # once more (a switch the event did not take, as where
                        # the regime comes of a solve converged only to its
                        # tolerance). That trial is taken held, as without
                        # `locate` (D209).
                        any(all_changed) && Threads.atomic_add!(LOCATE_STATS[2], 1)
                        _solve_dt!(tape, n0, nlead, b - a)
                        _solve_dt!(tape, nm, nlead2, b - m)
                        hhat = (b - a) / q
                        if b == tb
                            # No trial follows in this invocation: the state at
                            # tb is y₂, as without `locate`, and the run of the
                            # leading nodes at tb is dropped (the next invocation
                            # runs them at its own start).
                            truncate_tape!(tape, rb0)
                            empty!(ctx.occ)
                            merge!(ctx.occ, occ_b)
                            run.pcur = p_b
                            run.accepted, run.rejected, run.nf, run.q = summary_b
                            resize!(run.pending_outputs, outputs_b)
                            us = y2
                        else
                            us = yb
                            carried = (yb, hb, rb0, rb1, rb)
                        end
                        accept_chords!(kept)
                        a, n = b, n + 2
                        pre_event = nothing
                        break
                    end
                    _solve_dt!(tape, n0, nlead, b - a)
                    _solve_dt!(tape, nm, nlead2, b - m)
                    hhat = event === nothing ? (b - a) / q : event.crossed_size
                    pre_event = event_from
                    # D310: past a located switch the solves' equations are
                    # others; each forms its own Jacobian again.
                    pre_event === nothing ? accept_chords!(kept) : clear_chords!(kept)
                    us, a, n = y2, b, n + 2
                    break
                end
                # Rejected: nothing of the pair remains.
                discard_trial!()
                rejected += 1
                unstable = nothing
                rejected_end = b
                event = nothing
                event_from = nothing
                if isfinite(E)
                    q = clamp(E^expo / _GROUP_GAMMA, 1 / _GROUP_QMAX, 1 / _GROUP_QMIN)
                    hhat = (b - a) / q
                else
                    hhat = (b - a) * _GROUP_QMIN
                end
                h = min(hhat, Lv, tb - a)
            end
        end
    finally
        _profile_group_count(profiled, γ, (n, rejected, trials))
        node.reuse_jacobian === :off || task_local_storage(:esi_jac_reuse, outer_reuse)
    end
    return at(us), n
end

"""
`a .- b` taken element by element where it is read, not formed: the error
norm of a pair reads it only at the group's error elements.
"""
_pair_difference(a, b) = Broadcast.instantiate(Broadcast.broadcasted(-, a, b))

"""
Four steps on the pre-switch interval, with the same starting regime as the
two halves. Only use the estimate when every boundary remains in that regime
on the live masks (D223).
"""
function _probe_quarters(run, scratch, node, child, loc, masks, regime, y, history, a, b, preset, take = copy)
    m = a + (b - a) / 2
    q1, q3 = a + (m - a) / 2, m + (b - m) / 2
    a < q1 < m < q3 < b || return nothing
    times = (a, q1, m, q3, b)
    crossed(u, t) = any(locate_changed(loc, masks, regime, locate_eval(loc, u, _params(run, scratch.mode), t)))
    y4 = with_trial_holds(node.hold, preset) do
        u, hist = y, history
        for i in 1:4
            if i != 1
                u, hist = _lead(run, scratch, node, child, u, times[i])
                crossed(u, times[i]) && return nothing
            end
            u = _rest(run, scratch, node, child, hist, u, times[i], times[i + 1])
        end
        return u
    end
    y4 === nothing && return nothing
    # The group's elements at b, taken before the leading nodes there write
    # into the same state (D278).
    y4s = take(y4)
    yb, _ = _lead(run, scratch, node, child, y4, b)
    return crossed(yb, b) ? nothing : y4s
end

"""
The location share of spec/methods.md §18.6: the least share of a trial that
an event trial ends past its located switch (D303).
"""
const LOCATION_SHARE = 1.0e-8

"""
    location_tol(a, b, reltol) -> Float64

The location tolerance of a trial from `a` to `b` under the subcycle's
relative tolerance `reltol` (spec/methods.md §18.6, D312): the share `reltol`
of the trial, but no finer than `4 eps(T)`, `T = max(|a|, |b|)`, the
resolution of the times there.
"""
location_tol(a, b, reltol) = max(reltol * (b - a), 4 * eps(max(abs(a), abs(b))))

function fine_location_tol(a, b)
    e = eps(max(abs(a), abs(b)))
    return max(min(100 * e, LOCATION_SHARE * (b - a)), 4 * e)
end

"""
    start_run_size(a, h) -> Float64

The size of the run that finds the regimes just after the start of an
invocation at `a` whose first trial has the size `h` (spec/methods.md §18.6,
D315): [`LOCATION_SHARE`](@ref) of the trial, but no less than the resolution
of the times there.
"""
start_run_size(a, h) = max(LOCATION_SHARE * h, 4 * eps(max(abs(a), abs(a + h))))

"""
The process's counts of located switches (spec/methods.md §18.6): trials
that crossed and were located, those of them at a sliding surface (taken
held), location iterates, and the runs past a located switch (D303).
"""
const LOCATE_STATS = [Threads.Atomic{Int}(0) for _ in 1:4]

"""`(located, sliding, iterates)`: [`LOCATE_STATS`](@ref)'s counts."""
locate_stats() = (LOCATE_STATS[1][], LOCATE_STATS[2][], LOCATE_STATS[3][])

"""The runs past a located switch (D303): [`LOCATE_STATS`](@ref)'s fourth count."""
located_margins() = LOCATE_STATS[4][]

"""
    _locate_regime(...) -> (lo, hi, rhi) or nothing on cancellation

Locates the switch of a trial from `a` to `b` that crossed (spec/methods.md
§18.6, D212, D214, D215): the bracket `(lo, hi]` of trial sizes, at most
[`location_tol`](@ref) wide, such that the second run of a trial of size
`lo` is in the regime `ra` of its start at its midpoint and its end and that
of size `hi` is not. Each iterate runs the two halves from the state `y` the
leading nodes left at `a` (`ystart`, or `ystart()` where it places that
state in the state the group owns, D278; their `history`) off the tape under the trial
holds, evaluates the switching document after the leading nodes at its
midpoint and at its end, and is discarded. `SwitchLocator` picks the
iterates from `φ` over the monitors `mon` (the trial's at its midpoint `rm`
and end `rb`), the bracket kept by whether the regime changed. One more run,
[`LOCATION_SHARE`](@ref) of the trial past the bracket, then resolves the
switches that rounding splits at its end (D303): when its end has switched,
`hi` and `rhi` are its size and the regime there; otherwise they are the
bracket's end and the regime of the iterate there (`rb` while none
switched). A bracket still wider than the
tolerance after the locator's 200 iterates ends the run with
`LocationFailure` (spec/methods.md §12).

Where more than one element has switched at the bracket's end, location goes
on at `fine_location_tol` until one has or the bracket is that narrow; and to
that width where the run past the bracket finds another (D312).
"""
function _locate_regime(run, ctx, node, child, loc, masks, mon, ra, rm, rb, ystart, history, a, b, ctrls, preset, discard_trial!, cancelled)
    tol = location_tol(a, b, first(node.tol))
    coarse, fine = tol, min(fine_location_tol(a, b), tol)
    sl = SwitchLocator(b - a, tol, located_phi(mon, ra), run_phi(mon, rm, rb), !isempty(mon))
    rmhi, rhi = rm, rb
    # Only the bracket search needs the midpoint regime.
    function iterate(x; midpoint = true)
        bx, mx = a + x, a + x / 2
        scratch = ExecCtx(ctx.k, ctx.Δmacro, copy(ctx.occ), ForwardMode(Tape(), ctrls), ctx.increment_params, nothing, ctx.min_map_time)
        half_pair = with_trial_holds(node.hold, preset) do
            roles, pair = node.reuse_jacobian === :trial, new_pair()
            y0 = ystart isa AbstractVector ? ystart : ystart()
            ym = with_trial_role(() -> _rest(run, scratch, node, child, history, y0, a, mx), roles, :first, pair)
            cancelled() && return nothing
            ym, hm = _lead(run, scratch, node, child, ym, mx)
            rmx = midpoint ? locate_eval(loc, ym, _params(run, ctx.mode), mx) : nothing
            cancelled() && return nothing
            with_trial_role(() -> _rest(run, scratch, node, child, hm, ym, mx, bx), roles, :second, pair), rmx
        end
        if half_pair === nothing || cancelled()
            discard_trial!()
            return nothing
        end
        yx, rmx = half_pair
        yx, _ = _lead(run, scratch, node, child, yx, bx)
        r = locate_eval(loc, yx, _params(run, ctx.mode), bx)
        discard_trial!()
        return rmx, r
    end
    h = b - a
    several = _several_switched(loc, masks, ra, (rm, rb))
    # The run past the bracket found another switch.
    close = false
    while true
        while several || close || sl.hi[1] - sl.lo[1] > coarse
            cancelled() && return nothing
            x = locator_next(sl)
            x === nothing && break
            Threads.atomic_add!(LOCATE_STATS[3], 1)
            regimes = iterate(x)
            regimes === nothing && return nothing
            rmx, r = regimes
            # D215: switched at its midpoint or its end.
            switched = any(locate_changed(loc, masks, ra, rmx)) || any(locate_changed(loc, masks, ra, r))
            locator_update!(sl, x, switched, run_phi(mon, rmx, r))
            if switched
                rmhi, rhi = rmx, r
                several = _several_switched(loc, masks, ra, (rmx, r))
            end
        end
        lo, hi = sl.lo[1], sl.hi[1]
        hi - lo > (several || close ? tol : coarse) && throw(
            RunFailure(
                "LocationFailure",
                "subcycle $(node.id): the switch of a trial from t = $a to $b is bracketed in ($(a + lo), $(a + hi)] after $(locator_iterates(sl)) iterates, wider than $tol (spec/methods.md §18.6)"
            )
        )
        # Under the old rates a trial can cross a second threshold that the
        # first switch would have kept it from: where several elements have
        # switched, location goes on at the fine tolerance until the
        # bracket's end holds one.
        if !several || hi - lo <= fine
            # D303: at `hi` rounding decides which of the switches of one
            # quantity have switched. Past it by the margin all have, and
            # the event trial ends there.
            x = hi + max(LOCATION_SHARE * h, fine)
            past, inside = rb, x < h
            if inside
                cancelled() && return nothing
                regimes = iterate(x; midpoint = false)
                regimes === nothing && return nothing
                past = regimes[2]
            else
                x = h
            end
            # The margin can replace the first switch with another.
            done = hi - lo <= fine || !_several_switched(loc, masks, ra, (rmhi, rhi, past))
            inside && Threads.atomic_add!(LOCATE_STATS[done ? 4 : 3], 1)
            if done
                any(locate_changed(loc, masks, ra, past)) && return lo, x, past
                # Back in the start's regime there: the switched iterate stands.
                return lo, hi, rhi
            end
            # Another switch right after the first: only the fine tolerance
            # tells whether rounding separates them.
            close = true
        end
        tol = fine
        locator_tighten!(sl, tol)
    end
    return
end

# Whether the location between the regime `ra` and any of `at` has more than one
# threshold to tell apart: more than one element of the located observeds
# differs, bit for bit, or, where one does, more than one of its switching
# functions has changed sign there (a regime with several values, which can
# pass over one of them).
function _several_switched(loc, masks, ra, at)
    one = nothing
    for k in eachindex(loc.located)
        any(r -> _differ(masks[k], ra[k], r[k]), at) || continue
        for e in _locate_elements(masks[k], ra[k])
            any(r -> reinterpret(UInt64, r[k][e]) != reinterpret(UInt64, ra[k][e]), at) || continue
            one === nothing || return true
            one = (k, e)
        end
    end
    one === nothing && return false
    k, e = one
    side(x) = Int(x > 0) - Int(x < 0)
    n = 0
    for (j, of) in enumerate(loc.of)
        of == k || continue
        j += length(loc.located)
        crossed(i) = any(r -> side(r[j][i]) != side(ra[j][i]), at)
        elements = _locate_elements(masks[j], ra[j])
        n += length(ra[j]) == length(ra[k]) ? e in elements && crossed(e) : any(crossed, elements)
    end
    return n > 1
end

"""
    SwitchLocator(h, tol, φa, φb, monitors)

The bracket `(lo, hi]` of the location of a trial of size `h` that crossed
(spec/methods.md §18.6, D214), with the location tolerance `tol` and `φ` at
the trial's start and end, and the rule that picks its iterates:
`locator_next` gives the next size to try, `locator_update!`
takes its result. Each end and each tried size keeps its `φ` where usable:
finite, nonzero and of its side's sign (positive where the regime has not
switched, negative where it has).
"""
mutable struct SwitchLocator
    tol::Float64
    monitors::Bool
    lo::Tuple{Float64, Union{Nothing, Float64}}
    hi::Tuple{Float64, Union{Nothing, Float64}}
    # On each side, unswitched and switched, the latest point with a usable
    # φ before the bracket's end there.
    before::Vector{Union{Nothing, Tuple{Float64, Union{Nothing, Float64}}}}
    # The bracket's width before each iterate, and after the latest.
    widths::Vector{Float64}
    # A φ of the other side's sign was seen: the monitors do not predict
    # this switch, and the rest of the iterates are splits.
    misled::Bool
    # The next iterate is the location tolerance itself.
    at_start::Bool
end

# A size's φ where usable (`nothing` where not), and whether it has the
# other side's sign.
function _locator_usable(f, switched)
    (!isfinite(f) || f == 0) && return nothing, false
    (f < 0) == switched && return Float64(f), false
    return nothing, true
end

function SwitchLocator(h, tol, φa, φb, monitors::Bool)
    lo = (0.0, monitors ? first(_locator_usable(φa, false)) : nothing)
    hi = (Float64(h), monitors ? first(_locator_usable(φb, true)) : nothing)
    return SwitchLocator(Float64(tol), monitors, lo, hi, Any[nothing, nothing], [Float64(h)], false, !monitors)
end

"""
Goes on to a smaller location tolerance. While no size is known not to
switch, the next iterate is that tolerance: a switch at the trial's start.
"""
function locator_tighten!(l::SwitchLocator, tol)
    l.tol = tol
    l.at_start = l.lo[1] == 0
    return l
end

"""The iterates a `SwitchLocator` has taken."""
locator_iterates(l::SwitchLocator) = length(l.widths) - 1

"""
The next size a `SwitchLocator` tries, `nothing` once the bracket is
at most `tol` wide or after 200 iterates (spec/methods.md §18.6).
"""
function locator_next(l::SwitchLocator)
    lo, hi, tol = l.lo[1], l.hi[1], l.tol
    n = locator_iterates(l)
    (hi - lo <= tol || n >= 200) && return nothing
    x = if l.at_start
        tol  # a switch at the trial's start
    elseif !l.monitors && n == 1 && lo > 0
        hi - tol  # a switch at the trial's end
    else
        stalled = n >= 2 && l.widths[n + 1] > 0.5 * l.widths[n - 1]
        s = l.monitors && !l.misled && !stalled ? _locator_secant(l) : nothing
        if s !== nothing
            s
        elseif lo > 0 && hi > 4 * lo
            sqrt(lo * hi)
        else
            0.5 * (lo + hi)
        end
    end
    return min(max(x, lo + 0.25 * tol), hi - 0.25 * tol)
end

# The secant estimate: through the bracket's end b with the smaller |φ| and
# the latest point before it on its side with a usable φ, or the other end c
# without one, when it lies from b toward the
# other end c (c itself included), at least tol/2 from each end.
function _locator_secant(l::SwitchLocator)
    fl, fh = l.lo[2], l.hi[2]
    b, c = if fl !== nothing && fh !== nothing
        abs(fh) < abs(fl) ? (l.hi, l.lo) : (l.lo, l.hi)
    elseif fl !== nothing
        (l.lo, l.hi)
    elseif fh !== nothing
        (l.hi, l.lo)
    else
        return nothing
    end
    a = something(l.before[b[1] == l.hi[1] ? 2 : 1], c)
    (a[2] === nothing || b[2] === nothing) && return nothing
    (xa, fa), (xb, fb) = a, b
    (xa == xb || fa == fb) && return nothing
    s = xb - fb * (xb - xa) / (fb - fa)
    # Toward c, as far as c itself (a switch at c).
    dir = c[1] > xb ? 1.0 : -1.0
    (dir * (s - xb) > 0 && dir * (c[1] - s) >= 0) || return nothing
    t1 = 0.5 * l.tol
    dir * (s - xb) < t1 && (s = xb + dir * t1)
    dir * (c[1] - s) < t1 && (s = c[1] - dir * t1)
    return s
end

"""Takes a `SwitchLocator`'s iterate at `x`: whether it has switched, and its `φ`."""
function locator_update!(l::SwitchLocator, x, switched::Bool, φ)
    f = nothing
    if l.monitors
        f, wrong = _locator_usable(φ, switched)
        wrong && (l.misled = true)
    end
    p = (Float64(x), f)
    side = switched ? 2 : 1
    stale = switched ? l.hi : l.lo
    stale[2] === nothing || (l.before[side] = stale)
    switched ? (l.hi = p) : (l.lo = p)
    push!(l.widths, l.hi[1] - l.lo[1])
    l.at_start = false
    return l
end

"""
A grouped subcycle's located regimes (spec/methods.md §18.6, D212): its
switching document (spec/plan.md §6.10), whose first entries are the located
observeds and the rest their switching functions; `of` the located
observed's position of each switching function; `held` the held inputs of the
child's leaves, whose reads say which elements a group compares (D290).
"""
struct GroupLocate
    doc::Any
    located::Vector{String}
    of::Vector{Int}
    held::Vector{HeldInputs}
end

"""The held inputs of the planned operators of `node`'s leaves."""
function leaf_held_inputs(node::Node)
    out = Base.IdSet{HeldInputs}()
    add!(o) = nothing
    add!(o::FrozenTendency) = foreach(add!, o.inner.ops)
    add!(o::PartOperator) = add!(o.op)
    add!(o::Union{PlannedOperator, LeafOperator}) = (h = _planned(o).held; h === nothing || push!(out, h); nothing)
    for n in allnodes(node)
        n isa LeafNode && foreach(add!, n.ops.ops)
    end
    return collect(out)
end

"""
    locate_scope(l::GroupLocate) -> Union{Nothing, LocateScope}

Where the running group evaluates the switching document of `l` and which
elements it compares (spec/methods.md §18.6, D290), found at its first
evaluation; `nothing` outside a group. The group compares the regimes its
leaves read as held inputs at the elements read, at whatever cells. A regime
that no leaf holds is read only through the held regimes' definitions (D228):
it is compared at the group's cell and at the other cells whose held regimes
the group reads. A switching function goes with its regime's elements.
"""
function locate_scope(l::GroupLocate)
    gc = get(task_local_storage(), :esi_group_cells, nothing)
    gc === nothing && return nothing
    return get!(gc.located, l.located) do
        F, sets = _locate_document(l), gc.programs.sets
        reads = Dict{String, Union{Nothing, Vector{Int}}}()
        for h in l.held, (o, es) in zip(h.names, group_held_elements(gc, h))
            o in l.located || continue
            other = get(reads, o, Int[])
            reads[o] = es === nothing || other === nothing ? nothing : sort!(union(other, es))
        end
        more = Vector{Int32}[]
        for (k, o) in enumerate(l.located)
            at = get(reads, o, nothing) === nothing ? nothing : element_cells(F, k, sets, reads[o])
            at === nothing || append!(more, at)
        end
        cells = with_cells(gc.cells, more)
        every = any(isnothing, values(reads))
        elements = Union{Nothing, Vector{Int}}[
            haskey(reads, o) ? reads[o] : every ? nothing : elements_at_cells(F, k, sets, cells)
                for (k, o) in enumerate(l.located)
        ]
        for (j, k) in enumerate(l.of)
            m = length(l.located) + j
            at = elements[k] === nothing ? nothing : element_cells(F, k, sets, elements[k])
            push!(
                elements, elements[k] === nothing ? nothing :
                    elements_at_cells(F, m, sets, at === nothing ? cells : reduce(hcat, unique(at); init = zeros(Int32, length(sets), 0)))
            )
        end
        program = every ? nothing : group_cell_program(F.observeds)
        LocateScope(program === nothing ? nothing : at_group_cells(program, cells), elements, F)
    end
end

_locate_document(l::GroupLocate) = l.doc isa PlannedLimit ? l.doc.values : l.doc

"""
The switching document's values at the model state `u`: one vector per entry,
in a group only the elements that [`locate_scope`](@ref) lists, in its order.
"""
function locate_eval(l::GroupLocate, u, p, t)
    s = locate_scope(l)
    v = s === nothing ? frozen_values(l.doc, u, p, t) :
        frozen_values(l.doc, u, p, t; at_cells = false, cell_program = s.program, dofs = s.dofs)
    length(v) == length(l.located) + length(l.of) || error(
        "switching document: $(length(v)) entries for $(length(l.located)) regimes and $(length(l.of)) switching functions"
    )
    return v
end

"""The located regimes at the trial start, at the elements the group holds."""
function locate_presets(l::GroupLocate, regime)
    s = locate_scope(l)
    return Dict(o => LocatedPreset(regime[k], s === nothing ? nothing : s.elements[k]) for (k, o) in enumerate(l.located))
end

"""The held elements of each entry a crossing is found at: `nothing` for all of them, until [`locate_without_repeats`](@ref) takes some out."""
locate_masks(l::GroupLocate) = Any[nothing for _ in 1:(length(l.located) + length(l.of))]

"""The located observeds whose values differ between `a` and `b` at the group's elements, bit for bit."""
locate_changed(l::GroupLocate, masks, a, b) = Bool[_differ(masks[k], a[k], b[k]) for k in eachindex(l.located)]

# Whether `a` and `b` differ, bit for bit, at an element `mask` holds (`nothing`:
# all of them). A function barrier: the masks and the switching document's
# values are untyped, and a comparison made on them dispatches and boxes at
# every element.
_locate_elements(mask, a) = mask === nothing ? eachindex(a) : mask
_locate_elements(mask::AbstractVector{Bool}, a) = Iterators.filter(e -> mask[e], eachindex(a))
_differ(mask, a, b) = any(e -> reinterpret(UInt64, a[e]) != reinterpret(UInt64, b[e]), _locate_elements(mask, a))

function locate_trial_changes(loc, masks, pre_event, regime, rb, rmid)
    changes(m) = locate_changed(loc, m, regime, rb) .| locate_changed(loc, m, regime, rmid)
    all_changed = changes(masks)
    pre_event === nothing && return masks, all_changed, all_changed
    masks = locate_without_repeats(loc, masks, pre_event, regime, rb)
    masks = locate_without_repeats(loc, masks, pre_event, regime, rmid)
    return masks, all_changed, changes(masks)
end

"""
The masks with the elements the event `(pre, post)` switched that change
again between `a` and `b` taken out, and with them the same elements of
their switching functions of the same length (spec/methods.md §18.6).
"""
function locate_without_repeats(l::GroupLocate, masks, (pre, post), a, b)
    nl = length(l.located)
    s = locate_scope(l)
    out = copy(masks)
    bits(r, k, e) = reinterpret(UInt64, r[k][e])
    # The element over the domain of the value held at `e`, and the entry's length there.
    element(k, e) = s === nothing || s.elements[k] === nothing ? e : s.elements[k][e]
    entry_length(k) = s === nothing ? length(a[k]) : s.sizes[k]
    for k in 1:nl
        repeated = Set{Int}()
        for e in _locate_elements(masks[k], a[k])
            bits(a, k, e) == bits(b, k, e) && continue
            bits(pre, k, e) == bits(post, k, e) && continue
            push!(repeated, element(k, e))
        end
        isempty(repeated) && continue
        out[k] = Int[e for e in _locate_elements(masks[k], a[k]) if element(k, e) ∉ repeated]
        for (j, o) in enumerate(l.of)
            m = nl + j
            if o == k && entry_length(m) == entry_length(k)
                out[m] = Int[e for e in _locate_elements(masks[m], a[m]) if element(m, e) ∉ repeated]
            end
        end
    end
    return out
end

"""
Whether a switching function the group compares is exactly zero in `a`: a
regime's condition sits on its threshold there.
"""
locate_on_threshold(l::GroupLocate, masks, a) = any(
    m -> _on_threshold(masks[m], a[m]),
    (length(l.located) + 1):(length(l.located) + length(l.of))
)
_on_threshold(mask, values) = any(e -> iszero(values[e]), _locate_elements(mask, values))

"""
The monitors of a crossing from `a` to `b` (spec/methods.md §18.6):
`(entry, element, sign)` of each switching function element of a changed
regime at the group with `g_a ≠ 0` and `σ g_b < 0`.
"""
function locate_monitors(l::GroupLocate, masks, changed, a, b)
    nl = length(l.located)
    out = Tuple{Int, Int, Float64}[]
    for (j, k) in enumerate(l.of)
        changed[k] || continue
        m = nl + j
        for e in _locate_elements(masks[m], a[m])
            ga, gb = a[m][e], b[m][e]
            if ga != 0.0 && !isnan(ga)
                s = sign(ga)
                s * gb < 0.0 && push!(out, (m, e, s))
            end
        end
    end
    return out
end

"""`φ` of spec/methods.md §18.6: the smallest monitor at a state, `+∞` without monitors, NaN where one is NaN."""
function located_phi(mon, r)
    out = Inf
    for (m, e, s) in mon
        v = s * r[m][e]
        isnan(v) && return NaN
        out = min(out, v)
    end
    return out
end

"""`φ` of a run of two halves (spec/methods.md §18.6, D215): the smaller of `φ` at its midpoint `rm` and at its end `r`, NaN where either is."""
function run_phi(mon, rm, r)
    pm, pe = located_phi(mon, rm), located_phi(mon, r)
    return isnan(pm) || isnan(pe) ? NaN : min(pm, pe)
end
