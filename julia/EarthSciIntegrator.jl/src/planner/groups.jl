# Subcycles with `group` or `tolerance` (spec/run-config.md §4.8, §8 rule 23;
# spec/plan.md §7.1 "Groups and tolerance" and "The coupling test"; D196).

"""Whether schedule node `n` is a subcycle with `group` or `tolerance` (D196)."""
is_grouped_subcycle(n::SNode) = n.kind == "subcycle" && (haskey(n.spec, "group") || haskey(n.spec, "tolerance"))

"""The `group` index sets of a subcycle node, as written (none without `group`)."""
subcycle_group(n::SNode) = String[String(x) for x in get(n.spec, "group", Any[])]

"""The paths of the leaves inside a subcycle with `group` or `tolerance`: their omitted or `"auto"` `dt_scope` resolves to `global` (§7.1)."""
function grouped_leaves(root::SNode)
    out = Set{String}()
    for n in allnodes(root)
        is_grouped_subcycle(n) || continue
        for c in allnodes(n.children[1])
            is_leaflike(c) && push!(out, c.path)
        end
    end
    return out
end

"""
    subcycle_writes(ctx, n) -> Vector{String}

The variables the child of subcycle `n` writes, in code-point order: its
leaves' operators' writes (their `frozen` operators' included), its solves'
unknowns and relax `last_pass` targets (D221) and its maps' targets (a
parameter target included).
"""
function subcycle_writes(ctx, n::SNode)
    out = Set{String}()
    for c in allnodes(n.children[1])
        if is_leaflike(c)
            for (o, _) in vcat(operator_refs(c), frozen_refs(c))
                haskey(ctx.ops, o) && union!(out, ctx.ops[o].writes)
            end
        elseif c.kind == "solve"
            union!(out, String.(collect(c.spec["unknowns"])))
            # D221: a relax method's last_pass targets.
            lp = get(get(get(c.spec, "method", Dict{String, Any}()), "relax", Dict{String, Any}()), "last_pass", nothing)
            lp isa AbstractDict && union!(out, String.(collect(keys(lp))))
        elseif c.kind == "map"
            o = String(c.spec["map"])
            haskey(ctx.maps, o) && union!(out, String.(ctx.maps[o]["writes"]))
        end
    end
    return sort!(collect(out))
end

"""
    check_groups(ctx, nodes)

spec/run-config.md §8 rule 23 (D196), right after rule 21, for each subcycle
with `group` or `tolerance` in tree order: its `group` entries; the nodes of
its child in tree order (each node's kind, then a leaf's `dt_scope`); with
`group`, the variables its child writes; `tolerance` with no leaf; the keys
of `tolerance.abstol`, then the names it gives.
"""
function check_groups(ctx, nodes)
    m = ctx.model
    for n in nodes
        is_grouped_subcycle(n) || continue
        seen = Set{String}()
        for (i, x) in enumerate(get(n.spec, "group", Any[]))
            at = nptr(n, "group", i - 1)
            x = String(x)
            haskey(m.sizes, x) || refuse("name_unresolved", at, "subcycle group $x is not an index set of the model")
            x in seen && refuse("subcycle_group_invalid", at, "subcycle group names the index set $x twice (D196)")
            push!(seen, x)
        end
        for c in allnodes(n.children[1])
            fixed = c.kind == "subcycle" && haskey(c.spec, "n")
            (c.kind in ("sequence", "strang", "leaf", "solve", "map") || fixed) || refuse(
                "subcycle_group_invalid", nptr(c),
                "node $(c.id) is a $(c.kind == "subcycle" ? "adaptive subcycle" : c.kind); the child of a subcycle with group or tolerance holds only sequence, strang, leaf, solve, map and fixed-n subcycle nodes (D196)"
            )
            haskey(n.spec, "group") && haskey(c.spec, "uses_increment") && refuse(
                "subcycle_group_invalid", nptr(c, "uses_increment"),
                "uses_increment may read another group's state through its parameter binding"
            )
            if c.kind == "leaf"
                s = local_scope(c)
                s === nothing || refuse(
                    "subcycle_group_invalid", nptr(c, "control", "dt_scope"),
                    "leaf $(c.id) has dt_scope \"$s\" inside a subcycle with group or tolerance; its group, not its cells, steps alone (D196)"
                )
            end
        end
        G = subcycle_group(n)
        if !isempty(G)
            for v in subcycle_writes(ctx, n)
                sh = get(m.shapes, v, String[])
                for x in G
                    count(==(x), sh) == 1 || refuse(
                        "subcycle_group_invalid", nptr(n, "group"),
                        "the subcycle's child writes $v, of shape $(sh), which does not hold the group set $x at exactly one dimension (D196)"
                    )
                end
            end
        end
        tol = get(n.spec, "tolerance", nothing)
        tol === nothing && continue
        any(c -> c.kind == "leaf", allnodes(n.children[1])) || refuse(
            "subcycle_group_invalid", nptr(n, "tolerance"),
            "a subcycle with tolerance needs a leaf in its child: the error estimate is measured on the states its leaves write (D196)"
        )
        abstol = get(tol, "abstol", nothing)
        if abstol isa AbstractDict
            for k in sort!(String.(collect(keys(abstol))))
                name_kind(m, k) === :state || refuse(
                    "name_wrong_kind", nptr(n, "tolerance", "abstol", k), "tolerance.abstol key $k is not a state"
                )
            end
        end
        check_abstol_names(m, n)
    end
    return nothing
end

"""
    grouped_limit_invalid(m, shape, G) -> Union{Nothing, String}

spec/run-config.md §3.4 (D196): an array expression limit of a subcycle with
`group` must hold each group set exactly once in its shape, checked only
when every group entry is an index set (rule 23 refuses another entry at
its pointer).
"""
function grouped_limit_invalid(m::PlanModel, shape, G)
    isempty(shape) && return nothing
    all(x -> haskey(m.sizes, x), G) || return nothing
    for x in G
        count(==(x), shape) == 1 || return "the expression limit has the shape $(repr(shape)), which does not hold the subcycle's group set $x exactly once"
    end
    return nothing
end

"""
    resolve_subcycle_groups!(ctx, n, out)

The resolved subcycle's `group`, `group_dims` and `tolerance` (§7.1, D196).
"""
function resolve_subcycle_groups!(ctx, n::SNode, out::AbstractDict)
    m = ctx.model
    if haskey(n.spec, "group")
        G = subcycle_group(n)
        out["group"] = Any[G...]
        out["group_dims"] = Dict{String, Any}(
            v => Any[findfirst(==(x), m.shapes[v]) for x in G] for v in subcycle_writes(ctx, n)
        )
    end
    if haskey(n.spec, "tolerance")
        tol = n.spec["tolerance"]
        out["tolerance"] = Dict{String, Any}(
            "reltol" => get(tol, "reltol", 1.0e-3), "abstol" => get(tol, "abstol", 1.0e-6)
        )
        dims = abstol_dims(ctx, n)
        dims === nothing || (out["tolerance"]["abstol_dims"] = dims)
        # D209: its trial-held observeds, as given.
        haskey(tol, "hold") && (out["tolerance"]["hold"] = tol["hold"])
        # D212: its located regimes, as given, and the located regime of
        # each switching function of its switching document (§6.10), in the
        # document's order.
        if haskey(tol, "locate")
            out["tolerance"]["locate"] = tol["locate"]
            out["tolerance"]["switching"] = Any[switching_of(m, n.spec)...]
        end
        haskey(tol, "reuse_jacobian") && (out["tolerance"]["reuse_jacobian"] = tol["reuse_jacobian"])
        # The first pair's size, in seconds (spec/run-config.md §4.8).
        haskey(tol, "first_step") &&
            (out["tolerance"]["first_step"] = plan_duration(m, tol["first_step"], nptr(n, "tolerance", "first_step")))
    end
    return out
end

# ---------------------------------------------------------------------------
# The coupling test (spec/plan.md §7.1, D196)

"""Whether index `ri` of a band's row and `ci` of its column name the same group: the same index name, not contracted, or the same fixed integer."""
function _same_group_index(ri, ci, contracted)
    if ri isa AbstractString && ci isa AbstractString
        return ri == ci && !any(c -> c[1] == ci, contracted)
    end
    ri isa Integer && ci isa Integer && !(ci isa Bool) && return ri == ci
    return false
end

"""
    band_couples(b, W, G, rowshape, colshape) -> Bool

Whether band `b` couples two groups of `G` (§7.1): its column is a variable
the child writes and its row does not read it at its own group.
"""
function band_couples(b::BandEntry, W::Set{String}, G::Vector{String}, rowshape, colshape)
    b.col in W || return false
    R, C = rowshape(b.row), colshape(b.col)
    R === nothing && return true
    for x in G
        count(==(x), R) == 1 || return true
        dr, dc = findfirst(==(x), R), findfirst(==(x), C)
        (dc === nothing || dr > length(b.row_idx) || dc > length(b.col_idx)) && return true
        _same_group_index(b.row_idx[dr], b.col_idx[dc], b.contracted) || return true
    end
    return false
end

"""The structure-only entries (§5.2.2) of a derived document, as [`BandEntry`](@ref)s, with the document's state shapes."""
function document_structure(d::DerivedDocument, what::AbstractString)
    entries = document_bands(d.flat, what; coefficients = false)
    shapes = Dict{String, Vector{String}}(
        String(k) => String[String(s) for s in something(v.shape, String[])] for (k, v) in d.flat.state_variables
    )
    return BandEntry[BandEntry(en) for en in entries], shapes
end

"""
    check_coupling(b, ctx, schedule)

The coupling test (spec/plan.md §7.1, D196), after pass 6 has built the map
and limit documents: for each subcycle with `group` in tree order, its
dependence bands in order, the first that couples two groups refusing the
plan, `subcycle_group_coupled`, at its node's pointer (a limit's
`P/limits/<i>`).
"""
function check_coupling(b, ctx, schedule)
    schedule === nothing && return nothing
    m = ctx.model
    root = build_snode(schedule, "root", "/schedule", false)
    for n in allnodes(root)
        n.kind == "subcycle" && haskey(n.spec, "group") || continue
        G = subcycle_group(n)
        W = Set(subcycle_writes(ctx, n))
        colshape(c) = get(m.shapes, c, String[])
        function refuse_if(bands, shapes, at, what)
            rowshape(r) = haskey(shapes, r) ? shapes[r] : get(m.shapes, r, nothing)
            for band in bands
                band_couples(band, W, G, rowshape, colshape) && refuse(
                    "subcycle_group_coupled", at,
                    "$what reads $(band.col) at another group of $(join(G, ", ")) (row $(band.row), column indices $(JSON.json(band.col_idx))): the groups cannot run their substeps alone (D196)"
                )
            end
            return nothing
        end
        none = Dict{String, Vector{String}}()
        for c in allnodes(n.children[1])
            at = nptr(c)
            if is_leaflike(c)
                for (o, _) in vcat(operator_refs(c), frozen_refs(c))
                    for t in ctx.pass2_terms[o]
                        refuse_if(BandEntry[x for x in something(t.bands, BandEntry[]) if !x.argument], none, at, "operator $o of node $(c.id)")
                    end
                end
            elseif c.kind == "solve"
                op = ctx.ops[String(c.spec["solve"])]
                refuse_if(BandEntry[BandEntry(x) for x in op.structure["bands"]], none, at, "operator $(op.name) of solve node $(c.id)")
                if !isempty(op.frozen)
                    fr = last(first(frozen_documents!(b, ctx, op)))
                    bands, shapes = document_structure(fr, "the frozen residual document of operator $(op.name)")
                    refuse_if(bands, shapes, at, "a frozen observed of solve node $(c.id)")
                end
            elseif c.kind == "map"
                o = String(c.spec["map"])
                bands, shapes = document_structure(b.observed_docs["derived/$o.map.esm"], "the map document of $o")
                refuse_if(bands, shapes, at, "map node $(c.id)")
            end
        end
        for (i, l) in enumerate(get(n.spec, "limits", Any[]))
            name = l isa AbstractString ? String(l) : haskey(l, "expr") ? String(l["name"]) : nothing
            name === nothing && continue
            bands, shapes = document_structure(b.observed_docs["derived/$name.limit.esm"], "the limit document of $name")
            refuse_if(bands, shapes, nptr(n, "limits", i - 1), "limit $name")
        end
        # The named absolute tolerances: the subcycle's own, then its child's
        # leaves', a node's name once.
        for c in vcat(SNode[n], SNode[c for c in allnodes(n.children[1]) if is_leaflike(c)])
            seen = Set{String}()
            for (at, _, v) in named_abstol(c)
                v in seen && continue
                push!(seen, v)
                bands, shapes = document_structure(b.observed_docs["derived/$v.abstol.esm"], "the document of the absolute tolerance $v")
                refuse_if(bands, shapes, at, "the absolute tolerance $v")
            end
        end
    end
    return nothing
end
