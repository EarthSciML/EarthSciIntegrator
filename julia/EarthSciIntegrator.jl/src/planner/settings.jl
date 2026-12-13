# Resolved settings other than the schedule (spec/plan.md §7.3–§7.7).

"""
    resolve_step(m, config) -> Dict

spec/plan.md §7.3: `dt` (seconds) or `limits` (each `{"max": seconds}`; an
observed limit was refused in §7.1) when given; `hit` always, sorted;
`hit_multiples` and `resolution` in seconds when given.
"""
function resolve_step(m::PlanModel, config::AbstractDict)
    step = get(config, "step", Dict{String, Any}())
    out = Dict{String, Any}()
    haskey(step, "dt") && (out["dt"] = plan_duration(m, step["dt"], "/step/dt"))
    if haskey(step, "limits")
        lims = Any[]
        for (i, l) in enumerate(step["limits"])
            at = jptr("/step/limits", i - 1)
            # An observed limit as written (§7.3, D132).
            push!(lims, l isa AbstractString ? String(l) : haskey(l, "expr") ? l : Dict{String, Any}("max" => plan_duration(m, l["max"], jptr(at, "max"))))
        end
        out["limits"] = lims
    end
    out["hit"] = sort!(unique!(String.(get(step, "hit", String[]))))
    haskey(step, "hit_multiples") && (out["hit_multiples"] = plan_duration(m, step["hit_multiples"], "/step/hit_multiples"))
    haskey(step, "resolution") && (out["resolution"] = plan_duration(m, step["resolution"], "/step/resolution"))
    haskey(step, "after") && (out["after"] = String(step["after"]))
    return out
end

"""
    leaf_cells(ctx, names, cls) -> Int

spec/plan.md §7.4's cells: the largest, over the states the leaf's operators
write, of the product of the sizes of the state's dimensions on horizontal
axes and, for a pointwise leaf only, on the vertical axis; other axes are not
counted, and a state with no such dimension counts 1.
"""
function leaf_cells(ctx, names, cls::Symbol)
    axes, m = ctx.axes, ctx.model
    counted(X) = X in axes.horizontal || (cls === :pointwise && X == axes.vertical)
    written = unique!(reduce(vcat, (ctx.ops[o].writes for o in names); init = String[]))
    return maximum((prod((m.sizes[X] for X in get(m.shapes, s, String[]) if counted(X)); init = 1) for s in written); init = 1)
end

"""
    resolve_partition(ctx, root) -> Dict

spec/plan.md §7.4 (D77): `ranks` and `tiles` (default `[1, 1]`), checked
against the horizontal axes; `halo` per horizontal axis, the largest stencil
radius in either direction, absent without horizontal axes; `shards` per
pointwise or column `leaf` node by node id (a `coupled` node gets none);
`lanes` (by node id, for such a leaf whose own `partition` gives it) and
`reshard` (by node id, for a leaf whose `dt_scope` is `shard`, `"none"` when
not given), each absent when empty (D104). A
`partition.shards` entry whose key is a `coupled` node's id, or an operator a
`coupled` node names, is `run_config_invalid` at `/partition/shards/<key>`,
checked in code-point order of the key before the rest of `shards`.
"""
function resolve_partition(ctx, root::SNode)
    config, axes, m = ctx.config, ctx.axes, ctx.model
    p = get(config, "partition", Dict{String, Any}())
    ranks = Int.(get(p, "ranks", [1, 1]))
    tiles = Int.(get(p, "tiles", [1, 1]))
    for a in 1:2
        if a > length(axes.horizontal)
            (ranks[a] == 1 && tiles[a] == 1) || refuse(
                "partition_axis_missing", "/partition",
                "ranks or tiles divide horizontal axis $a, which the model does not have"
            )
        else
            X = axes.horizontal[a]
            ranks[a] * tiles[a] > m.sizes[X] && refuse(
                "partition_too_fine", "/partition",
                "ranks × tiles = $(ranks[a] * tiles[a]) exceeds axis $X's size $(m.sizes[X])"
            )
        end
    end
    out = Dict{String, Any}("ranks" => ranks, "tiles" => tiles)
    if !isempty(axes.horizontal)
        halo = Dict{String, Any}(X => 0 for X in axes.horizontal)
        for (_, op) in ctx.ops
            need_locality(op) === :stencil || continue
            for (X, (l, u)) in op.radius
                halo[X] = max(halo[X], l, u)
            end
        end
        out["halo"] = halo
    end
    rshards = get(p, "shards", Dict{String, Any}())
    coupled = [n for n in allnodes(root) if n.kind == "coupled"]
    coupled_keys = union(Set(n.id for n in coupled), Set(o for n in coupled for o in leaf_ops(n)))
    for k in sort!(String.(collect(keys(rshards))))
        k in coupled_keys && refuse(
            "run_config_invalid", jptr("/partition/shards", k),
            "partition.shards entry $k names a coupled node or an operator of one, which is not sharded at M2"
        )
    end
    shards = Dict{String, Any}()
    lanes = Dict{String, Any}()
    reshard = Dict{String, Any}()
    for n in allnodes(root)
        n.kind == "leaf" || continue
        names = leaf_ops(n)
        cls = reduce(coarser, (need_locality(ctx.ops[o]) for o in names))
        cls in (:pointwise, :column) || continue
        lp = get(n.spec, "partition", Dict{String, Any}())
        v = if haskey(lp, "shards")
            lp["shards"]
        elseif haskey(lp, "shard_size")
            cld(leaf_cells(ctx, names, cls), Int(lp["shard_size"]))
        elseif haskey(rshards, n.id)
            rshards[n.id]
        else
            entries = [(o, rshards[o]) for o in names if haskey(rshards, o)]
            for (o, s) in entries
                s == entries[1][2] || refuse(
                    "partition_conflict", jptr("/partition/shards", o),
                    "partition.shards gives operators $(entries[1][1]) and $o of leaf $(n.id) different counts"
                )
            end
            isempty(entries) ? 1 : entries[1][2]
        end
        shards[n.id] = v == "auto" ? 1 : Int(v)
        # D104: the lane capacity a leaf gives, and the re-sharding of a leaf
        # whose dt_scope is shard ("none" when not given). Only a given
        # dt_scope can be shard (§5.5.3).
        haskey(lp, "lanes") && (lanes[n.id] = Int(lp["lanes"]))
        if get(get(n.spec, "control", Dict{String, Any}()), "dt_scope", "auto") == "shard"
            reshard[n.id] = get(lp, "reshard", "none")
        end
    end
    out["shards"] = shards
    isempty(lanes) || (out["lanes"] = lanes)
    isempty(reshard) || (out["reshard"] = reshard)
    return out
end

const _PRECISION_ROLES = ("state", "rhs", "jacobian", "factors", "tables")
const _PRECISION_BITS = Dict("f16" => 16, "bf16" => 16, "f32" => 32, "f64" => 64)
_below(a, b) = _PRECISION_BITS[a] < _PRECISION_BITS[b]

"""The declared precision governing a state: its own `element_type`, else the domain's; `nothing` when unspecified (esm-spec §11.3.1)."""
function declared_precision(m::PlanModel, s)
    et = m.flat.state_variables[s].element_type
    et === nothing && m.flat.domain !== nothing && (et = m.flat.domain.element_type)
    et === nothing && return nothing
    return et == "Float32" ? "f32" : et == "Float64" ? "f64" : et
end

"""
    resolve_precision(ctx, root; check_rosenbrock) -> Dict

spec/plan.md §7.5: all five roles for every leaf and coupled node, by id: the
node-id entry over the leaf's operators' entries over `default`, role by
role; unset roles from the declared `element_type`. Refusals:
`precision_conflict`, `precision_contradicts_declaration`,
`precision_rhs_below_state` and, for leaves whose method is given,
`precision_low_with_classical_rosenbrock`, each at the `/precision` entry that
set the offending role (for an unset role, the entry of the role it defaults
from). A leaf whose written states declare different `element_type`s is
`precision_contradicts_declaration` whatever the roles, at the entry that set
`state`, else at the leaf's pointer. For a leaf whose `alg` is `"auto"` the
classical-Rosenbrock check runs after §5.5.3 ([`check_rosenbrock_precision`](@ref)).
"""
function resolve_precision(ctx, root::SNode)
    pc = get(ctx.config, "precision", Dict{String, Any}())
    out = Dict{String, Any}()
    sources = Dict{String, Dict{String, String}}()
    for n in allnodes(root)
        is_leaflike(n) || continue
        names = leaf_ops(n)
        roles = Dict{String, String}()
        src = Dict{String, String}()
        for r in _PRECISION_ROLES
            if haskey(pc, n.id) && haskey(pc[n.id], r)
                roles[r] = pc[n.id][r]; src[r] = n.id
                continue
            end
            ents = [(o, pc[o][r]) for o in names if haskey(pc, o) && haskey(pc[o], r)]
            # Reported at the first entry, in the leaf's operator order, that
            # disagrees with the first entry setting the role (as partition_conflict).
            for (o, v) in ents
                v == ents[1][2] || refuse(
                    "precision_conflict", jptr("/precision", o),
                    "precision entries for operators $(ents[1][1]) and $o of leaf $(n.id) disagree on $r"
                )
            end
            if !isempty(ents)
                roles[r] = ents[1][2]; src[r] = ents[1][1]
            elseif haskey(pc, "default") && haskey(pc["default"], r)
                roles[r] = pc["default"][r]; src[r] = "default"
            end
        end
        written = sort!(unique!(reduce(vcat, (ctx.ops[o].writes for o in names); init = String[])))
        decl = filter(!isnothing, [declared_precision(ctx.model, s) for s in written])
        length(unique(decl)) > 1 && refuse(
            "precision_contradicts_declaration",
            haskey(src, "state") ? jptr("/precision", src["state"]) : nptr(n),
            "the states of leaf $(n.id) declare different element_types ($(join(unique(decl), ", "))), so no state role satisfies them all"
        )
        haskey(roles, "state") || (roles["state"] = isempty(decl) ? "f64" : decl[1])
        haskey(roles, "rhs") || (roles["rhs"] = roles["state"])
        haskey(roles, "jacobian") || (roles["jacobian"] = roles["rhs"])
        haskey(roles, "factors") || (roles["factors"] = roles["rhs"])
        haskey(roles, "tables") || (roles["tables"] = "f64")
        for r in ("state", "rhs")
            haskey(src, r) || continue
            any(!=(roles[r]), decl) && refuse(
                "precision_contradicts_declaration", jptr("/precision", src[r]),
                "precision $r = $(roles[r]) on leaf $(n.id) contradicts a declared element_type ($(join(unique(decl), ", ")))"
            )
        end
        _below(roles["rhs"], roles["state"]) && refuse(
            "precision_rhs_below_state",
            jptr("/precision", role_source(src, "rhs")),
            "precision rhs = $(roles["rhs"]) is below state = $(roles["state"]) on leaf $(n.id)"
        )
        alg = get(n.spec, "alg", "auto")
        alg == "auto" || check_rosenbrock_precision(n, alg, roles, src)
        out[n.id] = Dict{String, Any}(roles)
        sources[n.id] = src
    end
    return out, sources
end

"""The precision entry that set role `r`, or, for an unset role, the entry of the role it defaults from (§7.5)."""
role_source(src, r) = haskey(src, r) ? src[r] : r in ("jacobian", "factors") ? role_source(src, "rhs") :
    r == "rhs" ? role_source(src, "state") : "default"

"""`precision_low_with_classical_rosenbrock`: a `jacobian` or `factors` role below `rhs` on a Rosenbrock method other than `Rosenbrock23` (architecture §8)."""
function check_rosenbrock_precision(n::SNode, alg, roles, src)
    (TABLEAUS[alg].family === :rosenbrock && alg != "Rosenbrock23") || return
    for r in ("jacobian", "factors")
        _below(roles[r], roles["rhs"]) && refuse(
            "precision_low_with_classical_rosenbrock",
            jptr("/precision", role_source(src, r)),
            "precision $r = $(roles[r]) is below rhs = $(roles["rhs"]) on $alg, a classical Rosenbrock method (leaf $(n.id))"
        )
    end
    return
end

"""Glob over qualified names: `*` matches any characters, dots included (spec/run-config.md §7.2)."""
glob_match(pat::AbstractString, s::AbstractString) =
    occursin(Regex("^" * join(map(p -> replace(p, r"[\\^$.|?+()\[\]{}]" => s"\\\0"), split(pat, '*')), ".*") * "\\z"), s)

"""The step-size parameters that the adjoint holds constant (§5.8)."""
function adjoint_bound_parameters(ctx, root::SNode)
    bound = Set{String}()
    for n in allnodes(root)
        is_leaflike(n) && haskey(n.spec, "bind_dt") && union!(bound, String.(keys(n.spec["bind_dt"])))
    end
    for (_, op) in ctx.ops
        op.bind_dt === nothing || union!(bound, String.(keys(op.bind_dt)))
    end
    return bound
end

"""
    check_adjoint(ctx, root)

spec/plan.md §7.6, spec/run-config.md §8 rule 11: each `adjoint.wrt` entry
must match something once parameters bound by `bind_dt` are left out
(`wrt_matches_nothing`), and must not name a bound parameter
(`wrt_bound_parameter`).

The prefixes range over (§7.6): `u0` the state; `params:` the scalar
parameters (`numeric`: those with a numeric default); `fields:` the array
parameters; `forcing:` nothing at M2, so a `forcing:` entry matches nothing.
"""
function check_adjoint(ctx, root::SNode)
    adj = ctx.config["adjoint"]
    m = ctx.model
    bound = adjoint_bound_parameters(ctx, root)
    # §7.6: data-fed parameters match `forcing:` only, and only the used ones.
    scalars = [p for p in m.params if !haskey(m.shapes, p) && !is_forcing(m, p)]
    arrays = [p for p in m.params if haskey(m.shapes, p) && !is_forcing(m, p)]
    fed = used_forcing(m)
    for (i, w) in enumerate(adj["wrt"])
        at = jptr("/adjoint/wrt", i - 1)
        if w == "u0"
            isempty(m.states) && refuse("wrt_matches_nothing", at, "u0: the model has no state")
            continue
        end
        prefix, pat = split(w, ':'; limit = 2)
        pool = prefix == "params" ? scalars : prefix == "fields" ? arrays : prefix == "forcing" ? fed : String[]
        if prefix == "params" && pat == "numeric"
            matched = [p for p in pool if m.flat.parameters[p].default isa Real]
        else
            !occursin('*', pat) && pat in bound && refuse(
                "wrt_bound_parameter", at,
                "$w names a parameter bound by bind_dt, a constant of the adjoint's tape (spec/adjoint.md §5.8)"
            )
            matched = [p for p in pool if glob_match(pat, p)]
        end
        isempty(setdiff(matched, bound)) && refuse("wrt_matches_nothing", at, "$w matches nothing (bound parameters are left out)")
    end
    return nothing
end

"""spec/plan.md §7.7: the model by the run config's `model` string as written and the run config by its file name, each with the SHA-256 of its bytes."""
function inputs_json(inp::PlanInputs)
    return Dict{String, Any}(
        "model" => Dict{String, Any}("path" => String(inp.config["model"]), "sha256" => bytes2hex(sha256(inp.model_bytes))),
        "run_config" => Dict{String, Any}("path" => basename(inp.config_path), "sha256" => bytes2hex(sha256(inp.config_bytes)))
    )
end
