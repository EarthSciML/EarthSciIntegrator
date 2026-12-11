# The run's pure outputs and the states each error-controlled integration
# leaves out of its error norm (spec/plan.md §7.1, spec/methods.md §7 and
# §18.3, D213).

_any_name(m::PlanModel, s) = is_name(m, s) || haskey(m.flat.state_variables, s)

"""The model names `x` holds anywhere, as strings (a reference's `name` excluded)."""
function _names_in!(out::Set{String}, m::PlanModel, x)
    for s in _read_strings!(Set{String}(), x)
        _any_name(m, s) && push!(out, s)
    end
    return out
end

"""
The model names a schedule node writes outside its children, `control`,
`domain` and `tolerance`, and in `tolerance.hold` and `tolerance.locate`:
what its limits, held, frozen and solved observeds, increments and switches
read.
"""
function _node_names!(out::Set{String}, m::PlanModel, n::SNode)
    for (k, v) in n.spec
        k in ("id", "sequence", "strang", "subcycle", "every", "control", "domain") && continue
        if k == "tolerance"
            for h in ("hold", "locate")
                haskey(v, h) && _names_in!(out, m, v[h])
            end
        else
            _names_in!(out, m, v)
        end
    end
    return out
end

"""
    pure_outputs(ctx, root) -> Set{String}

The run's pure outputs (D213): the largest set of states whose every reader
is a consumer that writes only pure outputs. A consumer is a term (writing
its dependent variable), a map operator (writing its targets), or a root,
which writes nothing: the algebraic equations, the algebraic operators'
frozen observeds, the model names of the schedule's nodes (outside their
children, `control`, `domain` and `tolerance` but `tolerance.hold` and
`tolerance.locate`) and of `step` and `adjoint`. Each reads the names it
references with those of the referenced observeds' definitions,
transitively. Found by peeling: a state no root reads and whose readers all
write only states already peeled is peeled, until none is.
"""
function pure_outputs(ctx, root::SNode)
    m = ctx.model
    consumers = Tuple{Set{String}, Set{String}}[]
    for t in ctx.terms
        push!(consumers, (Set{String}([t.variable]), Set{String}(observed_closure(m, t.refs))))
    end
    for (_, e) in ctx.maps
        mp = get(e, "map", nothing)
        mp isa AbstractDict || continue
        push!(consumers, (Set{String}(String.(keys(mp))), Set{String}(observed_closure(m, String.(values(mp))))))
    end
    roots = Set{String}()
    for (_, op) in ctx.ops
        for r in op.residuals
            union!(roots, r.reads)
        end
        union!(roots, op.frozen)
    end
    for n in allnodes(root)
        _node_names!(roots, m, n)
    end
    for k in ("step", "adjoint")
        haskey(ctx.config, k) && _names_in!(roots, m, ctx.config[k])
    end
    roots = Set{String}(observed_closure(m, collect(roots)))
    readers = Dict{String, Vector{Int}}()
    for (i, (_, reads)) in enumerate(consumers), r in reads
        push!(get!(readers, r, Int[]), i)
    end
    dead = Set{String}()
    while true
        changed = false
        for s in m.states
            (s in dead || s in roots) && continue
            peel = all(get(readers, s, Int[])) do i
                w = consumers[i][1]
                !isempty(w) && all(in(dead), w)
            end
            if peel
                push!(dead, s)
                changed = true
            end
        end
        changed || return dead
    end
    return
end

"""The states a leaf or coupled node advances: its operators' writes and its frozen operators'."""
function _leaf_states(ctx, n::SNode)
    out = Set{String}()
    for o in vcat(leaf_ops(n), first.(frozen_refs(n)))
        haskey(ctx.ops, o) && union!(out, ctx.ops[o].writes)
    end
    return out
end

"""The pure outputs among `states` in code-point order, none when they are all of them."""
function _left_out(states, outputs)
    out = sort!(collect(intersect(states, outputs)))
    return length(out) == length(states) ? String[] : out
end

_keeps_outputs(n::SNode, key) = get(get(n.spec, key, Dict{String, Any}()), "error_outputs", false) === true

"""
    mark_uncontrolled!(ctx, n, out, outputs)

Writes `uncontrolled` (D213) into the resolved node `out` of `n`: on each
leaf's and coupled node's `control`, the pure outputs among its states, and
on each subcycle's `tolerance`, those among the states the child's leaves
advance, unless the node opts out with `error_outputs` or the pure outputs
would be all of them.
"""
function mark_uncontrolled!(ctx, n::SNode, out::AbstractDict, outputs)
    _put(key, list) = !isempty(list) && haskey(out, key) && out[key] isa AbstractDict && (out[key]["uncontrolled"] = Any[list...])
    if is_leaflike(n)
        _keeps_outputs(n, "control") || _put("control", _left_out(_leaf_states(ctx, n), outputs))
    elseif n.kind == "sequence" || n.kind == "strang"
        for (c, cv) in zip(n.children, out[n.kind])
            mark_uncontrolled!(ctx, c, cv, outputs)
        end
    elseif n.kind == "subcycle" || n.kind == "every"
        mark_uncontrolled!(ctx, n.children[1], out[n.kind], outputs)
        if n.kind == "subcycle" && !_keeps_outputs(n, "tolerance")
            states = Set{String}()
            for l in allnodes(n.children[1])
                is_leaflike(l) && union!(states, _leaf_states(ctx, l))
            end
            _put("tolerance", _left_out(states, outputs))
        end
    end
    return out
end
