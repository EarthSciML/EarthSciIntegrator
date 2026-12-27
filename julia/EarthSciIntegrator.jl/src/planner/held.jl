# Held inputs (spec/plan.md §5.4.1, D165): the observeds an operator reads
# that belong to an operator its node does not advance. They are held at
# their value at the start of the node's step and are constants of the
# operator's Jacobian.

"""
    held_inputs(ctx, root) -> Dict{String, Vector{String}}

Every term operator's held observeds (§5.4.1), for the operators that have
some, each list in code-point order. An observed's owners are the term
operators whose `components` selector covers its component (§5.1.2). For
each `leaf` or `coupled` node in tree order and each term operator it
advances: following the names the operator's terms read through every
definition of each observed, an observed owned by some operator and by none
the node advances is held and not followed further. An operator advanced by
two nodes whose held sets differ, and a held observed an `ic` equation reads
(directly or through observeds), are `unsupported_held_inputs` (rule 16).
"""
function held_inputs(ctx, root::SNode)
    m = ctx.model
    pairs = Tuple{String, String}[]
    for (name, op) in ctx.ops
        (is_algebraic(op) || op.pointer == "") && continue
        sel = get(get(get(ctx.config, "operators", Dict()), name, Dict()), "select", Dict())
        haskey(sel, "components") || continue
        for c in _as_list(sel["components"])
            push!(pairs, (String(name), String(c)))
        end
    end
    owners(o) = Set{String}(n for (n, c) in pairs if covers(c, component_of(o)))
    found = Dict{String, Tuple{Set{String}, String}}()
    order = String[]
    # D209: a subcycle's `tolerance.hold` entries are observeds, each held by
    # the leaves of its child, as a `freeze` entry, and read by some operator
    # one of them advances.
    trial = IdDict{Any, Set{String}}()
    trial_subs = IdDict{Any, Vector{Tuple{SNode, Vector{String}}}}()
    holds = Tuple{SNode, Vector{String}}[]
    for n in allnodes(root)
        n.kind == "subcycle" || continue
        hold = String.(get(get(n.spec, "tolerance", Dict()), "hold", Any[]))
        isempty(hold) && continue
        push!(holds, (n, hold))
        for (i, o) in enumerate(hold)
            is_observed(m, o) || refuse(
                "subcycle_hold_invalid", nptr(n, "tolerance", "hold", i - 1),
                "tolerance.hold names $o, which is not an observed of the model; a subcycle's tolerance.hold names observeds (spec/run-config.md §4.8, D209)"
            )
        end
        for d in allnodes(n)
            is_leaflike(d) || continue
            union!(get!(() -> Set{String}(), trial, d), hold)
            push!(get!(() -> Tuple{SNode, Vector{String}}[], trial_subs, d), (n, hold))
        end
    end
    # Per subcycle, the entries a leaf of its own child reads.
    trial_used = IdDict{Any, Set{String}}()
    function record(name, h, ptr)
        return if haskey(found, name)
            prev, at = found[name]
            prev == h || refuse(
                "unsupported_held_inputs", ptr,
                "operator $name is advanced here and at $at with different held observeds ($(_held_list(h)) here, $(_held_list(prev)) there)"
            )
        else
            found[name] = (h, ptr)
            push!(order, name)
        end
    end
    for n in allnodes(root)
        if is_split(n)
            for (name, h) in split_held_inputs!(ctx, n)
                record(name, h, nptr(n))
            end
            continue
        end
        is_leaflike(n) || continue
        freeze = String.(get(n.spec, "freeze", Any[]))
        held_trial = get(trial, n, Set{String}())
        isempty(pairs) && isempty(freeze) && isempty(held_trial) && continue
        advanced = Set{String}(String.(leaf_ops(n)))
        ptr = n.auto ? "/schedule" : n.ptr
        # D189: the node's `freeze` entries are observeds, each read by some
        # operator the node advances; each is held, whoever owns it.
        for (i, o) in enumerate(freeze)
            is_observed(m, o) || refuse(
                "freeze_invalid", nptr(n, "freeze", i - 1),
                "freeze names $o, which is not an observed of the model; a leaf's freeze names observeds (spec/run-config.md §4.2, D189)"
            )
        end
        frozen = union(Set{String}(freeze), held_trial)
        used = Set{String}()
        for name in leaf_ops(n)
            op = get(ctx.ops, name, nothing)
            (op === nothing || is_algebraic(op)) && continue
            h = Set{String}()
            seen = Set{String}()
            stack = String[r for t in op.terms for r in t.refs]
            while !isempty(stack)
                x = pop!(stack)
                x in seen && continue
                push!(seen, x)
                defs = get(m.observed_rhs, x, nothing)
                defs === nothing && continue
                if x in frozen
                    push!(h, x)
                    push!(used, x)
                    for (sub, hold) in get(trial_subs, n, ())
                        x in hold && push!(get!(() -> Set{String}(), trial_used, sub), x)
                    end
                    continue
                end
                own = owners(x)
                if !isempty(own) && all(o -> !(o in advanced), own)
                    push!(h, x)
                    continue
                end
                for r in defs
                    append!(stack, referenced_names(m, r))
                end
            end
            record(name, h, ptr)
        end
        for (i, o) in enumerate(freeze)
            o in used || refuse(
                "freeze_invalid", nptr(n, "freeze", i - 1),
                "freeze names $o, which no operator of the node reads (spec/run-config.md §4.2, D189)"
            )
        end
    end
    # Each entry is read by a leaf of its own subcycle's child, not only by
    # one of another subcycle.
    for (n, hold) in holds, (i, o) in enumerate(hold)
        o in get(trial_used, n, Set{String}()) || refuse(
            "subcycle_hold_invalid", nptr(n, "tolerance", "hold", i - 1),
            "tolerance.hold names $o, which no operator of the subcycle's leaves reads (spec/run-config.md §4.8, D209)"
        )
    end
    # A held observed must not start a state: every document builds the
    # same initial state from its `ic` equations (§6.1.2).
    ic_names = String[]
    for e in start_expressions(m.flat)
        append!(ic_names, referenced_names(m, e))
    end
    reach = Set{String}(ic_names)
    stack = copy(ic_names)
    while !isempty(stack)
        x = pop!(stack)
        for r in get(m.observed_rhs, x, ASTExpr[]), y in referenced_names(m, r)
            y in reach || (push!(reach, y); push!(stack, y))
        end
    end
    for name in sort(order)
        h, at = found[name]
        o = findfirst(x -> x in reach, sort!(collect(h)))
        o === nothing || refuse(
            "unsupported_held_inputs", at,
            "operator $name holds observed $(sort!(collect(h))[o]), which an ic equation reads; a held observed that starts a state is not specified (spec/plan.md §5.4.1)"
        )
    end
    return Dict{String, Vector{String}}(n => sort!(collect(h)) for (n, (h, _)) in found if !isempty(h))
end

_held_list(h) = isempty(h) ? "none" : join(sort!(collect(h)), ", ")


"""Follow observed definitions until a named sample is reached."""
function reachable_samples(m, refs, named)
    found, seen = Set{String}(), Set{String}()
    stack = collect(String, refs)
    while !isempty(stack)
        name = pop!(stack)
        name in seen && continue
        push!(seen, name)
        if name in named
            push!(found, name)
        else
            for e in get(m.observed_rhs, name, ASTExpr[])
                append!(stack, referenced_names(m, e))
            end
        end
    end
    return found
end

function split_held_inputs!(ctx, n)
    m = ctx.model
    named = Dict(k => Set{String}() for k in SPLIT_SAMPLE_KEYS)
    all_named = Set{String}()
    invalid(at, msg) = refuse("split_explicit_invalid", at, msg)
    for key in SPLIT_SAMPLE_KEYS, (o, at) in split_refs(n, key)
        is_observed(m, o) || invalid(at, "$key names $o, which is not an observed")
        o in all_named && invalid(at, "more than one split sampling policy names $o")
        push!(named[key], o)
        push!(all_named, o)
    end
    # D197: hold_first marks hold entries read in the first stage only.
    for (o, at) in split_refs(n, "hold_first")
        o in named["hold"] || invalid(at, "hold_first names $o, which hold does not name; hold_first marks hold entries read in the first stage only")
    end
    fast = union(named["hold"], named["lag"], named["carry"])
    definitions(os) = (r for o in os for e in get(m.observed_rhs, o, ASTExpr[]) for r in referenced_names(m, e))
    for (o, at) in split_refs(n, "average")
        isempty(reachable_samples(m, definitions([o]), fast)) ||
            invalid(at, "average names $o, whose definition reads a hold, lag or carry input")
    end
    scalar = union(named["average"], named["step_start"])
    used = Set{String}()
    held = Dict{String, Set{String}}()
    roles = [(part, name) for part in SPLIT_OPERATOR_PARTS for (name, _) in split_refs(n, part)]
    append!(roles, (("fast", name) for (name, _) in split_after_refs(n)))
    for (part, name) in roles
        haskey(ctx.ops, name) && !is_algebraic(ctx.ops[name]) || continue
        haskey(held, name) && continue
        op = ctx.ops[name]
        refs = (r for term in op.terms for r in term.refs)
        selected = part == "fast" ? fast : part in ("scalar", "scalar_last") ? scalar : Set{String}()
        h = reachable_samples(m, refs, selected)
        if part == "fast"
            earlier = intersect(h, union(named["lag"], named["carry"]))
            union!(h, reachable_samples(m, definitions(earlier), named["hold"]))
        end
        held[name] = h
        union!(used, h)
        for (key, field) in zip(SPLIT_SAMPLE_KEYS[2:end], SPLIT_SAMPLE_FIELDS[2:end])
            samples = sort!(collect(intersect(h, named[key])))
            isempty(samples) || (get!(ctx.split_samples, name, Dict{String, Vector{String}}())[field] = samples)
        end
    end
    for key in SPLIT_SAMPLE_KEYS, (o, at) in split_refs(n, key)
        o in used || invalid(at, "$key names $o, which no applicable operator reads")
    end
    return held
end
