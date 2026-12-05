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
    has_freeze = any(n -> is_leaflike(n) && !isempty(get(n.spec, "freeze", Any[])), allnodes(root))
    isempty(pairs) && !has_freeze && return Dict{String, Vector{String}}()
    owners(o) = Set{String}(n for (n, c) in pairs if covers(c, component_of(o)))
    found = Dict{String, Tuple{Set{String}, String}}()
    order = String[]
    for n in allnodes(root)
        is_leaflike(n) || continue
        advanced = Set{String}(String.(leaf_ops(n)))
        ptr = n.auto ? "/schedule" : n.ptr
        # D189: the node's `freeze` entries are observeds, each read by some
        # operator the node advances; each is held, whoever owns it.
        freeze = String.(get(n.spec, "freeze", Any[]))
        for (i, o) in enumerate(freeze)
            is_observed(m, o) || refuse(
                "freeze_invalid", nptr(n, "freeze", i - 1),
                "freeze names $o, which is not an observed of the model; a leaf's freeze names observeds (spec/run-config.md §4.2, D189)"
            )
        end
        frozen = Set{String}(freeze)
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
            if haskey(found, name)
                prev, at = found[name]
                prev == h || refuse(
                    "unsupported_held_inputs", ptr,
                    "operator $name is advanced here and at $at with different held observeds ($(_held_list(h)) here, $(_held_list(prev)) there); an operator holds one set (spec/plan.md §5.4.1)"
                )
            else
                found[name] = (h, ptr)
                push!(order, name)
            end
        end
        for (i, o) in enumerate(freeze)
            o in used || refuse(
                "freeze_invalid", nptr(n, "freeze", i - 1),
                "freeze names $o, which no operator of the node reads (spec/run-config.md §4.2, D189)"
            )
        end
    end
    # A held observed must not start a state: every document builds the
    # same initial state from its `ic` equations (§6.1.2).
    ic_names = String[]
    for (_, e) in m.flat.field_ics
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
