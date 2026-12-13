# Located regime switches of a step-doubling subcycle (spec/plan.md §6.10,
# spec/methods.md §18.6, D212): the observeds a subcycle's `tolerance.locate`
# names, checked to be regimes (piecewise constant in the state), and the
# switching functions of the comparisons their definitions make, found
# without expanding an operator reference.
#
# A comparison inside an operator reference's body is reached through a
# derived definition: `<definition>__switching_<k>`, with the definition's
# `params` and as body the difference of the comparison's operands (or a
# reference to the callee's derived definition, for a comparison in a
# definition the body references), applied with the reference's own
# `bindings`. Nothing is inlined: the switching function at the site is a
# reference, as the observed's own value is.

"""The comparisons that define switching surfaces (spec/methods.md §16.1)."""
const LOCATE_COMPARISONS = ("<", "<=", ">", ">=")

"""A subcycle's `tolerance.locate` list (D212), with each entry's pointer."""
function tolerance_locate(n::SNode)
    list = get(get(n.spec, "tolerance", Dict()), "locate", nothing)
    list isa AbstractVector || return Tuple{String, String}[]
    return Tuple{String, String}[
        (String(v), nptr(n, "tolerance", "locate", i - 1)) for (i, v) in enumerate(list) if v isa AbstractString
    ]
end

"""
    check_locate(ctx, root)

Rule 23's `tolerance.locate` checks (D212, D228), for the subcycles in tree
order, each list in written order: an entry `tolerance.hold` does not name
that an operator of a leaf of the child reads other than through `hold`
entries, then one that is not a regime (§6.10), is `subcycle_locate_invalid`
at `P/tolerance/locate/<i>`.
"""
function check_locate(ctx, root::SNode)
    m = ctx.model
    for n in allnodes(root)
        locate = tolerance_locate(n)
        isempty(locate) && continue
        hold = Set{String}(String(h) for h in get(get(n.spec, "tolerance", Dict()), "hold", Any[]) if h isa AbstractString)
        # The states no node of the subcycle writes are constant over its trials.
        written = Set{String}(n.kind == "subcycle" ? subcycle_writes(ctx, n) : String[])
        memo = Dict{String, Union{Nothing, String}}()
        # D228: a located regime no leaf reads but through held ones (a regime
        # a held regime's definition reads) need not be held.
        read = n.kind == "subcycle" ? _leaf_reads(ctx, n, hold) : Set{String}()
        for (o, at) in locate
            (o in hold || !(o in read)) || refuse(
                "subcycle_locate_invalid", at,
                "tolerance.locate names $o, which tolerance.hold does not name and a leaf of the subcycle reads; a located regime a leaf reads is held over each trial (spec/run-config.md §4.8, D212, D228)"
            )
            why = _regime_observed(m, memo, written, o)
            why === nothing || refuse(
                "subcycle_locate_invalid", at,
                "tolerance.locate names $o, which is not a regime: $why (spec/plan.md §6.10, D212)"
            )
        end
    end
    return nothing
end

"""
    _leaf_reads(ctx, n, hold) -> Set{String}

The observeds the operators of the leaves of subcycle `n`'s child read.
Follow definitions up to an entry of `hold` for the primary operators
(spec/plan.md §5.4.1). Follow every definition read by a frozen operator,
whose tendency is sampled at each step.
"""
function _leaf_reads(ctx, n::SNode, hold)
    m = ctx.model
    function append_refs!(stack, name)
        op = get(ctx.ops, name, nothing)
        (op === nothing || is_algebraic(op)) && return nothing
        append!(stack, String[r for t in op.terms for r in t.refs])
        return nothing
    end
    primary = String[]
    frozen = String[]
    for d in allnodes(n)
        d === n && continue
        is_leaflike(d) || continue
        for name in leaf_ops(d)
            append_refs!(primary, name)
        end
        for (name, _) in frozen_refs(d)
            append_refs!(frozen, name)
        end
    end
    seen = Set{String}()
    # Visit the frozen operators first, following every observed they read.
    for (stack, stops) in ((frozen, ()), (primary, hold))
        while !isempty(stack)
            x = pop!(stack)
            x in seen && continue
            push!(seen, x)
            x in stops && continue
            defs = get(m.observed_rhs, x, nothing)
            defs === nothing && continue
            for r in defs
                append!(stack, referenced_names(m, r))
            end
        end
    end
    return seen
end

"""The JSON form of every definition of observed `o` (any left-hand side form), in equation order."""
_observed_definitions_json(m::PlanModel, o) =
    Any[_ser(eq.rhs) for eq in m.flat.equations if defined_name(eq.lhs) == o]

"""Whether observed `o` is a regime: `nothing`, or why not (memoized; a cycle is not one)."""
function _regime_observed(m::PlanModel, memo, written, o::AbstractString)
    haskey(memo, o) && return memo[o]
    memo[o] = "$o is defined through itself"
    r = nothing
    for d in _observed_definitions_json(m, o)
        r = _regime_expr(m, memo, written, d, Dict{String, Bool}())
        r === nothing || break
    end
    memo[o] = r
    return r
end

"""Whether `e` is piecewise constant in the state: `nothing`, or why not; `env` binds index names and a definition's params."""
function _regime_expr(m::PlanModel, memo, written, e, env::Dict{String, Bool})
    e === nothing && return nothing
    (e isa Number || e isa Bool) && return nothing
    if e isa AbstractString
        if haskey(env, e)
            return env[e] ? nothing : "its value reads $e, which is not piecewise constant"
        end
        e == "t" && return "its value reads t"
        (is_state(m, e) || haskey(m.flat.state_variables, e)) && e in written && return "its value reads the state $e, which the subcycle writes"
        if is_observed(m, e)
            r = _regime_observed(m, memo, written, e)
            return r === nothing ? nothing : "its value reads $e, and $r"
        end
        return nothing
    end
    if e isa AbstractVector
        for x in e
            r = _regime_expr(m, memo, written, x, env)
            r === nothing || return r
        end
        return nothing
    end
    e isa AbstractDict || return nothing
    op = get(e, "op", "")
    op isa AbstractString || (op = "")
    args = get(e, "args", Any[])
    args isa AbstractVector || (args = Any[])
    each(xs, env) = (
        for x in xs
            r = _regime_expr(m, memo, written, x, env)
            r === nothing || return r
        end; nothing
    )
    if op == "ifelse"
        return each(args[2:end], env)
    elseif op in ("<", "<=", ">", ">=", "==", "!=", "and", "or", "not", "sign", "floor", "ceil")
        return nothing
    elseif op == "index"
        return isempty(args) ? nothing : _regime_expr(m, memo, written, args[1], env)
    elseif op == "faq"
        inner = copy(env)
        rg = get(e, "ranges", nothing)
        if rg isa AbstractDict
            for k in keys(rg)
                inner[String(k)] = true
            end
        end
        return haskey(e, "expr") ? _regime_expr(m, memo, written, e["expr"], inner) : nothing
    elseif op == "makearray"
        vs = get(e, "values", Any[])
        return vs isa AbstractVector ? each(vs, env) : nothing
    elseif op == APPLY_OPERATOR
        name = String(get(e, "name", ""))
        haskey(m.operators.registry, name) || return "it references $name, which has no definition"
        def = m.operators.registry[name]
        bindings = get(e, "bindings", nothing)
        inner = Dict{String, Bool}()
        for p in get(def, "params", Any[])
            p isa AbstractString || continue
            ok = bindings isa AbstractDict && haskey(bindings, p) ? _regime_expr(m, memo, written, bindings[p], env) === nothing : true
            inner[String(p)] = ok
        end
        haskey(def, "body") || return nothing
        r = _regime_expr(m, memo, written, def["body"], inner)
        return r === nothing ? nothing : "in the body of $name, $r"
    elseif op in ("+", "-", "*", "/", "^", "min", "max", "abs", "neg")
        return each(args, env)
    end
    return "its value applies $op, which is not piecewise constant"
end

"""The strings an expression reads, a reference's `name` excluded (`for_each_read_string`)."""
function _read_strings!(out::Set{String}, x)
    if x isa AbstractString
        push!(out, String(x))
    elseif x isa AbstractVector
        foreach(v -> _read_strings!(out, v), x)
    elseif x isa AbstractDict
        reference = get(x, "op", nothing) == APPLY_OPERATOR
        for (k, v) in x
            reference && k == "name" && continue
            _read_strings!(out, v)
        end
    end
    return out
end

"""The states and the observeds that read one, directly or through observeds (Rust `state_dependent`)."""
function _state_dependent(m::PlanModel)
    refs = Tuple{String, Set{String}}[]
    for (o, defs) in m.observed_rhs
        isempty(defs) && continue
        names = Set{String}(s for s in _read_strings!(Set{String}(), _ser(last(defs))) if is_name(m, s) || haskey(m.flat.state_variables, s))
        push!(refs, (o, names))
    end
    out = Set{String}(m.states)
    while true
        grew = [o for (o, r) in refs if !(o in out) && any(in(out), r)]
        isempty(grew) && return out
        union!(out, grew)
    end
    return
end

mutable struct _SwitchWalker
    m::PlanModel
    varying::Set{String}
    bodies::Dict{String, Vector{String}}
    functions::Vector{Tuple{String, Any, Any}}     # (located observed, declaration, rhs)
    definitions::OrderedDict{String, Any}
end

_difference(a, b) = Dict{String, Any}("op" => "-", "args" => Any[a, b])
_switch_ref(d, bindings) = Dict{String, Any}("op" => APPLY_OPERATOR, "args" => Any[], "name" => d, "bindings" => bindings)

"""The shape of name `s` (a state, observed or parameter), empty for a scalar or another string."""
function _switch_shape(w::_SwitchWalker, s)
    m = w.m
    is_state(m, s) && return get(m.shapes, s, String[])
    is_observed(m, s) && return observed_shape(m, s)
    if haskey(m.flat.parameters, s)
        sh = m.flat.parameters[s].shape
        return sh === nothing ? String[] : String.(sh)
    end
    return String[]
end

_varies(w::_SwitchWalker, e) = any(n -> n == "t" || n in w.varying, _read_strings!(Set{String}(), e))

"""
    switching(m, located) -> (functions, definitions)

The switching functions of the observeds `located`, in their order
(spec/plan.md §6.10), each `(observed, declaration, rhs)`, and the derived
operator definitions they reference.
"""
function switching(m::PlanModel, located)
    w = _SwitchWalker(m, _state_dependent(m), Dict{String, Vector{String}}(), Tuple{String, Any, Any}[], OrderedDict{String, Any}())
    for o in located
        found = Tuple{Any, Any}[]
        for eq in m.flat.equations
            eq.lhs isa VarExpr && eq.lhs.name == o || continue
            _switch_walk!(w, _ser(eq.rhs), nothing, found)
        end
        seen = Set{String}()
        for (decl, rhs) in found
            key = jcs(rhs)
            key in seen && continue
            push!(seen, key)
            push!(w.functions, (String(o), decl, rhs))
        end
    end
    return w.functions, w.definitions
end

function _switch_walk!(w::_SwitchWalker, e, ctx, found)
    e isa AbstractDict || return nothing
    op = get(e, "op", "")
    op isa AbstractString || (op = "")
    args = get(e, "args", Any[])
    args isa AbstractVector || (args = Any[])
    if op == "index"
        return nothing
    elseif op == "faq"
        # Only a top-level `faq` whose cells a function can have is entered.
        inner = ctx === nothing ? _faq_ctx(e, w.m) : nothing
        inner !== nothing && haskey(e, "expr") && _switch_walk!(w, e["expr"], inner, found)
        return nothing
    elseif op == "makearray"
        vs = get(e, "values", Any[])
        vs isa AbstractVector && foreach(x -> _switch_walk!(w, x, ctx, found), vs)
        return nothing
    elseif op == APPLY_OPERATOR
        name = String(get(e, "name", ""))
        bindings = get(e, "bindings", Dict{String, Any}())
        _varies(w, bindings) || return nothing
        for d in _switch_body!(w, name)
            f = _switch_lift(w, _switch_ref(d, bindings), ctx)
            f === nothing || push!(found, f)
        end
        return nothing
    elseif op in LOCATE_COMPARISONS && length(args) == 2
        g = _difference(args[1], args[2])
        if _varies(w, g)
            f = _switch_lift(w, g, ctx)
            f === nothing || push!(found, f)
        end
        foreach(x -> _switch_walk!(w, x, ctx, found), args)
        return nothing
    end
    foreach(x -> _switch_walk!(w, x, ctx, found), args)
    return nothing
end

"""The derived switching definitions of operator definition `name` (§6.10), memoized; they join `w.definitions`."""
function _switch_body!(w::_SwitchWalker, name::String)
    haskey(w.bodies, name) && return w.bodies[name]
    w.bodies[name] = String[]
    reg = w.m.operators.registry
    haskey(reg, name) || error("an operator reference names $name, which has no definition")
    def = reg[name]
    params = get(def, "params", Any[])
    bodies = Any[]
    haskey(def, "body") && _switch_body_walk!(w, def["body"], bodies)
    names = String[]
    seen = Set{String}()
    for b in bodies
        key = jcs(b)
        key in seen && continue
        push!(seen, key)
        d = "$(name)__switching_$(length(names) + 1)"
        while haskey(reg, d) || haskey(w.definitions, d)
            d *= "_"
        end
        w.definitions[d] = Dict{String, Any}(
            "params" => params, "body" => b, "defines" => d,
            "description" => "A switching function of $name (spec/plan.md §6.10): the difference of the operands of a comparison its body makes.",
        )
        push!(names, d)
    end
    w.bodies[name] = names
    return names
end

function _switch_body_walk!(w::_SwitchWalker, e, out)
    e isa AbstractDict || return nothing
    op = get(e, "op", "")
    op isa AbstractString || (op = "")
    args = get(e, "args", Any[])
    args isa AbstractVector || (args = Any[])
    # A comparison in a body's own `faq` or `makearray` has cells the
    # reference does not give: not monitored.
    op in ("index", "faq", "makearray") && return nothing
    if op == APPLY_OPERATOR
        bindings = get(e, "bindings", Dict{String, Any}())
        for d in _switch_body!(w, String(get(e, "name", "")))
            push!(out, _switch_ref(d, bindings))
        end
        return nothing
    elseif op in LOCATE_COMPARISONS && length(args) == 2
        g = _difference(args[1], args[2])
        # A body is closed: its free names are its params; a comparison of
        # numbers alone never switches.
        isempty(_read_strings!(Set{String}(), g)) || push!(out, g)
        foreach(x -> _switch_body_walk!(w, x, out), args)
        return nothing
    end
    foreach(x -> _switch_body_walk!(w, x, out), args)
    return nothing
end

"""The context of a top-level `faq`: `(order, ranges, sets)`, or `nothing` for any other `faq`."""
function _faq_ctx(e::AbstractDict, m::PlanModel)
    known = ("op", "args", "output_idx", "ranges", "expr", "reduce")
    all(k -> k in known, keys(e)) || return nothing
    ranges = get(e, "ranges", nothing)
    ranges isa AbstractDict || return nothing
    order = String[String(x) for x in get(e, "output_idx", Any[]) if x isa AbstractString]
    rest = sort!(String[String(k) for k in keys(ranges) if !(String(k) in order)])
    append!(order, rest)
    sets = String[]
    for k in order
        r = get(ranges, k, nothing)
        (r isa AbstractDict && length(r) == 1 && get(r, "from", nothing) isa AbstractString && haskey(m.sizes, r["from"])) ||
            return nothing
        push!(sets, String(r["from"]))
    end
    return (order, OrderedDict{String, Any}(k => ranges[k] for k in order), sets)
end

_has_op(e, ops) = e isa AbstractDict ? (get(e, "op", nothing) in ops || any(v -> _has_op(v, ops), values(e))) :
    e isa AbstractVector ? any(v -> _has_op(v, ops), e) : false

function _indexed(e, arrays::Set{String}, idx::Vector{String})
    e isa AbstractString && e in arrays && return Dict{String, Any}("op" => "index", "args" => Any[e, idx...])
    e isa AbstractVector && return Any[_indexed(x, arrays, idx) for x in e]
    if e isa AbstractDict
        reference = get(e, "op", nothing) == APPLY_OPERATOR
        return Dict{String, Any}(String(k) => (reference && k == "name" ? v : _indexed(v, arrays, idx)) for (k, v) in e)
    end
    return e
end

"""The switching function of the per-cell difference `g` in context `ctx`, as `(declaration, rhs)`; `nothing` when not monitored."""
function _switch_lift(w::_SwitchWalker, g, ctx)
    if ctx !== nothing
        order, ranges, sets = ctx
        return (
            Dict{String, Any}("type" => "unknown", "default" => 0.0, "shape" => Any[sets...]),
            Dict{String, Any}("op" => "faq", "args" => Any[], "output_idx" => Any[order...], "ranges" => ranges, "expr" => g),
        )
    end
    names = sort!(collect(_read_strings!(Set{String}(), g)))
    shape = nothing
    for n in names
        s = _switch_shape(w, n)
        isempty(s) && continue
        if shape === nothing
            shape = s
        elseif shape != s
            return nothing
        end
    end
    shape === nothing && return (Dict{String, Any}("type" => "unknown", "default" => 0.0), g)
    _has_op(g, ("index", "faq", "makearray")) && return nothing
    idx = ["_s$k" for k in 1:length(shape)]
    arrays = Set{String}(n for n in names if !isempty(_switch_shape(w, n)))
    ranges = OrderedDict{String, Any}(i => Dict{String, Any}("from" => s) for (i, s) in zip(idx, shape))
    return (
        Dict{String, Any}("type" => "unknown", "default" => 0.0, "shape" => Any[shape...]),
        Dict{String, Any}("op" => "faq", "args" => Any[], "output_idx" => Any[idx...], "ranges" => ranges, "expr" => _indexed(g, arrays, idx)),
    )
end

"""The plan's switching functions of the subcycle spec `spec` (§7.1): the located observed of each, in document order."""
function switching_of(m::PlanModel, spec::AbstractDict)
    located = String[String(x) for x in get(get(spec, "tolerance", Dict()), "locate", Any[])]
    isempty(located) && return String[]
    return String[f[1] for f in first(switching(m, located))]
end

"""The model with operator registry `registry` in place of its own (the switching document's derived definitions)."""
function with_operators(m::PlanModel, registry::AbstractDict)
    return PlanModel(
        m.file, m.flat, m.contributions, m.states, m.state_set, m.canonical, m.params, m.observeds, m.shapes,
        m.sizes, m.lifted, m.state_eqs, m.observed_defs, m.observed_rhs, m.reaction_systems, m.forcing, m.used_forcing,
        OperatorRefs(registry), m.residuals, m.solved, m.held, m.undeclared_axes
    )
end

"""
    switching_document(m, id, located) -> DerivedDocument

§6.10 (D212): subcycle `id`'s switching document, `FrozenEval.frozen_k` its
located regimes and then their switching functions.
"""
function switching_document(m::PlanModel, id::AbstractString, located::Vector{String})
    fs, defs = switching(m, located)
    extra = Any[(frozen_declaration(m, o), frozen_rhs(m, o)) for o in located]
    append!(extra, Any[(f[2], f[3]) for f in fs])
    extra = Any[(frozen_state(k), d, r) for (k, (d, r)) in enumerate(extra)]
    refs = Set{String}(located)
    for f in fs
        for s in _read_strings!(Set{String}(), f[3])
            (is_name(m, s) || haskey(m.flat.state_variables, s)) && push!(refs, s)
        end
    end
    sm = m
    if !isempty(defs)
        reg = OrderedDict{String, Any}(m.operators.registry)
        merge!(reg, defs)
        sm = with_operators(m, reg)
    end
    return DerivedDocument(_rhs_document(sm, id, Term[], false; extra, extra_refs = sort!(collect(refs))))
end
