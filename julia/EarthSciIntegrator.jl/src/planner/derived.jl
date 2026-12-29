# The derived documents (spec/plan.md §6, D68, D69): the right-hand-side
# document of a set of terms and the Jacobian document of an operator
# (EarthSciASTDiff's evaluation document), as JSON objects; their bytes are
# EarthSciASTDiff's `stable_json` (§2.2).

_ser(e::ASTExpr) = EarthSciAST.serialize_expression(e)

"""The zero right-hand side of a state (§6.1.2): `0.0` for a scalar, a `makearray` of `0.0` over the state's extents for an array."""
function zero_rhs(m::PlanModel, x::AbstractString)
    haskey(m.shapes, x) || return 0.0
    return Dict{String, Any}(
        "op" => "makearray", "args" => Any[],
        "regions" => Any[Any[Any[1, m.sizes[X]] for X in m.shapes[x]]], "values" => Any[0.0]
    )
end

"""The sum `t₁ + t₂ + …` of serialized terms as one n-ary `+` in term order, or the one term itself (§6.1.2, D164)."""
fold_sum(xs::AbstractVector) = length(xs) == 1 ? xs[1] : Dict{String, Any}("op" => "+", "args" => Any[xs...])

"""
The variable a non-differential equation's left-hand side defines, or
`nothing`: a bare name `y`, `index(y, …)`, or either inside a `faq` (an
arrayed observed).
"""
function defined_name(lhs)
    lhs isa OpExpr && lhs.op == "faq" && lhs.expr_body !== nothing && (lhs = lhs.expr_body)
    lhs isa VarExpr && return lhs.name
    (lhs isa OpExpr && lhs.op == "index" && !isempty(lhs.args) && lhs.args[1] isa VarExpr) || return nothing
    return lhs.args[1].name
end

"""
The observed a flattened equation defines, or `nothing`: [`defined_name`](@ref)
of its left-hand side when that is an observed of `flat`.
"""
defined_observed(m::PlanModel, eq::Equation) = defined_observed(m.flat, eq)
function defined_observed(flat::EarthSciAST.FlattenedSystem, eq::Equation)
    n = defined_name(eq.lhs)
    return (n !== nothing && haskey(flat.observed_variables, n)) ? n : nothing
end

"""Every right-hand side defining each observed of the flattened model, in equation order (`PlanModel.observed_rhs`)."""
function observed_definitions(flat::EarthSciAST.FlattenedSystem)
    defs = Dict{String, Vector{ASTExpr}}()
    for eq in flat.equations
        o = defined_observed(flat, eq)
        o === nothing || push!(get!(defs, o, ASTExpr[]), eq.rhs)
    end
    return defs
end

"""
    live_observeds(m, names) -> Set{String}

The observeds among `names`, with every observed the definitions of those
reference, transitively (§6.1.1 "live", §6.2 item 2).
"""
function live_observeds(m::PlanModel, names)
    defs = m.observed_rhs
    live = Set{String}()
    stack = String[n for n in names if is_observed(m, n) && !(n in m.held)]
    while !isempty(stack)
        o = pop!(stack)
        o in live && continue
        push!(live, o)
        for r in get(defs, o, ASTExpr[]), n in EarthSciAST.free_variables(r)
            is_observed(m, n) && !(n in live) && !(n in m.held) && push!(stack, n)
        end
    end
    return live
end

"""The object of a declared variable (§6.1.1): `type`, plus `shape` and `default` when present."""
function variable_object(m::PlanModel, name::AbstractString, v)
    d = Dict{String, Any}("type" => is_param(m, name) ? "parameter" : "unknown")
    haskey(m.shapes, name) && (d["shape"] = Any[m.shapes[name]...])
    v.default === nothing || (d["default"] = nested_default(v.default))
    return d
end

"""
An array `default` as nested lists, outermost index first (§6.1.1): a
`Matrix` `A` is written `[[A[1,1], A[1,2], …], [A[2,1], …], …]`, as the source
document nests it. EarthSciAST holds a multi-dimensional inline default as a
Julia array, which serializes as one flat list; a scalar or a vector is
written as it is.
"""
nested_default(x) = x
nested_default(x::AbstractArray) = ndims(x) <= 1 ? x : Any[nested_default(selectdim(x, 1, i)) for i in axes(x, 1)]

"""The model of component path `path` in the tree `models`, created (with its parents) when missing."""
function component_model!(models::AbstractDict, path::AbstractString)
    segs = split(path, '.')
    node = get!(
        models, String(segs[1]),
        Dict{String, Any}("variables" => Dict{String, Any}(), "equations" => Any[])
    )
    for s in segs[2:end]
        subs = get!(node, "subsystems", Dict{String, Any}())
        node = get!(subs, String(s), Dict{String, Any}("variables" => Dict{String, Any}(), "equations" => Any[]))
    end
    return node
end

"""
    rhs_document(m, name, terms) -> Dict

§6.1: the right-hand-side document named `name` of the terms `terms` (in
term order): every index set, the domain, and the component tree declaring
every state and parameter and the live observeds, with each state's
equation the fold of its terms (zero when it has none), the live observeds'
definitions, and every `ic` equation; each top-level component whose
equations hold an operator reference carries the definitions it reaches
(§6.1.5, [`attach_operators!`](@ref)).
"""
function rhs_document(m::PlanModel, name::AbstractString, terms::AbstractVector)
    return _rhs_document(m, name, terms, false)
end

"""
The component of the probe document's new states (§5.2.2): the name
§6.1.4 reserves for the Jacobian document, so no name of the model can
clash with them.
"""
const PROBE_COMPONENT = "JacobianEval"

"""The model of the frozen documents' frozen states (spec/plan.md §6.5), reserved as `JacobianEval` is (§6.1.4)."""
const FROZEN_COMPONENT = "FrozenEval"

"""The probe document's new state for the `k`-th term (§5.2.2)."""
probe_state(k::Integer) = "$PROBE_COMPONENT.term_$k"

"""
    probe_document(m, terms) -> Dict

§5.2.2's probe document: §6.1's document of the terms `terms` in which every
state of the model has the zero right-hand side (§6.1.2), and the `k`-th term
is instead the whole right-hand side of a new state [`probe_state`](@ref)`(k)`
of the shape of its equation's state (the same index-set names), written as
that state's equation would hold it alone (a lifted term inside the same
`faq`). Its bands with row `probe_state(k)` are the `k`-th term's bands,
row renamed. The terms keep their operator references, and the definitions
they reach are carried as in every derived document (§6.1.5).
"""
probe_document(m::PlanModel, terms::AbstractVector) = _rhs_document(m, "probe", terms, true)

function _rhs_document(
        m::PlanModel, name::AbstractString, terms::AbstractVector, probe::Bool;
        zrhs::AbstractDict = Dict{String, Any}(), extra::AbstractVector = Any[], extra_refs::AbstractVector = String[],
        starts::AbstractVector = Any[]
    )
    flat = m.flat
    # §6.1.1: the observeds the terms reference and those every `ic` equation
    # (all are written) references, with their definitions'.
    refs_all = vcat(reduce(vcat, (t.refs for t in terms); init = String[]), extra_refs)
    roots = copy(refs_all)
    for (_, e) in flat.field_ics
        append!(roots, String[n for n in EarthSciAST.free_variables(e)])
    end
    live = live_observeds(m, roots)
    models = Dict{String, Any}()
    # §6.3: the data-fed parameters this document's terms read, directly or
    # through live observeds, are its forcing slots.
    fed = forcing_among(m, observed_closure(m, refs_all))
    for dict in (flat.state_variables, flat.parameters, flat.observed_variables), (vname, v) in dict
        (is_state(m, vname) || is_param(m, vname) || vname in live) || continue
        is_forcing(m, vname) && !(vname in m.used_forcing) && continue        # unused: not declared
        obj = variable_object(m, vname, v)
        vname in fed && (obj["update"] = forcing_update(m, vname))
        component_model!(models, component_of(vname))["variables"][last_segment(vname)] = obj
    end
    by_eq = Dict{Int, Vector{Term}}()
    for t in terms
        push!(get!(by_eq, t.equation, Term[]), t)
    end
    eqinfo = Dict(ei => (var, lifted) for (ei, var, lifted) in m.state_eqs)
    held_done = Set{String}()
    for (ei, eq) in enumerate(flat.equations)
        if haskey(eqinfo, ei)
            var, lifted = eqinfo[ei]
            ts = probe ? Term[] : get(by_eq, ei, Term[])
            push!(component_model!(models, component_of(var))["equations"], state_equation(m, ei, var, lifted, ts))
        else
            o = defined_observed(m, eq)
            o === nothing && continue
            if o in m.held
                # §5.4.1 (D165): a held observed is a state with the zero
                # right-hand side, in place of its definition.
                o in held_done && continue
                push!(held_done, o)
                comp = component_model!(models, component_of(o))
                comp["variables"][last_segment(o)] = frozen_declaration(m, o)
                lhs = Dict{String, Any}("op" => "D", "args" => Any[o], "wrt" => "t")
                push!(comp["equations"], Dict{String, Any}("lhs" => lhs, "rhs" => frozen_zero(m, o)))
                continue
            end
            o in live || continue
            push!(
                component_model!(models, component_of(o))["equations"],
                Dict{String, Any}("lhs" => _ser(eq.lhs), "rhs" => _ser(eq.rhs))
            )
        end
    end
    if probe
        v = component_model!(models, PROBE_COMPONENT)
        for (k, t) in enumerate(terms)
            x = probe_state(k)
            # The term's state's declaration (its shape and `default`) and its
            # `ic` equation, if any, so the new state is initialized as it is.
            v["variables"][last_segment(x)] = variable_object(m, t.variable, flat.state_variables[t.variable])
            eq = state_equation(m, t.equation, t.variable, t.lifted, [t])
            eq["lhs"]["args"] = Any[x]
            push!(v["equations"], eq)
            for (y, e) in flat.field_ics
                y == t.variable || continue
                push!(v["equations"], Dict{String, Any}("lhs" => Dict{String, Any}("op" => "ic", "args" => Any[x]), "rhs" => _ser(e)))
            end
        end
    end
    # §6.1.2: each solved unknown's state equation, after the flattened
    # model's equations and before the `ic` equations, in code-point order:
    # its residual in its solving operator's residual document (§6.4), zero
    # elsewhere.
    for z in m.solved
        lhs = Dict{String, Any}("op" => "D", "args" => Any[z], "wrt" => "t")
        push!(component_model!(models, component_of(z))["equations"], Dict{String, Any}("lhs" => lhs, "rhs" => get(zrhs, z, zero_rhs(m, z))))
    end
    # §5.9.4: the residual probe's states.
    if !isempty(extra)
        for (x, decl, rhs) in extra
            v = component_model!(models, component_of(x))
            v["variables"][last_segment(x)] = decl
            push!(v["equations"], Dict{String, Any}("lhs" => Dict{String, Any}("op" => "D", "args" => Any[x], "wrt" => "t"), "rhs" => rhs))
        end
    end
    for (x, e) in flat.field_ics
        push!(
            component_model!(models, component_of(x))["equations"],
            Dict{String, Any}("lhs" => Dict{String, Any}("op" => "ic", "args" => Any[x]), "rhs" => _ser(e))
        )
    end
    # §6.16: the initialization system, of the initial-state document only.
    for eq in starts
        lhs, rhs = _ser(eq.lhs), _ser(eq.rhs)
        targets = sort!(collect(_started!(_started!(Set{String}(), lhs), rhs)))
        push!(component_model!(models, component_of(first(targets)))["equations"], Dict{String, Any}("lhs" => lhs, "rhs" => rhs))
    end
    # §6.1.5: the operator definitions the references reach.
    attach_operators!(models, m.operators)
    isets = Dict{String, Any}(k => Dict{String, Any}("kind" => "interval", "size" => n) for (k, n) in m.sizes)
    doc = Dict{String, Any}(
        "esm" => "2.6.0", "metadata" => Dict{String, Any}("name" => String(name)),
        "index_sets" => isets, "models" => models
    )
    dom = derived_domain(flat.domain)
    dom === nothing || (doc["domain"] = dom)
    ds = forcing_stubs(m, fed)
    ds === nothing || (doc["data_sources"] = ds)
    return doc
end

"""The variables whose starting value `ic(x)` the serialized expression `e` names, added to `out`."""
function _started!(out::Set{String}, e)
    if e isa AbstractDict
        get(e, "op", nothing) == "ic" && union!(out, String[String(a) for a in e["args"] if a isa AbstractString])
        foreach(v -> _started!(out, v), values(e))
    elseif e isa AbstractVector
        foreach(v -> _started!(out, v), e)
    end
    return out
end

"""
    initial_state_document(m) -> Dict or nothing

§6.16: the initial-state document, which a run's initial state is built from
when a derived document's own would not be the model's: an `ic` equation reads
a data-fed parameter, which a document of an operator that does not read it
declares as an ordinary one (§6.3), or the model has an initialization system,
which no operator's document carries. `nothing` otherwise.

It is the right-hand-side document of no terms, as the state document is
(§6.11), with the data-fed parameters the `ic` equations read declared with
their `data` rule, and with the equations of the initialization system after
the `ic` equations.
"""
function initial_state_document(m::PlanModel)
    starts = m.flat.initialization_equations
    fed = String[n for n in ic_read_names(m.flat) if haskey(m.forcing, n)]
    isempty(fed) && isempty(starts) && return nothing
    refs = String[]
    for e in start_expressions(m.flat)
        append!(refs, EarthSciAST.free_variables(e))
    end
    return _rhs_document(m, "initial-state", Term[], false; extra_refs = refs, starts)
end

"""
The `update` a data-fed parameter in a document's forcing is declared with
(§6.3): its `data` rule naming its source and file variable, nothing else
of the original.
"""
forcing_update(m::PlanModel, n::AbstractString) = Dict{String, Any}(
    "kind" => "data", "source" => m.forcing[n].source,
    "from" => Dict{String, Any}("file_variable" => m.forcing[n].file_variable)
)

"""The placeholder location of every forcing stub (§6.3): substitution-led, so EarthSciAST keeps it as written and it names no file."""
const FORCING_STUB_URL = "{esm_integrator_forcing}"

"""
§6.3's `data_sources`: one stub per source the data-fed parameters `fed`
name, `{"kind": <the source's kind>, "source": {"url_template":
"{esm_integrator_forcing}"}}`; `nothing` when `fed` is empty.
"""
function forcing_stubs(m::PlanModel, fed)
    isempty(fed) && return nothing
    return Dict{String, Any}(
        m.forcing[n].source => Dict{String, Any}(
            "kind" => m.forcing[n].source_kind,
            "source" => Dict{String, Any}("url_template" => FORCING_STUB_URL)
        ) for n in fed
    )
end

"""The equation `D(var) = …` of state `var`, flattened equation `ei`, holding the terms `ts` (§6.1.2): their n-ary sum, inside the lift's `faq` when `lifted`, or the zero right-hand side when there are none."""
function state_equation(m::PlanModel, ei::Int, var::AbstractString, lifted::Bool, ts::AbstractVector)
    exprs = ASTExpr[t.expr for t in ts]
    rhs = if isempty(ts)
        zero_rhs(m, var)
    elseif lifted
        O, G = lifted_ranges(m, ei, var)
        Dict{String, Any}(
            "op" => "faq", "args" => Any[], "output_idx" => Any[O...], "ranges" => G,
            "expr" => fold_sum(Any[_ser(e) for e in exprs])
        )
    else
        fold_sum(Any[_ser(e) for e in exprs])
    end
    lhs = Dict{String, Any}("op" => "D", "args" => Any[var], "wrt" => "t")
    return Dict{String, Any}("lhs" => lhs, "rhs" => rhs)
end

last_segment(name::AbstractString) = (i = findlast('.', name); i === nothing ? String(name) : name[nextind(name, i):end])

"""
The `domain` of a derived document, or `nothing`: of the flattened model's
`domain` as EarthSciAST serializes it, `temporal` with only its `start`,
`end` and `reference_time`, then `element_type` and `array_type`, each when
given, and no `independent_variable`; `nothing` when none of these is given.
EarthSciASTDiff builds the Jacobian document's `domain` so (`_domain!`), so
an operator's two documents carry the same one.
"""
function derived_domain(domain)
    domain === nothing && return nothing
    src = EarthSciAST.serialize_domain(domain)
    out = Dict{String, Any}()
    tmp = get(src, "temporal", nothing)
    if tmp isa AbstractDict
        t = Dict{String, Any}(k => tmp[k] for k in ("start", "end", "reference_time") if get(tmp, k, nothing) !== nothing)
        isempty(t) || (out["temporal"] = t)
    end
    for k in ("element_type", "array_type")
        get(src, k, nothing) === nothing || (out[k] = src[k])
    end
    return isempty(out) ? nothing : out
end

"""
    jacobian_document(rhs, entries) -> Dict

§6.2: the Jacobian document of an operator whose right-hand-side document,
loaded and flattened, is `rhs` and whose bands are `entries` (pass 4's,
§5.4): EarthSciASTDiff's evaluation document of `rhs` for those bands, with
band fields `J_k` in the model `JacobianEval`, without its `ic` equations.

The bands are passed to `evaluation_document`, which uses them as given
rather than computing them again (EarthSciASTDiff#64), as the Rust planner
does; band `k` must be field `J_k`.
Every state without a `default` gets the `default` `1.0` (§6.2 item 4; see
[`default_states!`](@ref)). Every `const` value is written in the canonical
number form by [`document_bytes`](@ref) (§2.2).
"""
function jacobian_document(rhs::EarthSciAST.FlattenedSystem, entries::AbstractVector; data_sources = nothing)
    doc, fields = EarthSciASTDiff.evaluation_document(
        diff_flat(rhs), collect(EarthSciASTDiff.JacEntry, entries); data_sources
    )
    fields == ["J_$k" for k in eachindex(entries)] || error(
        "EarthSciASTDiff's evaluation document has band fields $fields, " *
            "but the operator has $(length(entries)) bands (spec/plan.md §6.2)"
    )
    drop_ic!(doc["models"])
    default_states!(doc["models"])
    return doc
end

"""
Give every state of `models` without a `default` the `default` `1.0`
(spec/plan.md §6.2 item 4). With its `ic` equations dropped, such a state (one
only an `ic` equation or `field_ics` entry starts) has no starting value, which
EarthSciAST refuses when it builds the document
(`E_TREEWALK_MISSING_INITIAL_VALUE`). A `"default": null` in the built
document counts as no `default` and is replaced (a model's own `default` is
never null: the schema refuses it at load). A state with a `default` keeps
it, `0.0` included. One, not zero, so that no coefficient divides by a
placeholder zero the planner wrote (D89). A state is a variable a `D`
equation defines: by its fully scoped name (§6.2 item 2), or by its name in
the equation's own model or subsystem.
"""
function default_states!(models::AbstractDict)
    found = Vector{Vector{String}}()
    function states(node, path)
        for eq in get(node, "equations", [])
            l = eq["lhs"]
            l isa AbstractDict && get(l, "op", nothing) == "D" && push!(found, vcat(path, String(l["args"][1])))
        end
        for (k, sub) in get(node, "subsystems", Dict())
            states(sub, vcat(path, String(k)))
        end
        return
    end
    for (k, m) in models
        states(m, [String(k)])
    end
    # The declaration of the variable `name` (its components) under `models`.
    function variable(name)
        length(name) >= 2 || return nothing
        node = get(models, name[1], nothing)
        for s in name[2:(end - 1)]
            node === nothing && return nothing
            node = get(get(node, "subsystems", Dict()), s, nothing)
        end
        node === nothing && return nothing
        return get(get(node, "variables", Dict()), name[end], nothing)
    end
    for local_name in found
        x = local_name[end]
        decl = variable(String.(split(x, '.')))
        decl === nothing && (decl = variable(vcat(local_name[1:(end - 1)], x)))
        decl isa AbstractDict || error("the Jacobian document declares no state $x (spec/plan.md §6.2)")
        get(decl, "default", nothing) === nothing && (decl["default"] = 1.0)
    end
    return models
end

"""Remove the `ic` equations of every model and subsystem in `models`."""
function drop_ic!(models::AbstractDict)
    for (_, node) in models
        eqs = get(node, "equations", nothing)
        eqs === nothing || filter!(eq -> !(eq["lhs"] isa AbstractDict && get(eq["lhs"], "op", nothing) == "ic"), eqs)
        haskey(node, "subsystems") && drop_ic!(node["subsystems"])
    end
    return models
end

"""The bytes of a derived document: EarthSciASTDiff's `stable_json` (§2.2)."""
document_bytes(doc::AbstractDict) = EarthSciASTDiff.stable_json(doc)

# ---------------------------------------------------------------------------
# Argument bands (§5.2.2, D105)

"""
    reference_arguments(m, t) -> Set{String}

Every name in a binding of an operator reference that term `t`'s expression
holds, or that the definition of an observed `t` reads holds, transitively,
that is not a state (§5.2.2, D105).
"""
function reference_arguments(m::PlanModel, t::Term)
    out = Set{String}()
    function walk(e)
        e isa OpExpr || return
        if e.op == APPLY_OPERATOR && e.bindings !== nothing
            for b in values(e.bindings), v in EarthSciAST.free_variables(b)
                is_state(m, v) || push!(out, v)
            end
        end
        EarthSciAST.foreach_child(walk, e)
        return
    end
    walk(t.expr)
    for o in live_observeds(m, t.refs), r in get(m.observed_rhs, o, ASTExpr[])
        walk(r)
    end
    return out
end

"""
Whether `n` is a data-fed parameter (§4.1). Only these, of the parameters,
are argument or behind variables (§5.2.2, D253): a parameter that no data
rule feeds is constant over the run and held whole wherever it is read, so
reading it at another cell reaches no other cell's data.
"""
is_data_param(m::PlanModel, n) = is_param(m, n) && haskey(m.forcing, n)

"""
    argument_variables(m, axes, t) -> Vector{String}

The variables term `t` reads as operator-reference arguments (§5.2.2,
D105): every name of [`reference_arguments`](@ref) that is an observed or a
data-fed parameter (D253) with a declared shape that has a dimension on a horizontal or the
vertical axis or on a declared face set. (A dimension on any other index set
reaches nothing, §5.2.3, so an array with only such dimensions is never
differentiated.) Sorted by code point.
"""
function argument_variables(m::PlanModel, axes::Axes, t::Term)
    return sort!(
        [
            v for v in reference_arguments(m, t) if (is_observed(m, v) || is_data_param(m, v)) && !(v in m.held) && haskey(m.shapes, v) &&
                any(X -> axis_role(axes, cell_axis(axes, X)) !== :other, m.shapes[v])
        ]
    )
end

"""
    behind_variables(m, axes, args) -> Vector{String}

The parameters behind a term's observed argument variables `args` (§5.2.2,
D227): every data-fed parameter (D253) with a declared shape that has a dimension on a
horizontal or the vertical axis or on a declared face set, that the
definition of an observed of `args` reads, directly or through other
observeds' definitions (a held observed's is not followed). The argument
probe makes an observed argument a state and drops its definition, so what
that definition reads at other cells would go unseen; the behind probe keeps
the definitions and makes these parameters states instead. Sorted by code
point.
"""
function behind_variables(m::PlanModel, axes::Axes, args)
    out = Set{String}()
    for o in live_observeds(m, [v for v in args if is_observed(m, v)]), r in get(m.observed_rhs, o, ASTExpr[])
        for n in EarthSciAST.free_variables(r)
            is_data_param(m, n) && !(n in m.held) && haskey(m.shapes, n) &&
                any(X -> axis_role(axes, cell_axis(axes, X)) !== :other, m.shapes[n]) && push!(out, n)
        end
    end
    return sort!(collect(out))
end

"""
    unshaped_argument_warnings(m, terms) -> Vector{Dict{String, Any}}

The plan report's `unshaped_argument` warnings (§5.2.2): one per observed,
in code-point order, that some term passes to an operator reference
([`reference_arguments`](@ref)) and that is declared with no `shape` key.
Such an observed may be an array by esm-spec §4.3.4's inference, which
neither EarthSciAST binding performs when it flattens, so it is never an
argument variable and its term's argument bands miss it.
"""
function unshaped_argument_warnings(m::PlanModel, terms)
    names = Set{String}()
    for t in terms, v in reference_arguments(m, t)
        is_observed(m, v) && m.flat.observed_variables[v].shape === nothing && push!(names, v)
    end
    return [
        Dict{String, Any}(
            "code" => "unshaped_argument", "variable" => v,
            "message" => "observed $v is passed to an operator reference but declares no shape: if it is an array, declare its shape, or its term's locality does not count what the reference reads in it; declare \"shape\": [] if it is a scalar"
        ) for v in sort!(collect(names))
    ]
end

"""Whether the serialized left-hand side `lhs` defines `v` (`v`, `index(v, …)`, or either inside a `faq`)."""
function _wire_defines(lhs, v::AbstractString)
    lhs isa AbstractDict && get(lhs, "op", nothing) == "faq" && haskey(lhs, "expr") && (lhs = lhs["expr"])
    lhs isa AbstractString && return lhs == v
    return lhs isa AbstractDict && get(lhs, "op", nothing) == "index" && !isempty(lhs["args"]) && lhs["args"][1] == v
end

"""
    argument_probe_document(m, terms, args) -> Dict

§5.2.2's argument probe: the probe document of `terms` ([`probe_document`](@ref))
in which every variable of `args` is instead a state of its own shape with
the zero right-hand side: its definition (an observed's equation) and its
data rule (a data-fed parameter's) are dropped. Its bands with row
`probe_state(k)` and column in `args` are the `k`-th term's argument bands.
"""
function argument_probe_document(m::PlanModel, terms::AbstractVector, args)
    doc = probe_document(m, terms)
    models = doc["models"]
    for v in args
        comp = component_model!(models, component_of(v))
        comp["variables"][last_segment(v)] = Dict{String, Any}("type" => "unknown", "shape" => Any[m.shapes[v]...])
        filter!(eq -> !_wire_defines(eq["lhs"], v), comp["equations"])
        push!(comp["equations"], Dict{String, Any}("lhs" => Dict{String, Any}("op" => "D", "args" => Any[v], "wrt" => "t"), "rhs" => zero_rhs(m, v)))
    end
    attach_operators!(models, m.operators)
    return doc
end

"""
    residual_document(m, name, op) -> Dict

§6.4: the residual document of algebraic operator `op`: §6.1's document with
no terms, each unknown paired with a residual of `op` (`op.pairing`) given
that residual, written cell by cell, as its state equation.
"""
function residual_document(m::PlanModel, name::AbstractString, op)
    zrhs = Dict{String, Any}()
    for (r, z) in zip(op.residuals, op.pairing)
        zrhs[z] = residual_rhs(m, r, get(m.shapes, z, String[]), op.pointer == "" ? "/schedule" : op.pointer)
    end
    return _rhs_document(m, name, Term[], false; zrhs, extra_refs = reduce(vcat, (r.refs for r in op.residuals); init = String[]))
end

"""
    frozen_residual_with_residual(m, op, extra) -> Dict

§6.5 (D245): the frozen residual document of algebraic operator `op` that a
`relax` node solves: §6.4's residual document's state equations of the
unknowns, with the frozen states `extra`, keeping the observeds the
residuals and the frozen observeds reach.
"""
function frozen_residual_with_residual(m::PlanModel, op, extra)
    zrhs = Dict{String, Any}()
    for (r, z) in zip(op.residuals, op.pairing)
        zrhs[z] = residual_rhs(m, r, get(m.shapes, z, String[]), op.pointer == "" ? "/schedule" : op.pointer)
    end
    refs = vcat(reduce(vcat, (r.refs for r in op.residuals); init = String[]), op.frozen)
    return _rhs_document(m, op.name, Term[], false; zrhs, extra, extra_refs = refs)
end

"""
    residual_probe_document(m, residuals, shapes, at) -> Dict

§5.9.4's probe: §6.1's document with no terms, and residual `k` (of
`residuals`, `(k, r)` pairs) as the right-hand side of a new state
`JacobianEval.res_k` declared with `shapes[k]` and `default` 0.0.
"""
function residual_probe_document(m::PlanModel, residuals, shapes, at)
    extra = Any[]
    for ((k, r), shape) in zip(residuals, shapes)
        decl = Dict{String, Any}("type" => "unknown", "default" => 0.0)
        isempty(shape) || (decl["shape"] = Any[shape...])
        push!(extra, (residual_probe_state(k), decl, residual_rhs(m, r, shape, at)))
    end
    return _rhs_document(m, "probe", Term[], false; extra, extra_refs = reduce(vcat, (r.refs for (_, r) in residuals); init = String[]))
end
