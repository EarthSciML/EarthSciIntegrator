# Pass 1: terms, provenance, owners, selection and operators (spec/plan.md §5.1).

"""
    additive_terms(e) -> Vector{ASTExpr}

The summands of `e` by the rule of spec/plan.md §5.1.1 (EarthSciASTSplitter's
`additive_terms`, D64), implemented here as written rather than by depending
on EarthSciASTSplitter:

- `+` with any number of arguments: the concatenation of its arguments' summands;
- `-` with two arguments `a, b`: the summands of `a`, then each summand `t`
  of `b` as `-(t)`;
- `-` with one argument `a`: each summand `t` of `a` as `-(t)`;
- anything else (`*`, `faq`, `makearray`, `index`, a `-` with three or more
  arguments, a literal, a name): itself.
"""
function additive_terms(e::ASTExpr)
    e isa OpExpr || return ASTExpr[e]
    if e.op == "+"
        return reduce(vcat, (additive_terms(a) for a in e.args); init = ASTExpr[])
    elseif e.op == "-" && length(e.args) == 2
        return vcat(additive_terms(e.args[1]), ASTExpr[_negate(t) for t in additive_terms(e.args[2])])
    elseif e.op == "-" && length(e.args) == 1
        return ASTExpr[_negate(t) for t in additive_terms(e.args[1])]
    end
    return ASTExpr[e]
end

_negate(t::ASTExpr) = OpExpr("-", ASTExpr[t])

"""A numeric literal equal to zero (§5.1.1: such a summand is dropped). A negated literal, `-(0)`, is an operation, not a literal."""
is_zero_literal(e::ASTExpr) = (e isa NumExpr && e.value == 0) || (e isa IntExpr && e.value == 0)

"""
    Term

One additive summand of one contribution of a state equation (§5.1.1),
identified by `(variable, contribution, summand)`.

`locality` and `radius` are pass 2's (§5.2); `nothing` until computed, and
left `nothing` when a test backend cannot give the term's bands.
"""
mutable struct Term
    variable::String
    contribution::Int
    summand::Int
    expr::ASTExpr
    origins::Vector{TermOrigin}
    provenance::String
    owner::Union{String, Nothing}
    lifted::Bool
    equation::Int
    refs::Vector{String}
    locality::Union{Symbol, Nothing}
    radius::Union{Dict{String, Tuple{Int, Int}}, Nothing}
    # The term's band list (§5.2.2), the pattern its locality and radius were
    # read from; pass 4 reads the operator's footprint and bandwidth from it.
    bands::Union{Vector{BandEntry}, Nothing}
end

Term(variable, contribution, summand, expr, origins, provenance, owner, lifted, equation, refs, locality, radius) =
    Term(variable, contribution, summand, expr, origins, provenance, owner, lifted, equation, refs, locality, radius, nothing)

"""The provenance label of a contribution's origins (§5.1.1): `P`, `coupling:k`, joined by `+`."""
provenance_label(origins) = join((o.component !== nothing ? o.component : "coupling:$(o.coupling)" for o in origins), "+")

"""
    term_owner(m, variable, origins, refs; inline = String[], expanded = false) -> Union{String, Nothing}

spec/plan.md §5.1.2 (D65): the single component origin, else the one
component other than the dependent variable's whose names the term
references; the dependent variable's component when it references none;
`nothing` (no owner) when it references two or more. With D144, a term that
came from an expansion (`expanded`) skips the first rule, and the second
leaves out the components `inline` covers.
"""
function term_owner(m::PlanModel, variable::AbstractString, origins, refs; inline = String[], expanded::Bool = false)
    !expanded && length(origins) == 1 && origins[1].component !== nothing && return origins[1].component
    own = component_of(variable)
    R = read_components(variable, refs; inline)
    isempty(R) && return own
    length(R) == 1 && return R[1]
    return nothing
end

"""
    read_components(variable, refs; inline = String[]) -> Vector{String}

§5.1.2 rule 2's set R, sorted: the components owning the names a term
references, other than its dependent variable's own and those `inline`
covers. A term with no owner is selected by a `components` selector that
covers every one of them (§5.1.3, D162).
"""
function read_components(variable::AbstractString, refs; inline = String[])
    own = component_of(variable)
    return sort!(unique!([component_of(n) for n in refs if component_of(n) != own && !_covered(inline, component_of(n))]))
end

"""Whether some component of `inline` covers `P` (§5.1.2)."""
_covered(inline, P::AbstractString) = any(C -> P == C || startswith(P, C * "."), inline)

# ---------------------------------------------------------------------------
# D144: expansion through the observeds of the run config's `inline`
# components (spec/plan.md §5.1.1).

"""An inline observed read where the term is not linear in it."""
struct InlineNotLinear <: Exception
    observed::String
end

mutable struct Inliner
    m::PlanModel
    inline::Vector{String}
    counts::Dict{String, Int}
    expanded::Bool
end

_is_inline_observed(m::PlanModel, inline, n::AbstractString) = haskey(m.observed_defs, n) && _covered(inline, component_of(n))

"""The number of summands the inline observed `o` expands to."""
function _inline_count(x::Inliner, o::String)
    haskey(x.counts, o) && return x.counts[o]
    x.counts[o] = 1   # a cycle among observeds is not a valid model; guard anyway
    was = x.expanded
    n = length(_inline_expand(x, x.m.observed_defs[o]))
    x.expanded = was
    x.counts[o] = n
    return n
end

"""
The names a term counts for §5.1.2 rule 2 (D144): an inline observed it keeps
as a reference (one that does not expand) counts as the names its definition
reads, transitively, so the term is owned by the process the observed reads.
"""
function _owner_refs(m::PlanModel, inline, refs)
    isempty(inline) && return refs
    out, seen, stack = Set{String}(), Set{String}(), String[String(n) for n in refs]
    while !isempty(stack)
        n = pop!(stack)
        n in seen && continue
        push!(seen, n)
        if _is_inline_observed(m, inline, n)
            append!(stack, referenced_names(m, m.observed_defs[n]))
        else
            push!(out, n)
        end
    end
    return sort!(collect(out))
end

"""The first, in code-point order, of the inline observeds `e` reads anywhere that expand to two or more summands."""
function _inline_carries(x::Inliner, e::ASTExpr)
    for n in sort!(collect(EarthSciAST.free_variables(e)))
        _is_inline_observed(x.m, x.inline, n) && _inline_count(x, n) >= 2 && return n
    end
    return nothing
end

_inline_expand(x::Inliner, e::ASTExpr) = reduce(vcat, (_inline_summand(x, s) for s in additive_terms(e)); init = ASTExpr[])

"""A copy of the operator node `e` with argument `k` replaced by `t`."""
function _with_arg(e::OpExpr, k::Int, t::ASTExpr)
    c = deepcopy(e)
    c.args[k] = t
    return c
end

function _inline_summand(x::Inliner, s::ASTExpr)
    if s isa VarExpr
        if _is_inline_observed(x.m, x.inline, s.name)
            x.expanded = true
            return _inline_expand(x, x.m.observed_defs[s.name])
        end
        return ASTExpr[s]
    end
    s isa OpExpr || return ASTExpr[s]
    n = length(s.args)
    if s.op == "-" && n == 1
        return ASTExpr[_negate(t) for t in _inline_expand(x, s.args[1])]
    elseif s.op == "*"
        carrying = Tuple{Int, String}[]
        for (k, a) in enumerate(s.args)
            o = _inline_carries(x, a)
            o === nothing || push!(carrying, (k, o))
        end
        isempty(carrying) && return ASTExpr[s]
        length(carrying) >= 2 && throw(InlineNotLinear(carrying[2][2]))
        k = carrying[1][1]
        return ASTExpr[_with_arg(s, k, t) for t in _inline_expand(x, s.args[k])]
    elseif s.op == "/" && n == 2
        o = _inline_carries(x, s.args[2])
        o === nothing || throw(InlineNotLinear(o))
        _inline_carries(x, s.args[1]) === nothing && return ASTExpr[s]
        return ASTExpr[_with_arg(s, 1, t) for t in _inline_expand(x, s.args[1])]
    elseif s.op == "apply_operator"
        return ASTExpr[s]   # an operator reference is one summand, never entered (§5.1.1)
    end
    o = _inline_carries(x, s)
    o === nothing || throw(InlineNotLinear(o))
    return ASTExpr[s]
end


# D144: an expanded term of an array state written cell by cell (as §6.4
# writes a residual), and with D163 any term of a non-lifted array equation
# that reads two or more arrays of the state's shape: `faq` over the state's index sets, output indices
# `_r1`, `_r2`, …, of the term with every array name of the state's shape read
# at the cell. Only a term built of names, numbers and elementwise operations
# is rewritten; a bare name, or a term with any other array, an index name
# `_r…`, or a structural node, is kept as it stands.
const _ELEMENTWISE = Set(["+", "-", "*", "/", "^", "pow", "exp", "log", "log10", "sqrt", "abs", "sin", "cos", "tan", "tanh", "min", "max", "sign"])

# A name's declared shape, or for an observed declared without one its
# inferred index sets (`undeclared_axes`, D163); empty for a scalar.
_name_shape(m::PlanModel, x::AbstractString) = get(m.shapes, x, get(m.undeclared_axes, x, String[]))

function _cell_form(m::PlanModel, shape::Vector{String}, e::ASTExpr)
    e isa VarExpr && return e
    names = cell_names(length(shape))
    body = _at_cell(m, shape, names, e)
    body === nothing && return e
    ranges = Dict{String, Any}(names[d] => EarthSciAST.IndexSetRef(shape[d]) for d in eachindex(names))
    return OpExpr("faq", ASTExpr[]; output_idx = Any[names...], ranges = ranges, expr_body = body)
end

"""How many name occurrences in `e` (through `args`) have the declared shape `shape` (D163)."""
function _array_reads(m::PlanModel, shape, e::ASTExpr)
    e isa VarExpr && return Int(_name_shape(m, e.name) == shape)
    e isa OpExpr || return 0
    return sum((_array_reads(m, shape, a) for a in e.args); init = 0)
end

function _at_cell(m::PlanModel, shape, names, e::ASTExpr)
    (e isa NumExpr || e isa IntExpr) && return e
    # D163: a scalar read of another array at literal subscripts stays as it stands.
    if e isa OpExpr && e.op == "index" && all(k -> k in ("op", "args"), keys(_ser(e)))
        a = e.args
        ok = !isempty(a) && a[1] isa VarExpr && !(a[1].name in names) &&
            length(a) == 1 + length(_name_shape(m, a[1].name)) && all(x -> x isa IntExpr, a[2:end])
        return ok ? e : nothing
    end
    if e isa VarExpr
        e.name in names && return nothing
        sh = _name_shape(m, e.name)
        isempty(sh) && return e
        sh == shape || return nothing
        return OpExpr("index", ASTExpr[e, (VarExpr(n) for n in names)...])
    end
    e isa OpExpr || return nothing
    (e.op in _ELEMENTWISE && all(k -> k in ("op", "args"), keys(_ser(e)))) || return nothing
    args = ASTExpr[]
    for a in e.args
        c = _at_cell(m, shape, names, a)
        c === nothing && return nothing
        push!(args, c)
    end
    return OpExpr(e.op, args)
end

"""
    build_terms(m; inline = String[]) -> Vector{Term}

Every term of the flattened model in term order (§5.1.1): flattened-equation
order, then contribution, then summand. Equations defining observeds and
`ic` equations are not split.
"""
function build_terms(m::PlanModel; inline::Vector{String} = String[])
    terms = Term[]
    # D144: each inline entry must name a component of the flattened model.
    for (i, c) in enumerate(inline)
        p = c * "."
        any(n -> startswith(n, p), m.states) || any(n -> startswith(n, p), keys(m.observed_defs)) ||
            any(n -> startswith(n, p), m.params) ||
            refuse("inline_component_unresolved", "/inline/$(i - 1)", "$c is no component of the flattened model")
    end
    x = Inliner(m, inline, Dict{String, Int}(), false)
    for (ei, var, lifted) in m.state_eqs
        for (c, contrib) in enumerate(m.contributions[ei])
            isempty(contrib.origins) && refuse(
                "term_origin_unknown", "/model",
                "contribution $(c - 1) of the equation for $var has no origins (only a caller's edit of a flattened system produces one)"
            )
            label = provenance_label(contrib.origins)
            s = 0
            x.expanded = false
            summands = if isempty(inline)
                additive_terms(contrib.expr)
            else
                try
                    _inline_expand(x, contrib.expr)
                catch err
                    err isa InlineNotLinear || rethrow()
                    refuse(
                        "inline_not_linear", "/inline",
                        "contribution $(c - 1) of the equation for $var reads the inline observed $(err.observed), which expands to two or more summands, where it is not linear in it"
                    )
                end
            end
            shape = lifted ? String[] : _name_shape(m, var)
            for t in summands
                is_zero_literal(t) && continue
                # D144: an expanded term; D163: a term that reads two or more arrays of the state's shape.
                isempty(shape) || !(x.expanded || _array_reads(m, shape, t) >= 2) || (t = _cell_form(m, shape, t))
                refs = referenced_names(m, t)
                push!(
                    terms, Term(
                        var, c - 1, s, t, contrib.origins, label,
                        term_owner(m, var, contrib.origins, _owner_refs(m, inline, refs); inline, expanded = x.expanded),
                        lifted, ei, refs, nothing, nothing
                    )
                )
                s += 1
            end
        end
    end
    return terms
end

# ---------------------------------------------------------------------------
# Selection (§5.1.3)

_as_list(x) = x isa AbstractString ? [String(x)] : String[String(y) for y in x]

"""A component `C` covers `P` when `P == C` or `P` begins with `C` followed by a dot (§5.1.2)."""
covers(C::AbstractString, P::AbstractString) = P == C || startswith(P, C * ".")

"""
    selector_matches(sel, term, reads) -> Bool

Every key present matches (§5.1.3). A `locality` key needs the term's
locality, which pass 2 gives; with a test backend it may be pending, and
then this raises [`PlannerStageError`](@ref).
"""
function selector_matches(sel::AbstractDict, t::Term, reads)
    if haskey(sel, "components")
        cs = _as_list(sel["components"])
        if t.owner === nothing
            # D162: a term with no owner matches when every component it reads is covered.
            (!isempty(reads) && all(P -> any(C -> covers(C, P), cs), reads)) || return false
        else
            any(C -> covers(C, t.owner), cs) || return false
        end
    end
    if haskey(sel, "variables")
        t.variable in _as_list(sel["variables"]) || return false
    end
    if haskey(sel, "terms")
        t.provenance in _as_list(sel["terms"]) || return false
    end
    if haskey(sel, "locality")
        String(need_locality(t)) in _as_list(sel["locality"]) || return false
    end
    return true
end

"""The term's locality class, or a [`PlannerStageError`](@ref) when the backend gave no bands for it."""
function need_locality(t::Term)
    t.locality === nothing && throw(
        PlannerStageError(
            "the locality of term ($(t.variable), $(t.contribution), $(t.summand)) needs its EarthSciASTDiff bands"
        )
    )
    return t.locality
end

"""
    PlanOperator

An operator (§5.1.4): its terms in term order, its `bind_dt` from the run
config, pass 2's class and radius, pass 3's writes and reads.
"""
mutable struct PlanOperator
    name::String
    terms::Vector{Term}
    bind_dt::Union{AbstractDict, Nothing}
    pointer::String                     # "/operators/<name>", or "" for a default operator
    locality::Union{Symbol, Nothing}
    radius::Union{Dict{String, Tuple{Int, Int}}, Nothing}
    writes::Vector{String}
    reads::Vector{String}
    structure::Any                      # pass 4 (§5.4); `nothing` while pending
    # :rhs, or :algebraic for an operator of algebraic equations (§5.9.1),
    # whose residuals (in flattened equation order) and, once its solving
    # node is paired (§5.9.5), the unknown of each residual.
    kind::Symbol
    residuals::Vector{Any}
    pairing::Vector{String}
    # The frozen observeds of its solving node (spec/plan.md §6.5: picard's
    # freeze, then rel_change, scale and bound observeds) and how many of the
    # first are picard's freeze (0 for a node that is not a picard solve).
    frozen::Vector{String}
    nfreeze::Int
    # Whether a `relax` node solves it, so its frozen residual document also
    # gives the residual (spec/plan.md §6.5, D245).
    frozen_gives_residual::Bool
end

PlanOperator(name, terms, bind_dt, pointer, locality, radius, writes, reads, structure) =
    PlanOperator(name, terms, bind_dt, pointer, locality, radius, writes, reads, structure, :rhs, Any[], String[], String[], 0, false)
PlanOperator(name, terms, bind_dt, pointer, locality, radius, writes, reads, structure, kind, residuals, pairing) =
    PlanOperator(name, terms, bind_dt, pointer, locality, radius, writes, reads, structure, kind, residuals, pairing, String[], 0, false)

is_algebraic(op::PlanOperator) = op.kind === :algebraic

"""
    residual_matches(m, sel, r) -> Bool

spec/run-config.md §3.1 for an algebraic equation: `components` covers its
owner, `variables` lists a name it reads, `terms` lists its id, and a
`locality` key never matches.
"""
function residual_matches(sel::AbstractDict, r)
    haskey(sel, "locality") && return false
    if haskey(sel, "components")
        r.owner === nothing && return false
        any(C -> covers(C, r.owner), _as_list(sel["components"])) || return false
    end
    haskey(sel, "variables") && (any(v -> v in r.reads, _as_list(sel["variables"])) || return false)
    haskey(sel, "terms") && (r.id in _as_list(sel["terms"]) || return false)
    return true
end

is_default_operator(op::PlanOperator) = startswith(op.name, "default_")

"""
    select_operators(m, terms, config) -> Dict{String, PlanOperator}

§5.1.3 and §5.1.4: map operators are refused, `variables` entries must name
states, then each term goes to the one operator whose selector matches it,
or to its locality's default operator; a term matched twice, an owner-less
term left unmatched while some selector uses `components`, and an operator
that matches nothing are refused.

The refusals come in §5.1.3's order: map operators (code-point order),
unresolved or non-state `variables` entries (operators in code-point order,
entries in written order), then per term in term order, then the first
operator in code-point order that matches nothing.
"""
function select_operators(m::PlanModel, terms::Vector{Term}, config::AbstractDict)
    opdefs = get(config, "operators", Dict{String, Any}())
    # Map operators take no terms (§5.1.5, D132).
    names = sort!(String[String(k) for (k, d) in opdefs if !haskey(d, "map")])
    for n in names
        sel = opdefs[n]["select"]
        haskey(sel, "variables") || continue
        vs = sel["variables"]
        for (i, v) in enumerate(_as_list(vs))
            at = vs isa AbstractString ? jptr("/operators", n, "select", "variables") :
                jptr("/operators", n, "select", "variables", i - 1)
            k = name_kind(m, v)
            k === nothing && refuse("name_unresolved", at, "selector variable $v is not a name of the flattened model")
            k === :state || refuse("name_wrong_kind", at, "selector variable $v is a $k, not a state or solved unknown")
        end
    end
    uses_components = any(n -> haskey(opdefs[n]["select"], "components"), names)
    inline = String[String(c) for c in get(config, "inline", String[])]
    assigned = Dict{String, Vector{Term}}()
    for t in terms
        reads = t.owner === nothing ? read_components(t.variable, _owner_refs(m, inline, t.refs); inline) : String[]
        matched = [n for n in names if selector_matches(opdefs[n]["select"], t, reads)]
        if length(matched) >= 2
            refuse(
                "term_selected_twice", jptr("/operators", matched[1]),
                "term ($(t.variable), $(t.contribution), $(t.summand)) is matched by operators $(matched[1]) and $(matched[2])"
            )
        elseif length(matched) == 1
            push!(get!(assigned, matched[1], Term[]), t)
        elseif t.owner === nothing && uses_components
            refuse(
                "ambiguous_term_owner", "/operators",
                "term ($(t.variable), $(t.contribution), $(t.summand)), provenance $(t.provenance), reads components " *
                    "$(join(reads, ", ")) and so has no owner; no selector matches it while some selector uses components. " *
                    "Select it with a terms or variables selector (D65), or with components covering every one it reads (D162)"
            )
        else
            push!(get!(assigned, "default_" * String(need_locality(t)), Term[]), t)
        end
    end
    # §5.9.1: algebraic equations, matched as spec/run-config.md §3.1 says;
    # unmatched ones go to `default_algebraic`.
    rassigned = Dict{String, Vector{Any}}()
    for r in m.residuals
        matched = [n for n in names if residual_matches(opdefs[n]["select"], r)]
        if length(matched) >= 2
            refuse(
                "term_selected_twice", jptr("/operators", matched[1]),
                "algebraic equation $(r.id) is matched by operators $(matched[1]) and $(matched[2])"
            )
        end
        push!(get!(rassigned, isempty(matched) ? "default_algebraic" : matched[1], Any[]), r)
    end
    for n in names
        (haskey(assigned, n) || haskey(rassigned, n)) || refuse(
            "selector_matches_nothing", jptr("/operators", n, "select"),
            "operator $n's selector matches no term"
        )
    end
    for n in names
        haskey(assigned, n) && haskey(rassigned, n) && refuse(
            "operator_mixes_kinds", jptr("/operators", n),
            "operator $n's selector matches both right-hand-side terms and algebraic equations (spec/plan.md §5.9.1)"
        )
    end
    ops = Dict{String, PlanOperator}()
    for (n, rs) in rassigned
        def = get(opdefs, n, nothing)
        bind = def === nothing ? nothing : get(def, "bind_dt", nothing)
        ops[n] = PlanOperator(
            n, Term[], bind, def === nothing ? "" : jptr("/operators", n), nothing, nothing,
            String[], String[], nothing, :algebraic, rs, String[]
        )
    end
    for (n, ts) in assigned
        def = get(opdefs, n, nothing)
        bind = def === nothing ? nothing : get(def, "bind_dt", nothing)
        ops[n] = PlanOperator(
            n, ts, bind, def === nothing ? "" : jptr("/operators", n), nothing, nothing,
            String[], String[], nothing
        )
    end
    return ops
end

"""Whether some `bind_dt` of the run config (an operator's or a node's) binds the parameter `p`."""
_bound_by_bind_dt(v::AbstractDict, p) =
    (haskey(v, "bind_dt") && v["bind_dt"] isa AbstractDict && haskey(v["bind_dt"], p)) || any(x -> _bound_by_bind_dt(x, p), values(v))
_bound_by_bind_dt(v::AbstractVector, p) = any(x -> _bound_by_bind_dt(x, p), v)
_bound_by_bind_dt(v, p) = false

"""
    map_operators(m, config) -> Dict{String, Dict{String, Any}}

§5.1.5 (D132): each map operator of the run config, operators and then
targets in code-point order: the target a state (not a solved unknown, unless an operator's `mapped` or `seeded`
lists it, D200;
`name_unresolved`, `name_wrong_kind`, or `unsupported_map_parameter_target`
for a parameter), the source an observed (`name_unresolved`,
`name_wrong_kind`) of the target's shape (`map_shape_mismatch`), all at
`/operators/<op>/map/<target>`. Each is its plan entry: `kind`, `map`,
`writes` and `bind_dt` when given.
"""
function map_operators(m::PlanModel, config::AbstractDict)
    opdefs = get(config, "operators", Dict{String, Any}())
    out = Dict{String, Dict{String, Any}}()
    # D200, D207: the solved unknowns an operator's `mapped` or `seeded` lists.
    listed = Set{String}(String(z) for (_, d) in opdefs for key in ("mapped", "seeded") for z in get(d, key, Any[]))
    for n in sort!(String[String(k) for (k, d) in opdefs if haskey(d, "map")])
        mp = opdefs[n]["map"]
        targets = sort!(String.(collect(keys(mp))))
        for tg in targets
            at = jptr("/operators", n, "map", tg)
            src = String(mp[tg])
            k = name_kind(m, tg)
            k === nothing && refuse("name_unresolved", at, "map target $tg is not a name of the flattened model")
            # D146: a scalar parameter, neither data-fed nor bound to a step
            # size, may be a target; an array parameter is not yet.
            if k === :parameter
                isempty(get(m.shapes, tg, String[])) || refuse(
                    "unsupported_map_parameter_target", at,
                    "map target $tg is an array parameter; only a scalar parameter may be a map target (D146)"
                )
                (is_forcing(m, tg) || _bound_by_bind_dt(config, tg)) && refuse(
                    "map_parameter_target_invalid", at,
                    "map target $tg is a data-fed parameter or one a bind_dt binds; its value comes from elsewhere (D146)"
                )
            end
            (k === :parameter || (k === :state && (!is_solved(m, tg) || tg in listed))) || refuse(
                "name_wrong_kind", at,
                is_solved(m, tg) ? "map target $tg is a solved algebraic unknown that no operator's mapped or seeded lists (D200, D207)" : "map target $tg is a $k, not a state"
            )
            ks = name_kind(m, src)
            ks === nothing && refuse("name_unresolved", at, "map source $src is not a name of the flattened model")
            ks === :observed || refuse("name_wrong_kind", at, "map source $src is a $ks, not an observed")
            observed_shape(m, src) == get(m.shapes, tg, String[]) || refuse(
                "map_shape_mismatch", at,
                "map source $src has the shape $(observed_shape(m, src)), its target $tg $(get(m.shapes, tg, String[]))"
            )
        end
        e = Dict{String, Any}(
            "kind" => "map", "map" => Dict{String, Any}(tg => String(mp[tg]) for tg in targets), "writes" => Any[targets...]
        )
        haskey(opdefs[n], "bind_dt") && (e["bind_dt"] = Dict{String, Any}(String(k) => String(v) for (k, v) in opdefs[n]["bind_dt"]))
        out[n] = e
    end
    return out
end

"""The plan's object for a term (§5.1.4)."""
term_json(t::Term) = Dict{String, Any}(
    "variable" => t.variable, "contribution" => t.contribution,
    "summand" => t.summand, "provenance" => t.provenance, "locality" => String(need_locality(t))
)
