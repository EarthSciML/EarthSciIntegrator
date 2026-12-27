# What the planner reads from the flattened model (spec/plan.md §4, §6.1.3):
# its state, parameter and observed names, the shapes of its arrays by
# index-set name, the index-set sizes, its state equations and observed
# definitions.

"""
    ForcingInfo

A data-fed parameter (spec/plan.md §4.1): its shape (index-set names, empty
for a scalar), the data source and file variable its `loader_fields` entry
names, the source's `kind`, its cadence (`"const"` or `"discrete"`) and its
effective records per sample.
"""
struct ForcingInfo
    shape::Vector{String}
    source::String
    file_variable::String
    source_kind::String
    cadence::String
    records_per_sample::Int
end

"""
    PlanModel

The flattened model as the passes read it.

- `states`: the state variables, the keys of `state_variables` that some
  equation's left-hand side differentiates, in document order;
  `state_set` holds them for lookup, and `canonical` is the same names
  sorted by code point (§4).
- `shapes`: index-set names per array variable: the declared shape, or for
  a lifted state the shape `flatten` records (§6.1.3).
- `sizes`: every index set's size, in the flattened model's `index_sets` order.
- `state_eqs`: `(equation index, dependent variable, lifted)` per state equation.
- `observed_defs`: each observed's defining right-hand side.
- `observed_rhs`: every right-hand side defining each observed, a bare,
  indexed or `faq` left-hand side alike ([`defined_observed`](@ref)).
- `operators`: the merged operator registry its references resolve against
  ([`OperatorRefs`](@ref)); expressions keep their references (§4 step 5).
"""
struct PlanModel
    file::EarthSciAST.EsmFile
    flat::EarthSciAST.FlattenedSystem
    contributions::Vector{Vector{Contribution}}
    states::Vector{String}
    state_set::Set{String}
    canonical::Vector{String}
    params::Vector{String}
    observeds::Vector{String}
    shapes::Dict{String, Vector{String}}
    sizes::OrderedDict{String, Int}
    lifted::Set{String}
    state_eqs::Vector{Tuple{Int, String, Bool}}
    observed_defs::Dict{String, ASTExpr}
    observed_rhs::Dict{String, Vector{ASTExpr}}
    reaction_systems::Set{String}
    # Data-fed parameters (§4.1), every one, by flattened name in code-point
    # order, and the used ones among them (§4.1: read by a term, directly or
    # through observed definitions, or by an `ic` equation), filled once the
    # terms are known ([`mark_used_forcing!`](@ref)).
    forcing::OrderedDict{String, ForcingInfo}
    used_forcing::Set{String}
    # The merged operator registry the flattened model's references resolve
    # against, with what is read of each definition (operator_refs.jl).
    operators::OperatorRefs
    # The flattened model's algebraic equations (spec/plan.md §5.9.1), in
    # flattened equation order, and its solved unknowns (§4): the algebraic
    # unknowns some algebraic equation reads, directly or through observeds,
    # in code-point order. The solved unknowns are among `states`.
    residuals::Vector{Any}
    solved::Vector{String}
    # The held observeds of the operator this view is built for
    # (spec/plan.md §5.4.1, D165): each is a state with the zero right-hand
    # side in that operator's documents, and its definition is not followed.
    # Empty for the model itself ([`with_held`](@ref)).
    held::Set{String}
    # The index sets of each observed declared without a shape whose
    # definition spans named index sets (esm-spec §4.3.4, "An undeclared
    # result takes the union"), as EarthSciASTDiff's band context infers
    # them: a 0-D component's coefficients lifted over a column by its
    # couplings. §5.1.1's cell form reads them (D163).
    undeclared_axes::Dict{String, Vector{String}}
end

is_solved(m, n) = n in m.solved

"""
The flattened input to EarthSciASTDiff. Spell `broadcast` as its equivalent
scalar operator (§4.3.4 of esm-spec) for shape inference and differentiation:
EarthSciASTDiff treats the explicit spelling as opaque. Keep the original
equations for right-hand-side documents and the sum check.
"""
function diff_flat(flat::EarthSciAST.FlattenedSystem)
    memo = IdDict{OpExpr, ASTExpr}()
    function lower(e)
        e isa OpExpr || return e
        return get!(memo, e) do
            node = EarthSciAST.map_children(lower, e)
            return node.op == "broadcast" && node.fn !== nothing ?
                EarthSciAST.reconstruct(node; op = node.fn, fn = nothing) : node
        end
    end
    equations = flat.equations
    for (i, eq) in enumerate(flat.equations)
        lhs, rhs = lower(eq.lhs), lower(eq.rhs)
        lhs === eq.lhs && rhs === eq.rhs && continue
        equations === flat.equations && (equations = copy(equations))
        equations[i] = Equation(lhs, rhs; _comment = eq._comment)
    end
    return equations === flat.equations ? flat : EarthSciAST.FlattenedSystem(flat; equations)
end

"""
    undeclared_axes(flat) -> Dict{String, Vector{String}}

[`PlanModel`](@ref)'s `undeclared_axes`: EarthSciASTDiff's band context over
the flattened model, restricted to observeds declared without a shape.
"""
function undeclared_axes(flat)
    out = Dict{String, Vector{String}}()
    all(v -> v.shape !== nothing, values(flat.observed_variables)) && return out
    ctx = EarthSciASTDiff._ctx(EarthSciASTDiff.sysview(diff_flat(flat)))
    for (n, a) in ctx.axes
        v = get(flat.observed_variables, n, nothing)
        (v !== nothing && v.shape === nothing) && (out[n] = String.(a))
    end
    return out
end

"""The data source `name` of the loaded document, or `nothing`."""
data_source(file, name) = (file === nothing || file.data_sources === nothing) ? nothing : get(file.data_sources, name, nothing)

"""
Whether a data source is `discrete` (spec/plan.md §4.1): its `temporal` has a
`start` and a `frequency` or a `file_period`.
"""
function is_discrete(src)
    t = src.temporal
    t === nothing && return false
    has(x) = x !== nothing && x != ""
    return has(t.start) && (has(t.frequency) || has(t.file_period))
end

"""The data-fed parameters of the flattened model (§4.1), by name in code-point order."""
function forcing_info(file, flat)
    out = OrderedDict{String, ForcingInfo}()
    for lf in sort(flat.loader_fields; by = lf -> lf.name)
        v = flat.parameters[lf.name]
        src = data_source(file, lf.subkey)
        src === nothing && error("data-fed parameter $(lf.name) names data source $(lf.subkey), which the loaded model does not declare")
        shape = v.shape === nothing ? String[] : String.(v.shape)
        out[lf.name] = ForcingInfo(
            shape, lf.subkey, lf.var, src.kind, is_discrete(src) ? "discrete" : "const", lf.records_per_sample
        )
    end
    return out
end

is_forcing(m, n) = haskey(m.forcing, n)

"""The data-fed parameters among `names`, sorted (an operator's `forcing`, §5.3)."""
forcing_among(m, names) = sort!([n for n in names if is_forcing(m, n)])

is_state(m::PlanModel, n) = n in m.state_set
is_param(m::PlanModel, n) = haskey(m.flat.parameters, n)
is_observed(m::PlanModel, n) = haskey(m.flat.observed_variables, n)
is_name(m::PlanModel, n) = is_state(m, n) || is_param(m, n) || is_observed(m, n)

"""The kind of a qualified name in the flattened model: `:state`, `:parameter`, `:observed` or `nothing`."""
name_kind(m::PlanModel, n) = is_state(m, n) ? :state : is_param(m, n) ? :parameter : is_observed(m, n) ? :observed : nothing

"""
The variable a pointwise-lifted equation differentiates, or `nothing` (the
lift's left-hand side is a `faq` over `D(index(x, …))` for a state `x` the lift
recorded in `lifted_shapes`, its right-hand side the `faq` around the
contribution sum; esm-libraries-spec §4.7.5). This is how Julia identifies a
lifted equation (spec/plan.md §5.1.1).
"""
function lifted_variable(eq::Equation, lifted_shapes)
    isempty(lifted_shapes) && return nothing
    (eq.rhs isa OpExpr && eq.rhs.op == "faq" && eq.rhs.expr_body !== nothing) || return nothing
    lhs = eq.lhs
    (lhs isa OpExpr && lhs.op == "faq" && lhs.expr_body isa OpExpr) || return nothing
    d = lhs.expr_body
    (d.op == "D" && length(d.args) == 1 && d.args[1] isa OpExpr) || return nothing
    ix = d.args[1]
    (ix.op == "index" && !isempty(ix.args) && ix.args[1] isa VarExpr) || return nothing
    name = ix.args[1].name
    return haskey(lifted_shapes, name) ? name : nothing
end

"""
The variable a left-hand side differentiates, at any spelling, or `nothing`:
`D(x)`, `D(index(x, …))`, or either inside a `faq` (Rust's `differentiated`).
"""
function differentiated_variable(lhs)
    lhs isa OpExpr || return nothing
    lhs.op == "faq" && return differentiated_variable(lhs.expr_body)
    (lhs.op == "D" && !isempty(lhs.args)) || return nothing
    x = lhs.args[1]
    x isa VarExpr && return x.name
    (x isa OpExpr && x.op == "index" && !isempty(x.args) && x.args[1] isa VarExpr) || return nothing
    return x.args[1].name
end

"""Whether a range visits the cell indices of a full axis in order."""
function full_state_range(range, n, sizes)
    if range isa EarthSciAST.IndexSetRef
        return isempty(range.of) && get(sizes, range.from, nothing) == n
    end
    range isa AbstractVector && length(range) in (2, 3) || return false
    all(x -> x isa Integer || x isa IntExpr, range) || return false
    return _int(first(range)) == 1 && _int(last(range)) == n &&
        (length(range) == 2 || _int(range[2]) == 1)
end

"""Whether writing `D(x) = rhs` preserves the targets of a state equation."""
function whole_state_derivative(lhs::OpExpr, rhs, shape, sizes)
    lhs.op == "D" && return length(lhs.args) == 1 && lhs.args[1] isa VarExpr
    lhs.op == "faq" && isempty(lhs.args) && lhs.filter === nothing && lhs.join === nothing &&
        lhs.key === nothing && lhs.distinct !== true || return false
    d = lhs.expr_body
    d isa OpExpr && d.op == "D" && length(d.args) == 1 || return false
    ix = only(d.args)
    ix isa OpExpr && ix.op == "index" || return false
    output, ranges = lhs.output_idx, lhs.ranges
    (shape !== nothing && !isempty(shape) && output !== nothing && ranges !== nothing) || return false
    length(output) == length(shape) == length(ranges) == length(ix.args) - 1 && allunique(output) || return false
    rhs_faq = rhs isa OpExpr && rhs.op == "faq"
    array_faq = rhs_faq && rhs.output_idx !== nothing && !isempty(rhs.output_idx)
    if array_faq
        rhs.output_idx == output && rhs.ranges !== nothing && rhs.expr_body !== nothing || return false
        # EarthSciAST aligns by name when both shapes have distinct named axes.
        axes = EarthSciAST._producer_index_sets(rhs)
        axes !== nothing && axes != shape && allunique(axes) && allunique(shape) && return false
    else
        isdisjoint(output, EarthSciAST.free_variables(rhs)) || return false
        rhs_faq && rhs.ranges !== nothing && !isdisjoint(output, keys(rhs.ranges)) && return false
    end
    for (axis, name, subscript) in zip(shape, output, @view ix.args[2:end])
        subscript isa VarExpr && subscript.name == name || return false
        n = get(sizes, axis, nothing)
        n !== nothing && full_state_range(get(ranges, name, nothing), n, sizes) || return false
        array_faq && !full_state_range(get(rhs.ranges, name, nothing), n, sizes) && return false
    end
    return true
end

"""Every reaction-system path of the document: top-level systems and their subsystems, and reaction systems mounted as model subsystems."""
function reaction_system_paths(file::EarthSciAST.EsmFile)
    out = Set{String}()
    function rs!(path, rs)
        push!(out, path)
        for (k, s) in rs.subsystems
            rs!(path * "." * k, s)
        end
        return
    end
    function model!(path, m)
        for (k, s) in m.subsystems
            if s isa EarthSciAST.ReactionSystem
                rs!(path * "." * k, s)
            elseif s isa EarthSciAST.Model
                model!(path * "." * k, s)
            end
        end
        return
    end
    file.reaction_systems === nothing || foreach(((k, s),) -> rs!(k, s), file.reaction_systems)
    file.models === nothing || foreach(((k, m),) -> model!(k, m), file.models)
    return out
end

"""
    with_guess_starts(flat, solved, file) -> FlattenedSystem

`flat` with a starting value for each solved unknown (§4) that no `field_ics`
entry starts but a `guesses` entry does (spec/plan.md §6.1.2, D167): its guess,
appended to `field_ics` as the `ic` equation every derived document writes,
the solved unknowns in code-point order. A model with no time derivative
spells such a guess as an initialization equation (esm-spec §11.4.4: MOSAIC
Kelvin's `aw ~ aw0`), and EarthSciAST's `z0` reads it (API_SPEC §5.8); the
derived documents carry only `field_ics`, so without it the unknown would
have no starting value. `flat` itself when there is none to add.
"""
function with_guess_starts(flat::EarthSciAST.FlattenedSystem, solved, file::EarthSciAST.EsmFile)
    started = Set{String}(String(x) for (x, _) in flat.field_ics)
    add = Pair{String, ASTExpr}[]
    for z in sort!(collect(String, solved))
        (z in started || !haskey(flat.guesses, z)) && continue
        g = flat.guesses[z]
        # An integer is written as a number, as Rust's planner writes it.
        push!(add, z => (g isa IntExpr ? NumExpr(Float64(g.value)) : g isa ASTExpr ? g : NumExpr(Float64(g))))
    end
    isempty(add) && return flat
    if Base.pkgversion(EarthSciAST) == v"0.17.0" && !isempty(file.coupling)
        # EarthSciAST 0.17.0 skips guesses when applying coupling substitutions
        # (EarthSciAST#846). Use the same transforms and order as flatten.
        renames = flat.metadata.merged_variable_renames
        map!(p -> first(p) => EarthSciAST._rename_variables(last(p), renames), add, add)
        for entry in EarthSciAST.expand_coupling_imports(file)
            entry isa EarthSciAST.CouplingVariableMap || continue
            entry.transform isa ASTExpr && continue
            rewrite = EarthSciAST._variable_map_rewrite(EarthSciAST._retarget_pending_entry(entry, renames))
            map!(p -> first(p) => rewrite(last(p)), add, add)
        end
    end
    return EarthSciAST.FlattenedSystem(flat; field_ics = vcat(flat.field_ics, add))
end

"""
    plan_model(inputs) -> PlanModel

The flattened model's names, shapes and equations (§4). A lifted state's
shape is the one `flatten` records on it (§6.1.3).
"""
function plan_model(inp::PlanInputs)
    flat = inp.flat
    sizes = OrderedDict{String, Int}(k => Int(s.size) for (k, s) in flat.index_sets)
    state_eqs = Tuple{Int, String, Bool}[]
    observed_defs = Dict{String, ASTExpr}()
    for (i, eq) in enumerate(flat.equations)
        lv = lifted_variable(eq, flat.lifted_shapes)
        if lv !== nothing
            push!(state_eqs, (i, lv, true))
            continue
        end
        dv = differentiated_variable(eq.lhs)
        if dv !== nothing && haskey(flat.state_variables, dv)
            # A shaped `lift_over` mount can wrap `D(index(x, …))` without a
            # `lifted_shapes` entry. §6.1.2 writes `D(x) = R` for the full array.
            whole_state_derivative(eq.lhs, eq.rhs, flat.state_variables[dv].shape, sizes) || refuse(
                "unsupported_indexed_derivative", "/model",
                "indexed derivative for $dv must cover the whole state in right-hand-side output order"
            )
            push!(state_eqs, (i, dv, false))
        elseif eq.lhs isa VarExpr && haskey(flat.observed_variables, eq.lhs.name)
            observed_defs[eq.lhs.name] = eq.rhs
        end
    end
    differentiated = Set(x[2] for x in state_eqs)
    solved = solved_unknowns(flat, inp.contributions, observed_defs)
    flat = with_guess_starts(flat, solved, inp.file)
    states = [k for k in keys(flat.state_variables) if k in differentiated || k in solved]
    shapes = Dict{String, Vector{String}}()
    for dict in (flat.state_variables, flat.parameters, flat.observed_variables), (k, v) in dict
        v.shape === nothing || isempty(v.shape) || (shapes[k] = String.(v.shape))
    end
    for k in keys(flat.lifted_shapes)
        haskey(shapes, k) || error("EarthSciAST's flatten recorded no shape for the lifted state $k (spec/plan.md §6.1.3)")
    end
    m = PlanModel(
        inp.file, flat, inp.contributions, states, Set(states), sort(states), collect(keys(flat.parameters)),
        collect(keys(flat.observed_variables)), shapes, sizes, Set(keys(flat.lifted_shapes)), state_eqs,
        observed_defs, observed_definitions(flat), reaction_system_paths(inp.file),
        forcing_info(inp.file, flat), Set{String}(), OperatorRefs(flat.template_registry),
        Any[], sort!(collect(solved)), Set{String}(), undeclared_axes(flat)
    )
    append!(m.residuals, build_residuals(m))
    check_initialization(m)
    return m
end

"""
    check_initialization(m)

§4 step 6: an initialization system (esm-spec §11.4.3) is planned only where
the initial-state document (§6.16), which holds no tendency and no algebraic
equation of the model, gives the starting values the specification means.
"""
function check_initialization(m::PlanModel)
    eqs = m.flat.initialization_equations
    isempty(eqs) && return nothing
    if !isempty(m.residuals)
        names = sort!(unique!(String.(copy(first(m.residuals).refs))))
        refuse(
            "unsupported_initialization", "/model",
            "the model has an initialization system (esm-spec §11.4.3) and an algebraic equation (over $(join(names, ", "))), which would be one of its equations; no derived document holds both"
        )
    end
    any(eq -> _reads_tendency(_ser(eq.lhs)) || _reads_tendency(_ser(eq.rhs)), eqs) && refuse(
        "unsupported_initialization", "/model",
        "an initialization equation reads a starting tendency ic(D(x)) (esm-spec §11.4.3), which no derived document holds whole"
    )
    return nothing
end

"""Whether a serialized expression reads a starting tendency `ic(D(x))`: an `ic` of anything but a name."""
function _reads_tendency(x)
    x isa AbstractVector && return any(_reads_tendency, x)
    x isa AbstractDict || return false
    get(x, "op", nothing) == "ic" && !(first(x["args"]) isa AbstractString) && return true
    return any(_reads_tendency, values(x))
end

"""
    lifted_ranges(m, eq_index, var) -> (output_idx, ranges)

The `faq` wrapper of a lifted state equation as §6.1.2 writes it in a derived
document: `output_idx` copied from the flattened equation's right-hand-side
`faq`, and `ranges` built, not copied, mapping the `d`-th name of
`output_idx` to `{"from": X_d}`, `X_d` the index set of dimension `d` of the
state's shape (§6.1.3). (Before EarthSciAST 0.8, Rust's `flatten` wrote the
interval `[1, 4]` where Julia's wrote `{"from": "cell"}`; building them keeps
the documents the same in both.)
"""
function lifted_ranges(m::PlanModel, ei::Int, var::AbstractString)
    rhs = m.flat.equations[ei].rhs
    O = String[String(x) for x in rhs.output_idx]
    shape = m.shapes[var]
    length(O) == length(shape) || error("lifted equation for $var: output_idx $O does not match its shape $shape")
    G = Dict{String, Any}(O[d] => Dict{String, Any}("from" => shape[d]) for d in eachindex(O))
    return O, G
end

"""The names (states, parameters, observeds) an expression references; `t` and index names are not names (§5.3)."""
referenced_names(m::PlanModel, e::ASTExpr) = sort!([n for n in EarthSciAST.free_variables(e) if is_name(m, n)])

"""
    names_outside_conditions(m, e) -> Vector{String}

The names `e` references outside the condition (first argument) of every
`ifelse`: those whose values can move `e` continuously. A name read only in a
condition gives `e` a piecewise-constant dependence, a switching surface
(spec/methods.md §16), whose derivative is zero on each side (§8.1 `non_empty`).
"""
function names_outside_conditions(m::PlanModel, e::ASTExpr)
    out = Set{String}()
    seen = IdDict{OpExpr, Nothing}()
    function walk(x)
        if x isa VarExpr
            push!(out, x.name)
        elseif x isa OpExpr
            haskey(seen, x) && return
            seen[x] = nothing
            if x.op == "ifelse"
                # Every child but the condition, by position: the arms, and
                # any other field. `child_exprs` lists `args` first. (By
                # position, since an arm equal to the condition, as in
                # `ifelse(s, s, 0)`, is `===` to it.)
                for (j, c) in enumerate(EarthSciAST.child_exprs(x))
                    (j == 1 && !isempty(x.args)) || walk(c)
                end
            else
                foreach(walk, EarthSciAST.child_exprs(x))
            end
        end
        return
    end
    walk(e)
    # Names bound inside the expression (faq indices) are not names of the model.
    return sort!([n for n in out if is_name(m, n)])
end

"""A component path: the name without its last dot-separated segment (§5.1.2)."""
function component_of(name::AbstractString)
    i = findlast('.', name)
    return i === nothing ? "" : name[1:prevind(name, i)]
end

"""
    with_held(m, held) -> PlanModel

The model as an operator with the held observeds `held` sees it
(spec/plan.md §5.4.1, D165): their definitions are dropped, so no closure
over observeds follows them, and the derived documents built from it declare
each as a state with the zero right-hand side in place of its definition.
Its states, shapes and DOFs are the model's: a held observed is not a state
of the plan.
"""
function with_held(m::PlanModel, held)
    h = Set{String}(held)
    defs = Dict{String, ASTExpr}(k => v for (k, v) in m.observed_defs if !(k in h))
    rhs = Dict{String, Vector{ASTExpr}}(k => v for (k, v) in m.observed_rhs if !(k in h))
    return PlanModel(
        m.file, m.flat, m.contributions, m.states, m.state_set, m.canonical, m.params, m.observeds, m.shapes,
        m.sizes, m.lifted, m.state_eqs, defs, rhs, m.reaction_systems, m.forcing, m.used_forcing, m.operators,
        m.residuals, m.solved, h, m.undeclared_axes
    )
end
