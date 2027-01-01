# The planner's driver (spec/plan.md §4 "Order of refusals"): read the
# inputs, run passes 1–4, check and resolve the schedule and the settings,
# resolve strategies, and assemble plan.json.

"""
    PlanContext

The state of one planning run, passed to the passes and to the
[`PlanBackend`](@ref).
"""
mutable struct PlanContext
    inputs::PlanInputs
    config::AbstractDict
    schedule::Union{AbstractDict, AbstractString}
    model::PlanModel
    backend::PlanBackend
    axes::Axes
    time::Tuple{Float64, Float64}
    terms::Vector{Term}
    ops::Dict{String, PlanOperator}
    # §5.1.5 (D132): the map operators' plan entries, and every observed step
    # limit (§6.8), in code-point order.
    maps::Dict{String, Dict{String, Any}}
    limits::Vector{String}
    # §5.4.1 (D165): each operator's held observeds, for those that have
    # some, and the model as each such operator sees it ([`with_held`](@ref)).
    held::Dict{String, Vector{String}}
    held_models::Dict{String, PlanModel}
    split_samples::Dict{String, Dict{String, Vector{String}}}
    # D196: each operator's terms as pass 2 gave them on the model as written
    # (no observed held), which the coupling test of a grouped subcycle reads;
    # and the paths of the leaves inside a subcycle with group or tolerance.
    pass2_terms::Dict{String, Vector{Term}}
    grouped_leaves::Set{String}
    # §5.9.8 (D200): the mapped algebraic operators' plan entries; they are
    # not in `ops`.
    mapped::Dict{String, Dict{String, Any}}
end

"""The model as operator `name` sees it: with its held observeds as states (§5.4.1), or the model itself."""
op_model(ctx, name::AbstractString) = get(ctx.held_models, name, ctx.model)

"""
    plan_context(inp, backend; tspan=nothing) -> PlanContext

§4 step 8 for the inputs `inp`: the planner's model (lifted shapes,
§6.1.3), then the axes and the time interval, in a context with no terms or
operators yet.
"""
function plan_context(inp::PlanInputs, backend::PlanBackend; tspan = nothing)
    m = plan_model(inp)
    axes = resolve_axes(m, inp.config)
    time = resolve_time(m, inp.config; tspan)
    return PlanContext(
        inp, inp.config, inp.config["schedule"], m, backend, axes, time, Term[], Dict{String, PlanOperator}(),
        Dict{String, Dict{String, Any}}(), String[], Dict{String, Vector{String}}(), Dict{String, PlanModel}(), Dict{String, Dict{String, Vector{String}}}(),
        Dict{String, Vector{Term}}(), Set{String}(), Dict{String, Dict{String, Any}}()
    )
end

"""
    PlanDraft

Everything a plan holds, as the planner computed it. `structure`, the
derived documents and `validation` come from the backend; with a backend
that cannot give them, such as [`PendingBackend`](@ref), they are absent and
[`plan_dict`](@ref) raises [`PlannerStageError`](@ref).
"""
struct PlanDraft
    ctx::PlanContext
    stiffness::Dict{String, Tuple{Symbol, String}}
    schedule::Dict{String, Any}
    step::Dict{String, Any}
    output::Union{Nothing, Dict{String, Any}}
    restart::Union{Nothing, Dict{String, Any}}
    partition::Dict{String, Any}
    precision::Dict{String, Any}
    derived::Union{Nothing, Tuple{AbstractDict, AbstractVector}}
    gradient_output::Union{Nothing, Dict{String, Any}}
end

"""
    plan(config_path; tspan=nothing, validate=nothing, backend=DiffBackend()) -> draft

Plan the run config at `config_path` (spec/plan.md): read and flatten its
model, run passes 1–4, check and resolve the schedule and the settings, and
resolve strategies, then derive the documents and validate them.
`tspan` is the caller's run interval (§7.2), a pair of numbers or of RFC
3339 UTC timestamps. `validate = "full"` adds the numerical checks of the
bands against ForwardDiff, `band_model` and `time_band_model`, to the
structural ones (§8.1, D188); their outcome goes to `plan.report.json`.
`validate = "structural"` is the default ([`DiffBackend`](@ref)'s own
`validate` when not given). A refusal is a [`PlannerRefusal`](@ref); a part of the
plan that needs EarthSciASTDiff, with a backend that cannot give it (a test
backend), is a [`PlannerStageError`](@ref). Write the result with
[`write_plan`](@ref).
"""
function plan(config_path::AbstractString; tspan = nothing, validate::Union{Nothing, AbstractString} = nothing, backend::PlanBackend = DiffBackend())
    validate === nothing || (validate = check_validate(validate))
    inp = read_inputs(config_path)                       # §4 steps 1–5
    written = name_instances!(inp.config, inp.flat.metadata.placeholder_instances)
    return at_written(() -> _plan(inp, backend; tspan, validate), written)
end

function _plan(inp::PlanInputs, backend::PlanBackend; tspan, validate)
    check_scope(inp.flat, inp.file)                      # step 6
    check_reserved_names(inp.file)                       # step 7
    ctx = plan_context(inp, backend; tspan)              # step 8: lifted shapes (§6.1.3), then axes and time
    m, config, axes = ctx.model, ctx.config, ctx.axes
    # Passes 1 and 2, interleaved (§4 "Order of refusals", D81): terms and
    # owners, each term's locality, selection, then operator classes.
    ctx.terms = build_terms(m; inline = String[String(x) for x in get(config, "inline", String[])])  # D144
    mark_used_forcing!(m, ctx.terms)                     # §4.1
    union!(m.used_forcing, limit_forcing(m, config))
    union!(m.used_forcing, map_forcing(m, config))        # D193
    term_localities!(ctx, ctx.terms)
    ctx.maps = map_operators(m, config)                  # §5.1.5, before selection's refusals
    ctx.ops = select_operators(m, ctx.terms, config)
    opnames = sort!([k for (k, op) in ctx.ops if !is_algebraic(op)])
    for o in opnames
        operator_locality!(ctx.ops[o], axes)
    end
    for o in opnames                                   # pass 3
        dof_sets!(m, ctx.ops[o])
    end
    check_forcing_scale(m)                             # §4.1, after pass 3
    check_sampling_scale(m, config)                    # §5.5.1, D152
    # §7.1: the schedule's tree, as the operators' localities give it.
    sched = config["schedule"]
    splitting = m.file.solver === nothing ? nothing : m.file.solver.splitting
    ctx.schedule = sched == "auto" ? auto_schedule(ctx.ops, splitting) : sched
    root = build_snode(ctx.schedule, "root", "/schedule", sched == "auto")
    # §5.4.1 (D165): each operator's held observeds, then, for an operator
    # that has some, its terms' band lists, locality and DOF sets again on
    # the model as it sees it.
    # Preserve this tree when holds narrow a leaf's locality. Regrouping
    # operators could put an observed back in the leaf that holds it.
    ctx.held = held_inputs(ctx, root)
    # D212: each subcycle's located regimes, after its held ones.
    check_locate(ctx, root)
    for o in opnames
        ctx.pass2_terms[o] = ctx.ops[o].terms
    end
    ctx.grouped_leaves = grouped_leaves(root)
    for o in sort!(collect(keys(ctx.held)))
        ctx.held_models[o] = with_held(m, ctx.held[o])
        with_op_model(() -> held_terms!(ctx, ctx.ops[o], Set(ctx.held[o])), ctx, o)
    end
    fonly = frozen_only(root)                          # D151, D195
    for o in opnames                                   # pass 4
        ctx.ops[o].structure = with_op_model(() -> operator_structure(backend, ctx, ctx.ops[o], o in fonly), ctx, o)
    end
    check_schedule(ctx, root)
    # §5.9.8 (D200): a mapped operator is not solved; it leaves the operators
    # and keeps only its plan entry.
    for (o, list) in mapped_operators(config)
        op = pop!(ctx.ops, o)
        ctx.mapped[o] = Dict{String, Any}(
            "kind" => "mapped", "mapped" => Any[sort(list)...],
            "residuals" => Any[Dict{String, Any}("id" => r.id, "origin" => r.origin) for r in op.residuals]
        )
    end
    # §5.9: the pairing of each solving node, the algebraic operators' passes
    # 2–4 on their residual documents, rule 18's sign check.
    algebraic_structure!(ctx, root)
    # §7.3–§7.6.
    step = resolve_step(m, config)
    output = resolve_plan_output(ctx)
    restart = resolve_plan_restart(ctx)
    partition = resolve_partition(ctx, root)
    precision, psources = resolve_precision(ctx, root)
    haskey(config, "adjoint") && check_adjoint(ctx, root)
    gradient_output = resolve_gradient_output(ctx)
    # §5.5: stiffness and strategies.
    Δ = reference_steps(ctx, root)
    stiff = operator_stiffness!(ctx, root, Δ)
    schedule = resolve_tree(ctx, root, stiff)
    # D213: the states each error-controlled integration leaves out of its
    # error norm, the run's pure outputs.
    outputs = pure_outputs(ctx, root)
    isempty(outputs) || mark_uncontrolled!(ctx, root, schedule, outputs)
    for n in allnodes(root)
        is_leaflike(n) && get(n.spec, "alg", "auto") == "auto" || continue
        check_rosenbrock_precision(n, _resolved_alg(schedule, n.id), precision[n.id], psources[n.id])
    end
    # §6: derived documents (§6.7's time-derivative documents for the
    # operators Rosenbrock leaves advance), then §8 validation.
    derived = if backend isa DiffBackend && validate !== nothing
        derived_and_validation(backend, ctx, schedule; validate)
    else
        derived_and_validation(backend, ctx, schedule)
    end
    # The planner's optimization passes (spec/run-config.md §7.6), after
    # validation, which checked the documents as §6.1–§6.11 write them, in
    # PLANNER_PASSES's order: §6.14 (D262) the handed-on observeds, §6.13
    # (D251) the solve-invariant observeds, then §6.12 (D250) the kept
    # observeds.
    if derived !== nothing && backend isa DiffBackend
        for (_, pass!) in PLANNER_PASSES
            pass!(backend, ctx, derived[1], schedule, step)
        end
        # §6.16: the initial-state document. The passes do not rewrite it: a
        # runtime builds it once, before the first step.
        doc = initial_state_document(m)
        if doc !== nothing
            d = DerivedDocument(doc)
            backend.observed_docs[INITIAL_STATE_DOCUMENT] = d
            derived[1][INITIAL_STATE_DOCUMENT] =
                Dict{String, Any}("kind" => "initial_state", "sha256" => bytes2hex(sha256(Vector{UInt8}(d.bytes))))
        end
    end
    return PlanDraft(ctx, stiff, schedule, step, output, restart, partition, precision, derived, gradient_output)
end

"""
    with_op_model(f, ctx, name)

`f()` with `ctx.model` the model as operator `name` sees it
([`op_model`](@ref)), restored afterwards.
"""
function with_op_model(f, ctx, name::AbstractString)
    haskey(ctx.held_models, name) || return f()
    saved = ctx.model
    ctx.model = ctx.held_models[name]
    try
        return f()
    finally
        ctx.model = saved
    end
end

"""
    held_terms!(ctx, op, held)

§5.4.1 for an operator with the held observeds `held`, with `ctx.model` the
model as it sees it: each term's band list and argument bands again, bands
into a held observed dropped (a constant of the step, not a coupling), kept
on copies of the terms as the pattern pass 4 reads; the operator's class and
radius from them, as §5.2.4 combines the terms'; and its `reads` (§5.3). The
terms' own localities, which selection read, are unchanged.
"""
function held_terms!(ctx, op::PlanOperator, held::Set{String})
    m, axes = ctx.model, ctx.axes
    tb = all_term_bands(ctx.backend, ctx, op.terms)
    ab = all_argument_bands(ctx.backend, ctx, op.terms)
    terms = Term[]
    locs = Tuple{Symbol, Any}[]
    for (k, t) in enumerate(op.terms)
        bands = BandEntry[x for x in vcat(tb[k], ab[k]) if !(x.col in held)]
        push!(terms, Term(t.variable, t.contribution, t.summand, t.expr, t.origins, t.provenance, t.owner, t.lifted, t.equation, t.refs, t.locality, t.radius, bands))
        push!(locs, classify_bands(bands, m.shapes, axes, m.sizes))
    end
    op.terms = terms
    op.locality = reduce(coarser, (l for (l, _) in locs))
    op.radius = nothing
    if op.locality === :stencil
        op.radius = Dict{String, Tuple{Int, Int}}(X => (0, 0) for X in axes.horizontal)
        for (l, r) in locs
            l === :stencil || continue
            for (X, (lo, up)) in r
                L, U = op.radius[X]
                op.radius[X] = (max(L, lo), max(U, up))
            end
        end
    end
    dof_sets!(m, op)
    return op
end

"""
    op_depends_on_t(ctx, o) -> Bool

Operator `o`'s `structure.depends_on_t` as pass 4 wrote it (§5.4), the value
`plan.json` carries, so the strategies and the check above decide from what
the plan says. Only a test backend gives no structure, or one without the
key; then it is computed from the model as `DiffBackend` computes it.
"""
function op_depends_on_t(ctx, o)
    s = ctx.ops[o].structure
    return s === nothing || !haskey(s, "depends_on_t") ? depends_on_t(ctx.model, ctx.ops[o]) : s["depends_on_t"] === true
end

function _resolved_alg(tree, id)
    tree["id"] == id && haskey(tree, "alg") && return tree["alg"]
    for k in ("sequence", "strang"), c in get(tree, k, Any[])
        a = _resolved_alg(c, id)
        a === nothing || return a
    end
    for k in ("subcycle", "every")
        haskey(tree, k) || continue
        a = _resolved_alg(tree[k], id)
        a === nothing || return a
    end
    return nothing
end

"""§4 step 7 (§6.1.4): a top-level component named `JacobianEval` or `FrozenEval` is refused, since the derived documents use those names."""
function check_reserved_names(file::EarthSciAST.EsmFile)
    for n in (PROBE_COMPONENT, FROZEN_COMPONENT), d in (file.models, file.reaction_systems)
        d !== nothing && haskey(d, n) && refuse(
            "reserved_component_name", "/model",
            "the model has a top-level component named $n, which the derived documents reserve (spec/plan.md §6.1.4)"
        )
    end
    return
end

function operator_forcing_reads(m, op, held)
    names = held === nothing ? op.reads : union(op.reads, observed_closure(m, held))
    return forcing_among(m, names)
end

"""The plan's object for an operator (§3, §5)."""
function operator_json(m::PlanModel, op::PlanOperator, stiff, held = nothing)
    op.structure === nothing && throw(PlannerStageError("operator $(op.name)'s structure (§5.4) needs EarthSciASTDiff"))
    if is_algebraic(op)
        d = Dict{String, Any}(
            "kind" => "algebraic", "locality" => locality_json(op), "writes" => op.writes, "reads" => op.reads,
            "residuals" => Any[Dict{String, Any}("id" => r.id, "origin" => r.origin, "unknown" => z) for (r, z) in zip(op.residuals, op.pairing)],
            "structure" => op.structure
        )
        f = forcing_among(m, op.reads)
        isempty(f) || (d["forcing"] = f)
        bj = bounds_json(m, op)
        bj === nothing || (d["bounds"] = bj)
        # §6.5: the frozen observeds, in order (D125).
        isempty(op.frozen) || (d["frozen"] = Any[op.frozen...])
        # D245: the frozen residual document also gives G.
        (!isempty(op.frozen) && op.frozen_gives_residual) && (d["frozen_gives_residual"] = true)
        return d
    end
    d = Dict{String, Any}(
        "kind" => "rhs",
        "locality" => locality_json(op),
        "writes" => op.writes,
        "reads" => op.reads,
        "terms" => Any[term_json(t) for t in op.terms],
        "structure" => op.structure,
        "stiffness" => Dict{String, Any}("class" => String(stiff[1]), "source" => stiff[2])
    )
    # §5.4.1 (D165): the held observeds, in order.
    held === nothing || (d["held"] = Any[held...])
    f = operator_forcing_reads(m, op, held)
    isempty(f) || (d["forcing"] = f)               # §5.3
    return d
end

"""The plan's `forcing` (§3): each used data-fed parameter's shape, source, file variable, cadence and records per sample; `nothing` when there is none."""
function forcing_json(m::PlanModel)
    names = used_forcing(m)
    isempty(names) && return nothing
    return Dict{String, Any}(
        n => Dict{String, Any}(
            "shape" => Any[m.forcing[n].shape...], "source" => m.forcing[n].source,
            "file_variable" => m.forcing[n].file_variable, "cadence" => m.forcing[n].cadence,
            "records_per_sample" => m.forcing[n].records_per_sample
        ) for n in names
    )
end

"""
    plan_dict(draft) -> Dict

The whole `plan.json` object (spec/plan.md §3) of a [`plan`](@ref) draft.
"""
function plan_dict(d::PlanDraft)
    ctx = d.ctx
    d.derived === nothing && throw(PlannerStageError("the derived documents (§6) and validation (§8) need EarthSciASTDiff"))
    derived, validation = d.derived
    out = Dict{String, Any}(
        "esm_integrator" => string(SPEC_VERSION),
        "inputs" => inputs_json(ctx.inputs),
        "time" => Dict{String, Any}("start" => ctx.time[1], "end" => ctx.time[2]),
        "operators" => merge(
            Dict{String, Any}(n => operator_json(ctx.model, op, get(d.stiffness, n, nothing), get(ctx.held, n, nothing)) for (n, op) in ctx.ops),
            Dict{String, Any}(n => e for (n, e) in ctx.maps),
            Dict{String, Any}(n => e for (n, e) in ctx.mapped)
        ),
        "schedule" => d.schedule,
        "step" => d.step,
        "partition" => d.partition,
        "precision" => d.precision,
        "derived" => derived,
        "validation" => validation
    )
    # The stepper (run-config §7.5, D202), copied when the run config names one.
    haskey(ctx.config, "backend") && (out["backend"] = ctx.config["backend"])
    # §6.12 (D250): the kept observeds.
    ctx.backend isa DiffBackend && ctx.backend.kept !== nothing && (out["kept"] = Any[ctx.backend.kept...])
    # §6.14 (D262): the handed-on observeds' spans.
    ctx.backend isa DiffBackend && ctx.backend.handed !== nothing && (out["handed"] = ctx.backend.handed)
    # §6.13 (D251): each solved operator's invariant observeds.
    if ctx.backend isa DiffBackend
        for (o, names) in ctx.backend.invariant
            out["operators"][o]["invariant"] = Any[names...]
        end
    end
    for (name, samples) in ctx.split_samples
        merge!(out["operators"][name], samples)
    end
    # §6.5: a picard operator's frozen Jacobian band list.
    if ctx.backend isa DiffBackend
        for (n, fb) in ctx.backend.frozen_bands
            out["operators"][n]["frozen_bands"] = Any[fb...]
        end
        # §6.6: the parameter products' inputs and outputs (D127).
        for (n, (_, ios)) in ctx.backend.products, (k, io) in ios
            out["operators"][n][k] = io
        end
    end
    d.output === nothing || (out["output"] = d.output)
    d.restart === nothing || (out["restart"] = d.restart)
    fj = forcing_json(ctx.model)
    fj === nothing || (out["forcing"] = fj)
    haskey(ctx.config, "adjoint") && (out["checkpoint_schedule"] = Dict{String, Any}("kind" => "all", "macro_steps" => 0))
    d.gradient_output === nothing || (out["gradient_output"] = d.gradient_output)
    # §6.15 (D287): the initial condition's products.
    ctx.backend isa DiffBackend && ctx.backend.initial_condition !== nothing && (out["initial_condition"] = ctx.backend.initial_condition)
    return out
end

"""
    plan_json(draft) -> String

`plan.json`'s bytes: [`plan_dict`](@ref) as RFC 8785 canonical JSON (§2.1).
"""
plan_json(d::PlanDraft) = jcs(plan_dict(d))

"""
    write_plan(draft, dir; bandvalues = false)

Write the plan directory (spec/plan.md §1): `plan.json`, `derived/*.esm` and
`plan.report.json`, and with `bandvalues = true` the conformance band-value
files `validation/<operator>.bandvalues.json` (§8.2). Needs a
[`DiffBackend`](@ref) draft. The planner's own outputs already in `dir`
(`plan.json`, `plan.report.json`, and the `derived/` and `validation/`
directories) are removed first, so no file of an earlier plan survives;
anything else in `dir` is left alone.
"""
function write_plan(d::PlanDraft, dir::AbstractString; bandvalues::Bool = false)
    return _write_plan_files(dir, _plan_output_files(d; bandvalues); bandvalues)
end

# Serialize once so a cache entry holds this draft's files even when another
# process writes to the same plan directory before the cache is stored.
function _plan_output_files(d::PlanDraft; bandvalues::Bool)
    b = d.ctx.backend
    b isa DiffBackend || throw(PlannerStageError("writing a plan needs the derived documents' bytes (DiffBackend)"))
    files = derived_files(b)
    files["plan.json"] = plan_json(d)
    files["plan.report.json"] = EarthSciASTDiff.stable_json(plan_report(b, d.ctx))
    if bandvalues
        for (o, v) in b.bandvalues
            files["validation/$o.bandvalues.json"] = EarthSciASTDiff.stable_json(bandvalues_json(b, d.ctx, v))
        end
    end
    return files
end

"""`plan.report.json` (§1): the planner, the upstream versions it was built with, and the measured errors behind the validation checks. Its format is not specified."""
function plan_report(b::DiffBackend, ctx)
    vers(m) = string(pkgversion(m))
    return Dict{String, Any}(
        "planner" => Dict{String, Any}("name" => "EarthSciIntegrator.jl", "version" => vers(@__MODULE__)),
        "upstream" => Dict{String, Any}(
            "EarthSciAST" => vers(EarthSciAST), "EarthSciASTDiff" => vers(EarthSciASTDiff),
            "ForwardDiff" => vers(ForwardDiff)
        ),
        "measured" => b.report,
        # §5.2.1: the same list, in the same order, in every planner's report.
        "warnings" => [face_set_warnings(ctx.model, ctx.axes); unshaped_argument_warnings(ctx.model, ctx.terms)]
    )
end
