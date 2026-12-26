# Reading the inputs (spec/plan.md §4 steps 1–6): the run config, the model,
# its load and flatten with EarthSciAST, and the M2 scope.

"""
    PlanInputs

What §4 steps 1–5 read: the run config (parsed, with its bytes for the hash
of §7.7), the model as loaded and as flattened, and the flattened
equations' contributions.
"""
struct PlanInputs
    config_path::String
    config_bytes::Vector{UInt8}
    config::AbstractDict
    model_path::String            # absolute
    model_bytes::Vector{UInt8}
    file::EarthSciAST.EsmFile
    flat::EarthSciAST.FlattenedSystem
    contributions::Vector{Vector{EarthSciAST.Contribution}}
end

# ---------------------------------------------------------------------------
# solver.external (§4 step 4): the run config's own location written as
# esm-spec §2.2.6 writes a file location.

"""Dot segments removed from an absolute path (RFC 3986 §5.2.4), lexically."""
function _remove_dot_segments(path::AbstractString)
    input = String(path)
    out = String[]
    # RFC 3986 §5.2.4 over '/'-separated segments of an absolute path.
    segs = split(input, '/')
    trailing = false
    for (i, s) in enumerate(segs)
        i == 1 && continue                    # the empty segment before the leading '/'
        last = i == length(segs)
        if s == "."
            trailing = last
        elseif s == ".."
            isempty(out) || pop!(out)
            trailing = last
        else
            push!(out, s)
            trailing = false
        end
    end
    return "/" * join(out, "/") * (trailing ? "/" : "")
end

"""`file://` and the absolute path, each UTF-8 byte outside `A-Za-z0-9-._~/:` written `%XX` (esm-spec §2.2.6)."""
function _file_location(abs_path::AbstractString)
    io = IOBuffer()
    print(io, "file://")
    for b in codeunits(String(abs_path))
        if (UInt8('A') <= b <= UInt8('Z')) || (UInt8('a') <= b <= UInt8('z')) ||
                (UInt8('0') <= b <= UInt8('9')) || b in codeunits("-._~/:")
            write(io, b)
        else
            print(io, '%', uppercase(string(b; base = 16, pad = 2)))
        end
    end
    return String(take!(io))
end

"""The run config's location as esm-spec §2.2.6 writes a file: lexical, never `realpath`."""
function run_config_location(path::AbstractString)
    p = replace(String(path), '\\' => '/')
    startswith(p, "/") || (p = replace(pwd(), '\\' => '/') * "/" * p)
    return _file_location(_remove_dot_segments(p))
end

# ---------------------------------------------------------------------------

_load_error_message(e) = sprint(showerror, e)

_is_parameter_map(e) = e isa EarthSciAST.CouplingVariableMap && e.transform == "param_to_var" && e.factor === nothing

function _explicit_forcing_shape_conflict(decls, from, to)
    source = EarthSciAST._resolve_declaration(decls, "", from)
    (source === nothing || source.kind === :species || !EarthSciAST._is_data_fed(source.decl)) && return false
    source_shape = source.decl.shape
    source_shape === nothing && return false
    target = EarthSciAST._resolve_declaration(decls, "", to)
    (target === nothing || target.kind === :species) && return false
    target_shape = target.decl.shape
    return target_shape !== nothing && !isempty(target_shape) && source_shape != target_shape
end

"""
Normalize chained parameter maps before flattening, preserving edge positions
and explicitly declared data-source shapes.
"""
function resolve_parameter_chains(file::EarthSciAST.EsmFile)
    entries = EarthSciAST.expand_coupling_imports(file)
    sources = Set{String}(e.from for e in entries if _is_parameter_map(e))
    any(e -> _is_parameter_map(e) && e.to in sources, entries) || return file
    decls = EarthSciAST._scoped_index(file)
    direct = Dict{String, Tuple{Int, String}}()
    last_named = Dict{String, Int}()
    mixed = Set{String}()
    for (i, e) in enumerate(entries)
        if e isa EarthSciAST.CouplingVariableMap && e.transform isa String
            last_named[e.to] = i
            e.transform == "param_to_var" || push!(mixed, e.to)
        end
        _is_parameter_map(e) || continue
        d = EarthSciAST._resolve_declaration(decls, "", e.to)
        d === nothing && continue
        parameter = d.kind === :parameter ||
            (d.kind === :variable && d.decl.type == EarthSciAST.ParameterVariable) ||
            (d.kind === :species && d.decl.constant === true)
        parameter || continue
        get!(direct, e.to, (i, e.from))
    end
    resolved = Dict{String, String}()
    for target in sort!(collect(keys(direct)))
        path = Set{String}()
        source = target
        while haskey(direct, source)
            if haskey(resolved, source)
                source = resolved[source]
                break
            end
            source in path && refuse(
                "model_flatten_failed", "/model", "cyclic param_to_var chain through $source has no surviving source"
            )
            push!(path, source)
            source = last(direct[source])
        end
        for name in path
            resolved[name] = source
        end
    end
    normalized = entries
    late = Dict{String, String}()
    for (i, e) in enumerate(entries)
        _is_parameter_map(e) && haskey(direct, e.to) || continue
        # EarthSciAST resolves mixed chains using the first binding.
        if !isempty(mixed)
            name = e.from
            while !(name in mixed) && haskey(direct, name)
                name = last(direct[name])
            end
            name in mixed && continue
        end
        if haskey(resolved, e.from) && _explicit_forcing_shape_conflict(decls, resolved[e.from], e.to)
            # A unit-scale named replacement substitutes the same value
            # without transferring the downstream target's shape.
            normalized === entries && (normalized = copy(entries))
            normalized[i] = EarthSciAST.CouplingVariableMap(
                e.from, e.to, "additive"; factor = 1.0, description = e.description, lifting = e.lifting
            )
            continue
        end
        from = e.from
        # Only bypass a name that an earlier edge removed and that no later
        # named map will rewrite. All other maps keep their written order.
        while haskey(direct, from)
            at, source = direct[from]
            (at < i && last_named[from] <= i) || break
            from = source
        end
        from == e.from && continue
        nonpointwise = e.lifting !== nothing && e.lifting != "pointwise"
        if nonpointwise
            # Keep the authored source for this map's lift mask.
            # A unit-scale conversion fixes the dangling reference without
            # re-promoting the already removed parameter or checking units.
            late[e.from] = resolved[e.from]
            continue
        end
        normalized === entries && (normalized = copy(entries))
        normalized[i] = EarthSciAST.CouplingVariableMap(from, e.to, e.transform; description = e.description, lifting = e.lifting)
    end
    if !isempty(late)
        normalized === entries && (normalized = copy(entries))
        for target in sort!(collect(keys(late)))
            push!(normalized, EarthSciAST.CouplingVariableMap(late[target], target, "conversion_factor"; factor = 1.0))
        end
    end
    return normalized === entries ? file : EarthSciAST.reconstruct(file; coupling = normalized)
end

"""
    check_run_config_passes(config)

Refuse a run config whose `passes` names one of EarthSciAST's optimization
passes (`run_config_invalid` at `/passes/<name>`): those are switched at run
time (spec/operator-interface.md §8.1, D249), and the message says so rather
than only that the schema has no such key. The run config's `passes` switch
the planner's passes ([`planner_passes`](@ref), spec/run-config.md §7.6).
"""
function check_run_config_passes(config)
    passes = get(config, "passes", nothing)
    passes isa AbstractDict || return nothing
    for name in keys(passes)
        any(p -> p.name == name, EarthSciAST.optimization_passes()) || continue
        refuse(
            "run_config_invalid", jptr("/passes", name),
            "`$name` is an optimization pass of EarthSciAST, not of the planner: switch it at run time with the " *
                "runtime's `passes` option (`plan_problem(dir; passes = \"$name=off\")`, spec/operator-interface.md " *
                "§8.1); the run config's `passes` switch the planner's passes: " * join(planner_passes(), ", ")
        )
    end
    return nothing
end

"""
    read_inputs(config_path) -> PlanInputs

spec/plan.md §4 steps 1–5, refusing with the step's code at its pointer.
"""
function read_inputs(config_path::AbstractString)
    # Step 1: the run config.
    bytes = read(config_path)
    config = try
        JSON.parse(String(copy(bytes)))
    catch e
        refuse("run_config_invalid", "", "the run config is not JSON: " * sprint(showerror, e))
    end
    config isa AbstractDict || refuse("run_config_invalid", "", "the run config is not a JSON object")
    check_run_config_passes(config)
    err = schema_errors(run_config_schema(), config)
    # The schema's failure is reported at the document root: which of a
    # oneOf's branches "the" error is in has no single answer.
    err === nothing || refuse("run_config_invalid", "", "the run config does not validate against run-config.schema.json: $err")
    v = config["esm_integrator"]
    VersionNumber(v) in (SPEC_VERSION, LIFTS_VERSION) ||
        refuse("version_unsupported", "/esm_integrator", "esm_integrator $v; this planner implements $SPEC_VERSION and $LIFTS_VERSION")
    get(config, "lifts", "written") == "recorded" &&
        refuse("unsupported_lift", "/lifts", "this planner does not plan recorded lifts yet (EarthSciML/EarthSciIntegrator#377); the Rust planner does")
    # Step 2: the model path.
    model = String(config["model"])
    startswith(model, "toy:") &&
        refuse("toy_model_not_plannable", "/model", "'$model' names a hand-written toy problem, which only the conformance harness runs")
    model_path = normpath(joinpath(dirname(abspath(config_path)), model))
    # Step 3: load.
    isfile(model_path) || refuse("model_load_failed", "/model", "no model file at $model_path")
    model_bytes = read(model_path)
    file = try
        EarthSciAST.load_path(model_path)
    catch e
        # A solver.time_span EarthSciAST rejects at load takes its rule-14
        # code (spec/plan.md §7.2).
        doc = try
            JSON.parse(String(copy(model_bytes)))
        catch
            nothing
        end
        r = model_span_refusal(doc)
        r === nothing || throw(r)
        refuse("model_load_failed", "/model", "EarthSciAST refused to load $model: " * _load_error_message(e))
    end
    # A validation failure is a load failure too (§4 step 3): EarthSciAST's
    # `validate` reports what `load_path` does not refuse, such as a data
    # source's temporal block without a start, as the Rust planner does.
    v = EarthSciAST.validate(file)
    v.is_valid || refuse(
        "model_load_failed", "/model",
        "the model does not validate: " * join(vcat([sprint(show, x) for x in v.schema_errors], [sprint(show, x) for x in v.structural_errors]), "; ")
    )
    # Step 4: solver.external.
    ext = try
        EarthSciAST.solver_external_location(file; base_path = dirname(model_path))
    catch e
        refuse("model_load_failed", "/model", "EarthSciAST refused the model's solver.external: " * _load_error_message(e))
    end
    if ext !== nothing
        mine = run_config_location(abspath(config_path))
        ext == mine || refuse(
            "solver_external_mismatch", "/model",
            "the model's solver.external resolves to $ext, not to this run config ($mine)"
        )
    end
    # Step 5: flatten (enums were lowered at load, EarthSciAST's own pass;
    # esm 2.0.0 has no table_lookup). Operator references are kept, never
    # expanded: they resolve against the merged registry `flatten` carries
    # (operator_refs.jl).
    flat = try
        EarthSciAST.flatten(resolve_parameter_chains(file))
    catch e
        e isa PlannerRefusal && rethrow()
        refuse("model_flatten_failed", "/model", "EarthSciAST refused to flatten $model: " * _load_error_message(e))
    end
    return PlanInputs(
        String(config_path), bytes, config, model_path, model_bytes, file, flat,
        EarthSciAST.equation_contributions(flat)
    )
end

"""
    check_scope(flat)

spec/plan.md §4 step 6: refuse, in this order, algebraic variables, events,
parameter update rules other than a data-fed parameter's single data rule,
a loader field naming no parameter, two records per sample from a source
that is not time-varying (`file`'s data sources, §4.1), and an index set that is not an
`interval` with an integer size.
"""
function check_scope(flat::EarthSciAST.FlattenedSystem, file::Union{Nothing, EarthSciAST.EsmFile} = nothing)
    (isempty(flat.continuous_events) && isempty(flat.discrete_events)) || refuse(
        "unsupported_event", "/model",
        "the flattened model has $(length(flat.continuous_events)) continuous and $(length(flat.discrete_events)) discrete events; " *
            "condition and map operators need U6 (M4b)"
    )
    # §4 step 6: at the parameter-update place, unsupported_crossing_update when
    # any parameter has a crossing rule (reported for the first such
    # parameter), else unsupported_parameter_update; algebraic equations and
    # events come first whatever the rules. A data-fed parameter (§4.1, one a
    # `loader_fields` entry names) may carry one `data` rule with `from`.
    fed = Set{String}(lf.name for lf in flat.loader_fields)
    kinds(v) = v.update === nothing ? String[] : [u.kind for u in v.update]
    allowed(name, v) = name in fed && v.update !== nothing && length(v.update) == 1 &&
        v.update[1].kind == "data" && v.update[1].from !== nothing
    updated = [(name, kinds(v)) for (name, v) in flat.parameters if !isempty(kinds(v)) && !allowed(name, v)]
    if !isempty(updated)
        i = something(findfirst(u -> "crossing" in u[2], updated), 1)
        name, ks = updated[i]
        code = "crossing" in ks ? "unsupported_crossing_update" : "unsupported_parameter_update"
        refuse(
            code, "/model",
            "parameter $name has update rules of kind $(join(ks, ", ")); only a data-fed parameter's single data rule is planned at M2 (D75, D87)"
        )
    end
    for lf in flat.loader_fields
        haskey(flat.parameters, lf.name) || refuse(
            "unsupported_forcing", "/model",
            "loader field $(lf.name) (source $(lf.subkey), file variable $(lf.var)) names no parameter of the flattened model (spec/plan.md §4.1)"
        )
    end
    # §4.1: two records per sample need a successor record, so a source whose
    # temporal block is not discrete cannot serve them (EarthSciAST refuses
    # the rest at load).
    for lf in flat.loader_fields
        lf.records_per_sample == 2 || continue
        src = data_source(file, lf.subkey)
        (src !== nothing && src.temporal !== nothing && !is_discrete(src)) || continue
        refuse(
            "forcing_records_invalid", "/model",
            "data-fed parameter $(lf.name) asks for two records per sample, but its source $(lf.subkey) " *
                "is not time-varying (its temporal block has no start, or neither frequency nor file_period), " *
                "so there is no successor record (spec/plan.md §4.1)"
        )
    end
    for (name, s) in flat.index_sets
        (s.kind == "interval" && s.size !== nothing) || refuse(
            "unsupported_index_set", "/model",
            "index set $name is a $(s.kind)$(s.size === nothing ? " without an integer size" : ""); M2 plans intervals only"
        )
    end
    return nothing
end
