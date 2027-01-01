# Runs of a loaded plan with other defaults (spec/operator-interface.md §8.2,
# D218, D265): the plan is loaded once, the array parameters its runs set read
# from run-time slots (every one, or those the host names), and each run takes
# its own initial states, scalar parameters and array parameters.

# The builder fills unset slots after evaluating the initial conditions.
# Keep their bits distinct from a computed NaN until request validation.
const SERVE_UNSET = reinterpret(Float64, 0x7ff8000000000001)

"""
    PlanServer

A plan loaded once for runs with other defaults (D218,
[`serve_plan`](@ref)): its run, its problem with the versioned array store,
the parameter vector, and what the initial state of a run with other
defaults is recomputed from (the first operator's right-hand-side
document, spec/operator-interface.md §8.2).
"""
mutable struct PlanServer
    run::Run
    pp::PlanProblem
    u0::Vector{Float64}
    p::Vector{Float64}
    dofs::Dict{String, Vector{Int}}
    pindex::Dict{String, Int}
    initial_path::String
    initial_flat::Any
    initial_json::Any
    # The initial document as loaded once, which a run's initial state is
    # built from with the run's values as parameter overrides.
    initial_input::Any
    projection_fired::Union{Nothing, Bool}
    # Broadcast seeds for states the loaded plan leaves without a value.
    unset_initial::Dict{String, Float64}
    # The names the `ic` equations read (`ic_read_names`), and whether one is
    # a data-fed parameter.
    ic_names::Set{String}
    ic_forcing::Bool
    # The `ic` equations as a program (`initial_program`), made when a run
    # first needs it: `missing` before, `nothing` when it could not be built.
    ic_program::Any
    array_defaults::Dict{String, Any}
    flat_array_defaults::Dict{String, Vector{Float64}}
    initial_seconds::Float64   # the last run's time to make its initial state
    # The array parameters the host named (D265), or `nothing`: every one.
    named::Union{Nothing, Set{String}}
end

"""
    PlanServer(dir; threads = 1, model = nothing, cache_root = nothing, url_overrides = Dict(), array_parameters = nothing, passes = nothing) -> PlanServer

Load the plan in `dir` with the array parameters its runs set in run-time
slots ([`build_plan_run`](@ref) with `array_parameters`), for
[`serve_run!`](@ref): every one a derived document reads, or with
`array_parameters` the names the host gives (D265), every other one baked
into the documents. They are held apart from the parameter vector, which
holds the scalars (and the elements of an array an increment feeds), in the
plan's array store, versioned, as the Rust runtime holds them. Initial states
of later runs use the same optimization pass switches as the loaded plan (D249).
The names form requires an EarthSciAST build that includes EarthSciAST#1103.
"""
function PlanServer(
        dir::AbstractString; threads::Integer = 1, model = nothing, cache_root = nothing,
        url_overrides = Dict{String, String}(), array_parameters = nothing, passes = nothing
    )
    named = array_parameters === nothing ? nothing : Set{String}(String(x) for x in array_parameters)
    run, pp = build_plan_run(
        dir; threads, model, cache_root, url_overrides, array_parameters = something(named, true), passes, initial_fill = SERVE_UNSET
    )
    run.planned_output === nothing || throw(UnsupportedError("serve mode does not support plans with Zarr output sinks"))
    plan = pp.plan
    names = schedule_operators(plan["schedule"])
    rel = if isempty(names)
        STATE_DOCUMENT
    else
        n = first(names)
        "derived/$n.$(get(plan["operators"][n], "kind", "rhs") == "algebraic" ? "residual" : "rhs").esm"
    end
    # §8.4.5: the initial-state document, of a plan that has one.
    haskey(plan["derived"], INITIAL_STATE_DOCUMENT) && (rel = INITIAL_STATE_DOCUMENT)
    path = joinpath(dir, rel)
    file = EarthSciAST.load_path(path)
    flat = EarthSciAST.flatten(file)
    ic_names = ic_read_names(flat)
    ic_forcing = pp.forcing !== nothing && any(in(ic_names), keys(plan["forcing"]))
    dofs = Dict{String, Vector{Int}}(x => d for (x, d) in pp.prob.variables)
    input, projection_fired = flat, nothing
    unset_initial = Dict{String, Float64}()
    if !isempty(ic_names) && !ic_forcing
        build_flat = flat
        if get(pp.builds.switches, "projection_pushdown", false)
            base = dirname(abspath(path))
            rewritten_file, rewritten = EarthSciAST._pushdown_input(file, nothing, Dict{String, Int}(), base)
            input = EarthSciAST._prepare_run(rewritten_file; base_path = base)
            projection_fired = rewritten !== nothing
            build_flat = input.flat
        end
        # A separate initialization system can set or read states after their
        # defaults are seeded. Let its build determine which values are missing.
        if isempty(build_flat.initialization_equations)
            ic_targets = Set(first.(build_flat.field_ics))
            for (n, v) in build_flat.state_variables
                v.default === nothing && !(n in ic_targets) && haskey(dofs, n) &&
                    all(i -> run.u0[i] === SERVE_UNSET, dofs[n]) && (unset_initial[n] = 0.0)
            end
        end
    end
    # In named mode, array elements in p can only be set by their array's name.
    pindex = Dict{String, Int}(x => i for (i, x) in enumerate(pp.prob.pnames) if named === nothing || !occursin('[', x))
    return PlanServer(
        run, pp, copy(run.u0), copy(run.p), dofs, pindex, path, flat, nothing, input, projection_fired, unset_initial, ic_names, ic_forcing, missing,
        Dict{String, Any}(), Dict{String, Vector{Float64}}(), 0.0, named
    )
end

"""
    flatten_default(value) -> (shape, elements)

A variable's value as a document's `default` writes it (a number, or arrays
nested with the first index outermost), flattened column-major (the first
index fastest), as the canonical layout orders an array's elements.
"""
function flatten_default(v)
    v isa Real && !(v isa Bool) && return Int[], Float64[v]
    v isa AbstractVector || throw(ConfigError("neither a number nor an array"))
    shape = Int[]
    at = v
    while at isa AbstractVector
        push!(shape, length(at))
        isempty(at) && break
        at = first(at)
    end
    out = Vector{Float64}(undef, prod(shape))
    isempty(out) || _flatten_into!(out, v, shape, 1, 0, 1) || _refuse_default(v, shape)
    return shape, out
end

# The elements of `x`, nested from index `d` on, into `out` from `offset` on,
# in one pass; false where `x` is ragged or holds anything but numbers.
function _flatten_into!(out, x, shape, d, offset, stride)::Bool
    (x isa AbstractVector && length(x) == shape[d]) || return false
    d == length(shape) && return _flatten_numbers!(out, x, offset, stride)
    for (i, y) in enumerate(x)
        _flatten_into!(out, y, shape, d + 1, offset + (i - 1) * stride, stride * shape[d]) || return false
    end
    return true
end

function _flatten_numbers!(out, x::AbstractVector, offset, stride)::Bool
    for (i, y) in enumerate(x)
        index = offset + (i - 1) * stride + 1
        # Store in each branch so Julia 1.10 at -O0 avoids boxing converted integers.
        if y isa Int
            out[index] = Float64(y)
        elseif y isa Float64
            out[index] = y
        else
            (y isa Real && !(y isa Bool)) || return false
            out[index] = Float64(y)::Float64
        end
    end
    return true
end

# The error of the first element, in column-major order, that is none.
function _refuse_default(v, shape)
    for I in CartesianIndices(Tuple(shape))
        x = v
        for (d, i) in enumerate(Tuple(I))
            (x isa AbstractVector && length(x) == shape[d]) || throw(ConfigError("a ragged array"))
            x = x[i]
        end
        (x isa Real && !(x isa Bool)) || throw(ConfigError("an array of other than numbers"))
    end
    return error("unreachable: no element of the array is refused")
end

function build_served_initial_problem(s::PlanServer, file; p = Dict{String, Any}(), u0 = nothing)
    projection_prepared = file isa EarthSciAST.PreparedRun
    # A caller supplying an edited document still needs the document pass.
    input = if projection_prepared || file isa EarthSciAST.FlattenedSystem || get(s.pp.builds.switches, "projection_pushdown", false)
        file
    else
        EarthSciAST.flatten(file)
    end
    return build_problem(
        s.pp.builds, input, s.run.tspan; fill = SERVE_UNSET, compiler = :native, program_build = true, p, u0,
        projection_prepared,
        runtime_array_parameters = runtime_arrays_for(s.pp.array_slots, s.initial_flat, nothing), note = false
    )
end

"""
    InitialProgram

The `ic` equations of a served plan's initial document as one program, which
a run evaluates at its own parameters: the right-hand side of the state in
slot `from[i]` is the initial value of the element `at[i]` of the layout.
`fixed` holds the scalar parameters the build folded, at their values there.
"""
struct InitialProgram{P, W}
    prog::P
    ws::W
    aux::Vector{Float64}
    names::Vector{String}
    p::Vector{Float64}
    fixed::Dict{String, Float64}
    from::Vector{Int}
    at::Vector{Int}
end

"""
Whether the right-hand side `e` of an `ic` equation is known to give every cell
of its state, of extents `extents`: a `faq` over a part of the cells does not.
A reference stands for its definition's body in `registry`.
"""
function gives_every_cell(e, extents, registry)
    e isa EarthSciAST.OpExpr || return true
    if e.op == APPLY_OPERATOR
        body = registry[e.name]["body"]
        # A body that is one name is a parameter: the value bound to it.
        body isa AbstractString && return gives_every_cell(get(e.bindings, body, nothing), extents, registry)
        return gives_every_cell(EarthSciAST.expression_from_json(body), extents, registry)
    end
    e.op == "faq" || return true
    e.filter === nothing || return false
    ranges = EarthSciAST._ranges_dict(e)
    return all(zip(EarthSciAST._output_idx_strings(e), extents)) do (idx, extent)
        r = get(ranges, idx, nothing)
        !(r isa AbstractVector) || r == [1, extent] || r == [1, 1, extent]
    end
end

"""
    initial_program(s::PlanServer) -> Union{Nothing, InitialProgram}

Each `ic` equation of the initial document as the derivative of its state,
with the definitions it reads and nothing else, built once for the plan. A
program computes with a parameter what a build computes with it folded in, bit
for bit, so its right-hand side is the initial state a build with the run's
values would give. `nothing` when a separate initialization system also sets
the initial state.
"""
function initial_program(s::PlanServer)
    flat = s.initial_input isa EarthSciAST.PreparedRun ? s.initial_input.flat : s.initial_input
    (flat isa EarthSciAST.FlattenedSystem && isempty(flat.initialization_equations)) || return nothing
    targets = Set{String}(first.(flat.field_ics))
    length(targets) == length(flat.field_ics) || return nothing
    defined = Set{String}(n for n in (defined_name(eq.lhs) for eq in flat.equations) if n !== nothing)
    all(n -> haskey(flat.state_variables, n) && haskey(s.dofs, n) && !(n in defined), targets) || return nothing
    equations = EarthSciAST.Equation[eq for eq in flat.equations if defined_name(eq.lhs) !== nothing]
    for (n, rhs) in flat.field_ics
        # A partial faq leaves the other cells at their seeds. A derivative
        # writes the whole state, so let the initialization build handle it.
        gives_every_cell(rhs, s.pp.layout.extents[n], flat.template_registry) || return nothing
        lhs = EarthSciAST.expression_from_json(Dict{String, Any}("op" => "D", "args" => Any[n], "wrt" => "t"))
        push!(equations, EarthSciAST.Equation(lhs, rhs))
    end
    system = live_definitions_flat(
        EarthSciAST.FlattenedSystem(
            flat; equations, field_ics = empty(flat.field_ics),
            state_variables = filter(kv -> first(kv) in targets || first(kv) in defined, flat.state_variables)
        )
    )
    prob = build_problem(
        s.pp.builds, system, s.run.tspan; fill = 0.0, compiler = :native, program_build = true,
        projection_prepared = true, runtime_array_parameters = runtime_arrays_for(s.pp.array_slots, system, nothing),
        note = false
    )
    from, at = Int[], Int[]
    for n in sort!(collect(targets))
        elements = s.pp.layout.names[s.dofs[n]]
        all(x -> haskey(prob.var_map, x), elements) || return nothing
        append!(from, (Int(prob.var_map[x]) for x in elements))
        append!(at, s.dofs[n])
    end
    length(from) == length(prob.u0) || return nothing
    prog = EarthSciAST.rhs_program(prob)
    names = String[x.name for x in EarthSciAST.parameters(prog)]
    p = EarthSciAST.parameter_vector(prog)
    classes = EarthSciAST.parameter_classes(prob)
    fixed = Dict{String, Float64}(n => p[i] for (i, n) in enumerate(names) if get(classes, n, :numeric) !== :numeric)
    records = problem_records(prob)
    s.projection_fired === nothing || (records = with_projection_record(records, s.projection_fired))
    note_build!(s.pp.builds, "initial state", records)
    return InitialProgram(
        prog, EarthSciAST.rhs_workspace(prog), zeros(EarthSciAST.tile_layout(prog).n_aux), names, p, fixed, from, at
    )
end

"""
    evaluate_initial(I::InitialProgram, buffers, ic_names, u0, t) -> Union{Nothing, Vector{Float64}}

The plan's initial state `u0` with its `ic` equations evaluated at the run's
`buffers` of flat values and start `t`; `nothing` when a value the equations read is one the
program does not take at a call.
"""
function evaluate_initial(I::InitialProgram, buffers, ic_names, u0, t)
    p = copy(I.p)
    fs = EarthSciAST.default_forcing_set(I.prog)
    bufs = collect(fs.bufs)
    slots = Dict{String, Int}(x.name => i for (i, x) in enumerate(EarthSciAST.forcing_slots(I.prog)))
    index = Dict{String, Int}(n => i for (i, n) in enumerate(I.names))
    for (n, x) in buffers
        n in ic_names || continue
        if haskey(slots, n)
            length(x) == length(bufs[slots[n]]) || return nothing
            bufs[slots[n]] = x
        elseif haskey(index, n) && length(x) == 1
            x[1] === get(I.fixed, n, x[1]) || return nothing
            p[index[n]] = x[1]
        else
            return nothing
        end
    end
    du = zeros(length(I.from))
    EarthSciAST.rhs!(du, I.prog, I.ws, zeros(length(du)), I.aux, p, t, EarthSciAST.forcing_set(I.prog, bufs))
    u = copy(u0)
    u[I.at] = du[I.from]
    return u
end

# The initial document with `defaults` as its variables' defaults, loaded again.
function edited_initial_file(s::PlanServer, defaults::AbstractDict)
    s.initial_json === nothing && (s.initial_json = JSON.parsefile(s.initial_path))
    doc = deepcopy(s.initial_json)
    for (name, value) in defaults
        segs = split(name, '.')
        node = get(doc["models"], segs[1], nothing)
        for x in segs[2:(end - 1)]
            node === nothing && break
            node = get(get(node, "subsystems", Dict()), x, nothing)
        end
        var = node === nothing ? nothing : get(get(node, "variables", Dict()), segs[end], nothing)
        var === nothing && continue
        (haskey(var, "default") || get(var, "type", "") in ("unknown", "state", "parameter")) && (var["default"] = value)
    end
    return EarthSciAST.load_string(JSON.json(doc); base_path = dirname(abspath(s.initial_path)))
end

"""
The initial state of a run with `defaults` (variable name => value, as a
document writes it), before the request's states in `given` are applied
(spec/operator-interface.md §8.2). When no IC dependency changes, copy the
loaded state. Otherwise, evaluate the IC equations at the run's parameters
with the program built for them once ([`initial_program`](@ref)). When it does
not take a value the equations read, such as a parameter that sizes an index
set, rebuild from the cached document with parameter overrides. A program that
fails ends the run: with the error of a rebuild, which names the equation, or
with one that names both outcomes if the rebuild succeeds. IC equations
can read parameters but cannot read states. When an IC equation reads data,
rebuild from the edited document with providers.
The IC dependencies are found when the plan is loaded.
"""
function initial_with_defaults(
        s::PlanServer, defaults::AbstractDict, given,
        buffers = Dict(n => last(flatten_default(v)) for (n, v) in defaults if n in s.ic_names)
    )
    if isempty(defaults) || !any(in(s.ic_names), keys(defaults))
        u = copy(s.u0)
        validate_serve_initial!(s, u, given)
        return u
    end
    if s.ic_forcing
        file = edited_initial_file(s, defaults)
        u = data_initial_state(file, s.pp.forcing, s.run.tspan, s.pp.layout, s.pp.builds; fill = SERVE_UNSET)
        validate_serve_initial!(s, u, given)
        return u
    end
    u = try
        s.ic_program === missing && (s.ic_program = initial_program(s))
        s.ic_program === nothing ? nothing : evaluate_initial(s.ic_program, buffers, s.ic_names, s.u0, s.run.tspan[1])
    catch e
        e isa InterruptException && rethrow()
        rebuild_initial(s, defaults, given)
        throw(
            ConfigError(
                "initial state: the program of the `ic` equations failed (" * sprint(showerror, e) *
                    "), but a build of $(basename(s.initial_path)) with the run's values gave a state; the run does not take it"
            )
        )
    end
    u === nothing && return rebuild_initial(s, defaults, given)
    validate_serve_initial!(s, u, given)
    return u
end

# The initial state of a build of the cached document with `defaults` as overrides.
function rebuild_initial(s::PlanServer, defaults::AbstractDict, given)
    p = Dict{String, Any}(String(n) => v for (n, v) in defaults if haskey(s.initial_flat.parameters, String(n)))
    # Seed uninitialized states before the build can refuse them. The
    # request's states are applied by serve_run! after the IC evaluation.
    u0 = isempty(s.unset_initial) ? nothing : s.unset_initial
    prob = build_served_initial_problem(s, s.initial_input; p, u0)
    u = initial_state_in_layout(prob.u0, prob.var_map, s.pp.layout) do n
        throw(ConfigError("$(basename(s.initial_path)) with the run's defaults has no state element $n"))
    end
    for n in keys(s.unset_initial)
        u[s.dofs[n]] .= SERVE_UNSET
    end
    validate_serve_initial!(s, u, given)
    records = problem_records(prob)
    s.projection_fired === nothing || (records = with_projection_record(records, s.projection_fired))
    note_build!(s.pp.builds, "initial state", records)
    return u
end

function validate_serve_initial!(s::PlanServer, u, given)
    all(isfinite, u) && return
    for (name, dofs) in s.dofs
        haskey(given, name) && continue
        for i in dofs
            isfinite(u[i]) && continue
            u[i] === SERVE_UNSET || throw(ConfigError("non-finite initial value for $(s.pp.layout.names[i])"))
            u[i] = NaN
        end
    end
    return nothing
end

"""
    serve_run!(s::PlanServer, values::AbstractDict) -> Run

Run the loaded plan once with `values` (variable name => value, a number or
arrays nested with the first index outermost, as a document's `default`) as
its variables' defaults (D218): each a state (its initial value), a scalar
parameter, or an array parameter a derived document reads. The initial state
is EarthSciAST's with those defaults ([`initial_with_defaults`](@ref)), the
scalar parameters are the plan's with the values given, and an array
parameter keeps the value last given, in this run and later ones, as the
Rust runtime's `ForcingTimeline::set_array_parameter`. The run gives the
results of the plan with its documents' defaults edited to the same values.
Throws a `RunFailure` with the recorded diagnostic if integration fails.
"""
function serve_run!(s::PlanServer, values::AbstractDict)
    run = s.run
    p = copy(s.p)
    arrays = Dict{String, Tuple{UnitRange{Int}, Vector{Float64}, Any}}()
    stored = Dict{String, Tuple{Vector{Float64}, Any}}()
    given = Dict{String, Vector{Float64}}()
    buffers = copy(s.flat_array_defaults)
    for (name, value) in values
        name = String(name)
        shape, x = try
            flatten_default(value)
        catch e
            e isa ConfigError || rethrow()
            throw(ConfigError("$name: $(e.msg)"))
        end
        buffers[name] = x
        if haskey(s.dofs, name)
            length(x) == length(s.dofs[name]) ||
                throw(ConfigError("$name: $(length(x)) values for $(length(s.dofs[name])) elements"))
            shape == s.pp.layout.extents[name] ||
                throw(ConfigError("$name: expected shape $(s.pp.layout.extents[name]), got $shape"))
            given[name] = x
        elseif haskey(s.pindex, name)
            length(x) == 1 || throw(ConfigError("$name: a scalar parameter given $(length(x)) values"))
            isempty(shape) || throw(ConfigError("$name: expected a scalar, got shape $shape"))
            i = s.pindex[name]
            if x[1] !== s.p[i]
                resolve_baked_defaults!(s.pp.baked_defaults, s.pp.pending_baked_defaults, run.tspan, name)
            end
            baked = get(s.pp.baked_defaults, name, nothing)
            (baked === nothing || x[1] === baked) ||
                throw(ConfigError("$name is baked into a compiled plan document at $baked and cannot be changed to $(x[1])"))
            p[i] = x[1]
        else
            extents = get(s.pp.array_extents, name, nothing)
            if s.named !== nothing && !(name in s.named)
                v = get(s.initial_flat.parameters, name, nothing)
                (extents !== nothing || (v !== nothing && _slot_candidate(v))) && throw(
                    ConfigError(
                        "$name is an array parameter the plan was not loaded to set: name it when loading the plan " *
                            "(`array_parameters`, `--array-parameters`) (D265)"
                    )
                )
            end
            extents === nothing && throw(ConfigError("$name is no state, scalar parameter or array parameter a document reads"))
            a = get(s.pp.arrays, name, nothing)
            r = a === nothing ? increment_range(s.pp.prob.pnames, name, length(x)) : nothing
            (a === nothing ? r === nothing : length(x) != length(a.values)) &&
                throw(ConfigError("$name: $(length(x)) values for an array parameter of another size"))
            shape == extents || throw(ConfigError("$name: expected shape $extents, got $shape"))
            if a === nothing
                p[r] = x
                arrays[name] = (r, x, deepcopy(value))
            else
                stored[name] = (x, deepcopy(value))
            end
        end
    end
    defaults = merge(s.array_defaults, Dict{String, Any}(String(k) => v for (k, v) in values))
    t0 = time()
    u = initial_with_defaults(s, defaults, given, buffers)
    s.initial_seconds = time() - t0
    for (name, x) in given
        u[s.dofs[name]] = x
    end
    # The stored arrays take the request's values for the held values below
    # and the run; they are given back their own if initialization fails.
    before = Dict{String, Tuple{Vector{Float64}, UInt64}}(n => (s.pp.arrays[n].values, s.pp.arrays[n].version) for n in keys(stored))
    arrays_changed = false
    try
        for (name, (x, _)) in stored
            arrays_changed |= set_array!(s.pp.arrays[name], x)
        end
        # A held operator's held values at the run's start (§5.4.1).
        for op in values_of_held(s.pp.prob)
            op.held.initial = held_values(op.held, u, p, run.tspan[1])
        end
    catch
        for (name, (vals, version)) in before
            a = s.pp.arrays[name]
            a.values, a.version = vals, version
        end
        rethrow()
    end
    if arrays_changed
        # Stored arrays are outside the band cache's parameter key. Reset
        # the shared caches and their group-thread entries between runs.
        for op in Base.values(s.pp.prob.operators)
            op isa PlannedOperator || continue
            op.cache.valid = false
            for cache in op.cache.threads
                cache.valid = false
            end
        end
    end
    # Retain array overrides only after initialization succeeds.
    for (name, (r, x, value)) in arrays
        s.p[r] = x
        s.array_defaults[name] = value
        s.flat_array_defaults[name] = x
    end
    for (name, (_, value)) in stored
        s.array_defaults[name] = value
        s.flat_array_defaults[name] = s.pp.arrays[name].values
    end
    run.u0 = u
    run.p = p
    return require_run_success(forward!(run))
end

values_of_held(prob) = [op for op in values(prob.operators) if op isa PlannedOperator && op.held !== nothing]

function require_run_success(run::Run)
    run.retcode == "Success" || throw(RunFailure(run.retcode, run.failure))
    return run
end

"""
    write_states_json(path, run)

Every state of `run`'s problem at every output time of its last forward run, `{"t": [...], "states": {name: [[...], ...]}}`,
each state's elements column-major, as the Rust runtime's `run_plan --json`
writes them; a value that is not finite is written as `null`.
"""
function write_states_json(path::AbstractString, run::Run)
    fin(x) = isfinite(x) ? x : nothing
    outputs = run.outputs
    states = OrderedDict{String, Any}()
    for (name, dofs) in sort(run.prob.variables; by = first)
        states[name] = [[fin(u[j]) for j in dofs] for (_, u) in outputs]
    end
    open(path, "w") do io
        JSON.json(io, OrderedDict("t" => [t for (t, _) in outputs], "states" => states))
    end
    return nothing
end

"""
    serve_plan(dir; input = stdin, output = stdout, diagnostics = stderr, threads = 1, model = nothing, cache_root = nothing, url_overrides = Dict(), array_parameters = nothing, passes = nothing, pass_summary = false)

Load the plan in `dir` once and run it once per line of `input` (D218), as
the Rust runtime's `run_plan --serve`: each line a JSON object `{"values":
{name: value, ...}, "json": <file>}`, run by [`serve_run!`](@ref). Every state
at every output time goes to the `json` file, when given, and one JSON line
`{"ok": true, "seconds": s}` or `{"ok": false, "error": "..."}` answers each
request on `output`. The load time and each run's times go to
`diagnostics`. Plans with Zarr output sinks cannot be served because the
destinations are fixed across requests. `array_parameters`, the names of the
array parameters the requests set (D265), bakes every other one into the
documents; a request that sets another is refused, naming it.

`passes` is [`plan_problem`](@ref)'s (D249): after the load,
`diagnostics` gets the switches, whether the run is a
measuring run, and with `pass_summary = true` the summary of the passes
([`report_passes`](@ref)).
"""
function serve_plan(
        dir::AbstractString; input::IO = stdin, output::IO = stdout, diagnostics::IO = stderr,
        threads::Integer = 1, model = nothing, cache_root = nothing, url_overrides = Dict{String, String}(),
        array_parameters = nothing, passes = nothing, pass_summary::Bool = false
    )
    t0 = time()
    s = PlanServer(dir; threads, model, cache_root, url_overrides, array_parameters, passes)
    println(diagnostics, "load ", round(time() - t0; digits = 2), " s")
    report_passes(diagnostics, s.pp; summary = pass_summary)
    flush(diagnostics)
    for line in eachline(input)
        isempty(strip(line)) && continue
        t = time()
        answer = try
            req = JSON.parse(line)
            req isa AbstractDict || throw(ConfigError("request: not a JSON object"))
            serve_run!(s, get(req, "values", Dict{String, Any}()))
            tr = time() - t
            json = get(req, "json", nothing)
            json === nothing || write_states_json(String(json), s.run)
            ti = s.initial_seconds
            println(diagnostics, "initial state ", round(ti; digits = 2), " s, run ", round(tr - ti; digits = 2), " s")
            OrderedDict("ok" => true, "seconds" => time() - t)
        catch e
            e isa InterruptException && rethrow()
            OrderedDict("ok" => false, "error" => sprint(showerror, e))
        end
        println(output, JSON.json(answer))
        flush(output)
        flush(diagnostics)
    end
    return nothing
end
