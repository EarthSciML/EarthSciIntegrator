"""The resolved cadence declarations, in the order rule 9 checks them."""
function sink_cadences(model, output)
    sinks = get(output, "sinks", [])
    isempty(sinks) && return Tuple{Float64, String}[]
    durations = Tuple{Float64, String}[]
    if haskey(output, "saveat")
        push!(durations, (plan_duration(model, output["saveat"], "/output/saveat"), "/output/saveat"))
    end
    for (i, sink) in enumerate(sinks)
        haskey(sink, "saveat") || continue
        at = jptr("/output/sinks", i - 1, "saveat")
        push!(durations, (plan_duration(model, sink["saveat"], at), at))
    end
    return durations
end

function resolve_plan_output(ctx)
    model = ctx.model
    output = get(ctx.config, "output", Dict())
    sinks = get(output, "sinks", [])
    stream_only = get(output, "stream_only", false)
    if isempty(sinks)
        stream_only && refuse("run_config_invalid", "/output/stream_only", "stream_only requires a sink")
        return nothing
    end
    default = haskey(output, "saveat") ? plan_duration(model, output["saveat"], "/output/saveat") : nothing
    times(d) = d === nothing ? [ctx.time[2]] : output_times(d, ctx.time...)
    invalid(at, msg) = refuse("run_config_invalid", at, msg)
    states = setdiff(model.canonical, model.solved)
    faces = get(get(ctx.config, "axes", Dict()), "faces", Dict())
    grid(name) = Set(get(faces, a, a) for a in get(model.shapes, name, String[]))
    grids = unique(filter(!isempty, grid.(states)))
    isempty(grids) && push!(grids, Set{String}())
    origin = time_origin_text(model)
    coords = something(model.file.coordinates, Dict())
    resolved = map(enumerate(sinks)) do (i, sink)
        at = jptr("/output/sinks", i - 1)
        var_at = jptr(at, "variables")
        path = sink["path"]
        (occursin("://", path) || occursin('\0', path)) &&
            invalid(jptr(at, "path"), "expected a local filesystem path")
        path = output_path(joinpath(dirname(ctx.inputs.config_path), path))
        group = get(sink, "group", "")
        valid_stream_group(group) || invalid(jptr(at, "group"), "invalid relative Zarr group $(repr(group))")
        if !haskey(sink, "variables") && length(grids) != 1
            invalid(var_at, "multiple grids require an explicit variable selection")
        end
        names = get(sink, "variables", states)
        isempty(names) && invalid(var_at, "a sink needs at least one prognostic state")
        axes, variables = Dict{String, Any}(), Dict{String, Any}()
        selected_grid = nothing
        nodes = Set(["time"])
        function add_node(name)
            node = stream_node(name)
            node in nodes && invalid(var_at, "Zarr node collision at $(repr(node))")
            push!(nodes, node)
            return node
        end
        for name in names
            name in states || invalid(var_at, "$(repr(name)) is not a prognostic state")
            g = grid(name)
            isempty(g) && length(grids) == 1 && (g = only(grids))
            (selected_grid === nothing || selected_grid == g) ||
                invalid(var_at, "selected states span multiple grids")
            selected_grid = g
            shape = get(model.shapes, name, String[])
            for axis in shape
                haskey(axes, axis) && continue
                len = model.sizes[axis]
                a = Dict{String, Any}("node" => add_node(axis), "length" => len)
                c = get(coords, axis, Dict())
                if haskey(c, "values")
                    v = Float64.(c["values"])
                    length(v) == len || invalid(var_at, "coordinate $(repr(axis)) does not match its axis length $len")
                    a["values"] = v
                end
                attrs = Dict{String, Any}(k => c[k] for k in ("units", "standard_name", "axis") if haskey(c, k))
                isempty(attrs) || (a["attrs"] = attrs)
                axes[axis] = a
            end
            v = Dict{String, Any}("node" => add_node(name), "axes" => shape)
            units = model.flat.state_variables[name].units
            units === nothing || (v["units"] = units)
            variables[name] = v
        end
        d = haskey(sink, "saveat") ? plan_duration(model, sink["saveat"], jptr(at, "saveat")) : default
        ts = times(d)
        any(lands_near(ts[j - 1], ts[j]) for j in 2:length(ts)) &&
            invalid(jptr(at, "saveat"), "successive sink times fall within the same landing tolerance")
        Dict{String, Any}("path" => path, "group" => group, "times" => ts, "axes" => axes, "variables" => variables)
    end
    conflict = stream_conflict(resolved)
    conflict === nothing || invalid("/output/sinks", conflict)
    planned = Dict{String, Any}("times" => times(default), "stream_only" => stream_only, "time_units" => "seconds since $origin", "sinks" => resolved)
    if haskey(ctx.config, "adjoint")
        adjoint = copy(ctx.config["adjoint"])
        pop!(adjoint, "checkpoint", nothing)
        planned["adjoint"] = adjoint
    end
    return planned
end

"""
    resolve_plan_restart(ctx) -> Union{Nothing, Dict}

The run config's `restart` resolved for the plan (spec/plan.md §7.3, D198):
`path` and a `from` file against the run config's directory, `times` the
multiples of `every` from model time zero in `(t₀, t_f]` as output times
are taken, `t_f` alone without `every`; `from: "latest"` as written. Rule 9
has checked the times. A restart with `adjoint` is refused.
"""
function resolve_plan_restart(ctx)
    r = get(ctx.config, "restart", nothing)
    r === nothing && return nothing
    invalid(at, msg) = refuse("run_config_invalid", at, msg)
    haskey(ctx.config, "adjoint") &&
        invalid("/restart", "restart resumes a forward run; an adjoint run keeps its own checkpoints")
    function local_path(at, p)
        (occursin("://", p) || occursin('\0', p)) && invalid(at, "expected a local filesystem path")
        return output_path(joinpath(dirname(ctx.inputs.config_path), p))
    end
    out = Dict{String, Any}("path" => local_path("/restart/path", r["path"]))
    t0, tf = ctx.time
    if haskey(r, "every")
        d = plan_duration(ctx.model, r["every"], "/restart/every")
        times = output_times(d, t0, tf)
        any(i -> lands_near(times[i], times[i + 1]), 1:(length(times) - 1)) &&
            invalid("/restart/every", "successive restart times fall within the same landing tolerance")
        out["times"] = times
    else
        out["times"] = [tf]
    end
    if haskey(r, "from")
        out["from"] = r["from"] == "latest" ? "latest" : local_path("/restart/from", r["from"])
    end
    return out
end

"""
The model's time origin as output streams name it (`seconds since <origin>`,
spec/plan.md §7.3): `domain.temporal.reference_time`, else `start`, else the
POSIX epoch; an origin EarthSciAST cannot read is `time_origin_invalid`.
"""
function time_origin_text(model)
    temporal = model.file.domain === nothing ? nothing : model.file.domain.temporal
    origin = temporal === nothing ? "1970-01-01T00:00:00Z" :
        get(temporal, "reference_time", get(temporal, "start", "1970-01-01T00:00:00Z"))
    try
        EarthSciAST.time_origin(model.file)
    catch err
        refuse("time_origin_invalid", "/model", sprint(showerror, err))
    end
    return origin
end

"""
    resolve_gradient_output(ctx) -> Union{Nothing, Dict}

The plan's `gradient_output` (spec/plan.md §7.6, D286), present exactly when
the run config has `adjoint.output`: its directory, resolved against the run
config's directory as a sink's path is, and one store per data source of the
parameters a `forcing:` entry matches (spec/run-config.md §7.2).
`adjoint.output` without a `forcing:` entry is `run_config_invalid`.
"""
function resolve_gradient_output(ctx)
    adj = get(ctx.config, "adjoint", nothing)
    (adj === nothing || !haskey(adj, "output")) && return nothing
    forcing = wrt_forcing_list(ctx)
    isempty(forcing) && refuse(
        "run_config_invalid", "/adjoint/output",
        "adjoint.output names where forcing gradients go, but adjoint.wrt has no forcing: entry that matches a data-fed parameter"
    )
    p = String(adj["output"]["path"])
    (occursin("://", p) || occursin('\0', p)) && refuse("run_config_invalid", "/adjoint/output/path", "expected a local filesystem path")
    stores = Dict{String, Vector{String}}()
    for f in forcing
        push!(get!(stores, ctx.model.forcing[f].source, String[]), f)
    end
    return Dict{String, Any}(
        "path" => output_path(joinpath(dirname(ctx.inputs.config_path), p)),
        "stores" => Dict{String, Any}(
            s => Dict{String, Any}("path" => "$s.zarr", "parameters" => Any[ps...]) for (s, ps) in stores
        ),
        "time_units" => "seconds since $(time_origin_text(ctx.model))",
    )
end
