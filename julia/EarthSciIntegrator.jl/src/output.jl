# The wire names and local destination checks are shared by the planner and loader.
const STREAM_RESERVED = ("time", "zarr.json", "output_manifest.json", "blobs", "tmp", "locks")
const STREAM_CLAIM = ".earthsci-integrator-writer"

function stream_node(name)
    node = join(
        (isascii(Char(b)) && (isletter(Char(b)) || isdigit(Char(b)) || Char(b) in ('-', '_', '.'))) ?
            string(Char(b)) : "%" * uppercase(string(b; base = 16, pad = 2)) for b in codeunits(name)
    )
    if node in STREAM_RESERVED || startswith(node, '.') || startswith(node, "__")
        node = "%" * uppercase(string(codeunit(node, 1); base = 16, pad = 2)) * node[2:end]
    end
    return node
end

valid_stream_group(group) = isempty(group) || all(split(group, '/')) do part
    occursin(r"^[A-Za-z0-9_-][A-Za-z0-9._-]*\z", part) &&
        !startswith(part, "__") && !(part in STREAM_RESERVED)
end

function output_path(path)
    # Resolve existing symlinks before interpreting .., like the filesystem.
    root = pwd()
    for part in splitpath(path)
        if part == ".."
            root = dirname(root)
        elseif part != "."
            root = joinpath(root, part)
            ispath(root) && (root = realpath(root))
        end
    end
    return root
end

stream_destination(s) = isempty(s["group"]) ? s["path"] : joinpath(s["path"], s["group"])
stream_nodes(s) = (a["node"] for key in ("axes", "variables") for a in values(s[key]))

function stream_conflict(sinks)
    paths = output_path.(stream_destination.(sinks))
    for (i, (sink, path)) in enumerate(zip(sinks, paths)), (j, other) in enumerate(paths)
        i == j && continue
        path == other && return "duplicate stream at $path"
        rel = splitpath(relpath(other, path))
        if first(rel) != ".." && (first(rel) in STREAM_RESERVED || first(rel) in stream_nodes(sink))
            return "stream $other overlaps a node in $path"
        end
    end
    return nothing
end

struct StreamField
    node::String
    dofs::UnitRange{Int}
    shape::Vector{Int}
end

struct PlannedOutput
    sinks::Vector{AbstractDict}
    fields::Vector{Vector{StreamField}}
    times::Vector{Float64}
    stream_only::Bool
    time_units::String
end

function planned_output(plan, layout, tspan)
    out = get(plan, "output", nothing)
    out === nothing && return nothing
    valid_times(times) =
        all(t -> tspan[1] < t <= tspan[2], times) && all(>(0), diff(times))
    sinks = AbstractDict[out["sinks"]...]
    isempty(sinks) && throw(ConfigError("plan output has no sinks"))
    valid_times(out["times"]) || throw(ConfigError("plan output times must be increasing and inside the run interval"))
    fields = map(sinks) do s
        path, group = s["path"], s["group"]
        isabspath(path) && !occursin('\0', path) && valid_stream_group(group) ||
            throw(ConfigError("invalid absolute sink path or relative group at $path group $(repr(group))"))
        # A plan's integral times may be JSON integers (the Rust planner writes them so).
        times = map(s["times"]) do t
            _isnum(t) || throw(ConfigError("sink times must be numbers"))
            return Float64(t)
        end
        valid_times(times) && !any(lands_near(times[i - 1], times[i]) for i in 2:length(times)) ||
            throw(ConfigError("sink times must be increasing, separated by more than the landing tolerance and inside the run interval"))
        nodes = Set(["time"])
        for (name, a) in s["axes"]
            a["node"] == stream_node(name) && a["length"] > 0 && !(a["node"] in nodes) ||
                throw(ConfigError("invalid coordinate axis $name in sink $path"))
            if haskey(a, "values")
                length(a["values"]) == a["length"] || throw(ConfigError("coordinate $name does not match its axis length"))
            end
            push!(nodes, a["node"])
        end
        isempty(s["variables"]) && throw(ConfigError("sink $path has no state variables"))
        return map(sort!(collect(keys(s["variables"])))) do name
            v = s["variables"][name]
            shape = Int[s["axes"][a]["length"] for a in v["axes"]]
            shape == get(layout.extents, name, nothing) && v["node"] == stream_node(name) && !(v["node"] in nodes) ||
                throw(ConfigError("invalid Zarr state layout for $name in sink $path"))
            push!(nodes, v["node"])
            start = layout.offset[name]
            StreamField(v["node"], (start + 1):(start + prod(shape; init = 1)), shape)
        end
    end
    conflict = stream_conflict(sinks)
    conflict === nothing || throw(ConfigError(conflict))
    return PlannedOutput(sinks, fields, Float64.(out["times"]), out["stream_only"], out["time_units"])
end

# Use an existing stop for each sink time within its landing tolerance.
function merge_sink_stops!(stops, output::PlannedOutput, tf; allow_interior = true)
    push!(stops, tf)
    sort!(unique!(stops))
    sinks = map(output.sinks) do sink
        times = Float64[]
        for t in sink["times"]
            time = Float64(t)
            i = searchsortedfirst(stops, time)
            previous = i > 1 ? stops[i - 1] : -Inf
            following = i <= length(stops) ? stops[i] : Inf
            near_previous = isfinite(previous) && lands_near(previous, time)
            near_following = isfinite(following) && lands_near(following, time)
            if near_previous && (!near_following || abs(previous - time) <= abs(following - time))
                time = previous
            elseif near_following
                time = following
            elseif allow_interior
                insert!(stops, i, time)
            else
                throw(ConfigError("sink $(describe_stream(sink)): t=$time cannot land on a fixed macro-step boundary"))
            end
            isempty(times) || time > last(times) ||
                throw(ConfigError("sink $(describe_stream(sink)): successive records share a stop at t=$time"))
            push!(times, time)
        end
        copy_with_times = copy(sink)
        copy_with_times["times"] = times
        return copy_with_times
    end
    return PlannedOutput(AbstractDict[sinks...], output.fields, output.times, output.stream_only, output.time_units)
end

function stream_schema(s, time_units)
    axes = s["axes"]
    dims = ["time" => 0; [axes[n]["node"] => Int(axes[n]["length"]) for n in sort!(collect(keys(axes)))]]
    chunks = Dict(n => clamp(l, 1, 64) for (n, l) in dims)
    coords = Pair{String, Tuple{Vector, Dict{String, Any}}}[
        "time" => (Float64[], Dict{String, Any}("units" => time_units)),
    ]
    for name in sort!(collect(keys(axes)))
        a = axes[name]
        haskey(a, "values") || continue
        attrs = Dict{String, Any}(get(a, "attrs", Dict()))
        attrs["model_axis"] = name
        push!(coords, a["node"] => (Float64.(a["values"]), attrs))
    end
    vars = Pair{String, EarthSciIO.OutputVar}[]
    for name in sort!(collect(keys(s["variables"])))
        v = s["variables"][name]
        attrs = Dict{String, Any}("model_variable" => name)
        haskey(v, "units") && (attrs["units"] = v["units"])
        dimnames = ["time"; [axes[a]["node"] for a in v["axes"]]]
        push!(vars, v["node"] => EarthSciIO.OutputVar(dimnames, Float64; attrs))
    end
    return EarthSciIO.OutputSchema(; dims, time_dim = "time", coords, vars, chunk_shape = chunks, shard_shape = chunks)
end

mutable struct PlannedStream
    sink::AbstractDict
    fields::Vector{StreamField}
    times::Vector{Float64}
    handle::EarthSciIO.ZarrWriteHandle
    committed::Int
end

const PLAN_ZARR_WRITER = EarthSciIO.ZarrWriter()

describe_stream(s) = "$(s["path"]) group $(repr(s["group"]))"
function stream_error(s, t, err, streams)
    prefix = join(("$(describe_stream(x.sink)): $(x.committed)" for x in streams), ", ")
    return ErrorException("Zarr output $(describe_stream(s)) at t=$t: $err; committed records [$prefix]")
end

open_streams(::Nothing, _) = PlannedStream[]
function open_streams(output::PlannedOutput, t)
    streams = PlannedStream[]
    conflict = stream_conflict(output.sinks)
    conflict === nothing || throw(ConfigError(conflict))
    for s in output.sinks
        dest = stream_destination(s)
        parents = [s["path"]; accumulate(joinpath, split(s["group"], '/'); init = s["path"])]
        for parent in parents
            meta = joinpath(parent, "zarr.json")
            isfile(meta) || continue
            try
                v = JSON.parsefile(meta)
                v["node_type"] == "group" && v["zarr_format"] == 3 ||
                    error("$meta is not a Zarr v3 group")
            catch err
                throw(stream_error(s, t, sprint(showerror, err), streams))
            end
        end
        for name in Iterators.flatten((stream_nodes(s), ("time", "output_manifest.json", STREAM_CLAIM)))
            path = joinpath(dest, name)
            ispath(path) || islink(path) || continue
            throw(stream_error(s, t, "existing output stream or node $(repr(name))", streams))
        end
    end
    for (s, fields) in zip(output.sinks, output.fields)
        handle = try
            dest = stream_destination(s)
            mkpath(dest)
            # mkdir is an exclusive claim, including for an unfinished stream.
            mkdir(joinpath(dest, STREAM_CLAIM))
            group = isempty(s["group"]) ? nothing : s["group"]
            EarthSciIO.write_open!(PLAN_ZARR_WRITER, nothing, s["path"], stream_schema(s, output.time_units); group)
        catch err
            throw(stream_error(s, t, sprint(showerror, err), streams))
        end
        push!(streams, PlannedStream(s, fields, Float64.(s["times"]), handle, 0))
    end
    return streams
end

function stream_sample!(streams, t, u)
    for s in streams
        i = s.committed
        i == 0 || (i <= length(s.times) && s.times[i] == t) || continue
        arrays = Dict(f.node => reshape(view(u, f.dofs), Tuple(f.shape)) for f in s.fields)
        try
            EarthSciIO.write_record!(PLAN_ZARR_WRITER, s.handle, t, arrays)
            EarthSciIO.write_flush!(PLAN_ZARR_WRITER, s.handle)
        catch err
            throw(stream_error(s.sink, t, sprint(showerror, err), streams))
        end
        s.committed += 1
    end
    return nothing
end

function close_streams!(streams, t)
    for s in streams
        s.committed == length(s.times) + 1 || throw(stream_error(s.sink, t, "missed a scheduled record", streams))
        try
            EarthSciIO.write_close!(PLAN_ZARR_WRITER, s.handle)
        catch err
            throw(stream_error(s.sink, t, sprint(showerror, err), streams))
        end
    end
    return nothing
end
