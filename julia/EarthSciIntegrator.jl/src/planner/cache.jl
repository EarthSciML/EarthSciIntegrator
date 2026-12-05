# The plan cache (spec/plan.md §11, D195): a planned run config's plan
# directory, kept under a key that hashes every input the plan depends on, so
# planning the same inputs again writes the stored files instead of planning.
# The Rust planner's `cache.rs` uses the same entry layout.

"""The layout and key version of a cache directory's entries (spec/plan.md §11)."""
const PLAN_CACHE_FORMAT = 1

"""The environment variable naming the plan cache's directory when the caller gives none."""
const PLAN_CACHE_ENV = "ESI_PLAN_CACHE"

"""
    plan_cache_dir() -> Union{String, Nothing}

The plan cache's directory from `ESI_PLAN_CACHE`, or `nothing` (no cache)
when it is unset or empty (spec/plan.md §11).
"""
function plan_cache_dir()
    d = get(ENV, PLAN_CACHE_ENV, "")
    return isempty(d) ? nothing : d
end

_sha256_hex(bytes::AbstractVector{UInt8}) = bytes2hex(sha256(bytes))
_sha256_hex(bytes::AbstractString) = _sha256_hex(codeunits(bytes))

_cache_resource_error(e) = e isa Union{InterruptException, OutOfMemoryError}

# Whether an environment variable can change what the planner or EarthSciAST
# computes (§11.1): the ESI_, ESS_, ESM_ and EARTHSCI_ families, except the
# cache's own and the Rust planner's trace.
_planner_variable(name::AbstractString) =
    any(p -> startswith(name, p), ("ESI_", "ESS_", "ESM_", "EARTHSCI_")) &&
    name != PLAN_CACHE_ENV && name != "ESI_PLAN_TRACE"

# Every string under a `ref` key, anywhere in `v` (esm-spec §4.7).
function _collect_refs!(out::Vector{String}, v)
    if v isa AbstractDict
        r = get(v, "ref", nothing)
        r isa AbstractString && push!(out, String(r))
        foreach(c -> _collect_refs!(out, c), values(v))
    elseif v isa AbstractVector
        foreach(c -> _collect_refs!(out, c), v)
    end
    return out
end

const _CACHE_ENV_REF = r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}"

# `${NAME}` tokens expanded from the environment, as EarthSciAST expands a
# ref; each name read goes into `vars` with its value, or `nothing` when it is
# unset (the token is then kept).
function _cache_expand(r::AbstractString, vars::AbstractDict)
    return replace(
        String(r), _CACHE_ENV_REF => function (token)
            name = match(_CACHE_ENV_REF, token)[1]
            v = get(ENV, name, nothing)
            vars[name] = v
            return v === nothing ? token : v
        end
    )
end

# A document's JSON, read in the format its extension names (esm-spec §1.2.1).
function _cache_document(path::AbstractString, bytes::Vector{UInt8})
    text = String(copy(bytes))
    endswith(path, ".md") && return EarthSciAST.parse_markdown(text)
    endswith(path, ".typ") && return EarthSciAST.parse_typst(text)
    return JSON.parse(text)
end

# Use the open file's identity so a rename during the scan cannot associate
# bytes from one file with the stat of another. Reading can change atime.
_file_stamp(s) = (s.device, s.inode, s.size, s.mtime, s.ctime)

function _read_cache_input(path, stamps)
    link = _file_stamp(lstat(path))
    return open(path) do io
        stamp = _file_stamp(stat(io))
        bytes = read(io)
        stamp == _file_stamp(stat(io)) || error("input changed while reading $path")
        stamps[path] = (stamp, link)
        return bytes
    end
end

function _cache_inputs_unchanged(stamps, vars)
    return try
        all(_file_stamp(stat(path)) == stamp && _file_stamp(lstat(path)) == link for (path, (stamp, link)) in stamps) &&
            all(get(ENV, k, nothing) == v for (k, v) in vars) &&
            all(haskey(vars, k) for k in keys(ENV) if _planner_variable(k))
    catch e
        _cache_resource_error(e) && rethrow()
        false
    end
end

# The file identity of the planner's code: Julia's own, and each package of
# EarthSciIntegrator's dependency closure that is loaded. A package installed
# in a depot's `packages` directory or among the standard libraries is
# immutable and named by its path; any other (a developed package, this one
# from a checkout) by the hash of its package files.

const _PLAN_OUTPUT_NAMES = ("plan.json", "plan.report.json", "derived", "validation")

# Resolve existing ancestors as well, so generated paths passed through
# symlinks can be excluded before the files exist.
function _cache_build_path(path::AbstractString)
    p = abspath(path)
    ispath(p) && return realpath(p)
    return joinpath(_cache_build_path(dirname(p)), basename(p))
end

function _tree_hash(dir::AbstractString, cache_entries = nothing, output = nothing)
    dir = realpath(dir)
    # Hash the package's declarations, source, extensions, and runtime data.
    # A plan or cache written elsewhere in the checkout is not package code.
    entries = filter(
        isfile, [
            joinpath(dir, name) for name in (
                    "Project.toml", "JuliaProject.toml", "Artifacts.toml", "LocalPreferences.toml",
                )
        ]
    )
    for name in ("src", "ext", "data", "lib", "deps")
        path = joinpath(dir, name)
        isdir(path) || continue
        for (root, dirs, files) in walkdir(path)
            plan_output = root == output || ("plan.json" in files && "plan.report.json" in files)
            filter!(dirs) do name
                name in _PLAN_OUTPUT_NAMES && plan_output && return false
                child = joinpath(root, name)
                child == cache_entries && return false
                # Exclude existing caches at other locations as well, so the
                # identity stays the same when callers switch cache directories.
                return name != "v$PLAN_CACHE_FORMAT" || !all(
                    n -> occursin(r"\A(?:[0-9a-f]{64}|\.(?:tmp|trash)-[0-9a-f]{64}-.+)\z", n), readdir(child)
                )
            end
            for f in files
                f in _PLAN_OUTPUT_NAMES && plan_output && continue
                push!(entries, joinpath(root, f))
            end
        end
    end
    sort!(entries)
    io = IOBuffer()
    for p in entries
        print(io, relpath(p, dir), '\0', _sha256_hex(read(p)), '\n')
    end
    return _sha256_hex(take!(io))
end

function _immutable_package(dir::AbstractString)
    startswith(dir, Sys.STDLIB) && return true
    return any(d -> startswith(dir, joinpath(d, "packages") * "/"), DEPOT_PATH)
end

function plan_build_identity(cache_entries = nothing, output = nothing)
    packages = Dict{String, Any}()
    todo = Base.PkgId[Base.PkgId(@__MODULE__)]
    seen = Set{Base.PkgId}()
    while !isempty(todo)
        id = pop!(todo)
        id in seen && continue
        push!(seen, id)
        haskey(Base.loaded_modules, id) || continue
        dir = pkgdir(Base.loaded_modules[id])
        dir === nothing && continue
        packages[string(id.uuid)] = Dict{String, Any}(
            "name" => id.name,
            "identity" => _immutable_package(dir) ? dir : _tree_hash(dir, cache_entries, output)
        )
        proj = joinpath(dir, "Project.toml")
        isfile(proj) || continue
        for (name, uuid) in get(TOML.parsefile(proj), "deps", Dict{String, Any}())
            push!(todo, Base.PkgId(Base.UUID(uuid), name))
        end
    end
    return Dict{String, Any}(
        "julia" => string(VERSION) * "+" * Base.GIT_VERSION_INFO.commit,
        "packages" => packages
    )
end

"""
    plan_cache_manifest(config_path; tspan, validate, bandvalues) -> Union{Dict, String}

The manifest of spec/plan.md §11.1 for planning `config_path` with these
options, or, as a string, why it has none (the run config does not read, its
model is a toy, or a ref this scan cannot resolve to a local file, which the
load may read some other way).
"""
function plan_cache_manifest(
        config_path::AbstractString; tspan = nothing, validate = nothing, bandvalues::Bool = false,
        stamps = Dict{String, Any}(), cache = nothing, output = nothing
    )
    # The planner converts the first two numeric bounds to Float64 (time.jl).
    # Key their bits so canonical JSON keeps the distinction between signed zeros.
    time = if tspan === nothing
        nothing
    else
        Any[
            value isa Real && !(value isa Bool) ?
                Dict("float64" => string(reinterpret(UInt64, Float64(value)); base = 16, pad = 16)) : value
                for value in (tspan[1], tspan[2])
        ]
    end
    isfile(config_path) || return "no run config at $config_path"
    rc_bytes = _read_cache_input(config_path, stamps)
    config = try
        JSON.parse(String(copy(rc_bytes)))
    catch e
        _cache_resource_error(e) && rethrow()
        return "the run config is not JSON"
    end
    model = config isa AbstractDict ? get(config, "model", nothing) : nothing
    model isa AbstractString || return "the run config names no model"
    startswith(model, "toy:") && return "the model is a toy problem"
    root = normpath(joinpath(dirname(abspath(config_path)), model))
    vars = Dict{String, Any}()
    files = Dict{String, String}()
    queue = String[root]
    while !isempty(queue)
        lexical = pop!(queue)
        haskey(files, lexical) && continue
        isfile(lexical) || return "cannot resolve $lexical"
        bytes = _read_cache_input(lexical, stamps)
        files[lexical] = _sha256_hex(bytes)
        # EarthSciAST chooses both the parser and the reference base from
        # the lexical name. Two aliases of one file can load different inputs.
        doc = try
            _cache_document(lexical, bytes)
        catch e
            _cache_resource_error(e) && rethrow()
            return "cannot parse $lexical"
        end
        for r in _collect_refs!(String[], doc)
            startswith(r, "esm:") && continue
            expanded = _cache_expand(r, vars)
            startswith(expanded, "esm:") && continue
            (startswith(expanded, "http://") || startswith(expanded, "https://")) &&
                return "the ref $r names a URL"
            p = abspath(joinpath(dirname(lexical), expanded))
            isfile(p) || return "the ref $r in $lexical names no file"
            push!(queue, p)
        end
    end
    for (k, v) in ENV
        _planner_variable(k) && (vars[k] = v)
    end
    cache_entries = cache === nothing ? nothing : _cache_build_path(_cache_entries(cache))
    output = output === nothing ? nothing : _cache_build_path(output)
    return Dict{String, Any}(
        "format" => PLAN_CACHE_FORMAT,
        "planner" => Dict{String, Any}("implementation" => "julia", "build" => plan_build_identity(cache_entries, output)),
        "options" => Dict{String, Any}(
            "time" => time,
            "validate" => validate === nothing ? "structural" : String(validate),
            "bandvalues" => bandvalues
        ),
        "run_config" => Dict{String, Any}("path" => abspath(config_path), "sha256" => _sha256_hex(rc_bytes)),
        "model" => Dict{String, Any}("path" => model),
        "files" => Any[Dict{String, Any}("path" => p, "sha256" => files[p]) for p in sort!(collect(keys(files)))],
        "environment" => vars
    )
end

"""The key of a manifest: the SHA-256 of its canonical JSON (§2.1)."""
plan_cache_key(manifest) = _sha256_hex(Vector{UInt8}(jcs(manifest)))

_cache_entries(dir) = joinpath(dir, "v$PLAN_CACHE_FORMAT")

"""
    plan_cache_lookup(dir, key, manifest) -> Union{Dict{String, Vector{UInt8}}, Nothing}

The files of the entry `key` in the cache directory `dir`, when it exists,
holds `manifest` and every file has the hash its record gives; `nothing`
otherwise (a miss).
"""
function plan_cache_lookup(dir::AbstractString, key::AbstractString, manifest)
    entry = joinpath(_cache_entries(dir), key)
    try
        record = JSON.parsefile(joinpath(entry, "entry.json"))
        record isa AbstractDict || return nothing
        paths = get(record, "files", nothing)
        paths isa AbstractDict || return nothing
        jcs(get(record, "manifest", nothing)) == jcs(manifest) || return nothing
        out = Dict{String, Vector{UInt8}}()
        for (path, hash) in paths
            (
                path in ("plan.json", "plan.report.json") ||
                    occursin(r"\A(?:derived/[^/\\:\x00]+\.esm|validation/[^/\\:\x00]+\.bandvalues\.json)\z", path)
            ) ||
                return nothing
            startswith(path, "validation/") && !manifest["options"]["bandvalues"] && return nothing
            hash isa AbstractString || return nothing
            bytes = read(joinpath(entry, "files", path))
            _sha256_hex(bytes) == hash || return nothing
            out[path] = bytes
        end
        all(haskey(out, p) for p in ("plan.json", "plan.report.json")) || return nothing
        plan_doc = JSON.parse(String(copy(out["plan.json"])))
        derived = get(plan_doc, "derived", nothing)
        derived isa AbstractDict || return nothing
        all(haskey(out, path) && get(paths, path, nothing) == get(doc, "sha256", nothing) for (path, doc) in derived) ||
            return nothing
        return out
    catch e
        _cache_resource_error(e) && rethrow()
        return nothing
    end
end

_cache_unique(prefix) = ".$prefix-$(gethostname())-$(getpid())-$(time_ns())"

"""
    plan_cache_store(dir, key, manifest, files)

Store `files` (a plan directory's, by relative path) as the entry `key` in
`dir`: written in a directory of its own and renamed into place, so a
concurrent reader never sees a partial entry. When another planner put the
entry there first, its entry is kept; one a lookup missed is replaced.
"""
function plan_cache_store(dir::AbstractString, key::AbstractString, manifest, files::AbstractDict)
    root = _cache_entries(dir)
    mkpath(root)
    tmp = joinpath(root, _cache_unique("tmp-$key"))
    try
        record = Dict{String, Any}()
        for (path, bytes) in files
            p = joinpath(tmp, "files", path)
            mkpath(dirname(p))
            write(p, bytes)
            record[path] = _sha256_hex(bytes)
        end
        write(joinpath(tmp, "entry.json"), JSON.json(Dict{String, Any}("manifest" => manifest, "files" => record)))
        dest = joinpath(root, key)
        # Use atomic rename without Julia's copy fallback.
        _rename(src, dst) = ccall(:jl_fs_rename, Int32, (Cstring, Cstring), src, dst)
        err = _rename(tmp, dest)
        err == 0 && return nothing
        plan_cache_lookup(dir, key, manifest) === nothing || return nothing
        if ispath(dest)
            trash = joinpath(root, _cache_unique("trash-$key"))
            _rename(dest, trash) == 0 && rm(trash; force = true, recursive = true)
        end
        err = _rename(tmp, dest)
        err == 0 && return nothing
        plan_cache_lookup(dir, key, manifest) === nothing || return nothing
        Base.uv_error("could not rename $tmp to $dest", err)
    finally
        rm(tmp; force = true, recursive = true)
    end
    return nothing
end

function _write_plan_files(dir::AbstractString, files::AbstractDict; bandvalues::Bool)
    for x in _PLAN_OUTPUT_NAMES
        rm(joinpath(dir, x); force = true, recursive = true)
    end
    mkpath(joinpath(dir, "derived"))
    bandvalues && mkpath(joinpath(dir, "validation"))
    for (path, bytes) in files
        path == "plan.json" && continue
        write(joinpath(dir, path), bytes)
    end
    write(joinpath(dir, "plan.json"), files["plan.json"])
    return dir
end

"""
    plan_into(config_path, dir; tspan=nothing, validate=nothing, bandvalues=false, cache=plan_cache_dir()) -> Symbol

Plan the run config at `config_path` and write its plan directory `dir`, as
[`plan`](@ref) then [`write_plan`](@ref) do, through the plan cache in the
directory `cache` (spec/plan.md §11, D195; `nothing` for none): when the
cache holds an entry for these inputs, its files are written instead of
planning; otherwise the plan is planned, written and stored. The files
written are the same either way. Returns `:off` (no cache), `:hit`, `:miss`
or `:uncacheable` (the inputs cannot be keyed; planned, not stored).
"""
function plan_into(
        config_path::AbstractString, dir::AbstractString;
        tspan = nothing, validate::Union{Nothing, AbstractString} = nothing, bandvalues::Bool = false,
        cache::Union{Nothing, AbstractString} = plan_cache_dir()
    )
    validate === nothing || (validate = check_validate(validate))
    planning_time = tspan
    fresh() = plan(config_path; tspan = planning_time, validate)
    if cache === nothing || isempty(cache)
        write_plan(fresh(), dir; bandvalues)
        return :off
    end
    stamps = Dict{String, Any}()
    prepared = try
        planning_time = tspan === nothing ? nothing : (tspan[1], tspan[2])
        manifest = plan_cache_manifest(config_path; tspan = planning_time, validate, bandvalues, stamps, cache, output = dir)
        manifest isa AbstractString ? nothing : (manifest, plan_cache_key(manifest))
    catch e
        _cache_resource_error(e) && rethrow()
        nothing
    end
    if prepared === nothing
        write_plan(fresh(), dir; bandvalues)
        return :uncacheable
    end
    manifest, key = prepared
    vars = manifest["environment"]
    files = plan_cache_lookup(cache, key, manifest)
    if files !== nothing && _cache_inputs_unchanged(stamps, vars)
        _write_plan_files(dir, files; bandvalues)
        return :hit
    end
    draft = fresh()
    files = _plan_output_files(draft; bandvalues)
    _write_plan_files(dir, files; bandvalues)
    # The normal planner opens its own files. Store only when the inputs
    # remained stable while it ran and the config and model bytes agree.
    inputs = draft.ctx.inputs
    if !_cache_inputs_unchanged(stamps, vars) ||
            _sha256_hex(inputs.config_bytes) != manifest["run_config"]["sha256"] ||
            !any(f -> f["path"] == inputs.model_path && f["sha256"] == _sha256_hex(inputs.model_bytes), manifest["files"])
        return :uncacheable
    end
    try
        plan_cache_store(cache, key, manifest, files)
    catch e
        _cache_resource_error(e) && rethrow()
        @warn "the plan was not stored in the plan cache $cache" exception = e
    end
    return :miss
end
