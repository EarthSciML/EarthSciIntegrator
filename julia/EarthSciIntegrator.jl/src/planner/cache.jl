# The plan cache (spec/plan.md §11, D194): a planned run config's plan
# directory, kept under a key that hashes every input the plan depends on, so
# planning the same inputs again writes the stored files instead of planning.
# The Rust planner's `cache.rs` has the same manifest, key and layout.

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

# A document's JSON, read in the format its extension names (esm-spec §1.2.1),
# or `nothing` when it does not decode (the load refuses it).
function _cache_document(path::AbstractString, bytes::Vector{UInt8})
    text = String(copy(bytes))
    try
        endswith(path, ".md") && return EarthSciAST.parse_markdown(text)
        endswith(path, ".typ") && return EarthSciAST.parse_typst(text)
        return JSON.parse(text)
    catch
        return nothing
    end
end

# The file identity of the planner's code: Julia's own, and each package of
# EarthSciIntegrator's dependency closure that is loaded. A package installed
# in a depot's `packages` directory or among the standard libraries is
# immutable and named by its path; any other (a developed package, this one
# from a checkout) by the hash of its files. Computed once per session.
const _BUILD_IDENTITY = Ref{Union{Nothing, Dict{String, Any}}}(nothing)

function _tree_hash(dir::AbstractString)
    entries = String[]
    for (root, dirs, files) in walkdir(dir)
        filter!(d -> !(d in (".git", "test", "docs")), dirs)
        for f in files
            push!(entries, joinpath(root, f))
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

function plan_build_identity()
    _BUILD_IDENTITY[] === nothing || return _BUILD_IDENTITY[]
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
            "identity" => _immutable_package(dir) ? dir : _tree_hash(dir)
        )
        proj = joinpath(dir, "Project.toml")
        isfile(proj) || continue
        for (name, uuid) in get(Base.TOML.parsefile(proj), "deps", Dict{String, Any}())
            push!(todo, Base.PkgId(Base.UUID(uuid), name))
        end
    end
    _BUILD_IDENTITY[] = Dict{String, Any}(
        "julia" => string(VERSION) * "+" * Base.GIT_VERSION_INFO.commit,
        "packages" => packages
    )
    return _BUILD_IDENTITY[]
end

"""
    plan_cache_manifest(config_path; tspan, validate, bandvalues) -> Union{Dict, String}

The manifest of spec/plan.md §11.1 for planning `config_path` with these
options, or, as a string, why it has none (the run config does not read, its
model is a toy, or a ref this scan cannot resolve to a local file, which the
load may read some other way).
"""
function plan_cache_manifest(config_path::AbstractString; tspan = nothing, validate = nothing, bandvalues::Bool = false)
    isfile(config_path) || return "no run config at $config_path"
    rc_bytes = read(config_path)
    config = try
        JSON.parse(String(copy(rc_bytes)))
    catch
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
        ispath(lexical) || return "cannot resolve $lexical"
        identity = realpath(lexical)
        haskey(files, identity) && continue
        bytes = read(identity)
        files[identity] = _sha256_hex(bytes)
        doc = _cache_document(identity, bytes)
        doc === nothing && continue
        bases = unique!([dirname(identity), dirname(lexical)])
        for r in _collect_refs!(String[], doc)
            startswith(r, "esm:") && continue
            expanded = _cache_expand(r, vars)
            startswith(expanded, "esm:") && continue
            (startswith(expanded, "http://") || startswith(expanded, "https://")) &&
                return "the ref $r names a URL"
            found = false
            for b in bases
                p = joinpath(b, expanded)
                isfile(p) || continue
                push!(queue, p)
                found = true
            end
            found || return "the ref $r in $identity names no file"
        end
    end
    for (k, v) in ENV
        _planner_variable(k) && (vars[k] = v)
    end
    return Dict{String, Any}(
        "format" => PLAN_CACHE_FORMAT,
        "planner" => Dict{String, Any}("implementation" => "julia", "build" => plan_build_identity()),
        "options" => Dict{String, Any}(
            "time" => tspan === nothing ? nothing : Any[tspan...],
            "validate" => validate === nothing ? "structural" : String(validate),
            "bandvalues" => bandvalues
        ),
        "run_config" => Dict{String, Any}("path" => realpath(config_path), "sha256" => _sha256_hex(rc_bytes)),
        "model" => Dict{String, Any}("path" => model),
        "files" => Any[Dict{String, Any}("path" => p, "sha256" => files[p]) for p in sort!(collect(keys(files)))],
        "environment" => vars
    )
end

"""The key of a manifest: the SHA-256 of its canonical JSON (§2.1)."""
plan_cache_key(manifest) = _sha256_hex(Vector{UInt8}(jcs(manifest)))

_cache_entries(dir) = joinpath(dir, "v$PLAN_CACHE_FORMAT")

# The relative paths of a plan directory's files, as `plan_into` stores them.
function _plan_dir_files(dir::AbstractString)
    out = Dict{String, Vector{UInt8}}()
    for x in ("plan.json", "plan.report.json")
        p = joinpath(dir, x)
        isfile(p) && (out[x] = read(p))
    end
    for sub in ("derived", "validation")
        d = joinpath(dir, sub)
        isdir(d) || continue
        for f in readdir(d)
            p = joinpath(d, f)
            isfile(p) && (out["$sub/$f"] = read(p))
        end
    end
    return out
end

"""
    plan_cache_lookup(dir, key, manifest) -> Union{Dict{String, Vector{UInt8}}, Nothing}

The files of the entry `key` in the cache directory `dir`, when it exists,
holds `manifest` and every file has the hash its record gives; `nothing`
otherwise (a miss).
"""
function plan_cache_lookup(dir::AbstractString, key::AbstractString, manifest)
    entry = joinpath(_cache_entries(dir), key)
    record = try
        JSON.parsefile(joinpath(entry, "entry.json"))
    catch
        return nothing
    end
    (record isa AbstractDict && haskey(record, "manifest") && haskey(record, "files")) || return nothing
    jcs(record["manifest"]) == jcs(manifest) || return nothing
    out = Dict{String, Vector{UInt8}}()
    for (path, hash) in record["files"]
        any(s -> s in ("", ".", ".."), split(path, '/')) && return nothing
        p = joinpath(entry, "files", path)
        isfile(p) || return nothing
        bytes = read(p)
        _sha256_hex(bytes) == hash || return nothing
        out[path] = bytes
    end
    return haskey(out, "plan.json") ? out : nothing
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
    catch
        rm(tmp; force = true, recursive = true)
        rethrow()
    end
    dest = joinpath(root, key)
    # rename(2), atomic within a file system; it fails when `dst` is a
    # directory that is not empty (an entry another planner stored).
    _rename(src, dst) = ccall(:jl_fs_rename, Int32, (Cstring, Cstring), src, dst) == 0
    _rename(tmp, dest) && return nothing
    if plan_cache_lookup(dir, key, manifest) === nothing && ispath(dest)
        trash = joinpath(root, _cache_unique("trash-$key"))
        _rename(dest, trash) && rm(trash; force = true, recursive = true)
        _rename(tmp, dest) && return nothing
    end
    rm(tmp; force = true, recursive = true)
    return nothing
end

function _write_plan_files(dir::AbstractString, files::AbstractDict)
    for x in ("plan.json", "plan.report.json", "derived", "validation")
        rm(joinpath(dir, x); force = true, recursive = true)
    end
    mkpath(joinpath(dir, "derived"))
    for (path, bytes) in files
        path == "plan.json" && continue
        mkpath(dirname(joinpath(dir, path)))
        write(joinpath(dir, path), bytes)
    end
    write(joinpath(dir, "plan.json"), files["plan.json"])
    return dir
end

"""
    plan_into(config_path, dir; tspan=nothing, validate=nothing, bandvalues=false, cache=plan_cache_dir()) -> Symbol

Plan the run config at `config_path` and write its plan directory `dir`, as
[`plan`](@ref) then [`write_plan`](@ref) do, through the plan cache in the
directory `cache` (spec/plan.md §11, D194; `nothing` for none): when the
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
    fresh() = write_plan(plan(config_path; tspan, validate), dir; bandvalues)
    if cache === nothing || isempty(cache)
        fresh()
        return :off
    end
    manifest = plan_cache_manifest(config_path; tspan, validate, bandvalues)
    if manifest isa AbstractString
        fresh()
        return :uncacheable
    end
    key = plan_cache_key(manifest)
    files = plan_cache_lookup(cache, key, manifest)
    if files !== nothing
        _write_plan_files(dir, files)
        return :hit
    end
    fresh()
    try
        plan_cache_store(cache, key, manifest, _plan_dir_files(dir))
    catch e
        @warn "the plan was not stored in the plan cache $cache" exception = e
    end
    return :miss
end
