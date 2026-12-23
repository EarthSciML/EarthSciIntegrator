# The tape, its JSON Lines form, and checkpoints (spec/tape.md).

"""A tape record: one invocation of one schedule node (spec/tape.md §1–§2)."""
abstract type TapeRecord end

"""
    LeafRecord

A `leaf` invocation: its interval `[t, t+dt]`, the accepted steps `(tₙ, hₙ)`,
the accepted and rejected counts, the return code, and the clips recorded
under `domain.on_violation: "clip"` (spec/tape.md §2): `k => [i, …]` with `k`
the 0-based index of the accepted step within `steps` and the `i` the
ascending 0-based indices, into the leaf's state vector, of the DOFs that step
clipped. Steps that clipped nothing have no entry.
"""
mutable struct LeafRecord <: TapeRecord
    path::String
    t::Float64
    dt::Float64
    steps::Vector{NTuple{2, Float64}}
    accepted::Int
    rejected::Int
    retcode::String
    clips::Vector{Pair{Int, Vector{Int}}}
    # Under `dt_scope: cell`, each cell's accepted and rejected counts in
    # canonical cell order, in place of `steps`; under `shard`, each shard's
    # record (spec/partitioning.md §11). `nothing` under `global`.
    cells::Union{Nothing, Tuple{Vector{Int}, Vector{Int}}}
    shards::Any
    failed_unit::Union{Nothing, String}   # the cell or shard whose code is the record's (not serialized)
end
LeafRecord(path, t, dt, steps, accepted, rejected, retcode, clips) =
    LeafRecord(path, t, dt, steps, accepted, rejected, retcode, clips, nothing, nothing, nothing)

"""
One shard of a `dt_scope: shard` leaf invocation (spec/partitioning.md §11):
its cells (0-based, ascending), its accepted steps and counts.
"""
struct ShardRecord
    cells::Union{Nothing, Vector{Int}}
    steps::Vector{NTuple{2, Float64}}
    accepted::Int
    rejected::Int
end

"""A `map` invocation and the mask of discrete decisions the map recorded."""
struct MapRecord <: TapeRecord
    path::String
    t::Float64
    dt::Float64
    mask::Vector{Bool}
    eval_time::Union{Nothing, Float64}
end
MapRecord(path, t, dt, mask) = MapRecord(path, t, dt, mask, nothing)

"""A `subcycle` invocation and its number of substeps; with `group` or `tolerance` (D196), each group's, in group order (`groups`, empty otherwise)."""
struct SubcycleRecord <: TapeRecord
    path::String
    t::Float64
    dt::Float64
    n::Int
    groups::Vector{Int}
end
SubcycleRecord(path, t, dt, n) = SubcycleRecord(path, t, dt, n, Int[])

"""A macro step: its start, size, and the reason for the size (spec/run-config.md §5)."""
struct MacroRecord <: TapeRecord
    path::String
    t::Float64
    dt::Float64
    reason::String
end

"""
    Tape

The records of a forward run in execution order, indexed by path. A macro
step's record follows the invocations of its step.
"""
struct Tape
    records::Vector{TapeRecord}
    index::Dict{String, Int}
    # The forcing epochs of a run whose gradient is taken with respect to
    # forcing data (spec/tape.md §2, D283): per epoch its start and, per
    # matched discrete data-fed parameter, the times of its buffer's records.
    epochs::Vector{Pair{Float64, Dict{String, Vector{Float64}}}}
end
Tape() = Tape(TapeRecord[], Dict{String, Int}(), Pair{Float64, Dict{String, Vector{Float64}}}[])

function Base.push!(tape::Tape, r::TapeRecord)
    key = r isa MacroRecord ? "macro:" * r.path : r.path
    haskey(tape.index, key) && error("duplicate tape path $(r.path)")
    push!(tape.records, r)
    tape.index[key] = length(tape.records)
    return tape
end
Base.getindex(tape::Tape, path::AbstractString) = tape.records[tape.index[path]]
Base.haskey(tape::Tape, path::AbstractString) = haskey(tape.index, path)
Base.length(tape::Tape) = length(tape.records)
macro_records(tape::Tape) = [r for r in tape.records if r isa MacroRecord]

"""`path(k, id, occurrence)`: `<k>/<id>[#<occurrence>]` (spec/tape.md §1)."""
invocation_path(k::Integer, id::AbstractString, occ::Integer) = occ == 0 ? "$k/$id" : "$k/$id#$occ"

# ---------------------------------------------------------------------------
# JSON Lines (spec/tape.md §5). Numbers are written in shortest round-trip form
# (Julia's `repr` of a Float64), so a tape read back is bitwise the tape written.

_jnum(x::Float64) = isfinite(x) ? repr(x) : error("non-finite number $x cannot be written to a tape")
_jnum(x::Integer) = string(x)
_jstr(s::AbstractString) = JSON.json(String(s))
_jbool(b::Bool) = b ? "true" : "false"

function _jline(io::IO, r::LeafRecord)
    steps = join(("[" * _jnum(t) * ", " * _jnum(h) * "]" for (t, h) in r.steps), ", ")
    print(
        io, "{\"path\": ", _jstr(r.path), ", \"node\": \"leaf\", \"t\": ", _jnum(r.t), ", \"dt\": ", _jnum(r.dt),
        ", \"steps\": [", steps, "], \"accepted\": ", r.accepted, ", \"rejected\": ", r.rejected,
        ", \"retcode\": ", _jstr(r.retcode)
    )
    if !isempty(r.clips)
        clips = join(("[" * string(k) * ", [" * join(string.(idx), ", ") * "]]" for (k, idx) in r.clips), ", ")
        print(io, ", \"clips\": [", clips, "]")
    end
    if r.cells !== nothing
        print(io, ", \"cells\": {\"accepted\": [", join(string.(r.cells[1]), ", "), "], \"rejected\": [", join(string.(r.cells[2]), ", "), "]}")
    end
    if r.shards !== nothing
        sh = map(r.shards) do x
            c = x.cells === nothing ? "" : "\"cells\": [" * join(string.(x.cells), ", ") * "], "
            st = join(("[" * _jnum(t) * ", " * _jnum(h) * "]" for (t, h) in x.steps), ", ")
            "{" * c * "\"steps\": [" * st * "], \"accepted\": " * string(x.accepted) * ", \"rejected\": " * string(x.rejected) * "}"
        end
        print(io, ", \"shards\": [", join(sh, ", "), "]")
    end
    return print(io, "}")
end
function _jline(io::IO, r::MapRecord)
    print(
        io, "{\"path\": ", _jstr(r.path), ", \"node\": \"map\", \"t\": ", _jnum(r.t),
        ", \"dt\": ", _jnum(r.dt), ", \"mask\": [", join(map(_jbool, r.mask), ", "), "]"
    )
    r.eval_time === nothing || print(io, ", \"eval_time\": ", _jnum(r.eval_time))
    return print(io, "}")
end
_jline(io::IO, r::SubcycleRecord) = print(
    io, "{\"path\": ", _jstr(r.path), ", \"node\": \"subcycle\", \"t\": ",
    _jnum(r.t), ", \"dt\": ", _jnum(r.dt), ", \"n\": ", r.n,
    isempty(r.groups) ? "" : ", \"groups\": [" * join(r.groups, ", ") * "]", "}"
)
_jline(io::IO, r::MacroRecord) = print(
    io, "{\"path\": ", _jstr(r.path), ", \"node\": \"macro\", \"t\": ", _jnum(r.t),
    ", \"dt\": ", _jnum(r.dt), ", \"reason\": ", _jstr(r.reason), "}"
)

"""Write a tape as JSON Lines, one object per invocation in execution order."""
function write_tape(io::IO, tape::Tape)
    if !isempty(tape.epochs)
        ep = map(tape.epochs) do (t, recs)
            rs = join((_jstr(n) * ": [" * join(_jnum.(recs[n]), ", ") * "]" for n in sort!(collect(keys(recs)))), ", ")
            "{\"t\": " * _jnum(t) * ", \"records\": {" * rs * "}}"
        end
        print(io, "{\"path\": \"epochs\", \"node\": \"epochs\", \"epochs\": [", join(ep, ", "), "]}\n")
    end
    for r in tape.records
        _jline(io, r)
        print(io, "\n")
    end
    return
end
write_tape(path::AbstractString, tape::Tape) = open(io -> write_tape(io, tape), path, "w")
tape_string(tape::Tape) = sprint(write_tape, tape)

_f(x) = Float64(x)

"""Read a tape written by [`write_tape`](@ref)."""
function read_tape(io::IO)
    tape = Tape()
    for line in eachline(io)
        isempty(strip(line)) && continue
        d = JSON.parse(line)
        node = d["node"]
        if node == "epochs"
            for e in d["epochs"]
                push!(tape.epochs, _f(e["t"]) => Dict{String, Vector{Float64}}(String(n) => Float64[_f(x) for x in v] for (n, v) in e["records"]))
            end
        elseif node == "leaf"
            steps = NTuple{2, Float64}[(_f(s[1]), _f(s[2])) for s in d["steps"]]
            clips = Pair{Int, Vector{Int}}[Int(c[1]) => Int.(c[2]) for c in get(d, "clips", [])]
            rec = LeafRecord(
                d["path"], _f(d["t"]), _f(d["dt"]), steps, Int(d["accepted"]), Int(d["rejected"]),
                d["retcode"], clips
            )
            if haskey(d, "cells")
                rec.cells = (Int.(d["cells"]["accepted"]), Int.(d["cells"]["rejected"]))
            end
            if haskey(d, "shards")
                rec.shards = ShardRecord[
                    ShardRecord(
                        haskey(x, "cells") ? Int.(x["cells"]) : nothing,
                        NTuple{2, Float64}[(_f(s[1]), _f(s[2])) for s in x["steps"]], Int(x["accepted"]), Int(x["rejected"])
                    ) for x in d["shards"]
                ]
            end
            push!(tape, rec)
        elseif node == "map"
            eval_time = haskey(d, "eval_time") ? _f(d["eval_time"]) : nothing
            push!(tape, MapRecord(d["path"], _f(d["t"]), _f(d["dt"]), Bool.(d["mask"]), eval_time))
        elseif node == "subcycle"
            push!(tape, SubcycleRecord(d["path"], _f(d["t"]), _f(d["dt"]), Int(d["n"]), Int.(get(d, "groups", Int[]))))
        elseif node == "macro"
            push!(tape, MacroRecord(d["path"], _f(d["t"]), _f(d["dt"]), d["reason"]))
        elseif node == "solve"
            active = Dict{String, NTuple{3, Vector{Int}}}(
                String(z) => (Int.(get(a, "lower", Int[])), Int.(get(a, "upper", Int[])), Int.(get(a, "degenerate", Int[])))
                    for (z, a) in get(d, "active", Dict{String, Any}())
            )
            push!(tape, SolveRecord(d["path"], _f(d["t"]), _f(d["dt"]), Float64.(d["z"]), Int(d["iterations"]), String.(d["recover"]), active, Float64[_f(x) for x in get(d, "last_pass", Any[])]))
        else
            error("unknown tape node kind '$node'")
        end
    end
    return tape
end
"""`read_tape(s::AbstractString)`: parse a tape from its JSON Lines text."""
read_tape(s::AbstractString) = read_tape(IOBuffer(s))

# ---------------------------------------------------------------------------
# Checkpoints (spec/tape.md §4)

"""
    Checkpoint

Everything needed to resume the forward run bitwise at a macro-step
boundary: the state, every leaf's controller state (spec/methods.md §8.6),
and the macro step index and time. M1 has no `every` or `solve` nodes, so
their parts are empty.
"""
struct Checkpoint
    index::Int
    t::Float64
    u::Vector{Float64}
    controllers::Dict{String, ControllerState}
    # A `dt_scope` `cell` or `shard` leaf's per-unit controller states and,
    # under `shard`, its composition (spec/partitioning.md §11), by leaf id.
    units::Dict{String, Any}
    # The parameters the macro step that starts here runs with, when maps
    # with parameter targets have changed them (D146); `nothing` otherwise.
    p::Union{Nothing, Vector{Float64}}
    # Each frozen `every` entry's held tendency (D145), by leaf id, in the
    # order of the leaf's frozen operators.
    frozen::Dict{String, Vector{Any}}
end
Checkpoint(index, t, u, controllers, units, p) = Checkpoint(index, t, u, controllers, units, p, Dict{String, Vector{Any}}())
Checkpoint(index, t, u, controllers, units) = Checkpoint(index, t, u, controllers, units, nothing)
Checkpoint(index, t, u, controllers) = Checkpoint(index, t, u, controllers, Dict{String, Any}())

"""Indexed process-local checkpoints in a temporary file; only offsets stay in memory."""
struct FileCheckpoints <: AbstractVector{Checkpoint}
    path::String
    offsets::Vector{Int64}
end
Base.size(c::FileCheckpoints) = (length(c.offsets),)
Base.IndexStyle(::Type{FileCheckpoints}) = IndexLinear()
function Base.getindex(c::FileCheckpoints, i::Int)
    pos = c.offsets[i]
    return open(c.path, "r") do io
        seek(io, pos)
        deserialize(io)::Checkpoint
    end
end

save_checkpoint!(checkpoints, ::Nothing, cp) = push!(checkpoints, cp)
function save_checkpoint!(checkpoints::FileCheckpoints, io::IO, cp)
    # Serialize first so a single write reports how much of the record reached the stream.
    buffer = IOBuffer()
    serialize(buffer, cp)
    record = take!(buffer)
    pos = position(io)
    written = write(io, record)
    written == length(record) || error("short write to checkpoint file $(checkpoints.path): wrote $written of $(length(record)) bytes")
    flush(io)
    return push!(checkpoints.offsets, pos)
end
