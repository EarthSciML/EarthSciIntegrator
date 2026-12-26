# What the replay of a macro step keeps for the reverse pass (docs/architecture.md §10).
#
# The reverse pass replays each macro step from its checkpoint and then runs
# the adjoint of each recorded step. The adjoint step needs the stages the
# replay just computed and, for a Rosenbrock step, the factors of W and the
# Jacobian values at the step's start. They are kept with the step's record
# instead of being computed again, up to a limit on their total size per macro
# step; a step past the limit computes them again, to the same bits.

"""
    KeptStep

What a replayed step leaves for its adjoint: `stages`, as the method's stage
function returned them, and `bands`, the planned operators' Jacobian values at
the step's start ([`take_bands!`](@ref)).
"""
mutable struct KeptStep
    stages::Any
    bands::Vector{Any}
end
KeptStep() = KeptStep(nothing, Any[])

"""The most the replay of one macro step keeps for its adjoint, in bytes."""
const KEPT_STEPS_LIMIT = Ref(2 * 1024^3)

"""The room left for the steps of one macro step."""
mutable struct KeptRoom
    left::Int
end

const KEPT_ROOM_KEY = :EarthSciIntegrator_kept_room

"""`f()` with the replayed steps kept for their adjoints, within the limit."""
with_kept_steps(f) = task_local_storage(f, KEPT_ROOM_KEY, KeptRoom(KEPT_STEPS_LIMIT[]))

kept_room() = get(task_local_storage(), KEPT_ROOM_KEY, nothing)::Union{Nothing, KeptRoom}

_kept_bytes(k::KeptStep) = _owned_bytes(k.stages) + sum(b -> sizeof(b.u) + sizeof(b.p) + sizeof(b.vals), k.bands; init = 0)

"""
The bytes of the arrays `x` holds: a step's stage vectors and factors, with the
matrices a factorization saved. A layout, which every step's factors share,
counts for nothing and is not walked: its size grows with the cells.
"""
_owned_bytes(::Structure) = 0
_owned_bytes(x::Union{Tuple, NamedTuple}) = sum(_owned_bytes, x; init = 0)
# Include unused capacity, notably the space reserved by sparse LU.
_array_bytes(x::Array) = isdefined(Core, :Memory) ? sizeof(x.ref.mem) : sizeof(x)
_owned_bytes(x::Array) = _array_bytes(x) + (isbitstype(eltype(x)) ? 0 : sum(i -> isassigned(x, i) ? _owned_bytes(x[i]) : 0, eachindex(x); init = 0))
# Rosenbrock stages can reuse the preceding state and RHS buffers.
function _owned_bytes(x::Vector{<:Vector})
    bytes = _array_bytes(x)
    previous = nothing
    for i in eachindex(x)
        isassigned(x, i) || continue
        x[i] === previous || (bytes += _owned_bytes(x[i]))
        previous = x[i]
    end
    return bytes
end
_owned_bytes(x::AbstractDict) = sum(_owned_bytes, values(x); init = 0)
_owned_bytes(x::T) where {T} = isbitstype(T) ? 0 : sum(i -> isdefined(x, i) ? _owned_bytes(getfield(x, i)) : 0, 1:fieldcount(T); init = 0)

"""Charge this step's actual storage, including any numerical fallback factors."""
function fit_kept!(room::KeptRoom, keep::KeptStep)
    bytes = _kept_bytes(keep)
    bytes <= room.left || return nothing
    room.left -= bytes
    return keep
end

_keep_stages!(::Nothing, st) = nothing
_keep_stages!(k::KeptStep, st) = (k.stages = st; nothing)

"""The stages `kept` holds, else those `compute()` gives."""
_stages_of(::Nothing, compute) = compute()
_stages_of(k::KeptStep, compute) = k.stages === nothing ? compute() : k.stages

# Operators other than planned ones keep nothing.
clear_bands!(ops) = nothing
take_bands!(bands, ops) = bands
