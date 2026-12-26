# What the replay of a macro step keeps for the reverse pass (D314).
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

_kept_bytes(k::KeptStep) = Base.summarysize(k.stages) + sum(b -> sizeof(b.u) + sizeof(b.p) + sizeof(b.vals), k.bands; init = 0)

"""
`keep` when it fits in `room`, which it then takes from, else `nothing`. The
steps of an invocation have one size, so the first one's, in `size`, stands
for the others.
"""
function fit_kept!(room::KeptRoom, keep::KeptStep, size::Ref{Int})
    size[] == 0 && (size[] = _kept_bytes(keep))
    size[] <= room.left || return nothing
    room.left -= size[]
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
