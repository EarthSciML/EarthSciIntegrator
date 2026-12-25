# The Jacobians `newton.chord: "subcycle"` keeps (spec/methods.md §15.3, D310).

"""
    KeptChords()

The Jacobians of `newton.chord: "subcycle"` (spec/methods.md §15.3, D310) in
one invocation of a subcycle, or of one group of it: by solve node, each
block's last formed rows, unscaled (`nothing` for a block that has none; one
block without a convergence per block). Every solve of a trial starts with
those held at the trial's start, `at`; those its runs form go to `next`,
which an accepted trial hands on (`accept_chords!`) and a discarded run gives
up (`discard_chords!`).
"""
struct KeptChords
    at::Dict{String, Vector{Any}}
    next::Dict{String, Vector{Any}}
end
KeptChords() = KeptChords(Dict{String, Vector{Any}}(), Dict{String, Vector{Any}}())

accept_chords!(::Nothing) = nothing
discard_chords!(::Nothing) = nothing
clear_chords!(::Nothing) = nothing

function _copy_chords!(to, from)
    empty!(to)
    for (id, blocks) in from
        to[id] = copy(blocks)
    end
    return nothing
end
accept_chords!(k::KeptChords) = _copy_chords!(k.at, k.next)
discard_chords!(k::KeptChords) = _copy_chords!(k.next, k.at)
"""The regime changed, and the solves' equations with it: every solve forms its own Jacobian again."""
clear_chords!(k::KeptChords) = (empty!(k.at); empty!(k.next); nothing)

"""`f(kept)` with its own [`KeptChords`](@ref); a subcycle inside another has its own."""
function with_kept_chords(f, enabled = true)
    enabled || return f(nothing)
    kept = KeptChords()
    return task_local_storage(() -> f(kept), :esi_kept_chords, kept)
end
_current_chords() = get(task_local_storage(), :esi_kept_chords, nothing)::Union{Nothing, KeptChords}

"""The Jacobians node `id`'s solve starts with, for its `ng` blocks, or `nothing`."""
function held_chords(id, ng)
    k = _current_chords()
    blocks = k === nothing ? nothing : get(k.at, id, nothing)
    return blocks === nothing || length(blocks) != ng || all(isnothing, blocks) ? nothing : blocks
end

"""Node `id` formed the rows `J` of the blocks `need` in the run in progress; `grp` is each row's block."""
function keep_chords!(id, grp, need, J)
    k = _current_chords()
    k === nothing && return nothing
    ng = length(need)
    blocks = get(k.next, id, nothing)
    if blocks === nothing || length(blocks) != ng
        blocks = k.next[id] = Vector{Any}(nothing, ng)
    end
    for b in 1:ng
        need[b] && (blocks[b] = empty(J))
    end
    for (rc, v) in J
        blocks[grp[rc[1]]][rc] = v
    end
    return nothing
end
