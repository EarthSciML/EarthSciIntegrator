# The groups of a grouped subcycle as lanes (spec/partitioning.md §3.5): the
# evaluations that the groups of a batch make at the same position of their
# child are one call of the document's program at all their cells. Each lane
# runs its group's own code in a task of its own, and only an evaluation at
# the group's cell differs: the lane puts its inputs at its cell, waits for
# the call, and reads its results there. So a lane's arithmetic is that of the
# group run alone, whatever the batch. docs/architecture.md says why lanes
# wait in tasks here.

"""
How the evaluations of a subcycle's groups are served: `on`; `sizes`, the
cells that one pass through a program can take, ascending; and `masked`,
whether a call has a place for every lane of the batch, also for those that do
not take part. None changes a result.
"""
mutable struct LaneCalls
    on::Bool
    sizes::Vector{Int}
    masked::Bool
end
const LANE_CALLS = LaneCalls(true, [4, 8], false)

"""The process's counts of calls served to lanes, of the evaluations in them, and of the times the driver resumed a lane."""
const LANE_STATS = [Threads.Atomic{Int}(0) for _ in 1:3]

"""
A document's program at the cells of a batch, built for passes of `size`
cells, with its workspace. The fields have no concrete type: the programs are
large immutable objects, which a typed field would copy at every use.
"""
struct PassProgram
    size::Int
    program::Any
    work::Any
end

"""
A document's program at the cells of a batch: its build at each size of a pass
(`programs`, ascending), the buffers `w` that every lane fills
at its own cell, each lane's parameters `P`, and `own`, the program's
parameters that a lane may have for itself, those bound to a step length.
"""
mutable struct SharedCall
    const programs::Vector{PassProgram}
    const lanes::Any                 # the lane program of the largest size
    const w::DocWorkspace
    const own::Vector{Int}
    const P::Vector{Vector{Float64}}
    # The program takes one time and one value of each parameter per call.
    uniform::Bool
end

"""One group of a batch, as its task and the batch's driver see it."""
mutable struct GroupLane
    const batch::Any
    const index::Int                 # in the batch
    const resume::Channel{Symbol}
    # Where its group is: the runs its control has made, and the position in
    # the run in progress.
    cycle::Int
    position::Int
    # In a solve, the documents it evaluated: only a solve's first evaluation
    # of a document is known before the node runs.
    solve::Union{Nothing, Vector{Any}}
    # The evaluation it waits for, and how it goes on.
    call::Union{Nothing, SharedCall}
    program::Union{Nothing, GroupCellProgram}
    time::Float64
    set::Any
    outcome::Symbol
    done::Bool
    paused::UInt64                  # wait time less its share of calls
    # What the test of the groups' writes compares (`GROUP_WRITE_CHECK`): a
    # state and its values before a node, for each node that is running.
    const watched::Vector{Tuple{Any, Any}}
    # Its values in the bound parameter vectors that the lanes of a batch
    # share (`group_bound_params`): by node and use, a vector, the bound
    # positions in it, and the values there.
    const bound::Dict{Tuple{String, Bool}, Tuple{Any, Vector{Int}, Any}}
end
GroupLane(batch, index) =
    GroupLane(batch, index, Channel{Symbol}(1), 0, 0, nothing, nothing, nothing, NaN, nothing, :served, false, 0, Tuple{Any, Any}[], Dict{Tuple{String, Bool}, Tuple{Any, Vector{Int}, Any}}())

struct LaneBatch
    lanes::Vector{GroupLane}
    # The lane that was resumed last is back: it waits again or has ended.
    back::Channel{Nothing}
    calls::IdDict{Any, Union{Nothing, SharedCall}}
    bound::Set{Int}                  # the parameters bound to a step length
end

"""Ends a lane whose batch ends before it: its driver failed or was interrupted."""
struct LaneStopped <: Exception end

current_lane() = get(task_local_storage(), :esi_group_lane, nothing)::Union{Nothing, GroupLane}

"""The lane begins the next run of its group's control."""
function next_cycle!()
    l = current_lane()
    l === nothing || (l.cycle += 1; l.position = 0)
    return nothing
end

"""The lane is at position `i` of its run."""
function at_position!(i::Int)
    l = current_lane()
    l === nothing || (l.position = i)
    return nothing
end

"""Run `f`, a solve node's run: after its first evaluation of a document, those of that document are its own."""
function in_lane_solve(f)
    l = current_lane()
    l === nothing && return f()
    outer, l.solve = l.solve, Any[]
    try
        return f()
    finally
        l.solve = outer
    end
end

"""
Run `f`, which advances the state `u`, whose values were `before`. Where the
current lane waits in it, `before` takes what the other lanes change in `u`,
so that it differs from `u` afterwards only where this lane wrote. It takes
every such change, also one that is a fault of its writer: that lane's own
`before` does not take it.
"""
function watched_state(f, before, u)
    l = current_lane()
    l === nothing && return f()
    push!(l.watched, (u, before))
    try
        return f()
    finally
        pop!(l.watched)
    end
end

"""
Keep what the current lane wrote at the positions `at` of the shared vector
`q`, which it uses as `key`: it finds these values there again after each wait.
"""
function keep_bound!(key, q, at)
    l = current_lane()
    l === nothing && return nothing
    kept = get(l.bound, key, nothing)
    if kept === nothing || kept[1] !== q
        kept = l.bound[key] = (q, collect(Int, at), q[collect(Int, at)])
    end
    _copy_bound!(kept[3], eachindex(kept[3]), q, kept[2])
    return nothing
end

function _copy_bound!(to, at, from, is)
    for (i, j) in zip(at, is)
        to[i] = from[j]
    end
    return nothing
end

# Wait for the driver: how the lane goes on.
function _wait!(l::GroupLane)
    outcome = _wait_watched!(l)
    # The other lanes left their own step lengths there.
    for (q, at, kept) in values(l.bound)
        _copy_bound!(q, at, kept, eachindex(kept))
    end
    return outcome
end

function _wait_watched!(l::GroupLane)
    held = isempty(l.watched) ? nothing : [copy(u) for (u, _) in l.watched]
    start = _profile_active() ? time_ns() : nothing
    put!(l.batch.back, nothing)
    outcome = take!(l.resume)
    start === nothing || (l.paused += time_ns() - start)
    held === nothing && return outcome
    for ((u, before), was) in zip(l.watched, held), j in eachindex(u)
        # An element that this lane has changed itself stays different.
        was[j] === u[j] || was[j] !== before[j] || (before[j] = u[j])
    end
    return outcome
end

"""
The shared call in which the current lane evaluates document `d` with the
group's program `gc`, or `nothing` where it evaluates alone: outside a batch,
at more cells than its own, after a solve's start, or for a program that
cannot be called at several cells.
"""
function shared_call(d::PlanDocument, gc)
    gc isa GroupCellProgram || return nothing
    l = current_lane()
    (l === nothing || size(gc.cells, 2) != 1) && return nothing
    if l.solve !== nothing
        any(x -> x === d.pool, l.solve) && return nothing
        push!(l.solve, d.pool)
    end
    b = l.batch::LaneBatch
    return get!(() -> _shared_call(b, d, gc), b.calls, d.pool)
end

# The sizes of a pass for a batch: none is wider than it needs.
function _lane_sizes(b::LaneBatch)
    k = findfirst(>=(length(b.lanes)), LANE_CALLS.sizes)
    return k === nothing ? copy(LANE_CALLS.sizes) : LANE_CALLS.sizes[1:k]
end

# The passes that take `n` cells, each as the position of its size and its
# cells: the largest size as often as it is full, then the smallest that holds
# the rest. A program may compute the places of a pass that no cell takes, so
# a pass is no wider than its cells need.
function lane_passes(sizes, n::Int)
    out = Tuple{Int, UnitRange{Int}}[]
    at = 0
    while at < n
        k = something(findfirst(>=(n - at), sizes), length(sizes))
        m = min(sizes[k], n - at)
        push!(out, (k, (at + 1):(at + m)))
        at += m
    end
    return out
end

function _shared_call(b::LaneBatch, d::PlanDocument, gc::GroupCellProgram)
    own = Int[j for (j, i) in enumerate(d.pidx) if i in b.bound]
    shared, sizes = gc.shared, _lane_sizes(b)
    # Programs and buffers that no batch holds, or `nothing` for a program
    # that cannot be built.
    free = lock(() -> get!(() -> Any[], shared.lanes, (own, sizes)), shared.lock)
    entry = lock(() -> isempty(free) ? missing : pop!(free), shared.lock)
    if entry === missing
        names = String[x.name for x in EarthSciAST.parameters(d.prog)]
        entry = try
            programs = map(sizes) do chunk
                cp = EarthSciAST.cell_program(d.prog, gc.sets; chunk, inputs = names[own])
                PassProgram(chunk, cp, EarthSciAST.rhs_workspace(cp))
            end
            (programs, last(programs).program.lanes, DocWorkspace(d.prog, d.nslots, length(d.pidx)))
        catch err
            err isa EarthSciAST.EarthSciASTError || rethrow()
            nothing
        end
    end
    if entry === nothing
        lock(() -> push!(free, nothing), shared.lock)
        return nothing
    end
    programs, lanes, w = entry
    return SharedCall(programs, lanes, w, own, [zeros(length(d.pidx)) for _ in b.lanes], false)
end

# The programs and buffers of a batch that ended, for the next one.
function _release_calls!(b::LaneBatch, programs::CellPrograms)
    for (pool, c) in b.calls
        c === nothing && continue
        shared = programs.progs[pool]::SharedCellProgram
        lock(() -> push!(shared.lanes[(c.own, _lane_sizes(b))], (c.programs, c.lanes, c.w)), shared.lock)
    end
    return nothing
end

"""
The lane's inputs are at its cell of `c`'s buffers: wait for the call that
evaluates it. A lane at fault for a failed call evaluates alone, which fails
as its group alone does.
"""
function lane_rhs!(c::SharedCall, gc::GroupCellProgram, t::Float64, set)
    l = current_lane()::GroupLane
    l.call, l.program, l.time, l.set = c, gc, t, set
    outcome = _wait!(l)
    outcome === :alone && _alone!(l, c)
    outcome === :stop && throw(LaneStopped())
    outcome === :refused && throw(
        ConfigError(
            "a call at the cells of several groups failed, but each of these groups alone gave a result: " *
                "the run takes neither (spec/partitioning.md §3.5)"
        )
    )
    return nothing
end

_alone!(l::GroupLane, c::SharedCall) =
    group_cells_rhs!(l.program, c.w.du, c.w.U, c.w.aux, c.P[l.index], l.time, l.set)

_bits(x::Float64) = reinterpret(UInt64, x)

# Keep first-seen order and compare array sets by identity. Parameter
# values (and uniform times) must agree bit for bit.
function _lane_parts(c::SharedCall, ls)
    parts = Vector{GroupLane}[]
    for l in ls
        # Bound the linear search even when every group has its own time.
        length(parts) == 8 && return _hashed_lane_parts(c, ls)
        k = findfirst(part -> _same_call(c, first(part), l), parts)
        k === nothing ? push!(parts, GroupLane[l]) : push!(parts[k], l)
    end
    return parts
end

function _hashed_lane_parts(c::SharedCall, ls)
    parts = Vector{GroupLane}[]
    sets = IdDict{Any, Dict{Vector{UInt64}, Vector{GroupLane}}}()
    for l in ls
        byvalue = get!(valtype(sets), sets, l.set)
        p = c.P[l.index]
        key = UInt64[_bits(p[j]) for j in eachindex(p) if c.uniform || !(j in c.own)]
        c.uniform && push!(key, _bits(l.time))
        part = get!(byvalue, key) do
            push!(parts, GroupLane[])
            last(parts)
        end
        push!(part, l)
    end
    return parts
end

function _same_call(c::SharedCall, a::GroupLane, b::GroupLane)
    a.set === b.set || return false
    c.uniform && _bits(a.time) != _bits(b.time) && return false
    return _same_shared(c.P[a.index], c.P[b.index], c.uniform ? () : c.own)
end

# Whether two lanes' parameters agree outside their own ones, `own`.
function _same_shared(p, q, own)
    length(p) == length(q) || return false
    for j in eachindex(p, q)
        _bits(p[j]) == _bits(q[j]) || j in own || return false
    end
    return true
end

function _lanes_rhs!(c::SharedCall, ls::Vector{GroupLane}, width::Int)
    # A masked lane's place holds the first lane's cell again.
    at(k) = ls[k <= length(ls) ? k : 1]
    n = max(width, length(ls))
    p, w = c.P[ls[1].index], c.w
    for (size, part) in lane_passes([x.size for x in c.programs], n)
        if length(part) == 1
            # As the group's own evaluation, whose program has one place.
            _alone!(at(only(part)), c)
            continue
        end
        cp, cw = c.programs[size].program, c.programs[size].work
        cells = reduce(hcat, [at(k).program.cells for k in part])
        if c.uniform
            EarthSciAST.rhs!(w.du, cp, cw, w.U, w.aux, p, ls[1].time, ls[1].set, cells)
        else
            inputs = Float64[c.P[at(k).index][j] for j in c.own, k in part]
            EarthSciAST.rhs!(w.du, cp, cw, w.U, w.aux, p, Float64[at(k).time for k in part], ls[1].set, cells; inputs)
        end
    end
    Threads.atomic_add!(LANE_STATS[1], 1)
    Threads.atomic_add!(LANE_STATS[2], length(ls))
    return nothing
end

# Whether `f` returns: a failure is a lane's to raise again, never the driver's.
function _returns(f)
    try
        f()
        return true
    catch err
        err isa InterruptException && rethrow()
        return false
    end
end

# Restore batch order in work linear in the participating lanes, even when
# arrivals interleave. Stable passes on successive bytes of positive indices.
function _order_lanes!(ls)
    issorted(ls; by = l -> l.index) && return ls
    src, dst = ls, similar(ls)
    counts = zeros(Int, 256)
    bits = 8 * sizeof(Int) - leading_zeros(maximum(l -> l.index, ls))
    for shift in 0:8:(bits - 1)
        fill!(counts, 0)
        bucket(l) = ((l.index >> shift) & 255) + 1
        for l in src
            counts[bucket(l)] += 1
        end
        cumsum!(counts, counts)
        for l in Iterators.reverse(src)
            k = bucket(l)
            dst[counts[k]] = l
            counts[k] -= 1
        end
        src, dst = dst, src
    end
    return src === ls ? ls : copyto!(ls, src)
end

"""
Evaluate the lanes `ls`, which wait for the same document, and set how each
goes on. A failed call is not made again as it was: each lane is evaluated
alone, to find those at fault, and the others are called without them.
"""
function serve_lanes!(b::LaneBatch, c::SharedCall, ls::Vector{GroupLane})
    width = LANE_CALLS.masked ? length(b.lanes) : 0
    parts = _lane_parts(c, ls)
    for (i, part) in enumerate(parts)
        if !c.uniform && refuses_lane_values(c, part)
            c.uniform = true
            remaining = reduce(vcat, parts[i:end])
            return serve_lanes!(b, c, _order_lanes!(remaining))
        end
        start = _profile_active() ? time_ns() : nothing
        try
            if _returns(() -> _lanes_rhs!(c, part, width))
                foreach(l -> l.outcome = :served, part)
                continue
            end
            sound = filter(l -> _returns(() -> _alone!(l, c)), part)
            foreach(l -> l.outcome = :alone, part)
            served = length(sound) < length(part) && !isempty(sound) && _returns(() -> _lanes_rhs!(c, sound, width))
            foreach(l -> l.outcome = served ? :served : :refused, sound)
        finally
            # Credit each suspended node and document its share exactly once.
            if start !== nothing
                share = (time_ns() - start) ÷ length(part)
                for l in part
                    l.paused -= share
                end
            end
        end
    end
    return nothing
end

# Whether the program takes one time and one value of each parameter per call
# and the lanes differ in one, by its own check.
function refuses_lane_values(c::SharedCall, ls)
    a = ls[1]
    p = c.P[a.index]
    all(l -> _bits(l.time) == _bits(a.time) && all(j -> _bits(c.P[l.index][j]) == _bits(p[j]), c.own), ls) && return false
    lp, n = c.lanes, length(ls)
    try
        EarthSciAST._lane_check_times(lp, Float64[l.time for l in ls], n, n)
        EarthSciAST._lane_check_inputs(lp, p, Float64[c.P[l.index][j] for j in c.own, l in ls], n)
        return false
    catch err
        err isa ArgumentError || rethrow()
        return true
    end
end

"""
    run_lanes(f, n, bound, programs) -> nothing

Run `f(i)` for `i` in `1:n` as the lanes of one batch, on this task's thread.
One lane runs at a time. The driver resumes them by lane number; each runs
until it has ended or waits for an evaluation. Then it serves the lanes that
are furthest back in the cycle of positions, those that wait for the same
document together, and resumes them. `f` keeps its own failures; a failure of
the driver ends every lane.
"""
function run_lanes(f, n::Int, bound::Set{Int}, programs::CellPrograms)
    b = LaneBatch(GroupLane[], Channel{Nothing}(1), IdDict{Any, Union{Nothing, SharedCall}}(), bound)
    append!(b.lanes, [GroupLane(b, i) for i in 1:n])
    outer = copy(task_local_storage())
    tasks = map(b.lanes) do l
        t = Task() do
            merge!(task_local_storage(), outer)
            task_local_storage(:esi_group_lane, l)
            try
                f(l.index)
            finally
                l.done = true
                put!(b.back, nothing)
            end
        end
        # It stays on the thread of the task that starts it.
        t.sticky = true
        t
    end
    waiting = SortedDict{Tuple{Int, Int}, Vector{GroupLane}}()
    function enqueue(l)
        return l.done || push!(get!(Vector{GroupLane}, waiting, (l.cycle, l.position)), l)
    end
    try
        for (l, t) in zip(b.lanes, tasks)
            schedule(t)
            take!(b.back)
            enqueue(l)
        end
        while !isempty(waiting)
            now = pop!(waiting, first(waiting).first)
            # Lanes can arrive at the same position in different rounds.
            _order_lanes!(now)
            calls = OrderedDict{SharedCall, Vector{GroupLane}}()
            for l in now
                push!(get!(Vector{GroupLane}, calls, l.call::SharedCall), l)
            end
            for (c, ls) in calls
                serve_lanes!(b, c, ls)
            end
            for l in now
                _resume!(b, l, l.outcome)
                enqueue(l)
            end
        end
    finally
        for (l, t) in zip(b.lanes, tasks)
            istaskstarted(t) || continue
            while !l.done
                _resume!(b, l, :stop)
            end
        end
    end
    foreach(wait, tasks)
    _release_calls!(b, programs)
    return nothing
end

function _resume!(b::LaneBatch, l::GroupLane, how::Symbol)
    Threads.atomic_add!(LANE_STATS[3], 1)
    put!(l.resume, how)
    take!(b.back)
    return nothing
end
