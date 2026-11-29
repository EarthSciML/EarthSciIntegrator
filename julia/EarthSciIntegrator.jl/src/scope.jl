# `dt_scope: cell` and `shard` (spec/partitioning.md §2.3, §2.4).
#
# A scoped leaf integrates **units**, each an independent initial-value
# problem with its own controller: one cell under `cell`, one shard (a set of
# cells) under `shard`. A unit is integrated by an ordinary leaf
# ([`leaf_forward`](@ref)) over the unit's own state vector (species-major
# over its cells), whose operators ([`UnitOperator`](@ref)) evaluate the
# leaf's operators at the unit's cells only, with the rest of the model state
# the leaf's constants. So every method, controller, stop rule and domain
# check is the one a whole leaf uses (spec/methods.md), applied per unit.
#
# Executors (§4) are tasks on Julia's threads: each takes units from a shared
# counter, in unit order, and integrates each with a unit leaf it owns; units
# share nothing while they run, so the thread count, the order in which units
# are taken and the lane capacity change no result (§9.1). Under `cell` the
# shards only group cells into work; under `shard` they are the units, and
# re-sharding (§6.2) changes them at macro-step boundaries from each cell's
# share of its shard's squared error ratios.
#
# Lane pools (§3.2). Under `cell` each executor runs a pool of `capacity`
# lanes, one task per lane, each integrating the cells it takes from the shared
# queue; every evaluation a lane needs is posted to the pool's [`Batcher`] and,
# once every active lane has posted one, they are served together: one
# lane-program call per document, forcing set and parameter vector, each lane at
# its own time (U19, EarthSciAST's `rhs!` with a vector of times). A lane's
# value depends only on its own inputs (§3.1 rule 4), so how the lanes are
# grouped changes no value. Under `shard` a unit's cells step together and are
# evaluated `capacity` at a time; a remainder is padded by the program (rule 2).

# ---------------------------------------------------------------------------
# Lane programs (spec/partitioning.md §3)

"""The lane programs built so far, by derived document (its path and bytes' hash) and lane capacity."""
const _LANE_PROGRAMS = Dict{Tuple{String, String, Int}, Any}()
const _LANE_LOCK = ReentrantLock()

"""
    lane_program(d::PlanDocument, sets, capacity) -> LaneProgram

EarthSciAST's lane program (`lanes(prog, :cells, sets; chunk = capacity)`) of
the derived document `d`'s program, the one its build made (the document is
loaded once, spec/operator-interface.md §8.1), compiled natively. Built once
per document and capacity, and shared by every thread and every run that uses
that document (it is reentrant across workspaces).
"""
function lane_program(d::PlanDocument, sets::Vector{String}, capacity::Int)
    key = (d.path, bytes2hex(sha256(read(d.path))), capacity)
    return lock(_LANE_LOCK) do
        get!(() -> EarthSciAST.lanes(d.prog, :cells, sets; chunk = capacity), _LANE_PROGRAMS, key)
    end
end

"""A workspace of a [`LaneDoc`](@ref): EarthSciAST's, and the lane buffers of one call."""
struct LaneWork{W}
    ws::W
    u::Vector{Float64}
    aux::Vector{Float64}
    du::Vector{Float64}
    P::Vector{Float64}
    cells::Matrix{Int32}
end

"""
    LaneDoc

One derived document of a planned operator over the cells of one leaf: its
lane program `lp` of capacity `L`, the model parameter each of the program's
parameters takes (`pidx`), and where each lane block of `u` takes its value
at a cell (`fill`, `(block offset, species, start)`: the unit's state of leaf
species `species` when it is positive, else the model state at canonical DOF
`start + cell - 1`, a constant of the leaf). A block with no entry (a band
field) is zero, as in the whole-domain evaluation. Workspaces are pooled.
"""
struct LaneDoc{P}
    lp::P
    L::Int
    pidx::Vector{Int}
    fill::Vector{NTuple{3, Int}}
    nu::Int
    na::Int
    offsets::Dict{String, Int}
    pool::Vector{Any}
    # The forcing set of a call without data, built once, so that every lane
    # takes the same set and lanes batch (§3.2); `nothing` when the program
    # reads data.
    empty::Union{Nothing, EarthSciAST.ForcingSet}
    # The sets of the resident epochs (§7), by forcing key; a set whose
    # epochs the forcing runtime has dropped is dropped too.
    sets::Dict{NTuple{2, Int}, EarthSciAST.ForcingSet}
    lock::ReentrantLock
end

function LaneDoc(lp, L::Int, pnames::Vector{String}, species::Vector{String}, layout::DofLayout, ncells::Int, what)
    lay = EarthSciAST.lane_layout(lp)
    isempty(lay.aux) || throw(ConfigError("$what: its lane program has auxiliary blocks $(join((b.name for b in lay.aux), ", ")), which a leaf's lane pool does not fill"))
    pindex = Dict(n => i for (i, n) in enumerate(pnames))
    pidx = Int[
        get(pindex, s.name) do
            throw(ConfigError("$what: its lane program has parameter $(s.name), which the model does not declare"))
        end for s in EarthSciAST.parameters(lp)
    ]
    fill = NTuple{3, Int}[]
    offsets = Dict{String, Int}()
    for b in lay.u
        isempty(b.sets) || throw(ConfigError("$what: its lane block $(b.name) has index sets $(b.sets) beside the cell's; only per-cell blocks are supported (spec/partitioning.md §2.3)"))
        offsets[b.name] = b.offset
        i = findfirst(==(b.name), species)
        if i !== nothing
            push!(fill, (b.offset, i, 0))
        elseif haskey(layout.offset, b.name)
            prod(layout.extents[b.name]; init = 1) == ncells ||
                throw(ConfigError("$what: it reads state $(b.name), which is not over the leaf's cells"))
            push!(fill, (b.offset, 0, layout.offset[b.name] + 1))
        end
    end
    empty = isempty(EarthSciAST.forcing_slots(lp)) ? EarthSciAST.forcing_set(lp, Any[]) : nothing
    return LaneDoc(
        lp, L, pidx, fill, lay.n_u, lay.n_aux, offsets, Any[], empty, Dict{NTuple{2, Int}, EarthSciAST.ForcingSet}(), ReentrantLock()
    )
end

function _acquire(d::LaneDoc)
    w = lock(() -> isempty(d.pool) ? nothing : pop!(d.pool), d.lock)
    w === nothing || return w
    return LaneWork(
        EarthSciAST.rhs_workspace(d.lp), zeros(d.nu * d.L), zeros(d.na * d.L), zeros(d.nu * d.L),
        zeros(length(d.pidx)), ones(Int32, length(EarthSciAST.lane_layout(d.lp).sets), d.L)
    )
end
_release(d::LaneDoc, w) = lock(() -> push!(d.pool, w), d.lock)

"""
The lane program's forcing set for a call at `t` (spec/operator-interface.md
§8.4.1; spec/partitioning.md §7): the buffers of the epochs
[`forcing_key`](@ref) selects, which are resident before the invocation;
one set per key, built once and kept while the forcing runtime keeps its
epochs' buffers. Without data, the document's one empty set.
"""
function lane_forcing(d::LaneDoc, F::Union{Nothing, ForcingRuntime}, t)
    if F === nothing
        d.empty === nothing && throw(ConfigError("a lane program reads data, but the operator has no forcing"))
        return d.empty
    end
    key = forcing_key(F, t)
    return lock(d.lock) do
        fs = get(d.sets, key, nothing)
        fs === nothing || return fs
        ks, kt = key
        bt = epoch_buffers(F, kt)
        bs = ks == kt ? bt : epoch_buffers(F, ks)
        fs = EarthSciAST.forcing_set(d.lp, [F.records[s.name] == 2 ? bt[s.name] : bs[s.name] for s in EarthSciAST.forcing_slots(d.lp)])
        d.sets[key] = fs
        # Drop the sets of epochs the runtime no longer keeps (§7): a call
        # that needs one again rebuilds it from the epoch's new buffers.
        resident = lock(() -> Set(F.order), F.lock)
        filter!(kv -> first(kv)[1] in resident && first(kv)[2] in resident, d.sets)
        fs
    end
end

"""
    lane_eval(g, d, F, cells, at, nb, m, x, bg, p, t, coords)

Evaluate document `d` at the unit's cells `cells[at + 1 : at + nb]` (`nb ≤
d.L`), `x` the unit's state (`m` cells, species-major), `bg` the model state
and `coords[:, c]` cell `c`'s index on each lane set; then `g(du, L)` on the
lane-layout output. Lanes past `nb` are padding (rule 2).
"""
function lane_eval(g, d::LaneDoc, F, cells, at, nb, m, x, bg, p, t, coords)
    w = _acquire(d)
    try
        L = d.L
        U = w.u
        fill!(U, 0.0)
        @inbounds for (off, i, start) in d.fill
            for l in 1:nb
                k = at + l
                U[off * L + l] = i > 0 ? Float64(x[(i - 1) * m + k]) : bg[start + cells[k] - 1]
            end
        end
        @inbounds for l in 1:nb, r in axes(coords, 1)
            w.cells[r, l] = coords[r, cells[at + l]]
        end
        @inbounds for j in eachindex(d.pidx)
            w.P[j] = p[d.pidx[j]]
        end
        fs = lane_forcing(d, F, t)
        EarthSciAST.rhs!(w.du, d.lp, w.ws, U, w.aux, w.P, Float64(t), fs, w.cells, nb)
        return g(w.du, L)
    finally
        _release(d, w)
    end
end

"""
    LaneOps

A plan's pointwise operator over lists of cells of one leaf (spec/partitioning.md
§3): the lane programs of its right-hand-side, Jacobian and (when the plan
gives one) time-derivative documents, and how their outputs map to a unit's
rows: `rhs_out` and `time_out` as `(block offset, leaf species)`, `jac_out`
per canonical cell the entries `(block offset of J_k, row species, column
species)` in the whole-domain operator's point order (points outside the
leaf dropped, as the leaf's `jac!` drops them).
"""
struct LaneOps{R, J}
    op::PlannedOperator
    rhs::R
    jac::J
    time::Union{Nothing, LaneDoc}
    rhs_out::Vector{NTuple{2, Int}}
    jac_out::Vector{Vector{NTuple{3, Int}}}
    time_out::Vector{NTuple{2, Int}}
    coords::Matrix{Int32}
end

"""
    lane_ops(op, species, capacity, pnames) -> LaneOps

The lane programs of planned operator `op` for a leaf whose state variables
are `species` (canonical order, each over the same cells), at lane capacity
`capacity`.
"""
function lane_ops(op::PlannedOperator, species::Vector{String}, capacity::Int, pnames::Vector{String}, tspan)
    L = op.layout
    ext = L.extents[species[1]]
    ncells = prod(ext; init = 1)
    flat = EarthSciAST.flatten(EarthSciAST.load_path(op.rhs.path))
    sets = flat.state_variables[species[1]].shape
    (sets === nothing || length(sets) != length(ext)) &&
        throw(ConfigError("operator '$(op.name)': its state $(species[1]) has no index sets for its extents $ext"))
    sets = String[String(s) for s in sets]
    what(kind) = "operator '$(op.name)': derived/$(op.name).$kind.esm"
    build(d, kind) = try
        LaneDoc(lane_program(d, sets, capacity), capacity, pnames, species, L, ncells, what(kind))
    catch e
        e isa InterruptException && rethrow()
        e isa ConfigError && rethrow()
        throw(ConfigError("$(what(kind)) over lanes: " * sprint(showerror, e)))
    end
    rhs = build(op.rhs, "rhs")
    jac = build(op.jac, "jacobian")
    time = op.time === nothing ? nothing : build(op.time, "time_derivative")
    spec_of(dof) = begin
        for (i, s) in enumerate(species)
            o = L.offset[s]
            o < dof <= o + ncells && return (i, dof - o)
        end
        (0, 0)
    end
    rhs_out = NTuple{2, Int}[]
    for (i, s) in enumerate(species)
        any(w -> L.offset[s] < w <= L.offset[s] + ncells, op.writes) || continue
        haskey(rhs.offsets, s) || throw(ConfigError("$(what("rhs")): its lane program has no block for $s"))
        push!(rhs_out, (rhs.offsets[s], i))
    end
    jac_out = [NTuple{3, Int}[] for _ in 1:ncells]
    for (k, f, r, c) in op.bandpts
        (i, cr), (j, cc) = spec_of(r), spec_of(c)
        (i == 0 || j == 0) && continue
        cr == cc || throw(ConfigError("operator '$(op.name)': its band entry ($(L.names[r]), $(L.names[c])) joins two cells"))
        f == cr || throw(ConfigError("operator '$(op.name)': band field J_$k is not over the leaf's cells"))
        name = "JacobianEval.J_$k"
        haskey(jac.offsets, name) || throw(ConfigError("$(what("jacobian")): its lane program has no block for $name"))
        push!(jac_out[cr], (jac.offsets[name], i, j))
    end
    time_out = NTuple{2, Int}[]
    if time !== nothing
        for (k, row) in enumerate(op.time_rows)
            i = findfirst(==(row), species)
            # A time band of a state outside the leaf adds nothing to its f_t.
            i === nothing && continue
            name = "JacobianEval.J_$k"
            haskey(time.offsets, name) || throw(ConfigError("$(what("time_derivative")): its lane program has no block for $name"))
            push!(time_out, (time.offsets[name], i))
        end
    end
    coords = Matrix{Int32}(undef, length(ext), ncells)
    for (c, I) in enumerate(CartesianIndices(Tuple(ext)))
        for d in eachindex(ext)
            coords[d, c] = I[d]
        end
    end
    return LaneOps(op, rhs, jac, time, rhs_out, jac_out, time_out, coords)
end

function _lane_loop(f, d::LaneDoc, cells)
    m = length(cells)
    at = 0
    while at < m
        nb = min(d.L, m - at)
        f(at, nb)
        at += nb
    end
    return nothing
end

"""`out += f` at the unit's cells: `x` the unit's state (species-major over `cells`), `bg` the model state."""
function lane_rhs!(lo::LaneOps, out, cells, x, bg, p, t)
    m = length(cells)
    d = lo.rhs
    _lane_loop(d, cells) do at, nb
        lane_eval(d, lo.op.forcing, cells, at, nb, m, x, bg, p, t, lo.coords) do du, L
            @inbounds for (off, i) in lo.rhs_out, l in 1:nb
                out[(i - 1) * m + at + l] += du[off * L + l]
            end
        end
    end
    return out
end

"""`out += f_t` at the unit's cells (spec/plan.md §6.4)."""
function lane_ft!(lo::LaneOps, out, cells, x, bg, p, t)
    d = lo.time
    d === nothing && return out
    m = length(cells)
    _lane_loop(d, cells) do at, nb
        lane_eval(d, lo.op.forcing, cells, at, nb, m, x, bg, p, t, lo.coords) do du, L
            @inbounds for (off, i) in lo.time_out, l in 1:nb
                out[(i - 1) * m + at + l] += du[off * L + l]
            end
        end
    end
    return out
end

"""The operator's Jacobian blocks at the unit's cells, added into the unit's storage `out`."""
function lane_jac!(lo::LaneOps, out, cells, x, bg, p, t)
    m = length(cells)
    d = lo.jac
    _lane_loop(d, cells) do at, nb
        lane_eval(d, lo.op.forcing, cells, at, nb, m, x, bg, p, t, lo.coords) do du, L
            for l in 1:nb
                k = at + l
                for (off, i, j) in lo.jac_out[cells[k]]
                    addentry!(out, (i - 1) * m + k, (j - 1) * m + k, du[off * L + l])
                end
            end
        end
    end
    return out
end

# ---------------------------------------------------------------------------
# The lane pool's rendezvous (spec/partitioning.md §3.2; U19)

"""One cell's evaluation of one document, posted by the lane integrating the cell."""
struct LaneRequest
    lo::LaneOps
    doc::LaneDoc
    cell::Int
    u::Vector{Float64}        # the lane's `u` column, block by block
    P::Vector{Float64}
    t::Float64
    fs::EarthSciAST.ForcingSet
end

"""
The largest number of distinct times one lane-program call of a pool has
served in this process: how the tests see that cells at different times share
a call (U19).
"""
const MIXED_TIME_LANES = Threads.Atomic{Int}(0)

"""
The largest number of distinct Julia threads the executor tasks of one scoped
leaf invocation have run on in this process: how the tests see that the
thread-invariance variants run in parallel.
"""
const EXECUTOR_THREADS = Threads.Atomic{Int}(0)

"""
    Batcher(lanes)

The rendezvous of one lane pool (spec/partitioning.md §3.2): each lane task
integrates its own cell, and posts every evaluation it needs here; when every
active lane has posted one, the evaluations are served together, one
lane-program call per document, forcing set and parameter vector (in chunks
of the capacity), each lane at its own time. A lane that has no more cells
leaves the pool.
"""
mutable struct Batcher
    cond::Threads.Condition
    active::Int
    pending::Vector{Tuple{Int, LaneRequest}}
    done::Vector{Any}
end
Batcher(lanes::Int) = Batcher(Threads.Condition(), lanes, Tuple{Int, LaneRequest}[], Any[nothing for _ in 1:lanes])

function submit!(b::Batcher, lane::Int, r::LaneRequest)
    return lock(b.cond) do
        push!(b.pending, (lane, r))
        while true
            res = b.done[lane]
            if res !== nothing
                b.done[lane] = nothing
                res isa Exception && throw(res)
                return res::Vector{Float64}
            end
            if !isempty(b.pending) && length(b.pending) == b.active
                serve!(b)
                notify(b.cond)
                continue
            end
            wait(b.cond)
        end
    end
end

"""The lane has no more cells: the pool waits for one lane fewer."""
function leave!(b::Batcher)
    lock(b.cond) do
        b.active -= 1
        b.active > 0 && length(b.pending) == b.active && serve!(b)
        notify(b.cond)
    end
    return nothing
end

function serve!(b::Batcher)
    pending = sort!(b.pending; by = first)
    b.pending = Tuple{Int, LaneRequest}[]
    groups = Vector{Vector{Int}}()
    for (k, (_, r)) in enumerate(pending)
        g = findfirst(g -> (q = pending[g[1]][2]; q.doc === r.doc && q.fs === r.fs && bitwise_same(q.P, r.P)), groups)
        g === nothing ? push!(groups, [k]) : push!(groups[g], k)
    end
    for g in groups
        reqs = [pending[k][2] for k in g]
        Threads.atomic_max!(MIXED_TIME_LANES, length(unique(reinterpret(UInt64, r.t) for r in reqs)))
        res = try
            eval_requests(reqs)
        catch e
            e isa InterruptException && rethrow()
            e
        end
        for (j, k) in enumerate(g)
            b.done[pending[k][1]] = res isa Exception ? res : res[j]
        end
    end
    return nothing
end

"""Evaluate one group of requests (one document, forcing set and parameters), `L` lanes per call, each at its own time; each request's output column."""
function eval_requests(reqs::Vector{LaneRequest})
    d, lo = reqs[1].doc, reqs[1].lo
    w = _acquire(d)
    try
        L = d.L
        out = Vector{Vector{Float64}}()
        ts = zeros(L)
        for c0 in 1:L:length(reqs)
            chunk = reqs[c0:min(c0 + L - 1, end)]
            nb = length(chunk)
            fill!(w.u, 0.0)
            for (l, r) in enumerate(chunk)
                for e in 1:d.nu
                    w.u[(e - 1) * L + l] = r.u[e]
                end
                for row in axes(lo.coords, 1)
                    w.cells[row, l] = lo.coords[row, r.cell]
                end
                ts[l] = r.t
            end
            EarthSciAST.rhs!(w.du, d.lp, w.ws, w.u, w.aux, chunk[1].P, view(ts, 1:nb), chunk[1].fs, w.cells, nb)
            for l in 1:nb
                push!(out, Float64[w.du[(e - 1) * L + l] for e in 1:d.nu])
            end
        end
        return out
    finally
        _release(d, w)
    end
end

"""The request of cell `cell` (state `x`, one cell, species in leaf order) of document `d`, model state `bg`, parameters `p`, at `t`."""
function lane_request(lo::LaneOps, d::LaneDoc, cell, x, bg, p, t)
    u = zeros(d.nu)
    for (off, i, start) in d.fill
        u[off + 1] = i > 0 ? Float64(x[i]) : bg[start + cell - 1]
    end
    P = Float64[p[j] for j in d.pidx]
    return LaneRequest(lo, d, cell, u, P, Float64(t), lane_forcing(d, lo.op.forcing, t))
end

function pooled_rhs!(lo::LaneOps, b::Batcher, lane, out, cell, x, bg, p, t)
    du = submit!(b, lane, lane_request(lo, lo.rhs, cell, x, bg, p, t))
    for (off, i) in lo.rhs_out
        out[i] += du[off + 1]
    end
    return out
end

function pooled_ft!(lo::LaneOps, b::Batcher, lane, out, cell, x, bg, p, t)
    lo.time === nothing && return out
    du = submit!(b, lane, lane_request(lo, lo.time, cell, x, bg, p, t))
    for (off, i) in lo.time_out
        out[i] += du[off + 1]
    end
    return out
end

function pooled_jac!(lo::LaneOps, b::Batcher, lane, out, cell, x, bg, p, t)
    du = submit!(b, lane, lane_request(lo, lo.jac, cell, x, bg, p, t))
    for (off, i, j) in lo.jac_out[cell]
        addentry!(out, i, j, du[off + 1])
    end
    return out
end

# ---------------------------------------------------------------------------
# Units

"""
    UnitTarget

The unit a unit leaf's operators currently evaluate: its cells (canonical,
1-based, ascending), the leaf's state at the invocation's start `xbg` and the
model state at its start `bg` (the leaf's constants), and under `cell` in a
lane pool the pool's [`Batcher`](@ref) and the lane.
"""
mutable struct UnitTarget
    cells::Vector{Int}
    xbg::Vector{Float64}
    bg::Vector{Float64}
    # The lane pool this unit's cell is evaluated in, and its lane (§3.2);
    # `nothing` outside a pool.
    batch::Union{Nothing, Tuple{Batcher, Int}}
end

"""
    UnitOperator

One of a scoped leaf's operators over a unit's state vector (species-major
over the unit's `m` cells). With `lanes`, it evaluates the operator's lane
programs; without, the operator `base` over the leaf's whole state with the
unit's cells set and reads the unit's rows: exact for a pointwise operator,
whose rows at a cell read that cell only. That second form is the lane
programs' oracle in the tests (spec/partitioning.md §9.3) and serves
operators that have no lane programs (hand-written ones).
"""
struct UnitOperator{O, LO} <: AbstractOperator
    base::O
    lanes::LO
    target::UnitTarget
    n::Int
    m::Int
    ncells::Int
end

opname(o::UnitOperator) = opname(o.base)
structure(o::UnitOperator) = BlockDiagonalStructure(o.m, o.n)
depends_on_t(o::UnitOperator) = depends_on_t(o.base)
linear_in_u(o::UnitOperator) = linear_in_u(o.base)
writes(o::UnitOperator, N) = collect(1:N)
forcing_boundary(o::UnitOperator, t) = forcing_boundary(o.base, t)
forcing_epochs(o::UnitOperator) = forcing_epochs(o.base)
ft_refused_on_rosenbrock(o::UnitOperator) = ft_refused_on_rosenbrock(o.base)
provides(o::UnitOperator, call::Symbol) = call in (:rhs, :jac) || (call === :ft && provides(o.base, :ft))

"""The leaf's state at the invocation's start with the unit's state `x` at the unit's cells."""
function _leaf_vector(o::UnitOperator, x)
    tg = o.target
    y = copy(tg.xbg)
    m, nc = o.m, o.ncells
    @inbounds for i in 1:o.n, (k, c) in enumerate(tg.cells)
        y[(i - 1) * nc + c] = x[(i - 1) * m + k]
    end
    return y
end

"""`out += g(leaf vector)` at the unit's rows, for a call `g(out, y)` over the leaf's whole state."""
function _whole!(g, o::UnitOperator, out, x)
    y = _leaf_vector(o, x)
    fo = zeros(length(y))
    g(fo, y)
    tg = o.target
    m, nc = o.m, o.ncells
    @inbounds for i in 1:o.n, (k, c) in enumerate(tg.cells)
        out[(i - 1) * m + k] += fo[(i - 1) * nc + c]
    end
    return out
end

function rhs!(o::UnitOperator, out, x, p, t)
    tg = o.target
    o.lanes === nothing || tg.batch === nothing || return pooled_rhs!(o.lanes, tg.batch..., out, tg.cells[1], x, tg.bg, p, t)
    o.lanes === nothing || return lane_rhs!(o.lanes, out, o.target.cells, x, o.target.bg, p, t)
    return _whole!((fo, y) -> rhs!(o.base, fo, y, p, t), o, out, x)
end

function ft!(o::UnitOperator, out, x, p, t)
    depends_on_t(o) || return out
    tg = o.target
    o.lanes === nothing || tg.batch === nothing || return pooled_ft!(o.lanes, tg.batch..., out, tg.cells[1], x, tg.bg, p, t)
    o.lanes === nothing || return lane_ft!(o.lanes, out, o.target.cells, x, o.target.bg, p, t)
    return _whole!((fo, y) -> ft!(o.base, fo, y, p, t), o, out, x)
end

function jac!(o::UnitOperator, out, x, p, t)
    tg = o.target
    o.lanes === nothing || tg.batch === nothing || return pooled_jac!(o.lanes, tg.batch..., out, tg.cells[1], x, tg.bg, p, t)
    o.lanes === nothing || return lane_jac!(o.lanes, out, o.target.cells, x, o.target.bg, p, t)
    y = _leaf_vector(o, x)
    S = BlockJacobian{Float64}(o.ncells, o.n)
    jac!(o.base, S, y, p, t)
    m = o.m
    for i in 1:o.n, j in 1:o.n, (k, c) in enumerate(o.target.cells)
        v = _entry(S, (i - 1) * o.ncells + c, (j - 1) * o.ncells + c)
        # Only the entries the operator wrote: an entry it did not write is
        # never added, as the lane path adds only the band points.
        v === 0.0 && continue
        addentry!(out, (i - 1) * m + k, (j - 1) * m + k, v)
    end
    return out
end

# ---------------------------------------------------------------------------
# The scope of a leaf

"""
    ScopeState

What a leaf with `dt_scope` `cell` or `shard` keeps across its invocations
(spec/partitioning.md §2.3, §2.4, §6): the kind, its `ncells` cells and `n`
species, the plan's shard count, `reshard: {"every": k}` (under `shard`),
the lane capacity, the run-time thread count, whether the tests' whole-state
oracle replaces the lane programs; per unit (cell, or shard of the current
composition) its controller state; the re-sharding signal `R_c` of the
current and the previous macro step; the composition the tape last recorded
(§11); and the lane programs, built on first use. All but the lane programs
are the run's own: [`reset!`](@ref) clears them when a run starts, and a
checkpoint saves them ([`scope_saved`](@ref)).
"""
mutable struct ScopeState
    kind::Symbol
    ncells::Int
    n::Int
    nshards::Int
    reshard_every::Union{Nothing, Int}
    capacity::Int
    threads::Int
    whole_state::Bool
    units::Vector{ControllerState}
    shards::Vector{Vector{Int}}
    macro_step::Int
    signal::Vector{Float64}
    previous::Vector{Float64}
    recorded::Vector{Vector{Int}}
    lanes::Any
    lock::ReentrantLock
end

"""The default lane capacity when the plan gives none (spec/partitioning.md §10.1: the runtime chooses; it changes no result)."""
const DEFAULT_LANES = 8

ScopeState(kind::Symbol, ncells, n, nshards, reshard_every, capacity) = ScopeState(
    kind, ncells, n, max(nshards, 1), reshard_every, max(capacity, 1), 1, false, ControllerState[], Vector{Int}[], -1,
    Float64[], Float64[], Vector{Int}[], nothing, ReentrantLock()
)

"""Forget every unit's controller state, the composition and the signal: a new run starts."""
function reset!(s::ScopeState)
    empty!(s.units)
    empty!(s.shards)
    s.macro_step = -1
    s.signal = zeros(s.ncells)
    s.previous = zeros(s.ncells)
    empty!(s.recorded)
    return s
end

"""
What a checkpoint holds of a scoped leaf (spec/partitioning.md §11): each
unit's controller state and, under `shard`, the composition, the re-sharding
signal summed so far and the macro step it belongs to, and the composition
the tape last recorded.
"""
scope_saved(s::ScopeState) = (
    units = ControllerState[copy(c) for c in s.units], shards = [copy(x) for x in s.shards], macro_step = s.macro_step,
    signal = copy(s.signal), previous = copy(s.previous), recorded = [copy(x) for x in s.recorded],
)

"""Restore a scoped leaf's run state from [`scope_saved`](@ref), so a resumed run continues exactly as the uninterrupted one."""
function restore!(s::ScopeState, saved)
    s.units = ControllerState[copy(c) for c in saved.units]
    s.shards = [copy(x) for x in saved.shards]
    s.macro_step = saved.macro_step
    s.signal = copy(saved.signal)
    s.previous = copy(saved.previous)
    s.recorded = [copy(x) for x in saved.recorded]
    return s
end

"""The initial composition (§6.1): shard `s` holds cells `⌊sC/S⌋ ≤ c < ⌊(s+1)C/S⌋` (0-based) of the canonical cell order; empty shards dropped. Cells are 1-based here."""
function initial_shards(C::Int, S::Int)
    out = Vector{Int}[]
    for s in 0:(S - 1)
        r = collect((fld(s * C, S) + 1):fld((s + 1) * C, S))
        isempty(r) || push!(out, r)
    end
    return out
end

"""
    reshard!(s, R)

Re-compose a `shard` leaf's shards from the signal `R` of the previous macro
step (§6.2): cells sorted by `R_c` descending, ties (equal bits) by cell
index, cut into as many contiguous shards as before, each listing its cells
ascending, the shards in order of their smallest cell (§2.4); each new
shard's controller starts from the old shard that held its smallest cell.
"""
function reshard!(s::ScopeState, R::Vector{Float64})
    C, S = s.ncells, length(s.shards)
    order = sort(
        collect(1:C); lt = (a, b) -> reinterpret(UInt64, R[a]) == reinterpret(UInt64, R[b]) ? a < b :
            (isless(R[b], R[a]) || (!isless(R[a], R[b]) && a < b))
    )
    shards = Vector{Int}[]
    for k in 0:(S - 1)
        v = sort!(order[(fld(k * C, S) + 1):fld((k + 1) * C, S)])
        isempty(v) || push!(shards, v)
    end
    # The shards in order of their smallest cell (§2.4).
    sort!(shards; by = first)
    owner(c) = something(findfirst(sh -> insorted(c, sh), s.shards), 1)
    s.units = ControllerState[copy(s.units[owner(first(sh))]) for sh in shards]
    s.shards = shards
    return s
end

"""
    unit_leaf(leaf, s, m, lanes) -> (LeafNode, UnitTarget)

A leaf over a unit of `m` cells of the scoped leaf `leaf`: its operators
([`UnitOperator`](@ref)) over the unit's state, `block_diagonal` storage of
`m` cells, the leaf's tolerances, domain and method at the unit's DOFs, and
an IMEX leaf's parts over the same unit operators. Under `shard`, its
tolerances carry the unit's [`CellRatios`](@ref) (§6.2).
"""
function unit_leaf(leaf::LeafNode, s::ScopeState, m::Int, lanes)
    n, nc = s.n, s.ncells
    target = UnitTarget(Int[], Float64[], Float64[], nothing)
    ops = AbstractOperator[
        UnitOperator(op, lanes === nothing ? nothing : lanes[k], target, n, m, nc) for (k, op) in enumerate(leaf.ops.ops)
    ]
    # IMEX Euler (spec/partitioning.md §2.3): each part sums the unit operators
    # of its operators, in the part's order, as the leaf's parts do.
    # (By position: hashing the leaf's operators, values of very large types,
    # costs far more than the whole unit leaf.)
    unit_of(o) = ops[something(findfirst(x -> x === o, leaf.ops.ops))]
    part(x) = x === nothing ? nothing : OperatorSum(AbstractOperator[unit_of(o) for o in x.ops])
    imex = leaf.imex === nothing ? nothing : (part(leaf.imex[1]), part(leaf.imex[2]))
    tol = nothing
    if leaf.tol !== nothing
        # Every unit DOF (i, k) takes the leaf's abstol at species i; a
        # leaf's tolerance per variable is equal over its cells.
        abstol = Float64[leaf.tol.abstol[(i - 1) * nc + 1] for i in 1:n for _ in 1:m]
        tol = Tolerances(leaf.tol.reltol, abstol, collect(1:(n * m)), s.kind === :shard ? CellRatios(m) : nothing)
    end
    nonneg = sort!(unique!(Int[(div(j - 1, nc)) * m + k for j in leaf.nonnegative for k in 1:m]))
    ul = LeafNode(
        leaf.id, leaf.opnames, OperatorSum(ops), leaf.tab, leaf.method, leaf.dt, tol, leaf.dt0, leaf.dtmin, leaf.dtmax,
        leaf.controller, leaf.maxiters, nonneg, leaf.on_violation, leaf.bindings, leaf.linsolve, leaf.check_stages, nothing,
        imex, nothing
    )
    return ul, target
end

"""
    unit_clone(ul) -> (LeafNode, UnitTarget)

A unit leaf like `ul` (made by [`unit_leaf`](@ref)) over a target of its own:
the same operators, method and tolerances, its own [`CellRatios`](@ref)
under `shard`. Each executor task integrates its units with its own clone.
Compiled once per leaf type, it builds no type at run time, so a clone costs
a few small allocations where [`unit_leaf`](@ref) builds the operator tuple's
type afresh.
"""
function unit_clone(ul::LeafNode)
    target = UnitTarget(Int[], Float64[], Float64[], nothing)
    re(o::UnitOperator) = UnitOperator(o.base, o.lanes, target, o.n, o.m, o.ncells)
    resum(x::OperatorSum) = OperatorSum(map(re, x.ops), x.forms_p)
    resum(::Nothing) = nothing
    imex = ul.imex === nothing ? nothing : (resum(ul.imex[1]), resum(ul.imex[2]))
    tol = ul.tol
    if tol !== nothing && tol.cells !== nothing
        tol = Tolerances(tol.reltol, tol.abstol, tol.dofs, CellRatios(length(tol.cells.acc)))
    end
    c = LeafNode(
        ul.id, ul.opnames, resum(ul.ops), ul.tab, ul.method, ul.dt, tol, ul.dt0, ul.dtmin, ul.dtmax, ul.controller,
        ul.maxiters, ul.nonnegative, ul.on_violation, ul.bindings, ul.linsolve, ul.check_stages, ul.ψ, imex, ul.state,
        ul.scope
    )
    return c, target
end

"""The planned operator under a leaf's operator (`LeafOperator` or `PlannedOperator`), or `nothing`."""
_planned(o::PlannedOperator) = o
_planned(o::LeafOperator) = o.op
_planned(o) = nothing

"""The lane programs of a scoped leaf's operators, built on first use; `nothing` when one operator is not a plan's."""
function scope_lanes!(leaf::LeafNode, s::ScopeState, pnames, tspan)
    s.whole_state && return nothing
    return lock(s.lock) do
        s.lanes === nothing || return s.lanes
        planned = [_planned(o) for o in leaf.ops.ops]
        any(isnothing, planned) && return (s.lanes = false)
        L = first(planned).layout
        dofs = leaf.state === nothing ? collect(1:length(L.names)) : leaf.state.dofs
        species = String[]
        for x in sort!(collect(keys(L.offset)))
            o = L.offset[x]
            any(d -> o < d <= o + prod(L.extents[x]; init = 1), dofs) && push!(species, x)
        end
        s.lanes = [lane_ops(op, species, s.capacity, pnames, tspan) for op in planned]
    end
end

"""A unit's integration threw `e` (rethrown after every executor ends)."""
struct UnitFailure
    e::Any
end

"""
    ScopedOutcome

A scoped leaf invocation's result: the leaf's state at its end, its tape
record, the right-hand-side evaluations and the leaf's states at the
interior stops.
"""
const ScopedOutcome = LeafOutcome

"""Make resident every forcing set the invocation over `[ta, tb]` can take (spec/partitioning.md §7, D101)."""
function make_resident!(leaf::LeafNode, ta, tb)
    for o in leaf.ops.ops
        op = _planned(o)
        (op === nothing || op.forcing === nothing) && continue
        F = op.forcing
        epoch_buffers(F, epoch_of(F, ta))
        is_epoch_start(F, tb) && epoch_buffers(F, epoch_of(F, tb))
    end
    return nothing
end

"""
    scoped_forward(leaf, s, x, bg, p, ta, tb, path, Δmacro, stops, k, pnames, tspan) -> LeafOutcome

One invocation of the scoped leaf `leaf` over `[ta, tb]` from its state `x`,
the model state at its start being `bg`, in macro step `k`: every unit
integrated by [`leaf_forward`](@ref) on the executor threads, then merged
(spec/partitioning.md §2.3, §2.4): the state, the counts summed, the first
non-success in unit order, the per-cell or per-shard records of §11.
"""
function scoped_forward(
        leaf::LeafNode, s::ScopeState, x::Vector{Float64}, bg::Vector{Float64}, p, ta::Float64, tb::Float64,
        path::String, Δmacro::Float64, stops::Vector{Float64}, k::Int, pnames, tspan
    )
    n, nc = s.n, s.ncells
    length(s.signal) == nc || (s.signal = zeros(nc); s.previous = zeros(nc))
    if s.kind === :shard && isempty(s.shards)
        s.shards = initial_shards(nc, s.nshards)
    end
    # The signal of the macro step (§6.2), and re-sharding at its start.
    if s.macro_step != k
        if s.macro_step >= 0
            # R_c of the previous macro step; zero when the leaf was not
            # invoked in it.
            s.previous = s.macro_step == k - 1 ? s.signal : zeros(nc)
            s.signal = zeros(nc)
        end
        s.macro_step = k
        if s.kind === :shard && s.reshard_every !== nothing && k > 0 && k % s.reshard_every == 0 && !isempty(s.units)
            reshard!(s, s.previous)
        end
    end
    units = s.kind === :cell ? [[c] for c in 1:nc] : s.shards
    if length(s.units) != length(units)
        s.units = [ControllerState(leaf.tab.controller) for _ in units]
    end
    lanes = scope_lanes!(leaf, s, pnames, tspan)
    lanes === false && (lanes = nothing)
    make_resident!(leaf, ta, tb)
    results = Any[nothing for _ in units]
    next = Threads.Atomic{Int}(1)
    nt = clamp(s.threads, 1, max(length(units), 1))
    # Under `cell` with lane programs, each executor runs a lane pool of
    # `capacity` lanes (§3.2): one task per lane, each integrating the cells it
    # takes, their evaluations served together at their own times (U19).
    pooled = s.kind === :cell && s.capacity > 1 && lanes !== nothing
    per = pooled ? s.capacity : 1
    batchers = [pooled ? Batcher(per) : nothing for _ in 1:nt]
    # One unit leaf per unit size, built once per invocation (its operators
    # are this invocation's), and a clone of it per executor task.
    templates = Dict{Int, Any}()
    tlock = ReentrantLock()
    template(m) = lock(() -> get!(() -> first(unit_leaf(leaf, s, m, lanes)), templates, m), tlock)
    function work(k)
        held = Dict{Int, Any}()
        b = batchers[div(k - 1, per) + 1]
        batch = b === nothing ? nothing : (b, (k - 1) % per + 1)
        try
            _work(held, batch)
        finally
            b === nothing || leave!(b)
        end
        return nothing
    end
    function _work(held, batch)
        while true
            i = Threads.atomic_add!(next, 1)
            i > length(units) && break
            cells = units[i]
            m = length(cells)
            ul, target = get!(() -> unit_clone(template(m)), held, m)
            target.cells = cells
            target.xbg = x
            target.bg = bg
            target.batch = batch
            xu = Float64[x[(sp - 1) * nc + c] for sp in 1:n for c in cells]
            cs = copy(s.units[i])
            # The unit's cells' R_c so far in the macro step, to which each
            # step attempt adds, in attempt order (§6.2).
            cr = ul.tol === nothing ? nothing : ul.tol.cells
            if cr !== nothing
                for (kk, c) in enumerate(cells)
                    cr.acc[kk] = s.signal[c]
                end
            end
            results[i] = try
                out = leaf_forward(ul, cs, xu, p, ta, tb, path, Δmacro, copy(stops))
                (out, cs, cr === nothing ? nothing : copy(cr.acc))
            catch e
                e isa InterruptException && rethrow()
                # The unit's failure; the executor takes no more units.
                UnitFailure(e)
            end
            results[i] isa UnitFailure && break
        end
        return nothing
    end
    total = nt * per
    if total == 1
        work(1)
    else
        tids = zeros(Int, total)
        tasks = [Threads.@spawn (tids[k] = Threads.threadid(); work(k)) for k in 1:total]
        # Every task ends before anything is rethrown: a failure outside a
        # unit's integration, the first in task order.
        other = nothing
        for tk in tasks
            try
                wait(tk)
            catch e
                other === nothing && (other = e isa TaskFailedException ? tk.result : e)
            end
        end
        Threads.atomic_max!(EXECUTOR_THREADS, length(unique(filter(>(0), tids))))
        other === nothing || throw(other)
    end
    # Merge, units in order.
    xnew = copy(x)
    rec = LeafRecord(path, ta, tb - ta, NTuple{2, Float64}[], 0, 0, "Success", Pair{Int, Vector{Int}}[])
    nf = 0
    interior = Tuple{Float64, Vector{Float64}}[]
    acc, rej = Int[], Int[]
    shard_recs = ShardRecord[]
    failed = nothing
    # Clips by step index (numbered within each unit), as the leaf's 0-based
    # state-vector indices (spec/tape.md §2).
    clips = Dict{Int, Set{Int}}()
    for (i, cells) in enumerate(units)
        res = results[i]
        # The first failure in unit order, a thrown error or a non-success
        # code: an error is rethrown as itself unless an earlier unit's code
        # is already the invocation's failure, so what is thrown does not
        # depend on the thread count. A unit not run follows a failure.
        if res === nothing || res isa UnitFailure
            failed === nothing && res isa UnitFailure && throw(res.e)
            continue
        end
        out, cs, sig = res
        m = length(cells)
        for sp in 1:n, (kk, c) in enumerate(cells)
            xnew[(sp - 1) * nc + c] = out.u[(sp - 1) * m + kk]
        end
        for (j, (ts, xs)) in enumerate(out.interior)
            length(interior) < j && push!(interior, (ts, copy(x)))
            for sp in 1:n, (kk, c) in enumerate(cells)
                interior[j][2][(sp - 1) * nc + c] = xs[(sp - 1) * m + kk]
            end
        end
        s.units[i] = cs
        r = out.record
        for (step, idx) in r.clips
            d = get!(Set{Int}, clips, step)
            for j in idx
                push!(d, div(j, m) * nc + cells[j % m + 1] - 1)
            end
        end
        rec.accepted += r.accepted
        rec.rejected += r.rejected
        nf += out.nf
        if rec.retcode == "Success" && r.retcode != "Success"
            rec.retcode = r.retcode
            failed = s.kind === :cell ? "cell $(cells[1] - 1)" : "shard $(i - 1)"
        end
        if s.kind === :cell
            push!(acc, r.accepted)
            push!(rej, r.rejected)
        else
            if sig !== nothing
                for (kk, c) in enumerate(cells)
                    s.signal[c] = sig[kk]
                end
            end
            # A shard's cells on its first record and when they changed since
            # its last (§11).
            length(s.recorded) < i && resize!(s.recorded, i)
            listed = !isassigned(s.recorded, i) || s.recorded[i] != cells
            s.recorded[i] = copy(cells)
            push!(shard_recs, ShardRecord(listed ? Int[c - 1 for c in cells] : nothing, r.steps, r.accepted, r.rejected))
        end
    end
    if s.kind === :cell
        rec.cells = (acc, rej)
    else
        rec.shards = shard_recs
    end
    failed === nothing || (rec.failed_unit = failed)
    for step in sort!(collect(keys(clips)))
        push!(rec.clips, step => sort!(collect(clips[step])))
    end
    return LeafOutcome(xnew, rec, nf, interior, 0.0)
end
