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

"""The lane programs built so far, by document path, hash, pass switches, lane capacity and whether they give shares."""
const _LANE_PROGRAMS = Dict{Tuple{String, String, String, Int, Bool}, Any}()
const _LANE_LOCK = ReentrantLock()

"""
    lane_program(d::PlanDocument, sets, capacity; shares = false) -> LaneProgram

EarthSciAST's lane program (`lanes(prog, :cells, sets; chunk = capacity)`) of
the derived document `d`'s program, the one its build made (the document is
loaded once, spec/operator-interface.md §8.1), compiled natively. Built once
per document, pass switches and capacity, and shared by every thread and every
run with that key (it is reentrant across workspaces). With `shares`, a
document that also has scalar states: the totals it writes, as each lane's
share, and the scalars it reads.
"""
function lane_program(d::PlanDocument, sets::Vector{String}, capacity::Int; shares::Bool = false)
    key = (d.path, bytes2hex(sha256(read(d.path))), pass_switch_text(d.builds.switches), capacity, shares)
    lp = lock(_LANE_LOCK) do
        get!(() -> EarthSciAST.lanes(d.prog, :cells, sets; chunk = capacity, shares), _LANE_PROGRAMS, key)
    end
    # One of the plan's builds: its pass records are the lane build's (D249).
    note_build!(d.builds, plan_relpath(d.path) * " (lanes)", lp)
    return lp
end

"""A workspace of a [`LaneDoc`](@ref): EarthSciAST's, and the lane buffers of one call."""
mutable struct LaneWork{W}
    ws::W
    u::Vector{Float64}
    aux::Vector{Float64}
    du::Vector{Float64}
    P::Vector{Float64}
    cells::Matrix{Int32}
    ts::Vector{Float64}
    # The last single-time batch evaluated by this workspace (§7).
    inputs::Union{Nothing, EarthSciAST.LaneInputs}
    input_epoch::Union{Nothing, UInt64}
    input_cells::Vector{Int}
end

function LaneWork(lp, nu::Int, na::Int, np::Int, L::Int)
    return LaneWork(
        EarthSciAST.rhs_workspace(lp), zeros(nu * L), zeros(na * L), zeros(nu * L), zeros(np),
        ones(Int32, length(EarthSciAST.lane_layout(lp).sets), L), zeros(L), nothing, nothing, Int[]
    )
end

"""
Where a reverse product's lane block takes its value: the block of `aux` or
`u` at offset `off`, from stage pair `pair`'s first vector, or its `second`,
at leaf species `species` (0: the pair's second is a number, one value for
every lane).
"""
struct CotangentInput
    aux::Bool
    off::Int
    pair::Int
    second::Bool
    species::Int
end

"""
A model state over some of the leaf's index sets, or none, that a reverse
product reads: the block of `aux` or `u` at offset `off` takes, at a cell, the
element at canonical DOF `start` plus the cell's index less one along each of
the leaf's index sets times its stride (zero along a set the state lacks).
"""
struct PartInput
    aux::Bool
    off::Int
    start::Int
    strides::Vector{Int}
end

"""
    LaneDoc

One derived document of a planned operator over the cells of one leaf: its
lane program `lp` of capacity `L`, the model parameter each of the program's
parameters takes (`pidx`), and where each lane block of `u` takes its value
at a cell (`fill`, `(block offset, species, start)`: the unit's state of leaf
species `species` when it is positive, else the model state at canonical DOF
`start + cell - 1`, a constant of the leaf). A block with no entry (a band
field) is zero, as in the whole-domain evaluation. A reverse product's
document also has `aux_fill`, the same for the blocks of `aux`, `parts`
([`PartInput`](@ref)) and the `cotangents` ([`CotangentInput`](@ref)).
Workspaces are pooled, each a `LaneWork`.

Lanes past a call's count `nb` are never read: EarthSciAST's lane program pads
a short batch itself, each padding lane a copy of an active lane's inputs
(the last active lane's state and cell, the first lane's time), and discards
its outputs (spec/partitioning.md §3.1 rule 2).
"""
struct LaneDoc
    path::String
    lp::Any                         # untyped, as PlanDocument's `prog`
    L::Int
    pidx::Vector{Int}
    array_inputs::ArrayInputs
    fill::Vector{NTuple{3, Int}}
    aux_fill::Vector{NTuple{3, Int}}
    parts::Vector{PartInput}
    cotangents::Vector{CotangentInput}
    nu::Int
    na::Int
    offsets::Dict{String, Int}
    pool::Vector{LaneWork}
    # The forcing set of a call without data, built once, so that every lane
    # takes the same set and lanes batch (§3.2); `nothing` when the program
    # reads data.
    empty::Union{Nothing, EarthSciAST.ForcingSet}
    # The sets of the resident epochs (§7), by forcing key; a set whose
    # epochs the forcing runtime has dropped is dropped too.
    sets::Dict{NTuple{2, Int}, EarthSciAST.ForcingSet}
    lock::ReentrantLock
end

function LaneDoc(
        path, lp, L::Int, pnames::Vector{String}, species::Vector{String}, layout::DofLayout, ncells::Int, what;
        kept::Union{Nothing, KeptValues} = nothing, store::Union{Nothing, ArrayStore} = nothing,
        inputs::Union{Nothing, Dict{String, Any}} = nothing, strides::Dict{String, Vector{Int}} = Dict{String, Vector{Int}}()
    )
    lay = EarthSciAST.lane_layout(lp)
    isempty(lay.aux) || inputs !== nothing || throw(ConfigError("$what: its lane program has auxiliary blocks $(join((b.name for b in lay.aux), ", ")), which a leaf's lane pool does not fill"))
    pindex = Dict(n => i for (i, n) in enumerate(pnames))
    pidx = Int[
        get(pindex, s.name) do
            throw(ConfigError("$what: its lane program has parameter $(s.name), which the model does not declare"))
        end for s in EarthSciAST.parameters(lp)
    ]
    fill, aux_fill = NTuple{3, Int}[], NTuple{3, Int}[]
    cotangents = CotangentInput[]
    parts = PartInput[]
    offsets = Dict{String, Int}()
    for (aux, blocks) in ((false, lay.u), (true, lay.aux)), b in blocks
        known = b.name in species || haskey(layout.offset, b.name) || (inputs !== nothing && haskey(inputs, b.name))
        # An output of a reverse product may have axes of its own.
        isempty(b.sets) || (inputs !== nothing && !known) || throw(ConfigError("$what: its lane block $(b.name) has index sets $(b.sets) beside the cell's; only per-cell blocks are supported (spec/partitioning.md §2.3)"))
        aux || (offsets[b.name] = b.offset)
        if inputs !== nothing && haskey(inputs, b.name)
            c = inputs[b.name]
            # `nothing`: the cotangent of a state the leaf does not advance, zero.
            c === nothing || push!(cotangents, CotangentInput(aux, b.offset, c...))
            continue
        end
        into = aux ? aux_fill : fill
        i = findfirst(==(b.name), species)
        if i !== nothing
            push!(into, (b.offset, i, 0))
        elseif haskey(strides, b.name)
            push!(parts, PartInput(aux, b.offset, layout.offset[b.name] + 1, strides[b.name]))
        elseif haskey(layout.offset, b.name)
            prod(layout.extents[b.name]; init = 1) == ncells ||
                throw(ConfigError("$what: it reads state $(b.name), which is not over the leaf's cells"))
            push!(into, (b.offset, 0, layout.offset[b.name] + 1))
        end
    end
    empty = reads_data(lp, kept) ? nothing : EarthSciAST.default_forcing_set(lp)
    # The first workspace fixes the pool's element type.
    w = LaneWork(lp, lay.n_u, lay.n_aux, length(pidx), L)
    return LaneDoc(
        path, lp, L, pidx, ArrayInputs(lp, pnames; kept, store), fill, aux_fill, parts, cotangents,
        lay.n_u, lay.n_aux, offsets, LaneWork[w], empty, Dict{NTuple{2, Int}, EarthSciAST.ForcingSet}(),
        ReentrantLock()
    )
end

function _acquire(d::LaneDoc)::LaneWork
    lock(d.lock)
    w = try
        isempty(d.pool) ? nothing : pop!(d.pool)
    finally
        unlock(d.lock)
    end
    w === nothing || return w
    return LaneWork(d.lp, d.nu, d.na, length(d.pidx), d.L)
end
function _release(d::LaneDoc, w::LaneWork)
    lock(d.lock)
    try
        push!(d.pool, w)
    finally
        unlock(d.lock)
    end
    return nothing
end

"""
The lane program's forcing set for a call at `t` (spec/operator-interface.md
§8.4.1; spec/partitioning.md §7): the buffers of the epochs
[`forcing_key`](@ref) selects, which are resident before the invocation;
one set per key, built once and kept while the forcing runtime keeps its
epochs' buffers. Without data, the document's one empty set.
"""
function lane_forcing(d::LaneDoc, F::Union{Nothing, ForcingRuntime}, t)::EarthSciAST.ForcingSet
    if F === nothing
        e = d.empty
        e === nothing && throw(ConfigError("a lane program reads data, but the operator has no forcing"))
        return e
    end
    key = forcing_key(F, t)
    return lock(d.lock) do
        fs = get(d.sets, key, nothing)
        fs === nothing || return fs
        fs = epoch_forcing_set(F, d.lp, key)
        d.sets[key] = fs
        # Drop the sets of epochs the runtime no longer keeps (§7): a call
        # that needs one again rebuilds it from the epoch's new buffers.
        resident = lock(() -> Set(F.order), F.lock)
        filter!(kv -> first(kv)[1] in resident && first(kv)[2] in resident, d.sets)
        fs
    end
end

"""
    lane_eval(g, d, F, cells, at, nb, m, x, bg, p, t, coords, pairs = ())

Evaluate document `d` at the unit's cells `cells[at + 1 : at + nb]` (`nb ≤
d.L`), `x` the unit's state (`m` cells, species-major), `bg` the model state,
`coords[:, c]` cell `c`'s index on each lane set and `pairs` a reverse
product's stage pairs over the unit's state; then `g(du, L)` on the
lane-layout output. Lanes past `nb` are padding, which the program fills
(rule 2).
"""
function lane_eval(g, d::LaneDoc, F, cells, at, nb, m, x, bg, p, t, coords, pairs = ())
    w = _acquire(d)
    return try
        L = d.L
        U = w.u
        fill!(U, 0.0)
        fill!(w.aux, 0.0)
        @inbounds for (V, blocks) in ((U, d.fill), (w.aux, d.aux_fill)), (off, i, start) in blocks
            for l in 1:nb
                k = at + l
                V[off * L + l] = i > 0 ? Float64(x[(i - 1) * m + k]) : bg[start + cells[k] - 1]
            end
        end
        for q in d.parts
            V = q.aux ? w.aux : U
            @inbounds for l in 1:nb
                at_cell = q.start
                for (a, stride) in enumerate(q.strides)
                    at_cell += (coords[a, cells[at + l]] - 1) * stride
                end
                V[q.off * L + l] = bg[at_cell]
            end
        end
        for c in d.cotangents
            c.pair <= length(pairs) || continue
            v = pairs[c.pair][c.second ? 2 : 1]
            V = c.aux ? w.aux : U
            for l in 1:nb
                V[c.off * L + l] = c.species == 0 ? v : v[(c.species - 1) * m + at + l]
            end
        end
        @inbounds for l in 1:nb, r in axes(coords, 1)
            w.cells[r, l] = coords[r, cells[at + l]]
        end
        @inbounds for j in eachindex(d.pidx)
            w.P[j] = p[d.pidx[j]]
        end
        fs = with_array_inputs(d.array_inputs, lane_forcing(d, F, t), p)
        epoch = EarthSciAST.forcing_epoch(fs)
        inputs = w.inputs
        if isnothing(inputs)
            inputs = w.inputs = EarthSciAST.lane_inputs(d.lp, L)
        end
        batch = @view cells[(at + 1):(at + nb)]
        if w.input_epoch != epoch || w.input_cells != batch
            w.input_epoch = nothing
            EarthSciAST.gather_lane_inputs!(inputs, d.lp, w.P, Float64(t), fs, w.cells, nb)
            copyto!(resize!(w.input_cells, nb), batch)
            w.input_epoch = epoch
        else
            # LaneInputs uses this set to prime any reads outside its slices.
            inputs.fs[] = fs
        end
        profiled = _profile_document_start()
        served = 0
        try
            EarthSciAST.rhs!(w.du, d.lp, w.ws, U, w.aux, w.P, Float64(t), inputs, w.cells, nb)
            served = nb
            return g(w.du, L)
        finally
            _profile_document_stop(profiled, d.path, :lanes, served)
        end
    finally
        # Reuse the slices without keeping full forcing buffers alive in the pool.
        inputs = w.inputs
        inputs === nothing || (inputs.fs[] = nothing)
        _release(d, w)
    end
end

"""
    ArrayShare

A block of a cell's contributions to an array (EarthSciAST's API_SPEC §5.8,
"Shares of a total"), at `offset` in the lanes' output. Its slot `f` belongs to
the array's element `base + free[f]` plus the cell's index along lane set `a`
times `stride` for each `(a, stride)` of `cell`. `index` says what each element
is: a parameter, or an element (from 0) of the buffer of the product's forcing
output `of`.
"""
struct ArrayShare
    offset::Int
    base::Int
    cell::Vector{Tuple{Int, Int}}
    free::Vector{Int}
    index::Vector{Int}
    of::Int
end

"""The [`ArrayShare`](@ref) of a block with `positions` and free `extents` to an array of shape `shape`."""
function array_share(offset, shape, positions, extents, index, of)
    base, stride = 1, 1
    cell = Tuple{Int, Int}[]
    free = [0]
    next = Iterators.Stateful(extents)
    for (n, q) in zip(shape, positions)
        if q.kind === :fixed
            base += (q.offset - 1) * stride
        elseif q.kind === :cell
            base += (q.offset - 1) * stride
            push!(cell, (q.set, stride))
        else
            base += q.offset * stride
            # Column-major, the first free axis fastest.
            free = [f + (i - 1) * stride for i in 1:popfirst!(next) for f in free]
        end
        stride *= n
    end
    return ArrayShare(offset, base, cell, free, index, of)
end

"""
    LaneProduct

A reverse product (spec/plan.md §6.6) over lanes: its document, its number of
stage pairs, its outputs as `(block offset, to)`, `to` a leaf species of a
product over the states, else the scalar parameter whose total the lanes have
shares of, its contributions to `arrays` ([`ArrayShare`](@ref)), and a forcing
product's parameters `forcing`, each with whether its buffer holds two records.
"""
struct LaneProduct
    doc::LaneDoc
    pairs::Int
    out::Vector{NTuple{2, Int}}
    arrays::Vector{ArrayShare}
    forcing::Vector{Tuple{String, Bool}}
end

"""
    LaneOps

A plan's pointwise operator over lists of cells of one leaf (spec/partitioning.md
§3): the lane programs of its right-hand-side, Jacobian and (when the plan
gives one) time-derivative documents, and how their outputs map to a unit's
rows: `rhs_out` and `time_out` as `(block offset, leaf species)`, `jac_out`
per canonical cell the entries `(block offset of J_k, row species, column
species)` in the whole-domain operator's point order (points outside the
leaf dropped, as the leaf's `jac!` drops them). `products` holds the reverse
products ([`LaneProduct`](@ref)) by kind, each built by `build_product` at its
first use, or why it has no form per cell: the unit then evaluates it over the
leaf's whole state.
"""
struct LaneOps{O, R, J, T}
    op::O
    forcing::Union{Nothing, ForcingRuntime}
    rhs::R
    jac::J
    time::T
    rhs_out::Vector{NTuple{2, Int}}
    jac_out::Vector{Vector{NTuple{3, Int}}}
    time_out::Vector{NTuple{2, Int}}
    coords::Matrix{Int32}
    products::Dict{String, Union{String, LaneProduct}}
    build_product::Any
    lock::ReentrantLock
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
        LaneDoc(
            d.path, lane_program(d, sets, capacity), capacity, pnames, species, L, ncells, what(kind);
            kept = op.rhs.array_inputs.kept, store = op.rhs.array_inputs.store
        )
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
    shapes = Dict{String, Vector{String}}(x => String[String(n) for n in something(v.shape, ())] for (x, v) in flat.state_variables)
    build_product(kind) = lane_product(op, kind, species, sets, shapes, ncells, capacity, pnames)
    return LaneOps(
        op, op.forcing, rhs, jac, time, rhs_out, jac_out, time_out, coords,
        Dict{String, Union{String, LaneProduct}}(), build_product, ReentrantLock()
    )
end

"""
The stride of a state over index sets `shape`, of extents `ext`, along each of
the leaf's index sets `sets`, zero along one it lacks; `nothing` when it has an
index set that they lack.
"""
function cell_strides(shape, ext, sets)
    strides = zeros(Int, length(sets))
    stride = 1
    for (x, n) in zip(shape, ext)
        a = findfirst(==(x), sets)
        (a === nothing || strides[a] != 0) && return nothing
        strides[a] = stride
        stride *= n
    end
    return strides
end

"""
    lane_product(op, kind, species, sets, shapes, ncells, capacity, pnames) -> LaneProduct or String

The lanes of operator `op`'s reverse product `kind`, or the reason it has
none: the plan does not give it, or it has no form per cell, as one that reads
a state with an index set the leaf lacks, or a document EarthSciAST refuses
lanes for (`range_box_invalid`, `compiler_refused_rule`). `shapes` gives every
model state's index sets. A scoped leaf locates no switching surface
(spec/methods.md §16.3), so the products are the plan's own, without shifts.
"""
function lane_product(op::PlannedOperator, kind::String, species, sets, shapes, ncells, capacity, pnames)
    forcing = endswith(kind, "_forcing")
    P = kind == "vjp" ? op.vjp : get(forcing ? op.fprod : op.hvp, kind, nothing)
    P === nothing && return "the plan does not give it"
    L = op.layout
    Lv = canonical_layout(P.doc)
    first_dof = Dict(o + 1 => x for (x, o) in Lv.offset)
    mu, w = P isa ParamProduct ? ([P.lam], Vector{Int}[]) : (P.mu, filter(!isempty, P.w))
    time = startswith(kind, "ft_")
    inputs = Dict{String, Any}()
    strides = Dict{String, Vector{Int}}()
    for (x, o) in L.offset
        i = findfirst(==(x), species)
        for (second, vs) in ((false, mu), (true, time ? Vector{Int}[] : w)), (k, v) in enumerate(vs)
            v[o + 1] == 0 || (inputs[first_dof[v[o + 1]]] = i === nothing ? nothing : (k, second, i))
        end
        (i !== nothing || get(shapes, x, sets) == sets) && continue
        q = cell_strides(shapes[x], L.extents[x], sets)
        q === nothing || (strides[x] = q)
    end
    if time
        for (k, v) in enumerate(w)
            inputs[first_dof[only(v)]] = (k, true, 0)
        end
    end
    over_states = kind in ("hess_u", "ft_vjp_u")
    d = try
        LaneDoc(
            P.doc.path, lane_program(P.doc, sets, capacity; shares = true), capacity, pnames, species, L, ncells,
            "operator '$(op.name)': derived/$(op.name).$kind.esm";
            kept = P.doc.array_inputs.kept, store = P.doc.array_inputs.store, inputs, strides
        )
    catch e
        why = sprint(showerror, e)
        e isa ConfigError || occursin(r"range_box_invalid|compiler_refused_rule", why) || rethrow()
        return why
    end
    lay = EarthSciAST.lane_layout(d.lp)
    out = NTuple{2, Int}[]
    arrays = ArrayShare[]
    if over_states
        starts = Dict(L.offset[x] + 1 => i for (i, x) in enumerate(species))
        for (k, o) in P.out
            x = get(first_dof, o, nothing)
            i = get(starts, k, 0)
            # A state outside the leaf has no row in the unit.
            (x === nothing || i == 0) && continue
            blocks = EarthSciAST.lane_blocks(lay, x)
            length(blocks) == 1 && !only(blocks).share || return "its output $x has no lanes of its kind"
            push!(out, (only(blocks).offset, i))
        end
        return LaneProduct(d, length(mu), sort!(out; by = last), arrays, Tuple{String, Bool}[])
    end
    # Each output variable: what each of its elements is.
    outputs = Tuple{String, Vector{Int}, Int}[]
    if forcing
        for (of, (_, o, len, bx)) in enumerate(P.outs)
            push!(outputs, (first_dof[o + 1], [bx === nothing ? e : box_element(bx, e) for e in 0:(len - 1)], of))
        end
    else
        to = Dict(o => k for (k, o) in P.out)
        for (x, o) in Lv.offset
            index = [get(to, o + e, 0) for e in 1:prod(Lv.extents[x]; init = 1)]
            all(iszero, index) && continue
            any(iszero, index) && return "its output $x is not one whole parameter"
            push!(outputs, (x, index, 0))
        end
    end
    axes_of = Ref{Any}(nothing)     # the document's state variables, read once
    for (x, index, of) in outputs, b in EarthSciAST.lane_blocks(lay, x)
        # A total that is zero everywhere has no block.
        ext = Lv.extents[x]
        if isempty(ext)
            b.share || return "its output $x has no lanes of its kind"
            forcing || (push!(out, (b.offset, only(index))); continue)
        end
        positions = if b.share
            b.positions
        else
            # An array over every lane set: each cell has elements of its own.
            axes_of[] === nothing && (axes_of[] = EarthSciAST.flatten(EarthSciAST.load_path(P.doc.path)).state_variables)
            [
                EarthSciAST.SharePosition(a === nothing ? :free : :cell, something(a, 0), 0)
                    for a in (findfirst(==(String(n)), sets) for n in axes_of[][x].shape)
            ]
        end
        push!(arrays, array_share(b.offset, ext, positions, b.extents, index, of))
    end
    two = forcing ? Tuple{String, Bool}[(n, op.forcing.records[n] == 2) for (n, _, _, _) in P.outs] : Tuple{String, Bool}[]
    return LaneProduct(d, length(mu), sort!(out; by = last), arrays, two)
end

"""The lanes of reverse product `kind`, built at its first use, or why it has none."""
lane_product!(lo::LaneOps, kind::String) = lock(() -> get!(() -> lo.build_product(kind), lo.products, kind), lo.lock)

"""
    lane_product_eval(add, lo, P, cells, x, bg, p, t, pairs)

Evaluate reverse product `P` at the unit's cells, with the stage pairs `pairs`
over the unit's state: `add(to, k, v)` gets, in the order of the unit's cells
`k`, each output's value there. For a forcing product, `add(f, e, v)` gets each
contribution to element `e` (from 0) of the buffer of its `f`-th parameter.
"""
function lane_product_eval(add, lo::LaneOps, P::LaneProduct, cells, x, bg, p, t, pairs)
    length(pairs) <= P.pairs ||
        throw(UnsupportedError("a second-order product of $(P.pairs) stages called with $(length(pairs)) pairs"))
    d, m = P.doc, length(cells)
    _lane_loop(d, cells) do at, nb
        lane_eval(d, lo.forcing, cells, at, nb, m, x, bg, p, t, lo.coords, pairs) do du, L
            for (off, to) in P.out, l in 1:nb
                add(to, at + l, du[off * L + l])
            end
            # Cell by cell, so that the batches change no sum.
            isempty(P.arrays) || for l in 1:nb
                c = cells[at + l]
                for a in P.arrays
                    first = a.base
                    for (set, stride) in a.cell
                        first += lo.coords[set, c] * stride
                    end
                    for (f, free) in enumerate(a.free)
                        to, v = a.index[first + free], du[(a.offset + f - 1) * L + l]
                        isempty(P.forcing) ? add(to, at + l, v) : add(a.of, to, v)
                    end
                end
            end
        end
    end
    return nothing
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
        lane_eval(d, lo.forcing, cells, at, nb, m, x, bg, p, t, lo.coords) do du, L
            @inbounds for (off, i) in lo.rhs_out, l in 1:nb
                out[(i - 1) * m + at + l] += du[off * L + l]
            end
        end
    end
    return out
end

"""`out += f_t` at the unit's cells (spec/plan.md §6.7)."""
function lane_ft!(lo::LaneOps, out, cells, x, bg, p, t)
    d = lo.time
    d === nothing && return out
    m = length(cells)
    _lane_loop(d, cells) do at, nb
        lane_eval(d, lo.forcing, cells, at, nb, m, x, bg, p, t, lo.coords) do du, L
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
        lane_eval(d, lo.forcing, cells, at, nb, m, x, bg, p, t, lo.coords) do du, L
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

"""`out += Jᵀ w` at the unit's cells, `J` the operator's Jacobian blocks there."""
function lane_vjp_u!(lo::LaneOps, out, cells, x, bg, p, t, w)
    m = length(cells)
    d = lo.jac
    _lane_loop(d, cells) do at, nb
        lane_eval(d, lo.forcing, cells, at, nb, m, x, bg, p, t, lo.coords) do du, L
            for l in 1:nb
                k = at + l
                for (off, i, j) in lo.jac_out[cells[k]]
                    out[(j - 1) * m + k] += du[off * L + l] * w[(i - 1) * m + k]
                end
            end
        end
    end
    return out
end

# ---------------------------------------------------------------------------
# The lane pool's rendezvous (spec/partitioning.md §3.2; U19)

"""
The largest number of distinct times one lane-program call of a pool has
served in this process: how the tests see that cells at different times share
a call (U19).
"""
const MIXED_TIME_LANES = Threads.Atomic{Int}(0)

"""
The number of lanes of a pool whose batched call threw and that were then
evaluated alone, in this process: how the tests see that one lane's error is
retried lane by lane.
"""
const RETRIED_LANES = Threads.Atomic{Int}(0)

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

A lane's request lives in the lane's own slots, reused by every evaluation it
posts: the document (served behind a function barrier, [`eval_group!`](@ref)),
the leaf's cell coordinates, the cell, its time, forcing set, `u` column and
parameters, and the output column it gets back.
"""
mutable struct Batcher
    cond::Threads.Condition
    active::Int
    pending::Vector{Int}        # the lanes whose requests wait
    spare::Vector{Int}          # an empty vector `pending` is swapped with
    # Per lane: `nothing` while its request waits, `true` when served, or the
    # exception its evaluation threw.
    done::Vector{Any}
    doc::Vector{Any}
    coords::Vector{Matrix{Int32}}
    cell::Vector{Int}
    t::Vector{Float64}
    fs::Vector{Union{Nothing, EarthSciAST.ForcingSet}}
    u::Vector{Vector{Float64}}
    P::Vector{Vector{Float64}}
    out::Vector{Vector{Float64}}
    # Scratch of `serve!`: each pending request's group, and one group's lanes.
    gid::Vector{Int}
    members::Vector{Int}
end
Batcher(lanes::Int) = Batcher(
    Threads.Condition(), lanes, Int[], Int[], Any[nothing for _ in 1:lanes], Any[nothing for _ in 1:lanes],
    [Matrix{Int32}(undef, 0, 0) for _ in 1:lanes], zeros(Int, lanes), zeros(lanes),
    Union{Nothing, EarthSciAST.ForcingSet}[nothing for _ in 1:lanes], [Float64[] for _ in 1:lanes],
    [Float64[] for _ in 1:lanes], [Float64[] for _ in 1:lanes], Int[], Int[]
)

"""Post lane `lane`'s request (in the lane's slots) and wait for it to be served; the lane's output column."""
function submit!(b::Batcher, lane::Int)
    lock(b.cond)
    return try
        push!(b.pending, lane)
        while true
            res = b.done[lane]
            if res !== nothing
                b.done[lane] = nothing
                res isa Exception && throw(res)
                return b.out[lane]
            end
            if !isempty(b.pending) && length(b.pending) == b.active
                serve!(b)
                notify(b.cond)
                continue
            end
            wait(b.cond)
        end
    finally
        unlock(b.cond)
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

"""Serve every pending request: one group per document, forcing set and parameter vector, the groups in order of their first lane."""
function serve!(b::Batcher)
    pending = sort!(b.pending)
    b.pending, b.spare = b.spare, pending
    n = length(pending)
    gid = fill!(resize!(b.gid, n), 0)
    ng = 0
    for k in 1:n
        gid[k] == 0 || continue
        ng += 1
        gid[k] = ng
        lk = pending[k]
        for j in (k + 1):n
            lj = pending[j]
            if gid[j] == 0 && b.doc[lj] === b.doc[lk] && b.fs[lj] === b.fs[lk] && bitwise_same(b.P[lj], b.P[lk])
                gid[j] = ng
            end
        end
    end
    members = b.members
    for g in 1:ng
        empty!(members)
        for k in 1:n
            gid[k] == g && push!(members, pending[k])
        end
        serve_group!(b, members)
    end
    empty!(pending)
    return nothing
end

function serve_group!(b::Batcher, lanes::Vector{Int})
    Threads.atomic_max!(MIXED_TIME_LANES, _distinct_times(b, lanes))
    d = b.doc[lanes[1]]
    try
        eval_group!(b, d, lanes)
        for lane in lanes
            b.done[lane] = true
        end
    catch e
        e isa InterruptException && rethrow()
        # One lane's error must fail that lane only: each lane of the group
        # is evaluated again alone, and fails only if its own call does
        # (spec/partitioning.md §2.3: a cell's result depends only on its own
        # inputs). A lane alone is the same program at the same inputs, so a
        # lane that succeeds takes the value it would have taken in the batch
        # (§3.1 rule 4).
        length(lanes) > 1 && Threads.atomic_add!(RETRIED_LANES, length(lanes))
        for lane in lanes
            b.done[lane] = try
                eval_group!(b, d, lane:lane)
                true
            catch e1
                e1 isa InterruptException && rethrow()
                e1
            end
        end
    end
    return nothing
end

"""The number of distinct times (bit patterns) among the requests of `lanes`."""
function _distinct_times(b::Batcher, lanes)
    n = 0
    for (j, l) in enumerate(lanes)
        t = reinterpret(UInt64, b.t[l])
        any(i -> reinterpret(UInt64, b.t[lanes[i]]) == t, 1:(j - 1)) || (n += 1)
    end
    return n
end

"""
    eval_group!(b, d, lanes)

Evaluate the requests of `lanes` (one document `d`, forcing set and
parameters), `d.L` lanes per call, each at its own time, into each lane's
output column. A function barrier: everything below is concretely typed.
"""
function eval_group!(b::Batcher, d::LaneDoc, lanes::AbstractVector{Int})
    w = _acquire(d)
    try
        L, nu = d.L, d.nu
        n = length(lanes)
        c0 = 0
        while c0 < n
            nb = min(L, n - c0)
            for l in 1:nb
                lane = lanes[c0 + l]
                u = b.u[lane]
                @inbounds for e in 1:nu
                    w.u[(e - 1) * L + l] = u[e]
                end
                coords, cell = b.coords[lane], b.cell[lane]
                @inbounds for row in axes(coords, 1)
                    w.cells[row, l] = coords[row, cell]
                end
                w.ts[l] = b.t[lane]
            end
            lane1 = lanes[c0 + 1]
            fs = b.fs[lane1]::EarthSciAST.ForcingSet
            profiled = _profile_document_start()
            served = 0
            try
                EarthSciAST.rhs!(w.du, d.lp, w.ws, w.u, w.aux, b.P[lane1], view(w.ts, 1:nb), fs, w.cells, nb)
                for l in 1:nb
                    out = resize!(b.out[lanes[c0 + l]], nu)
                    @inbounds for e in 1:nu
                        out[e] = w.du[(e - 1) * L + l]
                    end
                end
                served = nb
            finally
                _profile_document_stop(profiled, d.path, :lanes, served)
            end
            c0 += nb
        end
    finally
        _release(d, w)
    end
    return nothing
end

"""Post cell `cell`'s request (state `x`, one cell, species in leaf order) of document `d`, model state `bg`, parameters `p`, at `t`; its output column."""
function lane_submit!(lo::LaneOps, d::LaneDoc, b::Batcher, lane::Int, cell, x, bg, p, t)
    u = resize!(b.u[lane], d.nu)
    fill!(u, 0.0)
    @inbounds for (off, i, start) in d.fill
        u[off + 1] = i > 0 ? Float64(x[i]) : bg[start + cell - 1]
    end
    P = resize!(b.P[lane], length(d.pidx))
    @inbounds for j in eachindex(d.pidx)
        P[j] = p[d.pidx[j]]
    end
    b.doc[lane] = d
    b.coords[lane] = lo.coords
    b.cell[lane] = cell
    b.t[lane] = Float64(t)
    b.fs[lane] = with_array_inputs(d.array_inputs, lane_forcing(d, lo.forcing, t), p)
    return submit!(b, lane)
end

function pooled_rhs!(lo::LaneOps, b::Batcher, lane, out, cell, x, bg, p, t)
    du = lane_submit!(lo, lo.rhs, b, lane, cell, x, bg, p, t)
    for (off, i) in lo.rhs_out
        out[i] += du[off + 1]
    end
    return out
end

function pooled_ft!(lo::LaneOps, b::Batcher, lane, out, cell, x, bg, p, t)
    d = lo.time
    d === nothing && return out
    du = lane_submit!(lo, d, b, lane, cell, x, bg, p, t)
    for (off, i) in lo.time_out
        out[i] += du[off + 1]
    end
    return out
end

function pooled_jac!(lo::LaneOps, b::Batcher, lane, out, cell, x, bg, p, t)
    du = lane_submit!(lo, lo.jac, b, lane, cell, x, bg, p, t)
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
provides(o::UnitOperator, call::Symbol) = call in (:rhs, :jac, :vjp_u) ||
    (call in (:ft, :vjp_p, :hess_u, :hess_p, :ft_vjp_u, :ft_vjp_p) && provides(o.base, call))

"""
Whether a call takes the lane programs: none under a tangent, whose dual
numbers the operator takes over the leaf's whole state.
"""
_in_lanes(o::UnitOperator, x, p, t) = o.lanes !== nothing && !takes_duals(x, p, t)

"""The leaf's state at the invocation's start with the unit's state `x` at the unit's cells."""
function _leaf_vector(o::UnitOperator, x)
    tg = o.target
    # A pointwise operator's rows read the unit's cells only, so the others'
    # values carry no tangent.
    y = copyto!(similar(x, length(tg.xbg)), tg.xbg)
    m, nc = o.m, o.ncells
    @inbounds for i in 1:o.n, (k, c) in enumerate(tg.cells)
        y[(i - 1) * nc + c] = x[(i - 1) * m + k]
    end
    return y
end

"""`out += g(leaf vector)` at the unit's rows, for a call `g(out, y)` over the leaf's whole state."""
function _whole!(g, o::UnitOperator, out, x)
    y = _leaf_vector(o, x)
    fo = zeros(eltype(out), length(y))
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
    bt = tg.batch
    lanes = _in_lanes(o, x, p, t)
    !lanes || bt === nothing || return pooled_rhs!(o.lanes, bt[1], bt[2], out, tg.cells[1], x, tg.bg, p, t)
    lanes && return lane_rhs!(o.lanes, out, o.target.cells, x, o.target.bg, p, t)
    return _whole!((fo, y) -> rhs!(o.base, fo, y, p, t), o, out, x)
end

function ft!(o::UnitOperator, out, x, p, t)
    depends_on_t(o) || return out
    tg = o.target
    bt = tg.batch
    lanes = _in_lanes(o, x, p, t)
    !lanes || bt === nothing || return pooled_ft!(o.lanes, bt[1], bt[2], out, tg.cells[1], x, tg.bg, p, t)
    lanes && return lane_ft!(o.lanes, out, o.target.cells, x, o.target.bg, p, t)
    return _whole!((fo, y) -> ft!(o.base, fo, y, p, t), o, out, x)
end

function jac!(o::UnitOperator, out, x, p, t)
    tg = o.target
    bt = tg.batch
    lanes = _in_lanes(o, x, p, t)
    !lanes || bt === nothing || return pooled_jac!(o.lanes, bt[1], bt[2], out, tg.cells[1], x, tg.bg, p, t)
    lanes && return lane_jac!(o.lanes, out, o.target.cells, x, o.target.bg, p, t)
    y = _leaf_vector(o, x)
    if out isa StaticBlockJacobian
        s = out.pattern
        S = StaticBlockJacobian{eltype(out.data)}(o.ncells, s)
        jac!(o.base, S, y, p, t)
        for slot in eachindex(s.entries), (k, c) in enumerate(tg.cells)
            v = S.data[(slot - 1) * o.ncells + c]
            _unwritten(v) || (out.data[(slot - 1) * o.m + k] += v)
        end
        return out
    end
    S = BlockJacobian{_eltype(out)}(o.ncells, o.n)
    jac!(o.base, S, y, p, t)
    m = o.m
    for i in 1:o.n, j in 1:o.n, (k, c) in enumerate(o.target.cells)
        v = _entry(S, (i - 1) * o.ncells + c, (j - 1) * o.ncells + c)
        # Only the entries the operator wrote: an entry it did not write is
        # never added, as the lane path adds only the band points.
        _unwritten(v) && continue
        addentry!(out, (i - 1) * m + k, (j - 1) * m + k, v)
    end
    return out
end

"""Whether a Jacobian entry read from fresh storage is the zero it started at."""
_unwritten(v::Float64) = v === 0.0
_unwritten(v) = iszero(ForwardDiff.value(v)) && iszero(ForwardDiff.partials(v))

# The calls of the adjoint (spec/partitioning.md §11). `vjp_u` is the
# transposed product of the unit's Jacobian blocks. The others evaluate the
# operator over the leaf's whole state with the unit's cells set and a
# cotangent that is zero at every other cell, which those cells' terms then
# add nothing to.

"""The cotangent `w` of the unit's rows over the leaf's whole state, zero at the other cells."""
function _leaf_cotangent(o::UnitOperator, w)
    y = zeros(eltype(w), o.n * o.ncells)
    m, nc = o.m, o.ncells
    @inbounds for i in 1:o.n, (k, c) in enumerate(o.target.cells)
        y[(i - 1) * nc + c] = w[(i - 1) * m + k]
    end
    return y
end
_leaf_cotangents(o::UnitOperator, μ) = [(_leaf_cotangent(o, a), b isa Number ? b : _leaf_cotangent(o, b)) for (a, b) in μ]

function vjp_u!(o::UnitOperator, out, x, p, t, w)
    _in_lanes(o, x, p, t) && return lane_vjp_u!(o.lanes, out, o.target.cells, x, o.target.bg, p, t, w)
    return _whole!((fo, y) -> vjp_u!(o.base, fo, y, p, t, _leaf_cotangent(o, w)), o, out, x)
end
state_product!(o::UnitOperator, out, x, p, t, w) = vjp_u!(o, out, x, p, t, w)

"""The lanes of reverse product `kind` for a call at `x`, `p` and `t`, or `nothing`."""
function _product_lanes(o::UnitOperator, kind, x, p, t)
    _in_lanes(o, x, p, t) || return nothing
    P = lane_product!(o.lanes, kind)
    return P isa LaneProduct ? P : nothing
end

for (call, kind, time) in ((:hess_u!, "hess_u", false), (:ft_vjp_u!, "ft_vjp_u", true))
    @eval function $call(o::UnitOperator, out, x, p, t, μ)
        P = _product_lanes(o, $kind, x, p, t)
        if P === nothing
            w = $(time ? :(_leaf_cotangent(o, μ)) : :(_leaf_cotangents(o, μ)))
            return _whole!((fo, y) -> $call(o.base, fo, y, p, t, w), o, out, x)
        end
        lane_product_eval(o.lanes, P, o.target.cells, x, o.target.bg, p, t, $(time ? :(((μ, 1.0),)) : :μ)) do i, k, v
            out[(i - 1) * o.m + k] += v
        end
        return out
    end
end
# Each parameter's total: the sum of the shares of the unit's cells, in their order.
for (call, kind, one, second) in (
        (:vjp_p!, "vjp", true, nothing), (:hess_p!, "hess_p", false, nothing), (:ft_vjp_p!, "ft_vjp_p", true, 1.0),
    )
    @eval function $call(o::UnitOperator, out, x, p, t, μ)
        P = _product_lanes(o, $kind, x, p, t)
        if P === nothing
            w = $(one ? :(_leaf_cotangent(o, μ)) : :(_leaf_cotangents(o, μ)))
            length(out) == length(p) && return $call(o.base, out, _leaf_vector(o, x), p, t, w)
            all = $call(o.base, zeros(length(p)), _leaf_vector(o, x), p, t, w)
            return add_totals!(add -> foreach(add, eachindex(all), all), out)
        end
        return add_totals!(out) do add
            lane_product_eval((q, _, v) -> add(q, v), o.lanes, P, o.target.cells, x, o.target.bg, p, t, $(one ? :(((μ, $second),)) : :μ))
        end
    end
end

forcing_active(o::UnitOperator) = forcing_active(o.base)
function forcing_cotangent!(o::UnitOperator, kind::Symbol, x, p, t, v)
    P = _product_lanes(o, FORCING_KINDS[kind], x, p, t)
    if P === nothing
        w = kind === :hess ? _leaf_cotangents(o, v) : _leaf_cotangent(o, v)
        return forcing_cotangent!(o.base, kind, _leaf_vector(o, x), p, t, w)
    end
    F = o.lanes.forcing
    pairs = kind === :vjp ? ((v, nothing),) : kind === :ft ? ((v, 1.0),) : v
    add_contributions!(F.adjoint, P.forcing, t) do add
        lane_product_eval(add, o.lanes, P, o.target.cells, x, o.target.bg, p, t, pairs)
    end
    return nothing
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

"""
The lane capacity of a leaf of `dt_scope` `kind` when the plan gives none
(spec/partitioning.md §10.1: the runtime chooses; it changes no result). Each
call of a lane program costs about the same beside its cells' work, which 8 cells
do not outweigh. On reseact 32 take a third of the forward time of 8.
"""
default_lanes(kind::Symbol) = kind === :shard ? 32 : 8

ScopeState(kind::Symbol, ncells, n, nshards, reshard_every, capacity) = ScopeState(
    kind, ncells, n, max(nshards, 1), reshard_every, max(capacity, 1), 1, false, ControllerState[], Vector{Int}[], -1,
    Float64[], Float64[], Vector{Int}[], nothing, ReentrantLock()
)

"""
    products_over_state(s::ScopeState) -> Vector{String}

The reverse products used so far that have no form per cell, each with the
reason: a unit evaluates these over the whole leaf, which costs the same for a
shard as for all of its cells.
"""
function products_over_state(s::ScopeState)
    s.lanes isa Vector || return String[]
    return String["operator '$(lo.op.name)': $kind: $P" for lo in s.lanes if lo !== nothing for (kind, P) in lo.products if P isa String]
end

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
tolerances carry the unit's [`CellRatios`](@ref) (§6.2). Its nonnegative DOFs
are set per unit by [`unit_nonnegative!`](@ref).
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
        # D213: a species the leaf leaves out of its error norm (a pure
        # output) is left out at every cell of the unit.
        ctl = Set(leaf.tol.dofs)
        udofs = Int[(i - 1) * m + k for i in 1:n if ((i - 1) * nc + 1) in ctl for k in 1:m]
        skp = Set(leaf.tol.skipped)
        uskip = Int[(i - 1) * m + k for i in 1:n if ((i - 1) * nc + 1) in skp for k in 1:m]
        tol = Tolerances(leaf.tol.reltol, abstol, udofs, s.kind === :shard ? CellRatios(m) : nothing, uskip)
    end
    # The unit's nonnegative DOFs depend on its cells: [`unit_nonnegative!`](@ref)
    # sets them per unit.
    nonneg = Int[]
    ul = LeafNode(
        leaf.id, leaf.opnames, OperatorSum(ops), leaf.tab, leaf.method, leaf.dt, tol, leaf.dt0, leaf.dtmin, leaf.dtmax,
        leaf.controller, leaf.maxiters, nonneg, leaf.on_violation, leaf.bindings, leaf.linsolve, leaf.check_stages, nothing,
        imex, nothing
    )
    return ul, target
end

"""
    unit_abstol!(ul, leaf, cells, nc)

The unit leaf's absolute tolerances: the leaf's at the unit's cells.
"""
function unit_abstol!(ul, leaf, cells, nc)
    ul.tol === nothing && return ul
    m = length(cells)
    for k in eachindex(ul.tol.abstol)
        ul.tol.abstol[k] = leaf.tol.abstol[(k - 1) ÷ m * nc + cells[(k - 1) % m + 1]]
    end
    return ul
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
        tol = Tolerances(tol.reltol, tol.abstol, tol.dofs, CellRatios(length(tol.cells.acc)), tol.skipped)
    end
    # Its tolerances are set for each unit ([`unit_abstol!`](@ref)).
    tol === nothing || (tol = Tolerances(tol.reltol, copy(tol.abstol), tol.dofs, tol.cells, tol.skipped))
    c = LeafNode(
        ul.id, ul.opnames, resum(ul.ops), ul.tab, ul.method, ul.dt, tol, ul.dt0, ul.dtmin, ul.dtmax, ul.controller,
        ul.maxiters, copy(ul.nonnegative), ul.on_violation, ul.bindings, ul.linsolve, ul.check_stages, ul.ψ, imex, ul.state,
        ul.scope
    )
    return c, target
end

"""
    unit_nonnegative!(ul, nonneg, cells, n, nc)

Set unit leaf `ul`'s nonnegative DOFs to those of its cells `cells`: unit DOF
`(i, k)` (species `i`, the unit's `k`-th cell) is nonnegative exactly when
the leaf's DOF of species `i` at cell `cells[k]` is (`nonneg`, a mask over the
leaf's `n * nc` DOFs), in ascending order.
"""
function unit_nonnegative!(ul, nonneg::BitVector, cells::Vector{Int}, n::Int, nc::Int)
    v = ul.nonnegative
    empty!(v)
    any(nonneg) || return v
    m = length(cells)
    for i in 1:n, (k, c) in enumerate(cells)
        nonneg[(i - 1) * nc + c] && push!(v, (i - 1) * m + k)
    end
    return v
end

"""The planned operator under a leaf's operator (`LeafOperator` or `PlannedOperator`), or `nothing`."""
_planned(o::PlannedOperator) = o
_planned(o::LeafOperator) = o.op
_planned(o) = nothing

"""
The lane programs of a scoped leaf's operators, built on first use, by
operator: `nothing` for an operator that is not a plan's (a hand-written one),
which its unit operator evaluates over the leaf's whole state. `false` when no
operator is a plan's.
"""
function scope_lanes!(leaf::LeafNode, s::ScopeState, pnames, tspan)
    s.whole_state && return nothing
    return lock(s.lock) do
        s.lanes === nothing || return s.lanes
        planned = [_planned(o) for o in leaf.ops.ops]
        all(isnothing, planned) && return (s.lanes = false)
        L = something(planned...).layout
        dofs = leaf.state === nothing ? collect(1:length(L.names)) : leaf.state.dofs
        species = String[]
        for x in sort!(collect(keys(L.offset)))
            o = L.offset[x]
            any(d -> o < d <= o + prod(L.extents[x]; init = 1), dofs) && push!(species, x)
        end
        s.lanes = Any[op === nothing ? nothing : lane_ops(op, species, s.capacity, pnames, tspan) for op in planned]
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
const ScopedOutcome = LeafOutcome{Float64}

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
    scoped_forward(leaf, s, x, bg, p, ta, tb, path, Δmacro, stops, k, pnames, tspan; sample, end_value) -> LeafOutcome

One invocation of the scoped leaf `leaf` over `[ta, tb]` from its state `x`,
the model state at its start being `bg`, in macro step `k`: every unit
integrated by [`leaf_forward`](@ref) on the executor threads, then merged
(spec/partitioning.md §2.3, §2.4): the state, the counts summed, the first
non-success in unit order, the per-cell or per-shard records of §11.

Every unit is integrated, whatever another unit's outcome, so what the merge
sees never depends on the thread count or the order of work: a unit that
ends with a non-success code is merged like any other (its counts and
records, in unit order), and the invocation's code is the first non-success
in unit order. A unit whose integration throws contributes nothing to the
merge; after the merge, the first such exception in unit order is rethrown.
"""
function scoped_forward(leaf, s, x, bg, p, ta, tb, path, Δmacro, stops, k, pnames, tspan; sample = nothing, end_value::Bool = true)
    if sample === nothing || length(stops) <= 1
        return _scoped_forward(leaf, s, x, bg, p, ta, tb, path, Δmacro, stops, k, pnames, tspan, nothing, end_value)
    end
    return mktemp() do _, io
        _scoped_forward(leaf, s, x, bg, p, ta, tb, path, Δmacro, stops, k, pnames, tspan, (io, sample), end_value)
    end
end

# Independent units can be several stops apart. Save their slices on disk
# until the last unit reaches each stop, then assemble and emit one state.
function scoped_sampler(io, sample, units, stops, x, n, nc)
    offsets = [0; cumsum([sizeof(Float64) * n * length(cells) for cells in units])]
    stride = last(offsets)
    counts = zeros(Int, length(stops) - 1)
    state = copy(x)
    buffer = Float64[]
    guard = ReentrantLock()
    failed = Ref(false)
    return function (i, t, values)
        return lock(guard) do
            failed[] && return nothing
            try
                j = searchsortedfirst(stops, t)
                j < length(stops) && stops[j] == t || error("unexpected scoped output stop at t=$t")
                base = Base.checked_mul(stride, j - 1)
                seek(io, Base.checked_add(base, offsets[i]))
                write(io, values)
                counts[j] += 1
                if counts[j] == length(units)
                    seek(io, base)
                    for cells in units
                        m = length(cells)
                        read!(io, resize!(buffer, n * m))
                        for sp in 1:n, (k, c) in enumerate(cells)
                            state[(sp - 1) * nc + c] = buffer[(sp - 1) * m + k]
                        end
                    end
                    sample(t, state)
                end
            catch
                failed[] = true
                rethrow()
            end
            return nothing
        end
    end
end

"""
    run_executors(work, total)

`work(k)` for `k` in `1:total`: inline when `total` is 1, else each on a task
of its own, with the caller's parameter scope. Every task ends before a
failure, the first in task order, is rethrown.
"""
function run_executors(work, total)
    total == 1 && return work(1)
    tids = zeros(Int, total)
    layout = _profile_context()
    # The run's array identity and the macro step's parameter scope
    # (D261), which the started tasks end within.
    params = param_context()
    function worker(k)
        tids[k] = Threads.threadid()
        # A lane evaluation can still need a whole-domain kept value.
        task_local_storage(:esi_executor_task, true)
        return enter_param_context(params) do
            task_local_storage(() -> work(k), :esi_profile_layout, layout)
        end
    end
    tasks = [Threads.@spawn worker(k) for k in 1:total]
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
    return nothing
end

"""The integrand of a functional over time at a unit's cells, over the unit's state vector."""
function unit_integrand(ψ::Integrand, cells, n, nc)
    m = length(cells)
    dofs = Int[(i - 1) * m + k for i in 1:n for (k, c) in enumerate(cells) if !iszero(ψ.w[(i - 1) * nc + c])]
    return Integrand(dofs, ψ.weight, n * m)
end

"""
    bind_unit!(ul, target, leaf, s, cells, x, bg, nnmask, batch) -> LeafNode

The unit leaf `ul` over the cells `cells`: its target, nonnegative DOFs,
absolute tolerances and integrand.
"""
function bind_unit!(ul, target, leaf, s, cells, x, bg, nnmask, batch)
    target.cells = cells
    target.xbg = x
    target.bg = bg
    target.batch = batch
    unit_nonnegative!(ul, nnmask, cells, s.n, s.ncells)
    unit_abstol!(ul, leaf, cells, s.ncells)
    return leaf.ψ === nothing ? ul : with_integrand(ul, unit_integrand(leaf.ψ, cells, s.n, s.ncells))
end

"""The leaf's nonnegative DOFs as a mask over its state vector."""
function nonnegative_mask(leaf, s)
    mask = falses(s.n * s.ncells)
    mask[leaf.nonnegative] .= true
    return mask
end

function _scoped_forward(
        leaf::LeafNode, s::ScopeState, x::Vector{Float64}, bg::Vector{Float64}, p, ta::Float64, tb::Float64,
        path::String, Δmacro::Float64, stops::Vector{Float64}, k::Int, pnames, tspan, spool, end_value::Bool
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
    samples = spool === nothing ? nothing : scoped_sampler(spool..., units, stops, x, n, nc)
    if length(s.units) != length(units)
        s.units = [ControllerState(leaf.tab.controller) for _ in units]
    end
    lanes = scope_lanes!(leaf, s, pnames, tspan)
    lanes === false && (lanes = nothing)
    make_resident!(leaf, ta, tb)
    # The leaf's nonnegative DOFs, as a mask (each unit takes its cells', §2.3).
    nnmask = nonnegative_mask(leaf, s)
    # Each executor writes its own slot. The merge runs after every executor joins.
    results = Vector{Union{UnitFailure, Tuple{ScopedOutcome, ControllerState, Union{Nothing, Vector{Float64}}}}}(undef, length(units))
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
    array_inputs = ScopedArrayInputs()
    function work(k)
        held = Dict{Int, Any}()
        b = batchers[div(k - 1, per) + 1]
        batch = b === nothing ? nothing : (b, (k - 1) % per + 1)
        try
            task_local_storage(:esi_scoped_array_inputs, array_inputs) do
                _work(held, batch)
            end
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
            base, target = get!(() -> unit_clone(template(m)), held, m)
            ul = bind_unit!(base, target, leaf, s, cells, x, bg, nnmask, batch)
            xu = Float64[x[(sp - 1) * nc + c] for sp in 1:n for c in cells]
            cs = copy(s.units[i])
            # The unit's cells' R_c so far in the macro step, to which each
            # step attempt adds, in attempt order (§6.2).
            # Unit leaves have heterogeneous operator types, but a cell signal always has this layout.
            cr = (ul.tol === nothing ? nothing : ul.tol.cells)::Union{Nothing, CellRatios}
            if cr !== nothing
                for (kk, c) in enumerate(cells)
                    cr.acc[kk] = s.signal[c]
                end
            end
            results[i] = try
                visit = samples === nothing ? nothing : (t, u) -> samples(i, t, u)
                out = _profile_in_leaf(leaf.id) do
                    leaf_forward(ul, cs, xu, p, ta, tb, path, Δmacro, copy(stops); sample = visit, end_value)
                end
                (out, cs, cr === nothing ? nothing : copy(cr.acc))
            catch e
                e isa InterruptException && rethrow()
                # The unit's failure; the executor goes on with the next unit,
                # so every unit runs whatever the threads (see above).
                UnitFailure(e)
            end
        end
        return nothing
    end
    run_executors(work, nt * per)
    # Merge, units in order.
    xnew = copy(x)
    rec = LeafRecord(path, ta, tb - ta, NTuple{2, Float64}[], 0, 0, "Success", Pair{Int, Vector{Int}}[])
    nf = 0
    # The increment of a functional over time: the units' sums, in unit order.
    q = 0.0
    interior = Tuple{Float64, Vector{Float64}}[]
    acc, rej = Int[], Int[]
    shard_recs = ShardRecord[]
    failed = nothing
    thrown = nothing
    # Clips by step index (numbered within each unit), as the leaf's 0-based
    # state-vector indices (spec/tape.md §2).
    clips = Dict{Int, Set{Int}}()
    for (i, cells) in enumerate(units)
        res = results[i]
        # A unit that threw: the first in unit order is rethrown after the
        # merge. (Every unit ran: a failure outside the units was thrown above.)
        if res isa UnitFailure
            thrown === nothing && (thrown = res.e)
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
        q += out.q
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
    thrown === nothing || throw(thrown)
    return LeafOutcome(xnew, rec, nf, interior, q)
end

# ---------------------------------------------------------------------------
# Replay and adjoint of a `shard` leaf (spec/partitioning.md §11)

"""
    recorded_shards(run, tape, id, k, occ) -> Vector{Vector{Int}}

The shards (1-based cells) of leaf `id`'s invocation `occ` in macro step `k`.
A record lists a shard's cells only when they changed, so the others are the
last ones listed: by an earlier invocation of the macro step, by the
checkpoint at its start, or by an earlier macro step.
"""
function recorded_shards(run, tape::Tape, id, k, occ)
    rec = tape[invocation_path(k, id, occ)]
    rec.shards === nothing && throw(ReplayMismatchError("$(rec.path): the record of a dt_scope shard leaf has no shards"))
    out = Union{Nothing, Vector{Int}}[nothing for _ in rec.shards]
    function take!(o, j)
        r = tape[invocation_path(j, id, o)]
        r isa LeafRecord && r.shards !== nothing && length(r.shards) == length(out) || return
        for (i, sh) in enumerate(r.shards)
            out[i] === nothing && sh.cells !== nothing && (out[i] = sh.cells .+ 1)
        end
        return
    end
    for o in occ:-1:0
        take!(o, k)
    end
    cp = tape === run.tape ? get(run.checkpoints, k + 1, nothing) : nothing
    if cp !== nothing && haskey(cp.units, id) && length(cp.units[id].recorded) == length(out)
        for (i, cells) in enumerate(cp.units[id].recorded)
            out[i] === nothing && (out[i] = copy(cells))
        end
    end
    j = k - 1
    while j >= 0 && any(isnothing, out)
        o = -1
        while haskey(tape, invocation_path(j, id, o + 1))
            o += 1
        end
        for oo in o:-1:0
            take!(oo, j)
        end
        j -= 1
    end
    any(isnothing, out) && throw(ReplayMismatchError("$(rec.path): the tape does not list the cells of every shard"))
    return Vector{Int}[x for x in out]
end

"""Each shard's part of an invocation's record: its steps, and its clips over its own state vector."""
function unit_records(s::ScopeState, rec::LeafRecord, units)
    nc = s.ncells
    at = fill((0, 0), nc)
    for (i, cells) in enumerate(units), (k, c) in enumerate(cells)
        1 <= c <= nc && at[c] == (0, 0) || throw(ReplayMismatchError("$(rec.path): the recorded shards are not a partition of the leaf's $nc cells"))
        at[c] = (i, k)
    end
    (0, 0) in at && throw(ReplayMismatchError("$(rec.path): the recorded shards leave out a cell"))
    parts = [
        LeafRecord(rec.path, rec.t, rec.dt, sh.steps, sh.accepted, sh.rejected, "Success", Pair{Int, Vector{Int}}[])
            for sh in rec.shards
    ]
    # The record merges the shards' clips by the step index in a shard.
    for (step, dofs) in rec.clips
        mine = Dict{Int, Vector{Int}}()
        for d in dofs
            i, k = at[d % nc + 1]
            push!(get!(Vector{Int}, mine, i), div(d, nc) * length(units[i]) + k - 1)
        end
        for (i, v) in mine
            push!(parts[i].clips, step => sort!(v))
        end
    end
    return parts
end

"""
    each_shard(f, leaf, s, units, x, bg, pnames, tspan)

`f(i, ul, cells)` for every shard `i` on the executor threads, `ul` the unit
leaf over its cells. Every shard runs; then the first failure in shard order
is rethrown.
"""
function each_shard(f, leaf, s::ScopeState, units, x, bg, pnames, tspan)
    lanes = scope_lanes!(leaf, s, pnames, tspan)
    lanes === false && (lanes = nothing)
    nnmask = nonnegative_mask(leaf, s)
    failures = Vector{Any}(nothing, length(units))
    next = Threads.Atomic{Int}(1)
    templates = Dict{Int, Any}()
    tlock = ReentrantLock()
    template(m) = lock(() -> get!(() -> first(unit_leaf(leaf, s, m, lanes)), templates, m), tlock)
    array_inputs = ScopedArrayInputs()
    function work(_)
        held = Dict{Int, Any}()
        return task_local_storage(:esi_scoped_array_inputs, array_inputs) do
            while true
                i = Threads.atomic_add!(next, 1)
                i > length(units) && break
                cells = units[i]
                base, target = get!(() -> unit_clone(template(length(cells))), held, length(cells))
                try
                    f(i, bind_unit!(base, target, leaf, s, cells, x, bg, nnmask, nothing), cells)
                catch e
                    e isa InterruptException && rethrow()
                    failures[i] = e
                end
            end
            return nothing
        end
    end
    run_executors(work, clamp(s.threads, 1, max(length(units), 1)))
    for e in failures
        e === nothing || throw(e)
    end
    return nothing
end

"""
    scoped_replay(leaf, s, u, bg, p, rec, units, stops, pnames, tspan; keep, visit, qacc, qheld) -> (u′, traces)

Replay a `shard` leaf's invocation: each shard its own recorded steps
([`leaf_replay`](@ref)), on the executor threads, merged as the forward run
merges them. With `keep`, `traces` holds each shard's steps for its adjoint.
`visit(t, u)` sees the leaf's state at every stop.
"""
function scoped_replay(
        leaf, s::ScopeState, u, bg, p, rec::LeafRecord, units, stops, pnames, tspan;
        keep::Bool = false, visit = nothing, qacc = nothing, qheld = nothing
    )
    parts = unit_records(s, rec, units)
    n, nc = s.n, s.ncells
    make_resident!(leaf, rec.t, last(stops))
    # Each shard has an equal part of the room, so what is kept does not
    # depend on the threads.
    room = keep ? kept_room() : nothing
    share = room === nothing ? 0 : div(room.left, length(units))
    results = Vector{Any}(undef, length(units))
    each_shard(leaf, s, units, _values(u), _values(bg), pnames, tspan) do i, ul, cells
        states = keep ? Any[] : nothing
        seen = Dict{Float64, Any}()
        see = visit === nothing ? nothing : (t, y) -> (insorted(t, stops) && (seen[t] = copy(y)); nothing)
        q = qacc === nothing ? nothing : Ref{Any}(zero(qacc[]))
        mine = room === nothing ? nothing : KeptRoom(share)
        xu = [u[(sp - 1) * nc + c] for sp in 1:n for c in cells]
        xu = task_local_storage(KEPT_ROOM_KEY, mine) do
            leaf_replay(ul, xu, p, parts[i], copy(stops); states, visit = see, qacc = q)
        end
        results[i] = (xu, states, seen, q === nothing ? nothing : q[], mine === nothing ? 0 : share - mine.left)
    end
    function merged(pick)
        y = similar(u, mapreduce(r -> eltype(pick(r)), promote_type, results))
        for (r, cells) in zip(results, units), sp in 1:n, (k, c) in enumerate(cells)
            y[(sp - 1) * nc + c] = pick(r)[(sp - 1) * length(cells) + k]
        end
        return y
    end
    room === nothing || (room.left -= sum(r -> r[5], results))
    if visit !== nothing
        for t in stops
            all(r -> haskey(r[3], t), results) && visit(t, merged(r -> r[3][t]))
        end
    end
    if qacc !== nothing && leaf.ψ !== nothing
        q = foldl((a, r) -> a + r[4], results; init = zero(qacc[]))
        qacc[] = qacc[] + (qheld === nothing ? q : q + qheld)
    end
    return merged(first), Any[r[2] for r in results]
end

"""
    scoped_adjoint!(entry, λ, p̄, seeds) -> λ

Reverse one invocation of a `shard` leaf (spec/adjoint.md §5.1): every shard's
steps over its own state vector, on the executor threads. Each shard sums its
cotangents of the scalar parameters by itself, and its contributions to array
parameters and to forcing ([`ShardShare`](@ref)); they are added in shard order, so the thread count
changes no bit.
"""
function scoped_adjoint!(entry, λ, p̄, seeds)
    _, leaf, rec, x, bg, units, stops, traces, pnames, tspan = entry
    s = leaf.scope
    n, nc = s.n, s.ncells
    dofs = leaf.state === nothing ? (1:length(λ)) : leaf.state.dofs
    λo = copy(λ)
    # The point terms at the interior stops: each shard adds its own at the
    # step that ends there; the states the leaf does not advance take theirs
    # here.
    inner = [τ for τ in unique(stops) if τ != last(stops) && haskey(seeds, τ)]
    for τ in inner
        λo .+= seeds[τ]
    end
    results = Vector{Any}(undef, length(units))
    each_shard(leaf, s, units, x, bg, pnames, tspan) do i, ul, cells
        mine = Int[dofs[(sp - 1) * nc + c] for sp in 1:n for c in cells]
        pu = zeros(scalar_parameters(pnames))
        states = traces[i]
        traces[i] = nothing
        share = ShardShare()
        λu = task_local_storage(STEP_PARAMS_KEY, nothing) do
            task_local_storage(SHARD_SHARE_KEY, share) do
                _leaf_adjoint!(
                    (:leaf, ul, nothing, nothing, nothing, stops, states), λ[mine], pu, Dict(τ => seeds[τ][mine] for τ in inner)
                )
            end
        end
        results[i] = (mine, λu, pu, share)
    end
    for (mine, λu, pu, share) in results
        λo[mine] = λu
        @views p̄[1:length(pu)] .+= pu
        merge_share!(share, p̄)
    end
    held_cotangent!(λo, leaf, rec.dt)
    return λo
end
