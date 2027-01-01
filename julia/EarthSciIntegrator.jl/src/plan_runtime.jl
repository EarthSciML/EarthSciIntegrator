# Executing a plan (spec/operator-interface.md §8, spec/toy-problems.md §4):
# the operators the schedule names, built from the plan's entries and their
# derived documents, and a run of the plan's resolved schedule on them.
#
# A `PlannedOperator` acts on the whole model state in canonical order (§8.2,
# spec/plan.md §4): state names sorted by code point, each array's cells
# column-major. A leaf advances only its own state, the union of its
# operators' `writes` in canonical order (§8.2): its operators are bound to
# it as `LeafOperator`s, which the interpreter binds to the model state at
# the start of each invocation (`with_background`) and which fill every
# other state from it, so those are constants of the leaf.

"""
A workspace of a [`PlanDocument`](@ref) for one caller: EarthSciAST's, the
slot, output and parameter buffers, and the auxiliary buffer and forcing set
the program's `rhs!` is given. Nothing a call writes is shared between
callers.

It also keeps the inputs of its last whole-domain evaluation, whose output
`du` still holds: the slots `last` and parameters `lastP` it was made at
(allocated at the first whole-domain evaluation),
its time and the epoch of its forcing set. An evaluation at the same inputs,
bit for bit, takes that output instead of running the program again
([`evaluate`](@ref)), as the Rust runtime's `Program::eval_packed` does.
"""
mutable struct DocWorkspace{W}
    const ws::W
    U::Vector{Float64}
    const du::Vector{Float64}
    const P::Vector{Float64}
    const aux::Vector{Float64}
    const fs::EarthSciAST.ForcingSet
    last::Union{Nothing, Vector{Float64}}
    lastP::Union{Nothing, Vector{Float64}}
    valid::Bool
    t::UInt64
    epoch::UInt64
end

"""A new workspace for program `prog`, with `nslots` slots and `npar` parameters."""
DocWorkspace(@nospecialize(prog), nslots::Integer, npar::Integer, threads::Int = 1) = DocWorkspace(
    applicable(EarthSciAST.rhs_workspace, prog, threads) ?
        EarthSciAST.rhs_workspace(prog, threads) : EarthSciAST.rhs_workspace(prog), zeros(nslots), zeros(nslots), zeros(npar),
    zeros(EarthSciAST.tile_layout(prog).n_aux), EarthSciAST.default_forcing_set(prog),
    nothing, nothing, false, UInt64(0), UInt64(0)
)

"""Whether the equally sized memo buffers `a` and `b` hold the same values bit for bit (`-0.0` and `0.0` differ; a NaN equals only the same NaN)."""
same_memo_bits(a::Vector{Float64}, b::Vector{Float64}) =
    GC.@preserve a b ccall(:memcmp, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Csize_t), a, b, sizeof(a)) == 0

"""
    same_inputs!(w, t, set) -> Bool

Whether the slots `w.U` and parameters `w.P` just filled, the time `t` and
the forcing set `set` are those of the workspace's last whole-domain
evaluation, bit for bit and by the set's epoch (which a change of a run-time
array parameter, a stored array or an invariant value moves, as each gives a
new set). The comparison covers the entire state buffer, including blocks
the program never reads. After either result, `w` records the inputs by
exchanging state buffers so the next call fills the older one.
"""
function same_inputs!(w::DocWorkspace, t::Float64, set)
    if w.last === nothing
        # The memo compares equal-length pairs. Swapping the state buffers
        # preserves their lengths, and neither parameter buffer is resized.
        last = similar(w.U)
        w.lastP = similar(w.P)
        w.last = last
    end
    U, lastU, lastP = w.U, w.last::Vector{Float64}, w.lastP::Vector{Float64}
    same = w.valid && w.t == reinterpret(UInt64, t) && w.epoch == set.epoch &&
        same_memo_bits(U, lastU) && same_memo_bits(w.P, lastP)
    w.U, w.last = lastU, U
    if !same
        w.valid = false
        copyto!(lastP, w.P)
        w.t = reinterpret(UInt64, t)
        w.epoch = set.epoch
    end
    return same
end

"""
One evaluation of the kept document (D250, D261): the bits of the scalar
parameters it read, the values of the array parameters in the parameter
vector it read (concatenated), the versions of the stored array parameters it
read, the forward run in which those were last found current (0: none), its
generation and the kept values.
"""
mutable struct KeptEntry
    const bits::Vector{UInt64}
    const arrays::Vector{Float64}
    const versions::Vector{UInt64}
    run::UInt64
    const generation::Int
    const values::Vector{Vector{Float64}}
end

"""
    KeptValues

A plan's kept observeds (spec/plan.md §6.12, spec/operator-interface.md
§8.7, D250): their names, the kept document's evaluator (a
[`FrozenDocs`](@ref), bound once the plan's layout and parameters are known)
and the values it last gave, with the parameters it read then. The values are
a function of those parameters alone, so they are evaluated again exactly when
one of them changes, and every document of the plan reads the same buffers.
The scalar parameters are compared bit for bit; an array parameter is compared
only when its values may have changed since they were last found current: in
another forward run, outside one, or when an increment feeds it (D261).
"""
mutable struct KeptValues
    names::Vector{String}
    index::Dict{String, Int}
    F::Any
    nstate::Int
    t::Float64
    # Indices in `p` of the scalar parameters the kept document reads.
    watch::Vector{Int}
    # The ranges of `p` of the array parameters it reads.
    arrays::Vector{UnitRange{Int}}
    # The stored array parameters it reads.
    stored::Vector{StoredArray}
    # The last few evaluations, most recent last. A run may alternate between
    # parameter vectors (a request's and the plan's own).
    cache::Vector{KeptEntry}
    generation::Int
    evaluations::Int
    lock::ReentrantLock
end
KeptValues(names) = KeptValues(
    String.(names), Dict(String(x) => i for (i, x) in enumerate(names)), nothing, 0, 0.0, Int[], UnitRange{Int}[],
    StoredArray[], KeptEntry[], 0, 0, ReentrantLock()
)
is_kept(kv::Union{Nothing, KeptValues}, name) = kv !== nothing && haskey(kv.index, name)
# A slot the data layer fills: neither an array parameter nor a kept
# observed.
reads_data(prog, kv::Union{Nothing, KeptValues}) =
    any(s -> s.kind !== :array_parameter && !is_kept(kv, s.name), EarthSciAST.forcing_slots(prog))
current_kept() = get(task_local_storage(), :esi_kept_values, nothing)

"""
    InvariantDoc

An algebraic operator's invariant document (spec/plan.md §6.13,
spec/operator-interface.md §8.8, D251): the observeds of its residual and
frozen residual documents that read none of its unknowns and no parameter
its solves' recovery scales, and the document's evaluator (a
[`FrozenDocs`](@ref), bound once the plan's layout and parameters are
known). A solve evaluates it once at its start ([`with_invariants`](@ref)),
and every evaluation of a reader sets the reader's states of their names to
the values (D269), as handed-on values are set (§6.14). In a group of a
subcycle the values are evaluated at the group's cells when every reader
has a cell program over the group's sets, and over the whole domain
otherwise (`readers`, the documents that read the invariants).
"""
mutable struct InvariantDoc
    op::String
    names::Vector{String}
    index::Dict{String, Int}
    F::Any
    forcing::Union{Nothing, ForcingRuntime}
    fs::EpochSetRef
    evaluations::Int
    readers::Vector{Any}
end
InvariantDoc(op, names) = InvariantDoc(String(op), String.(names), Dict(String(x) => i for (i, x) in enumerate(names)), nothing, nothing, EpochSetRef(), 0, Any[])

"""
One handed state a document reads (spec/plan.md §6.13, §6.14): its source
(the key of a span of handed-on values, or the invariant document of the
solve it is read in), the position of its value among the source's
observeds, and its slots in the document.
"""
struct HandedRead
    source::Union{Int, InvariantDoc}
    idx::Int
    slots::Vector{Int}
end
# The plan's invariant documents by operator, while the plan loads.
current_invariant_docs() = get(task_local_storage(), :esi_invariant_docs, nothing)
"""The invariant observeds of operator `op`, which its readers declare as states of their own (§6.13, D269)."""
invariant_names(op) = (d = current_invariant_docs(); d === nothing || !haskey(d, String(op)) ? String[] : d[String(op)].names)

"""Run `f` with the loaded plan's inputs available to the documents it binds."""
with_plan_inputs(f, kv, store, invs) =
    task_local_storage(() -> task_local_storage(() -> task_local_storage(f, :esi_invariant_docs, invs), :esi_array_store, store), :esi_kept_values, kv)

"""The kept values for parameters `p`, and their generation, evaluated again when a parameter they read changed."""
function kept_values!(kv::KeptValues, p)
    ra = current_run_arrays()
    return lock(kv.lock) do
        for i in length(kv.cache):-1:1
            e = kv.cache[i]
            _kept_current!(e, kv, p, ra) || continue
            if i != length(kv.cache)
                deleteat!(kv.cache, i)
                push!(kv.cache, e)
            end
            return (e.generation, e.values)
        end
        kv.F === nothing && throw(ConfigError("the kept document is evaluated before it is bound"))
        values = frozen_values(kv.F, zeros(kv.nstate), p, kv.t; at_cells = false)
        kv.generation += 1
        kv.evaluations += 1
        length(kv.cache) >= 4 && popfirst!(kv.cache)
        bits = UInt64[_bits(p[j]) for j in kv.watch]
        arrays = Float64[Float64(p[j]) for r in kv.arrays for j in r]
        versions = UInt64[a.version for a in kv.stored]
        push!(kv.cache, KeptEntry(bits, arrays, versions, ra === nothing ? UInt64(0) : ra.id, kv.generation, values))
        (kv.generation, values)
    end
end

# Whether the evaluation `e` is that of the parameters `p`: its scalars bit for
# bit, in place, and its arrays unless the forward run `ra` found them current
# and no increment feeds them (D261).
function _kept_current!(e::KeptEntry, kv::KeptValues, p, ra::Union{Nothing, RunArrays})
    @inbounds for (k, j) in enumerate(kv.watch)
        e.bits[k] == _bits(p[j]) || return false
    end
    for (k, a) in enumerate(kv.stored)
        e.versions[k] == a.version || return false
    end
    trusted = ra !== nothing && e.run == ra.id
    at = 0
    for r in kv.arrays
        vals = view(e.arrays, (at + 1):(at + length(r)))
        if trusted && run_fixed(ra, r)
            _PARAM_CHECKS[] && _check_run_values(vals, p, r, "the kept values")
        else
            same_bits(vals, p, r) || return false
        end
        at += length(r)
    end
    ra === nothing || (e.run = ra.id)
    return true
end

"""
A document's scheduled array parameters and kept observeds, with a reusable
forcing set: the last one built, with the base forcing set's epoch, the kept
values' generation and the forward run its slots from `p` were last found
current in (0: none, D261). `id` tells the document's inputs from every
other's under a parameter scope; `prog` is the document's program, which a
set is built for.
"""
struct ArrayInputs
    slots::Vector{Tuple{Int, UnitRange{Int}}}
    # (slot, array) of each slot read from the plan's array store.
    stored::Vector{Tuple{Int, StoredArray}}
    # (slot, kept observed's position) of each slot that reads a kept observed.
    kept_slots::Vector{Tuple{Int, Int}}
    kept::Union{Nothing, KeptValues}
    # The plan's array store, which documents built from this one's (lane
    # programs, during a run) read too.
    store::Union{Nothing, ArrayStore}
    cache::Base.RefValue{Union{Nothing, Tuple{UInt64, Int, UInt64, EarthSciAST.ForcingSet}}}
    lock::ReentrantLock
    id::UInt64
    prog::Any
end
ArrayInputs() = ArrayInputs(Tuple{Int, Int}[], nothing, nothing)
ArrayInputs(kept_slots::Vector{Tuple{Int, Int}}, kept::Union{Nothing, KeptValues}, prog, store = nothing) = ArrayInputs(
    Tuple{Int, UnitRange{Int}}[], Tuple{Int, StoredArray}[], kept_slots, kept, store, Ref{Union{Nothing, Tuple{UInt64, Int, UInt64, EarthSciAST.ForcingSet}}}(nothing),
    ReentrantLock(), _next_param_id(), prog
)

"""A scope's array parameters and kept observeds are fixed across its evaluations."""
mutable struct ScopedArrayInputs
    sets::Dict{UInt64, EarthSciAST.ForcingSet}
    kept::Union{Nothing, Vector{Vector{Float64}}}
    lock::ReentrantLock
end
ScopedArrayInputs() = ScopedArrayInputs(Dict{UInt64, EarthSciAST.ForcingSet}(), nothing, ReentrantLock())

function ArrayInputs(
        prog, pnames; kept::Union{Nothing, KeptValues} = current_kept(),
        store::Union{Nothing, ArrayStore} = current_store()
    )
    kept_slots = Tuple{Int, Int}[
        (i, kept.index[slot.name]) for (i, slot) in enumerate(EarthSciAST.forcing_slots(prog))
            if slot.kind !== :array_parameter && is_kept(kept, slot.name)
    ]
    inputs = ArrayInputs(kept_slots, isempty(kept_slots) ? nothing : kept, prog, store)
    for (i, slot) in enumerate(EarthSciAST.forcing_slots(prog))
        slot.kind === :array_parameter || continue
        a = store === nothing ? nothing : get(store, slot.name, nothing)
        if a !== nothing
            push!(inputs.stored, (i, a))
            continue
        end
        r = increment_range(pnames, slot.name, prod(slot.shape))
        r === nothing && continue
        push!(inputs.slots, (i, r))
    end
    return inputs
end

"""
    with_array_inputs(inputs, fs, p) -> ForcingSet

The forcing set `fs` with the array parameters' slots of `inputs` from `p`
and its kept observeds at `p` (D218, D250). A call at the vector of the live
parameter scope takes the set built first under the scope for these inputs and
`fs` (D261); other calls take the set built last when the base set, the kept
values and the array parameters are the same, the array parameters compared
bit for bit unless the forward run already found them current.
"""
with_array_inputs(inputs::ArrayInputs, fs, p) = _with_array_inputs(inputs, fs, p)

function _with_array_inputs(inputs::ArrayInputs, fs, p)
    isempty(inputs.slots) && isempty(inputs.stored) && isempty(inputs.kept_slots) && return fs
    scope = get(task_local_storage(), :esi_scoped_array_inputs, nothing)
    if scope !== nothing
        return lock(scope.lock) do
            cached = get(scope.sets, fs.epoch, nothing)
            cached === nothing || return cached
            # Kept observeds read no parameter a node changes. Resolve
            # them once across all units, even as forcing epochs change.
            if inputs.kept !== nothing && scope.kept === nothing
                _, scope.kept = kept_values!(inputs.kept, p)
            end
            return scope.sets[fs.epoch] = fill_array_inputs(inputs, fs, p, scope.kept)
        end
    end
    sc = scope_of(p)
    sc === nothing && return _array_inputs_set(inputs, fs, p)
    key = (inputs.id, fs.epoch)
    hit = Base.@lock sc.lock get(sc.sets, key, nothing)
    hit === nothing || return hit
    set = _array_inputs_set(inputs, fs, p)
    Base.@lock sc.lock sc.sets[key] = set
    return set
end

function _array_inputs_set(inputs::ArrayInputs, fs, p)
    gen, vals = isempty(inputs.kept_slots) ? (0, nothing) : kept_values!(inputs.kept, p)
    ra = isempty(inputs.slots) ? nothing : current_run_arrays()
    return lock(inputs.lock) do
        cached = inputs.cache[]
        filled = if cached !== nothing && cached[1] == fs.epoch && _arrays_current(cached, inputs, p, ra)
            if cached[2] == gen
                if ra !== nothing && cached[3] != ra.id
                    inputs.cache[] = (cached[1], cached[2], ra.id, cached[4])
                end
                return cached[4]
            end
            # Only the kept values changed: the cached set's array buffers
            # serve (a set's buffers are never written).
            fill_array_inputs(inputs, cached[4], p, vals; arrays = false)
        else
            fill_array_inputs(inputs, fs, p, vals)
        end
        inputs.cache[] = (fs.epoch, gen, ra === nothing ? UInt64(0) : ra.id, filled)
        return filled
    end
end

# Whether the array parameters of the cached set are those of `p`: bit for
# bit, unless the forward run `ra` found them current and no increment feeds
# them (D261).
function _arrays_current(cached, inputs::ArrayInputs, p, ra::Union{Nothing, RunArrays})
    trusted = ra !== nothing && cached[3] == ra.id
    set = cached[4]
    # A stored array's values are replaced, never written, when they change.
    for (i, a) in inputs.stored
        set.bufs[i] === a.values || return false
    end
    for (i, r) in inputs.slots
        if trusted && run_fixed(ra, r)
            _PARAM_CHECKS[] && _check_run_values(set.bufs[i], p, r, "a document's forcing set")
        else
            same_bits(set.bufs[i], p, r) || return false
        end
    end
    return true
end

# `fs` with the array parameters' slots (unless `arrays` is false) and the
# kept observeds' slots replaced: one set built for the document's program,
# sharing `fs`'s other buffers.
function fill_array_inputs(inputs, fs, p, kept = nothing; arrays = true, parameter_slots = inputs.slots)
    n_arrays = arrays ? length(parameter_slots) + length(inputs.stored) : 0
    n_replacements = n_arrays + length(inputs.kept_slots)
    n_replacements == 0 && return fs
    # Replacement keeps the base set's slots. Use the program's slots when
    # building from a different layout.
    if n_replacements == 1 && fs.slots === EarthSciAST.forcing_slots(inputs.prog)
        if n_arrays == 1
            if !isempty(parameter_slots)
                i, r = only(parameter_slots)
                return EarthSciAST.replace_forcing(fs, i, p[r])
            end
            i, a = only(inputs.stored)
            return EarthSciAST.replace_forcing(fs, i, a.values)
        end
        i, k = only(inputs.kept_slots)
        return EarthSciAST.replace_forcing(fs, i, kept[k])
    end
    bufs = Vector{Any}(fs.bufs)
    if arrays
        for (i, r) in parameter_slots
            bufs[i] = p[r]
        end
        for (i, a) in inputs.stored
            bufs[i] = a.values
        end
    end
    for (i, k) in inputs.kept_slots
        bufs[i] = kept[k]
    end
    return EarthSciAST.forcing_set(inputs.prog, bufs)
end

# The state slots of one block at cell coordinates zero, and the stride
# along each cell set. Add the cell's stride-weighted indices to the slots.
struct CellReadBlock
    base::Int
    slots::Vector{Int}
    strides::Vector{Int}
end

# A document's state blocks at a cell: `all`, those its output holds, and
# `read`, those whose values its program reads.
struct CellBlocks
    all::Vector{CellReadBlock}
    read::Vector{CellReadBlock}
end

"""
    DocSlots

The slot of every state element of a document's program in its `u`, from its
state layout: each block's cells column-major from the block's offset. A
dictionary from element names (`x[i,j,…]`, a scalar's bare name, as
[`element_name`](@ref) writes them) to slots, held as one entry per block
(`blocks[x] = (first slot, extents)`) rather than one per element: a
whole-domain document has millions of elements, and every document of a plan
kept such a dictionary.
"""
struct DocSlots <: AbstractDict{String, Int}
    blocks::Dict{String, Tuple{Int, Vector{Int}}}
    order::Vector{String}            # the blocks in slot order
    n::Int
end

"""
    PlanDocument

One derived document built as spec/operator-interface.md §8.1 says:
`rhs_program(esm_problem(flatten(load_path(path)), tspan))` with the native
compiler, the problem built as its program (`program_build`). `perm`
maps each canonical DOF to its slot in the program's `u`, `pidx` each of the
program's parameters to its index in the model's parameter vector (§8.2),
and `nslots` is the length of the program's `u`. `slots` maps each state
element name to its slot, from the program's state layout, which the build
checks the problem's `var_map` and `u0` agree with. Workspaces
([`DocWorkspace`](@ref), everything a call writes) are kept in a pool, one per
concurrent caller, so one document serves every thread, and every plan that
shares it through a cache.
Keep the document behind a reference so products and operator closures
do not copy all its fields when boxed. The field bindings stay constant.
"""
mutable struct PlanDocument
    const path::String
    # EarthSciAST's program, untyped: its type names the model's generated
    # function, and as a type parameter it made every function the
    # document reaches compile again for each model. `rhs!` and the other
    # calls into the program dispatch at run time, once per evaluation.
    const prog::Any
    const nslots::Int
    const perm::Vector{Int}
    const pidx::Vector{Int}
    const array_inputs::ArrayInputs
    const slots::DocSlots
    const u0::Vector{Float64}
    const threads::Int
    const pool::Vector{DocWorkspace}
    const serial_pool::Vector{DocWorkspace}
    const lock::ReentrantLock
    # A held operator's document (spec/plan.md §5.4.1, D165): per held
    # observed, the slots of its state, and the held inputs whose values
    # [`evaluate`](@ref) writes there, and whether group samples exclude this
    # document (D288). `nothing` for a document without a binding.
    const held::Any
    # A reader of handed-on values (spec/plan.md §6.14, D262): per handed
    # state, its span, the position of its value among the span's
    # observeds and its slots, which [`evaluate`](@ref) fills; `nothing`
    # otherwise.
    const handed::Union{Nothing, Vector{HandedRead}}
    # The problem's own right-hand side `f!(du, u, p, t)` (EarthSciAST's
    # native compiled function, generic over the element type), its
    # parameter names in its `p` order, and each one's index in the model's
    # parameters (`fpidx`, bound with `perm`): the evaluation of dual numbers
    # for forward sensitivities (spec/adjoint.md §2.3, D36), which the
    # program does not take.
    const f!::Any
    const prob::Any
    # Source of this build, kept only where a later call rebuilds from it: a
    # dual evaluator with live buffers for data, or the IC-free rebuild that
    # classifies a served run's baked parameters (D229).
    const flat::Union{Nothing, EarthSciAST.FlattenedSystem}
    # With projection pushdown on, the document before flattening, which a
    # rebuild takes instead of `flat` (the pass rewrites it before it is
    # flattened); `nothing` otherwise (D249).
    const source::Union{Nothing, EarthSciAST.EsmFile, SelectedSource}
    # A flattened frozen-observeds selection whose source already ran the
    # document pass in the runtime (an EarthSciAST without `select_flat`).
    # Later rebuilds lower from the same selection.
    const projection_prepared::Bool
    # The builds the load made for this document (its program, and the
    # Problem of its initial state when that is built apart), noted again in
    # the builds of another plan a cache hands the document to (D249).
    const load_builds::Vector{Pair{String, Any}}
    # In a build with runtime array parameters, the Float64 default of each
    # parameter its kernel bakes in (`:structural` or `:const_folded`, D229).
    const baked::Dict{String, Float64}
    const fpnames::Vector{Symbol}
    const fpidx::Vector{Int}
    # The problem built again with a live buffer per forcing slot
    # (`param_arrays`), on the first dual evaluation with forcing; one build
    # per set of gridded fields that carry tangents, as states (D279).
    const dataprob::Base.RefValue{Any}
    # The plan's builds: the run's pass switches, which that later build
    # takes too, and the tally it adds to (D249).
    const builds::PassBuilds
    # Shared by solves restricted to groups. The inverse depends on the
    # model-to-layout binding, and the block geometry on the cell sets.
    const cell_bindings::Vector{Tuple{Union{Nothing, Vector{Int}}, Vector{Int}}}
    const cell_blocks::Dict{Vector{String}, Union{Nothing, CellBlocks}}

    # The fields in order. The default constructor would be compiled for the
    # program's and the Problem's types, again for each document.
    function PlanDocument(
            path, @nospecialize(prog), nslots, perm, pidx, array_inputs, slots, u0, threads, pool,
            serial_pool, lock, held, handed, @nospecialize(f!), @nospecialize(prob), flat, source,
            projection_prepared, load_builds, baked, fpnames, fpidx, dataprob, builds, cell_bindings,
            cell_blocks
        )
        return new(
            path, prog, nslots, perm, pidx, array_inputs, slots, u0, threads, pool, serial_pool, lock,
            held, handed, f!, prob, flat, source, projection_prepared, load_builds, baked, fpnames,
            fpidx, dataprob, builds, cell_bindings, cell_blocks
        )
    end
end

"""`d` with another `path` (the plan directory's own, for a document a cache built for another plan), `perm`, `pidx`, `array_inputs`, `held`, `handed`, `fpidx` or `builds` (that plan's)."""
_with(d::PlanDocument; path = d.path, perm = d.perm, pidx = d.pidx, array_inputs = d.array_inputs, held = d.held, handed = d.handed, fpidx = d.fpidx, builds = d.builds) =
    PlanDocument(
    String(path), d.prog, d.nslots, perm, pidx, array_inputs, d.slots, d.u0, d.threads, d.pool, d.serial_pool, d.lock, held, handed,
    d.f!, d.prob, d.flat, d.source, d.projection_prepared, d.load_builds, d.baked, d.fpnames, fpidx, d.dataprob, builds,
    perm === d.perm ? d.cell_bindings : empty(d.cell_bindings), d.cell_blocks
)

struct SplitSamples
    lagged::Vector{Int}
    carried::Vector{Int}
    averaged::Vector{Int}
    started::Vector{Int}
    prior::Any                       # the lagged-values document (FrozenDocs), or nothing
end

"""
    HeldInputs

A planned operator's held inputs (spec/plan.md §5.4.1, §6.9, D165): its held
    observeds, the evaluator of its held-values document, the run's data when
    that document reads any, and its initial values. Step values belong to a
    single leaf invocation ([`with_held_inputs`](@ref)).
"""
mutable struct HeldInputs
    names::Vector{String}
    values::Any                      # the held-values document's `FrozenDocs`
    forcing::Any                     # the run's `ForcingRuntime`, or `nothing`
    fs::Any                          # its `EpochSetRef`
    initial::Union{Nothing, Vector{Vector{Float64}}}
    split::Union{Nothing, SplitSamples}
    readers::Vector{Tuple{PlanDocument, Vector{Vector{Int}}}}
end
HeldInputs(names, values, forcing, fs, initial, split) =
    HeldInputs(names, values, forcing, fs, initial, split, Tuple{PlanDocument, Vector{Vector{Int}}}[])

"""Run a leaf invocation with its own held inputs, restoring any enclosing scope."""
with_held_inputs(f) = task_local_storage(f, :esi_held_inputs, IdDict{HeldInputs, Vector{Vector{Float64}}}())

function current_held(h::HeldInputs)
    values = get(task_local_storage(), :esi_held_inputs, nothing)
    return values === nothing ? h.initial : get(values, h, nothing)
end

"""
`d` with the held states of `h` (§5.4.1): each held observed's slots in `d`.
`d` counts as a reader of `h` unless no leaf's method evaluates it
(`evaluated = false`, spec/methods.md §18.5, D288).
"""
function with_held(d::PlanDocument, h::HeldInputs, opname; names = h.names, evaluated = true)
    blocks = Dict{String, Vector{Int}}(String(b.name) => collect(Int, b.shape) for b in EarthSciAST.state_layout(d.prog))
    slots = map(h.names) do o
        o in names || return Int[]
        haskey(blocks, o) || throw(ConfigError("operator '$opname': $(basename(d.path)) has no held state $o"))
        r = block_slots(d.slots, o)
        (r === nothing || length(r) != prod(blocks[o]; init = 1)) &&
            throw(ConfigError("operator '$opname': $(basename(d.path)) lays out its held state $o other than its program"))
        collect(r)
    end
    reads = any(!isempty, slots)
    reads && evaluated && push!(h.readers, (d, slots))
    return _with(d; held = (slots, h, reads && !evaluated))
end

"""The [`DocSlots`](@ref) of program `prog`."""
function program_slots(@nospecialize(prog))
    blocks = Dict{String, Tuple{Int, Vector{Int}}}()
    order = String[]
    n = 0
    for b in EarthSciAST.state_layout(prog)
        name = String(b.name)
        haskey(blocks, name) && throw(ArgumentError("the program's state layout has two blocks named $name"))
        ext = collect(Int, b.shape)
        blocks[name] = (Int(b.offset), ext)
        push!(order, name)
        n += prod(ext; init = 1)
    end
    sort!(order; by = x -> first(blocks[x]))
    return DocSlots(blocks, order, n)
end

"""
Whether the problem's `var_map`, when it is EarthSciAST's `StateLayout`, puts
every element where `slots` does, compared block by block (a block of cells
`1:n` per index, column-major, at the same first slot). `false` when it cannot
tell that way, and the caller compares element by element.
"""
function same_layout(slots::DocSlots, vm)
    vm isa EarthSciAST.StateLayout || return false
    length(vm) == length(slots) || return false
    for (n, k) in vm.scalars
        get(slots.blocks, n, nothing) == (k, Int[]) || return false
    end
    for b in vm.blocks
        sb = get(slots.blocks, b.name, nothing)
        (sb !== nothing && sb[1] == b.base && matches_state_block(b, sb[2])) || return false
    end
    return length(vm.scalars) + length(vm.blocks) == length(slots.blocks)
end

function matches_state_block(b, ext)
    length(b.lo) == length(ext) || return false
    stride = 1
    for d in eachindex(ext)
        (b.lo[d] == 1 && b.hi[d] == ext[d] && b.strides[d] == stride) || return false
        stride *= ext[d]
    end
    return true
end

"""The slots of block `x` of `s`, column-major, or `nothing` without one."""
function block_slots(s::DocSlots, x::AbstractString)
    b = get(s.blocks, x, nothing)
    b === nothing && return nothing
    return b[1]:(b[1] + prod(b[2]; init = 1) - 1)
end

"""The slot of element `e` (`x[i,j,…]` or a scalar `x`) of `s`, or 0."""
function element_slot(s::DocSlots, e::AbstractString)
    b = get(s.blocks, e, nothing)
    b !== nothing && return isempty(b[2]) ? b[1] : 0
    endswith(e, ']') || return 0
    i = findlast('[', e)
    i === nothing && return 0
    b = get(s.blocks, SubString(e, 1, prevind(e, i)), nothing)
    b === nothing && return 0
    off, ext = b
    parts = split(SubString(e, nextind(e, i), prevind(e, lastindex(e))), ',')
    length(parts) == length(ext) || return 0
    k, stride = 0, 1
    for (d, t) in enumerate(parts)
        c = tryparse(Int, t)
        (c === nothing || !(1 <= c <= ext[d])) && return 0
        k += (c - 1) * stride
        stride *= ext[d]
    end
    return off + k
end

Base.length(s::DocSlots) = s.n
Base.haskey(s::DocSlots, e::AbstractString) = element_slot(s, e) != 0
Base.get(s::DocSlots, e::AbstractString, default) = (k = element_slot(s, e); k == 0 ? default : k)
Base.get(f::Base.Callable, s::DocSlots, e::AbstractString) = (k = element_slot(s, e); k == 0 ? f() : k)
Base.getindex(s::DocSlots, e::AbstractString) = (k = element_slot(s, e); k == 0 ? throw(KeyError(e)) : k)
function Base.iterate(s::DocSlots, st = (1, 1))
    bi, k = st
    while bi <= length(s.order)
        off, ext = s.blocks[s.order[bi]]
        n = prod(ext; init = 1)
        if k <= n
            cell = Vector{Int}(undef, length(ext))
            r = k - 1
            for d in eachindex(ext)
                cell[d] = r % ext[d] + 1
                r ÷= ext[d]
            end
            return element_name(s.order[bi], cell) => off + k - 1, (bi, k + 1)
        end
        bi, k = bi + 1, 1
    end
    return nothing
end

"""A plan document's name in the plan's pass builds: its path relative to the plan directory (`derived/<op>.rhs.esm`)."""
plan_relpath(path) = basename(dirname(path)) == "derived" ? "derived/" * basename(path) : basename(path)

function with_plan_document_error(f, path, opname)
    try
        return f()
    catch e
        e isa InterruptException && rethrow()
        throw(ConfigError("operator '$opname': building $(basename(path)) failed: " * sprint(showerror, e)))
    end
end

"""Keep the frozen outputs and the observed definitions they and the initial conditions read."""
function frozen_observeds_flat(flat)
    terms = [EarthSciAST.TermOrigin(; component = FROZEN_COMPONENT)]
    flat, _, _ = EarthSciAST._select_flat(flat, :all, terms)
    return live_definitions_flat(flat)
end

"""Whether a node of `expr` has its `id` in `ids`."""
has_node_id(expr, ids) = (expr isa OpExpr && expr.id !== nothing && expr.id in ids) ||
    any(x -> has_node_id(x, ids), EarthSciAST.child_exprs(expr))

"""`flat` without the definitions that none of its other equations and initial conditions reads, directly or through definitions."""
function live_definitions_flat(flat)
    # EarthSciAST 0.20's selection treats indexed definitions as roots. Follow
    # those definitions only when a retained equation actually reads them.
    equations = EarthSciAST._tpl_augmented_equations(flat.equations, flat.template_registry)
    ics = vcat(flat.initialization_equations, [Equation(VarExpr(n), rhs) for (n, rhs) in flat.field_ics])
    roots = Set{String}()
    for eq in EarthSciAST._tpl_augmented_equations(ics, flat.template_registry)
        union!(roots, EarthSciAST.free_variables(eq.lhs), EarthSciAST.free_variables(eq.rhs))
    end
    defs = Dict{String, Vector{ASTExpr}}()
    # Arrayed definitions can be filed as states in the flattened system.
    names = [defined_name(eq.lhs) for eq in flat.equations]
    # The definition that produces a derived index set sizes every array on it,
    # though no expression reads it by name.
    producers = Set{String}(x.from_faq for x in values(flat.index_sets) if x.from_faq !== nothing)
    for (eq, n) in zip(equations, names)
        n === nothing || isempty(producers) || !has_node_id(eq.rhs, producers) || push!(roots, n)
        if n === nothing
            union!(roots, EarthSciAST.free_variables(eq.lhs), EarthSciAST.free_variables(eq.rhs))
        else
            push!(get!(Vector{ASTExpr}, defs, n), eq.lhs, eq.rhs)
        end
    end
    live = Set{String}()
    todo = collect(roots)
    while !isempty(todo)
        name = pop!(todo)
        name in live && continue
        push!(live, name)
        for expr in get(defs, name, ())
            append!(todo, EarthSciAST.free_variables(expr))
        end
    end
    keep = [n === nothing || n in live for n in names]
    kept_var(k) = !haskey(defs, k) || k in live
    return EarthSciAST.FlattenedSystem(
        flat; equations = flat.equations[keep], equation_contributions = flat.equation_contributions[keep],
        observed_variables = filter(p -> kept_var(first(p)), flat.observed_variables),
        state_variables = filter(p -> kept_var(first(p)), flat.state_variables),
        lifted_shapes = filter(p -> kept_var(first(p)), flat.lifted_shapes)
    )
end

"""
    ArraySlotNames(names, patterns)

The array parameters a plan's documents read from run-time slots when the
host names them (D265): the names the host gave, with those the runtime binds
itself (the increments' parameters and the gradient fields), and the glob
patterns of the gradient fields (`fields:` in `adjoint.wrt`). Every other
array parameter is baked into the documents, as with no slots at all.
"""
struct ArraySlotNames
    names::Set{String}
    patterns::Vector{Regex}
end

# EarthSciAST #1103 adds the names form without changing the Boolean forms.
const NAMED_ARRAY_SLOTS = Set{String} <: fieldtype(EarthSciAST.BuildOptions, :runtime_array_parameters)

# Whether the flattened document's parameter `v` can be a run-time slot: a
# shaped parameter with a value and no `update` (EarthSciAST's
# `runtime_array_parameters`).
_slot_candidate(v) = v.shape !== nothing && !isempty(v.shape) && v.update === nothing && v.default !== nothing

"""
    runtime_arrays_for(arrays, flat, source) -> Bool or Set{String}

EarthSciAST's `runtime_array_parameters` for the flattened document `flat`:
`arrays` itself when it is a `Bool`; for [`ArraySlotNames`](@ref), the named
parameters `flat` declares as slots can be, which is what EarthSciAST accepts.
"""
runtime_arrays_for(arrays::Bool, flat, source) = arrays
function runtime_arrays_for(a::ArraySlotNames, flat, source)
    if source isa SelectedSource
        # The frozen-observeds selection preserves parameter declarations.
        flat = source.select(EarthSciAST.flatten(source.doc))
    end
    return Set{String}(
        n for (n, v) in flat.parameters if _slot_candidate(v) && (n in a.names || any(p -> occursin(p, n), a.patterns))
    )
end

# The build cache's key part for `arrays` (§8.1): the names select the build.
_arrays_key(arrays::Bool) = arrays ? ":runtime_arrays" : ""
_arrays_key(a::ArraySlotNames) =
    ":runtime_arrays=" * join(sort!(collect(a.names)), ",") * ";" * join(sort!([p.pattern for p in a.patterns]), ",")

"""
Load and build the derived document at `path` (§8.1). The document is loaded
and flattened once, and the problem is built as its program (EarthSciAST's
`program_build`), so `rhs_program` returns the program that build made rather
than loading and lowering the document again. `builds` gives the run's pass
switches and the tally the build adds to (D249). A build failure is a
[`ConfigError`](@ref) naming the operator and the document.
"""
function build_plan_document(
        path::AbstractString, opname::AbstractString, tspan; builds::PassBuilds, json = nothing, parsed = nothing,
        arrays = false, threads::Int = 1, projection_fired::Union{Nothing, Bool} = nothing, initial_fill = NaN
    )
    # `json` holds verified source or a document rewritten for switching
    # surfaces (spec/methods.md §16.2); `parsed` holds the source and its
    # flattened form, which a SelectedSource gets from the build callback.
    if parsed === nothing
        parsed = with_plan_document_error(path, opname) do
            loaded = json === nothing ? EarthSciAST.load_path(path) :
                EarthSciAST.load_string(json; base_path = dirname(abspath(path)))
            loaded, EarthSciAST.flatten(loaded)
        end
    end
    file, flat = parsed
    source = get(builds.switches, "projection_pushdown", false) ? file : nothing
    # The plan stores documents behind the PlanDocument interface. Compile the
    # native program build when it runs, so inferring the plan does not infer
    # every EarthSciAST build path the plan could take.
    return Base.inferencebarrier(build_flat_document)(
        path, opname, tspan, flat, source, arrays, threads, builds, projection_fired, initial_fill
    )::PlanDocument
end

# Abort the program build after selection when the initial state needs its
# own Problem. At this point EarthSciAST has not lowered either evaluator.
struct SelectedICBuild <: Exception end

"""[`build_plan_document`](@ref) of the document at `path`, loaded and flattened as `flat`."""
function build_flat_document(
        path::AbstractString, opname::AbstractString, tspan, flat, source, arrays, threads::Int, builds::PassBuilds,
        projection_fired, initial_fill
    )
    # A document whose `ic` equations read one of its data-fed parameters
    # (spec/plan.md §6.3) is built twice: EarthSciAST's `rhs_program` cannot
    # yet rebuild such an `ic` equation, so the program is built without the
    # `ic` equations and the initial state from the document as written. An
    # unknown the document gives no starting value starts from NaN: a run
    # supplies it (D218, D229).
    input = source === nothing ? flat : source
    rel = plan_relpath(path)
    projection_prepared = projection_fired !== nothing
    # Labels a program without a method or a `Pair` of the program's type.
    program_record(label, @nospecialize(prog)) =
        Pair{String, Any}(label, projection_prepared ? ProjectedProgram(prog, projection_fired) : prog)
    prob, prog, u0, load_builds = with_plan_document_error(path, opname) do
        array_slots = runtime_arrays_for(arrays, flat, source)
        build_program(src; u0 = nothing) = build_problem(
            builds, src, tspan; fill = initial_fill, compiler = :native, u0, program_build = true,
            runtime_array_parameters = array_slots, note = false, projection_prepared
        )
        selected_prob = nothing
        if source isa SelectedSource
            function select_for_program(system)
                flat = source.select(system)
                ic_reads(flat, Set(fed_parameters(flat))) && throw(SelectedICBuild())
                return flat
            end
            try
                selected_prob = build_program(SelectedSource(source.doc, select_for_program))
            catch e
                e isa SelectedICBuild || rethrow()
            end
        end
        separate_ic = source isa SelectedSource ? selected_prob === nothing : ic_reads(flat, Set(fed_parameters(flat)))
        if separate_ic
            full = build_problem(builds, input, tspan; fill = initial_fill, compiler = :native, note = false, projection_prepared)
            src, ic_u0 = without_ic(flat, full; source)
            pp = build_program(src; u0 = ic_u0)
            Dict(String(k) => Int(v) for (k, v) in pp.var_map) == Dict(String(k) => Int(v) for (k, v) in full.var_map) ||
                error("its two builds lay out the states differently")
            prog = EarthSciAST.rhs_program(pp)
            pp, prog, full.u0, Pair{String, Any}[rel * " (initial state)" => problem_records(full), program_record(rel, prog)]
        else
            prob = selected_prob === nothing ? build_program(input) : selected_prob
            prog = EarthSciAST.rhs_program(prob)
            prob, prog, prob.u0, Pair{String, Any}[program_record(rel, prog)]
        end
    end
    for (label, x) in load_builds
        note_build!(builds, label, x)
    end
    nslots = EarthSciAST.n_states(prog)
    nslots == length(prob.u0) ||
        throw(ConfigError("operator '$opname': $(basename(path)) builds a program of $nslots states and a problem of $(length(prob.u0))"))
    # The program's `u` is laid out as its state layout says; the problem's
    # `var_map` indexes `u0`. Both must name the same slot for every element,
    # or the initial state and every evaluation would put states in the wrong
    # slots.
    slots = program_slots(prog)
    length(slots) == nslots ||
        throw(ConfigError("operator '$opname': $(basename(path)): the program's state layout covers $(length(slots)) of its $nslots states"))
    same_layout(slots, prob.var_map) || for (k, v) in prob.var_map
        n = String(k)
        get(slots, n, 0) == Int(v) || throw(
            ConfigError(
                "operator '$opname': $(basename(path)): the problem puts state element $n at $v, " *
                    "the program's state layout at $(get(slots, n, "no slot"))"
            )
        )
    end
    length(prob.var_map) == nslots ||
        throw(ConfigError("operator '$opname': $(basename(path)): the problem names $(length(prob.var_map)) of the program's $nslots states"))
    w = DocWorkspace(prog, nslots, length(EarthSciAST.parameters(prog)), threads)
    fpnames = prob.p isa NamedTuple ? collect(Symbol, keys(prob.p)) : Symbol[]
    # A dual evaluation with forcing buffers rebuilds the problem from `flat`
    # ([`evaluate_generic`](@ref)). With runtime array parameters, the
    # document records the defaults its kernel bakes in, and keeps `flat`
    # only if an `ic` equation reads one of those parameters: such a
    # document is classified again from a build without its `ic` equations
    # (`resolve_baked_defaults!`, D229). No other document keeps it.
    keep = !isempty(EarthSciAST.forcing_slots(prog))
    baked = Dict{String, Float64}()
    if arrays !== false
        structural = Set{String}()
        for (k, c) in EarthSciAST.parameter_classes(prob)
            c in (:structural, :const_folded) || continue
            name = String(k)
            push!(structural, name)
            v = get(flat.parameters, name, nothing)
            v !== nothing && v.default isa Float64 && (baked[name] = v.default)
        end
        keep = keep || ic_reads(flat, structural)
    end
    return PlanDocument(
        String(path), prog, nslots, Int[], Int[], ArrayInputs(), slots, Float64.(u0), threads, DocWorkspace[w], DocWorkspace[], ReentrantLock(), nothing, nothing,
        prob.f!, prob, keep ? flat : nothing, source, projection_prepared, load_builds, baked, fpnames, Int[], Ref{Any}(nothing), builds,
        Tuple{Union{Nothing, Vector{Int}}, Vector{Int}}[], Dict{Vector{String}, Union{Nothing, CellBlocks}}()
    )
end

function matching_block_start(slots::DocSlots, x, ext)
    b = get(slots.blocks, x, nothing)
    return b !== nothing && b[2] == ext ? b[1] : nothing
end

function matching_block_start(slots::EarthSciAST.StateLayout, x, ext)
    isempty(ext) && return get(slots.scalars, x, nothing)
    i = get(slots.block_of, x, 0)
    i == 0 && return nothing
    b = slots.blocks[i]
    return matches_state_block(b, ext) ? b.base : nothing
end

"""Map the canonical DOFs to slots. Use `element` for mismatched blocks, or return `nothing` if it is absent."""
function slot_permutation(element, slots, L::DofLayout)
    if element === nothing
        # Check before allocating a full permutation when the caller will
        # fall back to an elementwise gather for the entire layout.
        for (x, ext) in L.extents
            if prod(ext; init = 1) != 0 && matching_block_start(slots, x, ext) === nothing
                return nothing
            end
        end
    end
    # Whole variables at a time: a variable the document lays out with the
    # layout's extents takes its block's slots in order (both column-major).
    perm = Vector{Int}(undef, length(L.names))
    for (x, o) in L.offset
        ext = L.extents[x]
        n = prod(ext; init = 1)
        start = matching_block_start(slots, x, ext)
        if start !== nothing
            copyto!(perm, o + 1, start:(start + n - 1), 1, n)
        else
            for k in 1:n
                perm[o + k] = element(L.names[o + k])
            end
        end
    end
    return perm
end

"""`d` with its canonical permutation and parameter map for the layout `L` and parameter names `pnames`."""
function bind_document(d::PlanDocument, L::DofLayout, pnames::Vector{String}, opname)
    perm = slot_permutation(d.slots, L) do e
        get(d.slots, e) do
            throw(ConfigError("operator '$opname': $(basename(d.path)) does not declare state element $e"))
        end
    end
    pindex = Dict(n => i for (i, n) in enumerate(pnames))
    pidx = Int[
        haskey(pindex, s.name) ? pindex[s.name] :
            throw(ConfigError("operator '$opname': $(basename(d.path)) has parameter $(s.name), which the model does not declare"))
            for s in EarthSciAST.parameters(d.prog)
    ]
    fpidx = Int[
        haskey(pindex, String(s)) ? pindex[String(s)] :
            throw(ConfigError("operator '$opname': $(basename(d.path))'s problem has parameter $s, which the model does not declare"))
            for s in d.fpnames
    ]
    r = _with(d; perm, pidx, fpidx, array_inputs = ArrayInputs(d.prog, pnames))
    # §6.13 (D269): a reader of its operator's invariant observeds declares
    # them as states, which every evaluation sets.
    invs = current_invariant_docs()
    invariant = invs === nothing ? nothing : get(invs, String(opname), nothing)
    return invariant === nothing ? r : with_invariant_states(r, invariant)
end

function _acquire(d::PlanDocument, pool = d.pool)::DocWorkspace
    w = lock(d.lock) do
        isempty(pool) ? nothing : pop!(pool)
    end
    w === nothing || return w
    return DocWorkspace(d.prog, d.nslots, length(d.pidx), pool === d.pool ? d.threads : 1)
end
_release(d::PlanDocument, w::DocWorkspace, pool = d.pool) = lock(() -> push!(pool, w), d.lock)

"""Whether a call at state `u`, parameters `p` and time `t` carries dual numbers in any of them."""
takes_duals(u, p, t) = !(eltype(u) <: Float64 && eltype(p) <: Float64) || t isa ForwardDiff.Dual

function _check_f64(u, p)
    (eltype(u) <: Float64 && eltype(p) <: Float64) || throw(
        UnsupportedError(
            "operators built from a plan evaluate Float64 states and parameters only " *
                "(EarthSciAST's program takes no dual numbers; spec/operator-interface.md §8.3)"
        )
    )
    return nothing
end

"""
    evaluate(f, d, u, p, t)

Evaluate document `d` at the canonical state `u`, the held inputs and any
switching shifts. With Float64 states and parameters, `model_to_layout`
can map the model state `u` to the document's canonical layout. Other
state slots are zero. Use the model parameters `p` and the forcing set
`fs` (the program's default set when `nothing`), then call `f(du)` on
the program's output in its own slot order and return what `f` returns.
"""
function evaluate(f, d::PlanDocument, u, p, t, fs = nothing, shifts = (); at_cells = true, cell_program = nothing, model_to_layout = nothing, remap = nothing)
    if takes_duals(u, p, t)
        # Dual numbers (forward sensitivities, M4): the problem's own `f!`.
        d.held === nothing || throw(
            UnsupportedError("$(basename(d.path)): dual numbers through held inputs are not implemented")
        )
        d.handed === nothing || throw(
            UnsupportedError("$(basename(d.path)): dual numbers through handed-on or solve-invariant values are not implemented (spec/plan.md §6.13, §6.14)")
        )
        # A gridded field (spec/adjoint.md §6.3) enters as `p`'s own
        # elements, dual numbers that carry its direction (D279). Only
        # arrays still read through live buffers need their slots filled.
        fields = Tuple{String, AbstractVector}[]
        if !isempty(d.array_inputs.slots) || !isempty(d.array_inputs.stored)
            fs === nothing && (fs = EarthSciAST.default_forcing_set(d.prog))
            parameter_slots = d.array_inputs.slots
            if !(eltype(p) <: Float64)
                for (i, r) in parameter_slots
                    push!(fields, (fs.slots[i].name, view(p, r)))
                end
                parameter_slots = ()
            end
            fs = fill_array_inputs(d.array_inputs, fs, p; parameter_slots)
        end
        # Directions in forcing records (spec/adjoint.md §7.1, D286): the
        # data-fed buffers they move enter as a gridded field's do.
        fs === nothing || forcing_tangent_fields!(fields, fs, t, promote_type(eltype(u), eltype(p), typeof(t)))
        remap === nothing && return evaluate_generic(f, d, u, p, t, fs, shifts; fields)
        return evaluate_generic(du -> f(du[remap]), d, u, p, t, fs, shifts; fields)
    end
    _check_f64(u, p)
    # A group of a subcycle (D196) evaluates a document only at its
    # cells (spec/methods.md §18.5), when the document has a cell program.
    gc = cell_program === nothing && at_cells ? group_cell_program(d) : cell_program
    whole = gc === nothing ? group_refusal(d) : nothing
    # Concurrent executors already share the worker budget. Use a serial
    # workspace if one needs a whole-domain evaluation.
    pool = gc === nothing && d.threads > 1 && get(task_local_storage(), :esi_executor_task, false) === true ?
        d.serial_pool : d.pool
    profiled = _profile_document_start()
    # A lane of a batch of groups fills the batch's buffers at its cell.
    shared = shared_call(d, gc)
    w = shared === nothing ? _acquire(d, pool) : shared.w
    try
        U, P = w.U, shared === nothing ? w.P : shared.P[current_lane().index]
        # An evaluation at cells leaves the output of no whole-domain one.
        gc === nothing || (w.valid = false)
        batches = nothing
        if gc === nothing
            fill!(U, 0.0)
            layout = model_to_layout === nothing ? eachindex(d.perm) : model_to_layout
            @inbounds for (i, j) in enumerate(layout)
                U[d.perm[j]] = u[i]
            end
        else
            # Only the slots the cell program reads at the group's cell, as
            # the whole fill would set them (D196).
            batches = _cell_slot_batches(gc, d, model_to_layout)
            for cell_slots in batches
                _fill_cell_slots!(U, u, cell_slots)
            end
        end
        @inbounds for j in eachindex(d.pidx)
            P[j] = p[d.pidx[j]]
        end
        if d.held !== nothing
            # §5.4.1: the held states from the values held at the step's start.
            slots, h, unread = d.held
            vals = current_held(h)
            vals === nothing &&
                error("$(basename(d.path)): its held inputs were not evaluated at the start of a step (spec/plan.md §5.4.1)")
            # A group's sample at cells holds only the elements read there.
            sample = vals === h.initial ? nothing : group_held(h)
            sample !== nothing && unread &&
                error("$(basename(d.path)): evaluated in a group, though its leaf's method was taken not to evaluate it (spec/methods.md §18.5)")
            sample !== nothing && batches === nothing &&
                error("$(basename(d.path)): evaluated over the whole domain with held inputs sampled at a group's cells (spec/methods.md §18.5)")
            if sample !== nothing
                for cell_slots in batches
                    _fill_group_held!(U, group_held_reads(sample, slots, cell_slots), vals)
                end
            elseif batches === nothing
                for (sl, v) in zip(slots, vals)
                    isempty(sl) || (U[sl] .= v)
                end
            else
                for cell_slots in batches
                    _fill_cell_held!(U, cell_slots, slots, vals)
                end
            end
        end
        # §6.14: a reader's handed states from the open spans' values.
        if d.handed !== nothing
            if gc === nothing
                fill_handed!(U, d)
            else
                fill_handed!(U, d, cell_read_blocks(d, gc.sets), gc.cells, axes(gc.cells, 2))
            end
        end
        if batches === nothing
            for (slot, at, n) in shifts, c in 0:(n - 1)
                U[slot + c] = get(p, at + c, 0.0)
            end
        else
            for cell_slots in batches
                _fill_cell_shifts!(U, cell_slots, p, shifts)
            end
        end
        set = with_array_inputs(d.array_inputs, fs === nothing ? w.fs : fs, p)
        if gc === nothing
            # Inputs of the last evaluation, bit for bit: its output serves.
            if !same_inputs!(w, Float64(t), set)
                EarthSciAST.rhs!(w.du, d.prog, w.ws, U, w.aux, P, Float64(t), set)
                w.valid = true
            end
        elseif shared === nothing
            group_cells_rhs!(gc, w.du, U, w.aux, P, Float64(t), set)
        else
            lane_rhs!(shared, gc, Float64(t), set)
        end
        remap === nothing && return f(w.du)
        gc === nothing && return f(w.du[remap])
        # The shifted document's build checks the remap. Skip the view's
        # whole-domain bounds scan so only the callback's indices are read.
        return f(@inbounds view(w.du, remap))
    finally
        shared === nothing && _release(d, w, pool)
        _profile_document_stop(profiled, d.path, gc === nothing ? :domain : :cells, gc === nothing ? 0 : size(gc.cells, 2), whole)
    end
end

# The slots a cell program reads at the group's cell, from the model state
# (`(slot, DOF)`, DOF 0 for a slot no DOF fills), behind a function barrier.
function _fill_cell_slots!(U, u, slots::Vector{Tuple{Int, Int}})
    @inbounds for (s, i) in slots
        U[s] = i == 0 ? 0.0 : u[i]
    end
    return U
end

# The group slots are sorted by whole-domain slot. Find the part that lies
# in a held state or a shift block without scanning the whole field.
function cell_slots_in(slots, lo, hi)
    i = searchsortedfirst(slots, (lo, 0))
    j = searchsortedlast(slots, (hi, typemax(Int)))
    return @inbounds view(slots, i:j)
end

function _fill_cell_held!(U, cell_slots, slots, vals)
    for (sl, v) in zip(slots, vals)
        isempty(sl) && continue
        Base.Broadcast.check_broadcast_axes(axes(sl), v)
        lo = first(sl)
        for (s, _) in cell_slots_in(cell_slots, lo, last(sl))
            U[s] = length(v) == 1 ? v[1] : v[s - lo + 1]
        end
    end
    return nothing
end

function _fill_cell_shifts!(U, cell_slots, p, shifts)
    for (slot, at, n) in shifts
        for (s, _) in cell_slots_in(cell_slots, slot, slot + n - 1)
            U[s] = get(p, at + (s - slot), 0.0)
        end
    end
    return nothing
end

"""
    ScratchVectors

Float64 vectors a call fills and drops, kept for the next one: one per
concurrent caller. [`with_zeros`](@ref) lends them.
"""
struct ScratchVectors
    free::Vector{Vector{Float64}}
    lock::ReentrantLock
end
ScratchVectors() = ScratchVectors(Vector{Float64}[], ReentrantLock())

"""`f(vs)`, with `vs` a vector of `k` zeroed vectors of length `n`. `f` keeps none of them."""
function with_zeros(f, s::ScratchVectors, n::Int, k::Int)
    vs = lock(s.lock) do
        [isempty(s.free) ? Float64[] : pop!(s.free) for _ in 1:k]
    end
    try
        for v in vs
            fill!(resize!(v, n), 0.0)
        end
        return f(vs)
    finally
        lock(() -> append!(s.free, vs), s.lock)
    end
end
function with_zeros(f, s::ScratchVectors, n::Int)
    v = lock(s.lock) do
        isempty(s.free) ? Float64[] : pop!(s.free)
    end
    try
        return f(fill!(resize!(v, n), 0.0))
    finally
        lock(() -> push!(s.free, v), s.lock)
    end
end

"""Writes `v[j]` to the DOF `dofs[j]` of a product's input vector `U`, where it has one."""
function place_inputs!(U::Vector{Float64}, dofs::Vector{Int}, v)
    for j in eachindex(v)
        dofs[j] > 0 && (U[dofs[j]] = v[j])
    end
    return U
end

"""
Writes the stage pairs `(μᵢ, wᵢ)` of a second-order or forcing product to
its input vector `U`, at the DOFs `mu[i]` and `w[i]`: `wᵢ` a vector, a
number (a time pair's) or `nothing` (a product with no `w`).
"""
function place_pairs!(U::Vector{Float64}, mu, w, pairs)
    for (i, (m, wi)) in enumerate(pairs)
        place_inputs!(U, mu[i], m)
        if wi isa Number
            U[only(w[i])] = wi
        elseif wi !== nothing
            place_inputs!(U, w[i], wi)
        end
    end
    return U
end

"""
    ParamProduct

A parameter product document (spec/plan.md §6.6) of an algebraic or a right-hand-side operator bound to its own layout of
`n` DOFs: `src[j]` is the DOF of source-layout DOF `j` (the model's layout
for a residual document, the frozen layout for a frozen residual document),
`lam[j]` the DOF of its cotangent input (0 for a state with none), `out`
the `(parameter index, output DOF)` of each scalar parameter of the run, and
`shifts` the switching shifts of a shifted product (spec/methods.md §16.2,
as [`ShiftedDoc`](@ref)'s; empty for the plan's own).
"""
struct ParamProduct
    doc::PlanDocument
    n::Int
    src::Vector{Int}
    lam::Vector{Int}
    out::Vector{Tuple{Int, Int}}
    shifts::Vector{NTuple{3, Int}}
    scratch::ScratchVectors          # input vectors of `n` DOFs
end
ParamProduct(doc, n, src, lam, out, shifts = NTuple{3, Int}[]) = ParamProduct(doc, n, src, lam, out, shifts, ScratchVectors())

"""
    evaluate_generic(f, d, u, p, t, fs; fields = ())

[`evaluate`](@ref) with states or parameters of another element type (dual
numbers, for forward sensitivities; spec/adjoint.md §2.3, D36), through the
document's problem function, EarthSciAST's native `f!`, which is generic over
the element type where the program is not. Every slot but the canonical
states is zero, as in `evaluate`. A nonempty forcing set `fs` is written
into the live buffers that `f!` reads. The document's lock serializes these
calls to the shared problem.

`fields` are `(name, range)` of the gridded fields (array parameters held in
`p` at `range`, spec/adjoint.md §6.3) whose elements carry tangents. A live
buffer holds Float64 only (EarthSciAST's `param_arrays`), so the problem that
takes them is built from the document with each such field declared a state
of zero rate, set from its elements of `p` in each call: its tangents then
enter as the states' do (D279). One build is kept per set of such fields.
"""
function evaluate_generic(f, d::PlanDocument, u, p, t, fs = nothing, shifts = (); fields = ())
    (fs === nothing || isempty(fs.slots)) && return _evaluate_generic(f, d, u, p, t, d.f!, d.fpnames, d.fpidx, shifts)
    key = sort!(String[x for (x, _) in fields])
    return lock(d.lock) do
        built = d.dataprob[]
        if built === nothing
            built = d.dataprob[] = Dict{Vector{String}, Any}()
        end
        entry = get(built, key, nothing)
        if entry === nothing
            states = Set(key)
            arrays = Dict{String, Any}(
                s.name => reshape(copy(b), Tuple(s.shape)) for (s, b) in zip(fs.slots, fs.bufs) if !(s.name in states)
            )
            # Initialization already ran when the plan was built. Replay supplies
            # the state explicitly, including at a later forcing epoch.
            input, ic_u0 = without_ic(d.flat, d.prob; source = d.source)
            isempty(key) || (input = with_field_states(input, key))
            label = plan_relpath(d.path) * (isempty(key) ? " (dual numbers)" : " (dual numbers, fields as states)")
            prob = build_problem(
                d.builds, input, d.prob.tspan; compiler = :native, param_arrays = arrays, u0 = ic_u0,
                label, projection_prepared = d.projection_prepared
            )
            layout = isempty(key) ? nothing : FieldStateLayout(d, prob.var_map, [(s.name, Tuple(s.shape)) for s in fs.slots if s.name in states])
            isempty(key) && (
                Dict(String(k) => Int(v) for (k, v) in prob.var_map) == Dict(String(k) => Int(v) for (k, v) in d.prob.var_map) ||
                    error("$(basename(d.path)): its build with live forcing buffers lays out the states differently")
            )
            at = Dict(n => i for (i, n) in enumerate(d.fpnames))
            names = prob.p isa NamedTuple ? collect(Symbol, keys(prob.p)) : Symbol[]
            entry = built[key] = (prob, names, Int[at[n] for n in names], layout)
        end
        prob, names, indices, layout = entry
        bufs = prob.param_buffers
        for (s, b) in zip(fs.slots, fs.bufs)
            layout !== nothing && haskey(layout.fields, s.name) && continue
            haskey(bufs, s.name) || throw(
                UnsupportedError("$(basename(d.path)): its problem has no live forcing buffer $(s.name) for dual numbers")
            )
            copyto!(vec(bufs[s.name]), b)
        end
        EarthSciAST.notify_forcing_refresh!(prob)
        prob.dm.materialize!()
        layout === nothing && return _evaluate_generic(f, d, u, p, t, prob.f!, names, view(d.fpidx, indices), shifts)
        return _evaluate_fields_as_states(f, d, u, p, t, prob.f!, names, view(d.fpidx, indices), shifts, layout, fields)
    end
end

function _evaluate_generic(f, d::PlanDocument, u, p, t, fun!, fpnames, fpidx, shifts = ())
    T = promote_type(eltype(u), eltype(p), typeof(t), Float64)
    U = zeros(T, d.nslots)
    @inbounds for i in eachindex(d.perm)
        U[d.perm[i]] = u[i]
    end
    # Switching shifts (spec/methods.md §16.2) are constants of the step:
    # ±Inf holds a comparison, and only its value is compared.
    for (slot, at, n) in shifts, c in 0:(n - 1)
        U[slot + c] = T(primal(get(p, at + c, 0.0)))
    end
    P = isempty(fpnames) ? nothing : NamedTuple{Tuple(fpnames)}(Tuple(T(p[k]) for k in fpidx))
    du = zeros(T, d.nslots)
    fun!(du, U, P, t)
    return f(du)
end

"""
    FieldStateLayout(d, var_map, fields)

The states of a build of document `d` in which the gridded fields `fields`
(`(name, extents)`) are states ([`with_field_states`](@ref)), laid out as
`var_map` says: `slot[j]` is the slot of `d`'s own slot `j`, and
`fields[name][k]` the slot of the field's element `k` (column-major).
"""
struct FieldStateLayout
    n::Int
    slot::Vector{Int}
    fields::Dict{String, Vector{Int}}
end

function FieldStateLayout(d::PlanDocument, var_map, fields)
    at = Dict(String(k) => Int(v) for (k, v) in var_map)
    slot = zeros(Int, d.nslots)
    for (k, v) in d.prob.var_map
        s = get(at, String(k), nothing)
        s === nothing && error("$(basename(d.path)): its build with fields as states has no state $k")
        slot[Int(v)] = s
    end
    out = Dict{String, Vector{Int}}()
    for (x, ext) in fields
        lin = LinearIndices(ext)
        slots = zeros(Int, prod(ext; init = 1))
        for (k, v) in at
            startswith(k, x * "[") && endswith(k, "]") || continue
            idx = Tuple(parse.(Int, split(k[(length(x) + 2):(end - 1)], ',')))
            length(idx) == length(ext) || error("$(basename(d.path)): the state $k does not index the field $x of extents $ext")
            slots[lin[idx...]] = v
        end
        any(iszero, slots) && error("$(basename(d.path)): its build with fields as states does not hold every element of $x")
        out[x] = slots
    end
    length(at) == d.nslots + sum(length, values(out); init = 0) ||
        error("$(basename(d.path)): its build with fields as states has states other than the document's and the fields'")
    return FieldStateLayout(length(at), slot, out)
end

# `_evaluate_generic` in a build whose fields are states: each field's
# elements of `p` (and their tangents) set its states.
function _evaluate_fields_as_states(f, d::PlanDocument, u, p, t, fun!, fpnames, fpidx, shifts, L::FieldStateLayout, fields)
    T = promote_type(eltype(u), eltype(p), typeof(t), Float64)
    U = zeros(T, L.n)
    @inbounds for i in eachindex(d.perm)
        U[L.slot[d.perm[i]]] = u[i]
    end
    for (slot, at, n) in shifts, c in 0:(n - 1)
        U[L.slot[slot + c]] = T(primal(get(p, at + c, 0.0)))
    end
    for (x, v) in fields
        U[L.fields[x]] .= v
    end
    P = isempty(fpnames) ? nothing : NamedTuple{Tuple(fpnames)}(Tuple(T(p[k]) for k in fpidx))
    du = zeros(T, L.n)
    fun!(du, U, P, t)
    return f(du[L.slot])
end

"""
    with_field_states(input, names)

The document `input` (a flattened system, a [`SelectedSource`](@ref), or a
document EarthSciAST flattens) with each array parameter of `names` declared
a state with its shape, default and units and the equation `D(x) = 0`: the
build that carries a gridded field's tangents through the states, since a
live buffer holds Float64 only (D279). Only its right-hand side is called;
the rate of the field's states is never read.
"""
with_field_states(flat::EarthSciAST.FlattenedSystem, names) = _with_field_states(flat, names)
with_field_states(s::SelectedSource, names) = SelectedSource(s.doc, sys -> _with_field_states(s.select(sys), names))
with_field_states(doc, names) = SelectedSource(doc, sys -> _with_field_states(sys, names))

function _with_field_states(flat::EarthSciAST.FlattenedSystem, names)
    params = copy(flat.parameters)
    states = copy(flat.state_variables)
    eqs = copy(flat.equations)
    contribs = copy(flat.equation_contributions)
    for x in names
        v = get(params, x, nothing)
        v === nothing && throw(ConfigError("the gridded field $x is not a parameter of the document"))
        shape = something(v.shape, String[])
        isempty(shape) && throw(ConfigError("the gridded field $x has no shape"))
        delete!(params, x)
        states[x] = EarthSciAST.ModelVariable(
            EarthSciAST.UnknownVariable; default = v.default, units = v.units, shape = shape, description = v.description
        )
        idx = ["_field_$k" for k in eachindex(shape)]
        lhs = EarthSciAST.expression_from_json(Dict{String, Any}("op" => "D", "args" => Any[x], "wrt" => "t"))
        rhs = EarthSciAST.expression_from_json(
            Dict{String, Any}(
                "op" => "faq", "args" => Any[], "output_idx" => idx, "expr" => 0.0,
                "ranges" => Dict{String, Any}(i => Dict{String, Any}("from" => sh) for (i, sh) in zip(idx, shape))
            )
        )
        eq = EarthSciAST.Equation(lhs, rhs)
        push!(eqs, eq)
        # Its one contribution, with no origin (as EarthSciAST gives an
        # equation a caller builds).
        push!(contribs, only(EarthSciAST.FlattenedSystem(; equations = [eq], lifted_shapes = flat.lifted_shapes).equation_contributions))
    end
    return EarthSciAST.FlattenedSystem(flat; parameters = params, state_variables = states, equations = eqs, equation_contributions = contribs)
end

"""
    HvpProduct

A second-order product document (spec/plan.md §6.6, M4; esm-jacobian-spec
§9.4) bound to its own layout of `n` DOFs: `src[j]` is the slot DOF of model
DOF `j`; `mu[i][j]` and `w[i][j]` the DOFs of stage pair `i`'s inputs for
model DOF `j` (0 for none; on a time pair `w[i]` has the one DOF of `t`'s
weight); `out` the `(index, output DOF)` of each output: a model DOF for a
`["…", "states"]` pair, a parameter index for `["…", "parameters"]`; and
`shifts` the switching shifts of a shifted product (§16.2; empty for the
plan's own).
"""
struct HvpProduct
    doc::PlanDocument
    n::Int
    src::Vector{Int}
    mu::Vector{Vector{Int}}
    w::Vector{Vector{Int}}
    out::Vector{Tuple{Int, Int}}
    fs::EpochSetRef
    shifts::Vector{NTuple{3, Int}}
    scratch::ScratchVectors          # input vectors of `n` DOFs
end
HvpProduct(doc, n, src, mu, w, out, fs, shifts = NTuple{3, Int}[]) = HvpProduct(doc, n, src, mu, w, out, fs, shifts, ScratchVectors())

"""
Adds `∇ Σᵢ μᵢᵀ J wᵢ` (or, on a time pair, `∇ Σᵢ wᵢ μᵢᵀ f_t`) to `out` at the
model state `x`: `pairs` are `(μᵢ, wᵢ)`, model-sized (a time pair's `wᵢ` a
number), at most the document's stage count; the remaining stages are zero.
"""
function hvp!(H::HvpProduct, out, x, p, t, pairs, fs = nothing)
    length(pairs) <= length(H.mu) ||
        throw(UnsupportedError("a second-order product of $(length(H.mu)) stages called with $(length(pairs)) pairs"))
    with_zeros(H.scratch, H.n) do U
        U[H.src] = x
        place_pairs!(U, H.mu, H.w, pairs)
        evaluate(H.doc, U, p, t, fs, H.shifts) do du
            for (k, o) in H.out
                out[k] += du[H.doc.perm[o]]
            end
        end
    end
    return out
end

"""
    BandCache

The values of a planned operator's band points at the last linearization
point `(u, p, t)` and forcing it was evaluated at, so `jac`, `jvp_u` and
`vjp_u` at one point evaluate the Jacobian document once. `fkey` is the
[`forcing_key`](@ref) of the call (`(0, 0)` for an operator that reads no
data): at a forcing epoch boundary two calls at one `(u, p, t)` can see
different values (spec/operator-interface.md §8.4.1, D88). The cache owns
`vals` and updates it in place under its lock on a miss. `only` is the point
list of the grouped leaf whose points alone `vals` holds, or `nothing` when
it holds them all.
"""
mutable struct BandCache
    valid::Bool
    t::Float64
    fkey::NTuple{2, Int}
    held::Union{Nothing, Vector{Vector{Float64}}}
    group::Any
    # Cell programs key u by their input slots, whole-domain programs by all of u.
    slots::Union{Nothing, Vector{Tuple{Int, Int}}}
    u::Vector{Float64}
    # The parameters: a copy (`pvalid`), or the id of the parameter scope
    # whose vector they were (`pscope`, D261), which needs no copy.
    p::Vector{Float64}
    pvalid::Bool
    pscope::UInt64
    vals::Vector{Float64}
    only::Union{Nothing, Vector{NTuple{3, Int}}}
    const lock::ReentrantLock
    # Per executor thread, the caches of groups run on threads (`band_cache`).
    const threads::Vector{BandCache}
end
BandCache() = BandCache(false, NaN, (0, 0), nothing, nothing, nothing, Float64[], Float64[], false, UInt64(0), Float64[], nothing, ReentrantLock(), BandCache[])

"""
    band_cache(c::BandCache) -> BandCache

The cache a call uses: `c`, or, in a group run on a thread (D239), the
calling thread's own cache beside it. The groups share their operators'
caches (D233: nothing a group holds grows with the domain), and groups on
threads would otherwise evict each other's values at every call. Every
entry is keyed by the group and the call's inputs, so which cache a call
finds its values in changes no result.
"""
function band_cache(c::BandCache)
    get(task_local_storage(), :esi_group_threaded, false) === true || return c
    n = Threads.maxthreadid()
    lock(c.lock) do
        while length(c.threads) < n
            push!(c.threads, BandCache())
        end
    end
    return c.threads[Threads.threadid()]
end

# A derivative can first be requested by several callers, including replay.
# Publish only after a successful build; release the captured source afterwards.
mutable struct DeferredBuild{T}
    build::Union{Function, Nothing}
    value::Union{Nothing, T}
    lock::ReentrantLock
end
DeferredBuild{T}(f) where {T} = DeferredBuild{T}(f, nothing, ReentrantLock())
resolve(x::Union{Nothing, PlanDocument}) = x
function resolve(x::DeferredBuild{T}) where {T}
    return lock(x.lock) do
        if x.value === nothing
            x.value = x.build()::T
            x.build = nothing
        end
        x.value::T
    end
end

struct DeferredPoints{N} <: AbstractVector{NTuple{N, Int}}
    data::DeferredBuild{Vector{NTuple{N, Int}}}
end
DeferredPoints{N}(f::Function) where {N} = DeferredPoints{N}(DeferredBuild{Vector{NTuple{N, Int}}}(f))
Base.size(x::DeferredPoints) = size(resolve(x.data))
Base.getindex(x::DeferredPoints, i::Int) = resolve(x.data)[i]
Base.IndexStyle(::Type{<:DeferredPoints}) = IndexLinear()
# Carry the resolved vector in the iterator to avoid a lock for each entry.
function Base.iterate(x::DeferredPoints)
    v = resolve(x.data)
    return isempty(v) ? nothing : (v[1], (v, 2))
end
function Base.iterate(::DeferredPoints, (v, i))
    return i > length(v) ? nothing : (v[i], (v, i + 1))
end

"""The vector of a point list, built at its first use when deferred."""
point_vector(x::Vector) = x
point_vector(x::DeferredPoints) = resolve(x.data)

# The band products' loops. An operator's point list is typed as a union of a
# vector and a deferred list, so a loop over the field itself is not inferred
# and boxes every entry; these take the vector. `k` is a point's index in the
# band values: its position for an operator's points, its first entry for a
# leaf's.
function _band_jvp!(out, vals, pts::Vector{NTuple{3, Int}}, v, ::Val{leaf}) where {leaf}
    @inbounds for (i, (k, r, c)) in enumerate(pts)
        out[r] += vals[leaf ? k : i] * v[c]
    end
    return out
end
function _band_vjp!(out, vals, pts::Vector{NTuple{3, Int}}, w, ::Val{leaf}) where {leaf}
    @inbounds for (i, (k, r, c)) in enumerate(pts)
        out[c] += vals[leaf ? k : i] * w[r]
    end
    return out
end
function _band_entries!(out, vals, pts::Vector{NTuple{3, Int}})
    for (k, r, c) in pts
        addentry!(out, r, c, vals[k])
    end
    return out
end

"""
    StateShapes(load)

Every model state's index sets, by name. Operators share one cache per
plan. A leaf with a block solver reads the shapes from a derived document
on first use ([`state_shapes`](@ref)) when it needs `cell_block` storage
(spec/operator-interface.md §8.3, D179).
"""
mutable struct StateShapes
    const load::Function
    const lock::ReentrantLock
    shapes::Union{Nothing, Dict{String, Vector{String}}}
end
StateShapes(load) = StateShapes(load, ReentrantLock(), nothing)

"""The index sets of every model state ([`StateShapes`](@ref)), read on first use."""
function state_shapes(s::StateShapes)
    return lock(s.lock) do
        s.shapes === nothing && (s.shapes = s.load())
        s.shapes
    end
end

"""
    PlannedOperator

An operator a plan supplies (spec/operator-interface.md §8): the right-hand
side and Jacobian documents built by EarthSciAST, the canonical DOFs it
writes, its structure, and every point of its bands as `(slot, row, col)`,
the slot of the band field `J_k` cell in the Jacobian document and the
canonical row and column DOFs it adds into. It provides `rhs`, `jvp_u`,
`vjp_u` and `jac` (§8.3), and `ft` when it does not depend on t (zero) or
the plan gives it a time-derivative document (`derived/<op>.time_derivative.esm`,
spec/plan.md §6.7, D102): `time` is that document and `time_points` each
`(k, slot, row)`, the slot of band field `J_k`'s cell in it and the canonical
DOF of its row variable's cell that it adds into. `bandpts` are the band
points as `(k, f, row, col)` (band, field cell, canonical row and column), in
the order of `points`.
"""
struct PlannedOperator{R <: PlanDocument, J <: Union{Nothing, PlanDocument, DeferredBuild{PlanDocument}}} <: AbstractOperator
    name::String
    writes::Vector{Int}
    structure::Structure
    depends_on_t::Bool
    linear_in_u::Bool
    rhs::R
    jac::J
    points::Union{Vector{NTuple{3, Int}}, DeferredPoints{3}}
    cache::BandCache
    layout::DofLayout            # the model's canonical layout
    blockable::Bool              # pointwise, with a block plan (`structure.block`)
    # The run's data (spec/operator-interface.md §8.4), when the operator reads
    # any, and each document's set of the epoch it last evaluated in.
    forcing::Union{Nothing, ForcingRuntime}
    rhs_fs::EpochSetRef
    jac_fs::EpochSetRef
    bandpts::Union{Vector{NTuple{4, Int}}, DeferredPoints{4}}
    time::Union{Nothing, PlanDocument}
    time_points::Vector{NTuple{3, Int}}
    time_rows::Vector{String}    # the row variable of each time band field J_k
    time_fs::EpochSetRef
    class::String                # its locality class (spec/plan.md §5.2)
    # A column operator's vertical axis (`structure.column.axis`) and, for each
    # state of the layout whose shape holds it or one of its face sets
    # (`structure.column.faces`) at one dimension at most, its dimensions'
    # extents and roles (`:vertical`, `:other` for the index sets
    # `structure.column.other` lists, else `:horizontal`) and its horizontal
    # index sets with their extents (shapes read from the right-hand-side
    # document; D131, D153, D191), else `nothing`.
    column::Union{Nothing, Tuple{String, Dict{String, Tuple{Vector{Tuple{Int, Symbol}}, Vector{Tuple{String, Int}}}}}}
    # The switching surfaces (spec/methods.md §16.2), or `nothing`: see `SwitchingDocs`.
    sw::Any
    nparams::Int                 # entries of p before any switching shifts
    # Its held inputs (spec/plan.md §5.4.1, D165), or `nothing`; and whether
    # its right-hand side has switching surfaces that are not located
    # because it has them.
    held::Union{Nothing, HeldInputs}
    unlocated::Bool
    # Pointwise with `structure.block` (D179): its block's cell axes (none
    # for a `block_diagonal` block) and every state's index sets, read from
    # a derived document only when a leaf needs `cell_block` storage; else
    # `nothing`.
    cellblock::Union{Nothing, Tuple{Vector{String}, StateShapes}}
    # The parameter product `<op>.vjp.esm` (spec/plan.md §6.6, M4), when the
    # plan gives one, and its document's set of the epoch it last evaluated in.
    vjp::Union{Nothing, ParamProduct}
    vjp_fs::EpochSetRef
    # The state product (`vjp_u`) and the second-order products (`hess_u`,
    # `hess_p`, `ft_vjp_u`, `ft_vjp_p`; spec/plan.md §6.6, M4) by kind, those
    # the plan gives.
    hvp::Dict{String, HvpProduct}
    # The DOFs of the columns of the bands a `split_jacobian` document leaves
    # out (spec/plan.md §6.2): the operator may still read them.
    unscattered_reads::Vector{Int}
    restricted_jacobian::Bool
    # `structure.block`'s elimination order ([`_block_order`](@ref)):
    # `static_block_lu` eliminates a leaf's blocks in it (D246).
    block_order::Vector{Tuple{String, Vector{Int}}}
    # Point indices grouped by row in band order, built at first
    # use: a solve's `G_z` visits only the points in its unknowns' rows.
    by_row::DeferredBuild{Tuple{Vector{Int}, Vector{Int}}}
    # The forcing products by kind (`vjp_forcing`, `hess_forcing`,
    # `ft_vjp_forcing`; spec/plan.md §6.6, D286), those the plan gives.
    fprod::Dict{String, Any}
end

# Callers inspecting the public Jacobian document get the same PlanDocument
# as an eager operator. Checking capabilities or rebinding forcing stays lazy.
function Base.getproperty(op::PlannedOperator{R, DeferredBuild{PlanDocument}}, name::Symbol) where {R}
    return name === :jac ? resolve(getfield(op, :jac)) : getfield(op, name)
end
has_jacobian(op::PlannedOperator) = getfield(op, :jac) !== nothing

holds(op::PlannedOperator) = op.held !== nothing
unlocated_switching(op::PlannedOperator) = op.unlocated
function hold!(op::PlannedOperator, u, p, t)
    h = op.held
    h === nothing && return nothing
    values = task_local_storage(:esi_held_inputs)
    values[h] = trial_held(() -> held_values(h, u, p, t), h)
    return nothing
end

"""A located regime's values at the elements the group holds, and those elements, ascending (`nothing` for all)."""
struct LocatedPreset
    values::Vector{Float64}
    elements::Union{Nothing, Vector{Int}}
end

"""
A step-doubling trial's held observeds (spec/methods.md §18.3, D209): the
names `tolerance.hold` gives, and per held-input set the values it took at
its first sample in the trial; `preset` the located regimes' values at the
trial's start (D212), by name, held in place of a first sample.
"""
struct TrialHolds
    names::Set{String}
    values::IdDict{HeldInputs, Vector{Vector{Float64}}}
    preset::Dict{String, LocatedPreset}
end

"""
The holds of a new step-doubling trial, of the observeds `names` (D209),
those of `preset` at the values given there (spec/methods.md §18.6, D212);
`nothing` without names.
"""
trial_holds(names, preset = Dict{String, LocatedPreset}()) = isempty(names) ? nothing :
    TrialHolds(Set{String}(names), IdDict{HeldInputs, Vector{Vector{Float64}}}(), preset)

"""Run `f` in the trial that holds `holds` ([`trial_holds`](@ref))."""
with_trial_holds(f, ::Nothing) = f()
with_trial_holds(f, holds::TrialHolds) = task_local_storage(f, :esi_trial_holds, holds)

"""
The held values of `h` at a step's start: `sample()` outside a trial; inside
one (D209), each held observed the trial names keeps its value at the
trial's first sample of `h`, and the others are sampled afresh.
"""
function trial_held(sample, h::HeldInputs)
    tr = get(task_local_storage(), :esi_trial_holds, nothing)
    tr === nothing && return sample()
    kept = get(tr.values, h, nothing)
    if kept === nothing
        v = sample()
        # D212: use the located values where the group reads them and keep
        # the fresh sample everywhere else.
        g = group_held(h)
        for (i, o) in enumerate(h.names)
            preset = get(tr.preset, o, nothing)
            preset === nothing && continue
            pv, valid = preset.values, preset.elements
            n = g === nothing ? length(v[i]) : length(h.values.fdofs[i])
            length(pv) == (valid === nothing ? n : length(valid)) && (valid === nothing || isempty(valid) || last(valid) <= n) || error(
                "the located regime $o has $(length(pv)) values in the switching document and $n as a held input"
            )
            e = g === nothing ? nothing : g.elements[i]
            if valid == e
                v[i] = copy(pv)
            elseif valid === nothing
                v[i] = pv[e]
            elseif e === nothing
                v[i][valid] .= pv
            else
                for (j, k) in enumerate(e)
                    at = searchsortedfirst(valid, k)
                    at <= length(valid) && valid[at] == k && (v[i][j] = pv[at])
                end
            end
        end
        tr.values[h] = [copy(x) for x in v]
        return v
    end
    all(in(tr.names), h.names) && return [copy(x) for x in kept]
    v = sample()
    for (i, o) in enumerate(h.names)
        o in tr.names && (v[i] = copy(kept[i]))
    end
    return v
end

"""
The values of `h`'s held observeds at `(u, p, t)`: in a group, only the
elements its leaves read, unless they are evaluated over the whole domain
([`group_held`](@ref)).
`F` is another document of the same inputs (split_explicit's `prior`,
which no group runs).
"""
function held_values(h::HeldInputs, u, p, t, F = h.values)
    g = F === h.values ? group_held(h) : nothing
    dofs = g === nothing ? F.fdofs : g.dofs
    fs = h.forcing === nothing ? nothing : forcing_set_for(h.forcing, F.resid.prog, Float64(t), h.fs)
    return evaluate_frozen(
        du -> _frozen_slots(du, F.resid.perm, dofs), F, u, p, t, fs;
        at_cells = F !== h.values, cell_program = g === nothing ? nothing : g.producer
    )
end

"""
A shifted document (spec/methods.md §16.2): the document; per site, the
slot of its shift state's first cell in the document's `u`, where its values
start in `p`, and its cells; and, per slot of the plan document it shifts,
its own slot, so that its output is handed on in the plan document's layout.
"""
struct ShiftedDoc
    d::PlanDocument
    shifts::Vector{NTuple{3, Int}}
    remap::Vector{Int}
end

"""
The switching documents of a planned operator (spec/methods.md §16.2): per
site, its first plan-wide slot, the slot of its function `g_K`'s first cell
in the switching document `g`, and its cells; the right-hand-side,
Jacobian and time-derivative documents with their comparisons shifted, where
they have any; and the forcing sets each last evaluated with. The blocks of
`g` for the sites are kept in site order for group-local evaluation. Per
site, `zero` is the side its first comparison takes where `g = 0` and
`state_free` whether every comparison of the site in the operator's
right-hand-side document reads no state (D266).
"""
struct SwitchingDocs
    sites::Vector{NTuple{3, Int}}
    zero::Vector{Int8}
    state_free::Vector{Bool}
    g::PlanDocument
    rhs::Union{Nothing, ShiftedDoc}
    jac::Union{Nothing, ShiftedDoc}
    time::Union{Nothing, ShiftedDoc}
    g_fs::EpochSetRef
    rhs_fs::EpochSetRef
    jac_fs::EpochSetRef
    time_fs::EpochSetRef
    blocks::Vector{EarthSciAST.TileBlock}
    products::Dict{String, Any}
end

function SwitchingDocs(
        sites, zero, g, rhs, jac, time, g_fs, rhs_fs, jac_fs, time_fs;
        products = Dict{String, Any}(), state_free = fill(false, length(sites))
    )
    by_base = Dict(b.base => b for b in EarthSciAST.tile_layout(g.prog).u)
    blocks = EarthSciAST.TileBlock[by_base[gs] for (_, gs, _) in sites]
    return SwitchingDocs(sites, zero, state_free, g, rhs, jac, time, g_fs, rhs_fs, jac_fs, time_fs, blocks, products)
end

"""
A shifted product (spec/methods.md §16.2, D254), built on first use: the
adjoint holds each step's mode (§16.7), so its products are evaluated in the
shifted forms of their documents, as the right-hand side, Jacobian and time
derivative are. `build()` returns `(product, forcing set)`, or `:plain` for
a document that compares no cell of the operator's sites.
"""
mutable struct LazyProduct
    const build::Any
    value::Any
    const lock::ReentrantLock
end
LazyProduct(build) = LazyProduct(build, nothing, ReentrantLock())

"""Operator `op`'s product `kind` in its shifted form, for parameters `p` that carry shifts; `nothing` when they carry none."""
function shifted_product(op, kind::String, p)
    length(p) > op.nparams || return nothing
    sw = op_switching(op)
    sw === nothing && return nothing
    lp = get(sw.products, kind, nothing)
    lp === nothing && throw(
        UnsupportedError("operator $(op.name): no shifted $kind product, which its switching surfaces need (spec/methods.md §16.7)")
    )
    v = lock(lp.lock) do
        lp.value === nothing && (lp.value = lp.build())
        lp.value
    end
    # A product document with no comparison of the sites holds every mode as it is.
    v === :plain && return nothing
    return v
end
resolve(x::SwitchingDocs) = x

_doc_forcing(op, d, ref, t) = op.forcing === nothing ? nothing : forcing_set_for(op.forcing, d.prog, t, ref)

"""
    evaluate_kind(f, op, kind, u, p, t)

`f(du)` with `du` the output of `op`'s document of `kind` (`:rhs`, `:jac`,
`:time`) at `(u, p, t)`, in that plan document's slot order: the shifted
document, with its shift states from `p` (0 past its end), when `p` carries
shifts (spec/methods.md §16.2), the plan document otherwise.
The callback may read the output only for the duration of the call.
"""
function evaluate_kind(f, op, kind::Symbol, u, p, t)
    sw = length(p) > op.nparams ? op_switching(op) : nothing
    if sw !== nothing
        sd = getfield(sw, kind)
        if sd !== nothing
            d = sd.d
            fs = _doc_forcing(op, d, getfield(sw, Symbol(kind, :_fs)), t)
            return evaluate(f, d, u, p, t, fs, sd.shifts; remap = sd.remap)
        end
    end
    d, ref = kind === :rhs ? (op.rhs, op.rhs_fs) : kind === :jac ? (op.jac, op.jac_fs) : (op.time, op.time_fs)
    return evaluate(f, d, u, p, t, _doc_forcing(op, d, ref, t))
end

"""Restrict the monitored sites when the shifted documents can use just the group's shifts."""
function switching_cells(sw::SwitchingDocs)
    gc = get(task_local_storage(), :esi_group_cells, nothing)
    gc === nothing && return nothing
    group_cell_program(sw.g) === nothing && return nothing
    all(sd -> sd === nothing || group_cell_program(sd.d) !== nothing, (sw.rhs, sw.jac, sw.time)) || return nothing
    return gc
end

"""Visit the plan slot, program slot, and site index of each surface written by this evaluation of `g`."""
function foreach_switching_point(f, sw::SwitchingDocs, gc)
    if gc === nothing
        for (site, (slot, gs, n)) in enumerate(sw.sites), c in 0:(n - 1)
            f(slot + c, gs + c, site)
        end
        return nothing
    end
    # The other cells of a cell program's output are unspecified.
    sets = gc.programs.sets
    for (site, ((slot, gs, _), block)) in enumerate(zip(sw.sites, sw.blocks))
        for cell in eachcol(gc.cells)
            ranges = map(block.sets, block.storage) do set, storage
                i = findfirst(==(set), sets)
                i === nothing && return storage
                coord = Int(cell[i])
                return coord in storage ? (coord:coord) : (1:0)
            end
            for coords in Iterators.product(ranges...)
                offset = sum((c - first(r)) * stride for (c, r, stride) in zip(coords, block.storage, block.strides); init = 0)
                f(slot + offset, gs + offset, site)
            end
        end
    end
    return nothing
end

"""An operator's switching documents, built on first use, or `nothing` without switching surfaces."""
op_switching(op)::Union{Nothing, SwitchingDocs} = resolve(op.sw)
"""An operator's switching documents if they have been built, or `nothing`."""
built_switching(op)::Union{Nothing, SwitchingDocs} =
    op.sw isa DeferredBuild ? (op.sw.value === nothing ? nothing : op.sw.value) : op.sw

function switches(op::PlannedOperator)
    slots = Int[]
    sw = op_switching(op)
    sw === nothing && return slots
    foreach_switching_point((slot, _, _) -> push!(slots, slot), sw, switching_cells(sw))
    return slots
end
function switch_zero_sides(op::PlannedOperator)
    sw = op_switching(op)
    sw === nothing && return Pair{Int, Int8}[]
    return Pair{Int, Int8}[k => z for ((slot, _, n), z) in zip(sw.sites, sw.zero) for k in slot:(slot + n - 1)]
end
function switch_state_free(op::PlannedOperator)
    sw = op_switching(op)
    sw === nothing && return Pair{Int, Bool}[]
    return switch_state_free(sw)
end
function switch_state_free(sw::SwitchingDocs)
    flags = Pair{Int, Bool}[]
    foreach_switching_point(sw, switching_cells(sw)) do slot, _, site
        push!(flags, slot => sw.state_free[site])
    end
    return flags
end
function switching!(op::PlannedOperator, out, u, p, t)
    sw = op_switching(op)
    sw === nothing && return out
    gc = switching_cells(sw)
    return evaluate(sw.g, u, p, t, _doc_forcing(op, sw.g, sw.g_fs, t); at_cells = gc !== nothing) do du
        foreach_switching_point(sw, gc) do slot, gs, _
            out[slot] = du[gs]
        end
        out
    end
end

forcing_boundary(op::PlannedOperator, t) = op.forcing !== nothing && is_epoch_start(op.forcing, t)

"""The forcing set of `op`'s right-hand-side (`jac = false`) or Jacobian program at `t` (§8.4.1), or `nothing` without data."""
op_forcing(op::PlannedOperator, t, jac::Bool)::Union{Nothing, EarthSciAST.ForcingSet} = op.forcing === nothing ? nothing :
    forcing_set_for(op.forcing, (jac ? op.jac : op.rhs).prog, t, jac ? op.jac_fs : op.rhs_fs)

"""The forcing set of `op`'s time-derivative program at `t` (§8.4.1), or `nothing` without data."""
op_time_forcing(op::PlannedOperator, t)::Union{Nothing, EarthSciAST.ForcingSet} = op.forcing === nothing ? nothing :
    forcing_set_for(op.forcing, op.time.prog, t, op.time_fs)

"""The [`forcing_key`](@ref) of a call of `op` at `t`; `(0, 0)` without data."""
op_forcing_key(op::PlannedOperator, t) = op.forcing === nothing ? (0, 0) : forcing_key(op.forcing, t)

forcing_epochs(op::PlannedOperator) = op.forcing === nothing ? Float64[] : discrete_epochs(op.forcing)

opname(op::PlannedOperator) = op.name
structure(op::PlannedOperator) = op.structure
depends_on_t(op::PlannedOperator) = op.depends_on_t
linear_in_u(op::PlannedOperator) = op.linear_in_u
writes(op::PlannedOperator, N) = op.writes
# The columns of the band points that land on a DOF: the DOFs the right-hand
# side depends on (spec/operator-interface.md §8.2). Ghost reads are left out.
# They are as complete as the bands, which the operator's jac, jvp_u and vjp_u
# also rest on: a dependence the planner's bands miss would make vjp_u wrong
# for a leaf over every state too, so the bands' completeness is the planner's
# to guarantee (esm-jacobian-spec), not something this check can add.
# A may-read set: a band a `split_jacobian` document leaves out covers its
# whole column variable.
reads(op::PlannedOperator, N) = sort!(unique!(vcat(Int[c for (_, _, _, c) in op.bandpts], op.unscattered_reads)))
# §8.3: a Rosenbrock leaf on a planned operator that depends on t and has no
# time-derivative document is refused, whatever the method's dᵢ.
ft_refused_on_rosenbrock(op::PlannedOperator) = op.time === nothing

# §8.3 (D102): `ft` is provided by an operator that does not depend on t (zero)
# and by one the plan gives a time-derivative document.
# A `split_jacobian` document (spec/plan.md §6.2) holds only the columns of
# the operator's writes: no product with a whole tangent or cotangent.
split_jacobian(op::PlannedOperator) = op.restricted_jacobian

provides(op::PlannedOperator, call::Symbol) =
    call === :ft ? (!op.depends_on_t || op.time !== nothing) :
    call in (:jvp_u, :vjp_u) && split_jacobian(op) ? false :
    call === :vjp_p ? op.vjp !== nothing :
    call in (:hess_u, :hess_p, :ft_vjp_u, :ft_vjp_p) ? haskey(op.hvp, String(call)) :
    # D151: without a Jacobian document (an operator run only frozen) only `rhs`.
    !has_jacobian(op) ? call === :rhs : invoke(provides, Tuple{AbstractOperator, Symbol}, op, call)

function missing_parameter_column(op::PlannedOperator, wrt_p)
    op.vjp === nothing && return nothing
    columns = BitSet(k for (k, _) in op.vjp.out)
    for i in wrt_p
        i in columns || return i
    end
    return nothing
end

function ft!(op::PlannedOperator, out, u, p, t)
    op.depends_on_t || return out
    op.time === nothing && throw(UnsupportedError("operator $(op.name) depends on t and its plan gives it no time-derivative document (spec/plan.md §6.7)"))
    return evaluate_kind(op, :time, u, p, t) do du
        @inbounds for (_, s, r) in op.time_points
            out[r] += du[s]
        end
        out
    end
end

"""
`vjp_p` (spec/operator-interface.md §8.3, M4): the operator's parameter
product `<op>.vjp.esm` (spec/plan.md §6.6) evaluated at the model state `u`
with its cotangent inputs set to `w` (model-sized), its outputs added into
`out` at the parameters' indices. Parameters the operator does not read add
nothing.
"""
function vjp_p!(op::PlannedOperator, out, u, p, t, w)
    P = op.vjp
    P === nothing && throw(UnsupportedError("operator $(op.name): the plan gives it no parameter product (spec/plan.md §6.6)"))
    ref = op.vjp_fs
    S = shifted_product(op, "vjp", p)
    S === nothing || ((P, ref) = S)
    fs = op.forcing === nothing ? nothing : forcing_set_for(op.forcing, P.doc.prog, t, ref)
    return product!(P, out, u, p, t, w, fs)
end

# A plan written before the kind existed has no document: its products go
# through the Jacobian (spec/plan.md §6.6).
state_product!(op::PlannedOperator, out, u, p, t, w) =
    haskey(op.hvp, "vjp_u") ? _hvp!(op, "vjp_u", out, u, p, t, [(w, nothing)]) : vjp_u!(op, out, u, p, t, w)

function _hvp!(op::PlannedOperator, kind, out, u, p, t, pairs)
    H = get(op.hvp, kind, nothing)
    H === nothing && throw(UnsupportedError("operator $(op.name): the plan gives it no $kind product (spec/plan.md §6.6)"))
    S = shifted_product(op, kind, p)
    S === nothing || (H = first(S))
    fs = op.forcing === nothing ? nothing : forcing_set_for(op.forcing, H.doc.prog, t, H.fs)
    return hvp!(H, out, u, p, t, pairs, fs)
end
hess_u!(op::PlannedOperator, out, u, p, t, μ) = _hvp!(op, "hess_u", out, u, p, t, μ)
hess_p!(op::PlannedOperator, out, u, p, t, μ) = _hvp!(op, "hess_p", out, u, p, t, μ)
ft_vjp_u!(op::PlannedOperator, out, u, p, t, ν) = _hvp!(op, "ft_vjp_u", out, u, p, t, [(ν, 1.0)])
ft_vjp_p!(op::PlannedOperator, out, u, p, t, ν) = _hvp!(op, "ft_vjp_p", out, u, p, t, [(ν, 1.0)])

function rhs!(op::PlannedOperator, out, u, p, t)
    d = op.rhs
    return evaluate_kind(op, :rhs, u, p, t) do du
        @inbounds for i in op.writes
            out[i] += du[d.perm[i]]
        end
        out
    end
end

"""
    with_band_values(f, op, u, p, t, on_miss = nothing; only = nothing)

`f(vals)`, with `vals[k]` the value of the Jacobian document at band point
`op.points[k]` at `(u, p, t)`. The latest full band can be reused when
`(u, p, t)` matches bitwise and the forcing, held inputs and group match.
Calls at the vector of the same live parameter scope skip the parameter
comparison (D261).
The callback may read `vals` only for the duration of the call. A caller that
only needs a subset can supply `on_miss(du)` to read document slots directly
without gathering or caching the full band. With `only`, a leaf's points
`(k, row, col)`, `vals` holds the values at those `k` alone, and a later call
finds them only with the same list.
"""
function with_band_values(f, op::PlannedOperator, u, p, t, on_miss = nothing; only = nothing)
    if takes_duals(u, p, t)
        # Dual numbers (forward sensitivities): not cached.
        on_miss === nothing || return evaluate_kind(on_miss, op, :jac, u, p, t)
        vals = evaluate_kind(op, :jac, u, p, t) do du
            _band_gather!(Vector{eltype(du)}(), du, op.points, only)
        end
        return f(vals)
    end
    _check_f64(u, p)
    c, tt = band_cache(op.cache), Float64(t)
    fkey = op_forcing_key(op, tt)
    held = op.held === nothing ? nothing : current_held(op.held)
    group = get(task_local_storage(), :esi_group_cells, nothing)
    sc = scope_of(p)
    hit, res = lock(c.lock) do
        c.valid && c.t === tt && c.fkey == fkey && c.held === held && c.group === group && (c.only === nothing || c.only === only) &&
            _band_state_same(c.u, u, c.slots) && _band_params_same(c, sc, p) ? (true, f(c.vals)) : (false, nothing)
    end
    hit && return res
    on_miss === nothing || return evaluate_kind(on_miss, op, :jac, u, p, tt)
    # A miss gathers into the cache's own buffer and serves `f` from it under
    # the lock, as a hit does.
    return evaluate_kind(op, :jac, u, p, tt) do du
        lock(c.lock) do
            c.valid = false
            _band_gather!(c.vals, du, op.points, only)
            c.only = only
            c.slots = group === nothing ? nothing : _band_state_slots(op, p)
            _save_band_state!(c.u, u, c.slots)
            if sc === nothing
                resize!(c.p, length(p)) .= p
                c.pvalid, c.pscope = true, UInt64(0)
            else
                c.pvalid, c.pscope = false, sc.id
            end
            c.t, c.fkey, c.held, c.group, c.valid = tt, fkey, held, group, true
            f(c.vals)
        end
    end
end

# Match evaluate_kind's choice of document, including shifted switching inputs.
function _band_state_slots(op, p)
    sw = length(p) > op.nparams ? op_switching(op) : nothing
    d = sw === nothing || sw.jac === nothing ? op.jac : sw.jac.d
    gc = group_cell_program(d)
    return gc === nothing ? nothing : group_cell_slots(gc, d)
end

_save_band_state!(saved, u, ::Nothing) = resize!(saved, length(u)) .= u
function _save_band_state!(saved, u, slots)
    resize!(saved, length(slots))
    for (j, (_, i)) in enumerate(slots)
        saved[j] = i == 0 ? 0.0 : u[i]
    end
    return
end

_band_state_same(saved, u, ::Nothing) = bitwise_same(saved, u)
function _band_state_same(saved, u, slots)
    for (j, (_, i)) in enumerate(slots)
        i == 0 || saved[j] === u[i] || return false
    end
    return true
end

# Whether the band cache `c` holds the values at the parameters `p`: under the
# same live parameter scope, or by a bitwise comparison with its copy (D261).
_band_params_same(c::BandCache, sc, p) =
    (sc !== nothing && c.pscope == sc.id) || (c.pvalid && bitwise_same(c.p, p))

# The Jacobian document's values at the band points `pts`, behind a function
# barrier: `points` is a union field and the document's output abstractly
# typed, and an iteration over either boxes every point.
_band_gather!(vals, du, pts, only) = _band_gather!(vals, du, point_vector(pts), only)
function _band_gather!(vals::Vector, du::AbstractVector, pts::Vector{NTuple{3, Int}}, only::Vector{NTuple{3, Int}})
    resize!(vals, length(pts))
    for (k, _, _) in only
        vals[k] = du[pts[k][1]]
    end
    return vals
end
function _band_gather!(vals::Vector, du::AbstractVector, pts::Vector{NTuple{3, Int}}, ::Nothing)
    resize!(vals, length(pts))
    @inbounds for (k, (s, _, _)) in enumerate(pts)
        vals[k] = du[s]
    end
    return vals
end

# The points a leaf's call gathers: in a group its own alone, since gathering
# the operator's band for each group would read every cell's points once per
# cell; else `nothing`, all of them, which the operator's other calls share.
_group_points(pts) = get(task_local_storage(), :esi_group_cells, nothing) === nothing ? nothing : pts

"""Row offsets and band point indices in each row, in band order."""
function points_by_row(points, n)
    pts = point_vector(points)
    offsets = zeros(Int, n + 1)
    for (_, r, _) in pts
        offsets[r] += 1
    end
    # Convert exclusive ends to starts while filling each row backwards.
    offsets[1] += 1
    cumsum!(offsets, offsets)
    indices = Vector{Int}(undef, length(pts))
    for k in reverse(eachindex(pts))
        r = pts[k][2]
        offsets[r] -= 1
        indices[offsets[r]] = k
    end
    return offsets, indices
end

function row_points((offsets, indices), r)
    return view(indices, offsets[r]:(offsets[r + 1] - 1))
end

function jac!(op::PlannedOperator, out, u, p, t)
    return with_band_values(op, u, p, t) do vals
        for (k, (_, r, c)) in enumerate(op.points)
            addentry!(out, r, c, vals[k])
        end
        out
    end
end

function jvp_u!(op::PlannedOperator, out, u, p, t, v)
    pts = point_vector(op.points)
    return with_band_values(vals -> _band_jvp!(out, vals, pts, v, Val(false)), op, u, p, t)
end

function vjp_u!(op::PlannedOperator, out, u, p, t, w)
    pts = point_vector(op.points)
    return with_band_values(vals -> _band_vjp!(out, vals, pts, w, Val(false)), op, u, p, t)
end

# ---------------------------------------------------------------------------
# A leaf's view of its planned operators (spec/operator-interface.md §8.2)

"""
    LeafOperator

A [`PlannedOperator`](@ref) bound to a leaf's state ([`LeafState`](@ref)):
its calls take and return leaf-sized vectors. `writes` are leaf indices,
`points` the operator's band points whose column lies in the leaf, as `(k,
row, col)` with `k` the point's index in the operator's band points and the
leaf's row and column (an entry in a column outside the leaf's DOFs is
dropped, §8.3), and `structure` the leaf's storage (§8.3): its block size is
the number of the leaf's state variables. `background` is the model state of
the invocation it is bound to ([`with_background`](@ref)). `pool` holds the
model-sized buffers of concurrent calls and `scratch` those its vectors are
spread to, both shared by every invocation's binding.
"""
struct LeafOperator{O <: PlannedOperator, B <: AbstractVector} <: AbstractOperator
    op::O
    leaf::LeafState
    writes::Vector{Int}
    points::Union{Vector{NTuple{3, Int}}, DeferredPoints{3}}
    structure::Structure
    background::B
    pool::Vector{Vector{Float64}}
    lock::ReentrantLock
    scratch::ScratchVectors
end

opname(o::LeafOperator) = o.op.name
structure(o::LeafOperator) = o.structure
depends_on_t(o::LeafOperator) = o.op.depends_on_t
linear_in_u(o::LeafOperator) = o.op.linear_in_u
writes(o::LeafOperator, N) = o.writes
# Model-state DOFs, as the adjoint's check compares them with the leaf's (§1).
reads(o::LeafOperator, N) = reads(o.op, N)
ft_refused_on_rosenbrock(o::LeafOperator) = ft_refused_on_rosenbrock(o.op)
function provides(o::LeafOperator, call::Symbol)
    if call in (:jac, :jvp_u, :vjp_u) && split_jacobian(o.op)
        # The leaf state is the union of its operators' (possibly group-restricted)
        # writes. An operator therefore covers every leaf DOF exactly when
        # its writes have the same length as that union.
        return length(o.op.writes) == length(o.leaf.dofs)
    end
    call in (:ft, :vjp_p, :hess_u, :hess_p, :ft_vjp_u, :ft_vjp_p) && return provides(o.op, call)
    return has_jacobian(o.op) ? invoke(provides, Tuple{AbstractOperator, Symbol}, o, call) : call === :rhs
end
missing_parameter_column(o::LeafOperator, wrt_p) = missing_parameter_column(o.op, wrt_p)

"""
`op` bound to a leaf invocation that starts from the model state `u`
([`with_background`](@ref)), which it holds as its background (not a copy:
the leaf's `with_background` copies `u` once for all of its operators, or,
in a group of a grouped subcycle, binds `u` itself). The buffer pool is kept.
"""
function with_background(o::LeafOperator, u)
    return LeafOperator(o.op, o.leaf, o.writes, o.points, o.structure, u, o.pool, o.lock, o.scratch)
end

"""`f(full)`, with `full` the model state: the leaf's `x` at its DOFs, the background elsewhere. `f` reads `full` and does not keep it."""
function with_full_state(f, o::LeafOperator, x)
    if !(eltype(x) <: Float64 && eltype(o.background) <: Float64)
        # Dual numbers (forward sensitivities). A method that works on primal
        # values (Newton, W) passes a primal `x` during a replay with dual
        # numbers; the constants are then taken at their primal values too.
        # For a crossing rate only the step size moves, even with dual x.
        bg = eltype(o.background) <: ForwardDiff.Dual &&
            (!(eltype(x) <: ForwardDiff.Dual) || get(task_local_storage(), :esi_crossing_rate, false)) ?
            map(primal, o.background) : o.background
        full = similar(bg, promote_type(eltype(bg), eltype(x)))
        return f(place!(copyto!(full, bg), o.leaf.dofs, x))
    end
    if get(task_local_storage(), :esi_group_cells, nothing) !== nothing
        # A grouped subcycle runs its groups one after another (D196), or
        # each on its own copy of the state on a thread (D239), so a
        # group's call writes the leaf's `x` into the background for the
        # length of the call and puts back what was there, rather than
        # copying the whole model state for each call: the call sees the
        # same values, and only the leaf's DOFs are touched.
        bg, dofs = o.background, o.leaf.dofs
        saved = bg[dofs]
        try
            place!(bg, dofs, x)
            return f(bg)
        finally
            place!(bg, dofs, saved)
        end
    end
    pool, lk = o.pool, o.lock
    borrowed = lock(() -> isempty(pool) ? nothing : pop!(pool), lk)::Union{Nothing, Vector{Float64}}
    full = borrowed === nothing ? similar(o.background) : borrowed
    try
        place!(copyto!(full, o.background), o.leaf.dofs, x)
        return f(full)
    finally
        lock(() -> push!(pool, full), lk)
    end
end

switches(o::LeafOperator) = switches(o.op)
switch_zero_sides(o::LeafOperator) = switch_zero_sides(o.op)
switch_state_free(o::LeafOperator) = switch_state_free(o.op)
switching!(o::LeafOperator, out, x, p, t) = with_full_state(u -> switching!(o.op, out, u, p, t), o, x)

holds(o::LeafOperator) = holds(o.op)
unlocated_switching(o::LeafOperator) = unlocated_switching(o.op)
hold!(o::LeafOperator, x, p, t) = holds(o.op) ? with_full_state(u -> hold!(o.op, u, p, t), o, x) : nothing

function rhs!(o::LeafOperator, out, x, p, t)
    d = o.op.rhs
    return with_full_state(o, x) do u
        evaluate_kind(o.op, :rhs, u, p, t) do du
            @inbounds for (i, c) in zip(o.writes, o.op.writes)
                out[i] += du[d.perm[c]]
            end
            out
        end
    end
end

function jac!(o::LeafOperator, out, x, p, t)
    pts = point_vector(o.points)
    return with_full_state(o, x) do u
        with_band_values(vals -> _band_entries!(out, vals, pts), o.op, u, p, t; only = _group_points(pts))
    end
end

function jvp_u!(o::LeafOperator, out, x, p, t, v)
    pts = point_vector(o.points)
    return with_full_state(o, x) do u
        with_band_values(vals -> _band_jvp!(out, vals, pts, v, Val(true)), o.op, u, p, t; only = _group_points(pts))
    end
end

function ft!(o::LeafOperator, out, x, p, t)
    o.op.depends_on_t || return out
    op = o.op
    op.time === nothing && throw(UnsupportedError("operator $(op.name) depends on t and its plan gives it no time-derivative document (spec/plan.md §6.7)"))
    loc = o.leaf.loc
    return with_full_state(o, x) do u
        evaluate_kind(op, :time, u, p, t) do du
            @inbounds for (_, s, r) in op.time_points
                # A time band of a state outside the leaf adds nothing to the
                # leaf's f_t.
                loc[r] > 0 && (out[loc[r]] += du[s])
            end
            out
        end
    end
end

function vjp_u!(o::LeafOperator, out, x, p, t, w)
    pts = point_vector(o.points)
    return with_full_state(o, x) do u
        with_band_values(vals -> _band_vjp!(out, vals, pts, w, Val(true)), o.op, u, p, t; only = _group_points(pts))
    end
end

"""`vjp_p` of a leaf's operator: the leaf's cotangent `w` is spread to the model state, zero at the states the leaf does not advance."""
function vjp_p!(o::LeafOperator, out, x, p, t, w)
    return with_full_state(o, x) do u
        with_spread(wm -> vjp_p!(o.op, out, u, p, t, wm), o, w, length(u))
    end
end

# The band values a replayed step leaves for its adjoint (kept_steps.jl): the
# caches' own buffers change hands, so keeping them copies nothing. `_planned`
# (scope.jl) is the planned operator under a leaf's.

"""Forget the operators' band values, so that those [`take_bands!`](@ref) finds are the next step's."""
function clear_bands!(S::OperatorSum)
    for o in S.ops
        op = _planned(o)
        op === nothing && continue
        c = band_cache(op.cache)
        lock(() -> (c.valid = false), c.lock)
    end
    return nothing
end

"""
Move the band values the operators' caches hold into `bands`, with the point
they were evaluated at. A group's values cover its cells only, and are left.
"""
function take_bands!(bands, S::OperatorSum)
    for o in S.ops
        op = _planned(o)
        op === nothing && continue
        c = band_cache(op.cache)
        lock(c.lock) do
            c.valid && c.group === nothing || return
            p = if c.pvalid
                copy(c.p)
            else
                sc = current_param_scope()
                sc !== nothing && sc.id == c.pscope ? sc.p : return
            end
            push!(bands, (; op, c.slots, c.u, p, c.pvalid, c.t, c.fkey, c.held, c.vals, c.only))
            c.valid = false
            c.u, c.vals = Float64[], Float64[]
        end
    end
    return bands
end

"""
Give the operators' caches the values of `bands` back, for calls at the
parameters `p`. A call takes them only at the point they were evaluated at.
"""
function put_bands!(bands, p)
    sc = scope_of(p)
    for b in bands
        sc !== nothing && !bitwise_same(b.p, p) && continue
        c = band_cache(b.op.cache)
        lock(c.lock) do
            c.slots, c.u, c.vals, c.only = b.slots, b.u, b.vals, b.only
            if sc === nothing
                # Transfer the saved copy. A scope's shared vector must stay read-only.
                c.p = b.pvalid ? b.p : copy(b.p)
                c.pvalid, c.pscope = true, UInt64(0)
            else
                c.pvalid, c.pscope = false, sc.id
            end
            c.t, c.fkey, c.held = b.t, b.fkey, b.held
            c.group = get(task_local_storage(), :esi_group_cells, nothing)
            c.valid = true
        end
    end
    empty!(bands)
    return nothing
end

"""`f(vm)`, with `vm` the leaf-sized vector `v` spread to the model state's `N` DOFs, zero at the states the leaf does not advance. `f` does not keep it."""
with_spread(f, o::LeafOperator, v, N) = with_zeros(vm -> f(place!(vm, o.leaf.dofs, v)), o.scratch, N)

"""`f(pairs)`, with the vectors of the stage pairs `μ` spread as [`with_spread`](@ref) spreads one."""
function with_spread_pairs(f, o::LeafOperator, μ, N)
    return with_zeros(o.scratch, N, 2 * length(μ)) do vs
        f([(place!(vs[2i - 1], o.leaf.dofs, m), w isa Number ? w : place!(vs[2i], o.leaf.dofs, w)) for (i, (m, w)) in enumerate(μ)])
    end
end

function state_product!(o::LeafOperator, out, x, p, t, w)
    haskey(o.op.hvp, "vjp_u") || return vjp_u!(o, out, x, p, t, w)
    return with_full_state(o, x) do u
        N = length(u)
        with_spread(o, w, N) do wm
            with_zeros(o.scratch, N) do om
                state_product!(o.op, om, u, p, t, wm)
                @inbounds for (i, d) in enumerate(o.leaf.dofs)
                    out[i] += om[d]
                end
                out
            end
        end
    end
end

# The second-order calls of a leaf's operator: the leaf's vectors spread to
# the model state; a u-shaped output is read at the leaf's DOFs.
for (call, kind, ushaped, time) in (
        (:hess_u!, "hess_u", true, false), (:hess_p!, "hess_p", false, false),
        (:ft_vjp_u!, "ft_vjp_u", true, true), (:ft_vjp_p!, "ft_vjp_p", false, true),
    )
    @eval function $call(o::LeafOperator, out, x, p, t, μ)
        return with_full_state(o, x) do u
            N = length(u)
            spread = $time ? (g -> with_spread(νm -> g([(νm, 1.0)]), o, μ, N)) : (g -> with_spread_pairs(g, o, μ, N))
            spread() do pairs
                $ushaped || return _hvp!(o.op, $kind, out, u, p, t, pairs)
                with_zeros(o.scratch, N) do om
                    _hvp!(o.op, $kind, om, u, p, t, pairs)
                    @inbounds for (i, d) in enumerate(o.leaf.dofs)
                        out[i] += om[d]
                    end
                    out
                end
            end
        end
    end
end

forcing_boundary(o::LeafOperator, t) = forcing_boundary(o.op, t)
forcing_epochs(o::LeafOperator) = forcing_epochs(o.op)

binds_to_leaf(::PlannedOperator) = true

"""
    bind_planned_leaf(ops, prob, id; nown = length(ops), jac_indices = 1:nown, block_solver = nothing) -> (ops′, LeafState)

The planned operators `ops` of leaf `id` bound to the leaf's state, the
union of their `writes` in canonical order (spec/operator-interface.md §8.2).
The first `nown` are the leaf's own; the rest are its frozen operators
(D145). `jac_indices` identifies the operators whose Jacobian the method
forms. The leaf's storage is `block_diagonal` when every operator has a
`structure.block` of class `block_diagonal` (D224), every operator is
pointwise or `block_solver` names a block solver, and the leaf's state
variables are all arrays of one shape or all scalars: `ncells` that shape's cells (1 for
scalars), `n` the number of the leaf's state variables; otherwise `column`
when its own operators give it columns ([`column_structure`](@ref)), else
`dense` (§8.3). When `block_solver` names `block_lu` or `sparse_block_lu`,
the leaf needs `block_diagonal` or `cell_block` storage
([`cell_block_structure`](@ref), D179). With `interleave` (a Theta leaf of
one operator and the automatic solver), a leaf that would be `dense`, or
whose operator is not pointwise and that is not `column`, is `block_diagonal` over the blocks its
Jacobian's points leave independent, when there are two or more
([`interleaved_blocks`](@ref)), as Rust's leaf is.
"""
function bind_planned_leaf(ops, prob, id; nown = length(ops), jac_indices = 1:nown, block_solver = nothing, interleave = false)
    all(o -> o isa PlannedOperator, ops) ||
        throw(ConfigError("leaf $id mixes operators a plan supplies with others"))
    leaf = leaf_state(ops, prob.N, id)
    loc = leaf.loc
    L = first(ops).layout
    # A leaf restricted to a group of a subcycle (D196) holds some elements
    # of its variables: a variable is the leaf's when any of its DOFs is.
    held = dofs_by_variable(L, leaf.dofs)
    # An operator with a block but a column or stencil locality (D224) keeps
    # its column storage unless a block solver asks for the blocks: a
    # `banded` leaf of such operators factors its columns as before.
    st = if all(o -> o.blockable, ops) && (block_solver !== nothing || all(o -> o.class == "pointwise", ops))
        block_structure(L, held, leaf.dofs)
    else
        column_structure(ops[1:nown], ops[jac_indices], L, loc, length(leaf.dofs))
    end
    # A column leaf keeps its banded storage (a split leaf factors it banded).
    if interleave && length(ops) == 1 && !(st isa ColumnStructure) && (st isa DenseStructure || only(ops).class != "pointwise")
        ib = interleaved_blocks(only(ops), loc, leaf.dofs)
        ib === nothing || (st = ib)
    end
    if block_solver !== nothing && !(st isa BlockDiagonalStructure)
        cb = cell_block_structure(ops[jac_indices], L, loc, held, leaf.dofs)
        cb isa CellBlockStructure || throw(
            ConfigError("leaf $id: $block_solver needs block_diagonal or cell_block storage (operator-interface.md §8.3): $cb")
        )
        st = cb
        if block_solver == "static_block_lu"
            # One pattern for every block, the cell innermost (spec/methods.md §4.2).
            st = same_blocks(cb)
            st === nothing && throw(
                ConfigError("leaf $id: static_block_lu on cell_block storage needs every state of the leaf to hold the cell axes as its first axes, and every block the same elements (spec/methods.md §4.2)")
            )
        end
    end
    bg = prob.u0
    bound = map(ops) do o
        # A restricted operator's points in another group's rows are dropped.
        project() = leaf_points(o, loc, leaf.dofs)
        pts = o.points isa DeferredPoints ? DeferredPoints{3}(project) : project()
        LeafOperator(o, leaf, loc[o.writes], pts, st, bg, Vector{Float64}[], ReentrantLock(), ScratchVectors())
    end
    return AbstractOperator[bound...], leaf
end

"""
    dofs_by_variable(L, dofs) -> Vector{Tuple{String, UnitRange{Int}}}

The state variables of layout `L` that hold any of the model DOFs `dofs`
(ascending), in name order, each with the positions in `dofs` of its own. The
cost depends on `dofs` and the number of variables, not on their extents: a
leaf restricted to a group (D196) is bound once per group.
"""
function dofs_by_variable(L::DofLayout, dofs)
    out = Tuple{String, UnitRange{Int}}[]
    for x in sort!(collect(keys(L.offset)))
        r = _var_dofs(L, x)
        at = searchsortedfirst(dofs, first(r)):searchsortedlast(dofs, last(r))
        isempty(at) || push!(out, (x, at))
    end
    return out
end

"""
    leaf_points(op, loc, dofs) -> Vector{NTuple{3, Int}}

The Jacobian points of the planned operator `op` between two DOFs of a leaf,
as `(k, row, col)`: `k` the point's index in the operator's points, ascending,
and the leaf's row and column. `dofs` are the leaf's model DOFs, ascending,
and `loc` the leaf index of each model DOF, 0 outside the leaf. A leaf that
holds a small part of the model reads the points in its own rows only.
"""
leaf_points(op::PlannedOperator, loc, dofs) = _leaf_points(op, point_vector(op.points), loc, dofs)
function _leaf_points(op, pts::Vector{NTuple{3, Int}}, loc, dofs)
    # Row lookup also costs a sort into band order. Estimate its logarithmic
    # factor from the leaf size for a fixed number of bands per row.
    row_cost = max(2, ndigits(length(dofs); base = 2))
    ks = leaf_point_indices(op, pts, loc, dofs; row_cost)
    out = NTuple{3, Int}[]
    for k in ks
        _, r, c = pts[k]
        lr = loc[r]
        lr > 0 || continue
        lc = loc[c]
        lc > 0 && push!(out, (k, lr, lc))
    end
    return ks isa AbstractUnitRange ? out : sort!(out)
end

# Storage checks can visit the candidate points without collecting or sorting them.
function leaf_point_indices(op, pts, loc, dofs; row_cost = 2)
    if row_cost * length(dofs) >= length(loc) || length(dofs) >= length(pts)
        return eachindex(pts)
    end
    by_row = resolve(op.by_row)
    return (k for r in dofs for k in row_points(by_row, r))
end

"""
    interleaved_blocks(loc, points, n) -> BlockDiagonalStructure or nothing

The finest `block_diagonal` storage of a leaf of `n` DOFs (`loc` the leaf
index of each model DOF, 0 outside the leaf) that holds every Jacobian point
`(_, row, col)` of `points` between two of the leaf's DOFs: in species-major
storage leaf DOF `i` is in block `(i - 1) % ncells`, so `ncells` is the
greatest common divisor of `n` and of every such point's distance
`|loc[row] - loc[col]|`. `nothing` when that is 1. A point into a DOF outside
the leaf (a state the leaf holds, as a split fast stage holds the states
its operator reads but does not write) does not enter the leaf's matrix.
The rule is Rust's (`interleaved_blocks`, schedule.rs). For an implicit split
fast stage whose own-column bands (`split_jacobian`, spec/plan.md §6.2)
couple only the levels of a column, the blocks are the columns.
"""
function interleaved_blocks(loc, points, n)
    nblocks = n
    for (_, r, c) in points
        (loc[r] > 0 && loc[c] > 0) || continue
        nblocks = gcd(nblocks, abs(loc[r] - loc[c]))
        nblocks == 1 && return nothing
    end
    return nblocks > 1 ? BlockDiagonalStructure(nblocks, n ÷ nblocks) : nothing
end

"""
[`interleaved_blocks`](@ref) of a leaf of the model DOFs `dofs` for its one
operator `op`, reading the points in the leaf's own rows ([`leaf_points`](@ref)).
"""
function interleaved_blocks(op::PlannedOperator, loc, dofs)
    points = point_vector(op.points)
    ks = leaf_point_indices(op, points, loc, dofs)
    return interleaved_blocks(loc, (points[k] for k in ks), length(dofs))
end

"""
    cell_block_structure(jac_ops, L, loc, held, dofs) -> CellBlockStructure or String

The `cell_block` storage (spec/operator-interface.md §4, §8.3, D179) of a
leaf of the model DOFs `dofs` with the state variables `held`
([`dofs_by_variable`](@ref); `loc` the leaf index of each model DOF, 0
outside the leaf), or why it has none. Every operator of
`jac_ops`, those whose Jacobian the method forms, is pointwise with
`structure.block`; those of `cell_block` class name the same cell axes, and
there is at least one; every state variable of the leaf is whole and holds
each cell axis at exactly one dimension, with the same extents. One block per
cell, in column-major order of the cell axes, holding the leaf's DOFs in that
cell in leaf order. A band point of `jac_ops` that joins two cells is an
error of the implementation, and is named with the operator and the two
cell blocks.

A leaf reads the states' shapes and resolves deferred Jacobian band points
for this storage when its solver is `block_lu` or `sparse_block_lu`.
"""
function cell_block_structure(jac_ops, L::DofLayout, loc, held, dofs)
    isempty(jac_ops) && return "the method forms no operator's Jacobian"
    axes = nothing
    for o in jac_ops
        (o isa PlannedOperator && o.cellblock !== nothing) || return "operator $(opname(o)) has no structure.block (its Jacobian couples cells, or the plan gives no block)"
        a = first(o.cellblock)
        isempty(a) && continue
        axes === nothing && (axes = a)
        axes == a || return "operator $(opname(o))'s cell axes $a are not $axes"
    end
    axes === nothing && return "no operator has a cell_block structure"
    shapes = state_shapes(last(first(jac_ops).cellblock))
    why = "a state variable of the leaf is not whole or does not hold each cell axis $axes at one dimension with the same extents"
    n = length(dofs)
    cell = zeros(Int, n)
    cext = nothing
    # A leaf restricted to a group (D196) holds some of a variable's elements;
    # each is put in its cell's block. Only the leaf's own elements are read.
    for (x, own) in held
        o0, ext = L.offset[x], L.extents[x]
        sh = shapes[x]
        at = Int[]
        for a in axes
            ds = findall(==(a), sh)
            length(ds) == 1 || return why
            push!(at, only(ds))
        end
        e = ext[at]
        cext === nothing && (cext = e)
        cext == e || return why
        view(cell, own) .= 1
        for (i, d) in enumerate(at)
            before = prod(ext[1:(d - 1)]; init = 1)     # elements per index of the axis
            stride = prod(e[1:(i - 1)]; init = 1)       # cells per index of the axis
            for q in own
                cell[q] += (dofs[q] - o0 - 1) ÷ before % ext[d] * stride
            end
        end
    end
    any(==(0), cell) && return why
    blocks = cell_blocks(cell, sort!(unique(cell)))
    s = cell_block_layout(n, blocks)
    s isa CellBlockStructure || return s
    for o in jac_ops
        pts = point_vector(o.points)
        # Row order may differ from band order. Report the first bad band point.
        bad = nothing
        for k in leaf_point_indices(o, pts, loc, dofs)
            _, row, col = pts[k]
            r, c = loc[row], loc[col]
            (r > 0 && c > 0) || continue
            kr, kc = first(s.of[r]), first(s.of[c])
            if kr != kc && (bad === nothing || k < first(bad))
                bad = (k, r, c, kr, kc)
            end
        end
        if bad !== nothing
            _, r, c, kr, kc = bad
            return "operator $(opname(o)): entry ($r, $c) couples cell blocks $kr and $kc"
        end
    end
    return s
end

"""
The blocks of `s` as `block_diagonal` storage of their elements, leaf DOF `i`
(from 0) in block `i % ncells`, or `nothing` when they are not laid out so.
"""
function same_blocks(s::CellBlockStructure)
    nc, n = length(s.blocks), length(first(s.blocks))
    strided(c, b) = length(b) == n && all(k -> b[k] == (k - 1) * nc + c, 1:n)
    return all(c -> strided(c, s.blocks[c]), 1:nc) ? BlockDiagonalStructure(nc, n) : nothing
end

function cell_blocks(cell, ids)
    index = Dict(c => i for (i, c) in enumerate(ids))
    blocks = [Int[] for _ in eachindex(ids)]
    for (d, c) in enumerate(cell)
        push!(blocks[index[c]], d)
    end
    return blocks
end

"""
The `column` storage (spec/operator-interface.md §4, §8.3, D131, D153, D191)
of a leaf of `n` DOFs whose own (not frozen) planned operators are `ops`
(`loc` the leaf index of each model DOF, 0 outside the leaf), or
`DenseStructure()` when it has none. Its columns hold the states `ops` write:
some operator has `structure.column`, all of those name one axis, each of
those states is whole, holds the axis or a face set of it at one dimension at
most, and has the same horizontal index sets and extents, and one of them
holds the axis. A state with levels is in the columns' bands, its other axes
inside each level; one without is in the columns' borders. The leaf's other
DOFs, which only its frozen operators write (D145), are decoupled. The
half-bandwidths are the largest distances below and above the diagonal, in
the layout's local indices (level-major, variable-major, or element-major,
D230 and D268), of the band points of `jac_ops`, the operators whose
Jacobian the method forms, inside the bands. Their points from a
column's row into a decoupled DOF are the couplings. A point that couples two
columns gives `DenseStructure()` (that leaf cannot be `banded`).
"""
function column_structure(ops, jac_ops, L::DofLayout, loc, n)
    cols = [o.column for o in ops if o.column !== nothing]
    isempty(cols) && return DenseStructure()
    axis, dims = first(cols)
    all(c -> first(c) == axis, cols) || return DenseStructure()
    own = falses(length(loc))
    for o in ops
        own[o.writes] .= true
    end
    vars = ColumnVar[]
    horizontal = nothing
    levels = false
    for x in keys(L.offset)
        o0, ext = L.offset[x], L.extents[x]
        r = (o0 + 1):(o0 + prod(ext; init = 1))
        any(own[r]) || continue
        (all(own[r]) && haskey(dims, x)) || return DenseStructure()
        roles, h = dims[x]
        horizontal === nothing && (horizontal = h)
        horizontal == h || return DenseStructure()
        levels |= any(d -> d[2] === :vertical, roles)
        push!(vars, ColumnVar(loc[o0 + 1] - 1, roles))
    end
    (horizontal === nothing || !levels) && return DenseStructure()
    sort!(vars; by = v -> v.start)
    entries = Tuple{Int, Int}[]
    for o in jac_ops
        o.class in ("pointwise", "column") || continue
        for (_, r, c) in o.points
            (loc[r] > 0 && loc[c] > 0) && push!(entries, (loc[r] - 1, loc[c] - 1))
        end
    end
    s = column_layout(n, prod((e for (_, e) in horizontal); init = 1), vars, entries)
    return s isa ColumnStructure ? s : DenseStructure()
end

# ---------------------------------------------------------------------------
# The plan's problem

"""Operator names a resolved schedule node and its descendants advance (`leaf`, `coupled` and `frozen` entries)."""
function schedule_operators(node, acc = String[])
    for k in ("leaf", "coupled", "solve")
        haskey(node, k) && append!(acc, node[k] isa AbstractString ? [node[k]] : node[k])
    end
    body = get(node, "split_explicit", nothing)
    if body !== nothing
        for part in SPLIT_OPERATOR_PARTS
            append!(acc, split_names(body, part))
        end
        append!(acc, (e["op"] for e in split_after(body)))
        append!(acc, split_names(body, "frozen_first"))
    end
    for f in get(body === nothing ? node : body, "frozen", Any[])
        push!(acc, frozen_name(f))
    end
    for k in ("sequence", "strang"), c in get(node, k, Any[])
        schedule_operators(c, acc)
    end
    for k in ("subcycle", "every")
        haskey(node, k) && schedule_operators(node[k], acc)
    end
    return unique!(acc)
end

"""
The canonical layout (spec/plan.md §4) of a built right-hand-side document:
its states sorted by code point, each array's cells column-major, with the
extents its program's state layout gives.
"""
function canonical_layout(d::PlanDocument; skip = String[])
    blocks = EarthSciAST.state_layout(d.prog)
    ext = Dict{String, Vector{Int}}(b.name => collect(Int, b.shape) for b in blocks if !(String(b.name) in skip))
    return DofLayout(ext)
end

"""
    PlanProblem

What a run of a plan needs besides its schedule: the problem (a
[`ToyProblem`](@ref) container holding the planned operators, the canonical
initial state and the model's parameters), the parsed `plan.json`, the
canonical layout, and the shapes of arrays in the parameter vector.
"""
struct PlanProblem
    prob::ToyProblem
    plan::AbstractDict
    layout::DofLayout
    forcing::Union{Nothing, ForcingRuntime}
    array_extents::Dict{String, Vector{Int}}
    baked_defaults::Dict{String, Float64}
    pending_baked_defaults::Vector{Tuple{PlanDocument, Set{String}}}
    # How the plan's Problems were built: the run's pass switches and what
    # the passes did ([`pass_summary`](@ref), D249).
    builds::PassBuilds
    # The plan's kept observeds (spec/plan.md §6.12), or `nothing`.
    kept::Union{Nothing, KeptValues}
    # The array parameters held apart from the parameter vector (D218).
    arrays::ArrayStore
    # Each solved operator's invariant document (spec/plan.md §6.13), or `nothing`.
    invariants::Union{Nothing, Dict{String, InvariantDoc}}
    # The slot selection to reuse when a served request rebuilds its ICs.
    array_slots::Union{Bool, ArraySlotNames}
end

pass_summary(pp::PlanProblem) = pass_summary(pp.builds)
pass_builds(pp::PlanProblem) = pass_builds(pp.builds)

"""Record scalar served parameters that a document's runtime kernel bakes into its build (D229)."""
function record_baked_defaults!(baked, d, candidates, classes)
    for name in candidates
        get(classes, name, nothing) in (:structural, :const_folded) || continue
        default = get(d.baked, name, nothing)
        default === nothing && continue
        v = get!(baked, name, default)
        v === default ||
            throw(ConfigError("parameter $name is baked with conflicting defaults $v and $default in the plan's documents"))
    end
    return nothing
end

"""Resolve and cache the pending document classifications for a changed scalar (or all of them for default validation)."""
function resolve_baked_defaults!(baked, pending, tspan, name = nothing)
    for i in reverse(eachindex(pending))
        d, candidates = pending[i]
        (name === nothing || name in candidates) || continue
        input, u0 = without_ic(d.flat, d.prob; source = d.source)
        prob = build_problem(
            d.builds, input, tspan; fill = NaN, u0, compiler = :native,
            program_build = true, runtime_array_parameters = true,
            label = plan_relpath(d.path) * " (baked parameters)", projection_prepared = d.projection_prepared
        )
        record_baked_defaults!(baked, d, candidates, EarthSciAST.parameter_classes(prob))
        deleteat!(pending, i)
    end
    return nothing
end

function increment_parameters(node, out = Set{String}())
    for binding in get(node, "uses_increment", Any[])
        union!(out, keys(binding["states"]))
    end
    for kind in ("sequence", "strang"), child in get(node, kind, Any[])
        increment_parameters(child, out)
    end
    for kind in ("subcycle", "every")
        haskey(node, kind) && increment_parameters(node[kind], out)
    end
    return out
end

"""
The top-level entries of a plan this runtime knows (spec/plan.md §3), in
code-point order. A plan with another one is refused (D305): what the entry
asks for would otherwise be left out without a word.
"""
const PLAN_ENTRIES = (
    "backend",
    "checkpoint_schedule",
    "derived",
    "esm_integrator",
    "forcing",
    "gradient_output",
    "handed",
    "initial_condition",
    "inputs",
    "kept",
    "lifts",
    "operators",
    "output",
    "partition",
    "precision",
    "restart",
    "schedule",
    "step",
    "time",
    "validation",
)

"""
Refuses a plan of another spec version, then one with a top-level entry this
runtime does not know, naming the first in code-point order.
"""
function check_plan_entries(plan)
    plan isa AbstractDict || throw(ConfigError("plan.json is not a JSON object"))
    version = VersionNumber(get(plan, "esm_integrator", "0"))
    (version == SPEC_VERSION || (version == LIFTS_VERSION && haskey(plan, "lifts"))) ||
        throw(ConfigError("plan is for spec $(get(plan, "esm_integrator", "(none)")); this implementation implements $SPEC_VERSION"))
    unknown = sort!([String(k) for k in keys(plan) if !(k in PLAN_ENTRIES)])
    isempty(unknown) ||
        throw(ConfigError("plan_entry_unknown: plan.json has the top-level entry `$(first(unknown))`, which this runtime does not know"))
    haskey(plan, "lifts") &&
        throw(UnsupportedError("the plan holds one cell of a recorded lift (spec/plan.md §7.8), which this runtime does not run yet (EarthSciML/EarthSciIntegrator#377); the written form (`lifts: \"written\"`) runs"))
    return nothing
end

"""
    plan_problem(dir; cache = nothing, threads = 1, eager_jacobians = false, fields = String[], adjoint = nothing, array_parameters = false, passes = nothing) -> PlanProblem

Build every operator the resolved schedule of the plan in `dir` names, from
its entry `operators.<name>` and its documents `derived/<name>.rhs.esm` and
`derived/<name>.jacobian.esm` (spec/operator-interface.md §8). A derived
document whose bytes do not hash to the plan's `derived` entry is refused:
the plan is stale. For eligible global explicit Runge–Kutta operators,
Jacobian source is checked at setup and native compilation is deferred until
first use. Set `eager_jacobians = true` to validate native Jacobian builds
during setup. `cache`, a dictionary, reuses eagerly built documents across
plans with the same effective worker budget. `threads` bounds the workers of
every whole-domain document workspace (the right-hand side, Jacobian,
time-derivative, switching and adjoint-product documents) when EarthSciAST
supports threaded workspaces. Otherwise the effective budget is one.

A plan with `forcing` reads data (§8.4): its model, at `model` (default: its
`inputs.model.path` relative to `dir`) and checked against the plan's hash,
gives the providers, through EarthSciAST's `providers_from_document` with
EarthSciIO's cache under `cache_root` (default `dir/data-cache`) and the
source-name-to-URL-template map `url_overrides`. These three are run-time
options, in neither the run config nor the plan. Array inputs are selected by
`fields` and by the `fields:` patterns in `adjoint.wrt`, using the plan's
`output.adjoint` when the caller supplies no adjoint. `array_parameters =
true` selects every array parameter a derived document reads that is not
data-fed: a run of the loaded plan may then set any of them (D218,
[`serve_plan`](@ref)). A collection of names selects those only (D265): every
other array parameter is baked into the documents, and a name no document
declares as a shaped parameter with a value and no `update` is refused.
The names form requires an EarthSciAST build that includes EarthSciAST#1103.

`passes` switches EarthSciAST's optimization passes for every Problem and
program built from the plan (spec/operator-interface.md §8.1, D249): a
dictionary or named tuple of `name => Bool`, a vector of pairs, or the text
`"cadence_tiers=off"`, by this binding's names
(`EarthSciAST.optimization_passes()`). Like the three above it is a run-time
option. A backend pass changes no result; a document pass that may change the
last bits, switched from its default, makes the run a measuring run
([`pass_summary`](@ref) says so). Before anything is built, the load refuses
a name EarthSciAST does not know, a pass of a backend the plan's programs are
not built by, and a pass of the planner (`kept_observeds`), which the run
config switches ([`pass_switches`](@ref)). [`pass_builds`](@ref) gives each
build's pass records.
"""
function plan_problem(dir::AbstractString; kwargs...)
    plan = JSON.parsefile(joinpath(dir, "plan.json"))
    check_plan_entries(plan)
    # The plan's kept observeds (spec/plan.md §6.12): every document bound
    # while the plan loads reads them from one evaluator.
    kv = haskey(plan, "kept") ? KeptValues(plan["kept"]) : nothing
    # §6.13 (D251): each solved operator's invariant document, which its
    # residual and frozen residual documents read while the plan loads.
    invs = Dict{String, InvariantDoc}(
        String(o) => InvariantDoc(o, e["invariant"]) for (o, e) in plan["operators"] if e isa AbstractDict && haskey(e, "invariant")
    )
    # Bind documents against the same store that will hold served arrays.
    return with_plan_inputs(() -> build_plan_problem(dir, plan, kv; kwargs...), kv, ArrayStore(), invs)
end

function plan_problem(dir::AbstractString, plan::AbstractDict, kv::Union{Nothing, KeptValues}; kwargs...)
    check_plan_entries(plan)
    return build_plan_problem(dir, plan, kv; kwargs...)
end

function build_plan_problem(
        dir::AbstractString, plan::AbstractDict, kv::Union{Nothing, KeptValues}; cache::Union{Nothing, AbstractDict} = nothing,
        model::Union{Nothing, AbstractString} = nothing,
        cache_root::Union{Nothing, AbstractString} = nothing, url_overrides::AbstractDict = Dict{String, String}(),
        threads::Integer = 1, eager_jacobians::Bool = false, fields::AbstractVector{<:AbstractString} = String[],
        adjoint = nothing, array_parameters = false, passes = nothing, initial_fill = NaN
    )
    threads >= 1 || throw(ConfigError("threads = $threads: at least one executor thread"))
    builds = PassBuilds(passes)
    doc_workers = hasmethod(EarthSciAST.rhs_workspace, Tuple{EarthSciAST.RhsProgram, Int}) ?
        Int(min(threads, Threads.nthreads())) : 1
    tspan = (Float64(plan["time"]["start"]), Float64(plan["time"]["end"]))
    # §7.5 (D307): the first by node, then role.
    for (node, roles) in sort!(collect(plan["precision"]); by = first), (role, v) in sort!(collect(roles); by = first)
        v == "f64" || throw(UnsupportedError("precision $role = $v on node $node: plans are executed in f64 only in this stage"))
    end
    schedule = plan["schedule"]
    increments = increment_parameters(schedule)
    !isempty(increments) && haskey(plan, "checkpoint_schedule") &&
        throw(UnsupportedError("the adjoint through uses_increment is not implemented"))
    adjoint = plan_adjoint(plan, adjoint)
    # Derivatives evaluate each document's own problem, which does not read
    # the kept document's values (the planner keeps none with `adjoint`).
    adjoint !== nothing && kv !== nothing &&
        throw(UnsupportedError("derivatives of a plan with kept observeds (spec/plan.md §6.12): plan it with passes.kept_observeds = false"))
    # §6.14 (D262): the handed-on observeds' spans, and per reader document
    # its handed states `(span, value, name)`.
    hspans = parse_handed(plan)
    adjoint !== nothing && !isempty(hspans) &&
        throw(UnsupportedError("derivatives of a plan that hands observeds on (its pass handed_observeds, spec/plan.md §6.14): plan it with passes.handed_observeds = false"))
    handed_readers = Dict{String, Vector{Tuple{Int, Int, String}}}()
    for (key, h) in enumerate(hspans)
        get(get(plan["derived"], h.document, Dict()), "kind", nothing) == "handed" ||
            throw(ConfigError("plan.json: the handed document $(h.document) is not in derived with kind handed"))
        for (path, states) in h.readers, (q, i) in states
            push!(get!(handed_readers, path, Tuple{Int, Int, String}[]), (key, i, q))
        end
    end
    handed_names(d) = String[q for (_, _, q) in get(handed_readers, "derived/" * basename(d.path), ())]
    bound_readers = Dict{String, PlanDocument}()
    function bind_handed(d, opname)
        rel = "derived/" * basename(d.path)
        haskey(handed_readers, rel) || return d
        r = with_handed(d, handed_readers[rel], opname)
        bound_readers[rel] = r
        return r
    end
    wrt = adjoint === nothing ? String[] : adjoint["wrt"]
    field_patterns = [_glob(w[8:end]) for w in wrt if startswith(w, "fields:")]
    # Array parameters read from run-time slots (D218): the increments, the
    # gridded fields the run differentiates (M4), and every one when a run of
    # the loaded plan may set them (D218).
    # The host's names of the array parameters its runs set (D265), or
    # `nothing` when it names none (`true`: every one; `false`: none).
    served = array_parameters isa Bool ? nothing : Set{String}(String(x) for x in array_parameters)
    if served !== nothing && !NAMED_ARRAY_SLOTS
        throw(UnsupportedError("named array_parameters requires EarthSciAST with named runtime_array_parameters support (EarthSciAST#1103)"))
    end
    serving = served !== nothing || array_parameters === true
    arrays = serving || !isempty(increments) || !isempty(fields) || !isempty(field_patterns)
    # What each document is given as EarthSciAST's `runtime_array_parameters`.
    slots = served === nothing ? arrays :
        ArraySlotNames(union(served, increments, Set{String}(String.(fields))), field_patterns)
    names = schedule_operators(schedule)
    # A plan with no right-hand-side or residual document has the state
    # document instead (spec/plan.md §6.11, D226).
    isempty(names) && !haskey(plan["derived"], STATE_DOCUMENT) &&
        throw(ConfigError("the plan's schedule advances no operator and the plan has no state document"))
    function checked_rel(rel, what)
        entry = get(plan["derived"], rel, nothing)
        entry === nothing && throw(ConfigError("$what: the plan lists no derived document $rel"))
        path = joinpath(dir, rel)
        isfile(path) || throw(ConfigError("$what: $rel is missing from the plan directory"))
        bytes = read(path)
        h = bytes2hex(sha256(bytes))
        h == entry["sha256"] || throw(ConfigError("$what: $rel does not match the plan's hash (the plan is stale)"))
        return path, h, bytes
    end
    checked_path(op, kind) = checked_rel("derived/$op.$kind.esm", "operator '$op'")
    # D269: a reader of invariant observeds declares them as states; one that
    # names the former data source was written by an older planner, and its
    # values would never be filled.
    for (o, e) in plan["operators"]
        (e isa AbstractDict && haskey(e, "invariant")) || continue
        for kind in ("residual", "frozen_residual")
            rel = "derived/$o.$kind.esm"
            haskey(plan["derived"], rel) || continue
            occursin("\"esm_integrator_invariant\"", String(last(checked_rel(rel, "operator '$o'")))) && throw(
                ConfigError("$rel reads its invariant observeds from the data source esm_integrator_invariant: the plan was written by an older planner (before D269) and has to be planned again")
            )
        end
    end
    # Each derived document or observeds-only selection is built once (§8.1).
    function build_doc(op, kind, observeds_only)
        path, h, bytes = checked_path(op, kind)
        workers = doc_workers
        entry = get(plan["operators"], op, nothing)
        observeds_only = observeds_only ||
            (kind == "frozen_residual" && get(entry, "frozen_gives_residual", false) === true && haskey(entry, "forcing"))
        state_fill = kind in ("rhs", "residual") ? initial_fill : NaN
        function build()
            json = String(bytes)
            observeds_only || return build_plan_document(
                path, op, tspan; builds, json, arrays = slots, threads = workers, initial_fill = state_fill
            )
            # The selection is made after flattening, and projection pushdown
            # rewrites a document before it is flattened. With the pass on,
            # the document is built from its source with the selection made
            # after EarthSciAST flattens it (`select_flat`), so the pass and
            # its records are EarthSciAST's.
            pushdown = get(builds.switches, "projection_pushdown", false)
            if pushdown && SELECT_FLAT
                parsed = with_plan_document_error(path, op) do
                    file = EarthSciAST.load_string(json; base_path = dirname(abspath(path)))
                    SelectedSource(file, frozen_observeds_flat), nothing
                end
                return build_plan_document(path, op, tspan; builds, parsed, arrays = slots, threads = workers)
            end
            # An EarthSciAST without `select_flat` (0.21.1): the runtime
            # applies the document pass before flattening and selecting the
            # frozen terms, and the selected system then only needs lowering.
            flat, projection_fired = with_plan_document_error(path, op) do
                base = dirname(abspath(path))
                file = EarthSciAST.load_string(json; base_path = base)
                projection_fired = nothing
                if pushdown
                    file, rewritten = EarthSciAST._pushdown_input(file, nothing, Dict{String, Int}(), base)
                    projection_fired = rewritten !== nothing
                end
                frozen_observeds_flat(EarthSciAST.flatten(file)), projection_fired
            end
            return build_plan_document(path, op, tspan; builds, parsed = (nothing, flat), arrays = slots, threads = workers, projection_fired)
        end
        cache === nothing && return build()
        # A derived document is self-contained (spec/plan.md §6.1: no data
        # sources, function tables or other files), so its bytes and the
        # interval determine its build. Reuse it, under this plan's path, if
        # its workspaces also have the same worker budget.
        # Built with other pass switches, it is another build (D249).
        key = h * _arrays_key(slots)
        workers > 1 && (key *= ":threads=$workers")
        observeds_only && (key *= ":observeds_only")
        state_fill === NaN || (key *= ":initial_fill=" * bitstring(state_fill))
        isempty(builds.switches) || (key *= ":passes=" * pass_switch_text(builds.switches))
        d = get!(build, cache, (key, tspan))
        # Built for another plan with the same switches: its passes count
        # among this plan's documents too.
        for (label, x) in d.load_builds
            note_build!(builds, label, x)
        end
        return _with(d; path, builds)
    end
    docs = Dict{Tuple{String, String, Bool}, PlanDocument}()
    doc(op, kind, observeds_only = false) =
        get!(() -> build_doc(op, kind, observeds_only), docs, (String(op), String(kind), observeds_only))
    read_docjson(op, kind) = JSON.parsefile(joinpath(dir, "derived/$op.$kind.esm"))
    # Only an adaptive leaf locates switching surfaces (spec/methods.md §16.1).
    locating = adaptive_operators(schedule)
    function discover_rhs(n)
        _, _, bytes = checked_path(n, "rhs")
        src = String(bytes)
        rhsjson = JSON.parse(src)
        found = n in locating ? discover(rhsjson) : Site[]
        return rhsjson, found, isempty(found) ? nothing : src
    end
    # An algebraic operator's first document is its residual document
    # (spec/plan.md §6.4), evaluated as a right-hand side.
    first_kind(n) = get(plan["operators"][n], "kind", "rhs") == "algebraic" ? "residual" : "rhs"
    # A frozen operator or an explicitly advanced split operator can omit
    # its Jacobian. Implicit split operators may provide only the own-state bands.
    root = build_snode(schedule, "root", "/schedule", false)
    block_steps = Set{String}()
    for node in allnodes(root)
        if node.kind == "solve" && get(node.spec["method"], "step_scope", "") == "block"
            push!(block_steps, node.spec["solve"])
        elseif node.kind == "coupled"
            init = get(node.spec, "initialize", nothing)
            init === nothing && continue
            get(init, "step_scope", "") == "block" || continue
            ls = get(init, "linsolve", nothing)
            ls isa AbstractDict && (haskey(ls, "block_lu") || haskey(ls, "sparse_block_lu")) || continue
            alg = filter(n -> first_kind(n) == "residual", leaf_ops(node))
            length(alg) == 1 && push!(block_steps, only(alg))
        end
    end
    fonly = frozen_only(root)
    evaluated = evaluated_documents(root)
    split_only, implicit_split = split_jacobian_uses(
        root, name -> begin
            entry = plan["operators"][name]
            has_own_jacobian_column(entry["writes"], entry["structure"])
        end
    )
    rhs = Dict(n => doc(n, first_kind(n)) for n in names)
    # A cached plan promises to populate the caller's document cache eagerly.
    candidates = !eager_jacobians && cache === nothing && !arrays ? explicit_jacobian_candidates(root) : Set{String}()
    deferred = Dict{String, Any}()
    # The deferral check also discovers switching sites. Keep the verified
    # RHS source for switching builds and reuse the discovery at binding.
    early_switching = Dict{String, Tuple{Nothing, Vector{Site}, Union{String, Nothing}}}()
    function jacdoc(n)
        entry = plan["operators"][n]
        kind = "jacobian"
        if !haskey(plan["derived"], "derived/$n.jacobian.esm")
            # spec/plan.md §6.2, D257: an implicit split's fast stage, or
            # uses that each read only the operator's own columns, without
            # an adjoint (the plan's checkpoint_schedule, §7.6).
            own = !haskey(plan, "checkpoint_schedule") &&
                own_columns_only(schedule, n, String.(entry["writes"]))
            if ((n in split_only && n in implicit_split) || own) &&
                    haskey(plan["derived"], "derived/$n.split_jacobian.esm")
                kind = "split_jacobian"
            elseif n in fonly || (n in split_only && !(n in implicit_split))
                return nothing
            end
        end
        if n in candidates && isempty(get(entry, "held", [])) && !haskey(entry["structure"], "column")
            path, _, bytes = checked_path(n, kind)
            # Keep the verified source so that derivatives still work after a
            # temporary plan directory is removed.
            src = String(bytes)
            parsed = with_plan_document_error(path, n) do
                loaded = EarthSciAST.load_string(src; base_path = dirname(abspath(path)))
                loaded, EarthSciAST.flatten(loaded)
            end
            defer = with_plan_document_error(path, n) do
                _, found, rhs_src = discover_rhs(n)
                early_switching[n] = (nothing, found, rhs_src)
                isempty(found) && deferable_jacobian(last(parsed), rhs[n], jacobian_entries(entry, kind == "split_jacobian"))
            end
            if defer
                deferred[n] = (path, src)
                return nothing
            end
            # Built now, from the document the check loaded.
            return docs[(n, kind, false)] = build_plan_document(path, n, tspan; builds, parsed, arrays = slots, threads = doc_workers)
        end
        return doc(n, kind)
    end
    built = Dict{String, Tuple{PlanDocument, Union{Nothing, PlanDocument}}}(n => (rhs[n], jacdoc(n)) for n in names)
    # §6.7 (D102): the time-derivative documents the plan gives.
    timed = Dict{String, PlanDocument}(
        n => doc(n, "time_derivative") for n in names if haskey(plan["derived"], "derived/$n.time_derivative.esm")
    )
    # The layout comes from the first operator's right-hand side, or the
    # state document of a plan with none (spec/plan.md §6.11); every other
    # document must declare the same states (§8.2). The parameters are the
    # model's: every scalar parameter any of the documents reads, at its
    # default, in code-point order of their names (§8.2).
    state_doc = if isempty(names)
        state_path, _, _ = checked_rel(STATE_DOCUMENT, "the state document")
        build_plan_document(state_path, "state", tspan; builds, arrays = slots, initial_fill)
    end
    first_rhs = state_doc === nothing ? built[first(names)][1] : state_doc
    # §6.12 (D250): the kept document, built as a map document.
    kept_doc = if kv !== nothing
        haskey(plan["derived"], KEPT_DOCUMENT) && plan["derived"][KEPT_DOCUMENT]["kind"] == "kept" ||
            throw(ConfigError("the plan has kept observeds and no kept document $KEPT_DOCUMENT"))
        kept_path, _, kept_bytes = checked_rel(KEPT_DOCUMENT, "the kept document")
        # Among `docs`, so that its baked parameters are checked as the others'.
        docs[("kept", "kept", false)] = build_plan_document(kept_path, "kept", tspan; builds, json = String(kept_bytes), arrays = slots, threads = doc_workers)
    end
    # §6.13 (D251): each solved operator's invariant document, built as a
    # map document.
    invs = current_invariant_docs()
    invariant_docs = Dict{String, PlanDocument}()
    for (o, _) in (invs === nothing ? () : invs)
        rel = "derived/$o.invariant.esm"
        haskey(plan["derived"], rel) && plan["derived"][rel]["kind"] == "invariant" ||
            throw(ConfigError("operator '$o' has invariant observeds and no invariant document $rel"))
        path, _, _ = checked_rel(rel, "the invariant document of '$o'")
        invariant_docs[o] = docs[(o, "invariant", false)] = build_plan_document(path, "invariant", tspan; builds, arrays = slots, threads = doc_workers)
    end
    # §6.14 (D262): include handed documents in parameter discovery and the
    # served-plan checks, like the other documents that produce observeds.
    handed_docs = map(hspans) do h
        get!(docs, (h.document, "handed", false)) do
            path, _, bytes = checked_rel(h.document, "the handed document")
            build_plan_document(path, h.node, tspan; builds, json = String(bytes), arrays = slots, threads = doc_workers)
        end
    end
    # A held operator's documents hold its held observeds as states beside
    # the model's (spec/plan.md §5.4.1).
    held_of(n) = String[String(x) for x in get(plan["operators"][n], "held", Any[])]
    L = canonical_layout(first_rhs; skip = isempty(names) ? String[] : vcat(held_of(first(names)), handed_names(first_rhs), invariant_names(first(names))))
    # The map and limit documents and the split and leaf sampling documents.
    observed = Dict{Tuple{String, String}, PlanDocument}()
    for (path, e) in plan["derived"]
        e["kind"] in ("map", "limit", "abstol", "held", "lagged", "switching") || continue
        e["kind"] in ("held", "lagged") && !(e["operator"] in names) && continue
        observed[(String(e["operator"]), String(e["kind"]))] = doc(String(e["operator"]), String(e["kind"]))
    end
    defaults = Dict{String, Float64}()
    alldocs(n) = filter(!isnothing, haskey(timed, n) ? [built[n]..., timed[n]] : [built[n]...])
    for (n, d) in vcat(
                [(n, d) for n in names for d in alldocs(n)], [(k[1], d) for (k, d) in observed],
                state_doc === nothing ? [] : [("state", state_doc)], kept_doc === nothing ? [] : [("kept", kept_doc)],
                [(o, d) for (o, d) in invariant_docs], [(h.node, d) for (h, d) in zip(hspans, handed_docs)]
            ),
            s in EarthSciAST.parameters(d.prog)
        s.default === nothing &&
            throw(ConfigError("operator '$n': parameter $(s.name) of $(basename(d.path)) has no default (spec/operator-interface.md §8.2)"))
        # Defaults are compared as the Float64 the parameter vector holds, so
        # an integer default (1) agrees with itself and with 1.0.
        dv = Float64(s.default)
        v = get!(defaults, s.name, dv)
        v === dv ||
            throw(ConfigError("operator '$n': parameter $(s.name) has default $(s.default) in $(basename(d.path)) and $v in another derived document"))
    end
    pnames = sort!(collect(keys(defaults)))
    p = Float64[defaults[x] for x in pnames]
    array_extents = Dict{String, Vector{Int}}()
    store = something(current_store(), ArrayStore())
    if arrays
        fed = get(plan, "forcing", Dict())
        for x in fields
            haskey(fed, x) && throw(ConfigError("field $x is data-fed: its gradient is the forcing stage's"))
        end
        docs_with_arrays = Iterators.flatten(
            (
                (first_rhs,), (d for n in names for d in alldocs(n)), values(observed),
                kept_doc === nothing ? () : (kept_doc,), values(invariant_docs), handed_docs,
            )
        )
        for d in docs_with_arrays
            dflt = EarthSciAST.default_forcing_set(d.prog)
            for (i, slot) in enumerate(EarthSciAST.forcing_slots(d.prog))
                x = slot.name
                slot.kind === :array_parameter && !haskey(array_extents, x) || continue
                is_field = !haskey(fed, x) && (x in fields || any(pat -> occursin(pat, x), field_patterns))
                is_field || (d === first_rhs && x in increments) ||
                    (serving && !haskey(fed, x) && (served === nothing || x in served)) || continue
                in_p = is_field || x in increments
                array_extents[x] = collect(Int, slot.shape)
                # Held apart from the parameter vector, as Rust holds them,
                # unless an increment feeds it or a gradient field holds it
                # (spec/operator-interface.md §8.2).
                if !in_p
                    store[x] = StoredArray(collect(Float64, dflt.bufs[i]))
                    continue
                end
                append!(pnames, (increment_element(x, j) for j in eachindex(dflt.bufs[i])))
                append!(p, dflt.bufs[i])
            end
        end
        for x in fields
            haskey(array_extents, x) || throw(ConfigError("field $x: no derived document declares it as an array parameter"))
        end
        # A name the host gave that no document reads from a slot (D265).
        if served !== nothing
            unknown = sort!([x for x in served if !haskey(array_extents, x)])
            isempty(unknown) || throw(
                ConfigError(
                    "array parameters " * join(unknown, ", ") * ": no derived document of the plan declares " *
                        (length(unknown) == 1 ? "it" : "them") * " as a shaped parameter with a value and no `update` (D265)"
                )
            )
        end
    end
    if kept_doc !== nothing
        bind_kept!(kv, kept_doc, L, pnames, tspan[1])
    end
    for (o, d) in invariant_docs
        invs[o].F = observed_eval(o, "invariant", d, L, pnames)
        length(invs[o].F.fdofs) == length(invs[o].names) ||
            throw(ConfigError("derived/$o.invariant.esm evaluates $(length(invs[o].F.fdofs)) observeds for the operator's $(length(invs[o].names)) invariant observeds"))
    end
    # The data (spec/operator-interface.md §8.4): the plan's model, located by
    # its `inputs` entry and checked against its hash, gives the providers.
    F, mfile, mflat = nothing, nothing, nothing
    if haskey(plan, "forcing")
        mpath = model === nothing ? joinpath(dir, String(plan["inputs"]["model"]["path"])) : String(model)
        isfile(mpath) || throw(ConfigError("the plan's model $(plan["inputs"]["model"]["path"]) is not at $mpath; pass its path as `model`"))
        bytes2hex(sha256(read(mpath))) == plan["inputs"]["model"]["sha256"] ||
            throw(ConfigError("the model at $mpath does not match the plan's hash (the plan is stale)"))
        mfile = resolve_parameter_chains(EarthSciAST.load_path(mpath))
        mflat = EarthSciAST.flatten(mfile)
        operator_readers = Set{String}(x for n in names for x in get(plan["operators"][n], "forcing", Any[]))
        readers = copy(operator_readers)
        # Every forcing slot has its planned shape. Maps, limits and sampling
        # documents can contribute forcing readers of their own.
        shapes = forcing_shapes(mflat, plan["forcing"])
        function check_slots(n, d, auxiliary)
            for s in EarthSciAST.forcing_slots(d.prog)
                (s.kind === :array_parameter || is_kept(kv, s.name)) && continue
                ((auxiliary || s.name in operator_readers) && haskey(shapes, s.name)) || throw(
                    ConfigError("operator '$n': $(basename(d.path)) has a forcing slot $(s.name), which has no matching forcing entry in the plan")
                )
                collect(Int, s.shape) == shapes[s.name] || throw(
                    ConfigError("operator '$n': $(basename(d.path))'s forcing slot $(s.name) has shape $(s.shape), the plan's $(shapes[s.name])")
                )
                push!(readers, String(s.name))
            end
            return nothing
        end
        for n in names, d in alldocs(n)
            check_slots(n, d, false)
        end
        for (n, d) in invariant_docs
            check_slots(n, d, true)
        end
        for ((n, _), d) in observed
            check_slots(n, d, true)
        end
        state_doc === nothing || check_slots("state", state_doc, true)
        # Data that only an `ic` equation reads has no operator slot; the
        # initial condition's documents (D287) take its buffer at t0: every
        # data-fed parameter the `ic` equations read, as planning finds them,
        # whichever products the plan gives, so a parameter product reads the
        # provider's values and not the declared defaults.
        if haskey(plan, "initial_condition")
            union!(readers, intersect(ic_read_names(mflat), keys(shapes)))
        end
        root = cache_root === nothing ? joinpath(dir, "data-cache") : String(cache_root)
        F = forcing_runtime(mfile, plan, tspan, sort!(collect(readers)); cache_root = root, url_overrides, flat = mflat)
        for (n, d) in invariant_docs
            if any(s -> haskey(F.records, s.name), EarthSciAST.forcing_slots(d.prog))
                invs[n].forcing = F
            end
        end
    end
    # The switching surfaces (spec/methods.md §16.1, §16.2): the comparison
    # sites of each term operator's right-hand-side document, operators in
    # schedule order, numbered plan-wide, a site two operators share once;
    # each site's cells take consecutive slots.
    sites = Tuple{Site, Int}[]
    siteindex = SiteIndex()
    nslots = 0
    function switching_docs(n, rhs_src, found, r, j, tdoc; restricted)
        mine = Pair{Int, Site}[]
        # A site is state-free here when each of its comparisons in this
        # document is (D266).
        free = Dict{Int, Bool}()
        for s in found
            hit = find_site(siteindex, s)
            k = if hit === nothing
                push!(sites, (s, nslots + 1))
                nslots += site_cells(s)
                add_site!(siteindex, s)
            else
                first(hit)
            end
            push!(mine, k => sites[k][1])
            free[k] = get(free, k, true) & s.state_free
        end
        # Two of the document's sites may be cells of one found before.
        unique!(first, sort!(mine; by = first))
        function bj(d, kind; threads = 1)
            label = joinpath(dir, "derived/$n.$kind.esm")
            return try
                bind_document(build_plan_document(label, n, tspan; builds, json = JSON.json(d), arrays = slots, threads), L, pnames, n)
            catch e
                e isa ConfigError || rethrow()
                throw(ConfigError("operator '$n': with its switching surfaces: " * e.msg))
            end
        end
        first_slot(d, name) = d.slots[name] # a scalar's slot, or the first cell's
        cell1(name, s) = isempty(s.ext) ? name : element_name(name, first(cells(s.ext)))
        function shifted(d, kind, plan_doc)
            x = with_shifts(d, mine)
            x === nothing && return nothing
            sd = bj(x, kind; threads = plan_doc.threads)
            shifts = NTuple{3, Int}[
                (first_slot(sd, cell1(shift_name(k), s)), length(pnames) + sites[k][2], site_cells(s)) for (k, s) in mine
            ]
            remap = zeros(Int, plan_doc.nslots)
            for (x, (off, ext)) in plan_doc.slots.blocks
                b = get(sd.slots.blocks, x, nothing)
                (b !== nothing && b[2] == ext) ||
                    throw(ConfigError("operator '$n': its shifted $kind document has no $(element_name(x, ones(Int, length(ext))))"))
                for k in 1:prod(ext; init = 1)
                    remap[off + k - 1] = b[1] + k - 1
                end
            end
            return ShiftedDoc(sd, shifts, remap)
        end
        # Only an adaptive leaf monitors switching surfaces (spec/methods.md
        # §16, `leaf_switching`), so the documents, each a whole build of the
        # operator's, are built when one first asks for them. The plan-wide
        # site numbering above stays eager.
        source(d) = d === nothing ? nothing : String(last(checked_rel("derived/$(basename(d.path))", "operator '$n'")))
        jac_src, time_src = source(j), source(tdoc)
        entry = plan["operators"][n]
        function shifted_product_build(kind, source)
            return with_plan_inputs(kv, store, invs) do
                # A comparison that is no cell of a site is evaluated as written,
                # as the right-hand side evaluates it (§16.1).
                x = with_shifts(JSON.parse(source), mine; reductions = true)
                x === nothing && return :plain
                raw = with_plan_document_error(joinpath(dir, "derived/$n.$kind.esm"), n) do
                    build_plan_document(joinpath(dir, "derived/$n.$kind.esm"), n, tspan; builds, json = JSON.json(x), arrays = slots, threads = doc_workers)
                end
                forcing = kind in values(FORCING_KINDS)
                P = kind == "vjp" ? param_product(n, kind, entry, L, pnames, (_, _) -> raw) :
                    forcing ? forcing_product(n, kind, entry, L, pnames, (_, _) -> raw, F) :
                    hvp_product(n, kind, entry, L, pnames, (_, _) -> raw)
                shifts = NTuple{3, Int}[
                    (first_slot(P.doc, cell1(shift_name(k), s)), length(pnames) + sites[k][2], site_cells(s)) for (k, s) in mine
                ]
                P = kind == "vjp" ? ParamProduct(P.doc, P.n, P.src, P.lam, P.out, shifts) :
                    forcing ? ForcingProduct(P.doc, P.n, P.src, P.mu, P.w, P.outs, EpochSetRef(), shifts) :
                    HvpProduct(P.doc, P.n, P.src, P.mu, P.w, P.out, EpochSetRef(), shifts)
                return (P, EpochSetRef())
            end
        end
        # Keep the checked sources with the loaded plan and build their shifted
        # forms only when the adjoint needs them (§6.6, D254).
        products = Dict{String, Any}()
        for kind in ("vjp", "vjp_u", "hess_u", "hess_p", "ft_vjp_u", "ft_vjp_p", "vjp_forcing", "hess_forcing", "ft_vjp_forcing")
            haskey(entry, kind) || continue
            product_src = String(last(checked_path(n, kind)))
            products[kind] = LazyProduct(() -> shifted_product_build(kind, product_src))
        end
        return DeferredBuild{SwitchingDocs}() do
            with_plan_inputs(kv, store, invs) do
                json = JSON.parse(rhs_src)
                g = bj(switching_document(json, mine), "rhs"; threads = r.threads)
                gsites = NTuple{3, Int}[(sites[k][2], first_slot(g, cell1(function_name(k), s)), site_cells(s)) for (k, s) in mine]
                srhs = shifted(json, "rhs", r)
                jac_kind = restricted ? "split_jacobian" : "jacobian"
                sjac = jac_src === nothing ? nothing : shifted(JSON.parse(jac_src), jac_kind, j)
                stime = time_src === nothing ? nothing : shifted(JSON.parse(time_src), "time_derivative", tdoc)
                SwitchingDocs(
                    gsites, Int8[sites[k][1].zero for (k, _) in mine], g, srhs, sjac, stime, EpochSetRef(), EpochSetRef(), EpochSetRef(), EpochSetRef();
                    products, state_free = Bool[free[k] for (k, _) in mine]
                )
            end
        end
    end
    ops = Dict{String, AbstractOperator}()
    residual_json = Dict{String, Any}()
    u0 = nothing
    # Every state's index sets, for the `cell_block` storage of a block solver
    # leaf (spec/operator-interface.md §8.3, D179): read from the first
    # pointwise block operator's derived document (each declares every
    # state, §6.1), when the leaf needs that storage.
    shapes = StateShapes() do
        m = first(n for n in names if haskey(plan["operators"][n]["structure"], "block"))
        dm = JSON.parsefile(joinpath(dir, "derived/$m.$(first_kind(m)).esm"))
        return Dict{String, Vector{String}}(x => declared_shape(dm, x, m) for x in keys(L.offset))
    end
    for n in names
        r, j = (d === nothing ? nothing : bind_document(d, L, pnames, n) for d in built[n])
        rs = canonical_layout(r; skip = vcat(held_of(n), handed_names(r), invariant_names(n)))
        rs.names == L.names ||
            throw(ConfigError("operator '$n': derived/$n.rhs.esm declares other states than derived/$(first(names)).rhs.esm"))
        x0 = r.u0[r.perm]
        u0 === nothing && (u0 = x0)
        bitwise_same(u0, x0) ||
            throw(ConfigError("operator '$n': derived/$n.rhs.esm gives another initial state than derived/$(first(names)).rhs.esm"))
        tdoc = haskey(timed, n) ? bind_document(timed[n], L, pnames, n) : nothing
        # §5.4.1, §6.9 (D165): the held inputs, held first at the initial
        # state.
        held = nothing
        if !isempty(held_of(n))
            hd = get(observed, (n, "held")) do
                throw(ConfigError("operator '$n': the plan lists no held-values document"))
            end
            held_data = reads_data(hd.prog, kv)
            held_data && F === nothing &&
                throw(ConfigError("operator '$n': $(basename(hd.path)) reads forcing absent from the plan"))
            held = HeldInputs(held_of(n), observed_eval(n, "held", hd, L, pnames), held_data ? F : nothing, EpochSetRef(), nothing, nothing)
            if n in split_only
                held.split = split_sample_policy(held, plan["operators"][n], n, observed, L, pnames)
            end
            r = with_held(r, held, n)
            j === nothing || (j = with_held(j, held, n; evaluated = n in evaluated.jacobian))
            tdoc === nothing || (tdoc = with_held(tdoc, held, n; evaluated = n in evaluated.time))
        end
        jac_path = j === nothing ? "" : j.path
        if haskey(deferred, n)
            jac_path, src = deferred[n]
            j = deferred_document(jac_path, src, n, tspan, L, pnames, builds, doc_workers)
        end
        restricted = endswith(jac_path, ".split_jacobian.esm")
        # Use the current operator's parse for switching and for its column
        # index sets. Only a residual needed by the algebraic reader is kept.
        column = haskey(plan["operators"][n]["structure"], "column")
        rhsjson, found, rhs_src = if first_kind(n) == "rhs"
            haskey(early_switching, n) ? pop!(early_switching, n) : discover_rhs(n)
        elseif column
            resjson = read_docjson(n, "residual")
            residual_json[n] = resjson
            resjson, Site[], nothing
        else
            nothing, Site[], nothing
        end
        # §6.14: a reader of handed-on values is a right-hand-side document
        # with no located switching surfaces (an operator with held inputs
        # does not locate them), and its operator's derivative documents
        # are built from the full right-hand side, before the substitution:
        # they declare none of its handed states.
        hn = handed_names(r)
        if !isempty(hn)
            (first_kind(n) == "rhs" && (isempty(found) || get(plan["operators"][n], "held", nothing) isa AbstractVector)) ||
                throw(ConfigError("operator '$n': $(basename(r.path)) reads handed-on values (spec/plan.md §6.14), and it is a residual document or has located switching surfaces"))
            for kind in ("jacobian", "split_jacobian", "time_derivative")
                rel = "derived/$n.$kind.esm"
                haskey(plan["derived"], rel) || continue
                dj = JSON.parse(String(last(checked_rel(rel, "operator '$n'"))))
                q = findfirst(x -> declares_state(dj, x), hn)
                q === nothing || throw(
                    ConfigError("operator '$n': $rel declares $(hn[q]), a handed-on value of its right-hand-side document (spec/plan.md §6.14): a derivative built after the substitution, to which the value would be a constant")
                )
            end
            r = bind_handed(r, n)
        end
        # An operator with held inputs has no switching documents: an
        # adaptive leaf that advances it is refused when it is built.
        unlocated = !isempty(found) && held !== nothing
        sw = isempty(found) || unlocated ? nothing : switching_docs(n, rhs_src, found, r, j, tdoc; restricted)
        # §6.6 (M4): a right-hand-side operator's parameter product, and its
        # second-order products.
        entry = plan["operators"][n]
        vj = first_kind(n) == "rhs" && haskey(entry, "vjp") ? param_product(n, "vjp", entry, L, pnames, doc) : nothing
        # A state product is used or refused, never passed over (§6.6).
        haskey(entry, "vjp_u") == haskey(plan["derived"], "derived/$n.vjp_u.esm") ||
            throw(ConfigError("operator '$n': derived/$n.vjp_u.esm: the plan has one of this document and the operator's `vjp_u` entry without the other"))
        hv = Dict{String, HvpProduct}(
            k => hvp_product(n, k, entry, L, pnames, doc) for k in ("vjp_u", "hess_u", "hess_p", "ft_vjp_u", "ft_vjp_p") if haskey(entry, k)
        )
        # D286: its forcing products.
        fp = Dict{String, Any}(
            k => forcing_product(n, k, entry, L, pnames, doc, F) for k in values(FORCING_KINDS) if haskey(entry, k)
        )
        op = planned_operator(
            n, entry, L, r, j, tdoc, sw; nparams = length(pnames),
            docjson = column ? rhsjson : nothing, held, unlocated, shapes, vjp = vj, hvp = hv, restricted, fprod = fp
        )
        if haskey(plan["operators"][n], "forcing") || (held !== nothing && held.forcing !== nothing)
            op = _with_forcing(op, F)
        end
        push!(ops, n => op)
    end
    if state_doc !== nothing
        r = bind_document(state_doc, L, pnames, "state")
        u0 = r.u0[r.perm]
    end
    # §8.4.5: the initial state is the initial-state document's, of a plan
    # that has one (spec/plan.md §6.16).
    if haskey(plan["derived"], INITIAL_STATE_DOCUMENT)
        initial_path, _, _ = checked_rel(INITIAL_STATE_DOCUMENT, "the initial-state document")
        u0 = data_initial_state(EarthSciAST.load_path(initial_path), F, tspan, L, builds; fill = initial_fill)
    elseif F !== nothing
        flat = EarthSciAST.flatten(EarthSciAST.load_path(first_rhs.path))
        fed = sort!([n for n in ic_read_names(flat) if haskey(plan["forcing"], n)])
        isempty(fed) || throw(
            ConfigError(
                "an ic equation reads the data-fed parameter $(first(fed)), and the plan has no initial-state document (spec/plan.md §6.16): " *
                    "it was written by an older planner and has to be planned again"
            )
        )
    end
    for (_, op) in ops
        op.held === nothing || (op.held.initial = held_values(op.held, u0, p, tspan[1]))
    end
    algebraic = Dict{String, Any}()
    for n in names
        first_kind(n) == "residual" || continue
        resjson = haskey(residual_json, n) ? pop!(residual_json, n) : read_docjson(n, "residual")
        info = algebraic_info(n, plan["operators"][n], L, pnames, resjson)
        fz = haskey(plan["derived"], "derived/$n.frozen_residual.esm") ?
            frozen_docs(n, plan["operators"][n], L, pnames, doc, info.dofs) : nothing
        ext = Dict{String, Vector{Int}}(z => L.extents[z] for z in unique(info.names))
        # §6.6: the parameter products, when the plan has them (D127).
        entry = plan["operators"][n]
        vj = haskey(entry, "vjp") ? Any[param_product(n, "vjp", entry, L, pnames, doc)] : Any[]
        fv = haskey(entry, "frozen_vjp") ?
            Any[param_product(n, "frozen_vjp", entry, canonical_layout(doc(n, "frozen_residual"); skip = invariant_names(n)), pnames, doc)] : Any[]
        blocks, axes, block_at = solve_blocks(n, entry, L, resjson, info)
        rhs_cells = n in block_steps && blocks !== nothing && length(blocks) > 1 ? residual_cell_program(ops[n], axes) : nothing
        independent = rhs_cells !== nothing
        info = AlgebraicInfo(
            info.dofs, info.names, info.lower, info.upper, fz, blocks, resjson, ext, vj, fv,
            nothing, nothing, independent, isempty(store) ? nothing : store, block_cells(ops[n], axes, block_at, rhs_cells)
        )
        algebraic[n] = info
    end
    # §6.8 (D132): the map operators and the limits.
    maps = Dict{String, AbstractMapOperator}()
    limits = Dict{String, Any}()
    abstols = Dict{String, Any}()
    grouped_limits = grouped_limit_names(plan["schedule"])
    # §6.10 (D212): each subcycle's switching document, of its located
    # regimes and then their switching functions.
    switching = Dict{String, Any}()
    for ((n, kind), d) in observed
        kind == "switching" || continue
        ev = observed_eval(n, kind, d, L, pnames)
        feeds = reads_data(d.prog, kv)
        if feeds
            F === nothing && throw(ConfigError("subcycle '$n': its switching document reads forcing absent from the plan"))
            switching[n] = PlannedLimit(ev, F, EpochSetRef())
        else
            switching[n] = ev
        end
    end
    for ((n, kind), d) in observed
        kind in ("map", "limit", "abstol") || continue
        ev = observed_eval(n, kind, d, L, pnames; handed = get(handed_readers, "derived/" * basename(d.path), nothing))
        if haskey(handed_readers, "derived/" * basename(d.path))
            bound_readers["derived/" * basename(d.path)] = ev.resid
        end
        feeds = reads_data(d.prog, kv)
        if kind == "abstol"
            length(ev.fdofs) == 1 || throw(ConfigError("absolute tolerance '$n': derived/$n.abstol.esm must evaluate one value"))
            feeds && F === nothing && throw(ConfigError("absolute tolerance '$n' reads forcing absent from the plan"))
            abstols[n] = feeds ? PlannedLimit(ev, F, EpochSetRef()) : ev
        elseif kind == "map"
            entry = plan["operators"][n]
            targets = String.(entry["writes"])
            length(targets) == length(ev.fdofs) ||
                throw(ConfigError("map operator '$n': derived/$n.map.esm evaluates $(length(ev.fdofs)) observeds for $(length(targets)) targets"))
            # D146: a target that is a scalar parameter.
            ptargets = Tuple{Int, Int}[(k, findfirst(==(x), pnames)) for (k, x) in enumerate(targets) if x in pnames]
            tdofs = [x in pnames ? Int[] : state_dofs(L, [x]) for x in targets]
            for (x, ds, fd) in zip(targets, tdofs, ev.fdofs)
                x in pnames && (
                    length(fd) == 1 ||
                        throw(ConfigError("map operator '$n': its parameter target $x is scalar, its source has $(length(fd)) elements")); true
                ) && continue
                length(ds) == length(fd) ||
                    throw(ConfigError("map operator '$n': target $x has $(length(ds)) elements, its source $(length(fd))"))
            end
            feeds && F === nothing && throw(ConfigError("map operator '$n' reads forcing absent from the plan"))
            maps[n] = PlannedMap(n, ev, tdofs, ptargets, feeds ? F : nothing, EpochSetRef())
        else
            # A grouped subcycle's array limit (D196) holds a value per group.
            length(ev.fdofs) == 1 && (length(only(ev.fdofs)) == 1 || n in grouped_limits) ||
                throw(ConfigError("step limit '$n': derived/$n.limit.esm must evaluate one scalar observed"))
            if feeds
                F === nothing && throw(ConfigError("step limit '$n' reads forcing absent from the plan"))
                limits[n] = PlannedLimit(ev, F, EpochSetRef())
            else
                limits[n] = ev
            end
        end
    end
    variables = Pair{String, Vector{Int}}[
        x => collect((L.offset[x] + 1):(L.offset[x] + prod(L.extents[x]; init = 1))) for x in sort!(collect(keys(L.offset)))
    ]
    name = String(get(get(plan["inputs"], "model", Dict()), "path", "plan"))
    # The document that supplies the state layout also supplies its named
    # index sets, including when the schedule has no operators.
    dims = Dict{String, Vector{Pair{String, Int}}}()
    for b in EarthSciAST.tile_layout(first_rhs.prog).u
        isempty(b.sets) && continue
        extents = get(L.extents, b.name, nothing)
        extents === nothing && continue
        length(b.sets) == length(extents) && (dims[b.name] = [s => e for (s, e) in zip(b.sets, extents)])
    end
    # §6.14 (D262): the handed documents, each a document of its observeds
    # as a map or limit document is, and every reader's handed states of
    # their lengths.
    hdocs = Any[observed_eval(h.node, "handed", d, L, pnames) for (h, d) in zip(hspans, handed_docs)]
    for (rel, d) in bound_readers, h in d.handed
        key, idx, sl = h.source, h.idx, h.slots
        want = length(hdocs[key].fdofs[idx])
        length(sl) == want || throw(
            ConfigError("$rel: its handed state for $(hspans[key].observeds[idx]) has $(length(sl)) elements, the handed value $want")
        )
    end
    for rel in keys(handed_readers)
        haskey(bound_readers, rel) || throw(
            ConfigError("plan.json: handed lists the reader $rel, which is not a right-hand-side, map, limit or tolerance document the plan runs")
        )
    end
    # D287: the initial condition's products, when the plan gives them.
    initial = haskey(plan, "initial_condition") ? initial_products(plan["initial_condition"], L, pnames, doc, F) : nothing
    prob = ToyProblem(
        name, length(L.names), u0, p, pnames, tspan, ops, maps, variables,
        Function[], nothing, false, algebraic, limits, switching, dims,
        isempty(hspans) ? nothing :
            (hspans, hdocs, [PlanDocument[d for d in values(bound_readers) if any(x -> x.source == key, d.handed)] for key in eachindex(hspans)]),
        initial, abstols
    )
    baked_defaults = Dict{String, Float64}()
    pending_baked_defaults = Tuple{PlanDocument, Set{String}}[]
    if serving
        matching_defaults = true
        for d in values(docs)
            classes = EarthSciAST.parameter_classes(d.prob)
            candidates = Set{String}(n for (n, c) in classes if haskey(defaults, n) && c in (:structural, :const_folded))
            for name in candidates
                v = get(d.baked, name, nothing)
                matching_defaults &= v === nothing || v === defaults[name]
            end
            # IC-only reads can be marked structural. Defer checking the build
            # without ICs until a request tries to change a candidate.
            if d.flat !== nothing && ic_reads(d.flat, candidates)
                push!(pending_baked_defaults, (d, candidates))
            else
                record_baked_defaults!(baked_defaults, d, candidates, classes)
            end
        end
        # Resolve eagerly if documents may bake different defaults for a scalar.
        matching_defaults || resolve_baked_defaults!(baked_defaults, pending_baked_defaults, tspan)
    end
    return PlanProblem(prob, plan, L, F, array_extents, baked_defaults, pending_baked_defaults, builds, kv, store, invs, slots)
end

"""The index sets of variable `name` as declared in a derived document's JSON (`[]` for a scalar)."""
function declared_shape(doc, name::AbstractString, opname)
    segs = split(name, '.')
    node = get(doc["models"], segs[1], nothing)
    for x in segs[2:(end - 1)]
        node === nothing && break
        node = get(get(node, "subsystems", Dict()), x, nothing)
    end
    v = node === nothing ? nothing : get(get(node, "variables", Dict()), segs[end], nothing)
    v === nothing && throw(ConfigError("operator '$opname': its residual document does not declare $name"))
    return String[String(x) for x in get(v, "shape", Any[])]
end

"""
The blocks of algebraic operator `name`'s unknowns (`info`), from its
structure's `block` (spec/plan.md §5.4), else `nothing`: per cell, the
positions among the unknowns of the block's elements, in the block's order.
A `cell_block` plan lists its elements (a variable and its indices along the
axes inside the cell) and its cell axes; a `block_diagonal` plan has one
element per variable, in its `ordering` of `vars`, and every axis is a cell
axis. Elements of variables the operator only reads are left out. Blocks
are in column-major order of their cells. Return the blocks and the axes
that identify their cells, or an empty axis list when these are unknown.
"""
function solve_blocks(name, entry, L::DofLayout, docjson, info)
    st = entry["structure"]
    haskey(st, "block") || return nothing, String[], Vector{Int}[]
    blk = st["block"]
    cellaxes, elems = if haskey(blk, "elements")
        String.(blk["cell_axes"]), Tuple{String, Vector{Int}}[(String(e[1]), Int.(e[2])) for e in blk["elements"]]
    else
        vars = String.(blk["vars"])
        nothing, Tuple{String, Vector{Int}}[(vars[o], Int[]) for o in blk["ordering"]]
    end
    # The block's elements also hold the variables the operator only reads;
    # the solve's blocks are its unknowns', in the block's order.
    filter!(e -> e[1] in info.names, elems)
    at = Dict(e => i for (i, e) in enumerate(elems))
    bad(msg) = throw(ConfigError("operator '$name': its block structure: $msg"))
    groups = Dict{Vector{Int}, Vector{Int}}()
    k = 0
    unknowns = unique(info.names)
    shapes = [declared_shape(docjson, z, name) for z in unknowns]
    for (z, shape) in zip(unknowns, shapes)
        cd = cellaxes === nothing ? collect(eachindex(shape)) : Int[
                something(findfirst(==(a), shape), 0) for a in cellaxes
            ]
        any(==(0), cd) && bad("$z does not span every cell axis $(cellaxes)")
        inner = setdiff(eachindex(shape), cd)
        for c in cells(L.extents[z])
            k += 1
            e = get(at, (z, c[inner]), 0)
            e == 0 && bad("$z$(c) is no element of a block")
            g = get!(() -> zeros(Int, length(elems)), groups, c[cd])
            g[e] == 0 || bad("two unknowns are element $e of one block")
            g[e] = k
        end
    end
    k == length(info.dofs) || bad("the unknowns are not those of the plan entry")
    order = sort!(collect(keys(groups)); by = reverse)
    out = Vector{Int}[groups[key] for key in order]
    any(g -> any(==(0), g), out) && bad("a cell lacks an element of its block")
    # With block_diagonal the cell axes are the unknowns' common shape.
    axes = cellaxes === nothing ?
        (isempty(shapes) || !allequal(shapes) ? String[] : first(shapes)) : cellaxes
    return out, axes, order
end

"""The cell program of `prog` over `axes`, one cell a batch, or `nothing` when it has none."""
function axes_cell_program(prog, axes)
    (isempty(axes) || !isdefined(EarthSciAST, :cell_program)) && return nothing
    try
        return EarthSciAST.cell_program(prog, axes; chunk = 1)
    catch err
        err isa EarthSciAST.EarthSciASTError || rethrow()
        return nothing
    end
end

"""The residual document's cell program over a solve's block axes, or `nothing` when a block's residual can depend on more than its cell."""
function residual_cell_program(op::PlannedOperator, axes)
    (op.sw === nothing && op.held === nothing && op.rhs.held === nothing) || return nothing
    return axes_cell_program(op.rhs.prog, axes)
end

"""
The [`BlockCells`](@ref) of a solve whose blocks lie at the cells `at` of
`axes` and whose residual has the cell program `rhs` over them; `nothing`
without one, or when the Jacobian document has none.
"""
function block_cells(op, axes, at, rhs)
    (rhs === nothing || op.jac === nothing || op.jac.held !== nothing) && return nothing
    any(d -> repeats_cell_set(EarthSciAST.tile_layout(d.prog), axes), (op.rhs, op.jac)) && return nothing
    jac = axes_cell_program(op.jac.prog, axes)
    jac === nothing && return nothing
    shared(cp) = SharedCellProgram(cp, Any[], ReentrantLock())
    return BlockCells(axes, Int32[c[r] for r in eachindex(axes), c in at], shared(rhs), shared(jac))
end

"""
The [`FrozenDocs`](@ref) of algebraic operator `name` (spec/plan.md §6.5): its
frozen residual document and, when the plan lists it, its frozen Jacobian
document, built by `doc(name, kind)` (`zdofs` the unknowns' model DOFs, in
the solve's order) and bound to their own layout, the
model's states (layout `L`) and the frozen states `FrozenEval.frozen_m`.
"""
function frozen_docs(name, entry, L::DofLayout, pnames, doc, zdofs)
    r = doc(name, "frozen_residual")
    Lf = canonical_layout(r; skip = invariant_names(name))
    r = bind_document(r, Lf, pnames, name)
    tolf = layout_positions(Lf, L) do n
        throw(ConfigError("operator '$name': derived/$name.frozen_residual.esm does not declare state element $n"))
    end
    fdofs = Vector{Int}[]
    while haskey(Lf.offset, "FrozenEval.frozen_$(length(fdofs) + 1)")
        x = "FrozenEval.frozen_$(length(fdofs) + 1)"
        push!(fdofs, collect((Lf.offset[x] + 1):(Lf.offset[x] + prod(Lf.extents[x]; init = 1))))
    end
    length(Lf.names) == length(L.names) + sum(length, fdofs; init = 0) ||
        throw(ConfigError("operator '$name': derived/$name.frozen_residual.esm declares states other than the model's and its frozen states"))
    j, points = nothing, NTuple{3, Int}[]
    if haskey(entry, "frozen_bands")
        j = bind_document(doc(name, "frozen_jacobian"), Lf, pnames, name)
        bands = BandEntry[BandEntry(b) for b in entry["frozen_bands"]]
        zpos = Dict(tolf[d] => i for (i, d) in enumerate(zdofs))
        # The frozen bands come from the frozen residual document.
        for (k, f, row, col) in band_points(Lf, bands; operators = band_operators(entry["frozen_bands"], r.path))
            (haskey(zpos, row) && haskey(zpos, col)) || continue
            b = bands[k]
            ext = vcat(Lf.extents[b.row], Int[hi for (_, _, hi) in b.contracted])
            nm = element_name("JacobianEval.J_$k", cells(ext)[f])
            haskey(j.slots, nm) || throw(ConfigError("operator '$name': derived/$name.frozen_jacobian.esm has no band field element $nm"))
            push!(points, (j.slots[nm], zpos[row], zpos[col]))
        end
    end
    names = String.(get(entry, "frozen", Any[]))
    length(names) == length(fdofs) || throw(
        ConfigError("operator '$name': the plan entry lists $(length(names)) frozen observeds, its frozen residual document $(length(fdofs))")
    )
    # D245: build_doc selects the observeds alone when the residual reads data.
    gives = get(entry, "frozen_gives_residual", false) === true && !haskey(entry, "forcing")
    observeds = gives ? bind_document(doc(name, "frozen_residual", true), Lf, pnames, name) : r
    return FrozenDocs(names, r, j, length(Lf.names), tolf, fdofs, points, gives, observeds)
end

"""
    bind_kept!(kv, d, L, pnames, t0)

Bind the kept document `d` (spec/plan.md §6.12) as a map document and give
`kv` its evaluator: at the model's zero state and `t0`, as it reads no state
and no time, with the parameters its equations read watched.
"""
function bind_kept!(kv::KeptValues, d::PlanDocument, L::DofLayout, pnames, t0)
    F = observed_eval("kept", "kept", d, L, pnames)
    length(F.fdofs) == length(kv.names) ||
        throw(ConfigError("$KEPT_DOCUMENT evaluates $(length(F.fdofs)) observeds for the plan's $(length(kv.names)) kept observeds"))
    any(s -> s.kind !== :array_parameter, EarthSciAST.forcing_slots(F.resid.prog)) &&
        throw(ConfigError("$KEPT_DOCUMENT reads data"))
    # The names its equations read: the parameters a kept value can depend
    # on are among them.
    reads = Set{String}()
    collect_strings!(x::AbstractString) = push!(reads, x)
    collect_strings!(x::AbstractDict) = foreach(collect_strings!, values(x))
    collect_strings!(x::AbstractVector) = foreach(collect_strings!, x)
    collect_strings!(_) = nothing
    function equations!(c)
        collect_strings!(get(c, "equations", Any[]))
        return foreach(equations!, values(get(c, "subsystems", Dict())))
    end
    foreach(equations!, values(JSON.parsefile(d.path)["models"]))
    r = F.resid
    watch = Int[r.pidx[k] for (k, s) in enumerate(EarthSciAST.parameters(r.prog)) if s.name in reads]
    arrays = UnitRange{Int}[rg for (_, rg) in r.array_inputs.slots]
    stored = StoredArray[a for (_, a) in r.array_inputs.stored]
    kv.F, kv.nstate, kv.t, kv.watch, kv.arrays, kv.stored = F, length(L.names), Float64(t0), watch, arrays, stored
    empty!(kv.cache)
    return kv
end

"""
    observed_eval(name, kind, d, L, pnames) -> FrozenDocs

A map or limit document (spec/plan.md §6.8, D132), built as a frozen
residual document is: its layout is the model's states and the states
`FrozenEval.frozen_m`, which evaluating it at a model state fills with the
observeds' values ([`frozen_values`](@ref)).
"""
function observed_eval(name, kind, d::PlanDocument, L::DofLayout, pnames; held = nothing, names = String[], handed = nothing)
    # §6.14: a reader's handed states `(span, value, name)` are its own.
    hn = handed === nothing ? String[] : String[q for (_, _, q) in handed]
    Lf = canonical_layout(d; skip = vcat(names, hn))
    r = bind_document(d, Lf, pnames, name)
    held === nothing || (r = with_held(r, held, name; names))
    handed === nothing || (r = with_handed(r, handed, name))
    tolf = layout_positions(Lf, L) do n
        throw(ConfigError("derived/$name.$kind.esm does not declare state element $n"))
    end
    fdofs = Vector{Int}[]
    while haskey(Lf.offset, "FrozenEval.frozen_$(length(fdofs) + 1)")
        x = "FrozenEval.frozen_$(length(fdofs) + 1)"
        push!(fdofs, collect((Lf.offset[x] + 1):(Lf.offset[x] + prod(Lf.extents[x]; init = 1))))
    end
    length(Lf.names) == length(L.names) + sum(length, fdofs; init = 0) ||
        throw(ConfigError("derived/$name.$kind.esm declares states other than the model's and its FrozenEval states"))
    return FrozenDocs(String[], r, nothing, length(Lf.names), tolf, fdofs, NTuple{3, Int}[])
end

"""
    PlannedMap

A map operator a plan supplies (spec/plan.md §5.1.5, §6.8, D132): its map
document's evaluator and each target's canonical DOFs, in target order (the
document's `FrozenEval.frozen_m` order). It takes no discrete decisions. Its
adjoint calls are refused, as the planner refuses a run config with
`adjoint` and a map node (`unsupported_map_adjoint`).
"""
struct PlannedMap <: AbstractMapOperator
    name::String
    F::Any                           # FrozenDocs (algebraic_runtime.jl)
    targets::Vector{Vector{Int}}     # per target, its state DOFs (empty for a parameter target)
    params::Vector{Tuple{Int, Int}}  # D146: (target position, parameter index) of each parameter target
    forcing::Union{Nothing, ForcingRuntime}
    cache::EpochSetRef
end
PlannedMap(name, F, targets, params = Tuple{Int, Int}[]) = PlannedMap(name, F, targets, params, nothing, EpochSetRef())
forcing_epochs(op::PlannedMap) = op.forcing === nothing ? Float64[] : discrete_epochs(op.forcing)

"""The forcing set the map document of `op` is evaluated with at `t` (`nothing`: the document's own)."""
map_forcing_set(op::PlannedMap, t) = op.forcing === nothing ? nothing : forcing_set_for(op.forcing, op.F.resid.prog, t, op.cache)

frozen_values(op::PlannedMap, u, p, t) = frozen_values(op.F, u, p, t, map_forcing_set(op, t))

param_writes(op::PlannedMap) = Int[i for (_, i) in op.params]
function apply_params!(op::PlannedMap, pout, u, p, t, Δ)
    isempty(op.params) && return pout
    vals = frozen_values(op, u, p, t)
    for (k, i) in op.params
        pout[i] = only(vals[k])
    end
    return pout
end
opname(op::PlannedMap) = op.name
mask_length(::PlannedMap, N) = 0
function apply!(op::PlannedMap, out, mask, u, p, t, Δ)
    eltype(u) === Float64 && eltype(p) === Float64 ||
        throw(UnsupportedError("map $(op.name): a planned map is evaluated in Float64 only"))
    for (ds, v) in zip(op.targets, frozen_values(op, u, p, t))
        isempty(ds) || (out[ds] .= v)     # a parameter target writes no state (D146)
    end
    return out
end
map_vjp!(op::PlannedMap, out_u, out_p, u, p, t, Δ, mask, w) =
    throw(UnsupportedError("map $(op.name): the adjoint of a planned map needs its map document's Jacobian, which plans do not yet hold (unsupported_map_adjoint)"))
map_jvp!(op::PlannedMap, out, u, p, t, Δ, mask, v_u, v_p) =
    throw(UnsupportedError("map $(op.name): the tangent of a planned map needs its map document's Jacobian, which plans do not yet hold (unsupported_map_adjoint)"))

"""
The [`ParamProduct`](@ref) of algebraic operator `name`'s product document
`kind` (`vjp` or `frozen_vjp`, spec/plan.md §6.6), whose source document has
the layout `Ls`, by the plan entry's input and output names.
"""
function param_product(name, kind, entry, Ls::DofLayout, pnames, doc)
    d = doc(name, kind)
    Lv = canonical_layout(d)
    d = bind_document(d, Lv, pnames, name)
    bad(msg) = throw(ConfigError("operator '$name': derived/$name.$kind.esm $msg"))
    src = layout_positions(n -> bad("does not declare state element $n"), Lv, Ls)
    # An input or output variable, by its unscoped name (EarthSciASTDiff
    # declares it in the model `VjpEval`).
    function var(v)
        xs = [x for x in keys(Lv.offset) if x == v || endswith(x, "." * v)]
        length(xs) == 1 || bad("declares $(length(xs)) variables named $v")
        return only(xs)
    end
    io = entry[kind]
    lam = zeros(Int, length(Ls.names))
    for (s, v) in io["lam"]
        haskey(Ls.offset, s) || bad("has an input for $s, which its source does not declare")
        x = var(String(v))
        n = prod(Ls.extents[s]; init = 1)
        prod(Lv.extents[x]; init = 1) == n || bad("has an input $v of another size than $s")
        for e in 1:n
            lam[Ls.offset[s] + e] = Lv.offset[x] + e
        end
    end
    out = Tuple{Int, Int}[]
    for (pn, v) in io["vjp"]
        x = var(String(v))
        append!(out, parameter_outputs(String(pn), pnames, Lv, x))
    end
    return ParamProduct(d, length(Lv.names), src, lam, out)
end

"""
The `(parameter index, output DOF)` pairs of parameter `pn`'s output
variable `x` in a product's layout `Lv`: a scalar's one, and a gridded
field's one per element (its parameters `pn[k]`, k the column-major element index, M4). An
array parameter the run does not differentiate is a constant of the run and
has none.
"""
function parameter_outputs(pn, pnames, Lv, x)
    k = findfirst(==(pn), pnames)
    k === nothing || return [(k, Lv.offset[x] + 1)]
    k = findfirst(n -> startswith(n, pn * "["), pnames)
    k === nothing && return Tuple{Int, Int}[]
    n = prod(Lv.extents[x]; init = 1)
    return [(k + e - 1, Lv.offset[x] + e) for e in 1:n]
end

"""
The [`HvpProduct`](@ref) of operator `name`'s second-order product document
`kind` (spec/plan.md §6.6, M4), by the plan entry's input and output names.
"""
function hvp_product(name, kind, entry, L::DofLayout, pnames, doc)
    d = doc(name, kind)
    Lv = canonical_layout(d)
    d = bind_document(d, Lv, pnames, name)
    bad(msg) = throw(ConfigError("operator '$name': derived/$name.$kind.esm $msg"))
    function var(v)
        xs = [x for x in keys(Lv.offset) if x == v || endswith(x, "." * v)]
        length(xs) == 1 || bad("declares $(length(xs)) variables named $v")
        return only(xs)
    end
    src = layout_positions(n -> bad("does not declare state element $n"), Lv, L)
    function block_length(s, x)
        n = prod(L.extents[s]; init = 1)
        prod(Lv.extents[x]; init = 1) == n || bad("wrong length for $x of $s")
        return n
    end
    function inputs(m)
        idx = zeros(Int, length(L.names))
        for (s, v) in m
            x = var(String(v))
            if s == "t"
                return [Lv.offset[x] + 1]
            end
            haskey(L.offset, s) || bad("has an input for $s, which is not a state")
            for e in 1:block_length(s, x)
                idx[L.offset[s] + e] = Lv.offset[x] + e
            end
        end
        return idx
    end
    io = entry[kind]
    # The state product is of first order: its cotangent input is the one
    # stage pair's `μ`, with no `w`.
    mu, w, outputs = kind == "vjp_u" ? ([inputs(io["lam"])], [inputs(Dict())], io["vjp"]) :
        ([inputs(m) for m in io["mu"]], [inputs(m) for m in io["w"]], io["hvp"])
    out = Tuple{Int, Int}[]
    for (c, v) in outputs
        x = var(String(v))
        if haskey(L.offset, c)
            for e in 1:block_length(c, x)
                push!(out, (L.offset[c] + e, Lv.offset[x] + e))
            end
        else
            append!(out, parameter_outputs(String(c), pnames, Lv, x))
        end
    end
    return HvpProduct(d, length(Lv.names), src, mu, w, out, EpochSetRef())
end

_with_forcing(op::PlannedOperator, F) = PlannedOperator(
    op.name, op.writes, op.structure, op.depends_on_t, op.linear_in_u, op.rhs, getfield(op, :jac), op.points, op.cache,
    op.layout, op.blockable, F, EpochSetRef(), EpochSetRef(), op.bandpts, op.time, op.time_points, op.time_rows, EpochSetRef(),
    op.class, op.column, op.sw, op.nparams, op.held, op.unlocated, op.cellblock, op.vjp, EpochSetRef(), op.hvp,
    op.unscattered_reads, op.restricted_jacobian, op.block_order, op.by_row, op.fprod
)

"""
    data_problem(file, F, tspan, builds = PassBuilds()) -> EsmProblem

EarthSciAST's problem of the plan's model with the run's providers (the
plan's `forcing` only), the one whose own solve a planned run reproduces
(spec/operator-interface.md §8.4.2 step 3, §8.4.5), built with the pass
switches of `builds` (D249).
"""
data_problem(file::EarthSciAST.EsmFile, F::ForcingRuntime, tspan, builds::PassBuilds = PassBuilds()) =
    build_problem(builds, file, tspan; compiler = :native, providers = F.providers, label = "model data")

"""
    data_initial_state(file, F, tspan, L, builds; fill = NaN) -> Vector{Float64}

EarthSciAST's initial state of `file`, the initial-state document (or an
edited copy of it), built with the providers of the data-fed parameters its
`ic` equations read (`F`, `nothing` in a plan with no forcing) by the plan's
`builds` (D249), in the canonical order of `L` (§8.4.5).
"""
function data_initial_state(file, F, tspan, L::DofLayout, builds::PassBuilds; fill = NaN)
    read = F === nothing ? Set{String}() : ic_read_names(EarthSciAST.flatten(file))
    providers = F === nothing ? Dict{String, Any}() : Dict{String, Any}(n => x for (n, x) in F.providers if n in read)
    prob = try
        build_problem(builds, file, tspan; fill, compiler = :native, providers)
    catch e
        e isa InterruptException && rethrow()
        throw(ConfigError("building the initial-state document failed: " * sprint(showerror, e)))
    end
    return initial_state_in_layout(prob.u0, prob.var_map, L) do n
        throw(ConfigError("the initial-state document has no state element $n"))
    end
end

function initial_state_in_layout(missing, u0::Vector{Float64}, vm, L::DofLayout)
    if vm isa EarthSciAST.StateLayout
        perm = slot_permutation(nothing, vm, L)
        perm === nothing || return u0[perm]
    end
    slots = Dict{String, Int}(String(k) => Int(v) for (k, v) in vm)
    return Float64[u0[get(() -> missing(n), slots, n)] for n in L.names]
end

bitwise_same(a, b) = length(a) == length(b) && all(i -> reinterpret(UInt64, a[i]) == reinterpret(UInt64, b[i]), eachindex(a))

"""
The operators whose Jacobian document, and whose time-derivative document,
the method of some node of the schedule may evaluate (spec/methods.md §18.5,
D288). An explicit method and the Theta method at θ = 0 evaluate neither, an
IMEX step only the implicit part's Jacobian, and only a Rosenbrock method the
time derivative. Any other node counts as evaluating both.
"""
function evaluated_documents(root)
    jacobian, time = Set{String}(), Set{String}()
    for node in allnodes(root)
        names = first.(operator_refs(node))
        tab = node.kind == "leaf" ? get(TABLEAUS, get(node.spec, "alg", ""), nothing) : nothing
        if tab === nothing
            union!(jacobian, names)
            union!(time, names)
            continue
        end
        explicit = tab.family === :explicit_rk || (tab.family === :theta && get(node.spec, "theta", nothing) == 0)
        implicit = tab.family === :imex && haskey(node.spec, "imex") ? _names_in(get(node.spec["imex"], "implicit", nothing)) : names
        explicit || union!(jacobian, implicit)
        tab.family === :rosenbrock && union!(time, names)
    end
    return (; jacobian, time)
end

# All uses must be ordinary, globally advanced explicit leaves. Other schedule
# nodes, local lane programs and shifted switching documents build eagerly.
function explicit_jacobian_candidates(root)
    eligible, eager = Set{String}(), Set{String}()
    for node in allnodes(root)
        alg = get(TABLEAUS, get(node.spec, "alg", ""), nothing)
        explicit = is_leaflike(node) && alg !== nothing && alg.family === :explicit_rk &&
            get(get(node.spec, "control", Dict()), "dt_scope", "auto") in ("auto", "global")
        union!(explicit ? eligible : eager, first.(operator_refs(node)))
        union!(eager, first.(frozen_refs(node)))
    end
    return setdiff(eligible, eager)
end

function jacobian_entries(entry, restricted)
    bands = entry["structure"]["bands"]
    return restricted ? [b for b in bands if b["col"] in entry["writes"]] : bands
end

# Prove that skipping the compiled document cannot hide a different input
# signature. More general documents fall back to the normal eager builder.
function deferable_jacobian(flat, r, bands)
    ext(v) = Int[Int(flat.index_sets[x].size) for x in something(v.shape, String[])]
    fed = Set(fed_parameters(flat))
    params = Dict(s.name => s.default for s in EarthSciAST.parameters(r.prog))
    for (n, v) in flat.parameters
        n in fed && continue
        isempty(ext(v)) || continue
        v.default isa Real && haskey(params, n) && isequal(Float64(v.default), params[n]) || return false
    end
    slots = Dict(s.name => s.shape for s in EarthSciAST.forcing_slots(r.prog))
    for n in fed
        get(slots, n, nothing) == ext(flat.parameters[n]) || return false
    end
    states = Dict(b.name => collect(Int, b.shape) for b in EarthSciAST.state_layout(r.prog))
    for (n, shape) in states
        haskey(flat.state_variables, n) && ext(flat.state_variables[n]) == shape || return false
    end
    for (k, raw) in enumerate(bands)
        b = BandEntry(raw)
        haskey(states, b.row) && haskey(states, b.col) || return false
        field = get(flat.state_variables, "JacobianEval.J_$k", nothing)
        field !== nothing && ext(field) == vcat(states[b.row], Int[hi for (_, _, hi) in b.contracted]) || return false
    end
    return true
end

function deferred_document(path, src, name, tspan, layout, pnames, builds::PassBuilds, threads::Int = 1)
    kv, store, invs = current_kept(), current_store(), current_invariant_docs()
    return DeferredBuild{PlanDocument}() do
        with_plan_inputs(kv, store, invs) do
            bind_document(build_plan_document(path, name, tspan; builds, json = src, threads), layout, pnames, name)
        end
    end
end

"""The [`PlannedOperator`](@ref) of plan entry `entry` (spec/plan.md §3) on its built documents (`time` its time-derivative document, or `nothing`)."""
function planned_operator(
        name, entry, L::DofLayout, r::PlanDocument, j::Union{Nothing, PlanDocument, DeferredBuild{PlanDocument}}, time = nothing, sw = nothing;
        nparams::Int, docjson = nothing, held = nothing, unlocated = false, shapes = nothing,
        vjp = nothing, hvp = Dict{String, HvpProduct}(), restricted = false, fprod = Dict{String, Any}()
    )
    st = entry["structure"]
    column = nothing
    if haskey(st, "column") && docjson !== nothing
        axis = String(st["column"]["axis"])
        vertical = Set{String}([axis; String.(get(st["column"], "faces", Any[]))])
        other = Set{String}(String.(get(st["column"], "other", Any[])))
        dims = Dict{String, Tuple{Vector{Tuple{Int, Symbol}}, Vector{Tuple{String, Int}}}}()
        for x in keys(L.offset)
            sh, ext = String.(declared_shape(docjson, x, name)), L.extents[x]
            (length(sh) == length(ext) && count(in(vertical), sh) <= 1) || continue
            roles = [(ext[i], a in vertical ? :vertical : a in other ? :other : :horizontal) for (i, a) in enumerate(sh)]
            dims[x] = (roles, [(a, ext[i]) for (i, a) in enumerate(sh) if !(a in vertical) && !(a in other)])
        end
        column = (axis, dims)
    end
    cellblock = nothing
    # The plan gives `structure.block` to an operator whose coupling is
    # pointwise (spec/plan.md §5.4, D224), whatever its locality class.
    if haskey(st, "block") && shapes !== nothing
        cellblock = (collect(String, get(st["block"], "cell_axes", ())), shapes)
    end
    # An operator run only frozen has no Jacobian document (D151): it gives
    # `rhs` only, and its bands are never scattered.
    entries = j === nothing ? Any[] : jacobian_entries(entry, restricted)
    unscattered = Int[]
    if restricted
        for c in unique(String(b["col"]) for b in st["bands"] if !(b["col"] in entry["writes"]))
            haskey(L.offset, c) && append!(unscattered, _var_dofs(L, c))
        end
    end
    bands = BandEntry[BandEntry(b) for b in entries]
    w = state_dofs(L, String.(entry["writes"]))
    operators = j === nothing ? nothing : band_operators(entries, r.path)
    make_bandpts() = band_points(L, bands; operators)
    bandpts = j isa DeferredBuild ? DeferredPoints{4}(make_bandpts) : make_bandpts()
    make_points() = scatter_points(resolve(j), bands, bandpts, L, name)
    points = j isa DeferredBuild ? DeferredPoints{3}(make_points) : make_points()
    # §6.7: field J_k of the time-derivative document is over its row
    # variable's extents; cell f adds into that variable's cell f.
    tpoints = NTuple{3, Int}[]
    trows = String[]
    if time !== nothing
        haskey(st, "time_bands") ||
            throw(ConfigError("operator '$name': the plan gives derived/$name.time_derivative.esm but no structure.time_bands"))
        for (k, b) in enumerate(st["time_bands"])
            row = String(b["row"])
            haskey(L.extents, row) || throw(ConfigError("operator '$name': time band $k's row $row is not a state"))
            push!(trows, row)
            ext, offset = L.extents[row], L.offset[row]
            field = "JacobianEval.J_$k"
            block = get(time.slots.blocks, field, nothing)
            if block !== nothing && block[2] == ext
                for (f, slot) in enumerate(block_slots(time.slots, field))
                    push!(tpoints, (k, slot, offset + f))
                end
            else
                for (f, c) in enumerate(cells(ext))
                    e = element_name(field, c)
                    slot = get(time.slots, e) do
                        throw(ConfigError("operator '$name': derived/$name.time_derivative.esm has no band field element $e"))
                    end
                    push!(tpoints, (k, slot, offset + f))
                end
            end
        end
    end
    return PlannedOperator(
        String(name), w, planned_structure(entry, L), Bool(st["depends_on_t"]), Bool(st["linear_in_u"]), r, j, points,
        BandCache(), L, _blockable(entry), nothing, EpochSetRef(), EpochSetRef(),
        bandpts, time, tpoints, trows, EpochSetRef(), String(get(entry["locality"], "class", "")), column, sw,
        nparams, held, unlocated, cellblock, vjp, EpochSetRef(), hvp, unscattered, restricted, _block_order(entry),
        DeferredBuild{Tuple{Vector{Int}, Vector{Int}}}(() -> points_by_row(points, length(L.names))), fprod
    )
end

"""
A `structure.block`'s elimination order (spec/plan.md §5.4, D246): its `vars`,
or a `cell_block` one's `elements`, each a variable and its indices along the
axes that are not the cells'. Empty without a block.
"""
function _block_order(entry)
    block = get(entry["structure"], "block", nothing)
    block === nothing && return Tuple{String, Vector{Int}}[]
    _blockable(entry) && return [(String(x), Int[]) for x in block["vars"]]
    return [(String(x), Vector{Int}(at)) for (x, at) in get(block, "elements", ())]
end

"""
    _element_dofs(o::PlannedOperator) -> Vector{UnitRange{Int}}

The model DOFs over the cells of each entry of `o`'s elimination order. Those
of a `cell_block`'s element follow each other when its variable holds the cell
axes as its first axes; an element of another variable, or of one that is not a
state, is left out (spec/methods.md §4.2).
"""
function _element_dofs(o::PlannedOperator)
    L = o.layout
    order = [e for e in o.block_order if haskey(L.offset, first(e))]
    o.blockable && return [_var_dofs(L, x) for (x, _) in order]
    axes, shapes = o.cellblock
    held = state_shapes(shapes)
    nd = length(axes)
    order = [(x, at) for (x, at) in order if length(held[x]) >= nd && held[x][1:nd] == axes]
    return map(order) do (x, at)
        ext = L.extents[x]
        cells = prod(ext[1:nd])
        skip = sum((at[d] - 1) * prod(ext[(nd + 1):(nd + d - 1)]; init = 1) for d in eachindex(at); init = 0)
        first(_var_dofs(L, x)) .+ cells * skip .+ (0:(cells - 1))
    end
end

function scatter_points(j, bands, bandpts, L, name)
    # The band fields: JacobianEval.J_k over the row's extents and the
    # contracted dimensions (spec/plan.md §6.2), column-major.
    fields = map(enumerate(bands)) do (k, b)
        ext = vcat(L.extents[b.row], Int[hi for (_, _, hi) in b.contracted])
        f = "JacobianEval.J_$k"
        blk = get(j.slots.blocks, f, nothing)
        blk !== nothing && blk[2] == ext && return collect(something(block_slots(j.slots, f)))
        Int[
            get(j.slots, element_name("JacobianEval.J_$k", c)) do
                throw(ConfigError("operator '$name': derived/$name.jacobian.esm has no band field element $(element_name("JacobianEval.J_$k", c))"))
            end for c in cells(ext)
        ]
    end
    return NTuple{3, Int}[(fields[k][f], row, col) for (k, f, row, col) in bandpts]
end

"""
Whether a planned operator's leaf storage can be block diagonal, one
element per state per cell: a `block` (its coupling pointwise, D224) of class
`block_diagonal`. A `cell_block` structure keeps elements along other axes
inside a cell's block (D123); a solve takes its blocks from the plan
instead ([`solve_blocks`](@ref)).
"""
_blockable(entry) = haskey(entry["structure"], "block") && entry["structure"]["class"] == "block_diagonal"

"""
The structure of a planned operator: the structure a leaf of this operator
alone has (spec/operator-interface.md §8.3). It is `block_diagonal` when the
operator has a `structure.block` of class `block_diagonal` and the state variables it
writes are all arrays of one shape (`ncells` its cells) or all scalars
(`ncells` = 1), with `n` the number of those variables; otherwise `dense`.
The model's other states do not matter. A leaf of several planned operators
takes its structure from all of its state variables ([`bind_planned_leaf`](@ref)).
"""
function planned_structure(entry, L::DofLayout)
    st = entry["structure"]
    _blockable(entry) || return DenseStructure()
    return block_structure(L, unique(String.(entry["writes"])))
end

"""
The storage of a pointwise state over the state variables `vars` of layout
`L` (spec/operator-interface.md §8.3): `block_diagonal` when they are all
arrays of one shape (`ncells` its cells) or all scalars (`ncells` = 1), with
`n` the number of variables; otherwise (or with none) `dense`.
"""
function block_structure(L::DofLayout, vars)
    isempty(vars) && return DenseStructure()
    exts = [L.extents[x] for x in vars]
    all(==(first(exts)), exts) || return DenseStructure()
    return BlockDiagonalStructure(prod(first(exts); init = 1), length(vars))
end

"""The DOFs of variable `x` of layout `L`, column-major."""
_var_dofs(L::DofLayout, x) = (L.offset[x] + 1):(L.offset[x] + prod(L.extents[x]; init = 1))

"""
[`block_structure`](@ref) of a leaf of the model DOFs `dofs` with the state
variables `held` ([`dofs_by_variable`](@ref)): over whole variables as there,
and over a group's elements of them (D196) when every variable has the same
extents and holds the same elements, `ncells` their number.
"""
function block_structure(L::DofLayout, held, dofs)
    all(((x, at),) -> length(at) == length(_var_dofs(L, x)), held) && return block_structure(L, first.(held))
    x1, at1 = first(held)
    all(((x, _),) -> L.extents[x] == L.extents[x1], held) || return DenseStructure()
    elements(x, at) = (dofs[q] - L.offset[x] for q in at)
    all(((x, at),) -> length(at) == length(at1) && all(splat(==), zip(elements(x, at), elements(x1, at1))), held) ||
        return DenseStructure()
    return BlockDiagonalStructure(length(at1), length(held))
end

plan_adjoint(plan, adjoint) = adjoint === nothing ? get(get(plan, "output", Dict()), "adjoint", nothing) : adjoint

"""
    build_plan_run(dir; saveat = nothing, tspan = nothing, cache = nothing, eager_jacobians = false, adjoint = nothing, array_parameters = false, passes = nothing) -> (Run, PlanProblem)

A run of the plan in `dir` (spec/operator-interface.md §8, spec/toy-problems.md
§4): its operators built by [`plan_problem`](@ref), its resolved schedule and
step, over the plan's `time`. A caller's `tspan` other than the plan's is
refused (the plan is stale, spec/plan.md §3). Run it with [`forward!`](@ref).
Set `eager_jacobians = true` to validate every native Jacobian build during setup.
The plan's `output.adjoint` supplies the adjoint. For a plan without sinks,
pass the run config's `adjoint` to run its adjoint.
`threads` bounds parallelism within a full-domain RHS via [`plan_problem`](@ref)
and across the units of a leaf with `dt_scope` `cell` or `shard`
(spec/partitioning.md §4, D99). `array_parameters` and `passes` (the
optimization-pass switches, D249) are [`plan_problem`](@ref)'s. `whole_state` is for tests only: scoped leaves
evaluate their operators over the whole state instead of their lane programs
(the oracle of spec/partitioning.md §9.3).
"""
function build_plan_run(
        dir::AbstractString; saveat = nothing, tspan = nothing, cache = nothing, model = nothing,
        cache_root = nothing, url_overrides = Dict{String, String}(), threads::Integer = 1, whole_state::Bool = false,
        eager_jacobians::Bool = false, adjoint = nothing, array_parameters = false, passes = nothing, initial_fill = NaN
    )
    pp = plan_problem(dir; cache, model, cache_root, url_overrides, threads, eager_jacobians, adjoint, array_parameters, passes, initial_fill)
    prob, plan = pp.prob, pp.plan
    # Restart files (spec/run-config.md §7.3, D198) are written and read by
    # the Rust runtime only, so far.
    haskey(plan, "restart") && throw(
        UnsupportedError(
            "the plan's restart: restart files are implemented in the Rust runtime only (D198)"
        )
    )
    if tspan !== nothing && (Float64(tspan[1]), Float64(tspan[2])) != prob.tspan
        throw(ConfigError("run interval $(tspan) differs from the plan's time $(prob.tspan): the plan is stale (spec/plan.md §3)"))
    end
    config = Dict{String, Any}(
        "esm_integrator" => plan["esm_integrator"], "schedule" => plan["schedule"], "step" => plan["step"]
    )
    # build_run makes the forcing epochs' starts tstops (§8.4.3).
    adjoint = plan_adjoint(plan, adjoint)
    adjoint === nothing || (config["adjoint"] = adjoint)
    haskey(plan, "backend") && (config["backend"] = plan["backend"])  # run-config §7.5, D202
    output = planned_output(plan, pp.layout, prob.tspan)
    run = build_run(config; tspan = prob.tspan, saveat, prob, partition = get(plan, "partition", nothing), threads, whole_state, planned_output = output)
    # The forcing gradients' stores (spec/run-config.md §7.2, D286): an
    # existing one is refused here.
    go = get(plan, "gradient_output", nothing)
    if go !== nothing && !isempty(run.wrt_forcing)
        for st in values(go["stores"])
            path = joinpath(String(go["path"]), String(st["path"]))
            ispath(path) && throw(ConfigError("forcing gradient store $path exists (spec/run-config.md §7.2)"))
        end
        run.gradient_output = go
    end
    return run, pp
end

"""
    layout_dofs(pp::PlanProblem, layout) -> Vector{Int}

The canonical DOFs of the variables `layout` lists, each variable's cells
column-major, in the listed order (spec/toy-problems.md §4.3).
"""
function layout_dofs(pp::PlanProblem, layout)
    return reduce(vcat, (variable_dofs(pp.prob, String(x)) for x in layout); init = Int[])
end
