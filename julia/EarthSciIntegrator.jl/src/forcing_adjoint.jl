# Gradients with respect to forcing data (spec/adjoint.md §6.3, D286;
# spec/operator-interface.md §8.4.6): the forcing products of the planned
# operators, the per-record accumulators of the reverse pass, the records'
# completion, and the in-memory and Zarr results.

"""
    ForcingBox

A forcing output's box in its parameter's buffer (spec/plan.md §6.6, D286),
laid out when its product is bound: `base` the buffer element (0-based,
column-major over the declared shape, record axis included) of the box's
first element, and `jumps` the `(period, skip)` of each dimension the box
does not span, first dimension first: after each `period` box elements the
next buffer element is `skip` further on.
"""
struct ForcingBox
    base::Int
    jumps::Vector{Tuple{Int, Int}}
end

"""
    forcing_box(box, full, len, bad) -> Union{ForcingBox, Nothing}

The layout of an output of `len` elements for a parameter whose buffer has
the declared shape `full`: the plan entry's box `box` (`offset` and
`shape`), checked to lie inside the buffer and to have `len` elements;
`nothing` for the whole buffer (no box, or a box that spans it), checked
to have `len` elements. `bad` reports a failed check.
"""
function forcing_box(box, full, len, bad)
    if box === nothing
        len == prod(full; init = 1) || bad("has $len elements, not its buffer's $(prod(full; init = 1))")
        return nothing
    end
    offset, shape = Int.(box["offset"]), Int.(box["shape"])
    length(offset) == length(shape) == length(full) &&
        all(d -> 0 <= offset[d] <= full[d] && 0 <= shape[d] <= full[d] - offset[d], eachindex(full)) ||
        bad("has a box (offset $offset, shape $shape) outside its buffer's shape $full")
    base, stride, volume = 0, 1, 1
    jumps = Tuple{Int, Int}[]
    for d in eachindex(full)
        base += offset[d] * stride
        volume *= shape[d]
        shape[d] == full[d] || push!(jumps, (volume, (full[d] - shape[d]) * stride))
        stride *= full[d]
    end
    len == volume || bad("has $len elements, not its box's $volume")
    return isempty(jumps) ? nothing : ForcingBox(base, jumps)
end

"""The buffer element (from 0) of the box's element `l` (from 0)."""
box_element(bx::ForcingBox, l::Int) = bx.base + l + sum((l ÷ period * skip for (period, skip) in bx.jumps); init = 0)

"""
    ForcingProduct

An operator's forcing product document (`vjp_forcing`, `hess_forcing` or
`ft_vjp_forcing`, spec/plan.md §6.6) bound to its own layout of `n` DOFs, as
an [`HvpProduct`](@ref) is: `src` the slot DOFs of the model DOFs, `mu[i]` and
`w[i]` the DOFs of stage pair `i`'s inputs (a `vjp_forcing` document has one
pair, its cotangent input in `mu[1]` and no `w`), and `outs` each matched
parameter's output, `(name, offset, length, box)`: the elements of its box
of the buffer (record axis included, spec/plan.md §6.6) at output DOFs
`offset + 1 … offset + length`, `box` its [`ForcingBox`](@ref), checked
against the buffer when the product is bound, or `nothing` for the whole
buffer.
"""
struct ForcingProduct
    doc::PlanDocument
    n::Int
    src::Vector{Int}
    mu::Vector{Vector{Int}}
    w::Vector{Vector{Int}}
    outs::Vector{Tuple{String, Int, Int, Union{Nothing, ForcingBox}}}
    fs::EpochSetRef
    # The switching shifts of its shifted form (spec/methods.md §16.7, D254):
    # `(slot, p index, cells)`, empty for the plan's own document.
    shifts::Vector{NTuple{3, Int}}
    scratch::ScratchVectors          # input vectors of `n` DOFs
end
ForcingProduct(doc, n, src, mu, w, outs, fs, shifts = NTuple{3, Int}[]) = ForcingProduct(doc, n, src, mu, w, outs, fs, shifts, ScratchVectors())

"""
The [`ForcingProduct`](@ref) of operator `name`'s document `kind`, by the plan
entry's input and output names, its outputs laid out in the buffers of the
data layer `F` (each box checked here, once).
"""
function forcing_product(name, kind, entry, L::DofLayout, pnames, doc, F)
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
    function inputs(m)
        idx = zeros(Int, length(L.names))
        for (s, v) in m
            x = var(String(v))
            s == "t" && return [Lv.offset[x] + 1]
            haskey(L.offset, s) || bad("has an input for $s, which is not a state")
            for e in 1:prod(L.extents[s]; init = 1)
                idx[L.offset[s] + e] = Lv.offset[x] + e
            end
        end
        return idx
    end
    io = entry[kind]
    mu, w, outkey = kind == "vjp_forcing" ? ([inputs(io["lam"])], [Int[]], "vjp") :
        ([inputs(m) for m in io["mu"]], [inputs(m) for m in io["w"]], "hvp")
    outs = Tuple{String, Int, Int, Union{Nothing, ForcingBox}}[]
    boxes = get(io, "boxes", Dict{String, Any}())
    for pn in sort!(collect(String, keys(io[outkey])))
        x = var(String(io[outkey][pn]))
        len = prod(Lv.extents[x]; init = 1)
        (F !== nothing && haskey(F.shapes, pn)) || bad("has an output for $pn, which the plan's data does not read")
        bx = forcing_box(get(boxes, pn, nothing), F.shapes[pn], len, msg -> bad("output for $pn $msg"))
        push!(outs, (pn, Lv.offset[x], len, bx))
    end
    return ForcingProduct(d, length(Lv.names), src, mu, w, outs, EpochSetRef())
end

"""
    ForcingAdjoint

The forcing cotangents of one reverse pass (spec/adjoint.md §6.3): for each
matched parameter `names`, its records' f64 accumulators by anchor (model
time; `-Inf` for a `const` parameter's one record), the records the run's
epochs give it with the start of the earliest epoch holding each, the
records completed so far, and the Zarr stores when the run writes them.
"""
mutable struct ForcingAdjoint
    F::ForcingRuntime
    names::Vector{String}
    acc::Dict{String, Dict{Float64, Vector{Float64}}}
    # Per parameter, the records not yet complete as `(earliest epoch start,
    # anchor)`, ascending: the reverse pass completes them from the end, so a
    # completion looks at the records it completes and at most one more.
    pending::Dict{String, Vector{Tuple{Float64, Float64}}}
    anchors::Dict{Tuple{String, Int}, Vector{Float64}}
    done::Dict{String, Vector{Tuple{Float64, Vector{Float64}}}}
    sink::Any
    lock::ReentrantLock
end

const CONST_RECORD = -Inf

"""
The anchors, in model time, of the records parameter `n`'s buffer of epoch
`k` holds, in record-axis order (spec/operator-interface.md §8.4.6): EarthSciAST's
`provider_sample_times` of its provider at the epoch's start. A provider
that reports none (a `const` source) gives `[CONST_RECORD]`, whose time is
NaN; a discrete source that does not refresh during the run still reports
its record's anchor.
"""
function epoch_record_times(F::ForcingRuntime, n::String, k::Int)
    ts = try
        Float64.(EarthSciAST.provider_sample_times(F.providers[n], F.epochs[k]))
    catch e
        e isa InterruptException && rethrow()
        throw(ConfigError("data-fed parameter $n: reading its record times at model time $(F.epochs[k]) s failed: " * sprint(showerror, e)))
    end
    isempty(ts) && return [CONST_RECORD]
    length(ts) == F.records[n] ||
        throw(ConfigError("data-fed parameter $n: its sample at model time $(F.epochs[k]) s holds $(length(ts)) records, not $(F.records[n])"))
    return ts
end

function ForcingAdjoint(F::ForcingRuntime, names::Vector{String}, sink = nothing)
    A = ForcingAdjoint(
        F, names, Dict(n => Dict{Float64, Vector{Float64}}() for n in names), Dict{String, Vector{Tuple{Float64, Float64}}}(),
        Dict{Tuple{String, Int}, Vector{Float64}}(), Dict(n => Tuple{Float64, Vector{Float64}}[] for n in names), sink, ReentrantLock()
    )
    for n in names
        f = Dict{Float64, Float64}()
        for k in eachindex(F.epochs)
            ts = A.anchors[(n, k)] = epoch_record_times(F, n, k)
            for a in ts
                f[a] = min(get(f, a, Inf), F.epochs[k])
            end
        end
        A.pending[n] = sort!([(B, a) for (a, B) in f])
    end
    return A
end

"""Elements per record of parameter `n`'s buffer."""
record_length(F::ForcingRuntime, n) = prod(F.shapes[n]; init = 1) ÷ F.records[n]

# The scale of the calls that follow on this task (the factor a method adjoint
# applies to a parameter cotangent, sdirk.jl), 1 by default.
const FORCING_SCALE_KEY = :esi_forcing_scale
forcing_scale() = get(task_local_storage(), FORCING_SCALE_KEY, 1.0)::Float64
with_forcing_scale(f, s::Float64) = task_local_storage(f, FORCING_SCALE_KEY, s * forcing_scale())

"""
The forcing products' work (spec/plan.md §6.6, D286): outputs added into
records (one per matched parameter per call) and their elements (each
output's box).
"""
const FORCING_WORK = (
    outputs = Threads.Atomic{Int}(0), elements = Threads.Atomic{Int}(0),
    completions = Threads.Atomic{Int}(0), checks = Threads.Atomic{Int}(0),
)

"""The array parameters' elements the shards' adjoints have held so far, for the tests."""
const SHARD_ELEMENTS = Threads.Atomic{Int}(0)

"""`(outputs, elements)` added into forcing records so far (see [`FORCING_WORK`](@ref))."""
forcing_work() = (FORCING_WORK.outputs[], FORCING_WORK.elements[])

"""
`(completions, checks)` so far: the completions of forcing records the
reverse passes made ([`complete_records!`](@ref)), and the records they
compared with the pass's time.
"""
forcing_completion_work() = (FORCING_WORK.completions[], FORCING_WORK.checks[])

"""
    ShardShare

What one shard of a leaf adds to the gradients of gridded parameters and of
forcing (spec/partitioning.md §11): the elements the shard contributes to, of the
parameter vector (`fields`) and per forcing parameter and record anchor
(`records`). Shards run on any task, so each keeps its own, and
[`merge_share!`](@ref) adds them in shard order. `slots` is a call's parameters: the number of records, and where
the epoch's records are in `records`; zeros for one the gradient does not want.
"""
mutable struct ShardShare
    A::Union{Nothing, ForcingAdjoint}
    fields::Dict{Int, Float64}
    records::Vector{Tuple{String, Float64, Dict{Int, Float64}}}
    slots::Vector{NTuple{3, Int}}
end
ShardShare() = ShardShare(nothing, Dict{Int, Float64}(), Tuple{String, Float64, Dict{Int, Float64}}[], NTuple{3, Int}[])

# The share of the shard whose adjoint this task takes, if any.
const SHARD_SHARE_KEY = :esi_shard_share
shard_share() = get(task_local_storage(), SHARD_SHARE_KEY, nothing)::Union{Nothing, ShardShare}

"""Where the share keeps the record of parameter `n` with anchor `a`."""
function share_record!(s::ShardShare, n::String, a::Float64)
    for (i, (m, b, _)) in enumerate(s.records)
        m == n && b == a && return i
    end
    push!(s.records, (n, a, Dict{Int, Float64}()))
    return length(s.records)
end

_add_share!(s::ShardShare, i::Int, e::Int, v::Float64) = _add_share!(s.records[i][3], e, v)
function _add_share!(acc::Dict{Int, Float64}, e::Int, v::Float64)
    iszero(v) && return nothing
    acc[e] = get(acc, e, 0.0) + v
    return nothing
end

"""
    add_contributions!(product, A, outputs, t)

Adds a lane product's contributions to the task's [`ShardShare`](@ref):
`outputs` lists its parameters and whether each has two records, and `product(add)`
hands `add(f, e, v)` each contribution `v` to element `e` (from 0) of the buffer
of output `f` of a call at `t` (spec/operator-interface.md §8.4.6).
"""
function add_contributions!(product, A::ForcingAdjoint, outputs, t)
    s = shard_share()::ShardShare
    s.A = A
    empty!(s.slots)
    ks, kt = forcing_key(A.F, t)
    for (n, two) in outputs
        if insorted(n, A.names)
            ts = A.anchors[(n, two ? kt : ks)]
            push!(s.slots, (length(ts), share_record!(s, n, ts[1]), share_record!(s, n, ts[end])))
        else
            push!(s.slots, (0, 0, 0))
        end
    end
    scale = forcing_scale()
    count = Ref(0)
    product() do f, e, v
        R, first, second = s.slots[f]
        R == 0 && return nothing
        count[] += 1
        _add_share!(s, e % R == 0 ? first : second, e ÷ R + 1, scale * v)
    end
    Threads.atomic_add!(FORCING_WORK.outputs, length(s.slots))
    Threads.atomic_add!(FORCING_WORK.elements, count[])
    return nothing
end

"""The number of scalar parameters, which come before the array parameters' elements in `p`."""
scalar_parameters(pnames) = something(findlast(n -> !endswith(n, ']'), pnames), 0)

"""
    add_totals!(f, out)

Adds parameter totals: `f(add)` hands `add(q, v)` each contribution `v` to
parameter `q`. In a shard's adjoint `out` holds the scalar parameters only, and
the array parameters' elements go to the task's [`ShardShare`](@ref), times the
factor the step gives the call.
"""
function add_totals!(f, out)
    s, scale = shard_share(), forcing_scale()
    f() do q, v
        if q <= length(out)
            out[q] += v
        else
            _add_share!((s::ShardShare).fields, q, scale * v)
        end
        return nothing
    end
    return out
end

"""Adds a shard's contributions to the parameter gradient `p̄` and the forcing gradient's records."""
function merge_share!(s::ShardShare, p̄)
    Threads.atomic_add!(SHARD_ELEMENTS, length(s.fields))
    for (q, v) in s.fields
        p̄[q] += v
    end
    A = s.A
    A === nothing && return nothing
    lock(A.lock) do
        for (n, a, values) in s.records
            acc = get!(() -> zeros(record_length(A.F, n)), A.acc[n], a)
            for (e, v) in values
                acc[e] += v
            end
        end
    end
    return nothing
end

"""
Adds the slot cotangent of parameter `n` of a call at `t`, its `len`
elements at `du[perm[off + e]]`, into the records of the epoch whose buffer
the call took (spec/operator-interface.md §8.4.1, §8.4.6), times `scale`:
the elements of the box `bx` (a [`ForcingBox`](@ref), checked when its
product was bound), or of the whole buffer when `bx` is `nothing`. The
buffer's elements outside the box are not touched.
"""
function accumulate_forcing!(A::ForcingAdjoint, n::String, t, du, perm, off::Int, scale::Float64, len::Int, bx::Union{Nothing, ForcingBox})
    F = A.F
    Threads.atomic_add!(FORCING_WORK.outputs, 1)
    Threads.atomic_add!(FORCING_WORK.elements, len)
    ks, kt = forcing_key(F, t)
    R = F.records[n]
    k = R == 2 ? kt : ks
    ts = A.anchors[(n, k)]
    m = record_length(F, n)
    s = shard_share()
    if s !== nothing
        s.A = A
        for l in 0:(len - 1)
            e = bx === nothing ? l : box_element(bx, l)
            _add_share!(s, share_record!(s, n, ts[e % R + 1]), e ÷ R + 1, scale * du[perm[off + l + 1]])
        end
        return nothing
    end
    lock(A.lock)
    try
        accs = A.acc[n]
        for r in 1:R
            acc = get(accs, ts[r], nothing)
            acc === nothing && (acc = accs[ts[r]] = zeros(m))
            if bx === nothing
                _add_whole!(acc, du, perm, off, scale, m, R, r)
            else
                _add_box!(acc, du, perm, off, scale, len, bx, R, r)
            end
        end
    finally
        unlock(A.lock)
    end
    return nothing
end

function _add_whole!(acc, du, perm, off, scale, m, R, r)
    if scale == 1.0
        @inbounds for s in 1:m
            acc[s] += du[perm[off + (s - 1) * R + r]]
        end
    else
        @inbounds for s in 1:m
            acc[s] += scale * du[perm[off + (s - 1) * R + r]]
        end
    end
    return nothing
end

# Walks the box column-major, its first dimension innermost; `e` is the
# buffer element (0-based) of box element `l`.
function _add_box!(acc, du, perm, off, scale, len, bx::ForcingBox, R, r)
    e = bx.base
    @inbounds for l in 1:len
        if e % R == r - 1
            x = du[perm[off + l]]
            acc[e ÷ R + 1] += scale == 1.0 ? x : scale * x
        end
        e += 1
        for (period, skip) in bx.jumps
            l % period == 0 || break
            e += skip
        end
    end
    return nothing
end

const FORCING_KINDS = Dict(:vjp => "vjp_forcing", :hess => "hess_forcing", :ft => "ft_vjp_forcing")

forcing_active(op::PlannedOperator) = op.forcing !== nothing && op.forcing.adjoint !== nothing
forcing_active(o::LeafOperator) = forcing_active(o.op)
forcing_active(o::PartOperator) = forcing_active(o.op)

function forcing_cotangent!(o::LeafOperator, kind::Symbol, x, p, t, v)
    return with_full_state(o, x) do u
        N = length(u)
        spread = kind === :hess ? with_spread_pairs : with_spread
        spread(vm -> forcing_cotangent!(o.op, kind, u, p, t, vm), o, v, N)
    end
end

forcing_cotangent!(o::PartOperator, kind::Symbol, x, p, t, v) =
    forcing_cotangent!(o.op, kind, _full(o, x), p, t, kind === :hess ? _pairs(o, v) : _spread(o, v))

function forcing_cotangent!(op::PlannedOperator, kind::Symbol, u, p, t, x)
    F = op.forcing
    A = F.adjoint
    FP = get(op.fprod, FORCING_KINDS[kind], nothing)
    if FP === nothing
        # The planner gives a product to every operator that reads a matched
        # parameter (spec/plan.md §6.6).
        reads = op_forcing_names(op)
        any(n -> insorted(n, A.names), reads) && throw(
            UnsupportedError("operator $(op.name): the plan gives it no $(FORCING_KINDS[kind]) product, and it reads a parameter of the forcing gradient")
        )
        return nothing
    end
    # A step in a mode of its switching surfaces takes the product in its
    # shifted form (spec/methods.md §16.7, D254), as `vjp_p!` does.
    ref = FP.fs
    S = shifted_product(op, FORCING_KINDS[kind], p)
    S === nothing || ((FP, ref) = S)
    pairs = kind === :vjp ? ((x, nothing),) : kind === :ft ? ((x, 1.0),) : x
    length(pairs) <= length(FP.mu) ||
        throw(UnsupportedError("a forcing product of $(length(FP.mu)) stages called with $(length(pairs)) pairs"))
    return _forcing_product!(op, A, FP, ref, u, p, t, pairs)
end

# Behind a call of its own: a planned operator's `fprod` and its runtime's
# `adjoint` are untyped, and the loops here visit every DOF and element.
function _forcing_product!(op::PlannedOperator, A::ForcingAdjoint, FP::ForcingProduct, ref, u, p, t, pairs)
    fs = forcing_set_for(op.forcing, FP.doc.prog, t, ref)
    scale = forcing_scale()
    with_zeros(FP.scratch, FP.n) do U
        U[FP.src] = u
        place_pairs!(U, FP.mu, FP.w, pairs)
        evaluate(FP.doc, U, p, t, fs, FP.shifts) do du
            perm = FP.doc.perm
            for (n, off, len, bx) in FP.outs
                insorted(n, A.names) || continue
                accumulate_forcing!(A, n, t, du, perm, off, scale, len, bx)
            end
        end
    end
    return nothing
end

"""
The first of the forcing products `kinds` that operator `op` lacks when its
right-hand side reads a parameter of the forcing gradient `wrt_forcing`
(sorted), or `nothing`.
"""
missing_forcing_product(o::Union{LeafOperator, PartOperator}, kinds, wrt_forcing) = missing_forcing_product(o.op, kinds, wrt_forcing)
function missing_forcing_product(op::PlannedOperator, kinds, wrt_forcing)
    any(n -> insorted(n, wrt_forcing), op_forcing_names(op)) || return nothing
    return findfirst_missing(k -> haskey(op.fprod, k), kinds)
end
missing_forcing_product(op, kinds, wrt_forcing) = nothing
findfirst_missing(has, kinds) = (i = findfirst(!has, kinds); i === nothing ? nothing : kinds[i])

"""The data-fed parameters operator `op`'s right-hand-side document reads."""
op_forcing_names(op::PlannedOperator) =
    sort!(String[s.name for s in EarthSciAST.forcing_slots(op.rhs.prog) if s.kind !== :array_parameter])

"""
    complete_records!(A, T)

The records whose earliest epoch starts after `T` (the reverse pass has passed
it, spec/adjoint.md §6.3), each parameter's in descending time: written to
the stores, or kept for the result, and dropped from the accumulators. A
record given to the run that no call reached is zero. `T = -Inf` completes
every record.
"""
function complete_records!(A::ForcingAdjoint, T::Float64)
    ready = Dict{String, Vector{Float64}}()
    Threads.atomic_add!(FORCING_WORK.completions, 1)
    for n in A.names
        q = A.pending[n]
        ts = Float64[]
        while !isempty(q)
            Threads.atomic_add!(FORCING_WORK.checks, 1)
            B, a = last(q)
            (B > T || T == -Inf) || break
            pop!(q)
            push!(ts, a)
        end
        sort!(ts; rev = true)
        ready[n] = ts
        m = record_length(A.F, n)
        for a in ts
            v = lock(A.lock) do
                pop!(A.acc[n], a, nothing)
            end
            push!(A.done[n], (a, v === nothing ? zeros(m) : v))
        end
    end
    A.sink === nothing || sink_records!(A.sink, A)
    return ready
end

"""The in-memory result: per matched parameter, its records ascending, each `(time, values)` (a `const` parameter's one record with time NaN)."""
function forcing_result(A::ForcingAdjoint)
    return Dict{String, Vector{Tuple{Float64, Vector{Float64}}}}(
        n => [(a == CONST_RECORD ? NaN : a, v) for (a, v) in sort(A.done[n]; by = first)] for n in A.names
    )
end

# ---------------------------------------------------------------------------
# Zarr stores (spec/run-config.md §7.2)

"""
One store of the forcing gradients: a data source's matched parameters
`params`, its time axis `times` (the records some parameter is given), and,
for each record index, the parameters' values completed so far. A record is
written once every parameter given it has completed it; the others are NaN.
"""
mutable struct GradientStore
    path::String
    params::Vector{String}
    times::Vector{Float64}
    given::Dict{String, Set{Float64}}
    nodes::Dict{String, String}
    shapes::Dict{String, Vector{Int}}
    pending::Dict{Float64, Dict{String, Vector{Float64}}}
    written::Set{Float64}
    statics::Set{String}
    handle::Any
end

mutable struct GradientSink
    stores::Vector{GradientStore}
    of::Dict{String, GradientStore}
    taken::Dict{String, Int}
end

"""
    gradient_sink(go, A) -> GradientSink

Open the stores of the plan's `gradient_output` `go` (spec/plan.md §7.6) for the
matched parameters `names`. An existing store at a destination is refused.
"""
function gradient_sink(go::AbstractDict, A::ForcingAdjoint)
    F = A.F
    root = String(go["path"])
    origin_units = String(go["time_units"])
    dims = Dict(n => F.meta[n][1] for n in A.names)
    units = Dict(n => F.meta[n][2] for n in A.names)
    stores = GradientStore[]
    of = Dict{String, GradientStore}()
    for src in sort!(collect(keys(go["stores"])))
        st = go["stores"][src]
        path = joinpath(root, String(st["path"]))
        ispath(path) && throw(ConfigError("forcing gradient store $path exists (spec/run-config.md §7.2)"))
        params = sort!(String[String(x) for x in st["parameters"] if String(x) in A.names])
        isempty(params) && continue
        given = Dict(n => Set(a for (_, a) in A.pending[n] if a != CONST_RECORD) for n in params)
        times = sort!(collect(union(Float64[], values(given)...)))
        statics = Set(n for n in params if A.anchors[(n, 1)] == [CONST_RECORD])
        nodes = Dict(n => stream_node(n) for n in params)
        shapes = Dict(n => (F.records[n] == 2 ? F.shapes[n][2:end] : F.shapes[n]) for n in params)
        dimnames = Dict(n => (F.records[n] == 2 ? dims[n][2:end] : dims[n]) for n in params)
        dimlen = Dict{String, Int}()
        for n in params, (d, l) in zip(dimnames[n], shapes[n])
            get!(dimlen, d, l) == l ||
                throw(ConfigError("forcing gradient store $path: dimension $d has two lengths among its parameters"))
        end
        dnode(d) = stream_node(d)
        dims_out = ["time" => length(times); [dnode(d) => l for (d, l) in sort!(collect(dimlen))]]
        chunks = Dict(n => (n == "time" ? 1 : clamp(l, 1, 64)) for (n, l) in dims_out)
        mkvar(n) = EarthSciIO.OutputVar(
            n in statics ? [dnode(d) for d in dimnames[n]] : ["time"; [dnode(d) for d in dimnames[n]]], Float64;
            attrs = Dict{String, Any}(
                "model_variable" => n, "per_unit_of" => get(units, n, ""), "records_per_sample" => F.records[n],
                "absent_record_fill" => "NaN"
            )
        )
        vars = [nodes[n] => mkvar(n) for n in params if !(n in statics)]
        svars = [nodes[n] => mkvar(n) for n in params if n in statics]
        schema = EarthSciIO.OutputSchema(;
            dims = dims_out, time_dim = "time",
            coords = Pair{String, Tuple{Vector, Dict{String, Any}}}["time" => (Float64[], Dict{String, Any}("units" => origin_units))],
            vars, statics = svars, chunk_shape = chunks, shard_shape = chunks, time_mode = EarthSciIO.IndexedTime(times)
        )
        mkpath(dirname(path))
        handle = EarthSciIO.write_open!(PLAN_ZARR_WRITER, nothing, path, schema)
        s = GradientStore(path, params, times, given, nodes, shapes, Dict{Float64, Dict{String, Vector{Float64}}}(), Set{Float64}(), statics, handle)
        push!(stores, s)
        for n in params
            of[n] = s
        end
    end
    return GradientSink(stores, of, Dict(n => 0 for n in A.names))
end

"""Write the records completed since the last call (spec/run-config.md §7.2), each once every parameter given it has it, and drop them."""
function sink_records!(S::GradientSink, A::ForcingAdjoint)
    for n in A.names
        s = get(S.of, n, nothing)
        s === nothing && continue
        recs = A.done[n]
        for (a, v) in recs
            if n in s.statics
                EarthSciIO.write_static!(PLAN_ZARR_WRITER, s.handle, s.nodes[n], reshape(v, Tuple(s.shapes[n])))
            else
                get!(Dict{String, Vector{Float64}}, s.pending, a)[n] = v
            end
        end
        empty!(recs)
    end
    for s in S.stores
        for a in sort!(collect(keys(s.pending)); rev = true)
            parts = s.pending[a]
            all(n -> !(a in s.given[n]) || haskey(parts, n), s.params) || continue
            arrays = Dict{String, Any}()
            for n in s.params
                n in s.statics && continue
                v = get(parts, n, nothing)
                arrays[s.nodes[n]] = reshape(v === nothing ? fill(NaN, prod(s.shapes[n]; init = 1)) : v, Tuple(s.shapes[n]))
            end
            i = searchsortedfirst(s.times, a) - 1
            EarthSciIO.write_record_at!(PLAN_ZARR_WRITER, s.handle, i, a, arrays)
            EarthSciIO.write_flush!(PLAN_ZARR_WRITER, s.handle)
            delete!(s.pending, a)
            push!(s.written, a)
        end
    end
    return nothing
end

function close_gradient_sink!(S::GradientSink)
    for s in S.stores
        isempty(s.pending) || error("forcing gradient store $(s.path): records $(sort!(collect(keys(s.pending)))) were never complete")
        EarthSciIO.write_close!(PLAN_ZARR_WRITER, s.handle)
    end
    return nothing
end

"""
The data layer of problem `prob`: its planned operators', or, when none
reads data, its initial condition's (spec/plan.md §6.15, D287: data that
only the `ic` equations read, also with no operator at all); `nothing` when
neither reads data.
"""
function problem_forcing(prob)
    for op in values(prob.operators)
        op isa PlannedOperator && op.forcing !== nothing && return op.forcing
    end
    I = hasproperty(prob, :initial) ? prob.initial : nothing
    return I === nothing ? nothing : I.F
end

"""
The tape's forcing epochs (spec/tape.md §2): per epoch its start and the
record times of each matched discrete parameter's buffer.
"""
function forcing_epochs(F::ForcingRuntime, names)
    return [
        F.epochs[k] => Dict{String, Vector{Float64}}(n => ts for (n, ts) in ((n, epoch_record_times(F, n, k)) for n in names) if ts != [CONST_RECORD])
            for k in eachindex(F.epochs)
    ]
end

function record_forcing_epochs!(tape::Tape, run)
    F = problem_forcing(run.prob)
    F === nothing && throw(ConfigError("the run's wrt has forcing: entries, but neither an operator nor the initial condition reads data"))
    append!(tape.epochs, forcing_epochs(F, run.wrt_forcing))
    return tape
end

"""Start the forcing gradient of a reverse pass over `run`: its accumulators, set on the run's data layer, and its stores when it writes them."""
function start_forcing_adjoint(run)
    F = problem_forcing(run.prob)
    F === nothing && throw(ConfigError("the run's wrt has forcing: entries, but neither an operator nor the initial condition reads data"))
    F.adjoint === nothing || error("a forcing gradient is already being taken on this run's data layer")
    A = ForcingAdjoint(F, run.wrt_forcing)
    # The reverse pass takes the records the forward run recorded.
    forcing_epochs(F, run.wrt_forcing) == run.tape.epochs ||
        throw(ConfigError("forcing gradient: the tape's forcing epochs are not the records the data gives now (spec/tape.md §2)"))
    run.gradient_output === nothing || (A.sink = gradient_sink(run.gradient_output, A))
    F.adjoint = A
    return A
end

# ---------------------------------------------------------------------------
# Directions in forcing records (spec/adjoint.md §7.1, D286)

const FORCING_TANGENT_KEY = :esi_forcing_tangent

"""
    with_forcing_tangent(f, F, δ)

Run `f()` with directions `δ` in the records of data layer `F`'s parameters:
`δ[name][anchor]` over the parameter's declared shape without its record
axis (anchors in model time, `-Inf` for a `const` parameter's record).
Evaluations with dual numbers then take each such parameter's buffer as a
state of the document whose tangent is its epoch's records' directions
(D279), so a replay with dual numbers gives the frozen-tape tangent with
respect to them too. A vector of such directions gives each dual number's
tangents theirs, in order.
"""
with_forcing_tangent(f, F::ForcingRuntime, δ::AbstractDict) = with_forcing_tangent(f, F, [δ])
function with_forcing_tangent(f, F::ForcingRuntime, δ::AbstractVector)
    times = Dict{Tuple{String, Int}, Vector{Float64}}()
    return task_local_storage(f, FORCING_TANGENT_KEY, (F, δ, times))
end

function record_tangent(ds, q, r, j)
    q <= size(ds, 1) || return 0.0
    d = ds[q, r]
    return d === nothing ? 0.0 : Float64(d[j])
end

function forcing_tangent_fields!(fields, fs, t, ::Type{T}) where {T}
    tl = get(task_local_storage(), FORCING_TANGENT_KEY, nothing)
    (tl === nothing || !(T <: ForwardDiff.Dual)) && return fields
    F, δ, times = tl
    for (i, s) in enumerate(fs.slots)
        dns = [get(d, s.name, nothing) for d in δ]
        all(isnothing, dns) && continue
        ks, kt = forcing_key(F, t)
        R = F.records[s.name]
        k = R == 2 ? kt : ks
        ts = get!(() -> epoch_record_times(F, s.name, k), times, (s.name, k))
        buf = fs.bufs[i]
        vals = Vector{T}(undef, length(buf))
        # Each tangent's direction in each record the buffer holds.
        ds = [dn === nothing ? nothing : get(dn, a, nothing) for dn in dns, a in ts]
        for e in eachindex(buf)
            r, j = (e - 1) % R + 1, (e - 1) ÷ R + 1
            vals[e] = T(buf[e], ForwardDiff.Partials(ntuple(q -> record_tangent(ds, q, r, j), Val(ForwardDiff.npartials(T)))))
        end
        push!(fields, (s.name, vals))
    end
    return fields
end
