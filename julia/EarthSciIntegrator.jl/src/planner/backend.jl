# The planner's EarthSciASTDiff backend (M2 stage 2): term bands (spec/plan.md
# §5.2.2), operator structure (§5.4), the Gershgorin bound (§5.4, §5.5.2), the
# derived documents (§6) and validation (§8).

"""The path of the state document (spec/plan.md §6.11, D226) in a plan directory."""
const STATE_DOCUMENT = "derived/state.esm"

"""The document a run's initial state is built from (§6.16), relative to the plan directory."""
const INITIAL_STATE_DOCUMENT = "derived/initial-state.esm"

"""
    DerivedDocument

A derived document as the planner holds it: its JSON object, its bytes
(`stable_json`, §2.2), and the document loaded from its wire form
([`load_wire`](@ref)) and flattened by EarthSciAST.
"""
struct DerivedDocument
    doc::AbstractDict{String, Any}
    bytes::String
    file::EarthSciAST.EsmFile
    flat::EarthSciAST.FlattenedSystem
end

"""
    DerivedDocument(doc)

The derived document `doc`, written as its bytes and loaded by EarthSciAST
from its wire form in memory ([`load_wire`](@ref)), which runs the pipeline
`load_string` runs on the bytes but skips parsing the text the planner has
just written. The loaded document is the one the bytes load to (the planner's
tests check this on every golden case). The bytes are written from `doc`
itself, whose keys `stable_json` sorts as it writes them; the wire form is
built only for the load and is not kept.
"""
function DerivedDocument(doc::AbstractDict{String, Any})
    bytes = document_bytes(doc)
    file = load_wire(doc)
    return DerivedDocument(doc, bytes, file, EarthSciAST.flatten(file))
end

"""
    load_wire(doc; base_path = nothing) -> EarthSciAST.EsmFile

The document `doc` loaded by EarthSciAST (`load_document`) from its wire form
([`wire_form`](@ref)), so it is laid out as the document its `stable_json`
bytes load to. Every document the planner builds and loads (a derived,
term or probe document) is loaded through this, as the Rust planner's
`FlatView::of_document` loads each from its sorted form. `base_path` is
where its relative references (`operator_imports`, subsystem `ref`s,
coupling imports) resolve: the directory of the file it was read from;
`nothing` resolves them against the working directory.
"""
load_wire(doc::AbstractDict; base_path = nothing) = EarthSciAST.load_document(wire_form(doc); base_path)

"""
    wire_form(x)

The JSON value `x` as parsing its `stable_json` text gives it (§2.2): every
object an `OrderedDict{String, Any}` with its keys in code-point order, every
array a `Vector{Any}`, every string a `String`. A document loaded from this
form is laid out as one loaded from its bytes, whose objects are in the order
`stable_json` writes them. Any other value is its JSON text as EarthSciAST
parses it: a `Symbol` its name, an `Int32` an `Int64`, a `Float32` or
`BigFloat` a `Float64`, and an integer beyond `Int64` a `Float64`.
"""
wire_form(x::AbstractDict) = OrderedDict{String, Any}(k => wire_form(x[k]) for k in sort!(collect(String.(keys(x)))))
wire_form(x::Union{AbstractVector, Tuple}) = Any[wire_form(v) for v in x]
wire_form(x::AbstractString) = String(x)
wire_form(x::Union{Nothing, Bool, Int64, Float64}) = x
function wire_form(x)
    y = JSON.parse(EarthSciASTDiff.stable_json(x))
    # EarthSciAST parses a document's text with JSON3, which reads an integer
    # beyond `Int64` as a `Float64`; JSON reads it as a `BigInt`.
    y isa Integer && !(y isa Union{Bool, Int64}) && return Float64(y)
    return y isa Union{AbstractDict, AbstractVector, AbstractString} ? wire_form(y) : y
end

"""
    document_bands(flat, what; coefficients = true) -> Vector{EarthSciASTDiff.JacEntry}

EarthSciASTDiff's state Jacobian of a right-hand-side document, loaded,
flattened (`flat`) and viewed with `sysview` (§5.2.2, §5.4). With
`coefficients = false`, its structure-only entries (esm-jacobian-spec §2.1),
which carry no coefficient: the pattern pass 2 reads (§5.2.2). An
EarthSciASTDiff refusal is `band_model_failed` at `/model`, naming `what`.
"""
function document_bands(flat::EarthSciAST.FlattenedSystem, what::AbstractString; coefficients::Bool = true)
    try
        return EarthSciASTDiff.jacobian_bands(EarthSciASTDiff.sysview(diff_flat(flat)); wrt = :states, coefficients)
    catch e
        e isa PlannerRefusal && rethrow()
        refuse("band_model_failed", "/model", "EarthSciASTDiff refused to differentiate $what: " * sprint(showerror, e))
    end
end

"""A band as `serialize_band` writes it, without `coef` (§5.4)."""
function band_json(en)
    d = EarthSciASTDiff.serialize_band(en)
    return Dict{String, Any}(String(k) => v for (k, v) in d if k != "coef")
end

"""
    BandEntry(en::EarthSciASTDiff.JacEntry, row = en.u)

The [`BandEntry`](@ref) of `BandEntry(band_json(en))`, with row `row`. Its
coefficient, which pass 2 never reads (§5.2.2; pass 2's entries are
structure-only and have none), is replaced by the literal 0 before
`serialize_band` writes the entry, so a full entry's coefficient is never
serialized; every other field is read through `serialize_band`, as for the
operator's bands.
"""
function BandEntry(en::EarthSciASTDiff.JacEntry, row::AbstractString = en.u)
    # `_rebuild` copies every field of the band but the ones it is given, so a
    # change to `Band`'s fields fails here rather than diverging silently.
    band = EarthSciASTDiff._rebuild(en.band; coef = EarthSciAST.IntExpr(0))
    d = band_json(EarthSciASTDiff.JacEntry(en.u, en.v, band))
    d["row"] = String(row)
    return BandEntry(d)
end

"""An operator's artifacts: its right-hand-side document, its bands (as EarthSciASTDiff's entries, `serialize_band`'s dictionaries without `coef`, and [`BandEntry`](@ref)s), and, once needed, its Jacobian document and the built documents."""
mutable struct OperatorArtifacts
    rhs::DerivedDocument
    entries::Vector{EarthSciASTDiff.JacEntry}
    band_dicts::Vector{Dict{String, Any}}
    bands::Vector{BandEntry}
    sv::EarthSciASTDiff.SysView
    jac::Union{Nothing, DerivedDocument}
    rhs_built::Union{Nothing, BuiltDocument}
    jac_built::Union{Nothing, BuiltDocument}
    points::Union{Nothing, Vector{NTuple{4, Int}}}
    # The time-derivative document (§6.7), for an operator that has one: its
    # time band list, the document and its build.
    time_entries::Union{Nothing, Vector{EarthSciASTDiff.JacEntry}}
    time::Union{Nothing, DerivedDocument}
    time_built::Union{Nothing, BuiltDocument}
    # An operator with held observeds (§5.4.1, §6.9): its held-values
    # document and its build.
    held::Union{Nothing, DerivedDocument}
    held_built::Union{Nothing, BuiltDocument}
    # An operator that only implicit split stages differentiate (§6.2,
    # `split_jacobian`): the indices of its bands whose column it writes,
    # which alone its Jacobian document carries; `nothing` for all bands.
    jac_bands::Union{Nothing, Vector{Int}}
end

"""
    DiffBackend()

The planner's backend on EarthSciASTDiff (M2 stage 2), holding what one
planning run derives: per operator its documents, bands and built
evaluators, the initial state and the sampled states, and,
after validation, the band values (§8.2) and measured errors for
`plan.report.json`. All of it belongs to the planning context `ctx` it was
derived from; a backend passed to `plan` again starts afresh.
"""
mutable struct DiffBackend <: PlanBackend
    ctx::Any
    ops::Dict{String, OperatorArtifacts}
    layout::Union{Nothing, DofLayout}
    u0::Union{Nothing, Vector{Float64}}
    samples::Union{Nothing, Vector{Tuple{Float64, Vector{Float64}}}}
    forcing::Union{Nothing, Vector{Dict{String, Vector{Float64}}}}
    bandvalues::Dict{String, Any}
    timevalues::Dict{String, Any}     # per operator with a time-derivative document: (banded rows, ForwardDiff's f_t there per sample)
    report::Dict{String, Any}
    # An algebraic operator's frozen documents (spec/plan.md §6.5), by
    # operator: (kind, document) pairs, and the frozen Jacobian's bands.
    frozen::Dict{String, Vector{Tuple{String, Any}}}
    frozen_bands::Dict{String, Vector{Dict{String, Any}}}
    # By operator, the document of its frozen observeds alone, which its
    # frozen parameter product differentiates (§6.6): the emitted frozen
    # residual document also gives the residual under a relax node (D245).
    frozen_observeds::Dict{String, Any}
    # An algebraic operator's parameter products (spec/plan.md §6.6, D127),
    # by operator: (kind, document) pairs, and each product's plan-entry io.
    products::Dict{String, Tuple{Vector{Tuple{String, Any}}, Dict{String, Any}}}
    # The map and limit documents (spec/plan.md §6.8, D132), by derived path.
    observed_docs::Dict{String, Any}
    # Which of pass 8's checks run (spec/plan.md §8.1, D188): "structural",
    # or "full", which adds `band_model` and `time_band_model`.
    validate::String
    # The kept observeds (spec/plan.md §6.12, D250), when the pass kept some.
    kept::Union{Nothing, Vector{String}}
    # The handed-on observeds' spans (spec/plan.md §6.14, D262), when the
    # pass handed some on.
    handed::Union{Nothing, Vector{Any}}
    # Each solved operator's invariant observeds (spec/plan.md §6.13, D251).
    invariant::Dict{String, Vector{String}}
    # The plan's `initial_condition` (spec/plan.md §6.15, D287), when an
    # `ic` equation reads something of `adjoint.wrt`.
    initial_condition::Union{Nothing, Dict{String, Any}}
end
DiffBackend(; validate::AbstractString = "structural") = DiffBackend(
    nothing, Dict{String, OperatorArtifacts}(), nothing, nothing, nothing, nothing, Dict{String, Any}(), Dict{String, Any}(),
    Dict{String, Any}(),
    Dict{String, Vector{Tuple{String, Any}}}(), Dict{String, Vector{Dict{String, Any}}}(), Dict{String, Any}(),
    Dict{String, Tuple{Vector{Tuple{String, Any}}, Dict{String, Any}}}(), Dict{String, Any}(), check_validate(validate), nothing, nothing,
    Dict{String, Vector{String}}(), nothing
)

"""
    check_validate(v) -> String

The `validate` option (spec/plan.md §8.1, D188): `"structural"`, the
default, or `"full"`; anything else is an `ArgumentError`.
"""
function check_validate(v::AbstractString)
    v in ("structural", "full") || throw(ArgumentError("validate must be \"structural\" or \"full\", not $(repr(v))"))
    return String(v)
end

"""Bind `b` to the planning context `ctx`, dropping everything derived from another one."""
function bind!(b::DiffBackend, ctx)
    b.ctx === ctx && return b
    b.ctx = ctx
    empty!(b.ops)
    b.layout = b.u0 = b.samples = b.forcing = nothing
    empty!(b.bandvalues)
    empty!(b.timevalues)
    empty!(b.report)
    empty!(b.frozen)
    empty!(b.frozen_bands)
    empty!(b.frozen_observeds)
    empty!(b.products)
    empty!(b.observed_docs)
    empty!(b.invariant)
    b.kept = nothing
    b.handed = nothing
    return b
end

"""
    term_entries(b::DiffBackend, ctx, t; coefficients = false) -> Vector{EarthSciASTDiff.JacEntry}

Term `t`'s EarthSciASTDiff entries from its own right-hand-side document
(§5.2.2): structure-only by default, the full mode with `coefficients =
true`. An EarthSciASTDiff failure is `band_model_failed`, naming the term.
"""
function term_entries(b::DiffBackend, ctx, t::Term; coefficients::Bool = false)
    bind!(b, ctx)
    # A term's document is never written; it is loaded from memory, from its
    # wire form, as a derived document is.
    flat = EarthSciAST.flatten(load_wire(rhs_document(ctx.model, "term", [t])))
    return document_bands(flat, "term ($(t.variable), $(t.contribution), $(t.summand))"; coefficients)
end

"""
    term_band_dicts(b::DiffBackend, ctx, t; coefficients = false) -> Vector{Dict{String, Any}}

[`term_entries`](@ref) as [`band_json`](@ref) gives them.
"""
term_band_dicts(b::DiffBackend, ctx, t::Term; coefficients::Bool = false) =
    Dict{String, Any}[band_json(en) for en in term_entries(b, ctx, t; coefficients)]

term_bands(b::DiffBackend, ctx, t::Term; coefficients::Bool = false) =
    BandEntry[BandEntry(en) for en in term_entries(b, ctx, t; coefficients)]

"""
    probe_band_dicts(b::DiffBackend, ctx, terms) -> Union{Vector{Vector{Dict{String, Any}}}, Nothing}

Every term's bands, as [`band_json`](@ref) gives them, from one probe
document (§5.2.2, [`probe_document`](@ref)): one EarthSciAST load and
flatten and one `jacobian_bands` call, whose bands with row
`probe_state(k)` are term `k`'s, row renamed to its variable. `nothing` when
EarthSciAST or EarthSciASTDiff fails on the probe document, a failure that
names no term. Only those calls are guarded: an error in building the probe
document or in reading its bands is the planner's own and propagates.
"""
function probe_band_dicts(b::DiffBackend, ctx, terms::AbstractVector{Term}; coefficients::Bool = false)
    return _probe_bands(b, ctx, terms, Dict{String, Any}; coefficients) do en, row
        d = band_json(en)
        d["row"] = row
        d
    end
end

"""
    probe_term_bands(b::DiffBackend, ctx, terms) -> Union{Vector{Vector{BandEntry}}, Nothing}

[`probe_band_dicts`](@ref) as [`BandEntry`](@ref)s, read from EarthSciASTDiff's
structure-only entries. Nothing of the probe is kept once it returns: its
flattened document and its entries are garbage.
"""
probe_term_bands(b::DiffBackend, ctx, terms::AbstractVector{Term}; coefficients::Bool = false) =
    _probe_bands(BandEntry, b, ctx, terms, BandEntry; coefficients)

"""
    _probe_bands(convert, b, ctx, terms, T; coefficients = false) -> Union{Vector{Vector{T}}, Nothing}

Every term's bands from the probe document of `terms`, each entry turned into
a `T` by `convert(entry, row)`, `row` the term's variable; `nothing` when
EarthSciAST or EarthSciASTDiff fails on the probe document.
"""
function _probe_bands(
        convert, b::DiffBackend, ctx, terms::AbstractVector{Term}, ::Type{T}; coefficients::Bool = false
    ) where {T}
    entries = _probe_entries(b, ctx, terms; coefficients)
    entries === nothing && return nothing
    out = [T[] for _ in terms]
    index = Dict(probe_state(k) => k for k in eachindex(terms))
    for en in entries
        # Only the probe states have nonzero right-hand sides.
        k = get(index, en.u, nothing)
        k === nothing && error("probe document: a band whose row $(en.u) is not a probe state")
        push!(out[k], convert(en, terms[k].variable))
    end
    return out
end

"""
The probe document's entries (EarthSciASTDiff's `JacEntry`s), or `nothing`
when EarthSciAST or EarthSciASTDiff fails on it. Structure-only entries by
default, the full mode's with `coefficients = true`.
"""
function _probe_entries(b::DiffBackend, ctx, terms::AbstractVector{Term}; coefficients::Bool = false)
    bind!(b, ctx)
    doc = probe_document(ctx.model, terms)
    return try
        document_bands(EarthSciAST.flatten(load_wire(doc)), "the probe document"; coefficients)
    catch e
        e isa InterruptException && rethrow()
        e isa PlannerRefusal && e.code != "band_model_failed" && rethrow()
        @debug "The probe document of $(length(terms)) terms failed; splitting it (§5.2.2)" exception = e
        nothing
    end
end

"""
    LARGE_TERM_NODES

The most operator nodes, every occurrence counted, that a probe batch's terms
hold in all, unless the batch is a single term (§5.2.2). A term with more
(a **large** term) is therefore a batch by itself.
"""
const LARGE_TERM_NODES = 10_000

"""
    operator_nodes(e, limit) -> Int

The number of operator nodes of `e`, every occurrence counted, in every
Expression-valued child, or `limit + 1` when it exceeds `limit`. A node
reached through several parents is counted once per path but walked once.
An operator reference counts as one node plus its `bindings`; its
definition's body is not counted (spec/plan.md §5.2.2).
"""
function operator_nodes(e, limit::Int)
    memo = IdDict{EarthSciAST.OpExpr, Int}()
    return min(_operator_nodes(e, memo, limit), limit + 1)
end

function _operator_nodes(e, memo::IdDict{EarthSciAST.OpExpr, Int}, limit::Int)
    e isa EarthSciAST.OpExpr || return 0
    n = get(memo, e, nothing)
    n === nothing || return n
    c = 1
    # `foreach_child` visits every Expression-valued field without allocating;
    # once the count passes `limit`, the remaining children are not walked.
    EarthSciAST.foreach_child(e) do x
        c > limit || (c = min(c + _operator_nodes(x, memo, limit), limit + 1))
        nothing
    end
    return memo[e] = c
end

"""
    probe_batches(terms; large = LARGE_TERM_NODES) -> Vector{UnitRange{Int}}

§5.2.2's batches: consecutive runs of `terms`, in term order, whose terms hold
at most `large` operator nodes in all, unless the run is a single term. A
batch ends just before a term that would take its total over `large`, so a
large term (more than `large` operator nodes) is a batch by itself.
"""
function probe_batches(terms::AbstractVector{Term}; large::Int = LARGE_TERM_NODES)
    out = UnitRange{Int}[]
    start, total = 1, 0
    for (k, t) in enumerate(terms)
        n = operator_nodes(t.expr, large)
        if k > start && total + n > large
            push!(out, start:(k - 1))
            start, total = k, 0
        end
        total += n
    end
    isempty(terms) || push!(out, start:length(terms))
    return out
end

"""
    all_term_bands(b::DiffBackend, ctx, terms; large = LARGE_TERM_NODES, coefficients = false) -> Vector{Vector{BandEntry}}

Every term's bands, EarthSciASTDiff's structure-only entries (§5.2.2; the
full mode's with `coefficients = true`, which only tests use), from one probe
document per batch ([`probe_batches`](@ref), [`probe_term_bands`](@ref)), in
batch order. Nothing of a batch's probe is kept once its bands are read, so
it is garbage before the next batch is built.
A failure on a batch's probe names no term, so that batch is then split in
halves and each half probed in turn, first half first, down to single terms,
whose own documents are differentiated ([`term_bands`](@ref)). The first term
whose own document fails, in term order, refuses with `band_model_failed`
and that document's message (§5.2.2): the batches are consecutive and taken
in order, so it is the first such term of the whole list.
"""
function all_term_bands(
        b::DiffBackend, ctx, terms::AbstractVector{Term}; large::Int = LARGE_TERM_NODES, coefficients::Bool = false
    )
    bind!(b, ctx)
    out = Vector{Vector{BandEntry}}(undef, length(terms))
    for r in probe_batches(terms; large)
        _term_bands!(out, b, ctx, terms, r; coefficients)
    end
    return out
end

"""
    _term_bands!(out, b, ctx, terms, r; coefficients = false)

The bands of `terms[r]` into `out[r]`: one probe of the range, and when it
fails, the first half then the second, recursively, down to single terms,
whose own documents are differentiated ([`term_bands`](@ref)), so the first
term in `r` whose own document fails refuses. `coefficients` picks the mode.
"""
function _term_bands!(out, b::DiffBackend, ctx, terms, r::UnitRange{Int}; coefficients::Bool = false)
    isempty(r) && return out
    if length(r) == 1
        out[only(r)] = term_bands(b, ctx, terms[only(r)]; coefficients)
        return out
    end
    probe = probe_term_bands(b, ctx, terms[r]; coefficients)
    if probe !== nothing
        out[r] = probe
        return out
    end
    mid = first(r) + length(r) ÷ 2 - 1
    _term_bands!(out, b, ctx, terms, first(r):mid; coefficients)
    _term_bands!(out, b, ctx, terms, (mid + 1):last(r); coefficients)
    return out
end

"""
    all_argument_bands(b::DiffBackend, ctx, terms) -> Vector{Vector{BandEntry}}

Every term's argument bands (§5.2.2, D105), structure-only, in term order:
the bands of the term with respect to the variables it reads as
operator-reference arguments ([`argument_variables`](@ref)), from argument
probe documents ([`argument_probe_document`](@ref)) over the terms that have
such variables, batched as the probes are ([`probe_batches`](@ref)). A
batch whose argument probe fails is split in halves, down to single terms;
a single term's that fails is `band_model_failed`, naming the term. Then
the bands with respect to the parameters behind its observed arguments
([`behind_variables`](@ref), D227), from behind probes: the same argument
probe documents with those parameters as the states, so the observed
arguments keep their definitions. Behind probes use the same batches and
search, but when a single term's probe fails, each behind parameter is
treated as read over its entire shape.
"""
function all_argument_bands(b::DiffBackend, ctx, terms::AbstractVector{Term})
    bind!(b, ctx)
    m = ctx.model
    out = [BandEntry[] for _ in terms]
    args = [argument_variables(m, ctx.axes, t) for t in terms]
    idx = [k for k in eachindex(terms) if !isempty(args[k])]
    sub = terms[idx]
    for r in probe_batches(sub)
        _argument_bands!(out, b, ctx, terms, args, idx[r])
    end
    # The behind probes (D227): the observed arguments keep their
    # definitions, and the parameters behind them are states, so what those
    # definitions read at other cells is counted.
    behind = [behind_variables(m, ctx.axes, a) for a in args]
    idx = [k for k in eachindex(terms) if !isempty(behind[k])]
    for r in probe_batches(terms[idx])
        _argument_bands!(out, b, ctx, terms, behind, idx[r]; behind_probe = true)
    end
    return out
end

function _argument_bands!(out, b::DiffBackend, ctx, terms, args, ks::AbstractVector{Int}; behind_probe = false)
    isempty(ks) && return out
    allargs = sort!(unique!(reduce(vcat, (args[k] for k in ks))))
    doc = argument_probe_document(ctx.model, terms[ks], allargs)
    what = length(ks) == 1 ? "the argument bands of term ($(terms[only(ks)].variable), $(terms[only(ks)].contribution), $(terms[only(ks)].summand))" :
        "an argument probe document"
    entries = try
        document_bands(EarthSciAST.flatten(load_wire(doc)), what; coefficients = false)
    catch e
        e isa InterruptException && rethrow()
        e isa PlannerRefusal && e.code != "band_model_failed" && rethrow()
        if length(ks) == 1
            if behind_probe
                k = only(ks)
                append!(out[k], (_full_argument_band(ctx.model, terms[k].variable, col) for col in args[k]))
                return out
            end
            e isa PlannerRefusal && rethrow()
            refuse("band_model_failed", "/model", "$what: " * sprint(showerror, e))
        end
        nothing
    end
    if entries === nothing
        mid = length(ks) ÷ 2
        _argument_bands!(out, b, ctx, terms, args, ks[1:mid]; behind_probe)
        _argument_bands!(out, b, ctx, terms, args, ks[(mid + 1):end]; behind_probe)
        return out
    end
    index = Dict(probe_state(j) => k for (j, k) in enumerate(ks))
    for en in entries
        k = get(index, en.u, nothing)
        k === nothing && error("argument probe document: a band whose row $(en.u) is not a probe state")
        en.v in args[k] || continue
        push!(out[k], argument_band(BandEntry(en, terms[k].variable), terms[k].variable))
    end
    return out
end

# Every row may read every element of a behind parameter when the probe
# fails. Argument bands ignore other axes and do not enter the Jacobian.
function _full_argument_band(m::PlanModel, row::String, col::String)
    row_shape = m.shapes[row]
    contracted = [("_c$d", 1, m.sizes[axis]) for (d, axis) in enumerate(m.shapes[col])]
    rows = [(1, m.sizes[axis]) for axis in row_shape]
    row_idx = Union{String, Int}["_r$d" for d in eachindex(row_shape)]
    col_idx = Any[c[1] for c in contracted]
    return BandEntry(row, col, rows, row_idx, col_idx, contracted, nothing, true)
end

"""Argument bands need EarthSciASTDiff: none from another backend (§5.2.2)."""
all_argument_bands(::PlanBackend, ctx, terms::AbstractVector{Term}) = [BandEntry[] for _ in terms]

"""
    refuse_failing_term(b::DiffBackend, ctx, terms)

Pass 4's search (§5.2.2), when an operator's own document fails in the full
mode: pass 2's search ([`all_term_bands`](@ref): the same batches, each
probed whole and, when it fails, split in halves, first half first, down to
single terms) in the full mode over the operator's `terms`, in term order.
The first term whose own document fails refuses, with that document's
message; that takes about `2 log2(n)` probe documents rather than one per
term. Returns `nothing` when no term's own document fails, or when the
search meets an error that is no `band_model_failed` refusal (an EarthSciAST
failure on a term's own document), so the caller refuses against the
operator.
"""
function refuse_failing_term(b::DiffBackend, ctx, terms::AbstractVector{Term})
    try
        all_term_bands(b, ctx, terms; coefficients = true)
    catch e
        e isa InterruptException && rethrow()
        e isa PlannerRefusal && e.code == "band_model_failed" && rethrow()
        @debug "Pass 4's search for the failing term met an error; refusing against the operator (§5.2.2)" exception = e
    end
    return nothing
end

"""The operator's artifacts. Pass 4 selects the band mode on first use."""
function artifacts!(b::DiffBackend, ctx, op::PlanOperator; coefficients::Bool = true)
    bind!(b, ctx)
    haskey(b.ops, op.name) && return b.ops[op.name]
    # §5.4.1: an operator with held observeds sees the model with them as
    # states.
    om = is_algebraic(op) ? ctx.model : op_model(ctx, op.name)
    d = DerivedDocument(is_algebraic(op) ? residual_document(ctx.model, op.name, op) : rhs_document(om, op.name, op.terms))
    entries = try
        # A band into a held observed is a constant of the step (§5.4.1).
        filter!(en -> !(String(en.v) in om.held), document_bands(d.flat, "operator $(op.name)"; coefficients))
    catch e
        (e isa PlannerRefusal && e.code == "band_model_failed") || rethrow()
        # Pass 2 read the terms' structure only; a term whose full mode
        # fails where its structure did not is reported here, against the first
        # such term of the operator, with its own document's message, and
        # against the operator when there is none (§5.2.2).
        refuse_failing_term(b, ctx, op.terms)
        throw(e)
    end
    dicts = Dict{String, Any}[band_json(en) for en in entries]
    a = OperatorArtifacts(
        d, entries, dicts, BandEntry[BandEntry(x) for x in dicts], EarthSciASTDiff.sysview(diff_flat(d.flat)),
        nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing
    )
    return b.ops[op.name] = a
end

"""
The bands the operator's Jacobian document carries, as `(entries, bands)`:
every band, or for a `split_jacobian` operator ([`split_jacobian!`](@ref))
those whose column it writes, in their original relative order (§6.2).
"""
function jacobian_bands(a::OperatorArtifacts)
    a.jac_bands === nothing && return a.entries, a.bands
    return a.entries[a.jac_bands], a.bands[a.jac_bands]
end

"""
    split_jacobian!(b, ctx, op) -> Bool

Restrict the operator's Jacobian document to the bands whose column the
operator writes, and return `true`, when some band's column falls outside
its `writes` (§6.2, `split_jacobian`). The caller decides that only implicit
split stages, or only uses that read the operator's own columns (D257),
differentiate the operator. Such a use takes derivatives with every other
state held at its supplied value, so the other columns are never read, and
differentiating them can cost far more than the document the use reads (a
horizontal stencil of states a stage holds, the inputs of a leaf). The plan's
`structure.bands` stays the full structural list. Must be called before the
Jacobian document is first built.
"""
function split_jacobian!(b::DiffBackend, ctx, op::PlanOperator)
    a = artifacts!(b, ctx, op)
    writes = Set{String}(op.writes)
    keep = [k for (k, x) in enumerate(a.bands) if x.col in writes]
    length(keep) == length(a.bands) && return false
    (a.jac === nothing && a.jac_built === nothing) ||
        error("operator $(op.name): its Jacobian document was built before its split_jacobian bands were chosen")
    a.jac_bands = keep
    return true
end

"""
The operator's Jacobian document (§6.2), built on first use: with only the
bands whose column the operator writes ([`split_jacobian!`](@ref)) when every
use of the schedule that reads it reads only those columns and the run
config has no `adjoint` ([`own_columns_only`](@ref), D257).
"""
function jacobian_document!(b::DiffBackend, ctx, op::PlanOperator)
    a = artifacts!(b, ctx, op)
    a.jac === nothing && !haskey(ctx.config, "adjoint") &&
        own_columns_only(ctx.schedule, op.name, op.writes) && split_jacobian!(b, ctx, op)
    # §6.2 item 5: the right-hand-side document's stubs, so the data-fed
    # parameters keep their data rules (EarthSciASTDiff#55).
    a.jac === nothing &&
        (a.jac = DerivedDocument(jacobian_document(a.rhs.flat, first(jacobian_bands(a)); data_sources = a.rhs.file.data_sources)))
    return a.jac
end

"""
    time_document!(b, ctx, op) -> DerivedDocument

The operator's time-derivative document (§6.7, D102), built on first use:
EarthSciASTDiff's time band list (`jacobian_bands` with `wrt = :time`) of its
right-hand-side document, and the evaluation document of those bands built
exactly as the Jacobian document is ([`jacobian_document`](@ref)). An
EarthSciASTDiff refusal is `band_model_failed` at `/model`.
"""
function time_document!(b::DiffBackend, ctx, op::PlanOperator)
    a = artifacts!(b, ctx, op)
    a.time === nothing || return a.time
    what = "operator $(op.name)'s time bands"
    a.time_entries = try
        EarthSciASTDiff.jacobian_bands(a.sv; wrt = :time)
    catch e
        e isa PlannerRefusal && rethrow()
        refuse("band_model_failed", "/model", "EarthSciASTDiff refused to differentiate $what: " * sprint(showerror, e))
    end
    a.time = DerivedDocument(jacobian_document(a.rhs.flat, a.time_entries; data_sources = a.rhs.file.data_sources))
    return a.time
end

"""The time band fields' extents in the time-derivative document (§6.7): each band's row state's extents."""
time_fields(L::DofLayout, entries) = [L.extents[String(en.u)] for en in entries]

function time_built!(b::DiffBackend, ctx, op::PlanOperator)
    a = artifacts!(b, ctx, op)
    if a.time_built === nothing
        L = layout!(b, ctx)
        a.time_built = build_document(
            time_document!(b, ctx, op).flat, L, ctx.time; fields = time_fields(L, a.time_entries), probes = held_probes(ctx, op)
        )
    end
    return a.time_built
end

"""The held states of operator `op`'s documents (§5.4.1), each with its extents, in order: the `probes` its builds keep the slots of."""
held_probes(ctx, op::PlanOperator) = Pair{String, Vector{Int}}[
    o => Int[ctx.model.sizes[X] for X in observed_shape(ctx.model, o)] for o in get(ctx.held, op.name, String[])
]

"""
    held_document!(b, ctx, op) -> Union{Nothing, DerivedDocument}

§6.9 (D165): the held-values document of an operator with held observeds,
built on first use: §6.5's frozen residual document of them, `FrozenEval.frozen_k`
the `k`-th; `nothing` for an operator without held observeds.
"""
function held_document!(b::DiffBackend, ctx, op::PlanOperator)
    haskey(ctx.held, op.name) || return nothing
    a = artifacts!(b, ctx, op)
    a.held === nothing && (a.held = observed_document(ctx.model, op.name, ctx.held[op.name]))
    return a.held
end

"""
    hold!(b, ctx, op, u, t, F)

Sets the held states of operator `op`'s built documents (§5.4.1) to the
held observeds' values at `(u, t)` with forcing `F`, from its held-values
document; a no-op for an operator without held observeds.
"""
function hold!(b::DiffBackend, ctx, op::PlanOperator, u, t, F)
    d = held_document!(b, ctx, op)
    d === nothing && return
    a = b.ops[op.name]
    if a.held_built === nothing
        probes = Pair{String, Vector{Int}}[
            frozen_state(k) => last(p) for (k, p) in enumerate(held_probes(ctx, op))
        ]
        a.held_built = build_document(d.flat, layout!(b, ctx), ctx.time; probes)
    end
    H = a.held_built
    du = eval_slots(H, u, t, F)
    vals = Vector{Float64}[du[s] for s in H.probes]
    for B in (a.rhs_built, a.jac_built, a.time_built)
        B === nothing || (B.held[] = vals)
    end
    return
end

layout!(b::DiffBackend, ctx) = (bind!(b, ctx); b.layout === nothing ? (b.layout = DofLayout(ctx.model)) : b.layout)

"""
§5.5.1's sampled forcing values, one dictionary per sampled state: every used
data-fed parameter's values by name (an unused one is declared in no derived
document, so no program has a slot for it). Empty dictionaries for a model
without data-fed parameters.
"""
function forcing_samples!(b::DiffBackend, ctx)
    bind!(b, ctx)
    b.forcing === nothing || return b.forcing
    m = ctx.model
    used = used_forcing(m)
    return b.forcing = sampled_forcing(used, Dict(n => default_array(m.flat, n) for n in used))
end

"""The forcing `F` of sampled state `s` a document is given (§8): `nothing` when the model has no data-fed parameters."""
sample_forcing(b::DiffBackend, ctx, s::Int) = isempty(ctx.model.forcing) ? nothing : forcing_samples!(b, ctx)[s]

"""
The planner's initial state ``u_0`` in canonical order (§4): the one the
right-hand-side document of the first operator in code-point order builds.
Every right-hand-side document builds the same (§6.1.2), which
[`rhs_built!`](@ref) checks as it builds each. The flattened model is never
built (D91).
"""
function initial_state!(b::DiffBackend, ctx)
    bind!(b, ctx)
    b.u0 === nothing || return b.u0
    isempty(ctx.ops) && error("the initial state is taken from an operator's right-hand-side document, and the plan has no operator (spec/plan.md §4)")
    rhs_built!(b, ctx, ctx.ops[minimum(keys(ctx.ops))])
    return b.u0
end

"""The three sampled states of §5.5.1, from the initial state of §4 ([`initial_state!`](@ref))."""
function samples!(b::DiffBackend, ctx)
    bind!(b, ctx)
    b.samples === nothing || return b.samples
    u0 = initial_state!(b, ctx)
    scales = get(ctx.config, "sampling_scale", Dict{String, Any}())     # D152
    L = layout!(b, ctx)
    samples = sampled_states(u0, ctx.time; base = sampling_base(u0, L, scales))
    for (t, u) in samples
        i = findfirst(x -> !isfinite(x), u)
        i === nothing || refuse(
            "validation_band_model_failed", "/model",
            "sampled state $(L.names[i]) at t = $t is non-finite ($(u[i]))"
        )
    end
    return b.samples = samples
end

"""
The operator's right-hand-side document, built on first use. Its initial
state must be the one every other right-hand-side document builds, bit for
bit (§4, §6.1.2); a difference is an internal planner error. The first one
built sets the backend's [`initial_state!`](@ref): with that check, which one
is first does not matter.
"""
function rhs_built!(b::DiffBackend, ctx, op::PlanOperator)
    a = artifacts!(b, ctx, op)
    if a.rhs_built === nothing
        a.rhs_built = build_document(a.rhs.flat, layout!(b, ctx), ctx.time; probes = held_probes(ctx, op))
        u0 = a.rhs_built.u0[a.rhs_built.perm]
        if b.u0 === nothing
            b.u0 = u0
        elseif !isequal(u0, b.u0)
            n = findfirst(i -> !isequal(u0[i], b.u0[i]), eachindex(u0))
            error(
                "operator $(op.name)'s right-hand-side document builds an initial state other than the other operators': " *
                    "$(layout!(b, ctx).names[n]) is $(u0[n]), not $(b.u0[n]) (spec/plan.md §4, §6.1.2)"
            )
        end
    end
    return a.rhs_built
end

"""
    band_fields(L, bands) -> Vector{Vector{Int}}

Each band field's extents in the Jacobian document (§6.2), as
[`build_document`](@ref) takes them: the extents of the band's row state,
then the upper bound of each contracted index.
"""
band_fields(L::DofLayout, bands::AbstractVector{BandEntry}) =
    [vcat(L.extents[x.row], Int[hi for (_, _, hi) in x.contracted]) for x in bands]

function jac_built!(b::DiffBackend, ctx, op::PlanOperator)
    a = artifacts!(b, ctx, op)
    if a.jac_built === nothing
        L = layout!(b, ctx)
        # The document first: it decides whether the bands are restricted
        # to the operator's own columns (D257).
        doc = jacobian_document!(b, ctx, op)
        _, bands = jacobian_bands(a)
        a.jac_built = build_document(
            doc.flat, L, ctx.time; fields = band_fields(L, bands), probes = held_probes(ctx, op)
        )
        a.points = band_points(L, bands; operators = a.rhs.flat.template_registry)
    end
    return a.jac_built
end

# ---------------------------------------------------------------------------
# Pass 4: structure (§5.4)

"""
The observed a named intermediate of EarthSciASTDiff stands for
(`<scope>._du_<observed>_<k>`, likewise `_dp_` and `_df_`; esm-jacobian-spec
§4.6), else `n` itself.
"""
function intermediate_observed(n::AbstractString)
    i = findlast('.', n)
    scope, base = i === nothing ? ("", n) : (n[1:i], n[(i + 1):end])
    pre = findfirst(p -> startswith(base, p), ("_du_", "_dp_", "_df_"))
    pre === nothing && return String(n)
    # Byte-index arithmetic stays on char boundaries (`prevind`/`nextind`)
    # so non-ASCII names such as `η_ω` pass through.
    rest = rstrip(SubString(base, 5), '_')
    j = findlast('_', rest)
    j === nothing && return String(n)
    mid, k = SubString(rest, 1, prevind(rest, j)), SubString(rest, nextind(rest, j))
    (isempty(mid) || isempty(k) || !all(isdigit, k)) && return String(n)
    return scope * mid
end

"""
`true` when no band coefficient references a state, or an observed whose
definition references a state, transitively (§5.4). A named intermediate
counts as the observed it stands for.
"""
function linear_in_u(m::PlanModel, sv, entries)
    names = (n for en in entries for n in EarthSciAST.free_variables(en.band.coef))
    return state_independent(m, sv, names)
end

function state_independent(m::PlanModel, sv, names)
    # ASTDiff avoids collisions with declarations in the differentiated system.
    resolved = Set{String}(haskey(sv.variables, n) ? n : intermediate_observed(n) for n in names)
    any(n -> is_state(m, n), resolved) && return false
    for o in live_observeds(m, resolved), r in get(m.observed_rhs, o, ASTExpr[])
        any(n -> is_state(m, n), EarthSciAST.free_variables(r)) && return false
    end
    return true
end

"""
Linearity from the local derivatives before recurrence composition (§5.4).
A path through a recurrence is linear if its incoming bands and the lag
bands along the path are state-independent.
"""
function pattern_linearity(m::PlanModel, sv, ext::EarthSciASTDiff.ExtendedBands)
    recurrence_rows = Dict(r.name => EarthSciASTDiff.JacEntry[] for r in ext.recurrences)
    for en in ext.rec_rows
        push!(recurrence_rows[en.u], en)
    end
    names = Set{String}()
    function record_band!(band)
        union!(names, EarthSciAST.free_variables(band.coef))
        for index in band.cidx
            union!(names, EarthSciAST.free_variables(index))
        end
        band.guard === nothing || union!(names, EarthSciAST.free_variables(band.guard))
        return nothing
    end

    # Collect all bands on paths to an unheld state before walking the
    # observed definitions, so shared dependencies are visited once.
    memo = Dict{String, Bool}()
    function reaches_state(column)
        rows = get(recurrence_rows, column, nothing)
        rows === nothing && return !(column in m.held)
        return get!(memo, column) do
            reachable = false
            for en in rows
                en.v == column && continue
                reaches_state(en.v) || continue
                record_band!(en.band)
                reachable = true
            end
            if reachable
                for en in rows
                    en.v == column && record_band!(en.band)
                end
            end
            return reachable
        end
    end
    for en in ext.rows
        reaches_state(en.v) && record_band!(en.band)
    end
    return state_independent(m, sv, names)
end

function frozen_linearity(b::DiffBackend, ctx, op::PlanOperator, sv)
    ext = try
        EarthSciASTDiff.extended_bands(sv)
    catch e
        e isa InterruptException && rethrow()
        refuse_failing_term(b, ctx, op.terms)
        refuse("band_model_failed", "/model", "EarthSciASTDiff refused to differentiate operator $(op.name): " * sprint(showerror, e))
    end
    return pattern_linearity(ctx.model, sv, ext)
end

"""`true` when the operator's right-hand-side document references `t` in a state equation or in the definition of an observed it keeps (§5.4)."""
function depends_on_t(m::PlanModel, op::PlanOperator)
    any(t -> "t" in EarthSciAST.free_variables(t.expr), op.terms) && return true
    # An algebraic operator's residuals are its document's state equations (§6.4).
    any(r -> "t" in EarthSciAST.free_variables(r.lhs) || "t" in EarthSciAST.free_variables(r.rhs), op.residuals) && return true
    refs = vcat(reduce(vcat, (t.refs for t in op.terms); init = String[]), reduce(vcat, (r.refs for r in op.residuals); init = String[]))
    for o in live_observeds(m, refs), r in get(m.observed_rhs, o, ASTExpr[])
        "t" in EarthSciAST.free_variables(r) && return true
    end
    return false
end

"""`column`'s `kl` and `ku` (§5.4): the largest sub- and super-diagonal vertical offsets over all bands; a band whose reach covers the vertical axis makes both `N_v − 1`."""
function column_bandwidth(bands, m::PlanModel, axes::Axes)
    v = axes.vertical
    kl = ku = 0
    for b in bands
        r = band_reach(b, m.shapes, axes, m.sizes)
        if v in r.covers
            kl = max(kl, m.sizes[v] - 1)
            ku = max(ku, m.sizes[v] - 1)
        end
        for o in get(r.offsets, v, Int[])
            kl = max(kl, -o)
            ku = max(ku, o)
        end
    end
    return kl, ku
end

"""`stencil.footprint` (§5.4): the distinct vectors of reduced horizontal offsets over all bands, one integer per horizontal axis (0 for an axis without an offset in the band), sorted lexicographically."""
function stencil_footprint(bands, m::PlanModel, axes::Axes)
    vecs = Set{Vector{Int}}()
    for b in bands
        r = band_reach(b, m.shapes, axes, m.sizes)
        per = [sort!(unique(get(r.offsets, X, [0]))) for X in axes.horizontal]
        any(isempty, per) && continue
        for c in Iterators.product(per...)
            push!(vecs, collect(c))
        end
    end
    return Any[Any[v...] for v in sort!(collect(vecs))]
end

"""
    check_full_locality(op, bands, m, axes)

The class and radius the operator's full band list implies must be no wider
than its locality, read from its terms' structure-only band lists (§5.2.2:
the full mode's points are a subset of the structure-only mode's). A wider
one is an internal planner error, never a refusal; a narrower one is allowed.
"""
function check_full_locality(op::PlanOperator, bands, m::PlanModel, axes::Axes)
    cls, rad = classify_bands(bands, m.shapes, axes, m.sizes)
    wider = coarser(op.locality, cls) !== op.locality
    if !wider && cls === :stencil
        wider = any(X -> rad[X][1] > op.radius[X][1] || rad[X][2] > op.radius[X][2], axes.horizontal)
    end
    wider && error(
        "operator $(op.name): its full band list implies locality $cls" * (rad === nothing ? "" : " with radius $rad") *
            ", wider than $(op.locality)" * (op.radius === nothing ? "" : " with radius $(op.radius)") *
            " from its terms' structure-only band lists (spec/plan.md §5.2.2: the full mode's points are a subset of the structure-only mode's)"
    )
    return nothing
end

struct CellBandVariable
    extents::Vector{Int}
    cell_dims::Vector{Int}
    inner_dims::Vector{Int}
    offset::Int
end

function local_element(variable::CellBandVariable, point)
    index, stride = variable.offset + 1, 1
    for d in variable.inner_dims
        index += (point[d] - 1) * stride
        stride *= variable.extents[d]
    end
    return index
end

# Check the guarded band points before any factorization. For a pointwise
# operator, keep just the distinct off-diagonal couplings in the cell.
function sparse_cell_blocks(a::OperatorArtifacts, axes, collect_pattern)
    names = sort!(unique([n for en in a.entries for n in (en.u, en.v)]))
    sizes = EarthSciASTDiff._ctx(a.sv).index_sets
    vars = Dict{String, CellBandVariable}()
    size = 0
    for name in names
        variable = get(a.sv.variables, name, nothing)
        (variable === nothing || variable.shape === nothing) && return nothing
        shape = variable.shape
        cell_dims = Int[]
        for axis in axes
            dims = findall(==(axis), shape)
            length(dims) == 1 || return nothing
            push!(cell_dims, only(dims))
        end
        inner_dims = setdiff(eachindex(shape), cell_dims)
        extents = Int[sizes[d] for d in shape]
        vars[name] = CellBandVariable(extents, cell_dims, inner_dims, size)
        size += prod(d -> extents[d], inner_dims; init = 1)
    end
    pattern = Set{Tuple{Int, Int}}()
    for (k, en) in enumerate(a.entries)
        row, col = vars[en.u], vars[en.v]
        function visit(r, _, c)
            length(c) == length(col.extents) || return false
            all(d -> 1 <= c[d] <= col.extents[d], eachindex(c)) || return true
            all(d -> r[row.cell_dims[d]] == c[col.cell_dims[d]], eachindex(axes)) || return false
            if collect_pattern
                i, j = local_element(row, r), local_element(col, c)
                i == j || push!(pattern, (i, j))
            end
            return true
        end
        same_cell = if band_has_references(a.band_dicts[k])
            walk_band_points(visit, a.bands[k], a.rhs.flat.template_registry)
        else
            EarthSciASTDiff._all_points(visit, en.band)
        end
        same_cell || return nothing
    end
    return (; axes, names, vars, size, pattern)
end

"""
    block_axes(a, blocks)

The blocks of a solved operator as small as its coupling (§5.4, D256): the
cell axes of `blocks` extended, in code-point order, by each further index set
that every variable of the band list carries at one dimension and along which
no band couples two elements, so that each block holds the elements of one
index along it. The Jacobian pattern within a cell is then the same for every
cell and falls into one connected part per index of the set, which a solve's
linear solves and its convergence test take as blocks of their own.
"""
function block_axes(a::OperatorArtifacts, blocks)
    candidates = nothing
    for en in a.entries, name in (en.u, en.v)
        variable = get(a.sv.variables, name, nothing)
        (variable === nothing || variable.shape === nothing) && return blocks
        shape = variable.shape
        once = Set{String}(String(d) for d in shape if count(==(d), shape) == 1)
        candidates = candidates === nothing ? once : intersect(candidates, once)
    end
    candidates === nothing && return blocks
    for set in sort!(collect(candidates))
        set in blocks.axes && continue
        refined = sparse_cell_blocks(a, vcat(blocks.axes, set), true)
        refined === nothing || (blocks = refined)
    end
    return blocks
end

# The leaves store each index's current Markowitz cost. Internal nodes
# store the cheapest descendant, with ties resolved by natural index.
function update_pivot_cost!(tree, at, value)
    tree[at] = value
    while at > 1
        at ÷= 2
        tree[at] = min(tree[2 * at], tree[2 * at + 1])
    end
    return
end

function sparse_markowitz(size, pattern)
    rows = [Set{Int}() for _ in 1:size]
    columns = [Set{Int}() for _ in 1:size]
    for (i, j) in pattern
        push!(rows[i], j)
        push!(columns[j], i)
    end
    cost(i) = (widemul(length(rows[i]), length(columns[i])), i)
    capacity = nextpow(2, max(size, 1))
    absent = (typemax(Int128), typemax(Int))
    candidates = fill(absent, 2 * capacity - 1)
    for i in 1:size
        candidates[capacity + i - 1] = cost(i)
    end
    for i in (capacity - 1):-1:1
        candidates[i] = min(candidates[2 * i], candidates[2 * i + 1])
    end
    ordering = Int[]
    lu_fill = Set{Tuple{Int, Int}}()
    for _ in 1:size
        _, pivot = candidates[1]
        push!(ordering, pivot)
        update_pivot_cost!(candidates, capacity + pivot - 1, absent)
        right, below = rows[pivot], columns[pivot]
        for j in right
            delete!(columns[j], pivot)
        end
        for i in below
            delete!(rows[i], pivot)
            for j in right
                if i != j && j ∉ rows[i]
                    push!(rows[i], j)
                    push!(columns[j], i)
                    push!(lu_fill, (i, j))
                end
            end
        end
        for i in union(right, below)
            update_pivot_cost!(candidates, capacity + i - 1, cost(i))
        end
    end
    return ordering, lu_fill
end

# Keep the same ordering, element list and sorted nonzero pairs as
# EarthSciASTDiff's dense cell-block plan.
function sparse_cell_block_plan(blocks)
    ordering, fill = sparse_markowitz(blocks.size, blocks.pattern)
    position = invperm(ordering)
    permute(pairs) = [(position[i], position[j]) for (i, j) in pairs]
    pattern = permute(blocks.pattern)
    append!(pattern, [(i, i) for i in 1:blocks.size]) # W = I − γJ
    elements = Any[]
    for name in blocks.names
        var = blocks.vars[name]
        for cell in CartesianIndices(Tuple(var.extents[var.inner_dims]))
            push!(elements, Any[name, collect(Int, Tuple(cell))])
        end
    end
    return Dict{String, Any}(
        "vars" => blocks.names, "cell_axes" => blocks.axes, "elements" => elements[ordering],
        "ordering" => ordering, "pattern" => [Any[p...] for p in sort!(pattern)],
        "lu_pattern" => [Any[p...] for p in sort!(vcat(pattern, permute(fill)))]
    )
end

"""
    coupling(op, m, axes) -> Symbol

The operator's **coupling** (§5.4, D224): the class §5.2.4 gives its terms'
structure-only band lists without their argument bands, so only the states
its right-hand side reads, and at which cells, count. What an operator
reference reads in a parameter or observed array, a stencil on values fixed
during the solve, couples no two cells of the Jacobian: it widens the
locality, not the coupling, which is never wider. `structure.block` reads it.
"""
function coupling(op::PlanOperator, m::PlanModel, axes::Axes)
    states = BandEntry[x for t in op.terms for x in something(t.bands, BandEntry[]) if !x.argument]
    return first(classify_bands(states, m.shapes, axes, m.sizes))
end

function operator_structure(b::DiffBackend, ctx, op::PlanOperator, frozen_only::Bool = false, refine_blocks::Bool = is_algebraic(op))
    a = artifacts!(b, ctx, op; coefficients = !frozen_only)
    m, axes = ctx.model, ctx.axes
    if is_algebraic(op)
        # §6.4: an algebraic operator's class and radius from its residual
        # document's bands, which are also its pattern.
        op.locality, op.radius = classify_bands(a.bands, m.shapes, axes, m.sizes)
        op.locality === :stencil && (op.radius = Dict{String, Tuple{Int, Int}}(X => get(op.radius, X, (0, 0)) for X in axes.horizontal))
    end
    loc = need_locality(op)
    # The block reads the coupling, not the locality (§5.4, D224).
    cpl = is_algebraic(op) ? loc : coupling(op, m, axes)
    # The class and factorization use the same cell layout. An operator
    # run only frozen has no Jacobian to factor (D151, D195).
    cls = EarthSciASTDiff.detect_structure(a.entries, a.sv)
    blocks = nothing
    if !frozen_only && !(cls in (:empty, :block_diagonal))
        cax = cell_axes(axes, a)
        cax === nothing || (blocks = sparse_cell_blocks(a, cax, cpl === :pointwise))
        # §5.4, D256: a solved operator's blocks as small as its coupling.
        blocks !== nothing && refine_blocks && cpl === :pointwise && (blocks = block_axes(a, blocks))
    end
    blocks === nothing || (cls = :cell_block)
    s = Dict{String, Any}(
        "class" => String(cls),
        "linear_in_u" => (frozen_only ? frozen_linearity(b, ctx, op, a.sv) : linear_in_u(m, a.sv, a.entries)),
        "depends_on_t" => depends_on_t(m, op),
        "bands" => Any[a.band_dicts...]
    )
    is_algebraic(op) || frozen_only || check_full_locality(op, a.bands, m, axes)
    # The footprint and the bandwidth read the pattern the locality and radius
    # were read from: the operator's terms' band lists (§5.2.2, §5.4).
    pattern() = is_algebraic(op) ? a.bands : BandEntry[x for t in op.terms for x in something(t.bands, BandEntry[])]
    if cpl === :pointwise && cls === :cell_block
        s["block"] = sparse_cell_block_plan(blocks)
    elseif cpl === :pointwise && cls === :block_diagonal
        factorization = EarthSciASTDiff.plan_factorization(a.entries, a.sv; structure = cls)
        p = EarthSciASTDiff.serialize_plan(factorization)
        s["block"] = Dict{String, Any}(
            "vars" => Any[p["block_vars"]...], "ordering" => Any[p["ordering"]...],
            "pattern" => p["pattern"], "lu_pattern" => p["lu_pattern"]
        )
    end
    # A column or stencil operator may have a block too (D224).
    if loc === :column
        # Only bands into the operator's own states set the bandwidth: a
        # state it only reads is held during its step (D143).
        w = Set(op.writes)
        kl, ku = column_bandwidth(BandEntry[x for x in pattern() if x.col in w], m, axes)
        s["column"] = Dict{String, Any}("axis" => axes.vertical, "kl" => kl, "ku" => ku)
        # The face sets of the vertical axis, which a banded leaf's columns
        # hold beside it (D153).
        fs = sort!([f for (f, c) in axes.faces if c == axes.vertical])
        isempty(fs) || (s["column"]["faces"] = Any[fs...])
        # The other axes of the model's states (D191): a banded leaf's columns
        # keep their elements inside a level, or in a border.
        os = sort!(
            [
                X for X in keys(m.sizes) if axis_role(axes, X) === :other && !haskey(axes.faces, X) &&
                    any(x -> X in get(m.shapes, x, String[]), m.states)
            ]
        )
        isempty(os) || (s["column"]["other"] = Any[os...])
    elseif loc === :stencil
        s["stencil"] = Dict{String, Any}("footprint" => stencil_footprint(pattern(), m, axes))
    end
    return s
end

# ---------------------------------------------------------------------------
# Pass 5: the Gershgorin bound (§5.4, §5.5.2)

"""Whether a band coefficient of the operator references a data-fed parameter, directly or through an observed's definition, transitively (§5.5.2 rule 4)."""
function jacobian_reads_forcing(b::DiffBackend, ctx, op::PlanOperator)
    m = ctx.model
    isempty(m.forcing) && return false
    a = artifacts!(b, ctx, op)
    names = Set{String}(n for en in a.entries for n in EarthSciAST.free_variables(en.band.coef))
    any(n -> is_forcing(m, n), names) && return true
    for o in live_observeds(m, names), r in get(m.observed_rhs, o, ASTExpr[])
        any(n -> is_forcing(m, n), EarthSciAST.free_variables(r)) && return true
    end
    return false
end

function gershgorin_bound(b::DiffBackend, ctx, op::PlanOperator)
    B = jac_built!(b, ctx, op)
    a = b.ops[op.name]
    rows = state_dofs(layout!(b, ctx), op.writes)
    ρ = maximum(
        (
            hold!(b, ctx, op, u, t, sample_forcing(b, ctx, s));
            gershgorin(band_jacobian(B, a.points, u, t, sample_forcing(b, ctx, s)), rows)
        ) for (s, (t, u)) in enumerate(samples!(b, ctx))
    )
    get!(b.report, "gershgorin", Dict{String, Any}())[op.name] = ρ
    return ρ
end

# ---------------------------------------------------------------------------
# Passes 6 and 8: derived documents and validation (§6, §7.7, §8)

"""
    rosenbrock_time_operators(ctx, schedule) -> Set{String}

The operators §6.7 gives a time-derivative document (D102): those whose
`structure.depends_on_t` is true that a leaf or coupled node of the resolved
`schedule` advances (not through its `frozen` entries alone) with a
Rosenbrock method.
"""
function rosenbrock_time_operators(ctx, schedule)
    out = Set{String}()
    function walk(n)
        for k in ("leaf", "coupled")
            haskey(n, k) || continue
            TABLEAUS[n["alg"]].family === :rosenbrock || continue
            for o in _as_list(n[k])
                op_depends_on_t(ctx, o) && push!(out, String(o))
            end
        end
        for k in ("sequence", "strang"), c in get(n, k, Any[])
            walk(c)
        end
        for k in ("subcycle", "every")
            haskey(n, k) && walk(n[k])
        end
        return
    end
    walk(schedule)
    return out
end

"""
The operators whose reverse step takes second-order products (spec/plan.md
§6.6): those a Rosenbrock leaf (or `coupled` node) of the resolved schedule
advances, with the method's stage count, and those a linearized implicit
step advances, one stage (spec/adjoint.md §4.5: a `BackwardEuler` node with
`implicit_solve: "linearized"`, every operator; an `IMEXEuler` node with it,
the operators of its implicit part). Each has the largest count.
"""
function second_order_stages(ctx, schedule)
    out = Dict{String, Int}()
    function walk(n)
        for k in ("leaf", "coupled")
            haskey(n, k) || continue
            alg = n["alg"]
            tab = TABLEAUS[alg]
            linearized = get(n, "implicit_solve", "converged") == "linearized"
            ops, stages = if tab.family === :rosenbrock
                _as_list(n[k]), tab.stages
            elseif alg == "BackwardEuler" && linearized
                _as_list(n[k]), 1
            elseif alg == "IMEXEuler" && linearized
                _as_list(n["imex"]["implicit"]), 1
            else
                continue
            end
            for o in ops
                out[String(o)] = max(get(out, String(o), 0), stages)
            end
        end
        for k in ("sequence", "strang"), c in get(n, k, Any[])
            walk(c)
        end
        for k in ("subcycle", "every")
            haskey(n, k) && walk(n[k])
        end
        return
    end
    walk(schedule)
    return out
end

"""
The operators of the resolved schedule that get a state product `vjp_u`
(spec/plan.md §6.6): those whose Jacobian no reverse step forms, though it
takes `Jᵀw`.
"""
function state_product_operators(schedule)
    out = Set{String}()
    function walk(n)
        for k in ("leaf", "coupled")
            haskey(n, k) || continue
            family = TABLEAUS[n["alg"]].family
            implicit = family === :imex ? _as_list(n["imex"]["implicit"]) : String[]
            all_explicit = family === :explicit_rk || (family === :theta && n["theta"] == 0)
            for o in _as_list(n[k])
                (all_explicit || (family === :imex && !(o in implicit))) && push!(out, String(o))
            end
        end
        for k in ("sequence", "strang"), c in get(n, k, Any[])
            walk(c)
        end
        for k in ("subcycle", "every")
            haskey(n, k) && walk(n[k])
        end
        return
    end
    walk(schedule)
    return out
end

function derived_and_validation(b::DiffBackend, ctx, schedule = nothing; validate = b.validate)
    bind!(b, ctx)
    m = ctx.model
    names = sort!(collect(keys(ctx.ops)))
    timed = schedule === nothing ? Set{String}() : rosenbrock_time_operators(ctx, schedule)
    rstages = schedule === nothing ? Dict{String, Int}() : second_order_stages(ctx, schedule)
    sproducts = schedule === nothing || !haskey(ctx.config, "adjoint") ? Set{String}() : state_product_operators(schedule)
    # Frozen tendencies and split operators evaluated explicitly need no Jacobian.
    rhs_only = Set{String}()
    # §6.2: an operator only implicit split fast stages differentiate, with
    # a band column outside its writes, has a `split_jacobian` document.
    split_jac = Set{String}()
    root = schedule === nothing ? nothing : build_snode(schedule, "root", "/schedule", false)
    if root !== nothing
        split_only, implicit, implicit_fast = split_jacobian_uses(root, o -> has_own_jacobian_column(ctx.ops[o].writes, ctx.ops[o].structure))
        union!(rhs_only, frozen_only(root), setdiff(split_only, implicit))
        union!(split_jac, intersect(split_only, implicit_fast))
    end
    wrt_params = wrt_parameter_list(ctx, root)
    # §7.6 (D286): the data-fed parameters a `forcing:` entry matches, and the
    # refusal of a reader without a forcing product.
    wrt_forcing = wrt_forcing_list(ctx)
    check_forcing_readers(ctx, wrt_forcing)
    op_forcing(op) = [f for f in operator_forcing_reads(m, op, get(ctx.held, op.name, nothing)) if insorted(f, wrt_forcing)]
    derived = Dict{String, Any}()
    for o in names
        op = ctx.ops[o]
        docs = Any[(is_algebraic(op) ? "residual" : "rhs", artifacts!(b, ctx, op).rhs)]
        if !(o in rhs_only)
            o in split_jac && !is_algebraic(op) && b.ops[o].jac_bands === nothing && split_jacobian!(b, ctx, op)
            jd = jacobian_document!(b, ctx, op)
            push!(docs, (b.ops[o].jac_bands === nothing ? "jacobian" : "split_jacobian", jd))
        end
        if o in timed
            # §6.7: the document, and the time bands in the plan's structure.
            push!(docs, ("time_derivative", time_document!(b, ctx, op)))
            op.structure["time_bands"] = Any[band_json(en) for en in b.ops[o].time_entries]
        end
        # §6.9 (D165): the held-values document.
        hd = held_document!(b, ctx, op)
        hd === nothing || push!(docs, ("held", hd))
        samples = get(ctx.split_samples, o, Dict())
        prior = vcat(get(samples, "lagged", String[]), get(samples, "carried", String[]))
        if !isempty(prior)
            other = setdiff(ctx.held[o], prior)
            # Keep the predictor-held states in scope when sampling a prior substep.
            d = observed_document(with_held(m, other), o, prior)
            b.observed_docs["derived/$o.lagged.esm"] = d
            push!(docs, ("lagged", d))
        end
        is_algebraic(op) && append!(docs, frozen_documents!(b, ctx, op))
        product_documents!(b, ctx, op, wrt_params)
        # §6.6 (D286): the forcing product.
        is_algebraic(op) || forcing_products!(b, ctx, op, op_forcing(op))
        # §6.6: the state product.
        is_algebraic(op) || !(o in sproducts) || state_product_document!(b, ctx, op)
        # §6.6 (M4): the second-order products of an operator a Rosenbrock leaf advances.
        is_algebraic(op) || !haskey(rstages, o) || second_order_documents!(b, ctx, op, rstages[o], o in timed, wrt_params, op_forcing(op))
        haskey(b.products, o) && append!(docs, first(b.products[o]))
        for (kind, d) in docs
            # SHA's `sha256(::String)` re-hashes the whole string for every
            # block (its copy's alias check takes the string's `objectid`), so a
            # document of megabytes takes minutes; a byte vector does not.
            derived["derived/$o.$kind.esm"] = Dict{String, Any}(
                "kind" => kind, "operator" => o, "sha256" => bytes2hex(sha256(Vector{UInt8}(d.bytes)))
            )
        end
    end
    # §6.15 (D287): the initial condition's products.
    b.initial_condition = nothing
    initial_condition!(b, ctx, derived, wrt_params, wrt_forcing)
    # §6.8 (D132): each map operator's document, of its sources in target
    # order, and each observed step limit's.
    abstols = schedule === nothing ? String[] : abstol_names(allnodes(build_snode(schedule, "root", "/schedule", false)))
    for (kind, o, obs) in vcat(
            Any[("map", o, Any[e["map"][t] for t in e["writes"]]) for (o, e) in ctx.maps],
            Any[("limit", l, Any[l]) for l in ctx.limits],
            # Each named absolute tolerance's (spec/run-config.md §4.2).
            Any[("abstol", v, Any[v]) for v in abstols]
        )
        d = observed_document(m, o, String.(obs))
        path = "derived/$o.$kind.esm"
        b.observed_docs[path] = d
        derived[path] = Dict{String, Any}("kind" => kind, "operator" => o, "sha256" => bytes2hex(sha256(Vector{UInt8}(d.bytes))))
    end
    # §6.8 (D182): each expression limit's document, `D(frozen_1)` its
    # expression (the minimum over its cells for an array one).
    for (o, e, G) in expr_limits(ctx.config)
        refs = Set{String}()
        shape = expr_limit_top_shape(m, e, refs)
        decl = Dict{String, Any}("type" => "unknown", "default" => 0.0)
        # D196: a grouped array limit holds its value at each group.
        isempty(G) || isempty(shape) || (decl["shape"] = Any[G...])
        extra = Any[(frozen_state(1), decl, expr_limit_rhs(m, e, G))]
        d = DerivedDocument(_rhs_document(m, o, Term[], false; extra, extra_refs = sort!(collect(refs))))
        path = "derived/$o.limit.esm"
        b.observed_docs[path] = d
        derived[path] = Dict{String, Any}("kind" => "limit", "operator" => o, "sha256" => bytes2hex(sha256(Vector{UInt8}(d.bytes))))
    end
    # §6.10 (D212): each subcycle's switching document, of its located
    # regimes and then their switching functions, in tree order.
    if schedule !== nothing
        for n in allnodes(build_snode(schedule, "root", "/schedule", false))
            located = String[o for (o, _) in tolerance_locate(n)]
            isempty(located) && continue
            d = switching_document(m, n.id, located)
            path = "derived/$(n.id).switching.esm"
            b.observed_docs[path] = d
            derived[path] = Dict{String, Any}("kind" => "switching", "operator" => n.id, "sha256" => bytes2hex(sha256(Vector{UInt8}(d.bytes))))
        end
    end
    # §6.11 (D226): with no right-hand-side or residual document, the state
    # document, from which a runtime takes the layout, u0 and parameters.
    if isempty(names)
        d = DerivedDocument(rhs_document(m, "state", Term[]))
        b.observed_docs[STATE_DOCUMENT] = d
        derived[STATE_DOCUMENT] = Dict{String, Any}("kind" => "state", "sha256" => bytes2hex(sha256(Vector{UInt8}(d.bytes))))
    end
    # D196: the coupling test of each subcycle with group, after the map and
    # limit documents, before pass 8.
    check_coupling(b, ctx, schedule)
    # §8.1, in the order validation lists the checks; the first failure refuses.
    # `rhs_sum` is structural: it builds and evaluates nothing (D91).
    b.report["rhs_sum"] = Dict{String, Any}(
        "summands" => rhs_sum_check(
            m, [(o, b.ops[o].rhs.flat) for o in names if !is_algebraic(ctx.ops[o])];
            expanded = ctx.terms, inline = !isempty(get(ctx.config, "inline", Any[])), held = ctx.held
        )
    )
    validation = Any[Dict{String, Any}("check" => "rhs_sum", "passed" => true)]
    for o in names
        op = ctx.ops[o]
        # `non_empty` runs first, so an operator that reads a state but has
        # no band is `validation_empty_operator` rather than a `band_model`
        # failure.
        non_empty_check(b, ctx, op)
        push!(validation, Dict{String, Any}("check" => "non_empty", "operator" => o, "passed" => true))
        # D188: the numerical checks of the bands run only with
        # `validate = "full"`, and the plan's `validation` lists neither
        # (their results are in the report), so the plan is the same.
        validate == "full" || continue
        o in rhs_only || band_model_check!(b, ctx, op)
        # `time_band_model` (§8.1, D107): made here because Julia
        # differentiates exactly in t; a planner that cannot skips it.
        o in timed && time_band_model_check!(b, ctx, op)
    end
    return derived, validation
end

struct TimeModelTag end

"""
    time_band_model_check!(b, ctx, op)

§8.1 `time_band_model`, Julia's form (D102): at each sampled state, ``f_t^B``
from the time-derivative document (field `J_k`'s cell `f` added into its row
variable's cell `f`) against ForwardDiff's derivative in `t` (one dual
direction) of the right-hand-side document, forcing held at the sample's,
rows of `writes` only: `|fB - fI| ≤ 1e-10 M_r` with
`M_r = max(|fB|, |fI|, |f_r| / max(|t_s|, 1))`, and `fI = 0` exactly in a
row no time band writes. Keeps ForwardDiff's
values at the banded rows for the band-value file (§8.2, `time_entries`).
"""
function time_band_model_check!(b::DiffBackend, ctx, op::PlanOperator)
    L = layout!(b, ctx)
    R = rhs_built!(b, ctx, op)
    T = time_built!(b, ctx, op)
    a = b.ops[op.name]
    rows = state_dofs(L, op.writes)
    # The canonical rows of each field's cells.
    places = [(k, state_dofs(L, [String(en.u)])) for (k, en) in enumerate(a.time_entries)]
    banded = sort!(unique!(reduce(vcat, (r for (_, r) in places); init = Int[])))
    D = ForwardDiff.Dual{TimeModelTag, Float64, 1}
    worst = 0.0
    values = Vector{Vector{Float64}}()
    for (s, (t, u)) in enumerate(samples!(b, ctx))
        F = sample_forcing(b, ctx, s)
        hold!(b, ctx, op, u, t, F)
        du = eval_slots(T, u, t, F)
        fB = zeros(length(u))
        for (k, rs) in places
            for (f, r) in enumerate(rs)
                fB[r] += du[T.fields[k][f]]
            end
        end
        ud = D[D(x, ForwardDiff.Partials((0.0,))) for x in u]
        fd = eval_rhs(R, ud, D(t, ForwardDiff.Partials((1.0,))), F)
        for r in rows
            fr = ForwardDiff.value(fd[r])
            fI = ForwardDiff.partials(fd[r])[1]
            if !insorted(r, banded)
                fI == 0 || refuse(
                    "validation_time_band_model_failed", "/model",
                    "operator $(op.name) at t = $t: its right-hand side in row $(L.names[r]) depends on t " *
                        "(ForwardDiff's derivative $fI) but no time band writes it"
                )
                continue
            end
            Mr = max(abs(fB[r]), abs(fI), abs(fr) / max(abs(t), 1.0))
            d = abs(fB[r] - fI)
            worst = max(worst, d == 0 ? 0.0 : d / Mr)
            d <= 1.0e-10 * Mr || refuse(
                "validation_time_band_model_failed", "/model",
                "operator $(op.name) at t = $t: f_t at $(L.names[r]) is $(fB[r]) from the time bands, " *
                    "ForwardDiff's is $fI (row scale $Mr)"
            )
        end
        push!(values, Float64[ForwardDiff.partials(fd[r])[1] for r in banded])
    end
    get!(b.report, "time_band_model", Dict{String, Any}())[op.name] = worst
    b.timevalues[op.name] = (banded, values)
    return
end

"""
    band_model_check!(b, ctx, op)

§8.1 `band_model`, Julia's form (§8.2): at each sampled state, the band
Jacobian from the Jacobian document's fields and the bands against
ForwardDiff's Jacobian of the right-hand-side document on the band pattern,
the pattern's columns coloured as §8.2 colours them and each colour seeded as
one direction, rows of `writes` only: every band value finite, `|J^B − J^I|
≤ 1e-10 M_r` per pattern entry, and no nonzero partial of a row in the direction of a colour none of
its pattern columns has. Keeps the ForwardDiff values on the band pattern for
the band-value file (§8.2).
"""
function band_model_check!(b::DiffBackend, ctx, op::PlanOperator)
    L = layout!(b, ctx)
    R = rhs_built!(b, ctx, op)
    B = jac_built!(b, ctx, op)
    a = b.ops[op.name]
    P = BandPattern(a.points, ndofs(L))
    colour = colour_columns(P)
    rows = state_dofs(L, op.writes)
    # A split_jacobian document (§6.2) is the Jacobian with every state the
    # operator does not write held at its sampled value: only its own
    # columns are seeded.
    if a.jac_bands !== nothing
        own = falses(length(colour))
        own[rows] .= true
        colour[.!own] .= -1
    end
    worst = 0.0
    samples = BandValueSample[]
    for (s, (t, u)) in enumerate(samples!(b, ctx))
        F = sample_forcing(b, ctx, s)
        # §5.4.1: the held values stay those of the sampled state.
        hold!(b, ctx, op, u, t, F)
        JB = band_values(B, P, a.points, u, t, F)
        # A non-finite band value fails the check whatever the independent
        # Jacobian says: every comparison with NaN is false.
        for r in rows, i in entry_range(P, r)
            isfinite(JB[i]) || refuse(
                "validation_band_model_failed", "/model",
                "operator $(op.name) at t = $t: band Jacobian entry ($(L.names[r]), $(L.names[P.cols[i]])) is non-finite ($(JB[i]))"
            )
        end
        JI, off = forwarddiff_colours(R, u, t, P, colour, rows; F)
        if off !== nothing
            r, k, v = off
            refuse(
                "validation_band_model_failed", "/model",
                "operator $(op.name) at t = $t: its right-hand side in row $(L.names[r]) has the partial $v " *
                    "in the direction of the columns of colour $k, none of which a band covers in that row"
            )
        end
        for r in rows
            rng = entry_range(P, r)
            Mr = 0.0
            for i in rng
                isfinite(JI[i]) || refuse(
                    "validation_band_model_failed", "/model",
                    "operator $(op.name) at t = $t: ForwardDiff's Jacobian entry ($(L.names[r]), $(L.names[P.cols[i]])) is non-finite ($(JI[i]))"
                )
                Mr = max(Mr, abs(JB[i]), abs(JI[i]))
            end
            for i in rng
                d = abs(JB[i] - JI[i])
                worst = max(worst, d == 0 ? 0.0 : d / Mr)
                d <= 1.0e-10 * Mr || refuse(
                    "validation_band_model_failed", "/model",
                    "operator $(op.name) at t = $t: band Jacobian entry ($(L.names[r]), $(L.names[P.cols[i]])) is $(JB[i]), " *
                        "ForwardDiff's is $(JI[i]) (row scale $Mr)"
                )
            end
        end
        push!(samples, BandValueSample(t, u, F, JI))
    end
    get!(b.report, "band_model", Dict{String, Any}())[op.name] = worst
    get!(b.report, "band_model_colours", Dict{String, Any}())[op.name] = isempty(colour) ? 0 : maximum(colour) + 1
    b.bandvalues[op.name] = BandValues(op.name, P, samples)
    return
end

"""One sampled state of a band-value file (§8.2): `t`, `u`, the forcing `F` (or `nothing`) and ForwardDiff's values on the pattern."""
struct BandValueSample
    t::Float64
    u::Vector{Float64}
    F::Any
    values::Vector{Float64}
end

"""An operator's band values (§8.2): its pattern and one [`BandValueSample`](@ref) per sampled state."""
struct BandValues
    op::String
    pattern::BandPattern
    samples::Vector{BandValueSample}
end

"""
    bandvalues_json(b, ctx, v::BandValues) -> Dict

The band-value file `validation/<operator>.bandvalues.json` (§8.2): per
sampled state its `t`, `u` (every DOF), `forcing` (when the model has
data-fed parameters) and `entries`, every distinct (row, column) of the band
pattern with ForwardDiff's value, sorted by row then column element name.
"""
function bandvalues_json(b::DiffBackend, ctx, v::BandValues)
    L = layout!(b, ctx)
    P = v.pattern
    rc = Tuple{Int, Int}[(r, P.cols[i]) for r in 1:P.n for i in entry_range(P, r)]
    order = sortperm(rc; by = x -> (L.names[x[1]], L.names[x[2]]))
    out = Any[]
    tv = get(b.timevalues, v.op, nothing)
    torder = tv === nothing ? nothing : sortperm(tv[1]; by = r -> L.names[r])
    for (k, s) in enumerate(v.samples)
        sample = Dict{String, Any}(
            "t" => s.t, "u" => Dict{String, Any}(L.names[n] => s.u[n] for n in eachindex(s.u)),
            "entries" => Any[Any[L.names[rc[i][1]], L.names[rc[i][2]], s.values[i]] for i in order]
        )
        # §8.1 `time_band_model` (D102): ForwardDiff's f_t at every row a time
        # band writes, sorted by element name.
        tv === nothing || (sample["time_entries"] = Any[Any[L.names[tv[1][i]], tv[2][k][i]] for i in torder])
        # §8.2: the sampled forcing values at every element of the canonical
        # forcing order (the used data-fed parameters only).
        s.F === nothing || (sample["forcing"] = forcing_element_values(ctx.model, s.F))
        push!(out, sample)
    end
    return Dict{String, Any}("samples" => out)
end

"""§8.1 `non_empty`: the operator has a term, and a band when any of its terms references a state outside an `ifelse` condition."""
function non_empty_check(b::DiffBackend, ctx, op::PlanOperator)
    if is_algebraic(op)
        isempty(b.ops[op.name].entries) && refuse("validation_empty_operator", "/model", "algebraic operator $(op.name) has no band")
        return
    end
    isempty(op.terms) && refuse("validation_empty_operator", "/model", "operator $(op.name) has no term")
    # A state read only in an `ifelse` condition gives a piecewise-constant
    # term, with no band (spec/methods.md §16).
    reads_state = any(t -> any(n -> is_state(ctx.model, n), names_outside_conditions(ctx.model, t.expr)), op.terms)
    reads_state && isempty(b.ops[op.name].entries) && refuse(
        "validation_empty_operator", "/model",
        "operator $(op.name) has no band although its terms reference a state"
    )
    return
end

"""The values of `F` at every element of the used data-fed parameters, by element name (`x[i,j,…]`, a scalar's bare name; §8.2)."""
function forcing_element_values(m::PlanModel, F)
    out = Dict{String, Any}()
    for n in used_forcing(m)
        ext = Int[m.sizes[X] for X in m.forcing[n].shape]
        for (i, c) in enumerate(cells(ext))
            out[element_name(n, c)] = F[n][i]
        end
    end
    return out
end

"""The derived documents' bytes by plan-relative path (`derived/<op>.<kind>.esm`)."""
function derived_files(b::DiffBackend)
    out = Dict{String, String}()
    for (o, a) in b.ops
        out["derived/$o.$(is_algebraic(b.ctx.ops[o]) ? "residual" : "rhs").esm"] = a.rhs.bytes
        a.jac === nothing || (out["derived/$o.$(a.jac_bands === nothing ? "jacobian" : "split_jacobian").esm"] = a.jac.bytes)
        a.time === nothing || (out["derived/$o.time_derivative.esm"] = a.time.bytes)
        a.held === nothing || (out["derived/$o.held.esm"] = a.held.bytes)
    end
    for (o, docs) in b.frozen, (kind, d) in docs
        out["derived/$o.$kind.esm"] = d.bytes
    end
    for (o, (docs, _)) in b.products, (kind, d) in docs
        out["derived/$o.$kind.esm"] = d.bytes
    end
    for (path, d) in b.observed_docs
        out[path] = d.bytes
    end
    return out
end
derived_files(::PlanBackend) = nothing

"""The cell axes the structure reads (§5.4): the horizontal axes in order, then the vertical one if any band endpoint uses it or one of its face sets; `nothing` when there are none."""
function cell_axes(axes::Axes, a::OperatorArtifacts)
    c = String[axes.horizontal...]
    if axes.vertical !== nothing
        uses_vertical(name) = any(d -> cell_axis(axes, d) == axes.vertical, something(a.sv.variables[name].shape, ()))
        any(en -> uses_vertical(en.u) || uses_vertical(en.v), a.entries) && push!(c, axes.vertical)
    end
    return isempty(c) ? nothing : c
end
