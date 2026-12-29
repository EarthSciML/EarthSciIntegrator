# Evaluating derived documents in canonical order (spec/plan.md §4, §5.5.1,
# §8): the DOF layout, the sampled states, a document's right-hand side and
# its ForwardDiff Jacobian through EarthSciAST's `f!`, and the band Jacobian
# assembled from a Jacobian document's band fields.

"""
    DofLayout

The canonical state order (§4): states sorted by code point, each array's
cells column-major. `offset[x]` is state `x`'s first DOF (0-based) and
`extents[x]` its extents (empty for a scalar); `names[n+1]` is DOF `n`'s
element name as EarthSciAST writes it (`x` or `x[i,j,…]`).
"""
struct DofLayout
    offset::Dict{String, Int}
    extents::Dict{String, Vector{Int}}
    names::AbstractVector{String}
end

"""
    ElementNames(vars, extents)

The element names of a canonical layout (each of `vars`, in order, its cells
column-major), computed when read rather than stored: a whole-domain layout
has millions of them. Two of them are equal when their variables and
extents are.
"""
struct ElementNames <: AbstractVector{String}
    vars::Vector{String}
    starts::Vector{Int}              # each variable's 0-based offset
    extents::Vector{Vector{Int}}
    n::Int
end
function ElementNames(vars::Vector{String}, extents::Vector{Vector{Int}})
    starts = Int[]
    n = 0
    for e in extents
        push!(starts, n)
        n += prod(e; init = 1)
    end
    return ElementNames(vars, starts, extents, n)
end
Base.size(e::ElementNames) = (e.n,)
Base.IndexStyle(::Type{ElementNames}) = IndexLinear()
function Base.getindex(e::ElementNames, i::Int)
    @boundscheck checkbounds(e, i)
    v = searchsortedlast(e.starts, i - 1)
    # Skip any empty variable that starts at the same offset.
    while prod(e.extents[v]; init = 1) == 0
        v += 1
    end
    ext = e.extents[v]
    isempty(ext) && return e.vars[v]
    r = i - 1 - e.starts[v]
    cell = Vector{Int}(undef, length(ext))
    for d in eachindex(ext)
        cell[d] = r % ext[d] + 1
        r ÷= ext[d]
    end
    return element_name(e.vars[v], cell)
end
Base.:(==)(a::ElementNames, b::ElementNames) = a.vars == b.vars && a.extents == b.extents

"""The canonical layout of the variables of `ext` (name => extents): sorted by code point, each array's cells column-major."""
function DofLayout(ext::Dict{String, Vector{Int}})
    vars = sort!(collect(keys(ext)))
    names = ElementNames(vars, [ext[x] for x in vars])
    return DofLayout(Dict{String, Int}(x => o for (x, o) in zip(vars, names.starts)), ext, names)
end

"""
    layout_positions(missing, Lf, L) -> Vector{Int}

For each element of layout `L`, in order, its position in layout `Lf`, whole
variables at a time where `Lf` has the variable with the same extents (both
column-major); `missing(name)` for an element `Lf` lacks (which may throw).
"""
function layout_positions(missing, Lf::DofLayout, L::DofLayout)
    out = Vector{Int}(undef, length(L.names))
    at = nothing
    for (x, o) in L.offset
        ext = L.extents[x]
        n = prod(ext; init = 1)
        if haskey(Lf.offset, x) && Lf.extents[x] == ext
            for k in 1:n
                out[o + k] = Lf.offset[x] + k
            end
        else
            at === nothing && (at = Dict(nm => i for (i, nm) in enumerate(Lf.names)))
            for k in 1:n
                nm = L.names[o + k]
                out[o + k] = get(() -> missing(nm), at, nm)
            end
        end
    end
    return out
end

"""Element name `x[i,j,…]` (or `x` for a scalar), as EarthSciAST's state layout writes it."""
element_name(x::AbstractString, cell) = isempty(cell) ? String(x) : string(x, "[", join(cell, ","), "]")

"""The cells of a box of extents `ext`, column-major: first index fastest."""
cells(ext::AbstractVector{Int}) = box_cells([(1, n) for n in ext])

"""The cells of the box of inclusive ranges `[(lo, hi), …]`, column-major, as a vector."""
box_cells(rs) = isempty(rs) ? [Int[]] : vec([collect(c) for c in Iterators.product((lo:hi for (lo, hi) in rs)...)])

function DofLayout(m::PlanModel)
    offset = Dict{String, Int}()
    extents = Dict{String, Vector{Int}}()
    names = String[]
    for x in m.canonical
        ext = Int[m.sizes[X] for X in get(m.shapes, x, String[])]
        offset[x] = length(names)
        extents[x] = ext
        append!(names, element_name(x, c) for c in cells(ext))
    end
    return DofLayout(offset, extents, names)
end

ndofs(L::DofLayout) = length(L.names)

"""The 1-based column-major linear index of `cell` in a box of extents `ext`."""
function linear_index(ext::AbstractVector{Int}, cell::AbstractVector{Int})
    i, stride = 1, 1
    for d in eachindex(ext)
        i += (cell[d] - 1) * stride
        stride *= ext[d]
    end
    return i
end

"""The 1-based DOF of state `x`'s `cell`, or `nothing` when the cell is outside the state's extents (a ghost read)."""
function dof(L::DofLayout, x::AbstractString, cell::AbstractVector{Int})
    ext = L.extents[x]
    length(cell) == length(ext) || return nothing
    all(d -> 1 <= cell[d] <= ext[d], eachindex(ext)) || return nothing
    return L.offset[x] + linear_index(ext, cell)
end

"""The 1-based DOFs of every cell of the states `xs`."""
state_dofs(L::DofLayout, xs) = sort!([L.offset[x] + i for x in xs for i in 1:prod(L.extents[x]; init = 1)])

# ---------------------------------------------------------------------------
# Sampled states (§5.5.1)

"""`r_{s,n}` of §5.5.1: SplitMix64 of `z = 2³² s + n`, scaled into [0, 1)."""
function splitmix_unit(s::Integer, n::Integer)
    z = (UInt64(s) << 32) + UInt64(n)
    z += 0x9E3779B97F4A7C15
    z = (z ⊻ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ⊻ (z >> 27)) * 0x94D049BB133111EB
    z = z ⊻ (z >> 31)
    return Float64(z >> 11) * 0x1p-53
end

"""
    sampled_states(u0, (t0, tf)) -> Vector{Tuple{Float64, Vector{Float64}}}

§5.5.1: `(t_s, u_s)` for s = 1, 2, 3: `t_s = t0 + (tf − t0) q_s`, `q_s` = 0.25,
0.5, 0.75, and `u_s[n] = b_n (0.5 + r_{s,n})`, `b_n` the initial state's
`u0[n]`, or 1 where that is zero; `base`, when given, replaces that rule
([`sampling_base`](@ref)).
"""
function sampled_states(u0::AbstractVector{Float64}, time::Tuple{Float64, Float64}; base = nothing)
    t0, tf = time
    b = base === nothing ? [(x != 0 ? x : 1.0) for x in u0] : base
    return [
        (
            t0 + (tf - t0) * q,
            [b[n] * (0.5 + splitmix_unit(s, n - 1)) for n in eachindex(u0)],
        ) for (s, q) in enumerate((0.25, 0.5, 0.75))
    ]
end

"""
    sampling_base(u0, L, scales) -> Vector{Float64}

§5.5.1's sampling base with the run config's `sampling_scale` (D152): every
DOF of a state `scales` names takes that state's scale; every other DOF
`u0[n]`, or 1 where that is zero.
"""
function sampling_base(u0::AbstractVector{Float64}, L::DofLayout, scales::AbstractDict)
    b = [(x != 0 ? x : 1.0) for x in u0]
    for (name, s) in scales
        haskey(L.offset, name) || continue
        o = L.offset[name]
        b[(o + 1):(o + prod(L.extents[name]; init = 1))] .= Float64(s)
    end
    return b
end

"""
    sampled_forcing(names, defaults) -> Vector{Dict{String, Vector{Float64}}}

§5.5.1's sampled forcing values for s = 1, 2, 3: over the canonical forcing
order (the used data-fed parameters `names`, sorted by code point, each
column-major; `defaults[n]` its default's values in that order),
`F_s[m] = b^F_m (0.5 + r_{s+3,m})`, by parameter name.
"""
function sampled_forcing(names::AbstractVector{String}, defaults::AbstractDict)
    out = Dict{String, Vector{Float64}}[]
    for s in 1:3
        F = Dict{String, Vector{Float64}}()
        m = 0
        for n in sort(names)
            b = vec(defaults[n])
            F[n] = Float64[b[i] * (0.5 + splitmix_unit(s + 3, m + i - 1)) for i in eachindex(b)]
            m += length(b)
        end
        push!(out, F)
    end
    return out
end

# ---------------------------------------------------------------------------
# A document's right-hand side

"""
    BuiltDocument

A document built with EarthSciAST as spec/operator-interface.md §8.1 has
runtimes build it: `rhs_program(esm_problem(flat, tspan))` with the native
compiler, the problem built as its program (`program_build`), with one
workspace, its default forcing set and its parameter vector at the defaults.
The problem's own `f!` (the program's evaluator over the problem's layout,
generic in its element type) is kept for ForwardDiff's dual numbers, which
the program's Float64 workspace does not take (§8.2). Both are called with
one parameter representation, the program's parameter vector `pvec`: the
problem's own `p` (a named tuple of the same values in the same order) would
make Julia compile the generated code the two share once for each. `aux` is the program's `aux` buffer at zero, of the length
its layout gives (a whole-model program has none). Also: its initial state (its `u0`, in its own slot order), the
number of its state slots, `perm` mapping each canonical DOF to its slot,
and the slots of every band field `J_k` (column-major over the field's
shape) for a Jacobian document.
"""
struct BuiltDocument
    prog::EarthSciAST.RhsProgram
    ws::Any
    fs::EarthSciAST.ForcingSet
    pvec::Vector{Float64}
    aux::Vector{Float64}
    f!::Any
    u0::Vector{Float64}
    nslots::Int
    perm::Vector{Int}
    fields::Vector{Vector{Int}}
    # The data-fed parameters' live arrays of the problem whose `f!` is kept
    # (spec/plan.md §6.3), by flattened name; empty without data-fed
    # parameters. ForwardDiff's evaluations write the forcing into them.
    arrays::Dict{String, Array{Float64}}
    # The problem those arrays belong to, which is told when they are
    # rewritten (EarthSciAST's `notify_forcing_refresh!(prob, name)`).
    prob::Any
    # The slots of each state `probes` named to `build_document`, in that
    # order (column-major over its extents): the observeds' probe states of
    # an [`ObservedDocument`](@ref), or the held states of a held operator's
    # documents (spec/plan.md §5.4.1); empty otherwise.
    probes::Vector{Vector{Int}}
    # A held operator's document: the held values `_slots` writes into the
    # `probes` slots, set before each evaluation ([`hold!`](@ref)); `nothing`
    # otherwise.
    held::Base.RefValue{Any}
end

"""
The externally fed parameters of a flattened document: those whose `update`
has a rule with `from` (EarthSciAST's forcing slots, spec/plan.md §6.3).
"""
fed_parameters(flat::EarthSciAST.FlattenedSystem) = sort!(
    [n for (n, v) in flat.parameters if v.update !== nothing && any(u -> u.from !== nothing, v.update)]
)

"""
The value array of a data-fed parameter's `default` over its declared
`shape` (index-set names; a scalar's is one element): a number broadcast, an
inline array as EarthSciAST holds it.
"""
function default_array(flat::EarthSciAST.FlattenedSystem, n::AbstractString)
    v = flat.parameters[n]
    d = v.default
    dims = v.shape === nothing || isempty(v.shape) ? (1,) :
        Tuple(Int(flat.index_sets[X].size) for X in v.shape)
    d === nothing && error("data-fed parameter $n has no default to bind at construction (spec/plan.md §6.3)")
    d isa Real && return fill(Float64(d), dims)
    a = Array{Float64}(d)
    length(a) == prod(dims) || error("data-fed parameter $n: its default has $(length(a)) elements, its shape $dims")
    return reshape(a, dims)
end

"""Whether an `ic` equation reads a fed parameter directly or through explicit assignments."""
ic_reads(flat::EarthSciAST.FlattenedSystem, fed) = !isempty(fed) && any_ic_read(in(fed), flat)

"""The names an `ic` equation reads, directly or through explicit assignments."""
function ic_read_names(flat::EarthSciAST.FlattenedSystem)
    seen = Set{String}()
    any_ic_read(Returns(false), flat, seen)
    return seen
end

"""
    reads_from(flat, roots) -> Set{String}

The names the expressions `roots` read, directly or through the equations
that define them (observeds, and fields a derived document declares as
unknowns), transitively: [`any_ic_read`](@ref)'s walk from `roots`.
"""
function reads_from(flat::EarthSciAST.FlattenedSystem, roots::Vector{ASTExpr})
    defs = Dict{String, Vector{ASTExpr}}()
    for eq in flat.equations
        n = defined_name(eq.lhs)
        n === nothing || push!(get!(defs, n, ASTExpr[]), eq.rhs)
    end
    seen = Set{String}()
    stack = String[]
    for e in roots
        append!(stack, EarthSciAST.free_variables(e))
    end
    while !isempty(stack)
        n = pop!(stack)
        n in seen && continue
        push!(seen, n)
        for r in get(defs, n, ASTExpr[])
            append!(stack, EarthSciAST.free_variables(r))
        end
    end
    return seen
end

"""
    start_expressions(flat) -> Vector{ASTExpr}

Every expression the initial state is computed from: the right-hand sides of
the explicit initial conditions, then both sides of the equations of the
initialization system (esm-spec §11.4.3).
"""
function start_expressions(flat::EarthSciAST.FlattenedSystem)
    out = ASTExpr[e for (_, e) in flat.field_ics]
    for eq in flat.initialization_equations
        push!(out, eq.lhs, eq.rhs)
    end
    return out
end

function any_ic_read(predicate, flat::EarthSciAST.FlattenedSystem, seen = nothing)
    starts = start_expressions(flat)
    isempty(starts) && return false
    seen === nothing && (seen = Set{String}())
    # Derived documents can declare an assigned field as an unknown until
    # EarthSciAST builds the program. Follow its equation in either case.
    defs = Dict{String, Vector{ASTExpr}}()
    for eq in flat.equations
        n = defined_name(eq.lhs)
        n === nothing || push!(get!(defs, n, ASTExpr[]), eq.rhs)
    end
    stack = String[]
    for e in starts
        append!(stack, EarthSciAST.free_variables(e))
    end
    while !isempty(stack)
        n = pop!(stack)
        n in seen && continue
        push!(seen, n)
        predicate(n) && return true
        for r in get(defs, n, ASTExpr[])
            append!(stack, EarthSciAST.free_variables(r))
        end
    end
    return false
end

"""
    without_ic(flat, full; source = nothing) -> (input, u0)

`flat` without its `ic` equations, for a build whose program is used but whose
initial state is not (EarthSciAST's `rhs_program` cannot yet rebuild an `ic`
equation that reads a data-fed parameter), and the caller `u0` that build
needs: a state with no `default`, started only by an `ic` equation, would
otherwise have no starting value (`E_TREEWALK_MISSING_INITIAL_VALUE`). `full`
is the problem built from `flat` as written; its slots name the states. Each
such state is set to one by its name, which sets every element of an array.
The value is a placeholder that nothing reads: the caller takes the initial
state from `full` and evaluates the program only at states it passes. One
rather than zero only so that, were it ever evaluated there, a term dividing
by the state would not be infinite. For a derived document with projection
pushdown enabled, remove the equations from its unflattened source (a
[`SelectedSource`](@ref) stays one).
"""
function without_ic(flat::EarthSciAST.FlattenedSystem, full; source = nothing)
    slotted = Set{String}(first(split(String(k), '[')) for k in keys(full.var_map))
    u0 = Dict{String, Float64}(n => 1.0 for (n, v) in flat.state_variables if v.default === nothing && n in slotted)
    selected = source isa SelectedSource
    doc_source = selected ? source.doc : source
    input = if doc_source === nothing
        EarthSciAST.FlattenedSystem(flat; field_ics = empty(flat.field_ics))
    else
        doc = EarthSciAST.serialize_esm_file(doc_source)
        drop_ic!(doc["models"])
        doc
    end
    return (selected ? SelectedSource(input, source.select) : input), (isempty(u0) ? nothing : u0)
end

"""
    esm_problem_unset_initial(input, tspan, fill; u0 = nothing, kwargs...) -> EsmProblem

`EarthSciAST.esm_problem(input, tspan; u0, kwargs...)`, every unknown nothing
gives a starting value (no `default`, initial condition or `ic` equation:
EarthSciAST's `E_TREEWALK_MISSING_INITIAL_VALUE`) starting from `fill` (D229).
A model may leave such an unknown's value to each run, as an inline test's
`initial_conditions` does (esm-spec §6.6.2); the planner builds its documents
with `fill` 0, so they are sampled as an unknown that starts at zero is
(§5.5.1), and a runtime with NaN, so a run that is given no value for one
fails rather than starting from a made-up one. The caller's `u0` (a `Dict`
by name, or `nothing`) is kept: a name it sets is never filled.

EarthSciAST names up to five such unknowns in its refusal, so the build is
retried with each named one set by its name (which sets every element of an
array) until it succeeds. It counts a NaN starting value as none, so the
retries set 0 and the filled unknowns' slots of the built problem's `u0` are
then set to `fill`. The Rust planner's `numeric::esm_problem_unset_initial`.
"""
function esm_problem_unset_initial(input, tspan, fill::Real; u0 = nothing, kwargs...)
    u0 isa AbstractVector && return EarthSciAST.esm_problem(input, tspan; u0, kwargs...)
    filled = Set{String}()
    while true
        given = isempty(filled) ? u0 :
            merge(Dict{String, Float64}(n => 0.0 for n in filled), something(u0, Dict{String, Float64}()))
        prob = try
            EarthSciAST.esm_problem(input, tspan; u0 = given, kwargs...)
        catch e
            new = setdiff(unset_initial_names(e), filled)
            u0 === nothing || setdiff!(new, String.(keys(u0)))
            # A starting value under the reported name did not reach the
            # unknown: report EarthSciAST's refusal.
            isempty(new) && rethrow()
            union!(filled, new)
            continue
        end
        # (Iterating `var_map` names every element: skip it when nothing was
        # filled.)
        if !iszero(fill) && !isempty(filled)
            for (k, s) in prob.var_map
                first(split(String(k), '['; limit = 2)) in filled && (prob.u0[s] = fill)
            end
        end
        return prob
    end
    return
end

"""
The unknowns EarthSciAST's `E_TREEWALK_MISSING_INITIAL_VALUE` refusal `e`
names (up to five, quoted in parentheses), as base names; empty for any
other error.
"""
function unset_initial_names(e)
    (e isa EarthSciAST.TreeWalkError && e.code == "E_TREEWALK_MISSING_INITIAL_VALUE") || return String[]
    # The names' list is the first parenthesis that opens with a quote (the
    # message's "unknown(s)" comes before it).
    m = match(r"\(('[^)]*)\)", e.detail)
    m === nothing && return String[]
    return unique!(String[first(split(x.captures[1], '['; limit = 2)) for x in eachmatch(r"'([^']*)'", m.captures[1])])
end

"""Whether an optional planner rewrite can still run at a group's cells."""
function supports_cells(doc, time, sets)
    isdefined(EarthSciAST, :cell_program) || return false
    try
        prog = build_document(doc.flat, DofLayout(Dict{String, Vector{Int}}()), time).prog
        repeats_cell_set(EarthSciAST.tile_layout(prog), sets) && return false
        EarthSciAST.cell_program(prog, sets; chunk = 1)
        return true
    catch err
        err isa EarthSciAST.EarthSciASTError || rethrow()
        return false
    end
end

"""
Build `file` (a loaded EarthSciAST document or a flattened model) as
[`BuiltDocument`](@ref) describes and map its state layout to canonical
order; `fields` gives each band field's extents for a Jacobian document,
and `probes` each probe state's name and extents (`state => extents`, see
[`ObservedDocument`](@ref)). The program's `u` is the problem's flat layout,
so the problem's `var_map` names the slots of both.

A document with data-fed parameters (spec/plan.md §6.3) binds each one at
construction to its `default`, so its initial state is the planner's. Its
program is built from a problem whose data-fed parameters are live arrays
(EarthSciAST's `param_arrays`), which [`eval_slots`](@ref) fills with the
forcing ForwardDiff evaluates at. EarthSciAST's `rhs_program` cannot yet
rebuild an `ic` equation that reads a data-fed array parameter, so when one
does, the program is built without the `ic` equations, and the initial state
is taken from a second build that keeps them.
"""
function build_document(file, L::DofLayout, time; fields = Vector{Int}[], probes = Pair{String, Vector{Int}}[])
    flat = file isa EarthSciAST.FlattenedSystem ? file : EarthSciAST.flatten(file)
    fed = fed_parameters(flat)
    arrays = Dict{String, Array{Float64}}(n => default_array(flat, n) for n in fed)
    u0prob = ic_u0 = nothing
    # The problem whose program is kept is built as that program
    # (EarthSciAST's `program_build`), so `rhs_program` returns it rather than
    # lowering the document a second time.
    # An unknown the document gives no starting value starts at zero (D229).
    prob = if isempty(fed)
        esm_problem_unset_initial(flat, time, 0.0; compiler = :native, program_build = true)
    else
        src = flat
        if ic_reads(flat, Set(fed))
            u0prob = esm_problem_unset_initial(flat, time, 0.0; compiler = :native)
            src, ic_u0 = without_ic(flat, u0prob)
        end
        esm_problem_unset_initial(
            src, time, 0.0; compiler = :native, u0 = ic_u0, param_arrays = Dict{String, Any}(arrays), program_build = true
        )
    end
    prog = EarthSciAST.rhs_program(prob)
    EarthSciAST.n_states(prog) == length(prob.u0) ||
        error("EarthSciAST's program of a derived document has $(EarthSciAST.n_states(prog)) states, its problem $(length(prob.u0))")
    vm = Dict{String, Int}(String(k) => Int(v) for (k, v) in prob.var_map)
    slot(name) = haskey(vm, name) ? vm[name] :
        error("EarthSciAST's state layout of a derived document has no element $name")
    perm = Int[slot(n) for n in L.names]
    fslots = [Int[slot(element_name("JacobianEval.J_$k", c)) for c in cells(ext)] for (k, ext) in enumerate(fields)]
    pslots = [Int[slot(element_name(x, c)) for c in cells(ext)] for (x, ext) in probes]
    u0 = u0prob === nothing ? prob.u0 : u0prob.u0
    # `f!` is called with the program's parameter vector (see
    # [`BuiltDocument`](@ref)), which must hold the problem's parameters in
    # its order (a problem without parameters has `p === nothing`).
    pvec = EarthSciAST.parameter_vector(prog)
    pnames = prob.p === nothing ? String[] : collect(String.(keys(prob.p)))
    pvals = prob.p === nothing ? Float64[] : Float64[values(prob.p)...]
    (pnames == [s.name for s in EarthSciAST.parameters(prog)] && isequal(pvals, pvec)) ||
        error("EarthSciAST's program of a derived document orders its parameters other than its problem does")
    if u0prob !== nothing
        Dict{String, Int}(String(k) => Int(v) for (k, v) in u0prob.var_map) == vm ||
            error("EarthSciAST's two builds of a derived document lay out its states differently")
    end
    return BuiltDocument(
        prog, EarthSciAST.rhs_workspace(prog), EarthSciAST.default_forcing_set(prog), pvec,
        zeros(EarthSciAST.tile_layout(prog).n_aux), prob.f!, u0, length(prob.u0), perm, fslots, arrays, prob, pslots,
        Ref{Any}(nothing)
    )
end

"""The full slot vector of a canonical state `u` (other slots, band fields included, zero)."""
function _slots(B::BuiltDocument, u::AbstractVector{T}) where {T}
    U = zeros(T, B.nslots)
    U[B.perm] = u
    h = B.held[]
    if h !== nothing
        for (k, sl) in enumerate(B.probes)
            U[sl] .= h[k]
        end
    end
    return U
end

"""
    eval_slots(B, u, t, F = nothing)

The document's right-hand side at `(u, t)`, every slot (in EarthSciAST's
order): the program's `rhs!`, or for dual numbers the problem's `f!`. `F`
maps data-fed parameters to their column-major values (§5.5.1's sampled
forcing values); each of the program's forcing slots takes the buffer of
its name (spec/plan.md §8), and ForwardDiff's `f!` reads them from the
problem's live arrays, which are written first.
"""
function eval_slots(B::BuiltDocument, u::AbstractVector{T}, t, F = nothing) where {T}
    U = _slots(B, u)
    du = zeros(T, B.nslots)
    if T === Float64
        fs = F === nothing ? B.fs : EarthSciAST.forcing_set(B.prog, [F[s.name] for s in EarthSciAST.forcing_slots(B.prog)])
        EarthSciAST.rhs!(du, B.prog, B.ws, U, B.aux, B.pvec, t, fs)
    else
        if F !== nothing
            for (n, a) in B.arrays
                vec(a) .= F[n]
                EarthSciAST.notify_forcing_refresh!(B.prob, n)
            end
        end
        B.f!(du, U, B.pvec, t)
    end
    return du
end

"""The document's right-hand side at `(u, t)` in canonical order, with forcing `F` (see [`eval_slots`](@ref))."""
eval_rhs(B::BuiltDocument, u, t, F = nothing) = eval_slots(B, u, t, F)[B.perm]

# ---------------------------------------------------------------------------
# Observed values (issue #91)

"""The model [`observed_document`](@ref) declares its probe states in; a document that already has a component of this name is refused."""
const OBSERVED_COMPONENT = "ObservedEval"

"""
The probe state of the `k`-th observed (1-based) in the code-point order of
their flattened names: `ObservedEval.o_<k>`. The state's name is 1-based in
both planners (spec/operator-interface.md §8.5); like `probe_state`,
each binding takes the position in its own language's indexing, so Julia's
`observed_state(1)` and Rust's `observed_state(0)` are both `ObservedEval.o_1`.
"""
observed_state(k::Integer) = string(OBSERVED_COMPONENT, ".o_", k)

"""
    observed_document(doc; base_path = nothing) -> (doc′, pairs)

The document `doc` (a JSON object) with one new state per observed of its
flattened model, so that a program built from it reports the observeds'
values in its right-hand side: the `k`-th observed in the code-point order
of their flattened names gets the state [`observed_state`](@ref)`(k)`,
declared in the model `ObservedEval` with the observed's declared shape and
`default` `0.0`, whose right-hand side is the observed itself (`D(s) = o`,
or for an array the `faq` of `o` over its shape). Nothing else changes: each
observed keeps its definition, compiled as it is in `doc` (no definition is
substituted or expanded), so an observed that reads another still reads that
observed's value, and the document's own states keep their equations. Also
returns `observed => probe state` for each, in that order. An observed
declared with no `shape` is taken as a scalar. `doc` is loaded with its
relative references resolved against `base_path` ([`load_wire`](@ref)). The
same document as the Rust planner's `numeric::observed_document`.
"""
function observed_document(doc::AbstractDict; base_path = nothing)
    # The top level with String keys, whatever the caller's key type, so
    # the load and every read below see the document's own maps.
    out = Dict{String, Any}(String(k) => v for (k, v) in doc)
    flat = EarthSciAST.flatten(load_wire(out; base_path))
    # Every component kind (models, reaction systems, data sources, ...)
    # is a top-level map by name.
    for (key, m) in out
        m isa AbstractDict && any(c -> String(c) == OBSERVED_COMPONENT, keys(m)) &&
            error("the document already has a component $OBSERVED_COMPONENT (in $key), the name the observed probe states take")
    end
    names = sort!(String[String(n) for n in keys(flat.observed_variables)])
    variables = Dict{String, Any}()
    equations = Any[]
    pairs = Pair{String, String}[]
    for (k, n) in enumerate(names)
        x = observed_state(k)
        shape = something(flat.observed_variables[n].shape, String[])
        decl = Dict{String, Any}("type" => "unknown", "default" => 0.0)
        rhs = if isempty(shape)
            n
        else
            decl["shape"] = Any[String(s) for s in shape]
            idx = ["_o$i" for i in eachindex(shape)]
            Dict{String, Any}(
                "op" => "faq", "args" => Any[], "output_idx" => Any[idx...],
                "ranges" => Dict{String, Any}(i => Dict{String, Any}("from" => String(s)) for (i, s) in zip(idx, shape)),
                "expr" => Dict{String, Any}("op" => "index", "args" => Any[n, idx...]),
            )
        end
        variables["o_$k"] = decl
        push!(equations, Dict{String, Any}("lhs" => Dict{String, Any}("op" => "D", "args" => Any[x], "wrt" => "t"), "rhs" => rhs))
        push!(pairs, n => x)
    end
    models = Dict{String, Any}(String(k) => v for (k, v) in get(out, "models", Dict{String, Any}()))
    models[OBSERVED_COMPONENT] = Dict{String, Any}("variables" => variables, "equations" => equations)
    out["models"] = models
    return out, pairs
end

"""
    ObservedDocument(doc, L, time; base_path = nothing)

The document `doc` (a JSON object) built ([`build_document`](@ref)) from
[`observed_document`](@ref)`(doc)` for the DOF layout `L`, so that
[`observed_values`](@ref) reads every observed of its flattened model
without making the observed a state; `L` is empty for a document with no
states (an algebraic assembly). Its right-hand side over `L` is the
document's own. `names[k]` is the `k`-th observed's flattened name, in
code-point order. A document with file-relative references
(`operator_imports`, subsystem `ref`s) read from memory resolves them
against `base_path`, the directory of the file it was read from
([`load_wire`](@ref)). The Rust planner's `numeric::Program::with_observed`
(`with_observed_at` given a base path).
"""
struct ObservedDocument
    built::BuiltDocument
    names::Vector{String}
end

function ObservedDocument(doc::AbstractDict, L::DofLayout, time; base_path = nothing)
    probe, pairs = observed_document(doc; base_path)
    flat = EarthSciAST.flatten(load_wire(probe; base_path))
    ext(x) = Int[Int(flat.index_sets[X].size) for X in something(flat.state_variables[x].shape, String[])]
    B = build_document(flat, L, time; probes = Pair{String, Vector{Int}}[x => ext(x) for (_, x) in pairs])
    return ObservedDocument(B, first.(pairs))
end

"""The observeds [`observed_values`](@ref) reports, by flattened name in code-point order."""
observed_names(O::ObservedDocument) = O.names

"""
    observed_values(O, u, p, t, F = nothing) -> Dict{String, Vector{Float64}}

Every observed of `O` at `(u, p, t)` with the forcing `F` (as
[`eval_slots`](@ref) takes it), where `u` is the state in canonical order
(empty for a document with no states) and `p` the program's parameters in its
order (`O.built.pvec` for the defaults): each observed's value over its
declared shape, column-major (first index fastest), one element for a scalar.
The observeds are evaluated by the compiled program. The Rust planner's
`numeric::Program::observed`.
"""
function observed_values(O::ObservedDocument, u::AbstractVector{Float64}, p::AbstractVector{Float64}, t, F = nothing)
    B = O.built
    length(u) == length(B.perm) || error("the state has $(length(u)) values for $(length(B.perm)) DOFs")
    length(p) == length(B.pvec) || error("$(length(p)) parameter values for the program's $(length(B.pvec)) parameters")
    du = zeros(B.nslots)
    fs = F === nothing ? B.fs : EarthSciAST.forcing_set(B.prog, [F[s.name] for s in EarthSciAST.forcing_slots(B.prog)])
    EarthSciAST.rhs!(du, B.prog, B.ws, _slots(B, u), B.aux, collect(p), t, fs)
    return Dict{String, Vector{Float64}}(n => du[s] for (n, s) in zip(O.names, B.probes))
end

struct BandModelTag end

"""
    BandPattern

An operator's band pattern (§8.2): the distinct `(row, column)` DOF pairs of
its band points, held row by row (compressed sparse rows). Row `r`'s columns
are `cols[rowptr[r]:(rowptr[r + 1] - 1)]`, ascending; `pos[i]` is the entry
of band point `i` (in the order of the points it was built from), so the band
Jacobian is assembled straight into a vector aligned with `cols`.
"""
struct BandPattern
    n::Int
    rowptr::Vector{Int}
    cols::Vector{Int}
    pos::Vector{Int}
end

"""
    BandPattern(points, n)

The pattern of the band points `points` (`(k, f, r, c)`, [`band_points`](@ref))
over `n` DOFs.
"""
function BandPattern(points::AbstractVector{NTuple{4, Int}}, n::Int)
    pairs = sort!(unique!([(r, c) for (_, _, r, c) in points]))
    rowptr = zeros(Int, n + 1)
    rowptr[1] = 1
    for (r, _) in pairs
        rowptr[r + 1] += 1
    end
    cumsum!(rowptr, rowptr)
    cols = Int[c for (_, c) in pairs]
    index = Dict{Tuple{Int, Int}, Int}(p => i for (i, p) in enumerate(pairs))
    pos = Int[index[(r, c)] for (_, _, r, c) in points]
    return BandPattern(n, rowptr, cols, pos)
end

nentries(P::BandPattern) = length(P.cols)
entry_range(P::BandPattern, r::Int) = P.rowptr[r]:(P.rowptr[r + 1] - 1)

"""
    colour_columns(P::BandPattern) -> Vector{Int}

§8.2's colouring of the pattern's columns, 0-based colours: the columns in
canonical order, each taking the lowest colour that no column before it
sharing a pattern row with it has taken (Curtis, Powell and Reid; the Rust
planner's `colour_columns`). A column in no pattern entry takes colour 0.
"""
function colour_columns(P::BandPattern)
    rows_of = [Int[] for _ in 1:P.n]
    for r in 1:P.n, i in entry_range(P, r)
        push!(rows_of[P.cols[i]], r)
    end
    # The colours each row's columns have taken so far.
    taken = [BitSet() for _ in 1:P.n]
    colour = zeros(Int, P.n)
    forbidden = BitSet()
    for c in 1:P.n
        empty!(forbidden)
        for r in rows_of[c]
            union!(forbidden, taken[r])
        end
        k = 0
        while k in forbidden
            k += 1
        end
        colour[c] = k
        for r in rows_of[c]
            push!(taken[r], k)
        end
    end
    return colour
end

"""
    forwarddiff_colours(B, u, t, P, colour, rows; chunk = 8, F = nothing) -> (JI, off)

§8.2's ForwardDiff Jacobian of the document's right-hand side at `(u, t)`, on
the pattern `P` with its column colouring `colour` ([`colour_columns`](@ref)):
each colour's columns are seeded together, in direction `colour + 1`, `chunk`
colours to a dual evaluation. `JI[i]` is the partial of row `r` in the
direction of the colour of entry `i`'s column `c`, which is
``∂f_r/∂u_c`` when no other column of that colour enters row `r`. `JI`
covers every row of `P`. `off` is `nothing`, or the first `(r, k, v)`, `r` in
`rows`, with a nonzero partial `v` in the direction of a colour `k` (0-based)
that no pattern column of row `r` has: a dependence the bands omit. A column
of colour -1 is not seeded: the partials are those with it held.
"""
function forwarddiff_colours(
        B::BuiltDocument, u::Vector{Float64}, t, P::BandPattern, colour::Vector{Int}, rows;
        chunk::Int = 8, F = nothing
    )
    # The chunk width is a type parameter past this function barrier.
    return _forwarddiff_colours(Val(chunk), B, u, t, P, colour, rows, F)
end

function _forwarddiff_colours(
        ::Val{K}, B::BuiltDocument, u::Vector{Float64}, t, P::BandPattern, colour::Vector{Int}, rows, F
    ) where {K}
    n = length(u)
    ncolours = isempty(colour) ? 0 : maximum(colour) + 1
    D = ForwardDiff.Dual{BandModelTag, Float64, K}
    zero_partials = ForwardDiff.Partials(ntuple(_ -> 0.0, Val(K)))
    x = D[D(u[j], zero_partials) for j in 1:n]
    members = [Int[] for _ in 1:ncolours]
    for c in 1:n
        # A column of colour -1 is held at its value, never seeded.
        colour[c] >= 0 && push!(members[colour[c] + 1], c)
    end
    checked = falses(n)
    for r in rows
        checked[r] = true
    end
    JI = zeros(nentries(P))
    has = falses(K)
    off = nothing
    for k0 in 0:K:(ncolours - 1)
        kend = min(k0 + K, ncolours) - 1
        # Seed this chunk's columns only; the previous chunk's are unseeded.
        for k in k0:kend, c in members[k + 1]
            x[c] = D(u[c], ForwardDiff.Partials(ntuple(i -> i == k - k0 + 1 ? 1.0 : 0.0, Val(K))))
        end
        du = eval_rhs(B, x, t, F)
        for k in k0:kend, c in members[k + 1]
            x[c] = D(u[c], zero_partials)
        end
        for r in 1:n
            rng = entry_range(P, r)
            (isempty(rng) && !checked[r]) && continue
            p = ForwardDiff.partials(du[r])
            fill!(has, false)
            for i in rng
                k = colour[P.cols[i]]
                k0 <= k <= kend || continue
                JI[i] = p[k - k0 + 1]
                has[k - k0 + 1] = true
            end
            if checked[r] && off === nothing
                for j in 1:(kend - k0 + 1)
                    v = p[j]
                    (v != 0 && !has[j]) && (off = (r, k0 + j - 1, v); break)
                end
            end
        end
        off === nothing || break
    end
    return JI, off
end

# ---------------------------------------------------------------------------
# Band Jacobians (esm-jacobian-spec §4, spec/operator-interface.md §8.3)

"""
A serialized column index or guard as an expression to evaluate with
[`eval_index`](@ref): a name `String` or a number as itself, anything else
parsed by EarthSciAST once.
"""
index_expr(c) = c isa AbstractString || c isa Real ? c : EarthSciAST.expression_from_json(c)

"""
`e` with every literal `index(const, …)` gather (a connectivity table)
replaced by its value at `bind`, as EarthSciASTDiff's `_fold_const_gathers`
does before evaluating a column index or a guard (esm-jacobian-spec §4).
"""
function fold_const_gathers(e, bind, ops = nothing)
    if e isa EarthSciAST.VarExpr
        value = get(bind, e.name, nothing)
        return value isa EarthSciAST.OpExpr ? value : e
    end
    e isa EarthSciAST.OpExpr || return e
    if e.op == "index"
        base = fold_const_gathers(e.args[1], bind, ops)
        if base isa EarthSciAST.OpExpr && base.op == "const"
            value = base.value
            for x in e.args[2:end]
                value = value[eval_index(x, bind, ops)]
            end
            return value isa Integer ? EarthSciAST.IntExpr(Int64(value)) : EarthSciAST.NumExpr(Float64(value))
        end
    end
    if e.op == APPLY_OPERATOR
        ops === nothing && error("column index holds a reference to $(e.name), and the band has no operator registry")
        haskey(ops, e.name) || error("column index references $(e.name), which the band's operator registry does not hold")
        def = ops[e.name]
        frame = Dict{String, Union{Float64, EarthSciAST.OpExpr}}()
        for p in get(def, "params", String[])
            e.bindings !== nothing && haskey(e.bindings, p) || error("the reference to $(e.name) in a column index does not bind its parameter $p")
            frame[p] = eval_band_argument(e.bindings[p], bind, ops)
        end
        value = eval_band_argument(index_expr(def["body"]), frame, ops)
        return value isa Real ? EarthSciAST.NumExpr(value) : value
    end
    return EarthSciAST.map_children(x -> fold_const_gathers(x, bind, ops), e)
end

# Call frames keep a literal array whole until a callee gathers it, including
# forwarding the same array as an argument of a nested call.
function eval_band_argument(e, bind, ops)
    e isa AbstractString && return haskey(bind, e) ? bind[e] : error("column index names $e, which the band does not bind")
    e isa Real && return Float64(e)
    expr = fold_const_gathers(e, bind, ops)
    expr isa EarthSciAST.OpExpr && expr.op == "const" && expr.value isa AbstractArray && return expr
    scalars = bind isa Dict{String, Float64} ? bind : Dict{String, Float64}(k => v for (k, v) in bind if v isa Real)
    return EarthSciAST.evaluate_expr(expr, scalars)
end

"""The scalar value of a band's column index or guard, resolving calls against `ops`."""
function eval_value(e, bind, ops = nothing)
    value = eval_band_argument(e, bind, ops)
    value isa Float64 || error("a band column index or guard must be scalar")
    return value
end

"""The integer value of a band column index with index bindings `bind` and registry `ops`."""
eval_index(e, bind, ops = nothing) = Int(round(eval_value(e, bind, ops)))

has_band_reference(x) = x isa AbstractDict ? (get(x, "op", nothing) == APPLY_OPERATOR || any(has_band_reference, values(x))) :
    x isa AbstractVector ? any(has_band_reference, x) : false
band_has_references(b) = has_band_reference(b["col_idx"]) || has_band_reference(get(b, "where", nothing))

"""
    band_operators(bands, path) -> Union{Nothing, AbstractDict}

The operator registry the column indices and guards of `bands` (as a plan
writes them) resolve against: the flattened registry of the document at
`path`, the one the bands were derived from. `nothing`, without reading
`path`, when no band holds an operator reference there.
"""
function band_operators(bands, path::AbstractString)
    any(band_has_references, bands) || return nothing
    return EarthSciAST.flatten(EarthSciAST.load_path(path)).template_registry
end

"""
    BandBinding(b)

The index names band `b` binds and their values at the current point. A name
bound twice takes its last binding, with contracted indices following row
indices. `from` gives each name's dimension and range.
"""
mutable struct BandBinding
    names::Vector{String}
    from::Vector{NTuple{3, Int}}
    varying_dimensions::Int
    vals::Vector{Int}
    env::Dict{String, Float64}
    env_current::Bool
end
function BandBinding(b::BandEntry)
    names = String[]
    from = NTuple{3, Int}[]
    function bind!(n, at, lo, hi)
        i = findfirst(==(n), names)
        if i === nothing
            push!(names, n)
            push!(from, (at, lo, hi))
        else
            from[i] = (at, lo, hi)
        end
        return nothing
    end
    for (d, r) in enumerate(b.row_idx)
        r isa String && bind!(r, d, b.rows[d]...)
    end
    for (j, (n, lo, hi)) in enumerate(b.contracted)
        bind!(n, length(b.row_idx) + j, lo, hi)
    end
    varying = count(((lo, hi),) -> lo < hi, b.rows) + count(((_, lo, hi),) -> lo < hi, b.contracted)
    return BandBinding(names, from, varying, zeros(Int, length(names)), Dict(n => 0.0 for n in names), false)
end

function set_band_point!(bb::BandBinding, cell, cc)
    n = length(cell)
    for (i, (at, _, _)) in enumerate(bb.from)
        bb.vals[i] = at <= n ? cell[at] : cc[at - n]
    end
    bb.env_current = false
    return nothing
end

"""The evaluator's bindings, filled at most once per point on demand."""
function band_env(bb::BandBinding)
    if !bb.env_current
        for (name, val) in zip(bb.names, bb.vals)
            bb.env[name] = val
        end
        bb.env_current = true
    end
    return bb.env
end

# Limit the combined cache across a band's column indices and guard. Larger
# projections and expressions with no reuse use the usual evaluator directly.
const BAND_CACHE_SLOTS = 1 << 16

"""
    BandIndexValues(raw, bb, remaining)

A column index or guard, optionally cached by the index names it reads.
`reads` holds each cached name's position in `bb`, range start and stride.
"""
struct BandIndexValues
    expr::Any
    reads::Vector{NTuple{3, Int}}
    values::Vector{Float64}
    known::BitVector
end
function BandIndexValues(raw, bb::BandBinding, remaining::Int)
    expr = index_expr(raw)
    dims = band_cache_dimensions(raw, expr, bb, remaining)
    dims === nothing && return BandIndexValues(expr, NTuple{3, Int}[], Float64[], falses(0))
    reads, len = dims
    return BandIndexValues(expr, reads, Vector{Float64}(undef, len), falses(len))
end

function band_cache_dimensions(raw, expr, bb::BandBinding, remaining::Int)
    # A reference's body is read through the registry, so a reference is
    # taken to read every name.
    free = has_band_reference(raw) ? nothing :
        expr isa AbstractString ? Set{String}([expr]) :
        expr isa Real ? Set{String}() : EarthSciAST.free_variables(expr)
    reads = NTuple{3, Int}[]
    len = 1
    for (i, (n, (_, lo, hi))) in enumerate(zip(bb.names, bb.from))
        lo < hi || continue
        free === nothing || n in free || continue
        width = widen(hi) - widen(lo) + 1
        width <= remaining ÷ len || return nothing
        push!(reads, (i, lo, len))
        len *= Int(width)
    end
    # Reading every varying dimension gives a different key at each point.
    len <= remaining && length(reads) < bb.varying_dimensions || return nothing
    return reads, len
end

"""The value of `v` at the current point of `bb`, resolving calls against `ops`."""
function band_value(v::BandIndexValues, bb::BandBinding, ops)
    isempty(v.values) && return eval_value(v.expr, band_env(bb), ops)
    slot = 1
    for (i, lo, stride) in v.reads
        slot += (bb.vals[i] - lo) * stride
    end
    v.known[slot] && return v.values[slot]
    x = eval_value(v.expr, band_env(bb), ops)
    v.values[slot] = x
    v.known[slot] = true
    return x
end

"""Walk a band's guarded points until `visit(row, contracted, col)` returns false."""
function walk_band_points(visit, b::BandEntry, operators)
    rowcells = box_cells(b.rows)
    ccells = box_cells([(lo, hi) for (_, lo, hi) in b.contracted])
    bb = BandBinding(b)
    guard = b.guard === nothing ? nothing : BandIndexValues(b.guard, bb, BAND_CACHE_SLOTS)
    remaining = BAND_CACHE_SLOTS - (guard === nothing ? 0 : length(guard.values))
    cidx = BandIndexValues[]
    for x in b.col_idx
        v = BandIndexValues(x, bb, remaining)
        remaining -= length(v.values)
        push!(cidx, v)
    end
    for cell in rowcells, cc in ccells
        set_band_point!(bb, cell, cc)
        guard === nothing || band_value(guard, bb, operators) != 0 || continue
        visit(cell, cc, Int[Int(round(band_value(x, bb, operators))) for x in cidx]) || return false
    end
    return true
end

"""
    band_points(L, bands; operators = nothing) -> Vector{NTuple{4, Int}}

Every point of every band (esm-jacobian-spec §4) as `(k, f, r, c)` for band
`k`, its field cell `f` (column-major over the row and contracted cell),
row DOF `r` and column DOF `c`. Excluded points and ghost reads are omitted.
`operators` is the registry used by references in a column index or guard.
"""
function band_points(L::DofLayout, bands::AbstractVector{BandEntry}; operators = nothing)
    pts = NTuple{4, Int}[]
    for (k, b) in enumerate(bands)
        fext = vcat(L.extents[b.row], Int[hi for (_, _, hi) in b.contracted])
        walk_band_points(b, operators) do cell, cc, col
            r = dof(L, b.row, cell)
            c = dof(L, b.col, col)
            (r === nothing || c === nothing) || push!(pts, (k, linear_index(fext, vcat(cell, cc)), r, c))
            return true
        end
    end
    return pts
end

"""The band Jacobian at `(u, t)` as `(r, c) => value`, every band's contribution added before anything else (esm-jacobian-spec §4 additivity)."""
function band_jacobian(B::BuiltDocument, pts, u, t, F = nothing)
    du = eval_slots(B, u, t, F)
    J = Dict{Tuple{Int, Int}, Float64}()
    for (k, f, r, c) in pts
        J[(r, c)] = get(J, (r, c), 0.0) + du[B.fields[k][f]]
    end
    return J
end

"""
    band_values(B, P, pts, u, t, F = nothing) -> Vector{Float64}

[`band_jacobian`](@ref) on the pattern `P` built from the points `pts`: the
band Jacobian's value at each entry of `P`, every band's contribution added.
"""
function band_values(B::BuiltDocument, P::BandPattern, pts, u, t, F = nothing)
    du = eval_slots(B, u, t, F)
    J = zeros(nentries(P))
    for (i, (k, f, _, _)) in enumerate(pts)
        J[P.pos[i]] += du[B.fields[k][f]]
    end
    return J
end

"""The Gershgorin bound (§5.4): `max_r Σ_c |J_rc|` over the rows `rows`."""
function gershgorin(J::AbstractDict, rows)
    sums = Dict{Int, Float64}(r => 0.0 for r in rows)
    for ((r, _), v) in J
        haskey(sums, r) && (sums[r] += abs(v))
    end
    return maximum(values(sums); init = 0.0)
end
