# Schedule nodes and their construction from a run config (spec/run-config.md §4).

"""A schedule node (spec/run-config.md §4)."""
abstract type Node end

"""How a leaf binds parameters to step sizes (spec/run-config.md §4.4): parameter index => :leaf, :node or :macro."""
const Bindings = Vector{Pair{Int, Symbol}}

"""Inverse DOF lookup for a leaf whose DOFs cover a small part of the model."""
struct LeafDofMap <: AbstractVector{Int}
    dofs::Vector{Int}
    n::Int
end
Base.size(l::LeafDofMap) = (l.n,)
Base.IndexStyle(::Type{LeafDofMap}) = IndexLinear()
function Base.getindex(l::LeafDofMap, d::Int)
    @boundscheck checkbounds(l, d)
    i = searchsortedfirst(l.dofs, d)
    return i <= length(l.dofs) && l.dofs[i] == d ? i : 0
end

"""
    LeafState

The state a leaf advances when it is not the whole model state
(spec/operator-interface.md §1, §8.2): `dofs`, the union of its operators'
`writes` in ascending (for a plan, canonical) order (the leaf's DOF `i` is
the model's DOF `dofs[i]`); and `loc`, the inverse map (0 for a DOF outside
the leaf). Every state the leaf does not advance is a constant of the leaf
over its interval: the interpreter binds the leaf's operators to the model
state at the start of each invocation ([`with_background`](@ref)), which they
hold as their background.
"""
struct LeafState
    dofs::Vector{Int}
    loc::Union{Vector{Int}, LeafDofMap}
end

"""
    leaf_state(ops, N, id) -> LeafState

The state of leaf `id`: the union of its operators' `writes` in ascending
DOF order, in a model state of `N` DOFs. A leaf whose operators write nothing
is a [`ConfigError`](@ref).
"""
function leaf_state(ops, N, id)
    dofs = sort!(unique!(reduce(vcat, (writes(o, N) for o in ops); init = Int[])))
    isempty(dofs) && throw(ConfigError("leaf $id: its operators write nothing"))
    length(dofs) < N ÷ 2 && return LeafState(dofs, LeafDofMap(dofs, N))
    loc = zeros(Int, N)
    loc[dofs] = 1:length(dofs)
    return LeafState(dofs, loc)
end

"""
    place!(v, dofs, x) -> v

`v` with the leaf's `x` at the model DOFs `dofs` (`v[dofs[i]] = x[i]`), the
one way a leaf's vector is placed into a model-state vector. Not inlined, so
that a caller that does not know the vectors' types makes one dynamic call
and not one for each DOF.
"""
@noinline function place!(v, dofs, x)
    @inbounds for (i, d) in enumerate(dofs)
        v[d] = x[i]
    end
    return v
end

"""
    LeafNode

A `leaf` (spec/run-config.md §4.2): the sum of its operators advanced by one
method, adaptively (`dt === nothing`) or with fixed substeps (`dt` a number,
`:step` or `:accumulated`).
"""
struct LeafNode{O <: OperatorSum, M <: AbstractMethod} <: Node
    id::String
    opnames::Vector{String}
    ops::O
    tab::Tableau
    method::M
    dt::Union{Nothing, Float64, Symbol}
    tol::Union{Nothing, Tolerances}
    dt0::Union{Nothing, Float64}
    dtmin::Float64
    dtmax::Union{Nothing, Float64}
    controller::ControllerKind
    maxiters::Int
    nonnegative::Vector{Int}
    on_violation::Symbol
    bindings::Bindings
    linsolve::LinsolveSpec       # the W solver of Rosenbrock and implicit leaves (unused by explicit ones)
    check_stages::Bool           # domain.check_stages (Rosenbrock only)
    ψ::Union{Nothing, Integrand} # the integrand of a functional over time, on the leaf that integrates it
    imex::Any                    # IMEX Euler: (explicit part or nothing, implicit part) as OperatorSums; else nothing
    state::Union{Nothing, LeafState} # the part of the model state the leaf advances, when it is not the whole state; else nothing
    scope::Any                   # dt_scope cell or shard: the leaf's `ScopeState` (spec/partitioning.md §2); global: nothing
    dae::Any                         # an index-1 DAE's DAEInfo (algebraic_runtime.jl), else nothing
end
LeafNode(args::Vararg{Any, 19}) = LeafNode(args..., nothing, nothing, nothing)
LeafNode(args::Vararg{Any, 20}) = LeafNode(args..., nothing, nothing)
LeafNode(args::Vararg{Any, 21}) = LeafNode(args..., nothing)
is_adaptive(l::LeafNode) = l.dt === nothing

"""The [`RosenbrockContext`](@ref) of a Rosenbrock leaf."""
rosenbrock_context(l::LeafNode) = RosenbrockContext(
    l.ops, l.linsolve, structure(l.ops), depends_on_t(l.ops),
    l.check_stages ? l.nonnegative : Int[], l.dae === nothing ? nothing : l.dae.mass
)

"""The contexts with the leaf's operators in the mode of its switching state `sw` (spec/methods.md §16.3); `sw === nothing` is the leaf's own."""
rosenbrock_context(l::LeafNode, ::Nothing) = rosenbrock_context(l)
rosenbrock_context(l::LeafNode, sw) = RosenbrockContext(
    Switched(l.ops, sw), l.linsolve, structure(l.ops), depends_on_t(l.ops),
    l.check_stages ? l.nonnegative : Int[], nothing
)
implicit_context(l::LeafNode, ::Nothing) = implicit_context(l)
implicit_context(l::LeafNode, sw) = l.imex === nothing ?
    ImplicitContext(Switched(l.ops, sw), nothing, Switched(l.ops, sw), l.linsolve, structure(l.ops), something(l.tol), nothing) :
    ImplicitContext(
        Switched(l.ops, sw), l.imex[1] === nothing ? nothing : Switched(l.imex[1], sw), Switched(l.imex[2], sw),
        l.linsolve, structure(l.ops), something(l.tol)
    )

"""The [`ImplicitContext`](@ref) of an SDIRK, θ-method or IMEX Euler leaf."""
implicit_context(l::LeafNode) = l.imex === nothing ?
    ImplicitContext(l.ops, nothing, l.ops, l.linsolve, structure(l.ops), something(l.tol), l.dae === nothing ? nothing : l.dae.mass) :
    ImplicitContext(l.ops, l.imex[1], l.imex[2], l.linsolve, structure(l.ops), something(l.tol))

"""The state elements a sequence snapshots and the parameter slots that read them."""
struct SequenceIncrements
    capture::Vector{Vector{Int}}
    read::Vector{Vector{NTuple{3, Int}}}
end

"""`sequence`: the children in order over the whole interval (Lie–Trotter)."""
struct SequenceNode <: Node
    id::String
    children::Vector{Node}
    increments::Union{Nothing, SequenceIncrements}
end

"""`strang`: `c₁(Δ/2) … cₙ₋₁(Δ/2) cₙ(Δ) cₙ₋₁(Δ/2) … c₁(Δ/2)`."""
struct StrangNode <: Node
    id::String
    children::Vector{Node}
end

"""`subcycle` with a fixed count: the child `n` times with `Δ/n`."""
struct SubcycleNode <: Node
    id::String
    child::Node
    n::Int
    keep_chords::Bool
end

"""
`subcycle` under `limits` (spec/run-config.md §4.8, §5, D132): the child over
substeps each the smallest of its limits at the substep's start, floored at
`step.resolution` (set when the run is built), up to the end of the interval.
"""
mutable struct AdaptiveSubcycleNode <: Node
    id::String
    child::Node
    limits::Any                      # a LimitSpec (interpreter.jl)
    resolution::Any                  # its own resolution (D142): seconds, :none, or nothing for step.resolution
    keep_chords::Bool
    after::Int                       # D182: leading solves of its sequence run before the limits; 0 for none
end

"""
`every` (spec/run-config.md §4.9, D48, D50): the child fires on the
invocation `[t, t+Δ]` that contains some `phase + k·period` (`k ≥ 0`), over
the time since the end of its previous firing (or the run's start), ending at
`t+Δ`; otherwise it is the identity. `hold: "tendency"` is not implemented.
"""
struct EveryNode <: Node
    id::String
    child::Node
    period::Float64
    phase::Float64
end

"""`map`: applies a map operator (spec/run-config.md §4.10, operator-interface.md §7)."""
struct MapNode{O <: AbstractMapOperator} <: Node
    id::String
    name::String
    op::O
    bindings::Bindings
end

children(::LeafNode) = Node[]
children(::MapNode) = Node[]
children(n::AdaptiveSubcycleNode) = Node[n.child]
children(n::EveryNode) = Node[n.child]
nodekind(::EveryNode) = "every"
children(n::Union{SequenceNode, StrangNode}) = n.children
children(n::SubcycleNode) = Node[n.child]

"""All nodes of a tree, depth first, parents before children."""
function allnodes(n::Node, acc = Node[])
    push!(acc, n)
    for c in children(n)
        allnodes(c, acc)
    end
    return acc
end

nodekind(::LeafNode) = "leaf"
nodekind(::MapNode) = "map"
nodekind(::SequenceNode) = "sequence"
nodekind(::StrangNode) = "strang"
nodekind(::SubcycleNode) = "subcycle"
nodekind(::AdaptiveSubcycleNode) = "subcycle"

# ---------------------------------------------------------------------------
# Durations (spec/run-config.md §2.2)

const _UNITS = Dict("s" => 1.0, "min" => 60.0, "h" => 3600.0, "day" => 86400.0)

"""
Seconds of a duration: a number, `"<number> <unit>"`, or a parameter name. A
duration is positive and finite (spec/run-config.md §2.2); anything else is a
[`ConfigError`](@ref) naming `what`, the key it was given for.
"""
function parse_duration(x, prob, what = "duration")
    v = if x isa Real && !(x isa Bool)
        Float64(x)
    elseif x isa AbstractString
        m = match(r"^([0-9.]+(?:[eE][-+]?[0-9]+)?) ?(s|min|h|day)$", x)
        if m !== nothing
            n = tryparse(Float64, m.captures[1])
            n === nothing && throw(ConfigError("$what: '$x' is not a duration"))
            n * _UNITS[m.captures[2]]
        else
            i = findfirst(==(x), prob.pnames)
            i === nothing && throw(ConfigError("$what: duration '$x' is neither '<number> <unit>' nor a parameter"))
            Float64(prob.p[i])
        end
    else
        throw(ConfigError("$what: not a duration: $(repr(x))"))
    end
    (v > 0 && isfinite(v)) ||
        throw(ConfigError("$what = $(repr(x)) is $v s; a duration must be positive and finite (spec/run-config.md §2.2)"))
    return v
end

# ---------------------------------------------------------------------------
# Building nodes

# `freeze` (D189) is the plan's: its held inputs reach the runtime as the
# operators' `held`, and a grouped subcycle's controller reads the list
# (D210).
const _LEAF_KEYS = Set(
    [
        "leaf", "coupled", "initialize", "id", "alg", "theta", "implicit_solve", "dt", "control", "jacobian", "linsolve",
        "imex", "domain", "frozen", "freeze", "partition", "bind_dt", "uses_increment",
    ]
)
const _COMBINATORS = ("leaf", "coupled", "sequence", "strang", "subcycle", "every", "split_explicit", "map", "solve")

function _bindings(spec, prob)
    b = Bindings()
    haskey(spec, "bind_dt") || return b
    for (name, kind) in spec["bind_dt"]
        i = findfirst(==(name), prob.pnames)
        i === nothing && throw(ConfigError("bind_dt names '$name', which is not a parameter of $(prob.name)"))
        kind in ("leaf", "node", "macro") || throw(ConfigError("bind_dt kind '$kind' (leaf, node or macro)"))
        push!(b, i => Symbol(kind))
    end
    return b
end

"""DOF indices named by a variable list (or `"all"`)."""
function _dofs(prob, names)
    names == "all" && return collect(1:prob.N)
    return sort!(unique!(reduce(vcat, (variable_dofs(prob, n) for n in names); init = Int[])))
end

increment_element(name, i) = "$name[$i]"

recovery_scales(actions, name) = any(a -> a isa AbstractDict && get(a, "scale_param", nothing) == name, actions)

"""The contiguous runtime slots of an increment-bound array."""
function increment_range(names, name, n)
    n > 0 || return nothing
    start = findfirst(==(increment_element(name, 1)), names)
    start === nothing && return nothing
    stop = start + n - 1
    get(names, stop, nothing) == increment_element(name, n) || return nothing
    get(names, stop + 1, nothing) == increment_element(name, n + 1) && return nothing
    return start:stop
end

function sequence_increments(specs, children, prob)
    any(s -> haskey(s, "uses_increment"), specs) || return nothing
    capture = [Int[] for _ in children]
    capture_index = [Dict{Int, Int}() for _ in children]
    pindex = Dict(name => i for (i, name) in enumerate(prob.pnames))
    read = [NTuple{3, Int}[] for _ in children]
    for (i, (spec, child)) in enumerate(zip(specs, children))
        haskey(spec, "uses_increment") || continue
        bindings = spec["uses_increment"]
        invalid(detail) = ConfigError("node $(child.id): uses_increment $detail")
        (bindings isa AbstractVector && !isempty(bindings)) || throw(invalid("needs at least one binding"))
        bound = child isa Union{LeafNode, MapNode} ? first.(child.bindings) : Int[]
        method = if child isa SolveNode
            child.method
        elseif child isa LeafNode && child.dae !== nothing
            child.dae.init
        end
        used = Set{String}()
        for b in bindings
            source = findfirst(c -> c.id == b["from"], view(children, 1:(i - 1)))
            source === nothing && throw(invalid("source $(b["from"]) must be an earlier child of the sequence"))
            states = b["states"]
            (states isa AbstractDict && !isempty(states)) || throw(invalid("needs at least one state"))
            for (param, state) in states
                method !== nothing && recovery_scales(method.recover, param) &&
                    throw(invalid("cannot bind $param, which recover scales"))
                dofs = variable_dofs(prob, state)
                scalar = get(pindex, param, nothing)
                params = scalar === nothing ?
                    [get(pindex, increment_element(param, j), nothing) for j in eachindex(dofs)] : [scalar]
                too_many = scalar === nothing && haskey(pindex, increment_element(param, length(dofs) + 1))
                (length(params) == length(dofs) && !too_many && all(j -> j !== nothing && !(j in bound), params) && !(param in used)) ||
                    throw(invalid("$param must be an unbound parameter with the shape of $state"))
                push!(used, param)
                for (dof, j) in zip(dofs, params)
                    slot = get!(capture_index[source], dof) do
                        push!(capture[source], dof)
                        length(capture[source])
                    end
                    push!(read[i], (j, source, slot))
                end
            end
        end
    end
    return SequenceIncrements(capture, read)
end

has_increments(nodes) = any(n -> n isa SequenceNode && n.increments !== nothing, nodes)

const StaticBlockPatterns = Dict{Tuple{Int, Vector{Int}, Vector{Tuple{Int, Int}}}, StaticBlockPattern}

struct ForwardWorkspacePools
    shu_osher::Dict{Int, ForwardWorkspacePool{ShuOsherWorkspace}}
    rosenbrock::ForwardWorkspacePool{BlockRosenbrockWorkspace}
    static_patterns::StaticBlockPatterns
end

ForwardWorkspacePools() = ForwardWorkspacePools(
    Dict{Int, ForwardWorkspacePool{ShuOsherWorkspace}}(), ForwardWorkspacePool{BlockRosenbrockWorkspace}(), StaticBlockPatterns()
)

"""
    build_node(spec, prob, path) -> Node

Build a schedule node from its run-config object; `path` is its position path
from the root. Node ids the run config gives are kept; the others are named by
the path (spec/plan.md §3): `root`, then `<path>.<i>` for the 0-based `i`th
child of a `sequence` or `strang` and `<path>.subcycle` for a `subcycle`'s
child. The path is built from positions alone, whatever ids the ancestors
have: the unnamed first child of a node `transport` at `root.0` is `root.0.0`.
"""
function build_node(spec::AbstractDict, prob::ToyProblem, path::String, workspace_pools = ForwardWorkspacePools(); in_sequence = false)
    kinds = [k for k in _COMBINATORS if haskey(spec, k)]
    length(kinds) == 1 || throw(ConfigError("schedule node at $path has $(length(kinds)) combinator keys"))
    kind = only(kinds)
    id = haskey(spec, "id") ? String(spec["id"]) : path
    haskey(spec, "uses_increment") && !(in_sequence && kind in ("leaf", "coupled", "map", "solve")) &&
        throw(ConfigError("node $id: uses_increment needs a leaf, coupled, map or solve with an earlier sibling in a sequence"))
    if kind == "leaf"
        return build_leaf(spec, prob, id, workspace_pools)
    elseif kind == "sequence" || kind == "strang"
        for k in keys(spec)
            k in ("id", kind) || throw(ConfigError("unknown key '$k' on $kind node $id"))
        end
        kids = Node[build_node(c, prob, "$path.$(i - 1)", workspace_pools; in_sequence = kind == "sequence") for (i, c) in enumerate(spec[kind])]
        kind == "strang" && length(kids) < 2 && throw(ConfigError("strang node $id needs at least two children"))
        return kind == "sequence" ? SequenceNode(id, kids, sequence_increments(spec[kind], kids, prob)) : StrangNode(id, kids)
    elseif kind == "subcycle"
        # D196: one substep sequence per group, or substeps by step doubling.
        (haskey(spec, "group") || haskey(spec, "tolerance")) &&
            return build_grouped_subcycle(spec, prob, id, path, workspace_pools)
        if haskey(spec, "limits")
            haskey(spec, "n") && throw(ConfigError("subcycle node $id has both n and limits"))
            r = get(spec, "resolution", nothing)
            res = r === nothing ? nothing : r == "none" ? :none : parse_duration(r, prob, "subcycle $id: resolution")
            child = build_node(spec["subcycle"], prob, "$path.subcycle", workspace_pools)
            # D182: its leading solves, as step.after's (D138).
            after = haskey(spec, "after") ? after_count(child, String(spec["after"]), "subcycle $id: after") : 0
            return AdaptiveSubcycleNode(id, child, limit_spec(spec["limits"], prob, "subcycle $id"), res, _needs_chords(child), after)
        end
        haskey(spec, "n") || throw(ConfigError("subcycle node $id needs n or limits"))
        haskey(spec, "after") && throw(ConfigError("subcycle $id: after needs limits (spec/run-config.md §4.8, D182)"))
        n = spec["n"]
        (n isa Integer && !(n isa Bool) && n >= 1) ||
            throw(ConfigError("subcycle $id: n = $(repr(n)); it must be an integer of at least 1 (run-config §4.8)"))
        child = build_node(spec["subcycle"], prob, "$path.subcycle", workspace_pools)
        return SubcycleNode(id, child, Int(n), _needs_chords(child))
    elseif kind == "every"
        for k in keys(spec)
            k in ("id", "every", "period", "phase", "hold") || throw(ConfigError("unknown key '$k' on every node $id"))
        end
        get(spec, "hold", "none") == "none" ||
            throw(UnsupportedError("every node $id: hold \"tendency\" is not implemented in this stage"))
        P = parse_duration(spec["period"], prob, "every $id: period")
        φ = get(spec, "phase", 0) == 0 ? 0.0 : parse_duration(spec["phase"], prob, "every $id: phase")
        return EveryNode(id, build_node(spec["every"], prob, "$path.every", workspace_pools), P, φ)
    elseif kind == "split_explicit"
        return build_split(spec[kind], prob, id, workspace_pools)
    elseif kind == "solve"
        return build_solve(spec, prob, id)
    elseif kind == "coupled"
        return build_leaf(spec, prob, id, workspace_pools)
    elseif kind == "map"
        name = String(spec["map"])
        haskey(prob.maps, name) || throw(ConfigError("map node $id names '$name', which is not a map operator of $(prob.name)"))
        # A plan writes the map operator's bind_dt on the node (D132).
        return MapNode(id, name, prob.maps[name], _bindings(spec, prob))
    else
        throw(UnsupportedError("schedule node '$kind' (node $id) is not implemented in this stage"))
    end
end

"""
    bind_leaf(ops, prob, id; nown, jac_indices, block_solver = nothing) -> nothing or (ops′, LeafState)

A leaf's operators bound to the leaf's own state, the union of their
`writes` (spec/operator-interface.md §1, §8.2): planned operators by
`bind_planned_leaf` (plan_runtime.jl), operators that act on the whole model
state (the hand-written toy problems) by [`bind_part_leaf`](@ref) when they
write part of it. `nothing` for a leaf that writes every DOF, which advances
the whole state as it is.
"""
function bind_leaf(ops, prob, id; nown = length(ops), jac_indices = 1:nown, block_solver = nothing, interleave = false)
    any(binds_to_leaf, ops) && return bind_planned_leaf(ops, prob, id; nown, jac_indices, block_solver, interleave)
    N = prob.N
    length(unique(reduce(vcat, (writes(o, N) for o in ops); init = Int[]))) == N && return nothing
    return bind_part_leaf(ops, prob, id)
end

"""`binds_to_leaf(op)`: whether `op` acts on its leaf's own state rather than the whole state ([`bind_leaf`](@ref))."""
binds_to_leaf(::AbstractOperator) = false

# ---------------------------------------------------------------------------
# A leaf that advances part of the model state (operator-interface.md §1, §8.2)

"""
    reads(op, N) -> Vector{Int} or nothing

The 1-based DOFs of the `N`-vector model state that `f_k` may depend on,
when the operator knows them; `nothing` (the default) when it does not. An
operator wrapped to act on a leaf's state vector ([`PartOperator`](@ref), a
planned leaf's `LeafOperator`) forwards to the operator it wraps, so its
reads are still model-state DOFs. A leaf that
advances part of the state needs them for its adjoint: the states it does
not advance are its constants (§1), and their cotangents pass through it
unchanged only when no operator of the leaf reads them.
"""
reads(::AbstractOperator, N) = nothing

"""
    PartOperator

An operator that acts on the whole model state (a hand-written toy operator)
bound to a leaf that advances part of it, the union of its operators'
`writes` (spec/operator-interface.md §1, §8.2). Its calls take and return
the leaf's vectors: each places the leaf's `u` into the model state at the
leaf's DOFs `dofs`, with `background` (the model state at the start of the
invocation, [`with_background`](@ref)) everywhere else, so every other state
is a constant of the leaf; it places `u`-shaped arguments (`v`, `w`, `μᵢ`,
`ν`) at the leaf's DOFs with zeros elsewhere, and reads the leaf's DOFs of the
result. The output is accumulated in the model state from the leaf's values,
so each of the leaf's entries is the same sum, in the same order, as a call
on the whole state. `writes` are leaf indices and `structure` the leaf's; a
Jacobian entry outside the leaf's rows and columns is dropped (§8.3).

The model-sized vectors and Jacobian storage of a Float64 call come from
`pool` ([`PartBuffers`](@ref), one per concurrent caller), which every
invocation's binding of the operator shares; a call with dual numbers
allocates its own.
"""
struct PartOperator{O <: AbstractOperator, B <: AbstractVector} <: AbstractOperator
    op::O
    dofs::Vector{Int}
    writes::Vector{Int}
    structure::Structure
    background::B
    pool::Vector{Any}
    lock::ReentrantLock
end
PartOperator(op, dofs, writes, structure, background) =
    PartOperator(op, dofs, writes, structure, background, Any[], ReentrantLock())

"""
    with_background(op, u)

`op` bound to a leaf invocation that starts from the model state `u`, which
it holds (not a copy: [`with_background`](@ref) of a leaf copies `u` once for
all of its operators). The buffer pool is kept.
"""
with_background(o::PartOperator, u) = PartOperator(o.op, o.dofs, o.writes, o.structure, u, o.pool, o.lock)

"""The model-sized buffers of one Float64 call of a [`PartOperator`](@ref); `M`, the wrapped operator's Jacobian storage, is made on the first `jac!`."""
mutable struct PartBuffers
    full::Vector{Float64}
    out::Vector{Float64}
    v::Vector{Float64}
    M::Union{Nothing, JacobianStorage}
end

function with_buffers(f, o::PartOperator)
    b = lock(() -> isempty(o.pool) ? nothing : pop!(o.pool), o.lock)
    if b === nothing
        N = length(o.background)
        b = PartBuffers(zeros(N), zeros(N), zeros(N), nothing)
    end
    try
        return f(b::PartBuffers)
    finally
        lock(() -> push!(o.pool, b), o.lock)
    end
end

"""Whether a call on `o` with these leaf vectors is all Float64, so it may use the pooled buffers."""
_f64(o::PartOperator, xs...) = eltype(o.background) === Float64 && all(x -> x === nothing || eltype(x) === Float64, xs)

opname(o::PartOperator) = opname(o.op)
structure(o::PartOperator) = o.structure
depends_on_t(o::PartOperator) = depends_on_t(o.op)
linear_in_u(o::PartOperator) = linear_in_u(o.op)
writes(o::PartOperator, N) = o.writes
provides(o::PartOperator, call::Symbol) = provides(o.op, call)
holds(o::PartOperator) = holds(o.op)
unlocated_switching(o::PartOperator) = unlocated_switching(o.op)
function hold!(o::PartOperator, u, p, t)
    holds(o.op) || return nothing
    full = copy(o.background)
    full[o.dofs] = u
    return hold!(o.op, full, p, t)
end
# reads, unlike writes, are DOFs of the model state, the wrapped operator's (§1).
reads(o::PartOperator, N) = reads(o.op, N)
ft_refused_on_rosenbrock(o::PartOperator) = ft_refused_on_rosenbrock(o.op)

"""
The model state: the leaf's `x` at its DOFs, the background elsewhere. A
method that works on primal values (an implicit leaf's Newton iteration and
`W`, sdirk.jl) passes a primal `x` during a replay with dual numbers; the
constants are then taken at their primal values too, as they would be in a
call on the whole state.
"""
function _full(o::PartOperator, x)
    bg = eltype(o.background) <: ForwardDiff.Dual && !(eltype(x) <: ForwardDiff.Dual) ?
        map(primal, o.background) : o.background
    v = similar(bg, promote_type(eltype(bg), eltype(x)))
    return place!(copyto!(v, bg), o.dofs, x)
end
_full!(v, o::PartOperator, x) = place!(copyto!(v, o.background), o.dofs, x)

"""A model-state vector: the leaf's `x` at its DOFs, zeros elsewhere."""
_spread(o::PartOperator, x) = _spread!(zeros(eltype(x), length(o.background)), o, x)
_spread!(v, o::PartOperator, x) = place!(fill!(v, zero(eltype(v))), o.dofs, x)

"""
`out ← g(out_model, u_model, v_model)` at the leaf's DOFs, for a call `g`
that accumulates; `v_model` is the leaf's `v` spread to the model state
(`nothing` for a call without one). A Float64 call uses pooled buffers.
"""
function _lift!(g, o::PartOperator, out, x, v = nothing)
    function gather!(of)
        @inbounds for (i, d) in enumerate(o.dofs)
            out[i] = of[d]
        end
        return out
    end
    if !_f64(o, out, x, v)
        of = _spread(o, out)
        g(of, _full(o, x), v === nothing ? nothing : _spread(o, v))
        return gather!(of)
    end
    return with_buffers(o) do b
        of = _spread!(b.out, o, out)
        g(of, _full!(b.full, o, x), v === nothing ? nothing : _spread!(b.v, o, v))
        gather!(of)
    end
end

rhs!(o::PartOperator, out, x, p, t) = _lift!((of, u, _) -> rhs!(o.op, of, u, p, t), o, out, x)
ft!(o::PartOperator, out, x, p, t) = _lift!((of, u, _) -> ft!(o.op, of, u, p, t), o, out, x)
for call in (:jvp_u!, :vjp_u!, :ft_vjp_u!)
    @eval $call(o::PartOperator, out, x, p, t, v) = _lift!((of, u, vm) -> $call(o.op, of, u, p, t, vm), o, out, x, v)
end
for call in (:vjp_p!, :ft_vjp_p!)
    @eval $call(o::PartOperator, out, x, p, t, w) = ($call(o.op, out, _full(o, x), p, t, _spread(o, w)); out)
end
_pairs(o::PartOperator, μ) = [(_spread(o, m), _spread(o, w)) for (m, w) in μ]
hess_u!(o::PartOperator, out, x, p, t, μ) = _lift!((of, u, _) -> hess_u!(o.op, of, u, p, t, _pairs(o, μ)), o, out, x)
hess_p!(o::PartOperator, out, x, p, t, μ) = (hess_p!(o.op, out, _full(o, x), p, t, _pairs(o, μ)); out)

"""Entry `(i, j)` (1-based) of a Jacobian storage, zero off the blocks."""
_entry(S::DenseJacobian, i, j) = S.A[i, j]
function _entry(S::BlockJacobian, i, j)
    si, ci = divrem(i - 1, S.ncells)
    sj, cj = divrem(j - 1, S.ncells)
    return ci == cj ? S.data[(si * S.n + sj) * S.ncells + ci + 1] : zero(eltype(S.data))
end
_eltype(S::DenseJacobian{T}) where {T} = T
_eltype(S::BlockJacobian{T}) where {T} = T
_zero!(S::DenseJacobian) = (fill!(S.A, zero(eltype(S.A))); S)
_zero!(S::BlockJacobian) = (fill!(S.data, zero(eltype(S.data))); S)

function jac!(o::PartOperator, out::JacobianStorage, x, p, t)
    N = length(o.background)
    if _f64(o, x) && _eltype(out) === Float64
        # The wrapped operator's model-sized storage is reused from the pool,
        # zeroed, rather than made on every call.
        return with_buffers(o) do b
            b.M === nothing && (b.M = jacobian_storage(structure(o.op), Float64, N))
            u = _full!(b.full, o, x)
            jac!(o.op, _zero!(b.M), u, p, t)
            _jac_block!(out, b.M, o.dofs)
        end
    end
    u = _full(o, x)
    M = jacobian_storage(structure(o.op), promote_type(_eltype(out), eltype(u)), N)
    jac!(o.op, M, u, p, t)
    return _jac_block!(out, M, o.dofs)
end

"""`out` plus the leaf's rows and columns `d` of the model-sized Jacobian `M`."""
function _jac_block!(out, M, d)
    if out isa BlockJacobian
        nc, n = out.ncells, out.n
        for i in 0:(n - 1), j in 0:(n - 1), c in 1:nc
            v = _entry(M, d[i * nc + c], d[j * nc + c])
            iszero(v) || addentry!(out, i * nc + c, j * nc + c, v)
        end
    else
        n = length(d)
        for b in 1:n, a in 1:n
            v = _entry(M, d[a], d[b])
            iszero(v) || addentry!(out, a, b, v)
        end
    end
    return out
end

"""
    bind_part_leaf(ops, prob, id) -> (ops′, LeafState)

The operators `ops` of leaf `id`, which act on the whole model state, bound to
the leaf's own state, the union of their writes, when that is not the whole
state (spec/operator-interface.md §1, §8.2). The leaf is `block_diagonal` over
its own species when its operators share a `block_diagonal` structure and it
writes whole species of it (every cell of each), with `n` the number of its
species; otherwise `dense`.
"""
function bind_part_leaf(ops, prob, id)
    N = prob.N
    S = leaf_state(ops, N, id)
    dofs, loc = S.dofs, S.loc
    s = leaf_structure(map(structure, ops))
    st = DenseStructure()
    if s isa BlockDiagonalStructure
        nc = s.ncells
        whole = length(dofs) % nc == 0 &&
            all(k -> (d0 = dofs[k * nc + 1]; (d0 - 1) % nc == 0 && dofs[(k * nc + 1):((k + 1) * nc)] == d0:(d0 + nc - 1)), 0:(length(dofs) ÷ nc - 1))
        whole && (st = BlockDiagonalStructure(nc, length(dofs) ÷ nc))
    end
    bg = copy(prob.u0)
    bound = AbstractOperator[PartOperator(o, dofs, loc[writes(o, N)], st, bg) for o in ops]
    return bound, S
end

"""
    FrozenTendency

A leaf's `frozen` operators (spec/run-config.md §4.6, D145) as one operator of
the leaf's sum: [`freeze!`](@ref) evaluates their sum once at each step's start
state, and every right-hand side of the step adds it as a constant (WRF
`rk_addtend_dry`). Its Jacobian is zero. It provides no vector-Jacobian
products: the frozen sum depends on each step's start state, whose adjoint is
not implemented, so an adjoint through it is refused.
"""
mutable struct FrozenTendency{S} <: AbstractOperator
    inner::S                                         # OperatorSum of the frozen operators
    c::Vector{Float64}                               # their sum at the current step's start
    structure::Structure
    every::Vector{Union{Nothing, Tuple{Float64, Float64}}}  # per operator: (period, phase) of a held entry
    held::Vector{Any}                                # per operator: (t, tendency) at its last firing on an accepted step, shared across invocations
    pending::Vector{Any}                             # per operator: (t, tendency) of a firing on the current attempt, held once it is accepted
end
FrozenTendency(inner, c, st, every, held) = FrozenTendency(inner, c, st, every, held, Any[nothing for _ in inner.ops])
FrozenTendency(inner, c, st) = FrozenTendency(inner, c, st, Union{Nothing, Tuple{Float64, Float64}}[nothing for _ in inner.ops], Any[nothing for _ in inner.ops])
opname(::FrozenTendency) = "frozen"
structure(f::FrozenTendency) = f.structure
depends_on_t(::FrozenTendency) = false
linear_in_u(::FrozenTendency) = true
writes(f::FrozenTendency, N) = writes(f.inner, N)
rhs!(f::FrozenTendency, out, u, p, t) = (out .+= f.c; out)
jvp_u!(f::FrozenTendency, out, u, p, t, v) = out
jac!(f::FrozenTendency, out, u, p, t) = out
ft!(f::FrozenTendency, out, u, p, t) = out
with_background(f::FrozenTendency, u) =
    FrozenTendency(OperatorSum(map(o -> with_background(o, u), f.inner.ops)), zeros(length(f.c)), f.structure, f.every, f.held, f.pending)

"""Whether some `phase + k·period`, `k ≥ 0`, lies in `[a, b)` (spec/run-config.md §4.9)."""
function fires_in(period, phase, a, b)
    k = max(ceil((a - phase) / period), 0.0)
    tf = phase + k * period
    return tf >= a && tf < b
end

"""
`freeze!(ops, u, p, t, h)`: evaluate the frozen sums among `ops` at the step's
start state (D145). An `every` entry is re-evaluated on a step `[t, t + h)` that
contains a firing time, on the first accepted step of a run, and held otherwise.
A firing's tendency is pending until the step is accepted
([`commit_frozen!`](@ref)), so a rejected attempt does not change what later
steps hold.
"""
function freeze!(f::FrozenTendency, u, p, t, h)
    fill!(f.c, 0.0)
    fill!(f.pending, nothing)
    for (k, op) in enumerate(f.inner.ops)
        ev, hk = f.every[k], f.held[k]
        if ev === nothing || hk === nothing || t < hk[1] || fires_in(ev[1], ev[2], t, t + h)
            ck = rhs!(op, zeros(length(f.c)), u, p, t)
            ev === nothing || (f.pending[k] = (t, ck))
            f.c .+= ck
        else
            f.c .+= hk[2]
        end
    end
    return nothing
end
holds(f::FrozenTendency) = any(holds, f.inner.ops)
hold!(f::FrozenTendency, u, p, t) = (foreach(op -> hold!(op, u, p, t), f.inner.ops); nothing)
hold!(s::OperatorSum, u, p, t) = (foreach(op -> hold!(op, u, p, t), s.ops); nothing)
function freeze!(s::OperatorSum, u, p, t, h)
    # §5.4.1 (D165): the held inputs of the leaf's operators, and of its
    # frozen ones, at the step's start state, before the frozen sums.
    hold!(s, u, p, t)
    foreach(op -> op isa FrozenTendency && freeze!(op, u, p, t, h), s.ops)
    return nothing
end

"""
`commit_frozen!(ops)`: the step whose attempt [`freeze!`](@ref) last prepared
was accepted, so its firings become the held tendencies (D145).
"""
function commit_frozen!(f::FrozenTendency)
    for k in eachindex(f.pending)
        f.pending[k] === nothing || (f.held[k] = f.pending[k]; f.pending[k] = nothing)
    end
    return nothing
end
commit_frozen!(s::OperatorSum) = (foreach(op -> op isa FrozenTendency && commit_frozen!(op), s.ops); nothing)
has_frozen(s::OperatorSum) = any(op -> op isa FrozenTendency, s.ops)

"""A planned operator's locality class (spec/plan.md §5.2), `""` for any other."""
_locality_class(o) = o isa LeafOperator ? o.op.class : o isa PlannedOperator ? o.class : ""

function build_leaf(spec::AbstractDict, prob::ToyProblem, id::String, workspace_pools = ForwardWorkspacePools(); split = false)
    for k in keys(spec)
        k in _LEAF_KEYS || throw(ConfigError("unknown key '$k' on leaf $id"))
    end
    lk = haskey(spec, "coupled") ? "coupled" : "leaf"
    names = spec[lk] isa AbstractString ? [String(spec[lk])] : String.(spec[lk])
    ops = AbstractOperator[]
    for n in names
        haskey(prob.operators, n) || throw(ConfigError("leaf $id names operator '$n', which $(prob.name) does not define"))
        push!(ops, prob.operators[n])
    end
    # `frozen` (spec/run-config.md §4.6, D145): operators evaluated once per
    # step at its start state, their sum added to every stage; `every` entries
    # only on steps that contain a firing time.
    fnames = String[]
    fevery = Union{Nothing, Tuple{Float64, Float64}}[]
    if haskey(spec, "frozen")
        fz = spec["frozen"]
        fz isa AbstractVector || throw(ConfigError("leaf $id: frozen is a list of operator names"))
        for e in fz
            # A name, or {"every": op, "period": P, "phase": φ, "hold": "tendency"}.
            if e isa AbstractDict
                for k in keys(e)
                    k in ("every", "period", "phase", "hold") || throw(ConfigError("leaf $id: unknown key '$k' on a frozen entry"))
                end
                get(e, "hold", nothing) == "tendency" ||
                    throw(ConfigError("leaf $id: a frozen entry with every holds its tendency (hold \"tendency\")"))
                haskey(e, "period") || throw(ConfigError("leaf $id: a frozen every entry needs a period"))
                push!(
                    fevery, (
                        parse_duration(e["period"], prob, "leaf $id: frozen period"),
                        get(e, "phase", 0) == 0 ? 0.0 : parse_duration(e["phase"], prob, "leaf $id: frozen phase"),
                    )
                )
                e = e["every"]
            elseif e isa AbstractString
                push!(fevery, nothing)
            else
                throw(ConfigError("leaf $id: a frozen entry is an operator name or an every object"))
            end
            haskey(prob.operators, e) || throw(ConfigError("leaf $id: frozen names operator '$e', which $(prob.name) does not define"))
            push!(fnames, String(e))
        end
        lk == "coupled" && throw(UnsupportedError("leaf $id: frozen on a coupled node is not implemented"))
    end
    alg = String(get(spec, "alg", "auto"))
    alg == "auto" && throw(UnsupportedError("alg \"auto\" (leaf $id) needs the planner's strategy rules (M2)"))
    haskey(TABLEAUS, alg) || throw(ConfigError("unknown alg '$alg' on leaf $id"))
    tab = TABLEAUS[alg]
    # Options of the implicit families (spec/run-config.md §4.2, §4.5).
    haskey(spec, "theta") && tab.family !== :theta &&
        throw(ConfigError("leaf $id: theta is an option of the Theta method, not $alg"))
    haskey(spec, "imex") && tab.family !== :imex &&
        throw(ConfigError("leaf $id: imex is an option of IMEX methods (IMEXEuler), not $alg"))
    isolve = get(spec, "implicit_solve", "converged")
    isolve in ("converged", "linearized") ||
        throw(ConfigError("leaf $id: implicit_solve $(repr(isolve)) (\"converged\" or \"linearized\")"))
    haskey(spec, "implicit_solve") && !(tab.family in (:imex, :theta, :sdirk)) &&
        throw(ConfigError("leaf $id: implicit_solve is an option of implicit methods, not $alg"))
    # D43: IMEX Euler's; D166: BackwardEuler as one linearly implicit step.
    isolve == "linearized" && tab.family !== :imex && tab.name != "BackwardEuler" &&
        throw(UnsupportedError("leaf $id: implicit_solve \"linearized\" is implemented for IMEXEuler and BackwardEuler only (D43, D166)"))
    isolve == "linearized" && tab.name == "BackwardEuler" && !haskey(spec, "dt") &&
        throw(ConfigError("leaf $id: a linearized BackwardEuler step has no error estimate, so the leaf needs dt (D166)"))
    theta = NaN
    if tab.family === :theta
        haskey(spec, "theta") || throw(ConfigError("leaf $id: the Theta method needs the leaf option theta (spec/methods.md §6)"))
        th = spec["theta"]
        (th isa Real && !(th isa Bool)) || throw(ConfigError("leaf $id: theta = $(repr(th)) is not a number"))
        theta = Float64(th)
        0 <= theta <= 1 || throw(ConfigError("leaf $id: theta = $theta is outside [0, 1]"))
    end
    impl = expl = nothing
    if tab.family === :imex
        haskey(spec, "imex") || throw(ConfigError("leaf $id: IMEXEuler needs the leaf option imex (spec/run-config.md §4.5)"))
        spec["imex"] isa AbstractDict || throw(ConfigError("leaf $id: imex must be an object with implicit and explicit parts"))
        function part(x)
            x === nothing && return nothing
            x isa AbstractString && return [String(x)]
            (x isa AbstractVector && all(e -> e isa AbstractString, x)) ||
                throw(ConfigError("leaf $id: an imex part is a name or a list of names, not $(repr(x))"))
            return String.(x)
        end
        impl, expl = part(get(spec["imex"], "implicit", nothing)), part(get(spec["imex"], "explicit", nothing))
        (impl === nothing || isempty(impl)) &&
            throw(ConfigError("leaf $id: imex needs a non-empty implicit part (with none, the step is forward Euler)"))
        for n in vcat(impl, something(expl, String[]))
            # Entries may also be locality names (spec/run-config.md §4.5); the toy
            # operators declare no locality, so M1 accepts operator names only.
            n in names || throw(
                ConfigError(
                    "leaf $id: imex names '$n', which is not an operator of the leaf; " *
                        "locality names are not supported at M1"
                )
            )
        end
        expl === nothing && (expl = [n for n in names if !(n in impl)])
        # Every term in exactly one part (spec/run-config.md §8 rule 6).
        for n in names
            count(==(n), vcat(impl, expl)) == 1 ||
                throw(ConfigError("leaf $id: imex puts operator '$n' in $(count(==(n), vcat(impl, expl))) parts; every term must be in exactly one"))
        end
    end
    jac_indices = if impl !== nothing
        findall(in(impl), names)
    elseif tab.family === :explicit_rk || (tab.family === :theta && iszero(theta))
        Int[]
    else
        eachindex(names)
    end
    nleaf = length(ops)
    append!(ops, AbstractOperator[prob.operators[n] for n in fnames])
    # A leaf's operators are bound to the leaf's own state, the union of their
    # writes (spec/operator-interface.md §1, §8.2), a frozen operator's
    # included (D145), unless that is the whole state (`bind_leaf` returns
    # nothing).
    # A block solver needs a planned leaf's cell partition (D179).
    ls = get(spec, "linsolve", nothing)
    kind = ls isa AbstractDict && length(ls) == 1 ? only(keys(ls)) : ls
    block_solver = !isempty(jac_indices) && kind in ("block_lu", "sparse_block_lu", "static_block_lu") ? kind : nothing
    # A Theta leaf of one operator with the automatic solver factors the
    # blocks its Jacobian's points leave independent (`interleaved_blocks`),
    # as Rust's does: an implicit split fast stage of a horizontal stencil
    # whose own-column bands couple each column only.
    interleave = tab.family === :theta && !iszero(theta) && lk == "leaf" && (ls === nothing || ls == "auto") &&
        length(ops) == 1
    bound = bind_leaf(ops, prob, id; nown = nleaf, jac_indices, block_solver, interleave)
    leafstate = bound === nothing ? nothing : bound[2]
    bound === nothing || (ops = bound[1])
    frozen_ops = ops[(nleaf + 1):end]
    ops = ops[1:nleaf]
    opof = Dict{String, AbstractOperator}(zip(names, ops))
    N = leafstate === nothing ? prob.N : length(leafstate.dofs)
    # Model DOFs (of variables a run config names) as the leaf's own. A DOF
    # the leaf does not advance is a constant of the leaf (§1): a tolerance
    # or bound on it means nothing here, and is dropped, as one shared by
    # every leaf of a schedule names states other leaves advance.
    function leafdofs(d)
        leafstate === nothing && return d
        return Int[leafstate.loc[j] for j in d if leafstate.loc[j] > 0]
    end
    imex = nothing
    if impl !== nothing
        # Each part sums its operators in the leaf's declared order.
        opsI = OperatorSum([opof[n] for n in names if n in impl])
        opsE = isempty(expl) ? nothing : OperatorSum([opof[n] for n in names if n in expl])
        imex = (opsE, opsI)
    end
    method = method_for(tab; theta, linearized = isolve == "linearized", workspace_pools)
    # D166: BackwardEuler solved as one linearly implicit step is the
    # linearized IMEX Euler step with every term implicit.
    isolve == "linearized" && tab.name == "BackwardEuler" && (method = IMEXEulerMethod(tab, true))
    implicit = method isa ImplicitMethod
    opsum = OperatorSum(ops)
    # Split stages have no adjoint and the fast implicit stages form their
    # Jacobian directly. Explicit split operators may provide only their RHS.
    # Restricted documents are checked where the actual leaf needs derivatives:
    # the implicit matrix below and the adjoint in build_run.
    for op in ops
        restricted = op isa LeafOperator && split_jacobian(op.op)
        required_calls = split || restricted ? (:rhs,) : (:rhs, :jvp_u, :vjp_u)
        for call in required_calls
            provides(op, call) || throw(ConfigError("operator '$(opname(op))' of leaf $id does not provide $call"))
        end
    end
    # D145: the frozen sum joins the leaf's sum (and an IMEX leaf's explicit
    # part) as one constant operator, after the checks above: it provides no
    # vjp, so an adjoint through it is refused where the adjoint needs one.
    if !isempty(frozen_ops)
        get(get(spec, "control", Dict{String, Any}()), "dt_scope", "auto") in ("cell", "shard") &&
            throw(UnsupportedError("leaf $id: frozen operators on a cell or shard scoped leaf are not implemented (D145)"))
        ft = FrozenTendency(OperatorSum(frozen_ops), zeros(N), structure(opsum), fevery, Any[nothing for _ in frozen_ops])
        ops = vcat(ops, ft)
        opsum = OperatorSum(ops)
        imex === nothing || (imex = (imex[1] === nothing ? OperatorSum(AbstractOperator[ft]) : OperatorSum(vcat(collect(imex[1].ops), ft)), imex[2]))
    end
    # §5.4.1 (D165): held inputs are not implemented on a scoped leaf, nor
    # switching surfaces of an operator with held inputs on an adaptive one.
    if any(holds, ops)
        get(get(spec, "control", Dict{String, Any}()), "dt_scope", "auto") in ("cell", "shard") &&
            throw(UnsupportedError("leaf $id: operators with held inputs on a cell or shard scoped leaf are not implemented (spec/plan.md §5.4.1)"))
        !haskey(spec, "dt") && any(unlocated_switching, ops) &&
            throw(UnsupportedError("leaf $id: an adaptive leaf of an operator with held inputs and switching surfaces is not implemented (spec/plan.md §5.4.1, spec/methods.md §16)"))
    end
    jacobian = String(get(spec, "jacobian", "auto"))
    jacobian in ("auto", "symbolic", "ad", "fd") || throw(ConfigError("leaf $id: jacobian '$jacobian'"))
    linsolve = LinsolveSpec(:dense_lu, true)
    if method isa RosenbrockMethod || implicit
        # At M1 the toy operators' hand-derived `jac` is the symbolic Jacobian.
        jacobian in ("auto", "symbolic") ||
            throw(UnsupportedError("leaf $id: jacobian '$jacobian' is not implemented in this stage (symbolic is)"))
        st = structure(opsum)
        auto_banded = split && ls === nothing && st isa ColumnStructure
        # A non-pointwise leaf gets block storage only by inference under
        # interleave. Use sparse LU for wide blocks when at most an eighth of
        # their slots are needed, counting W's diagonal even where J has none.
        op = interleave ? only(ops) : nothing
        auto_sparse = op isa LeafOperator && op.op.class != "pointwise" && st isa BlockDiagonalStructure && st.n >= 96 &&
            count(p -> p[2] != p[3], op.points) <= N * (st.n ÷ 8 - 1)
        linsolve = parse_linsolve(auto_banded ? "banded" : auto_sparse ? "sparse_block_lu" : ls, st, id; has_w = !isempty(jac_indices))
        # `jac_indices` excludes the IMEX explicit part, θ = 0 and the frozen
        # sum (operator-interface.md §3, D145).
        jac_ops = ops[jac_indices]
        # D246: static_block_lu eliminates the blocks in the order the plan
        # records for the operators, over their entries' fill.
        if linsolve.kind === :static_block_lu && !isempty(jac_indices)
            pattern = static_block_pattern(jac_ops, st, id, workspace_pools.static_patterns)
            linsolve = LinsolveSpec(:static_block_lu, false, pattern)
        end
        # D131: a banded W holds the couplings inside each column only.
        if linsolve.kind === :banded
            for op in jac_ops
                c = op isa LeafOperator ? op.op.class : ""
                c in ("pointwise", "column") || throw(
                    ConfigError("leaf $id: linsolve banded factors columns, and operator '$(opname(op))' (locality $(isempty(c) ? "unknown" : c)) is differentiated by $alg (operator-interface.md §8.3)")
                )
            end
        end
        for op in ops
            op in jac_ops && !provides(op, :jac) &&
                throw(ConfigError("operator '$(opname(op))' of leaf $id does not provide jac, which $alg needs"))
            rosenbrock_needs_ft(method, op) && !provides(op, :ft) &&
                throw(ConfigError("operator '$(opname(op))' of leaf $id depends on t but does not provide ft, which $alg needs"))
        end
    end
    dt = if !haskey(spec, "dt")
        nothing
    elseif spec["dt"] == "step"
        :step
    elseif spec["dt"] == "accumulated"
        :accumulated
    else
        parse_duration(spec["dt"], prob, "leaf $id: dt")
    end
    if dt === nothing && !has_error_estimate(tab)
        throw(ConfigError("leaf $id: $alg has no error estimate, so the leaf must give dt (D52)"))
    end
    ctrl = get(spec, "control", Dict{String, Any}())
    for k in keys(ctrl)
        k in ("reltol", "abstol", "dt0", "dtmin", "dtmax", "controller", "dt_scope", "maxiters", "error_outputs", "uncontrolled") ||
            throw(ConfigError("unknown control key '$k' on leaf $id"))
    end
    scope = get(ctrl, "dt_scope", "auto")
    scope in ("auto", "global", "cell", "shard") ||
        throw(ConfigError("leaf $id: dt_scope '$scope' (global, shard, cell or auto)"))
    # spec/partitioning.md §2: cell and shard need cells, the leaf's storage
    # block_diagonal; an "auto" leaf that was not planned runs global.
    scopestate = nothing
    if scope in ("cell", "shard")
        st = structure(OperatorSum(ops))
        # Lanes evaluate cells apart, so every operator reads nothing at
        # another cell (pointwise locality), not only keeps its Jacobian
        # inside a cell (its coupling, which the storage reads; D224).
        pointwise = all(o -> _locality_class(o) in ("", "pointwise"), ops)
        st isa BlockDiagonalStructure && pointwise ||
            throw(ConfigError("leaf $id: dt_scope \"$scope\" needs block_diagonal storage, so that its cells can step alone (spec/partitioning.md §2.1)"))
        scopestate = ScopeState(Symbol(scope), st.ncells, st.n, 1, nothing, DEFAULT_LANES)
    end
    # Defaults when control omits them are OrdinaryDiffEq's (reltol 1e-3, abstol 1e-6).
    tol = nothing
    # Implicit leaves need the tolerances at fixed dt too: they scale the Newton
    # increment's norm (spec/methods.md §5.2).
    if dt === nothing || implicit
        reltol = Float64(get(ctrl, "reltol", 1.0e-3))
        at = get(ctrl, "abstol", 1.0e-6)
        abstol = fill(at isa Real ? Float64(at) : 1.0e-6, N)
        if at isa AbstractDict
            for (name, v) in at
                abstol[leafdofs(variable_dofs(prob, name))] .= Float64(v)
            end
        end
        dofs, skipped = writes(opsum, N), Int[]
        # D213: the states the plan leaves out of the leaf's error norm, its
        # pure outputs; none when they would be all of them.
        unc = String.(get(ctrl, "uncontrolled", Any[]))
        if !isempty(unc)
            out = Set{Int}(j for n in unc for j in leafdofs(variable_dofs(prob, n)))
            kept = Int[j for j in dofs if !(j in out)]
            isempty(kept) || ((dofs, skipped) = (kept, Int[j for j in dofs if j in out]))
        end
        tol = Tolerances(reltol, abstol, dofs, nothing, skipped)
    end
    controller = controller_kind(
        let c = get(ctrl, "controller", "auto")
            c == "auto" ? "PI" : c
        end
    )
    if controller == KPP_CONTROLLER && tab.kpp === nothing
        throw(ConfigError("leaf $(id): controller \"KPP\" is KPP's own step-size rule, for KPP's Rosenbrock methods only (spec/methods.md §8.7); $(tab.name) is not one"))
    end
    maxiters = haskey(ctrl, "maxiters") ? Int(ctrl["maxiters"]) : (dt === nothing ? 1_000_000 : typemax(Int))
    dom = get(spec, "domain", nothing)
    nonneg = Int[]
    onv = :reject
    check_stages = false
    if dom !== nothing
        check_stages = Bool(get(dom, "check_stages", false))
        check_stages && !(method isa RosenbrockMethod) &&
            throw(UnsupportedError("domain.check_stages applies to Rosenbrock leaves only (leaf $id)"))
        if haskey(dom, "nonnegative")
            nn = dom["nonnegative"]
            nonneg = nn == "all" ? collect(1:N) : leafdofs(_dofs(prob, nn))
        end
        ov = get(dom, "on_violation", "reject")
        ov in ("reject", "clip") ||
            throw(ConfigError("leaf $id: domain.on_violation $(repr(ov)) (reject or clip)"))
        onv = Symbol(ov)
    end
    getd(k) = haskey(ctrl, k) ? parse_duration(ctrl[k], prob, "leaf $id: control.$k") : nothing
    dt0 = getd("dt0")
    bindings = _bindings(spec, prob)
    # spec/methods.md §9: the first-step algorithm evaluates f before there is a
    # step whose size a "leaf" binding could give (run-config §8 rule 15).
    if dt === nothing && dt0 === nothing && any(b -> b.second === :leaf, bindings)
        throw(
            ConfigError(
                "leaf $id: an adaptive leaf with a bind_dt \"leaf\" parameter needs control.dt0, " *
                    "because the first-step algorithm evaluates f before any step size exists " *
                    "(spec/methods.md §9, run-config §8 rule 15)"
            )
        )
    end
    return LeafNode(
        id, names, opsum, tab, method, dt, tol, dt0, something(getd("dtmin"), 0.0), getd("dtmax"),
        controller, maxiters, nonneg, onv, bindings, linsolve, check_stages, nothing, imex, leafstate, scopestate,
        dae_info(spec, prob, id, names, leafstate)
    )
end

"""
    with_background(leaf, u) -> leaf′

A leaf that advances part of the model state bound to one invocation that
starts from the model state `u`: its operators read every state the leaf
does not advance from `u` (spec/operator-interface.md §1). The leaf itself
for one that advances the whole state.
"""
function with_background(l::LeafNode, u)
    l.state === nothing && return l
    # `u` is copied once and shared by every operator; an operator in both
    # the leaf's sum and an IMEX part is rebound once, so the parts hold the
    # same objects as the sum, as they do at build time. A group of a grouped
    # subcycle (D196) binds `u` itself: its groups run one after another and
    # nothing changes `u` during the invocation but its operators' calls,
    # which put back what they write ([`with_full_state`](@ref)), so the
    # whole model state is not copied for each invocation. A group's leaf
    # writes the state its group owns only after its run (D278).
    tls = task_local_storage()
    in_group = get(tls, :esi_group_cells, nothing) !== nothing || get(tls, :esi_group_owned, false)::Bool
    ub = in_group ? u : copy(u)
    # Without IMEX parts each operator of the sum is rebound as it comes: an
    # `IdDict` keyed by the operators would hash each one, and hashing an
    # immutable operator walks every immutable it holds, its documents'
    # programs included (about 0.3 ms an operator on the chemistry column,
    # twice per invocation).
    if l.imex === nothing
        return LeafNode(
            l.id, l.opnames, OperatorSum(Any[with_background(o, ub) for o in l.ops.ops], l.ops.forms_p, Val(:owned)), l.tab, l.method,
            l.dt, l.tol, l.dt0, l.dtmin, l.dtmax, l.controller, l.maxiters, l.nonnegative, l.on_violation, l.bindings,
            l.linsolve, l.check_stages, l.ψ, nothing, l.state, l.scope, l.dae
        )
    end
    new = IdDict{Any, Any}()
    re(o) = get!(() -> with_background(o, ub), new, o)
    rebind(s::OperatorSum) = OperatorSum(map(re, s.ops), s.forms_p)
    imex = (l.imex[1] === nothing ? nothing : rebind(l.imex[1]), rebind(l.imex[2]))
    return LeafNode(
        l.id, l.opnames, rebind(l.ops), l.tab, l.method, l.dt, l.tol, l.dt0,
        l.dtmin, l.dtmax, l.controller, l.maxiters, l.nonnegative, l.on_violation, l.bindings, l.linsolve, l.check_stages, l.ψ,
        imex, l.state, l.scope, l.dae
    )
end

"""The same leaf integrating the functional's integrand `ψ` (spec/adjoint.md §2.1)."""
with_integrand(l::LeafNode, ψ::Integrand) = LeafNode(
    l.id, l.opnames, l.ops, l.tab, l.method, l.dt, l.tol, l.dt0,
    l.dtmin, l.dtmax, l.controller, l.maxiters, l.nonnegative, l.on_violation, l.bindings, l.linsolve, l.check_stages, ψ,
    l.imex, l.state, l.scope, l.dae
)

"""
    apply_bindings(p, bindings, Δleaf, Δnode, Δmacro) -> p′

`p` with every bound parameter set to its step (spec/run-config.md §4.4).
Returns `p` itself when nothing is bound.
"""
function apply_bindings(p, bindings::Bindings, Δleaf, Δnode, Δmacro)
    isempty(bindings) && return p
    q = copy(p)
    for (i, kind) in bindings
        q[i] = kind === :leaf ? Δleaf : kind === :node ? Δnode : Δmacro
    end
    return q
end
