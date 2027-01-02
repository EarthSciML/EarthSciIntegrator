# The schedule interpreter and the macro step (spec/run-config.md §4–§5,
# spec/tape.md).
#
# Time arithmetic. Every invocation is given its interval by its two end
# points, and its Δ is `tb - ta`:
# - macro step k runs over [t₀ + k·dt, t₀ + (k+1)·dt] (multiplied, not
#   accumulated), the last one ending at t_f exactly (by the stop rule of
#   spec/methods.md §10); a boundary within the landing tolerance of an output
#   time is that time exactly (spec/run-config.md §5, `macro_bounds`);
# - a `strang` node's halves run over [ta, tm] and [tm, tb] with
#   tm = ta + (tb - ta)/2, its last child over [ta, tb];
# - a `subcycle` node's substep i (0-based) runs over [ta + i·δ, ta + (i+1)·δ]
#   with δ = (tb - ta)/n, the last one ending at tb exactly.

"""
    Functional

`adjoint.functional` (spec/run-config.md §7.2): the `sum` or `mean` of one
variable over `dofs`, at the final time or at every output time after `t₀`.
"""
struct Functional
    reduction::Symbol
    dofs::Vector{Int}
    over::Symbol
end

phi(F::Functional, u) = F.reduction === :sum ? sum(u[j] for j in F.dofs) : sum(u[j] for j in F.dofs) / length(F.dofs)
function phi_gradient(F::Functional, N)
    g = zeros(N)
    w = F.reduction === :sum ? 1.0 : 1.0 / length(F.dofs)
    for j in F.dofs
        g[j] += w
    end
    return g
end

"""
    Run

A run of a schedule on a toy problem: the configuration, and after
[`forward!`](@ref) the checkpoints, the outputs and the statistics. Runs
with history also keep the tape and all macro-step boundaries (spec/tape.md §4).
"""
mutable struct Run
    prob::ToyProblem
    p::Vector{Float64}
    u0::Vector{Float64}
    root::Node
    leaves::Dict{String, LeafNode}
    tspan::Tuple{Float64, Float64}
    macro_dt::Float64
    bounds::Vector{Float64}           # macro-step boundaries t₀ … t_f
    reasons::Vector{String}
    output_times::Vector{Float64}     # sorted, each in (t₀, t_f]: exactly those listed (a listed t₀ dropped), t_f by default
    tstops::Vector{Float64}           # every tstop in (t₀, t_f]: the output times and the caller's (forcing epochs, spec/operator-interface.md §8.4.3)
    functional::Union{Nothing, Functional}
    wrt_u0::Bool
    wrt_p::Vector{Int}                # parameter indices differentiated
    bound_params::Vector{Int}
    # Filled by forward!
    controllers::Dict{String, ControllerState}
    tape::Tape
    checkpoints::Union{Vector{Checkpoint}, FileCheckpoints}
    outputs::Vector{Tuple{Float64, Vector{Float64}}}
    pending_outputs::Vector{Tuple{Float64, Vector{Float64}}}
    planned_output::Union{Nothing, PlannedOutput}
    output_reduction::Float64
    u::Vector{Float64}
    accepted::Int
    rejected::Int
    nf::Int
    retcode::String
    failure::String
    q::Float64                        # the integrated functional q(t_f) of a functional over time
    # `step.limits` (spec/run-config.md §5, D132): the macro steps are then
    # found as the run goes, from `bounds = [t₀]`; `nothing` under `step.dt`.
    limits::Any
    # `every` nodes (spec/run-config.md §4.9): the end of each one's last
    # firing, by node id, and its value at the start of each macro step (so a
    # macro step reruns or replays from its checkpoint alone).
    every_last::Dict{String, Float64}
    every_at::Vector{Dict{String, Float64}}
    # The parameters as maps with parameter targets leave them (D146); `nothing`
    # until one runs in a forward run, which then reads these instead of `p`.
    pcur::Union{Nothing, Vector{Float64}}
    # A plan's handed-on observeds' spans on `root` (spec/plan.md §6.14,
    # D262), or `nothing`.
    handed::Any
    # The data-fed parameters `forcing:` entries of `wrt` match (spec/adjoint.md
    # §6.3, D286), and the plan's `gradient_output` (spec/plan.md §7.6) when
    # their gradients go to Zarr stores, else `nothing`.
    wrt_forcing::Vector{String}
    gradient_output::Any
end

"""
    match_wrt(prob, bound, w) -> (kind, matched)

What the entry `w` of `adjoint.wrt` matches (spec/run-config.md §7.2): `:u0`;
`:params` or `:fields` with the indices of the parameters or field elements;
or `:forcing` with the names of the data-fed parameters. `bound` lists the
parameters `bind_dt` binds. An entry that matches nothing is refused.
"""
function match_wrt(prob, bound, w)
    if w == "u0"
        return :u0, Int[]
    elseif startswith(w, "params:")
        pat = w[8:end]
        # A gridded field's elements (`f[k]`, column-major, M4) are `fields:`'s.
        scal = [i for (i, n) in enumerate(prob.pnames) if !occursin('[', n)]
        sel = pat == "numeric" ? scal : [i for i in scal if occursin(_glob(pat), prob.pnames[i])]
        # A name refers to one parameter, refused when bound by bind_dt
        # (run-config §8 rule 11); a pattern skips bound ones and is
        # refused when it then matches nothing, as in the Rust implementation.
        is_pattern = pat == "numeric" || occursin('*', pat)
        !is_pattern && any(in(bound), sel) &&
            throw(ConfigError("wrt '$w' names a parameter bound by bind_dt, a constant of the frozen tape (run-config §8 rule 11, spec/adjoint.md §5.8)"))
        sel = setdiff(sel, bound)
        isempty(sel) && throw(ConfigError("wrt '$w' matches nothing"))
        return :params, sel
    elseif startswith(w, "fields:")
        # A gridded field (M4): its elements, which a planned problem
        # holds as parameters `f[i,j,…]` when it was built with the
        # field (plan_problem's `fields`).
        pat = _glob(w[8:end])
        sel = [i for (i, n) in enumerate(prob.pnames) if occursin('[', n) && occursin(pat, first(split(n, '[')))]
        isempty(sel) && throw(ConfigError("wrt '$w' matches no field of the problem (a planned problem holds a field when built with it)"))
        return :fields, sel
    elseif startswith(w, "forcing:")
        # Data-fed parameters (spec/adjoint.md §6.3, D286): those some
        # planned operator reads, differentiated per provider record.
        F = problem_forcing(prob)
        pat = _glob(w[9:end])
        sel = F === nothing ? String[] : [n for n in F.names if occursin(pat, n)]
        isempty(sel) && throw(ConfigError("wrt '$w' matches no data-fed parameter the run reads"))
        return :forcing, sel
    end
    throw(UnsupportedError("wrt '$w': only u0, params, fields and forcing are implemented in this stage"))
end

"""
The first firing time `phase + k·period` (`k ≥ 0`, each the binary64
product then sum) at or after `t`, of an `every` node.
"""
function next_firing(n::EveryNode, t::Float64)
    k = max(0, floor(Int, (t - n.phase) / n.period) - 1)
    while n.phase + k * n.period < t
        k += 1
    end
    return n.phase + k * n.period
end


# ---------------------------------------------------------------------------
# Step limits (spec/run-config.md §5, §4.8; D132)

"""
A `limits` list: each entry an observed's name or a `{"max": d}`'s `d`, and
`step.resolution`; for `step.limits`, `after`, the number of leading
children of the root sequence run before the limits are evaluated (D138),
0 for none.
"""
mutable struct LimitSpec
    entries::Vector{Any}
    resolution::Union{Nothing, Float64}
    after::Int
end

"""
`step.after` (spec/run-config.md §5, D138) and a subcycle's `after` (§4.8,
D182): the position of child `id` of `seq`, the root or the subcycle's child,
which must be a `sequence`, every child up to it a `solve` node. `what` names
the key in messages.
"""
function after_count(seq, id::String, what::String = "step.after")
    seq isa SequenceNode || throw(ConfigError("$what: $id needs a sequence"))
    j = findfirst(c -> c.id == id, seq.children)
    j === nothing && throw(ConfigError("$what: $id is not a child of the sequence"))
    for c in seq.children[1:j]
        # A leading node: a solve, or a map that binds no step size (D196).
        (c isa SolveNode || (c isa MapNode && isempty(c.bindings))) ||
            throw(ConfigError("$what: child $(c.id) of the sequence, at or before $id, is not a solve node or a map node without bind_dt"))
    end
    return j
end

"""A leading node's record (a solve's or a map's) with the step's Δ `dt`, which is known only after it ran (D182, D196); another record as it is."""
stamp_dt(r::TapeRecord, dt) = r
stamp_dt(r::MapRecord, dt) = MapRecord(r.path, r.t, dt, r.mask, r.eval_time)

"""The [`LimitSpec`](@ref) of a resolved `limits` list (`resolution` set by [`build_run`](@ref))."""
function limit_spec(list, prob::ToyProblem, what)
    entries = Any[]
    for l in list
        # An expression limit (D182) has the limit document of its name.
        l isa AbstractDict && haskey(l, "name") && (l = String(l["name"]))
        if l isa AbstractString
            haskey(prob.limits, l) ||
                throw(ConfigError("$what: step limit $l has no limit document; observed limits come from a plan (spec/plan.md §6.8)"))
            push!(entries, String(l))
        else
            push!(entries, parse_duration(l["max"], prob, "$what: limits max"))
        end
    end
    return LimitSpec(entries, nothing, 0)
end

"""
    limit_step(prob, L, u, p, t, τ, tail) -> (h, reason, isstop)

spec/run-config.md §5, "The step under limits, exactly": the smallest limit at
`(u, p, t)` (entries in written order, `<`), floored at the resolution, against
`τ − t`; the reason is the smallest entry's (its name, or `"max"`), or `tail`
(`"tstop"`, or `"remaining"` for a subcycle) when `τ` is closer; then the stop
rule of spec/methods.md §10. A NaN limit is `DtNaN`; a non-positive one, or a
step that is not a stop and does not advance `t` (`t + h == t`), is
`DtLessThanMin` (spec/methods.md §12).
"""
function limit_step(prob::ToyProblem, L::LimitSpec, u, p, t::Float64, τ::Float64, tail::String)
    best, src = limit_value(prob, L, u, p, t; tail)
    h, reason = best <= τ - t ? (best, src) : (τ - t, tail)
    h, isstop = stop_rule(t, h, τ)
    # A step too small to move the clock at `t` would never advance it.
    !isstop && t + h == t &&
        throw(RunFailure("DtLessThanMin", "step limit $reason gives h = $h, which does not advance t = $t"))
    return h, reason, isstop
end

"""
    limit_value(prob, L, u, p, t; tail = "") -> (value, reason)

The smallest limit of `L` at `(u, p, t)` (entries in written order, `<`),
floored at the resolution, and the entry that gave it (its name, or
`"max"`); `(Inf, tail)` with no entries. A NaN limit is `DtNaN`, a
non-positive one `DtLessThanMin`.
"""
function limit_value(prob::ToyProblem, L::LimitSpec, u, p, t::Float64; tail::String = "")
    best, src = Inf, tail
    # A state already in f64 is read as it is, not copied for each step.
    uf = eltype(u) === Float64 ? u : map(_f64, u)
    pf = eltype(p) === Float64 ? p : map(_f64, p)
    for e in L.entries
        v, s = e isa String ? (only(only(frozen_values(prob.limits[e], uf, pf, t))), e) : (Float64(e), "max")
        isnan(v) && throw(RunFailure("DtNaN", "step limit $s is NaN at t = $t"))
        v <= 0 && throw(RunFailure("DtLessThanMin", "step limit $s is $v at t = $t"))
        if v < best
            best, src = v, s
        end
    end
    if L.resolution !== nothing && isfinite(best)
        r = L.resolution
        best = max(r, r * floor(best / r))
    end
    return best, src
end

const _TOP_KEYS = Set(
    [
        "esm_integrator", "model", "operators", "schedule", "step", "partition", "precision",
        "adjoint", "output", "restart", "backend",
    ]
)

"""
    build_run(config; tspan, saveat=nothing, prob=toy_problem(config["model"]), p=prob.p, u0=prob.u0) -> Run

Build a run from a run config (a parsed JSON object). `tspan` and `saveat`
come from the conformance case (spec/toy-problems.md §2). Raises
[`UnsupportedError`](@ref) for constructs not implemented in this stage, and
[`ConfigError`](@ref) for invalid ones.
"""
function build_run(
        config::AbstractDict; tspan, saveat = nothing, prob::ToyProblem = toy_problem(config["model"]),
        p::AbstractVector = prob.p, u0::AbstractVector = prob.u0, tstops::AbstractVector = Float64[],
        partition::Union{Nothing, AbstractDict} = nothing, threads::Integer = 1, whole_state::Bool = false,
        planned_output::Union{Nothing, PlannedOutput} = nothing
    )
    for k in keys(config)
        k in _TOP_KEYS || throw(ConfigError("unknown top-level key '$k'"))
    end
    VersionNumber(config["esm_integrator"]) == SPEC_VERSION ||
        throw(ConfigError("run config is for spec $(config["esm_integrator"]); this implementation implements $SPEC_VERSION"))
    haskey(config, "operators") && throw(ConfigError("a toy problem defines its own operators; the run config must not"))
    for k in ("partition", "precision", "restart", "output")
        haskey(config, k) && throw(UnsupportedError("run-config key '$k' is not implemented in this stage"))
    end
    config["schedule"] == "auto" && throw(UnsupportedError("schedule \"auto\" needs the planner (M2)"))
    # run-config §7.5, D202: the Julia runtime steps on the host only.
    get(config, "backend", "host") == "host" ||
        throw(UnsupportedError("backend \"$(config["backend"])\" is not implemented in the Julia runtime (run-config §7.5)"))
    root = build_node(config["schedule"], prob, "root")
    nodes = allnodes(root)
    ids = [n.id for n in nodes]
    length(unique(ids)) == length(ids) || throw(ConfigError("duplicate node ids in the schedule"))
    leaves = Dict{String, LeafNode}(n.id => n for n in nodes if n isa LeafNode)
    # spec/partitioning.md §10.2: a scoped leaf's shards, lane capacity and
    # re-sharding from the plan's partition, by node id; threads are a
    # run-time option (§4, D99). `whole_state` is the tests' oracle of the
    # lane programs (§9.3).
    threads >= 1 || throw(ConfigError("threads = $threads: at least one executor thread"))
    for l in values(leaves)
        s = l.scope
        s === nothing && continue
        part = partition === nothing ? Dict{String, Any}() : partition
        s.nshards = max(Int(get(get(part, "shards", Dict()), l.id, 1)), 1)
        s.capacity = Int(get(get(part, "lanes", Dict()), l.id, DEFAULT_LANES))
        s.capacity >= 1 || throw(ConfigError("leaf $(l.id): lanes = $(s.capacity)"))
        r = get(get(part, "reshard", Dict()), l.id, "none")
        if r == "none"
            s.reshard_every = nothing
        else
            s.kind === :shard || throw(ConfigError("leaf $(l.id): reshard needs dt_scope shard (spec/partitioning.md §6.2)"))
            s.reshard_every = Int(r["every"])
            s.reshard_every >= 1 || throw(ConfigError("leaf $(l.id): reshard every $(s.reshard_every)"))
        end
        s.threads = Int(threads)
        s.whole_state = whole_state
    end
    # D239: a grouped subcycle's groups run on the same executor threads.
    for n in nodes
        n isa GroupedSubcycleNode && (n.threads = Int(threads))
    end

    step = get(config, "step", Dict{String, Any}())
    for k in keys(step)
        k in ("dt", "hit", "limits", "resolution", "hit_multiples", "after") || throw(UnsupportedError("step.$k is not implemented in this stage"))
    end
    # spec/run-config.md §5 (D132): limits, the resolution (which also
    # floors adaptive subcycles' substeps, §4.8), multiples as tstops.
    res = haskey(step, "resolution") ? parse_duration(step["resolution"], prob, "step.resolution") : nothing
    for n in nodes
        # A subcycle's own resolution, or none, else step.resolution (D142).
        n isa AdaptiveSubcycleNode && (n.limits.resolution = n.resolution === nothing ? res : n.resolution === :none ? nothing : n.resolution)
        if n isa GroupedSubcycleNode
            for L in n.limits
                L.resolution = n.resolution === nothing ? res : n.resolution === :none ? nothing : n.resolution
            end
        end
    end
    limits = nothing
    if haskey(step, "limits")
        haskey(step, "dt") && throw(ConfigError("step has both dt and limits"))
        limits = limit_spec(step["limits"], prob, "step")
        limits.resolution = res
        haskey(step, "after") && (limits.after = after_count(root, String(step["after"])))
    end
    haskey(step, "after") && limits === nothing && throw(ConfigError("step.after needs step.limits (spec/run-config.md §5)"))
    # A plan writes `hit` always, `[]` by default (spec/plan.md §7.3). Its
    # entries name tstop sources (spec/run-config.md §5). The output times
    # are always tstops here, so `output` asks for nothing more; the other
    # sources are not implemented.
    hit = get(step, "hit", Any[])
    (hit isa AbstractVector && all(h -> h isa AbstractString, hit)) ||
        throw(ConfigError("step.hit must be a list of tstop sources (forcing_refresh, output, restart, events), not $(repr(hit))"))
    for h in hit
        h in ("forcing_refresh", "output", "restart", "events") ||
            throw(ConfigError("step.hit: unknown tstop source '$h' (forcing_refresh, output, restart or events)"))
        h == "output" || h == "forcing_refresh" || throw(UnsupportedError("step.hit '$h' is not implemented in this stage"))
    end
    (haskey(step, "dt") || limits !== nothing) ||
        throw(UnsupportedError("a step without dt or limits (macro steps from the root leaf's accepted steps, D49) is not implemented in this stage"))
    dt = limits === nothing ? parse_duration(step["dt"], prob, "step.dt") : NaN
    t0, tf = Float64(tspan[1]), Float64(tspan[2])

    # Output times are exactly the listed ones, t_f alone by default; t_f is not
    # added to a list that omits it, and a listed t₀ adds nothing, since the
    # initial state is always reported (spec/run-config.md §7.3).
    saveat === nothing && planned_output !== nothing && (saveat = planned_output.times)
    outs = saveat === nothing ? [tf] : sort!(unique!(Float64[Float64(x) for x in saveat]))
    for τ in outs
        (t0 <= τ <= tf) || throw(ConfigError("output time $τ outside [$t0, $tf]"))
    end
    filter!(!=(t0), outs)
    # The forcing epochs of data the schedule's operators and step limits read
    # (spec/operator-interface.md §8.4.3) are tstops, however the run is
    # built: no step crosses one. They need forcing_refresh in step.hit, as
    # the planner requires (spec/plan.md §7.3). They and the caller's tstops
    # are tstops like the output times, and are not reported.
    epochs = reduce(vcat, (forcing_epochs(l.ops) for l in values(leaves)); init = Float64[])
    for n in nodes
        if n isa SplitNode
            append!(epochs, split_forcing_epochs(n))
        elseif n isa MapNode
            append!(epochs, forcing_epochs(n.op))
        end
    end
    for l in Iterators.flatten((values(prob.limits), values(prob.abstols)))
        append!(epochs, forcing_epochs(l))
    end
    sort!(unique!(epochs))
    filter!(x -> t0 < x <= tf, epochs)
    isempty(epochs) || "forcing_refresh" in hit || throw(
        ConfigError("an operator or step limit reads discrete data, so step.hit must list forcing_refresh: no step may cross a forcing refresh time (spec/operator-interface.md §8.4.3, spec/plan.md §7.3)")
    )
    stops = sort!(unique!(vcat(outs, epochs, Float64[Float64(x) for x in tstops if t0 < x <= tf])))
    # `hit_multiples` (spec/run-config.md §5): every multiple k·m of it from
    # model time zero in (t₀, t_f], each the binary64 product.
    if haskey(step, "hit_multiples")
        m = parse_duration(step["hit_multiples"], prob, "step.hit_multiples")
        k = floor(Int, t0 / m)
        while k * m <= tf
            k * m > t0 && push!(stops, k * m)
            k += 1
        end
        sort!(unique!(stops))
    end
    if limits !== nothing
        # The macro steps are found as the run goes (forward!); every tstop
        # is landed on, and t_f is the last.
        bounds, reasons = [t0], String[]
        stops = sort!(unique!(vcat(stops, tf)))
        # Under limits the firing times of `every` nodes are tstops
        # (spec/run-config.md §4.9, §5).
        for n in nodes
            n isa EveryNode || continue
            τ = next_firing(n, t0)
            while τ <= tf
                τ > t0 && push!(stops, τ)
                τ = next_firing(n, nextfloat(τ))
            end
        end
        sort!(unique!(stops))
    end
    root_substeps = root isa LeafNode && (root.dt === nothing || root.dt isa Float64)
    can_add_stops = limits !== nothing || root_substeps
    if planned_output !== nothing
        if haskey(config, "adjoint") && config["adjoint"]["functional"]["over"] == "saveat"
            append!(stops, planned_output.times)
            sort!(unique!(stops))
        end
        can_add_stops && (planned_output = merge_sink_stops!(stops, planned_output, tf))
    end
    if limits === nothing
        bounds, reasons = macro_bounds(t0, tf, dt, stops)
        if !root_substeps
            for τ in stops
                τ in bounds ||
                    throw(ConfigError("tstop $τ is not a multiple of step.dt = $dt, and the schedule root is not a leaf that substeps to land on it (run-config §4.2, §8 rule 9)"))
            end
            if planned_output !== nothing
                planned_output = merge_sink_stops!(bounds[2:end], planned_output, tf; allow_interior = false)
            end
        end
    end

    functional = nothing
    wrt_u0 = false
    wrt_p = Int[]
    wrt_forcing = String[]
    bound = Int[]
    for n in nodes
        (n isa LeafNode || n isa MapNode) || continue
        append!(bound, first.(n.bindings))
    end
    sort!(unique!(bound))
    if haskey(config, "adjoint")
        any(n -> n isa SplitNode, nodes) && throw(UnsupportedError("the adjoint of split_explicit is not implemented"))
        has_increments(nodes) && throw(UnsupportedError("the adjoint through uses_increment is not implemented"))
        adj = config["adjoint"]
        any(n -> n isa EveryNode, nodes) &&
            throw(UnsupportedError("the adjoint through an every node is not implemented in this stage"))
        for n in nodes
            if n isa SolveNode
                for op in n.ops
                    provides(op, :vjp_u) ||
                        throw(ConfigError("operator '$(opname(op))' of solve node $(n.id) does not provide vjp_u, which the adjoint needs"))
                end
            end
            n isa LeafNode && n.scope !== nothing && n.scope.kind === :cell && throw(
                UnsupportedError("leaf $(n.id): the adjoint of a dt_scope cell leaf is not implemented: its tape holds no steps (spec/partitioning.md §11)")
            )
            n isa LeafNode && n.scope !== nothing && any(name -> occursin('[', name), prob.pnames) && throw(
                UnsupportedError("leaf $(n.id): a dt_scope shard adjoint with gridded parameters is not implemented (spec/partitioning.md §11)")
            )
            # The frozen sum depends on each step's start state; its adjoint
            # is not implemented (D145).
            n isa LeafNode && has_frozen(n.ops) &&
                throw(UnsupportedError("leaf $(n.id) has frozen operators, whose adjoint is not implemented (D145)"))
        end
        # The reverse of a leaf that advances part of the model state carries
        # the other states' cotangents through unchanged, which is exact when
        # no operator of the leaf reads them (spec/operator-interface.md §1).
        # A leaf of planned operators that writes every DOF passes trivially.
        for n in nodes
            (n isa LeafNode && n.state !== nothing) || continue
            for op in n.ops.ops
                r = reads(op, prob.N)
                (r !== nothing && all(j -> n.state.loc[j] > 0, r)) ||
                    throw(UnsupportedError("leaf $(n.id): operator $(opname(op)) may read states the leaf does not advance; the adjoint of a leaf through its constants is not implemented (operator-interface.md §1)"))
            end
        end
        haskey(adj, "checkpoint") && throw(UnsupportedError("adjoint.checkpoint: pass checkpoint_dir to forward! to store checkpoints on disk"))
        functional = build_functional(adj["functional"], prob)
        if functional.over === :time
            # spec/adjoint.md §2.1: the auxiliary state q' = ψ(u) is integrated by
            # the last leaf of the schedule (D39). This stage implements the
            # single-leaf schedule, with Butcher-form explicit and Rosenbrock methods.
            haskey(adj["functional"], "integrate_in") && adj["functional"]["integrate_in"] != root.id &&
                throw(UnsupportedError("functional.integrate_in naming a leaf other than the root is not implemented in this stage"))
            root isa LeafNode ||
                throw(UnsupportedError("a functional over \"time\" is implemented for single-leaf schedules only in this stage"))
            # Linearized BackwardEuler uses this method too, with every term implicit.
            root.imex !== nothing &&
                throw(UnsupportedError("a functional over \"time\" on an IMEX Euler leaf is not implemented: spec/adjoint.md §2.1 does not say which part integrates q"))
            root.method isa ShuOsherERK &&
                throw(UnsupportedError("a functional over \"time\" on a Shu–Osher leaf ($(root.tab.name)) is not implemented in this stage"))
            w = functional.reduction === :sum ? 1.0 : 1.0 / length(functional.dofs)
            # ψ over the leaf's state vector, and its DOFs the leaf does not
            # advance: constants of the leaf, whose part of the integral is
            # w·uⱼ·(t₁ − t₀) per invocation (spec/operator-interface.md §1).
            ψdofs, ψN, held = functional.dofs, prob.N, Int[]
            if root.state !== nothing
                loc = root.state.loc
                ψdofs = [loc[j] for j in functional.dofs if loc[j] > 0]
                held = sort!([j for j in functional.dofs if loc[j] == 0])
                ψN = length(root.state.dofs)
            end
            root = with_integrand(root, Integrand(ψdofs, w, ψN; held))
            leaves = Dict{String, LeafNode}(root.id => root)
        end
        for w in adj["wrt"]
            kind, sel = match_wrt(prob, bound, w)
            if kind === :u0
                wrt_u0 = true
            else
                append!(kind === :forcing ? wrt_forcing : wrt_p, sel)
            end
        end
        sort!(unique!(wrt_p))
        sort!(unique!(wrt_forcing))
        isempty(wrt_forcing) || for n in nodes
            n isa LeafNode && n.scope !== nothing && throw(
                UnsupportedError("leaf $(n.id): a gradient with respect to forcing (adjoint.wrt \"forcing:\") is not implemented for a dt_scope shard leaf")
            )
        end
        # operator-interface.md §3: vjp_p is required when an adjoint is taken
        # with respect to p; a Rosenbrock adjoint needs hess_u, and hess_p with
        # respect to p, and ft_vjp_u, ft_vjp_p for operators that depend on t
        # when the method forms f_t (spec/adjoint.md §3). The leaves are checked
        # in schedule order, so that the refusal names the first operator
        # missing a call, whatever the order of the `leaves` Dict.
        in_order = [leaves[n.id] for n in nodes if haskey(leaves, n.id)]
        for leaf in in_order, op in leaf.ops.ops
            need = isempty(wrt_p) ? [:vjp_u] : [:vjp_u, :vjp_p]
            # hess_u is zero for an operator linear in u, and is not called
            # for it (operator-interface.md §3).
            # The linearized step's adjoint is a one-stage Rosenbrock adjoint (D43).
            linearized = leaf.method isa IMEXEulerMethod && leaf.method.linearized && (leaf.imex === nothing || op in leaf.imex[2].ops)
            timed = leaf.method isa RosenbrockMethod && leaf.method.uses_ft && depends_on_t(op)
            if linearized || leaf.method isa RosenbrockMethod
                linear_in_u(op) || push!(need, :hess_u)
                isempty(wrt_p) || push!(need, :hess_p)
            end
            if timed
                push!(need, :ft_vjp_u)
                isempty(wrt_p) || push!(need, :ft_vjp_p)
            end
            for call in need
                provides(op, call) ||
                    throw(ConfigError("operator '$(opname(op))' of leaf $(leaf.id) does not provide $call, which the adjoint needs"))
            end
            # D286: the forcing products mirror the parameter products for an
            # operator that reads a parameter of the forcing gradient.
            if !isempty(wrt_forcing)
                fneed = ["vjp_forcing"]
                (linearized || leaf.method isa RosenbrockMethod) && push!(fneed, "hess_forcing")
                timed && push!(fneed, "ft_vjp_forcing")
                k = missing_forcing_product(op, fneed, wrt_forcing)
                k === nothing || throw(
                    ConfigError("operator '$(opname(op))' of leaf $(leaf.id) reads a parameter of the forcing gradient and does not provide $k, which the adjoint needs")
                )
            end
            if !isempty(wrt_p)
                missing = missing_parameter_column(op, wrt_p)
                missing === nothing || throw(
                    ConfigError(
                        "operator '$(opname(op))' of leaf $(leaf.id): parameter '$(prob.pnames[missing])' is outside the plan's adjoint parameter axis"
                    )
                )
            end
        end
    end
    return Run(
        prob, collect(Float64, p), collect(Float64, u0), root, leaves, (t0, tf), dt, bounds, reasons, outs, stops,
        functional, wrt_u0, wrt_p, bound, Dict{String, ControllerState}(), Tape(), Checkpoint[],
        Tuple{Float64, Vector{Float64}}[], Tuple{Float64, Vector{Float64}}[], planned_output, 0.0,
        Float64[], 0, 0, 0, "Default", "", 0.0, limits,
        Dict{String, Float64}(), Dict{String, Float64}[], nothing,
        prob.handed === nothing ? nothing : handed_runtime(prob.handed[1], prob.handed[2], prob.handed[3], root),
        wrt_forcing, nothing
    )
end

_glob(pat) = Regex("^" * replace(pat, "." => "\\.", "*" => ".*") * "\$")

function build_functional(f::AbstractDict, prob::ToyProblem)
    red = haskey(f, "sum") ? :sum : :mean
    var = String(f[String(red)])
    over = Symbol(f["over"])
    dofs = copy(variable_dofs(prob, var))
    if haskey(f, "where") && haskey(prob.dims, var)
        # A planned array variable: its cells column-major over its index
        # sets; `where` keeps the cells inside each named set's range.
        sets = first.(prob.dims[var])
        L = last.(prob.dims[var])
        sel = Dict{Int, Tuple{Int, Int}}()
        for (set, r) in f["where"]
            d = findfirst(==(String(set)), sets)
            d === nothing && throw(ConfigError("functional variable $var has no index set '$set' (its sets: $(join(sets, ", ")))"))
            lo, hi = r isa Integer ? (r, r) : (r[1], r[2])
            (1 <= lo <= hi <= L[d]) || throw(ConfigError("where $set = $r is out of range"))
            sel[d] = (lo, hi)
        end
        keep = [all(d -> !haskey(sel, d) || sel[d][1] <= c[d] <= sel[d][2], eachindex(L)) for c in CartesianIndices(Tuple(L))]
        return Functional(red, dofs[vec(keep)], over)
    end
    if haskey(f, "where")
        for (set, sel) in f["where"]
            set == "cell" || throw(ConfigError("$(prob.name) has no index set '$set'"))
            lo, hi = sel isa Integer ? (sel, sel) : (sel[1], sel[2])
            (1 <= lo <= hi <= length(dofs)) || throw(ConfigError("where $set = $sel is out of range"))
            dofs = dofs[lo:hi]
        end
    end
    return Functional(red, dofs, over)
end

"""
    macro_bounds(t0, tf, dt, tstops=Float64[]) -> (bounds, reasons)

The macro-step boundaries under a fixed `step.dt` (spec/run-config.md §5,
"Fixed boundaries"): `t₀ + k·dt`, the last one `t_f` exactly, decided by the
stop rule of spec/methods.md §10. A boundary `b` strictly between `t₀` and
`t_f` with a tstop `τ` within the landing tolerance,
`|τ - b| ≤ 100 eps(max(|τ|, |b|))`, is `τ` exactly (the first such `τ` of the
sorted `tstops`); the next step's stop test starts from it. The reason is
`"step.dt"`, or `"tstop"` for a last step shortened to land on `t_f`.
"""
function macro_bounds(t0::Float64, tf::Float64, dt::Float64, tstops::AbstractVector{Float64} = Float64[])
    bounds = [t0]
    reasons = String[]
    k = 1
    while true
        ta = bounds[end]
        h, isstop = stop_rule(ta, dt, tf)
        if isstop
            push!(bounds, tf)
            push!(reasons, h < dt - 100 * eps(max(abs(ta), abs(tf))) ? "tstop" : "step.dt")
            break
        end
        b = t0 + k * dt
        i = findfirst(τ -> τ != tf && abs(τ - b) <= 100 * eps(max(abs(τ), abs(b))), tstops)
        push!(bounds, i === nothing ? b : tstops[i])
        push!(reasons, "step.dt")
        k += 1
    end
    return bounds, reasons
end

# ---------------------------------------------------------------------------
# Execution

"""Per-macro-step execution context: the macro index and Δ, occurrence counters, and the mode."""
mutable struct ExecCtx{M}
    k::Int
    Δmacro::Float64
    occ::Dict{String, Int}
    mode::M
    increment_params::Union{Nothing, AbstractVector}
    sample::Union{Nothing, Function}
    # A map cannot read a time before an enclosing every invocation started.
    min_map_time::Float64
end
ExecCtx(k, Δ, occ, mode, increments = nothing, sample = nothing) = ExecCtx(k, Δ, occ, mode, increments, sample, -Inf)

"""Forward mode: controllers on, records written to `tape`."""
struct ForwardMode
    tape::Tape
    controllers::Dict{String, ControllerState}
end

"""
Replay mode: step sequences and masks from `tape`, parameters `p` (any
element type); with `trace`, every leaf and map invocation is recorded for the
reverse pass (a leaf's entry also holds the per-step states of
[`leaf_replay`](@ref)); `visit(t, u)` is called after every replayed leaf step.
With `controllers`, by leaf id, an adaptive leaf's step sizes move with the
inputs ([`moving_leaf`](@ref), spec/adjoint.md §2.3).
"""
struct ReplayMode{P, V}
    tape::Tape
    p::P
    trace::Union{Nothing, Vector{Any}}
    visit::V
    qacc::Any        # a Ref accumulating the integrated functional q, or nothing
    controllers::Any # Dict{String, StepController{T}}, or nothing with the recorded step sizes held
end
ReplayMode(tape, p, trace, visit, qacc = nothing) = ReplayMode(tape, p, trace, visit, qacc, nothing)

function next_path!(ctx::ExecCtx, id::String)
    occ = get(ctx.occ, id, 0)
    ctx.occ[id] = occ + 1
    return invocation_path(ctx.k, id, occ)
end

_params(run::Run, ::ForwardMode) = run.pcur === nothing ? run.p : run.pcur
_params(run::Run, m::ReplayMode) = m.p
_params(run::Run, ctx::ExecCtx) = ctx.increment_params === nothing ? _params(run, ctx.mode) : ctx.increment_params
"""The forward run's current parameters for a checkpoint: a copy once a map has changed them (D146), else `nothing`."""
_pcopy(run::Run) = run.pcur === nothing ? nothing : copy(run.pcur)

"""The frozen tendency operators by owning schedule node."""
function frozen_operators(run, nodes = allnodes(run.root))
    result = Dict{String, Vector{FrozenTendency}}()
    for n in nodes
        leaf = n isa SplitNode ? n.slow : n
        leaf isa LeafNode || continue
        ops = FrozenTendency[f for f in leaf.ops.ops if f isa FrozenTendency]
        isempty(ops) || (result[n.id] = ops)
    end
    return result
end

split_frozen_operators(run) = frozen_operators(run, filter(n -> n isa SplitNode, allnodes(run.root)))

"""Each node's held frozen tendencies (D145), by id, for a checkpoint."""
frozen_checkpoint(run) = Dict{String, Vector{Any}}(
    id => Any[copy(f.held) for f in ops] for (id, ops) in frozen_operators(run)
)

"""Put back the held frozen tendencies saved at a checkpoint."""
function restore_frozen!(run, saved, operators = frozen_operators(run))
    for (id, fs) in operators, (k, f) in enumerate(fs)
        if haskey(saved, id)
            copyto!(f.held, saved[id][k])
        else
            fill!(f.held, nothing)
        end
        fill!(f.pending, nothing)
    end
    return nothing
end

"""An integration failure with its run retcode and diagnostic."""
struct RunFailure <: Exception
    retcode::String
    msg::String
    fixed_step::Bool
end
RunFailure(retcode, msg) = RunFailure(retcode, msg, false)

"""
    tape_record(tape, key, R, ta, tb) -> R

The tape's record `key` (an invocation path, or `"macro:<k>"`), checked to be
an `R` over the interval the schedule gives the invocation, `[ta, tb]`, with
`t` and `dt` bitwise equal to `ta` and `tb - ta`. Anything else is a
[`ReplayMismatchError`](@ref): the tape is not one of this run.
"""
function tape_record(tape::Tape, key::AbstractString, ::Type{R}, ta::Float64, tb::Float64) where {R <: TapeRecord}
    haskey(tape, key) || throw(ReplayMismatchError("the tape has no record $key"))
    rec = tape[key]
    rec isa R || throw(ReplayMismatchError("tape record $key is a $(nameof(typeof(rec))), the schedule needs a $(nameof(R))"))
    (rec.t == ta && rec.dt == tb - ta) ||
        throw(ReplayMismatchError("tape record $key has t = $(rec.t), dt = $(rec.dt); the schedule gives t = $ta, dt = $(tb - ta)"))
    return rec
end

function _stops(run::Run, node::LeafNode, ta, tb, isroot::Bool = node === run.root)
    stops = Float64[]
    if isroot
        for τ in run.tstops
            ta < τ < tb && push!(stops, τ)
        end
    end
    push!(stops, tb)
    return stops
end

"""The model state `u` with the leaf's state `x` scattered into its DOFs."""
function _scatter(S::LeafState, u, x)
    v = similar(u, promote_type(eltype(u), eltype(x)))
    return place!(copyto!(v, u), S.dofs, x)
end

function advance!(run::Run, ctx::ExecCtx, node::LeafNode, u, ta::Float64, tb::Float64)
    # An index-1 DAE starts every invocation from a consistent z (spec/methods.md §14.4).
    node.dae === nothing || (u = dae_initialize(run, ctx, node, u, ta))
    node.state === nothing && return _advance!(run, ctx, node, u, ta, tb)
    # A leaf advances its own state, the union of its operators' writes; every
    # other state is a constant of the leaf over its interval, read from the
    # model state at its start (spec/operator-interface.md §1, §8.2). The
    # leaf bound to that state is what a trace records, so the reverse pass
    # and the tangent checks see the same constants.
    S = node.state
    bound = with_background(node, u)
    mode = ctx.mode
    if mode isa ReplayMode
        # `outer` is bound once, so the closure calls the caller's visit (not
        # the one it is itself stored in).
        outer = mode.visit
        visit = outer === nothing ? nothing : (t, x) -> outer(t, _scatter(S, u, x))
        mode = ReplayMode(mode.tape, mode.p, mode.trace, visit, mode.qacc, mode.controllers)
    end
    sample = if ctx.sample === nothing || node !== run.root
        nothing
    else
        full = copy(u)
        (t, x) -> ctx.sample(t, place!(full, S.dofs, x))
    end
    sub = ExecCtx(ctx.k, ctx.Δmacro, ctx.occ, mode, ctx.increment_params, sample)
    n0 = length(run.pending_outputs)
    # The integrand's part over states the leaf does not advance, constant
    # over [ta, tb] (spec/adjoint.md §2.1), added to the invocation's q.
    ψ = node.ψ
    qheld = (ψ === nothing || isempty(ψ.held)) ? nothing : held_integral(ψ, u, tb - ta)
    # `bound` is a new node; whether the leaf is the root is the original's.
    x = _advance!(run, sub, bound, u[S.dofs], ta, tb, node === run.root; qheld, model = u)
    for i in (n0 + 1):length(run.pending_outputs)
        t, xi = run.pending_outputs[i]
        run.pending_outputs[i] = (t, _scatter(S, u, xi))
    end
    return place_targets(ctx, u, S.dofs, x)
end

function _advance!(
        run::Run, ctx::ExecCtx, given::LeafNode, u, ta::Float64, tb::Float64, isroot::Bool = given === run.root;
        qheld = nothing, model = u
    )
    path = next_path!(ctx, given.id)
    nb = filter(b -> b.second !== :leaf, given.bindings)
    params = _params(run, ctx)
    pinv = group_bound_params(ctx, given.id, params, nb, 0.0, tb - ta, ctx.Δmacro)
    node = with_tolerances(given, model, pinv, ta)
    stops = _stops(run, node, ta, tb, isroot)
    mode = ctx.mode
    end_value = needs_end_value(node, isroot)
    if node.scope !== nothing
        # spec/partitioning.md §2.3, §2.4: units with their own controllers.
        if !(mode isa ForwardMode)
            mode.controllers === nothing ||
                throw(UnsupportedError("leaf $(node.id): the tangents of moving steps are not implemented for a dt_scope shard leaf"))
            rec = tape_record(mode.tape, path, LeafRecord, ta, tb)
            units = recorded_shards(run, mode.tape, node.id, ctx.k, ctx.occ[node.id] - 1)
            keep = mode.trace !== nothing
            x, traces = scoped_replay(
                node, node.scope, u, model, pinv, rec, units, stops, run.prob.pnames, run.tspan;
                keep, visit = mode.visit, mode.qacc, qheld
            )
            keep && push!(mode.trace, (:shards, node, rec, copy(u), copy(model), units, stops, traces, run.prob.pnames, run.tspan))
            return x
        end
        out = scoped_forward(
            node, node.scope, collect(Float64, u), collect(Float64, model), pinv, ta, tb, path, ctx.Δmacro, stops, ctx.k,
            run.prob.pnames, run.tspan; sample = ctx.sample, end_value
        )
        push!(mode.tape, out.record)
        profile_count(node.id, :steps, out.record.accepted)
        profile_count(node.id, :rejected, out.record.rejected)
        if mode.tape === run.tape
            run.accepted += out.record.accepted
            run.rejected += out.record.rejected
            run.nf += out.nf
            run.q += qheld === nothing ? out.q : out.q + qheld
            out.record.retcode == "Success" && append!(run.pending_outputs, out.interior)
        end
        out.record.retcode == "Success" || throw(
            RunFailure(out.record.retcode, "leaf $(node.id) ($path) ended with $(out.record.retcode) at $(something(out.record.failed_unit, "a unit"))", !is_adaptive(node))
        )
        return out.u
    end
    if mode isa ForwardMode
        cs = get!(() -> ControllerState(node.tab.controller), mode.controllers, node.id)
        step_params = length(nb) < length(node.bindings) && group_owned(ctx) ?
            (h -> group_bound_params(ctx, node.id, params, node.bindings, h, tb - ta, ctx.Δmacro; step = true)) : nothing
        run_leaf() = _profile_in_leaf(node.id) do
            leaf_forward(node, cs, u, pinv, ta, tb, path, ctx.Δmacro, stops; sample = ctx.sample, end_value, step_params)
        end
        # D219: take the background entries the trial can change before
        # running the leaf. Parameter maps replace the unbound vector.
        out = if node.method isa RosenbrockMethod && (jac = get(task_local_storage(), :esi_jac_reuse, nothing)) !== nothing
            background = jac.writes === nothing ? model : model[jac.writes]
            task_local_storage(run_leaf, :esi_jac_leaf, (node.id, background, params))
        else
            run_leaf()
        end
        push!(mode.tape, out.record)
        profile_count(node.id, :steps, out.record.accepted)
        profile_count(node.id, :rejected, out.record.rejected)
        if mode.tape === run.tape
            run.accepted += out.record.accepted
            run.rejected += out.record.rejected
            run.nf += out.nf
            run.q += qheld === nothing ? out.q : out.q + qheld
            append!(run.pending_outputs, out.interior)
        end
        out.record.retcode == "Success" ||
            throw(RunFailure(out.record.retcode, "leaf $(node.id) ($path) ended with $(out.record.retcode)", !is_adaptive(node)))
        return out.u
    else
        rec = tape_record(mode.tape, path, LeafRecord, ta, tb)
        if mode.controllers !== nothing && is_adaptive(node)
            return moving_leaf(node, mode.controllers, u, pinv, rec, tb, path, ctx.Δmacro, stops; visit = mode.visit, end_value, qacc = mode.qacc, qheld)
        end
        mode.trace === nothing && return leaf_replay(node, u, pinv, rec, stops; visit = mode.visit, qacc = mode.qacc, qheld)
        # The per-step states the reverse pass needs are recorded on this replay.
        states = []
        push!(mode.trace, (:leaf, node, rec, copy(u), pinv, stops, states))
        return leaf_replay(node, u, pinv, rec, stops; states, visit = mode.visit, qacc = mode.qacc, qheld)
    end
end

"""
    apply_frozen(op, u, p, t, Δ, mask) -> u′

Apply a map with its recorded decisions (spec/adjoint.md §5.7). The map is
re-applied and its decisions checked against the record; a flip is an error,
since the frozen-tape map is then not the one recorded.
"""
function apply_frozen(op::AbstractMapOperator, u, p, t, Δ, mask)
    # A map that writes only some entries leaves the others as they were.
    out = copyto!(similar(u, promote_type(eltype(u), eltype(p))), u)
    m = Vector{Bool}(undef, length(mask))
    apply!(op, out, m, u, p, t, Δ)
    m == mask || throw(ReplayMismatchError("map $(opname(op)) took a different discrete decision on replay"))
    return out
end

function advance!(run::Run, ctx::ExecCtx, node::MapNode, u, ta::Float64, tb::Float64)
    path = next_path!(ctx, node.id)
    Δ = tb - ta
    p = group_bound_params(ctx, node.id, _params(run, ctx), node.bindings, Δ, Δ, ctx.Δmacro)
    mode = ctx.mode
    if mode isa ForwardMode
        t = max(ta, ctx.min_map_time)
        mask = Vector{Bool}(undef, mask_length(node.op, length(u)))
        # Entries the map does not write stay as they were; a group's map
        # writes into the state the group owns (D278).
        writes_params = !isempty(param_writes(node.op))
        # D146: both sets of targets read the pre-map state.
        out = writes_params ? copy(u) : node_output(ctx, u)
        apply!(node.op, out, mask, u, p, t, Δ)
        if writes_params
            pn = copy(_params(run, mode))
            apply_params!(node.op, pn, u, p, t, Δ)
            run.pcur = pn
        end
        # The interval boundary serves subcycle replay.
        push!(mode.tape, MapRecord(path, ta, Δ, mask, isequal(t, ta) ? nothing : t))
        return out
    else
        rec = tape_record(mode.tape, path, MapRecord, ta, tb)
        t = something(rec.eval_time, ta)
        mode.trace === nothing || push!(mode.trace, (:map, node, rec, copy(u), p, t))
        isempty(param_writes(node.op)) ||
            throw(UnsupportedError("map $(opname(node.op)): replaying a map with parameter targets is not implemented in Julia (D146)"))
        return apply_frozen(node.op, u, p, t, Δ, rec.mask)
    end
end

function advance_sequence!(run, ctx, node::SequenceNode, range, history, u, ta, tb, place = nothing)
    for i in range
        # A group's position in its child, those from `place` on (spec/partitioning.md §3.5).
        place === nothing || at_position!(place + i)
        child = node.children[i]
        # §6.14 (D262): the child inside its spans of handed-on values.
        if run.handed !== nothing
            u = with_handed_spans(run.handed, child.id, u, _params(run, ctx.mode), ta) do
                _advance_child!(run, ctx, node, i, history, u, ta, tb)
            end
            continue
        end
        u = _advance_child!(run, ctx, node, i, history, u, ta, tb)
    end
    return u
end

"""Child `i` of a sequence, with its increment captured into `history` when the sequence keeps any."""
function _advance_child!(run, ctx, node::SequenceNode, i, history, u, ta, tb)
    inc = node.increments
    child = node.children[i]
    inc === nothing && return advance_node!(run, ctx, child, u, ta, tb)
    before = u[inc.capture[i]]
    call = ctx
    if !isempty(inc.read[i])
        base = _params(run, ctx.mode)
        p = Vector{promote_type(eltype(base), eltype(u))}(base)
        for (j, source, slot) in inc.read[i]
            p[j] = history[source][slot]
        end
        call = ExecCtx(ctx.k, ctx.Δmacro, ctx.occ, ctx.mode, p, nothing, ctx.min_map_time)
    end
    u = advance_node!(run, call, child, u, ta, tb)
    push!(history, u[inc.capture[i]] .- before)
    return u
end

function advance!(run::Run, ctx::ExecCtx, node::SequenceNode, u, ta::Float64, tb::Float64)
    return advance_sequence!(run, ctx, node, eachindex(node.children), Vector{eltype(u)}[], u, ta, tb)
end

function advance!(run::Run, ctx::ExecCtx, node::StrangNode, u, ta::Float64, tb::Float64)
    tm = ta + (tb - ta) / 2
    n = length(node.children)
    for i in 1:(n - 1)
        u = advance_node!(run, ctx, node.children[i], u, ta, tm)
    end
    u = advance_node!(run, ctx, node.children[n], u, ta, tb)
    for i in (n - 1):-1:1
        u = advance_node!(run, ctx, node.children[i], u, tm, tb)
    end
    return u
end

function advance!(run::Run, ctx::ExecCtx, node::EveryNode, u, ta::Float64, tb::Float64)
    next_firing(node, ta) < tb || return u
    a = get(run.every_last, node.id, run.tspan[1])
    child_ctx = ExecCtx(ctx.k, ctx.Δmacro, ctx.occ, ctx.mode, ctx.increment_params, ctx.sample, max(ctx.min_map_time, ta))
    u = advance_node!(run, child_ctx, node.child, u, a, tb)
    run.every_last[node.id] = tb
    return u
end

function advance!(run::Run, ctx::ExecCtx, node::AdaptiveSubcycleNode, u, ta::Float64, tb::Float64)
    return with_kept_chords(kept -> _advance_limited!(run, ctx, node, u, ta, tb, kept), node.keep_chords)
end

function _advance_limited!(run::Run, ctx::ExecCtx, node::AdaptiveSubcycleNode, u, ta::Float64, tb::Float64, kept)
    path = next_path!(ctx, node.id)
    p = _params(run, ctx.mode)
    a, n = ta, 0
    mode = ctx.mode
    recorded = mode isa ReplayMode && node.after > 0 ? tape_record(mode.tape, path, SubcycleRecord, ta, tb) : nothing
    while a != tb
        if node.after > 0
            # D182: the leading solves at the substep's start, then the limits
            # on the state they leave; their records carry the substep's Δ.
            seq = node.child
            history = Vector{eltype(u)}[]
            if mode isa ForwardMode
                n0 = length(ctx.mode.tape.records)
                u = advance_sequence!(run, ctx, seq, 1:node.after, history, u, a, a)
                handed_before_limits!(run.handed, seq, node.after, u, _params(run, ctx.mode), a)
                h, _, isstop = limit_step(run.prob, node.limits, u, _params(run, ctx.mode), a, tb, "remaining")
                b = isstop ? tb : a + h
                for i in (n0 + 1):length(ctx.mode.tape.records)
                    r = ctx.mode.tape.records[i]
                    ctx.mode.tape.records[i] = stamp_dt(r, b - a)
                end
            else
                n < recorded.n || throw(ReplayMismatchError("subcycle $path ended early on the tape"))
                if n + 1 == recorded.n
                    b = tb
                else
                    # The next leading solve carries the exact boundary. Adding
                    # the current solve's dt can lose it to floating-point rounding.
                    s1 = seq.children[1].id
                    next = invocation_path(ctx.k, s1, get(ctx.occ, s1, 0) + 1)
                    haskey(mode.tape, next) || throw(ReplayMismatchError("the tape has no record $next"))
                    r = mode.tape[next]
                    (r isa Union{SolveRecord, MapRecord} && a < r.t < tb) ||
                        throw(ReplayMismatchError("the tape record $next is not a solve or map at the next substep boundary"))
                    b = r.t
                end
                u = advance_sequence!(run, ctx, seq, 1:node.after, history, u, a, b)
            end
            u = advance_sequence!(run, ctx, seq, (node.after + 1):length(seq.children), history, u, a, b)
            accept_chords!(kept)
            a, n = b, n + 1
            continue
        end
        handed_before_limits!(run.handed, node.child, 0, u, p, a)
        h, _, isstop = limit_step(run.prob, node.limits, u, p, a, tb, "remaining")
        b = isstop ? tb : a + h
        u = advance_node!(run, ctx, node.child, u, a, b)
        accept_chords!(kept)
        a, n = b, n + 1
    end
    if mode isa ForwardMode
        push!(mode.tape, SubcycleRecord(path, ta, tb - ta, n))
    else
        rec = recorded === nothing ? tape_record(mode.tape, path, SubcycleRecord, ta, tb) : recorded
        rec.n == n || throw(ReplayMismatchError("subcycle $path: tape has $(rec.n) substeps, the replay $n"))
    end
    return u
end

function advance!(run::Run, ctx::ExecCtx, node::SubcycleNode, u, ta::Float64, tb::Float64)
    path = next_path!(ctx, node.id)
    δ = (tb - ta) / node.n
    u = with_kept_chords(node.keep_chords) do kept
        x = u
        for i in 0:(node.n - 1)
            a = ta + i * δ
            b = i == node.n - 1 ? tb : ta + (i + 1) * δ
            x = advance_node!(run, ctx, node.child, x, a, b)
            accept_chords!(kept)
        end
        x
    end
    mode = ctx.mode
    if mode isa ForwardMode
        push!(mode.tape, SubcycleRecord(path, ta, tb - ta, node.n))
    else
        rec = tape_record(mode.tape, path, SubcycleRecord, ta, tb)
        rec.n == node.n || throw(ReplayMismatchError("subcycle $path: tape has $(rec.n) substeps, schedule $(node.n)"))
    end
    return u
end

"""
    forward!(run; history=false, checkpoint_dir=nothing) -> run

Run the schedule forward over the case's interval with every leaf's
controller on, recording the outputs and step counts. Adjoint runs, or runs
with `history=true`, keep the tape and a checkpoint at every macro-step
boundary. Other runs keep just the initial and final checkpoints.
A non-success return code from any leaf ends the run with that code
(spec/methods.md §12), stored in `run.retcode` and `run.failure`.

Pass `checkpoint_dir` to enable history and store its checkpoints in a unique
temporary file in that directory. Indexed reads load one checkpoint at a time.
The directory must exist and remain available while using the run. Julia
removes the temporary file on normal process exit. Each solve uses a new file.
An error writing the file throws and marks the run unsuccessful.
"""
function forward!(run::Run; history::Bool = false, checkpoint_dir::Union{Nothing, AbstractString} = nothing)
    return try
        check_initial_state(run.prob, run.u0)
        checkpoint_dir === nothing && return _forward!(run, Checkpoint[], nothing, history || run.functional !== nothing)
        path, io = mktemp(abspath(checkpoint_dir))
        try
            return _forward!(run, FileCheckpoints(path, Int64[]), io, true)
        finally
            close(io)
        end
    catch err
        run.retcode = "Failure"
        run.failure = sprint(showerror, err)
        empty!(run.pending_outputs)
        rethrow()
    end
end

# Reject D229 placeholders unless a solve supplies the algebraic unknown.
function check_initial_state(prob::ToyProblem, u)
    for (name, dofs) in prob.variables
        for i in dofs
            if isnan(prob.u0[i]) && isnan(u[i]) && !any(info -> i in info.dofs, values(prob.algebraic))
                throw(ConfigError("no starting value for $name (D229): supply it in the run's initial state"))
            end
        end
    end
    return nothing
end

function record_output!(run, streams, stream_only, t, u)
    stream_sample!(streams, t, u)
    i = searchsortedfirst(run.output_times, t)
    memory_time = i <= length(run.output_times) && run.output_times[i] == t
    if run.planned_output !== nothing && run.functional !== nothing && run.functional.over === :saveat
        obs = run.planned_output.times
        j = searchsortedfirst(obs, t)
        j <= length(obs) && obs[j] == t && (run.output_reduction += phi(run.functional, u))
    end
    if stream_only
        t == run.tspan[2] && push!(run.outputs, (t, copy(u)))
    elseif memory_time
        push!(run.outputs, (t, copy(u)))
    end
    return nothing
end

function drain_output!(run, streams, stream_only)
    for (t, u) in run.pending_outputs
        record_output!(run, streams, stream_only, t, u)
    end
    empty!(run.pending_outputs)
    return nothing
end

function _forward!(run::Run, checkpoints, io, keep_history)
    return _profile_forward(run) do
        with_run_arrays(run_arrays(run)) do
            _forward_run!(run, checkpoints, io, keep_history)
        end
    end
end

"""
A forward run's identity for its array parameters (D261): a new id, and the
elements of `p` an increment feeds (`uses_increment`), the only changeable
parameters (spec/plan.md §6.12) that can belong to an array parameter.
"""
function run_arrays(run::Run)
    n = length(run.p)
    last_changeable = Int[]
    for node in allnodes(run.root)
        node isa SequenceNode && node.increments !== nothing || continue
        for reads in node.increments.read, (j, _, _) in reads
            1 <= j <= n || continue
            isempty(last_changeable) && (last_changeable = zeros(Int, n))
            last_changeable[j] = j
        end
    end
    accumulate!(max, last_changeable, last_changeable)
    return RunArrays(_next_param_id(), last_changeable)
end

function _forward_run!(run::Run, checkpoints, io, keep_history)
    streams = open_streams(run.planned_output, run.tspan[1])
    stream_only = run.planned_output !== nothing && run.planned_output.stream_only
    stream_sample!(streams, run.tspan[1], run.u0)
    sample = run.planned_output === nothing ? nothing :
        (t, u) -> record_output!(run, streams, stream_only, t, u)
    empty!(run.pending_outputs)
    run.output_reduction = 0.0
    run.pcur = nothing
    restore_frozen!(run, Dict(), split_frozen_operators(run))
    run.controllers = Dict{String, ControllerState}(id => ControllerState(l.tab.controller) for (id, l) in run.leaves)
    for n in allnodes(run.root)
        n isa GroupedSubcycleNode || continue
        for (child, controllers) in zip(n.children, n.controllers)
            empty!(controllers)
            restore_frozen!(run, Dict(), frozen_operators(run, allnodes(child)))
        end
    end
    run.tape = Tape()
    # D286: a forcing gradient's epochs, before the first invocation.
    isempty(run.wrt_forcing) || record_forcing_epochs!(run.tape, run)
    run.checkpoints = checkpoints
    run.outputs = [(run.tspan[1], copy(run.u0))]
    run.accepted = run.rejected = run.nf = 0
    run.q = 0.0
    u = copy(run.u0)
    mode = ForwardMode(run.tape, run.controllers)
    for l in values(run.leaves)
        l.scope === nothing || reset!(l.scope)
    end
    if run.limits !== nothing
        # Under step.limits the macro steps are found from the state (D132).
        resize!(run.bounds, 1)
        empty!(run.reasons)
    end
    empty!(run.every_last)
    empty!(run.every_at)
    function checkpoint!(k, t, state)
        ctrls = Dict(id => copy(c) for (id, c) in run.controllers)
        cp = Checkpoint(k, t, copy(state), ctrls, scope_checkpoint(run), _pcopy(run), frozen_checkpoint(run))
        return save_checkpoint!(checkpoints, io, cp)
    end
    try
        k = 0
        ta = run.tspan[1]
        keep_history || checkpoint!(k, ta, u)
        while true
            if run.limits === nothing
                k + 2 > length(run.bounds) && break
            else
                ta == run.tspan[2] && break
            end
            if keep_history
                push!(run.every_at, copy(run.every_last))
                checkpoint!(k, ta, u)
            end
            _profile_macro_step()
            lead = run.limits === nothing ? 0 : run.limits.after
            # Time the whole root invocation when step.after runs its children directly.
            layout = lead > 0 ? _profile_context() : nothing
            root_profiled = layout === nothing ? nothing : _profile_node_start(layout, run.root.id)
            local tb, reason
            # D261: the macro step's parameter vector is the scope's; nothing
            # writes into it while the step runs.
            scope_prev = enter_step_scope!(_params(run, mode))
            try
                if run.limits !== nothing
                    if lead > 0
                        # step.after (D138): the leading solve nodes run first,
                        # at ta, and the limits are evaluated on their result.
                        ctx = ExecCtx(k, NaN, Dict{String, Int}(), mode)
                        n0 = length(run.tape.records)
                        history = Vector{eltype(u)}[]
                        u = advance_sequence!(run, ctx, run.root, 1:lead, history, u, ta, ta)
                    end
                    τ = next_stop(run.tstops, ta)
                    # The parameters as maps have left them (D146), as Rust's limits read.
                    h, reason, isstop = limit_step(run.prob, run.limits, u, _params(run, mode), ta, τ, "tstop")
                    tb = isstop ? τ : ta + h
                    if keep_history
                        push!(run.bounds, tb)
                        push!(run.reasons, reason)
                    end
                    if lead > 0
                        # The leading nodes' records carry the macro step's Δ.
                        for i in (n0 + 1):length(run.tape.records)
                            r = run.tape.records[i]
                            run.tape.records[i] = stamp_dt(r, tb - ta)
                        end
                    end
                else
                    tb = run.bounds[k + 2]
                    reason = run.reasons[k + 1]
                end
                if lead == 0
                    ctx = ExecCtx(k, tb - ta, Dict{String, Int}(), mode, nothing, sample)
                    u = advance_node!(run, ctx, run.root, u, ta, tb)
                else
                    ctx.Δmacro = tb - ta
                    u = advance_sequence!(run, ctx, run.root, (lead + 1):length(run.root.children), history, u, ta, tb)
                end
            finally
                leave_step_scope!(scope_prev)
                root_profiled === nothing || _profile_node_stop(layout, run.root.id, root_profiled)
            end
            keep_history && push!(run.tape, MacroRecord(string(k), ta, tb - ta, reason))
            drain_output!(run, streams, stream_only)
            record_output!(run, streams, stream_only, tb, u)
            if !keep_history
                empty!(run.tape.records)
                empty!(run.tape.index)
            end
            k += 1
            ta = tb
        end
        if !keep_history && run.limits !== nothing && k > 0
            push!(run.bounds, ta)
        end
        (keep_history || k > 0) && checkpoint!(k, ta, u)
        close_streams!(streams, run.tspan[2])
        run.retcode = "Success"
        run.failure = ""
    catch e
        e isa RunFailure || rethrow()
        if !keep_history
            empty!(run.tape.records)
            empty!(run.tape.index)
        end
        drain_output!(run, streams, stream_only)
        run.retcode = e.retcode
        run.failure = e.msg
    end
    sort!(run.outputs; by = first)
    run.u = u
    return run
end

"""
A checkpoint's part for the scoped leaves (spec/partitioning.md §11): per
leaf id, [`scope_saved`](@ref): each unit's controller state and, under
`shard`, the composition and the re-sharding signal summed so far.
"""
function scope_checkpoint(run::Run)
    out = Dict{String, Any}()
    for (id, l) in run.leaves
        s = l.scope
        s === nothing && continue
        out[id] = scope_saved(s)
    end
    return out
end

"""A replay from the tape: refused for a run with a `dt_scope: cell` leaf, whose tape holds no steps (spec/partitioning.md §11)."""
function check_unscoped(run::Run)
    for (id, l) in run.leaves
        l.scope === nothing || l.scope.kind === :shard || throw(
            UnsupportedError("leaf $id: a dt_scope cell leaf cannot be replayed: its tape holds no steps (spec/partitioning.md §11)")
        )
    end
    return nothing
end

"""
    rerun_macro(run, k) -> (u, tape)

Re-run macro step `k` forward from its checkpoint with the controllers on
(restored from the checkpoint), into a fresh tape. Under D10 this reproduces
the original step sequence and end state bitwise (spec/adjoint.md §7.4).

A `dt_scope` `cell` or `shard` leaf resumes from the checkpoint's part for it
([`scope_saved`](@ref), [`restore!`](@ref)): each unit's controller state
and, under `shard`, the composition and the re-sharding signal, so the rerun
re-shards exactly as the run did (spec/partitioning.md §6.2, §11). The run's
own scope states are put back afterwards.
"""
function rerun_macro(run::Run, k::Integer)
    checkbounds(Bool, run.reasons, k + 1) || throw(ReplayMismatchError("no recorded boundary for macro step $k"))
    cp = get(run.checkpoints, k + 1, nothing)
    (cp === nothing || cp.index != k) && throw(ReplayMismatchError("no checkpoint for macro step $k; use forward!(run; history=true)"))
    ctrls = Dict(id => copy(c) for (id, c) in cp.controllers)
    tape = Tape()
    ta, tb = run.bounds[k + 1], run.bounds[k + 2]
    run.every_last = isempty(run.every_at) ? Dict{String, Float64}() : copy(run.every_at[k + 1])
    ctx = ExecCtx(k, tb - ta, Dict{String, Int}(), ForwardMode(tape, ctrls))
    held = scope_checkpoint(run)
    for (id, saved) in cp.units
        restore!(run.leaves[id].scope, saved)
    end
    # The parameters as maps had left them at the checkpoint (D146), and the
    # held frozen tendencies (D145).
    pend = run.pcur
    run.pcur = cp.p === nothing ? nothing : copy(cp.p)
    fend = frozen_checkpoint(run)
    restore_frozen!(run, cp.frozen)
    u = try
        advance_node!(run, ctx, run.root, copy(cp.u), ta, tb)
    finally
        run.pcur = pend
        restore_frozen!(run, fend)
        for (id, saved) in held
            restore!(run.leaves[id].scope, saved)
        end
    end
    push!(tape, MacroRecord(string(k), ta, tb - ta, run.reasons[k + 1]))
    return u, tape, ctrls
end

"""
    replay_macro(run, k, u, p; tape=run.tape, trace=nothing, visit=nothing) -> u

Replay macro step `k` from state `u` with parameters `p` (any element types)
using the tape's step sequences and masks (spec/tape.md §3). The tape's macro
record `k` must have the run's boundaries, `t` and `dt` bitwise.
"""
function replay_macro(run::Run, k::Integer, u, p; tape::Tape = run.tape, trace = nothing, visit = nothing, qacc = nothing, split_history = true, controllers = nothing)
    return task_local_storage(:esi_profile_layout, nothing) do
        _replay_macro(run, k, u, p, tape, trace, visit, qacc, split_history, controllers)
    end
end

function _replay_macro(run, k, u, p, tape, trace, visit, qacc, split_history, controllers)
    isempty(tape.records) && throw(ReplayMismatchError("replaying a macro step requires a recorded tape"))
    check_unscoped(run)
    ta, tb = run.bounds[k + 1], run.bounds[k + 2]
    tape_record(tape, "macro:$k", MacroRecord, ta, tb)
    isempty(run.every_at) || (run.every_last = copy(run.every_at[k + 1]))
    ctx = ExecCtx(k, tb - ta, Dict{String, Int}(), ReplayMode(tape, p, trace, visit, qacc, controllers))
    if split_history
        frozen = split_frozen_operators(run)
        if !isempty(frozen)
            finish = frozen_checkpoint(run)
            restore_frozen!(run, run.checkpoints[k + 1].frozen, frozen)
            try
                return advance_node!(run, ctx, run.root, u, ta, tb)
            finally
                restore_frozen!(run, finish, frozen)
            end
        end
    end
    return advance_node!(run, ctx, run.root, u, ta, tb)
end

"""
    replay(run, u0=run.u0, p=run.p; tape=run.tape, moving=false) -> (u_final, outputs, q)

Replay the whole run on the frozen tape (spec/adjoint.md §2.2), generic over
the element types of `u0` and `p`. `outputs` holds the state at every output
time, in order; `q` is the integrated functional of a functional over time
(`nothing` otherwise). With `moving`, the adaptive leaves' step sizes carry
the tangents of `u0` and `p` (spec/adjoint.md §2.3, `dt_tangents = true`).
"""
function replay(run::Run, u0 = run.u0, p = run.p; tape::Tape = run.tape, moving::Bool = false)
    _, u, outputs, q = replay_with_start(run, u0, p; tape, moving)
    return u, outputs, q
end

function replay_with_start(run::Run, u0, p; tape::Tape = run.tape, moving::Bool = false)
    check_initial_state(run.prob, u0)
    K = length(run.bounds) - 1
    if isempty(tape.records) && (K > 0 || run.tspan[1] != run.tspan[2])
        throw(ReplayMismatchError("replay requires a recorded tape"))
    end
    T = promote_type(eltype(u0), eltype(p))
    # spec/adjoint.md §6.2 (D287): from the plan's `ic` equations, the
    # initial state moves with the parameters and data they read.
    start = initial_tangent(run, u0, p)
    u = convert(Vector{T}, copy(start))
    pp = convert(Vector{T}, copy(p))
    controllers = moving ? Dict{String, StepController{T}}() : nothing
    outputs = Tuple{Float64, Vector{T}}[]
    times = run.output_times
    if run.planned_output !== nothing && run.functional !== nothing && run.functional.over === :saveat
        times = sort!(unique!(vcat(times, run.planned_output.times)))
    end
    visit = (t, x) -> (t in times && !(t in run.bounds) && push!(outputs, (t, copy(x))))
    haskey(tape, "macro:$K") && throw(ReplayMismatchError("the tape has more than the run's $K macro steps"))
    timefun = run.functional !== nothing && run.functional.over === :time
    qacc = timefun ? Ref{Any}(zero(T)) : nothing
    frozen = split_frozen_operators(run)
    finish = isempty(frozen) ? nothing : frozen_checkpoint(run)
    restore_frozen!(run, Dict(), frozen)
    # An external tape can replay a run that kept no per-macro firing state.
    every_last = run.every_last
    run.every_last = Dict{String, Float64}()
    try
        for k in 0:(K - 1)
            u = replay_macro(run, k, u, pp; tape, visit, qacc, split_history = false, controllers)
            tb = run.bounds[k + 2]
            tb in times && push!(outputs, (tb, copy(u)))
        end
    finally
        run.every_last = every_last
        finish === nothing || restore_frozen!(run, finish, frozen)
    end
    sort!(outputs; by = first)
    return start, u, outputs, (timefun ? qacc[] : nothing)
end

"""
    functional_value(run, u, outputs, q=run.q) -> J

The functional `J` of a run (spec/adjoint.md §2.1) from its end state `u`,
its `outputs` (`(t, u)` pairs; a pair at `t₀` adds nothing), and for a
functional over time the integrated auxiliary state `q`.
"""
function functional_value(run::Run, u, outputs, q = run.q)
    F = run.functional
    F === nothing && error("the run config has no adjoint.functional")
    if F.over === :time
        return q
    elseif F.over === :final
        return phi(F, u)
    elseif run.planned_output !== nothing
        outputs === run.outputs && return run.output_reduction
        return sum(phi(F, u) for (t, u) in outputs if t in run.planned_output.times)
    else
        return sum(phi(F, u) for (t, u) in outputs if t > run.tspan[1])
    end
end
