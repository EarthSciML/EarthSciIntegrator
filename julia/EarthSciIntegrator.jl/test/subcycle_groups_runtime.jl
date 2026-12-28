# Subcycles with group or tolerance (D196; spec/run-config.md §4.8,
# spec/methods.md §18) on toy_subcycle_groups (spec/toy-problems.md §1.16):
# each cell's result against a serial run of a one-cell model with that
# cell's parameters.

using EarthSciIntegrator
using Test
using JSON
@isdefined(REPO) || include("paths.jl")

const SG = EarthSciIntegrator
const SG_FIX = joinpath(PFIX, "toy_subcycle_groups")
const SG_C = [0.25, 2.0]
const SG_S = [1.0, 40.0]

"""Write a run config and its model together in a temporary directory."""
function _sg_inputs(config, model)
    dir = mktempdir()
    write(joinpath(dir, "model.esm"), JSON.json(model))
    c = deepcopy(config)
    c["model"] = "model.esm"
    rc = joinpath(dir, "run.json")
    write(rc, JSON.json(c))
    return rc
end

"""Plan and run `config` on `model` and retain the tape."""
function _sg_run(config, model)
    rc = _sg_inputs(config, model)
    dir = dirname(rc)
    out = joinpath(dir, "plan")
    mkpath(out)
    SG.write_plan(SG.plan(rc), out)
    run, pp = SG.build_plan_run(out)
    SG.forward!(run; history = true)
    return run, pp
end

_sg_model() = JSON.parsefile(joinpath(SG_FIX, JSON.parsefile(joinpath(SG_FIX, "limits.run.json"))["model"]))

"""The model with one cell, of cell `g`'s parameters."""
function _sg_cell_model(g)
    m = _sg_model()
    m["index_sets"]["cell"]["size"] = 1
    v = m["models"]["Box"]["variables"]
    v["c"]["default"] = [SG_C[g]]
    v["s"]["default"] = [SG_S[g]]
    return m
end

"""The subcycle node of a run config (the first child of the root sequence)."""
_sg_subcycle(c) = c["schedule"]["sequence"][1]

"""Variable `x`'s values in the final state."""
function _sg_values(run, pp, x)
    o, e = pp.layout.offset[x], prod(pp.layout.extents[x])
    return run.u[(o + 1):(o + e)]
end

"""The subcycle records of the tape, in order."""
_sg_records(run) = [r for r in run.tape.records if r isa SG.SubcycleRecord]

struct SGReadState{T} <: AbstractVector{T}
    values::Vector{T}
    reads::Vector{Int}
end
Base.size(u::SGReadState) = size(u.values)
function Base.getindex(u::SGReadState, j::Int)
    push!(u.reads, j)
    return u.values[j]
end

@testset "planned map targets are visited once across groups" begin
    F = SG.FrozenDocs(String[], nothing, nothing, 0, Int[], [[11, 12, 13, 14], [15], [16]], NTuple{3, Int}[])
    op = SG.PlannedMap("map", F, [[1, 2, 3, 4], Int[], [3, 2]], [(2, 1)])
    keeps = [[2, 4], [1], Int[]]
    group_of = SGReadState([2, 1, 0, 1], Int[])
    expected = [[(2, 12), (4, 14), (2, 16)], [(1, 11)], Tuple{Int, Int}[]]
    @test SG.group_map_writes(op, group_of, length(keeps)) == expected
    @test group_of.reads == [1, 2, 3, 4, 3, 2]
    maps = SG.restrict_maps(Dict("map" => op), keeps)
    @test [m["map"].writes for m in maps] == expected
end

@testset "a scoped limit reads only its group's model DOFs" begin
    state = Dict("type" => "unknown", "shape" => ["cell"], "default" => 0.0)
    rate(name, rhs) = Dict("lhs" => Dict("op" => "D", "args" => [name], "wrt" => "t"), "rhs" => rhs)
    doc = Dict(
        "esm" => "2.4.0", "metadata" => Dict("name" => "group-limit"),
        "index_sets" => Dict("cell" => Dict("kind" => "interval", "size" => 2)),
        "models" => Dict(
            "Z" => Dict("variables" => Dict("x" => state), "equations" => [rate("Z.x", 0.0)]),
            "FrozenEval" => Dict("variables" => Dict("frozen_1" => state), "equations" => [rate("FrozenEval.frozen_1", "Z.x")])
        )
    )
    raw = SG.build_plan_document("limit.esm", "limit", (0.0, 1.0); builds = SG.PassBuilds(), json = JSON.json(doc))
    layout = SG.canonical_layout(raw; skip = ["FrozenEval.frozen_1"])
    F = SG.observed_eval("limit", "limit", raw, layout, String[])
    g = SG.GroupLimit(F, 2, 2)
    u = SGReadState([2.0, 3.0], Int[])
    @test F.tolf == [3, 4]
    scope = SG.GroupCells(SG.CellPrograms(["cell"]), reshape(Int32[2], 1, 1))
    @test task_local_storage(:esi_group_cells, scope) do
        gcp = SG.group_cell_program(F.resid)
        @test gcp !== nothing
        # A group evaluates its one cell: its lane program is one lane wide.
        @test gcp.shared.cp.lanes.C == 1
        SG.frozen_values(g, u, Float64[], 0.0) == [[3.0]]
    end
    @test u.reads == [2]
    empty!(u.reads)
    @test SG.frozen_values(g, u, Float64[], 0.0) == [[3.0]]
    @test u.reads == [1, 2]

    # The first group's own value is present, but the model state is short.
    first_scope = SG.GroupCells(scope.programs, reshape(Int32[1], 1, 1))
    @test_throws DimensionMismatch task_local_storage(:esi_group_cells, first_scope) do
        SG.frozen_values(SG.GroupLimit(F, 1, 2), [2.0], Float64[], 0.0)
    end
end

@testset "a group's held sample is the elements its leaf reads (D281, D290)" begin
    state = Dict("type" => "unknown", "shape" => ["cell"], "default" => 0.0)
    rate(name, rhs) = Dict("lhs" => Dict("op" => "D", "args" => [name], "wrt" => "t"), "rhs" => rhs)
    doc = Dict(
        "esm" => "2.4.0", "metadata" => Dict("name" => "group-held"),
        "index_sets" => Dict("cell" => Dict("kind" => "interval", "size" => 2)),
        "models" => Dict(
            "Z" => Dict("variables" => Dict("x" => state), "equations" => [rate("Z.x", 0.0)]),
            "FrozenEval" => Dict("variables" => Dict("frozen_1" => state), "equations" => [rate("FrozenEval.frozen_1", "Z.x")])
        )
    )
    raw = SG.build_plan_document("held.esm", "held", (0.0, 1.0); builds = SG.PassBuilds(), json = JSON.json(doc))
    F = SG.observed_eval("held", "held", raw, SG.canonical_layout(raw; skip = ["FrozenEval.frozen_1"]), String[])
    h = SG.HeldInputs(["Z.h"], F, nothing, SG.EpochSetRef(), nothing, nothing)
    # The leaf's document, which reads the sample at its own cell.
    zero = Dict("op" => "makearray", "args" => [], "regions" => [[[1, 2]]], "values" => [0.0])
    reader = Dict(
        "esm" => "2.4.0", "metadata" => Dict("name" => "group-held-reader"),
        "index_sets" => doc["index_sets"],
        "models" => Dict(
            "Z" => Dict("variables" => Dict("x" => state, "h" => state), "equations" => [rate("Z.x", "Z.h"), rate("Z.h", zero)])
        )
    )
    rd = SG.build_plan_document("reader.esm", "reader", (0.0, 1.0); builds = SG.PassBuilds(), json = JSON.json(reader))
    d = SG.with_held(SG.bind_document(rd, SG.canonical_layout(rd; skip = ["Z.h"]), String[], "reader"), h, "reader")
    cps = SG.CellPrograms(["cell"])
    scopes = [SG.GroupCells(cps, reshape(Int32[c], 1, 1)) for c in 1:2]
    in_group(f, c) = task_local_storage(f, :esi_group_cells, scopes[c])
    sample(c, x) = in_group(() -> SG.held_values(h, x, Float64[], 0.0), c)

    # Both groups use the document's one workspace. A group's sample is its
    # own element, whatever the other left in the workspace.
    u, p = [2.0, 3.0], Float64[]
    for left in (5.0, 7.0)
        @test sample(1, [left, 3.0]) == [[left]]
        @test sample(2, u) == [[3.0]]
        @test length(F.resid.pool) == 1
        @test only(F.resid.pool).du[F.resid.perm[only(F.fdofs)]] == [left, 3.0]
    end
    @test SG.held_values(h, u, p, 0.0) == [u]

    # So a request whose group's held element is the kept Jacobian's reuses
    # it after the other group ran, and one whose element differs does not.
    task_local_storage(:esi_jac_reuse, SG.TrialJacobians(0.0)) do
        task_local_storage(:esi_jac_leaf, ("ros", u, p)) do
            function reuse(x)
                in_group(2) do
                    SG.with_held_inputs() do
                        task_local_storage(:esi_held_inputs)[h] = SG.held_values(h, x, p, 0.0)
                        SG._trial_reuse(u)
                    end
                end
            end
            found(r) = in_group(() -> SG._trial_jacobian(r, u, 0.0), 2) !== nothing
            sample(1, [5.0, 3.0])
            in_group(2) do
                SG._save_trial_jacobian!(reuse(u), u, 0.0, SG.DenseJacobian(ones(1, 1)))
            end
            sample(1, [7.0, 3.0])
            @test found(reuse(u))
            @test !found(reuse([2.0, 4.0]))
        end
    end

    # A located regime's values are given over the whole domain, those the
    # group reads (or all, `nothing`) in place of the sample's.
    in_group(2) do
        SG.with_trial_holds(SG.trial_holds(["Z.h"], Dict("Z.h" => SG.LocatedPreset([8.0, 9.0], nothing)))) do
            @test SG.trial_held(() -> SG.held_values(h, u, p, 0.0), h) == [[9.0]]
            @test SG.trial_held(() -> error("sampled twice"), h) == [[9.0]]
        end
    end

    # The document takes the group's element.
    h.initial = [[0.5, 0.25]]
    rhs(vals) = SG.with_held_inputs() do
        task_local_storage(:esi_held_inputs)[h] = vals
        SG.evaluate(du -> du[d.perm], d, u, p, 0.0)
    end
    in_group(2) do
        @test SG.group_cell_program(d) !== nothing
        @test rhs([[3.0]])[2] == 3.0
        @test rhs([[4.0]])[2] == 4.0
        # Outside a leaf's scope the held values are the start's.
        @test SG.evaluate(du -> du[d.perm], d, u, p, 0.0)[2] == 0.25
    end
    whole_scope = SG.GroupCells(cps, scopes[2].cells)
    whole_scope.memo[d.pool] = nothing
    task_local_storage(:esi_group_cells, whole_scope) do
        @test rhs(SG.held_values(h, u, p, 0.0)) == u
    end

    # A document that reads another cell is evaluated over the whole domain,
    # and its held inputs are sampled there whole (D283).
    second = Dict("op" => "index", "args" => Any["Z.h", 2])
    call = Dict("op" => "apply_operator", "args" => [], "name" => "second", "bindings" => Dict("s" => 1.0))
    closed = merge(call, Dict("bindings" => Dict("s" => second)))
    both = Dict("op" => "+", "args" => Any[Dict("op" => "index", "args" => Any["Z.h", 1]), call])
    for (rhs2, body, sampled, value) in (
            (second, "s", [u], 3.0), (closed, "s", [u], 6.0), (call, second, [u], 6.0), (both, second, [u], 8.0),
        )
        fixed = deepcopy(reader)
        z = fixed["models"]["Z"]
        z["operators"] = Dict("second" => Dict("params" => ["s"], "body" => Dict("op" => "*", "args" => Any[2.0, body])))
        z["equations"][1]["rhs"] = Dict(
            "op" => "faq", "args" => [], "output_idx" => ["i"], "ranges" => Dict("i" => Dict("from" => "cell")), "expr" => rhs2
        )
        fd = SG.build_plan_document("fixed.esm", "reader", (0.0, 1.0); builds = SG.PassBuilds(), json = JSON.json(fixed))
        fh = SG.HeldInputs(["Z.h"], F, nothing, SG.EpochSetRef(), [[0.5, 0.25]], nothing)
        b = SG.with_held(SG.bind_document(fd, SG.canonical_layout(fd; skip = ["Z.h"]), String[], "reader"), fh, "reader")
        in_group(1) do
            @test SG.group_cell_program(b) === nothing
            @test SG.held_values(fh, u, p, 0.0) == sampled
            SG.with_held_inputs() do
                task_local_storage(:esi_held_inputs)[fh] = SG.held_values(fh, u, p, 0.0)
                @test SG.evaluate(du -> du[b.perm], b, u, p, 0.0) == [value, value]
            end
        end
    end

    # So is one that reads its own cell and another.
    mixed = deepcopy(reader)
    mixed["index_sets"]["bin"] = Dict("kind" => "interval", "size" => 2)
    z = mixed["models"]["Z"]
    z["variables"]["x"] = merge(state, Dict("shape" => ["cell", "bin"]))
    z["equations"][1]["rhs"] = Dict(
        "op" => "faq", "args" => [], "output_idx" => ["i", "j"],
        "ranges" => Dict("i" => Dict("from" => "cell"), "j" => Dict("from" => "bin")),
        "expr" => Dict(
            "op" => "-", "args" => [
                Dict("op" => "index", "args" => ["Z.h", "i"]),
                Dict("op" => "index", "args" => Any["Z.h", 1]),
            ]
        )
    )
    md = SG.build_plan_document("mixed.esm", "reader", (0.0, 1.0); builds = SG.PassBuilds(), json = JSON.json(mixed))
    mh = SG.HeldInputs(["Z.h"], F, nothing, SG.EpochSetRef(), nothing, nothing)
    m = SG.with_held(SG.bind_document(md, SG.canonical_layout(md; skip = ["Z.h"]), String[], "reader"), mh, "reader")
    in_group(1) do
        @test SG.group_cell_program(F.observeds) !== nothing
        @test SG.group_cell_program(m) === nothing
        @test SG.held_values(mh, u, p, 0.0) == [u]
    end

    # A scalar held output requires whole-domain sampling, even though the
    # switching document still writes only the group's cell. No leaf of `loc`
    # holds the regime, so it is compared at the group's cell.
    whole = deepcopy(doc)
    frozen = whole["models"]["FrozenEval"]
    frozen["variables"]["frozen_2"] = Dict("type" => "unknown", "default" => 0.0)
    push!(frozen["equations"], rate("FrozenEval.frozen_2", 6.0))
    whole_raw = SG.build_plan_document("whole-held.esm", "held", (0.0, 1.0); builds = SG.PassBuilds(), json = JSON.json(whole))
    whole_values = SG.observed_eval("held", "held", whole_raw, SG.canonical_layout(raw; skip = ["FrozenEval.frozen_1"]), String[])
    whole_h = SG.HeldInputs(["Z.h", "Z.scalar"], whole_values, nothing, SG.EpochSetRef(), nothing, nothing)
    loc = SG.GroupLocate(F, ["Z.h"], Int[], SG.HeldInputs[])
    sample(1, [71.0, 3.0])
    in_group(2) do
        @test SG.group_cell_program(whole_values.resid) === nothing
        regime = SG.locate_eval(loc, [2.0, 9.0], p, 0.0)
        # Only the group's own element, not what the other group left at its.
        @test regime == [[9.0]]
        SG.with_trial_holds(SG.trial_holds(whole_h.names, SG.locate_presets(loc, regime))) do
            @test SG.trial_held(() -> SG.held_values(whole_h, u, p, 0.0), whole_h) == [[2.0, 9.0], [6.0]]
        end
    end
end

"""A held sample's forcing that leaves `left` in the held document's workspaces before each sample, as other groups' samples do."""
struct _SGLeftovers
    d::Any
    left::Float64
    samples::Threads.Atomic{Int}
    threaded_samples::Threads.Atomic{Int}
end
function SG.forcing_set_for(f::_SGLeftovers, prog, t::Real, cache::SG.EpochSetRef)
    Threads.atomic_add!(f.samples, 1)
    if get(task_local_storage(), :esi_group_threaded, false)
        Threads.atomic_add!(f.threaded_samples, 1)
    end
    lock(f.d.lock) do
        for w in Iterators.flatten((f.d.pool, f.d.serial_pool))
            fill!(w.du, f.left)
            w.valid = false
        end
    end
    return nothing
end

"""
Four cells whose `x` relaxes at rate 1 to the held observed `H` of the next
cell (the last cell's to its own). `H = c (1 + t)`, or with `drive` `c q`,
where a leaf before the subcycle raises `q` by 1 a step. `rate` replaces the
right-hand side of `x`, and `alg` is the fixed-step leaf's method.
"""
function _sg_next_cell(; held = true, drive = false, tolerance = false, rate = nothing, alg = "ForwardEuler")
    op(o, a...) = Dict{String, Any}("op" => o, "args" => Any[a...])
    at(x, i = "i") = op("index", x, i)
    faq(e) = merge(op("faq"), Dict("output_idx" => ["i"], "ranges" => Dict("i" => Dict("from" => "cell")), "expr" => e))
    ddt(x) = merge(op("D", x), Dict("wrt" => "t"))
    cells(type; kw...) = merge(Dict{String, Any}("type" => type, "shape" => ["cell"]), Dict{String, Any}(String(k) => v for (k, v) in kw))
    variables = Dict{String, Any}(
        "x" => cells("unknown"; default = [1.0, 2.0, 3.0, 4.0]), "H" => cells("unknown"),
        "c" => cells("parameter"; default = [0.5, 0.7, 0.9, 1.1])
    )
    equations = Any[
        Dict("lhs" => ddt("x"), "rhs" => faq(rate === nothing ? op("-", at("H", op("min", op("+", "i", 1), 4)), at("x")) : rate)),
        Dict("lhs" => "H", "rhs" => faq(op("*", at("c"), drive ? at("q") : op("+", 1, "t")))),
    ]
    fixed = Dict("dt_scope" => "global")
    leaf = Dict{String, Any}("leaf" => "relax", "alg" => alg, "dt" => "step", "control" => fixed)
    sub = Dict{String, Any}(
        "id" => "groups", "subcycle" => leaf, "group" => ["cell"], "limits" => Any[Dict("max" => 0.25)], "resolution" => "none"
    )
    if tolerance
        merge!(leaf, Dict("alg" => "ROS2", "linsolve" => "dense_lu"))
        sub["tolerance"] = Dict{String, Any}("reltol" => 1.0e-4, "abstol" => 1.0e-8, "reuse_jacobian" => true)
        held && (sub["tolerance"]["hold"] = ["Box.H"])
    elseif held
        leaf["freeze"] = ["Box.H"]
    end
    sequence = Any[sub]
    operators = Dict{String, Any}("relax" => Dict("select" => Dict("variables" => "Box.x")))
    if drive
        variables["q"] = cells("unknown"; default = 1.0)
        push!(equations, Dict("lhs" => ddt("q"), "rhs" => faq(1.0)))
        operators["drive"] = Dict("select" => Dict("variables" => "Box.q"))
        pushfirst!(sequence, Dict("leaf" => "drive", "alg" => "ForwardEuler", "dt" => "step", "control" => fixed))
    end
    model = Dict(
        "esm" => "2.1.0", "metadata" => Dict("name" => "next_cell", "description" => "a leaf that reads the next cell's held input"),
        "index_sets" => Dict("cell" => Dict("kind" => "interval", "size" => 4)),
        "models" => Dict("Box" => Dict("variables" => variables, "equations" => equations)),
        "solver" => Dict("time_span" => Dict("start" => 0, "end" => 2))
    )
    config = Dict(
        "esm_integrator" => "0.1.0", "description" => "a held input read at the next cell",
        "operators" => operators, "step" => Dict("dt" => 1), "schedule" => Dict("sequence" => sequence)
    )
    rc = _sg_inputs(config, model)
    out = joinpath(dirname(rc), "plan")
    mkpath(out)
    SG.write_plan(SG.plan(rc), out)
    return out
end

@testset "a leaf in a group that reads a held input at the next cell (D281)" begin
    """`x` after each of two runs of one loaded plan, with `left` in the held document's workspaces."""
    function outcomes(out, threads, left = nothing)
        pp = SG.plan_problem(out; threads)
        seen = Threads.Atomic{Int}(0)
        threaded = Threads.Atomic{Int}(0)
        for op in SG.values_of_held(pp.prob)
            left === nothing || (op.held.forcing = _SGLeftovers(op.held.values.resid, left, seen, threaded))
        end
        cfg = Dict(k => pp.plan[k] for k in ("esm_integrator", "schedule", "step"))
        xs = map(1:2) do _
            run = SG.build_run(cfg; prob = pp.prob, tspan = pp.prob.tspan, threads)
            SG.forward!(run; history = true)
            @test run.retcode == "Success"
            _sg_values(run, pp, "Box.x")
        end
        if left !== nothing
            @test seen[] > 0
            @test (threaded[] > 0) == (threads > 1)
        end
        return xs
    end
    # Forward Euler by hand: x <- 0.75 x + 0.25 H(t) at t = 0, 0.25, ..., 1.75.
    x, c = [1.0, 2.0, 3.0, 4.0], [0.7, 0.9, 1.1, 1.1]
    for t in 0:0.25:1.75
        x = 0.75 .* x .+ 0.25 .* c .* (1 + t)
    end
    @test x ≈ [1.5001129150390624, 2.0002258300781253, 2.5003387451171877, 2.60045166015625] atol = 1.0e-12
    limits = _sg_next_cell()
    first_bits = reinterpret(UInt64, first(outcomes(limits, 1)))
    # The steps the tolerance chooses need no value by hand: `H` is fixed
    # during the subcycle, so holding it changes no bit.
    trials = _sg_next_cell(; drive = true, tolerance = true)
    free = first(outcomes(_sg_next_cell(; drive = true, tolerance = true, held = false), 1))
    for threads in (1, 4), left in (nothing, NaN, 1.0e300, -3.5)
        for r in outcomes(limits, threads, left)
            @test r ≈ x atol = 1.0e-12
            @test reinterpret(UInt64, r) == first_bits
        end
        for r in outcomes(trials, threads, left)
            @test reinterpret(UInt64, r) == reinterpret(UInt64, free)
        end
    end
end

@testset "held readers across a schedule (D288)" begin
    leaves = Any[
        Dict("leaf" => "zero", "alg" => "Theta", "theta" => 0),
        Dict("leaf" => "shared", "alg" => "Theta", "theta" => 0.5),
        Dict("leaf" => "shared", "alg" => "ForwardEuler"),
        Dict(
            "leaf" => ["slow", "fast"], "alg" => "IMEXEuler",
            "imex" => Dict("explicit" => ["slow"], "implicit" => ["fast"])
        ),
    ]
    root = SG.build_snode(Dict("sequence" => leaves), "root", "/schedule", false)
    docs = SG.evaluated_documents(root)
    @test docs.jacobian == Set(["shared", "fast"])
    @test isempty(docs.time)

    at(x) = Dict("op" => "index", "args" => Any[x, "i"])
    rate = Dict("op" => "*", "args" => Any["t", Dict("op" => "*", "args" => Any[at("H"), at("x")])])
    pp = SG.plan_problem(_sg_next_cell(; rate, alg = "ROS2"))
    op = only(SG.values_of_held(pp.prob))
    @test any(d.path == op.time.path for (d, _) in op.held.readers)
end

@testset "a document the leaf's method never evaluates is not a reader (D288)" begin
    index(x, i) = Dict("op" => "index", "args" => Any[x, i])
    """Replace each `H[i]` below `x` by `H[min(i + 1, 4)]`; the number replaced."""
    function shift_reads!(x, name)
        x isa AbstractVector && return sum(y -> shift_reads!(y, name), x; init = 0)
        x isa AbstractDict || return 0
        if get(x, "op", nothing) == "index" && x["args"][1] == name && x["args"][2] isa AbstractString
            x["args"][2] = Dict("op" => "min", "args" => Any[Dict("op" => "+", "args" => Any[x["args"][2], 1]), 4])
            return 1
        end
        return sum(y -> shift_reads!(y, name), values(x); init = 0)
    end
    # x' = H x at each cell, H held; the Jacobian document is H, and is made
    # to read the next cell's, which no evaluation at a group's cell allows.
    rate = Dict("op" => "*", "args" => Any[index("H", "i"), index("x", "i")])
    function profiled(alg; shift)
        out = _sg_next_cell(; rate, alg)
        path = joinpath(out, "derived", "relax.jacobian.esm")
        if shift
            doc = JSON.parsefile(path)
            held = only(JSON.parsefile(joinpath(out, "plan.json"))["operators"]["relax"]["held"])
            @test shift_reads!(doc, held) + shift_reads!(doc, "H") > 0
            write(path, JSON.json(doc))
            plan = JSON.parsefile(joinpath(out, "plan.json"))
            plan["derived"]["derived/relax.jacobian.esm"]["sha256"] = bytes2hex(SG.sha256(read(path)))
            write(joinpath(out, "plan.json"), JSON.json(plan))
        end
        run, pp = SG.build_plan_run(out)
        SG.profile_reset!()
        SG.profile_enable!()
        try
            SG.forward!(run; history = true)
        finally
            SG.profile_enable!(false)
        end
        @test run.retcode == "Success"
        docs = SG.profile_report()["documents"]
        SG.profile_reset!()
        op = only(SG.values_of_held(pp.prob))
        if alg == "ForwardEuler"
            scope = SG.GroupCells(SG.CellPrograms(["cell"]), reshape(Int32[2], 1, 1))
            task_local_storage(:esi_group_cells, scope) do
                SG.with_held_inputs() do
                    vals = SG.held_values(op.held, run.u0, pp.prob.p, 0.0)
                    @test length(only(vals)) == 1
                    task_local_storage(:esi_held_inputs)[op.held] = vals
                    @test_logs (:warn, r"relax.jacobian") begin
                        @test_throws "taken not to evaluate it" SG.evaluate(identity, op.jac, run.u0, pp.prob.p, 0.0)
                    end
                    # A repeat uses the group's reason without consulting shared state.
                    empty!(scope.programs.reported)
                    @test SG.group_refusal(op.jac) == scope.reported[op.jac.pool]
                    @test isempty(scope.programs.reported)
                end
            end
        end
        return op, docs, _sg_values(run, pp, "Box.x")
    end
    inside(docs) = [d["document"] for d in docs if haskey(d, "in_groups")]
    op, docs, x = @test_logs min_level = Base.CoreLogging.Warn profiled("ForwardEuler"; shift = true)
    @test [basename(d.path) for (d, _) in op.held.readers] == ["relax.rhs.esm"]
    @test last(op.jac.held)
    @test isempty(inside(docs))
    @test any(d -> d["document"] == "relax.held" && d["at"] == "cells", docs)
    @test !any(d -> d["document"] == "relax.jacobian", docs)
    want = [1.0, 2.0, 3.0, 4.0]
    for t in 0:0.25:1.75
        want .*= 1 .+ 0.25 .* [0.5, 0.7, 0.9, 1.1] .* (1 + t)
    end
    @test x ≈ want rtol = 1.0e-12

    # A method that evaluates the Jacobian (ROS2, which takes a wrong one
    # without iterating on it) reads what it reads, and each
    # document evaluated over the whole domain in a group is reported.
    op, docs, _ = profiled("ROS2"; shift = false)
    @test Set(basename(d.path) for (d, _) in op.held.readers) == Set(["relax.rhs.esm", "relax.jacobian.esm"])
    @test !last(op.jac.held)
    @test isempty(inside(docs))
    op, docs, _ = @test_logs (:warn, r"relax.jacobian is evaluated over the whole domain in every group") match_mode = :any min_level =
        Base.CoreLogging.Warn profiled("ROS2"; shift = true)
    @test "relax.jacobian" in inside(docs)
    row = only(d for d in docs if d["document"] == "relax.jacobian" && d["at"] == "domain")
    @test row["in_groups"] == row["evaluations"] > 0
    @test !isempty(row["reason"])
end

@testset "each program of a document's name is reported with its own reason (D288)" begin
    # A document and its form with switching shifts are two programs of one
    # path. Here one reads `H` at the next cell, the other at the cell before.
    # `H` is computed from the state `q`, and an evaluation at a group's cell
    # has no other cell's state, so neither has one, for different reads.
    at(x, i = "i") = Dict("op" => "index", "args" => Any[x, i])
    next = Dict("op" => "min", "args" => Any[Dict("op" => "+", "args" => Any["i", 1]), 4])
    before = Dict("op" => "max", "args" => Any[Dict("op" => "-", "args" => Any["i", 1]), 1])
    rate(i) = Dict("op" => "*", "args" => Any[at("H", i), at("x")])
    out = _sg_next_cell(; held = false, drive = true, rate = rate(next))
    source = read(joinpath(_sg_next_cell(; held = false, drive = true, rate = rate(before)), "derived", "relax.rhs.esm"), String)
    run, pp = SG.build_plan_run(out)
    op = only(op for op in values(pp.prob.operators) if op isa SG.PlannedOperator && basename(op.rhs.path) == "relax.rhs.esm")
    first_ = op.rhs
    json = SG.build_plan_document(first_.path, "relax", (0.0, 1.0); builds = SG.PassBuilds(), json = source)
    second = SG.bind_document(json, pp.layout, pp.prob.pnames, "relax")
    @test second.path == first_.path && second.pool !== first_.pool
    group(cps, g) = SG.GroupCells(cps, reshape(Int32[g], 1, 1))
    refused(d, scope) = task_local_storage(:esi_group_cells, scope) do
        SG.evaluate(identity, d, run.u0, pp.prob.p, 0.0)
        SG.group_refusal(d)
    end
    alone = [refused(d, group(SG.CellPrograms(["cell"]), 2)) for d in (first_, second)]
    @test alone[1] != alone[2]
    cps = SG.CellPrograms(["cell"])
    scope = group(cps, 2)
    SG.profile_reset!()
    SG.profile_enable!()
    logs, together = Test.collect_test_logs() do
        SG._profile_forward(run) do
            [refused(d, scope) for d in (first_, second, first_, second)]
        end
    end
    SG.profile_enable!(false)
    row = only(d for d in SG.profile_report()["documents"] if d["document"] == "relax.rhs")
    SG.profile_reset!()
    @test together == [alone; alone]
    @test [any(l -> occursin(why, l.message), logs) for why in alone] == [true, true]
    @test length(logs) == 2
    @test all(why -> occursin(why, row["reason"]), alone)
    # Another group of the subcycle has the same reasons and warns no more.
    @test_logs (@test [refused(d, group(cps, 3)) for d in (first_, second)] == alone)

    # The general reason, which a program without a refusal gets, hides no
    # refusal recorded after it: neither the program's own, at its first
    # evaluation at cells, nor that of another program of the path.
    general(d, scope) = task_local_storage(() -> SG.group_refusal(d), :esi_group_cells, scope)
    source = read(joinpath(_sg_next_cell(; held = false, drive = true, rate = rate("i")), "derived", "relax.rhs.esm"), String)
    json = SG.build_plan_document(first_.path, "relax", (0.0, 1.0); builds = SG.PassBuilds(), json = source)
    own = SG.bind_document(json, pp.layout, pp.prob.pnames, "relax")
    cps = SG.CellPrograms(["cell"])
    scope = group(cps, 2)
    logs, reasons = Test.collect_test_logs() do
        early = general(second, scope)
        [early, refused(second, scope), refused(own, scope), refused(first_, scope), general(own, scope)]
    end
    @test cps.progs[own.pool] isa SG.SharedCellProgram && !haskey(cps.refusals, own.pool)
    @test !(reasons[1] in alone)
    @test reasons == [reasons[1], alone[2], reasons[1], alone[1], reasons[1]]
    @test [count(l -> occursin(why, l.message), logs) for why in (reasons[1], alone...)] == [1, 1, 1]
    @test length(logs) == 3
end

@testset "a grouped leaf samples cross-cell held forcing at the trial start" begin
    fix = joinpath(PFIX, "toy_regime_switch")
    config = JSON.parsefile(joinpath(fix, "hold.run.json"))
    model = JSON.parsefile(joinpath(fix, config["model"]))
    box = model["models"]["Box"]
    box["variables"]["x"]["default"] = [0.0, 0.0]
    box["variables"]["k"]["default"] = [1.0, 2.0]
    box["variables"]["on"]["units"] = "s"
    on, x, y = box["equations"][1:3]
    on["rhs"]["expr"] = Dict("op" => "+", "args" => Any["t", Dict("op" => "index", "args" => ["k", "i"])])
    x["rhs"]["expr"] = Dict("op" => "index", "args" => Any["on", 1])
    y["rhs"]["expr"] = 0.0
    run, pp = _sg_run(config, model)
    @test run.retcode == "Success"
    op = only(SG.values_of_held(pp.prob))
    @test op.held.names == ["Box.on"]
    scope = SG.GroupCells(SG.CellPrograms(["cell"]), reshape(Int32[2], 1, 1))
    task_local_storage(:esi_group_cells, scope) do
        @test SG.group_cell_program(op.held.values.resid) !== nothing
        @test SG.group_cell_program(op.rhs) === nothing
    end
    x1, x2 = _sg_values(run, pp, "Box.x")
    @test x1 > 2.0   # Holding the initial forcing for the whole run would give 2.
    @test x2 == x1
end

@testset "documents with held values or switching shifts at group cells" begin
    state = Dict("type" => "unknown", "shape" => ["cell", "level"], "default" => 0.0)
    rate(name, expr) = Dict("lhs" => Dict("op" => "D", "args" => [name], "wrt" => "t"), "rhs" => expr)
    function document(vars, equations)
        return Dict(
            "esm" => "2.4.0", "metadata" => Dict("name" => "group-inputs"),
            "index_sets" => Dict(s => Dict("kind" => "interval", "size" => 2) for s in ("cell", "level")),
            "models" => Dict("Z" => Dict("variables" => vars, "equations" => equations))
        )
    end
    build(doc) = SG.build_plan_document("group.esm", "group", (0.0, 1.0); builds = SG.PassBuilds(), json = JSON.json(doc))
    bind(d, L) = SG.bind_document(d, L, String[], "group")
    cmp = Dict("op" => "<", "args" => Any["Z.x", 0.5])
    cmp2 = Dict("op" => ">", "args" => Any["Z.x", -0.5])
    tail = Dict("op" => "ifelse", "args" => Any[cmp2, 2.0, 3.0])
    sw_doc = document(Dict("x" => state), [rate("Z.x", Dict("op" => "ifelse", "args" => Any[cmp, 1.0, tail]))])
    raw = build(sw_doc)
    L = SG.canonical_layout(raw)
    # Program layout orders g_10 before g_2, unlike the plan's site order.
    sites = [k => s for (k, s) in zip([2, 10], SG.discover(sw_doc))]
    shifted = bind(build(SG.with_shifts(sw_doc, sites)), L)
    remap = similar(raw.perm, raw.nslots)
    for (name, slot) in raw.slots
        remap[slot] = shifted.slots[name]
    end
    shifts = [(shifted.slots["SwitchingEval.shift_$k[1,1]"], 4 * i - 3, 4) for (i, (k, _)) in enumerate(sites)]
    sd = SG.ShiftedDoc(shifted, shifts, remap)
    g = bind(build(SG.switching_document(sw_doc, sites)), L)
    gs = [g.slots["SwitchingEval.g_$k[1,1]"] for (k, _) in sites]
    @test gs[1] > gs[2]
    gsites = [(4 * i - 3, slot, 4) for (i, slot) in enumerate(gs)]
    sw = SG.SwitchingDocs(gsites, Int8[s.zero for (_, s) in sites], g, sd, nothing, nothing, ntuple(_ -> SG.EpochSetRef(), 4)...; state_free = [false, true])
    op = (sw = sw, nparams = 0, forcing = nothing)
    zero = Dict("op" => "makearray", "args" => [], "regions" => [[[1, 2], [1, 2]]], "values" => [0.0])
    hd = bind(build(document(Dict("x" => state, "h" => state), [rate("Z.x", "Z.h"), rate("Z.h", zero)])), L)
    h = SG.HeldInputs(["Z.h"], nothing, nothing, nothing, [[3.0, 5.0, 7.0, 11.0]], nothing)
    held = SG.with_held(hd, h, "group")
    u, p = [0.0, 1.0, 0.25, -1.0], [Inf, Inf, -Inf]
    full = SG.evaluate_kind(copy, op, :rhs, u, p, 0.0)
    @test full == [1.0, 1.0, 2.0, 1.0]
    full_g = SG.evaluate(du -> [du[slot + i] for slot in gs for i in 0:3], g, u, Float64[], 0.0)
    cps = SG.CellPrograms(["cell"])
    for (cell, within, outside) in [(2, [2, 4], [1, 3]), (1, [1, 3], [2, 4])]
        scope = SG.GroupCells(cps, reshape(Int32[cell], 1, 1))
        points = Tuple{Int, Int}[]
        SG.foreach_switching_point((slot, off, _) -> push!(points, (slot, off)), sw, scope)
        @test points == [(4 * i + j, gs[i + 1] + j - 1) for i in 0:1 for j in within]
        task_local_storage(:esi_group_cells, scope) do
            for d in (held, shifted)
                fill!(only(d.pool).du, NaN)
                fill!(only(d.pool).U, NaN)
            end
            dout = SG.evaluate(du -> du[held.perm], held, u, Float64[], 0.0)
            sout = SG.evaluate_kind(op, :rhs, u, p, 0.0) do du
                @test du isa SubArray && parentindices(du) == (remap,)
                copy(du)
            end
            @test SG.bitwise_same(dout[within], h.initial[1][within])
            @test SG.bitwise_same(sout[within], full[within])
            @test cps.progs[held.pool] isa SG.SharedCellProgram
            @test cps.progs[shifted.pool] isa SG.SharedCellProgram
            @test all(isnan, dout[outside])
            @test all(isnan, sout[outside])
            held_start = held.slots["Z.h[1,1]"]
            @test all(i -> isnan(only(held.pool).U[held_start + i - 1]), outside)
            for (start, _, _) in shifts
                @test all(i -> isnan(only(shifted.pool).U[start + i - 1]), outside)
            end
            reported = Int[]
            gc = SG.switching_cells(sw)
            @test gc === scope
            SG.evaluate(g, u, Float64[], 0.0; at_cells = gc !== nothing) do du
                SG.foreach_switching_point(sw, gc) do slot, off, _
                    push!(reported, slot)
                    @test du[off] === full_g[slot]
                end
            end
            @test reported == (gc === nothing ? collect(1:8) : vcat(within, within .+ 4))
            @test SG.switch_state_free(sw) == [slot => (slot > 4) for slot in reported]
        end
    end
    # A shifted document without a cell program may still read shifts at
    # other cells. Keep all monitors even if g has a cell program.
    cps.progs[shifted.pool] = nothing
    task_local_storage(:esi_group_cells, SG.GroupCells(cps, reshape(Int32[2], 1, 1))) do
        @test SG.switching_cells(sw) === nothing
        reason = SG.group_refusal(g)
        empty!(cps.reported)
        @test SG.group_refusal(g) == reason
        @test isempty(cps.reported)
        @test SG.evaluate_kind(copy, op, :rhs, u, p, 0.0) == full
    end

    # A held state may repeat a group axis even though the evolved state
    # carries it once. Reading the diagonal must still use both strides.
    repeated = merge(state, Dict("shape" => ["cell", "cell"]))
    diag = Dict(
        "op" => "faq", "args" => [], "output_idx" => ["i", "j"],
        "ranges" => Dict("i" => Dict("from" => "cell"), "j" => Dict("from" => "level")),
        "expr" => Dict("op" => "index", "args" => ["Z.h", "i", "i"])
    )
    hd = bind(build(document(Dict("x" => state, "h" => repeated), [rate("Z.x", diag), rate("Z.h", zero)])), L)
    h = SG.HeldInputs(["Z.h"], nothing, nothing, nothing, [[1.0, 2.0, 5.0, 7.0]], nothing)
    repeated_held = SG.with_held(hd, h, "group")
    task_local_storage(:esi_group_cells, SG.GroupCells(cps, reshape(Int32[2], 1, 1))) do
        @test SG.group_cell_program(repeated_held) === nothing
        @test SG.evaluate(du -> du[repeated_held.perm], repeated_held, u, Float64[], 0.0) == [1.0, 7.0, 1.0, 7.0]
    end
end

@testset "handed values only copy the active cell" begin
    _, pp = SG.build_plan_run(joinpath(SG_FIX, "limits.golden"))
    _, docs, _ = pp.prob.handed
    F = only(docs)
    u = copy(pp.prob.u0)
    u[SG.state_dofs(pp.layout, ["Box.z"])] .= [1.0, 2.0]
    p, t = pp.prob.p, first(pp.prob.tspan)
    full = SG.handed_values(F, u, p, t)
    @test length(only(full)) == 2
    group = SG.GroupCells(SG.CellPrograms(["cell"]), reshape(Int32[2], 1, 1))
    task_local_storage(:esi_group_cells, group) do
        @test SG.handed_values(F, u, p, t) == [[(1, full[1][2])]]
    end

    # A whole-domain producer (e.g. another reader requires it) still
    # fills just the slots used by this cell reader.
    reader = SG.with_handed(F.observeds, [(1, 1, "FrozenEval.frozen_1")], "cell reader")
    U = fill(NaN, reader.nslots)
    blocks = SG.cell_state_blocks(reader, ["cell"]).all
    store = SG.handed_store()
    store.spans[1] = full
    try
        SG.fill_handed!(U, reader, blocks, group.cells, 1:1)
        slots = only(reader.handed).slots
        @test isnan(U[slots[1]])
        @test U[slots[2]] == full[1][2]
    finally
        delete!(store.spans, 1)
    end
end

@testset "whole-domain handed reads avoid per-cell allocations" begin
    n = 1024
    state = Dict("type" => "unknown", "shape" => ["cell"], "default" => 0.0)
    rate(name, rhs) = Dict("lhs" => Dict("op" => "D", "args" => [name], "wrt" => "t"), "rhs" => rhs)
    doc = Dict(
        "esm" => "2.4.0", "metadata" => Dict("name" => "group-handed"),
        "index_sets" => Dict("cell" => Dict("kind" => "interval", "size" => n)),
        "models" => Dict(
            "Z" => Dict("variables" => Dict("x" => state), "equations" => [rate("Z.x", 0.0)]),
            "FrozenEval" => Dict("variables" => Dict("frozen_1" => state), "equations" => [rate("FrozenEval.frozen_1", "Z.x")])
        )
    )
    raw = SG.build_plan_document("handed.esm", "handed", (0.0, 1.0); builds = SG.PassBuilds(), json = JSON.json(doc))
    layout = SG.canonical_layout(raw; skip = ["FrozenEval.frozen_1"])
    producer = SG.observed_eval("handed", "handed", raw, layout, String[])
    x = collect(1.0:n)
    full = SG.frozen_values(producer, x, Float64[], 0.0)
    reader = SG.with_handed(producer.observeds, [(1, 1, "FrozenEval.frozen_1")], "cell reader")
    # The document writes the frozen observed and reads the state: an
    # evaluation at a cell fills only the state.
    blocks = SG.cell_state_blocks(reader, ["cell"]).all
    @test [b.base for b in SG.cell_read_blocks(reader, ["cell"])] == [first(SG.block_slots(reader.slots, "Z.x"))]
    @test length(blocks) == 2
    cells = reshape(collect(Int32(2):Int32(2):Int32(n)), 1, :)
    active = axes(cells, 2)
    group = SG.GroupCells(SG.CellPrograms(["cell"]), cells)
    gc = SG._group_cell_program(group, reader.prog, reader.pool)
    grouped = fill(NaN, reader.nslots)
    relaxed = fill(NaN, reader.nslots)
    SG._fill_cell_slots!(grouped, x, SG.group_cell_slots(gc, reader, producer.tolf))
    reads = SG.cell_reads(reader, producer.tolf, ["cell"])
    SG.fill_cell_reads!(relaxed, x, reads, cells, active)
    for U in (grouped, relaxed)
        slots = SG.block_slots(reader.slots, "Z.x")
        @test U[slots[2:2:n]] == x[2:2:n]
        @test all(isnan, U[slots[1:2:n]])
        @test all(isnan, U[SG.block_slots(reader.slots, "FrozenEval.frozen_1")])
    end

    # Handed values use the complete block list, including write-only states.
    U = fill(NaN, reader.nslots)
    store = SG.HandedStore()
    store.spans[1] = full
    task_local_storage(:esi_handed, store) do
        SG.fill_handed!(U, reader, blocks, cells, active)
        # Allow fixed call overhead, well below one boxed value per active cell.
        @test (@allocated SG.fill_handed!(U, reader, blocks, cells, active)) < 1024
        slots = SG.block_slots(reader.slots, "FrozenEval.frozen_1")
        @test U[slots[2:2:n]] == only(full)[2:2:n]
    end
end

@testset "subcycle groups (D196)" begin
    for case in ("limits", "faq", "tolerance")
        @testset "$case" begin
            config = JSON.parsefile(joinpath(SG_FIX, "$case.run.json"))
            run, pp = _sg_run(config, _sg_model())
            @test run.retcode == "Success"
            recs = _sg_records(run)
            @test length(recs) == 1
            rec = only(recs)
            @test length(rec.groups) == 2
            @test rec.n == sum(rec.groups)
            # The stiff second cell takes many more substeps.
            @test rec.groups[2] > 10 * rec.groups[1]
            # Each cell against a run of a one-cell model with its parameters,
            # the subcycle without group.
            serial = deepcopy(config)
            delete!(_sg_subcycle(serial), "group")
            for g in 1:2
                srun, spp = _sg_run(serial, _sg_cell_model(g))
                @test srun.retcode == "Success"
                @test only(_sg_records(srun)).n == rec.groups[g]
                for x in ("Box.x", "Box.z")
                    @test _sg_values(run, pp, x)[g] ≈ only(_sg_values(srun, spp, x)) rtol = 1.0e-13 atol = 1.0e-300
                end
            end
            if case != "tolerance"
                # Under limits each substep but the last is 0.1/k at its cell,
                # k = s z: the solve records carry each substep's Δ.
                z = _sg_values(run, pp, "Box.z")
                dts = [r.dt for r in run.tape.records if r isa SG.SolveRecord && occursin("z_solve", r.path)]
                @test length(dts) == rec.n
                for (g, range) in ((1, 1:rec.groups[1]), (2, (rec.groups[1] + 1):rec.n))
                    for d in dts[range[1:(end - 1)]]
                        @test d ≈ 0.1 / (SG_S[g] * z[g]) rtol = 1.0e-12
                    end
                end
            else
                # Step doubling: every group takes pairs of substeps.
                @test all(iseven, rec.groups)
                @test run.accepted == sum(r.accepted for r in run.tape.records if r isa SG.LeafRecord)
                x = _sg_values(run, pp, "Box.x")
                z = _sg_values(run, pp, "Box.z")
                for g in 1:2
                    @test abs(x[g] - exp(-SG_S[g] * z[g])) <= 1.0e-2 * exp(-SG_S[g] * z[g]) + 1.0e-6
                end
            end
        end
    end
    @testset "a block-solved leaf at each group" begin
        # The decay leaf as a linearized BackwardEuler step with block_lu:
        # each group's leaf holds its own cell's elements in its blocks.
        config = JSON.parsefile(joinpath(SG_FIX, "limits.run.json"))
        leaf = _sg_subcycle(config)["subcycle"]["sequence"][2]
        leaf["alg"] = "BackwardEuler"
        leaf["implicit_solve"] = "linearized"
        leaf["linsolve"] = Dict("block_lu" => Dict())
        run, pp = _sg_run(config, _sg_model())
        @test run.retcode == "Success"
        rec = only(_sg_records(run))
        sub = run.root.children[1]
        leaves = [child.children[2] for child in sub.children]
        @test all(l -> l.state.loc isa SG.LeafDofMap, leaves)
        ops = [only(l.ops.ops) for l in leaves]
        @test all(o -> o.background === run.prob.u0 && isempty(o.pool), ops)
        @test ops[1].op.cache === ops[2].op.cache
        # A group's call writes the leaf's state into the invocation's
        # background for the length of the call and puts back what was
        # there, even when the call fails; outside a group the call reads a
        # copy.
        bound = only(SG.with_background(leaves[2], run.u).ops.ops)
        bg = bound.background
        @test bg == run.u && bg !== run.u
        @test task_local_storage(:esi_group_cells, sub.cells[2]) do
            only(SG.with_background(leaves[2], run.u).ops.ops).background === run.u
        end
        before = copy(bg)
        dofs = leaves[2].state.dofs
        x = bg[dofs] .+ 0.5
        expected = SG.place!(copy(bg), dofs, x)
        seen = task_local_storage(:esi_group_cells, sub.cells[2]) do
            SG.with_full_state(full -> (full === bg, copy(full)), bound, x)
        end
        @test seen[1] && seen[2] == expected
        @test bg == before
        @test_throws ErrorException task_local_storage(:esi_group_cells, sub.cells[2]) do
            SG.with_full_state(full -> error("fails"), bound, x)
        end
        @test bg == before
        outside = SG.with_full_state(full -> (full === bg, copy(full)), bound, x)
        @test !outside[1] && outside[2] == expected
        serial = deepcopy(config)
        delete!(_sg_subcycle(serial), "group")
        for g in 1:2
            srun, spp = _sg_run(serial, _sg_cell_model(g))
            @test only(_sg_records(srun)).n == rec.groups[g]
            for x in ("Box.x", "Box.z")
                @test _sg_values(run, pp, x)[g] ≈ only(_sg_values(srun, spp, x)) rtol = 1.0e-13 atol = 1.0e-300
            end
        end
    end
    # An adaptive leaf in a group sizes its steps from its own cell's error,
    # and the step size and error it carries into the next macro step are its
    # own too: over several macro steps each cell takes the steps, and has the
    # bits, of a model of that cell alone.
    @testset "an adaptive leaf keeps its group's step control" begin
        config = JSON.parsefile(joinpath(SG_FIX, "limits.run.json"))
        config["step"]["dt"] = 0.25
        node = _sg_subcycle(config)
        node["limits"] = Any[Dict("max" => 0.25)]
        delete!(node, "after")
        node["subcycle"]["sequence"][2] = Dict(
            "id" => "x_decay", "leaf" => "decay", "alg" => "KPP_Rodas3", "linsolve" => "dense_lu",
            "control" => Dict("reltol" => 1.0e-3, "abstol" => 1.0e-9, "dt0" => 0.01, "dt_scope" => "global")
        )
        steps(run) = [r.steps for r in run.tape.records if r isa SG.LeafRecord && occursin("x_decay", r.path)]
        run, pp = _sg_run(config, _sg_model())
        @test run.retcode == "Success"
        taken = steps(run)
        @test length(taken) == 8   # two groups in four macro steps
        # With one substep per macro step, an ungrouped run gives an independent
        # reference for the PI error history carried across macro steps.
        delete!(node, "group")
        for g in 1:2
            one, opp = _sg_run(config, _sg_cell_model(g))
            own = taken[g:2:end]
            @test steps(one) == own
            # The first macro step starts from dt0, the second from the size
            # the first one left.
            @test abs(own[2][1][2] / own[1][1][2] - 1) > 0.2
            @test _sg_values(run, pp, "Box.x")[g] === only(_sg_values(one, opp, "Box.x"))
        end
        @test taken[1] != taken[2]   # the cells need different steps
    end
    @testset "tolerance without group" begin
        config = JSON.parsefile(joinpath(SG_FIX, "tolerance_whole.run.json"))
        run, pp = _sg_run(config, _sg_model())
        @test run.retcode == "Success"
        rec = only(_sg_records(run))
        @test rec.groups == [rec.n]
        @test iseven(rec.n)
        x = _sg_values(run, pp, "Box.x")
        z = _sg_values(run, pp, "Box.z")
        for g in 1:2
            @test abs(x[g] - exp(-SG_S[g] * z[g])) <= 1.0e-2 * exp(-SG_S[g] * z[g]) + 1.0e-5
        end
    end
end

@testset "step-doubling retry inside the landing tolerance" begin
    config = JSON.parsefile(joinpath(SG_FIX, "tolerance_whole.run.json"))
    model = _sg_model()
    a = 1.0e9
    b = nextfloat(a, 32)
    model["solver"]["time_span"] = Dict("start" => a, "end" => b)
    model["models"]["Box"]["variables"]["s"]["default"] = [1.0e6, 1.0e6]
    config["step"]["dt"] = b - a
    _sg_subcycle(config)["tolerance"]["reltol"] = 0.05
    run, _ = _sg_run(config, model)
    @test run.retcode == "Success"
    @test only(_sg_records(run)).n > 2
    @test last(run.outputs)[1] == b
end

@testset "discarded trials restore scheduled frozen tendencies" begin
    config = JSON.parsefile(joinpath(SG_FIX, "tolerance_whole.run.json"))
    model = _sg_model()
    model["models"]["Box"]["variables"]["s"]["default"] = [0.1, 0.1]
    config["step"]["dt"] = 0.5
    sub = _sg_subcycle(config)
    sub["tolerance"]["reltol"] = 0.1
    # An abstol far above the states makes the first-pair estimate (D211)
    # the whole macro step and accepts every pair, so each macro step is
    # one pair, two substeps of 0.25.
    sub["tolerance"]["abstol"] = 1.0e3
    sub["subcycle"]["sequence"][2]["frozen"] = [
        Dict("every" => "vdecay", "period" => 100, "phase" => 0.875, "hold" => "tendency"),
    ]
    config["schedule"]["sequence"][2]["leaf"] = "mix"
    run, pp = _sg_run(config, model)
    @test run.retcode == "Success"
    @test [r.n for r in _sg_records(run)] == [2, 2]
    k = 0.1 * first(_sg_values(run, pp, "Box.z"))
    # The committed refresh is at the start of the second half, at 0.75.
    x = (1 - 0.25k)^3
    v = 0.925 * (1 - 0.025x)
    @test _sg_values(run, pp, "Box.v") ≈ [v, v]
end

@testset "group-local solve convergence" begin
    config = JSON.parsefile(joinpath(SG_FIX, "limits.run.json"))
    model = _sg_model()
    box = model["models"]["Box"]
    box["variables"]["w"]["default"] = 1.0e8
    box["variables"]["convergence"] = Dict("type" => "unknown", "shape" => ["cell"])
    push!(
        box["equations"], JSON.parse(
            """
            {"lhs":"convergence","rhs":{
              "op":"faq","args":[],"output_idx":["i"],"ranges":{"i":{"from":"cell"}},
              "expr":{"op":"+","args":[{"op":"index","args":["z","i"]},
                {"op":"*","args":[{"op":"-","args":["i",1]},{"op":"index","args":["w",1]}]}]}
            }}
            """
        )
    )
    sub = _sg_subcycle(config)
    sub["limits"] = [Dict("max" => 1.0)]
    method = sub["subcycle"]["sequence"][1]["method"]
    method["scale"] = Dict("Box.z" => "Box.s")
    method["converged"] = Dict("rel_change" => "Box.convergence", "tol" => 1.0e-4)
    run, pp = _sg_run(config, model)
    @test run.retcode == "Success"
    z = first(_sg_values(run, pp, "Box.z"))
    @test abs(z + z^3 - 0.25) < 1.0e-8
end

@testset "grouped subcycles refuse increment bindings" begin
    config = JSON.parsefile(joinpath(SG_FIX, "limits.run.json"))
    leaf = _sg_subcycle(config)["subcycle"]["sequence"][2]
    leaf["uses_increment"] = [Dict("from" => "z_solve", "states" => Dict("Box.s" => "Box.z"))]
    @test_throws r"subcycle_group_invalid.*uses_increment" SG.plan(_sg_inputs(config, _sg_model()))
end

struct SGGroupStart <: AbstractVector{Float64}
    values::Vector{Float64}
end
Base.size(u::SGGroupStart) = size(u.values)
Base.copy(u::SGGroupStart) = copy(u.values)
Base.getindex(::SGGroupStart, ::Int) = error("the group merge scanned the start state")

struct SGCancelLimit
    failed::Threads.Atomic{Int}
    calls::Base.RefValue{Int}
end
function SG.frozen_values(l::SGCancelLimit, u, p, t)
    l.calls[] += 1
    l.failed[] = 1
    return [[0.1]]
end

struct SGFailingLimit
    arrived::Threads.Atomic{Int}
    value::Float64
end
function SG.frozen_values(l::SGFailingLimit, u, p, t)
    Threads.atomic_add!(l.arrived, 1)
    while l.arrived[] < 2
        yield()
    end
    return [[l.value]]
end

@testset "groups on threads are the groups one after another (D239)" begin
    for case in ("limits", "faq", "tolerance")
        @testset "$case" begin
            config = JSON.parsefile(joinpath(SG_FIX, "$case.run.json"))
            rc = _sg_inputs(config, _sg_model())
            out = joinpath(dirname(rc), "plan")
            mkpath(out)
            SG.write_plan(SG.plan(rc), out)
            runs = map((1, 2)) do threads
                run, _ = SG.build_plan_run(out; threads)
                SG.forward!(run; history = true)
                run
            end
            serial, threaded = runs
            node = only(n for n in SG.allnodes(threaded.root) if n isa SG.GroupedSubcycleNode)
            @test node.threads == 2
            @test all(>(0), node.costs)
            @test threaded.retcode == serial.retcode == "Success"
            @test reinterpret(UInt64, threaded.u) == reinterpret(UInt64, serial.u)
            @test (threaded.accepted, threaded.rejected, threaded.nf) == (serial.accepted, serial.rejected, serial.nf)
            @test [r.path for r in threaded.tape.records] == [r.path for r in serial.tape.records]
            @test all(zip(threaded.tape.records, serial.tape.records)) do (a, b)
                all(f -> isequal(getfield(a, f), getfield(b, f)), fieldnames(typeof(a)))
            end
            @test _sg_records(threaded)[1].groups == _sg_records(serial)[1].groups
            start = copy(threaded.u0)
            if case == "limits"
                @testset "the merge uses only the groups' writes" begin
                    ctx = SG.ExecCtx(1, 1.0, Dict{String, Int}(), SG.ForwardMode(SG.Tape(), Dict{String, SG.ControllerState}()))
                    # Force the planned limit down its whole-domain path inside the executor tasks.
                    entry = only(node.limits[1].entries)
                    d = threaded.prob.limits[entry].resid
                    for cells in node.cells
                        cells.memo[d.pool] = nothing
                    end
                    state, counts = SG._advance_groups_threaded!(threaded, ctx, node, SGGroupStart(threaded.u0), 0.0, 1.0)
                    @test counts == only(_sg_records(serial)).groups
                    if d.threads > 1
                        @test !isempty(d.serial_pool) && all(w -> w.valid, d.serial_pool)
                    end
                    for x in ("Box.x", "Box.z")
                        d = SG.variable_dofs(serial.prob, x)
                        @test state[d] == serial.u[d]
                    end
                end
                @testset "history through the first failed group" begin
                    for run in runs
                        run.u0[last(SG.variable_dofs(run.prob, "Box.x"))] = Inf
                        SG.forward!(run; history = true)
                    end
                    @test threaded.retcode == serial.retcode == "Unstable"
                    @test threaded.failure == serial.failure
                    @test threaded.accepted == serial.accepted > 0
                    @test (threaded.rejected, threaded.nf) == (serial.rejected, serial.nf)
                    @test [r.path for r in threaded.tape.records] == [r.path for r in serial.tape.records]
                    @test last(threaded.tape.records).retcode == "Unstable"
                    @test occursin("($(last(threaded.tape.records).path))", threaded.failure)
                end
                if Threads.nthreads() > 1
                    @testset "concurrent failures keep the first group's diagnostic" begin
                        threaded.u0 .= start
                        arrived = Threads.Atomic{Int}(0)
                        entry = only(node.limits[1].entries)
                        node.probs[1].limits[entry] = SGFailingLimit(arrived, NaN)
                        node.probs[2].limits[entry] = SGFailingLimit(arrived, -1.0)
                        # Both workers reach their failing limits before either can return.
                        for _ in 1:1000
                            arrived[] = 0
                            SG.forward!(threaded; history = true)
                            @test threaded.retcode == "DtNaN"
                            @test occursin("step limit $entry is NaN", threaded.failure)
                        end
                    end
                end
            end
            if case in ("limits", "tolerance")
                @testset "a later group stops at its next substep" begin
                    # An earlier group's failure becomes visible during the
                    # later group's first limit evaluation.
                    failed = Threads.Atomic{Int}(3)
                    limit = SGCancelLimit(failed, Ref(0))
                    node.probs[2].limits[only(node.limits[2].entries)] = limit
                    grun = SG._group_run(threaded)
                    ctx = SG.ExecCtx(1, 1.0, Dict{String, Int}(), SG.ForwardMode(SG.Tape(), node.controllers[2]))
                    @test SG._run_group(grun, ctx, node, 2, start, 0.0, 1.0, failed) === nothing
                    @test limit.calls[] == 1
                end
            end
        end
    end
end
