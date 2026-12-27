# A grouped subcycle's step-doubling trials (spec/methods.md §18.3) on
# toy_regime_switch (spec/toy-problems.md §1.18), as
# rust/earthsci-integrator/tests/tolerance_trials_runtime.rs tests them:
# `tolerance.hold` holds an observed over each trial (D209), the controller
# takes the child's order (D210), and the first pair is estimated from the
# child's leaves (D211).

using EarthSciIntegrator
using Test
using JSON
@isdefined(REPO) || include("paths.jl")

const TT = EarthSciIntegrator
const TT_FIX = joinpath(PFIX, "toy_regime_switch")

_tt_config(case) = JSON.parsefile(joinpath(TT_FIX, "$case.run.json"))
_tt_model() = JSON.parsefile(joinpath(TT_FIX, _tt_config("hold")["model"]))

function _tt_inputs(config, model)
    dir = mktempdir()
    write(joinpath(dir, "model.esm"), JSON.json(model))
    c = deepcopy(config)
    c["model"] = "model.esm"
    rc = joinpath(dir, "run.json")
    write(rc, JSON.json(c))
    return rc
end

function _tt_run(config, model = _tt_model())
    rc = _tt_inputs(config, model)
    out = joinpath(dirname(rc), "plan")
    mkpath(out)
    TT.write_plan(TT.plan(rc), out)
    run, pp = TT.build_plan_run(out)
    TT.forward!(run; history = true)
    return run, pp, JSON.parsefile(joinpath(out, "plan.json"))
end

function _tt_values(run, pp, x)
    o, e = pp.layout.offset[x], prod(pp.layout.extents[x])
    return run.u[(o + 1):(o + e)]
end

_tt_substeps(run) = sum(sum(r.groups) for r in run.tape.records if r isa TT.SubcycleRecord)

# As rust/earthsci-integrator/tests/first_step.rs tests it.
@testset "a given first step is shrunk where it is too large" begin
    function first_step(value, cap = 1.0)
        c = _tt_config("hold")
        node = c["schedule"]["sequence"][1]
        node["limits"] = Any[Dict("max" => cap)]
        value === nothing || (node["tolerance"]["first_step"] = value)
        run, pp, plan = _tt_run(c)
        for (y, k) in zip(_tt_values(run, pp, "Box.y"), (2.0, 50.0))
            @test y ≈ exp(-2k) rtol = 1.0e-2 atol = 1.0e-7
        end
        groups = [r.groups for r in run.tape.records if r isa TT.SubcycleRecord]
        return get(plan["schedule"]["sequence"][1]["tolerance"], "first_step", nothing), sum(groups), length(groups), run.u
    end
    @test first_step(nothing)[1] === nothing
    written, limit, steps, u = first_step(1.0)
    @test written == 1
    @test limit[2] > 2steps
    written, long, _, ulong = first_step("1 min")
    @test (written, long, ulong) == (60, limit, u)
    written, short, _, _ = first_step(1.0e-6)
    @test written == 1.0e-6
    @test short[1] > limit[1]

    # The slow cell accepts either size. At the cap it takes 128 pairs per second.
    cap = 1 / 128
    _, counts, steps, u = first_step(cap, cap)
    @test counts[1] == 2 * 128 * steps
    _, larger_counts, _, larger_u = first_step(2cap, cap)
    @test (larger_counts, larger_u) == (counts, u)
end

# As rust/earthsci-integrator/tests/unstable_trial.rs tests it.
function _tt_overflow(initial)
    c, model = _tt_config("hold"), _tt_model()
    box = model["models"]["Box"]
    box["variables"]["y"]["default"] = initial
    y = Dict("op" => "index", "args" => ["y", "i"])
    eq = only(e for e in box["equations"] if e["lhs"] isa AbstractDict && e["lhs"]["args"] == ["y"])
    eq["rhs"]["expr"] = Dict("op" => "-", "args" => [1.0e4, Dict("op" => "exp", "args" => [y])])
    node = c["schedule"]["sequence"][1]
    node["limits"] = Any[Dict("max" => 1.0)]
    node["tolerance"]["abstol"] = Dict("Box.x" => 1.0e-8, "Box.y" => 1.0e6)
    return c, model
end

@testset "a trial with a non-finite state is rejected" begin
    run, pp, _ = _tt_run(_tt_overflow(-1000.0)...)
    @test all(isapprox(log(1.0e4); atol = 1.0e-2), _tt_values(run, pp, "Box.y"))
end

@testset "only fixed steps retry before reporting the leaf failure" begin
    # exp(1000) overflows at every size. Start away from zero so the
    # adaptive controller reaches machine precision after a few reductions.
    for adaptive in (false, true)
        c, model = _tt_overflow(1000.0)
        model["solver"]["time_span"]["start"] = 1
        if adaptive
            leaf = c["schedule"]["sequence"][1]["subcycle"]["sequence"][1]
            delete!(leaf, "dt")
            leaf["control"]["dt0"] = 0.1
        end
        was_enabled = profile_enabled()
        profile_reset!()
        profile_enable!()
        try
            run, _, _ = _tt_run(c, model)
            @test run.retcode == "Unstable"
            @test occursin(r"leaf .* ended with Unstable", run.failure)
            trials = only(profile_report()["subcycles"])["trials_by_group"][1]
            @test adaptive ? trials == 1 : trials > 1
        finally
            profile_enable!(was_enabled)
        end
    end
end

@testset "an adaptive leaf that fails before any rejection is not retried" begin
    # A trial of two units of the last place of t = 1: its halves are one unit
    # long, and an adaptive leaf refuses such a first step at once.
    c, model = _tt_overflow(0.0)
    model["solver"]["time_span"]["start"] = 1
    node = c["schedule"]["sequence"][1]
    node["limits"] = [Dict("max" => 2 * eps())]
    leaf = node["subcycle"]["sequence"][1]
    delete!(leaf, "dt")
    leaf["control"]["dt0"] = 0.1
    was_enabled = profile_enabled()
    profile_reset!()
    profile_enable!()
    try
        run, _, _ = _tt_run(c, model)
        @test run.retcode == "Unstable"
        report = profile_report()
        sub = only(report["subcycles"])
        @test (sub["trials_by_group"][1], sub["rejected_by_group"][1]) == (1, 0)
        @test all(l -> l["rejected"] == 0, report["leaves"])
    finally
        profile_enable!(was_enabled)
    end
end

@testset "tolerance.reuse_jacobian (D219)" begin
    # toy_regime_switch's Jacobian does not depend on the step size: reusing
    # it over a trial's start point gives the run without reuse, bit for bit.
    c = _tt_config("hold")
    plain, pp, _ = _tt_run(c)
    c["schedule"]["sequence"][1]["tolerance"]["reuse_jacobian"] = true
    formed, reused = TT.JAC_REUSE_STATS[1][], TT.JAC_REUSE_STATS[2][]
    run, _, _ = _tt_run(c)
    @test run.u == plain.u
    @test _tt_substeps(run) == _tt_substeps(plain)
    @test TT.JAC_REUSE_STATS[1][] > formed
    @test TT.JAC_REUSE_STATS[2][] > reused
    # A Rosenbrock leaf that is no W-method is refused.
    c["schedule"]["sequence"][1]["subcycle"]["sequence"][1]["alg"] = "Rodas4"
    err = try
        _tt_run(c)
        nothing
    catch e
        e
    end
    @test err isa TT.ConfigError && occursin("W-method", err.msg)
end

"""
A held sample's forcing that leaves `left()` in the output of the held
document's pooled workspaces before each sample, as groups running on other
threads do between two samples of this one.
"""
struct _TTLeftovers
    d::Any
    left::Any
    samples::Base.RefValue{Int}
end
function TT.forcing_set_for(f::_TTLeftovers, prog, t::Real, cache::TT.EpochSetRef)
    f.samples[] += 1
    foreach(w -> fill!(w.du, f.left()), f.d.pool)
    return nothing
end

@testset "What other groups leave in a workspace changes no result (D281)" begin
    # y's Jacobian depends on the step size bound to dn, so a Jacobian kept
    # from a longer trial has not the bits of the step's own, and the result
    # shows which steps reused one.
    c, model = _tt_config("hold"), _tt_model()
    box = model["models"]["Box"]
    box["variables"]["dn"] = Dict("type" => "parameter", "default" => 0.0)
    eq = only(e for e in box["equations"] if e["lhs"] isa AbstractDict && e["lhs"]["args"] == ["y"])
    rate = eq["rhs"]["expr"]
    push!(rate["args"], Dict("op" => "+", "args" => Any[1.0, Dict("op" => "*", "args" => Any[4.0, "dn"])]))
    sub = only(c["schedule"]["sequence"])
    only(sub["subcycle"]["sequence"])["bind_dt"] = Dict("Box.dn" => "leaf")
    function outcome(reuse, left = nothing)
        sub["tolerance"]["reuse_jacobian"] = reuse
        rc = _tt_inputs(c, model)
        out = joinpath(dirname(rc), "plan")
        mkpath(out)
        TT.write_plan(TT.plan(rc), out)
        run, pp = TT.build_plan_run(out)
        h = only(TT.values_of_held(pp.prob)).held
        @test h.names == ["Box.on"]
        seen = Ref(0)
        left === nothing || (h.forcing = _TTLeftovers(h.values.resid, left, seen))
        before = (TT.JAC_REUSE_STATS[1][], TT.JAC_REUSE_STATS[2][])
        TT.forward!(run; history = true)
        @test run.retcode == "Success"
        left === nothing || @test seen[] > 0
        return reinterpret(UInt64, run.u), (TT.JAC_REUSE_STATS[1][], TT.JAC_REUSE_STATS[2][]) .- before
    end
    n = Ref(0.0)
    u, counts = outcome(true)
    @test counts[2] > 0
    @test u != first(outcome(false))
    @test outcome(true, () -> 0.0) == (u, counts)
    @test outcome(true, () -> (n[] += 1.0)) == (u, counts)
end

@testset "A group's compact sample serves for reuse (D281)" begin
    # Each cell is a group and the leaf reads the held regime at its own cell,
    # so a sample holds the group's element alone. A key that looks for that
    # element at its position in the whole domain finds none for the second
    # cell and refuses its kept Jacobians (95 reused instead of 334).
    c = _tt_config("hold")
    sub = only(c["schedule"]["sequence"])
    delete!(sub["tolerance"], "hold")
    only(sub["subcycle"]["sequence"])["freeze"] = ["Box.on"]
    plain, _, _ = _tt_run(c)
    sub["tolerance"]["reuse_jacobian"] = true
    before = map(getindex, TT.JAC_REUSE_STATS)
    run, _, _ = _tt_run(c)
    formed, reused = map(getindex, TT.JAC_REUSE_STATS) .- before
    @test formed + reused == 993
    @test reused >= 334
    @test reinterpret(UInt64, run.u) == reinterpret(UInt64, plain.u)
end

@testset "A kept Jacobian is not reused when another cell's held value it reads changed (D281)" begin
    # `y' = -c[next] y` with the rate `c = 1 + d dn` held and `d = (0, 4)`;
    # `dn` is the leaf's step size. A trial's whole step and its first half
    # start from the same state and time, so only the held rate of cell 2
    # tells their Jacobians apart. Cell 1 reads it from another group, and its
    # own rate never changes: a key of the group's own elements would take the
    # wrong Jacobian there.
    op(o, a...) = Dict{String, Any}("op" => o, "args" => Any[a...])
    at(x, i = "i") = op("index", x, i)
    faq(e) = merge(op("faq"), Dict("output_idx" => ["i"], "ranges" => Dict("i" => Dict("from" => "cell")), "expr" => e))
    c, model = _tt_config("hold"), _tt_model()
    box = model["models"]["Box"]
    box["variables"]["dn"] = Dict("type" => "parameter", "default" => 0.0)
    box["variables"]["d"] = Dict("type" => "parameter", "shape" => ["cell"], "default" => [0.0, 4.0])
    box["variables"]["c"] = Dict("type" => "unknown", "shape" => ["cell"])
    eq = only(e for e in box["equations"] if e["lhs"] isa AbstractDict && e["lhs"]["args"] == ["y"])
    eq["rhs"] = faq(op("*", -1, at("c", op("min", op("+", "i", 1), 2)), at("y")))
    push!(box["equations"], Dict("lhs" => "c", "rhs" => faq(op("+", 1.0, op("*", at("d"), "dn")))))
    sub = only(c["schedule"]["sequence"])
    delete!(sub["tolerance"], "hold")
    merge!(only(sub["subcycle"]["sequence"]), Dict("freeze" => ["Box.c", "Box.on"], "bind_dt" => Dict("Box.dn" => "leaf")))
    plain, _, _ = _tt_run(c, model)
    sub["tolerance"]["reuse_jacobian"] = true
    before = map(getindex, TT.JAC_REUSE_STATS)
    run, _, _ = _tt_run(c, model)
    formed, reused = map(getindex, TT.JAC_REUSE_STATS) .- before
    @test formed > 0
    @test reused == 0
    @test reinterpret(UInt64, run.u) == reinterpret(UInt64, plain.u)
end

@testset "A trial Jacobian depends on earlier leaves' writes" begin
    c, model = _tt_config("hold"), _tt_model()
    sub = only(c["schedule"]["sequence"])
    delete!(sub["tolerance"], "hold")
    leaf = only(sub["subcycle"]["sequence"])
    leaf["leaf"] = "decay"
    sub["subcycle"]["sequence"] = [
        Dict("leaf" => "rise", "alg" => "ForwardEuler", "dt" => "step"), leaf,
    ]
    c["operators"] = Dict(
        "rise" => Dict("select" => Dict("variables" => "Box.x")),
        "decay" => Dict("select" => Dict("variables" => "Box.y")),
    )
    eqs = model["models"]["Box"]["equations"]
    eqs[2]["rhs"]["expr"] = 1.0
    eqs[3]["rhs"]["expr"]["args"][2]["args"][1] = "x"
    # The whole step and the first half start the decay leaf from the same
    # y and time, but the rise leaf leaves a different x for each Jacobian.
    plain, _, _ = _tt_run(c, model)
    sub["tolerance"]["reuse_jacobian"] = true
    reused, _, _ = _tt_run(c, model)
    @test plain.retcode == reused.retcode == "Success"
    @test reinterpret(UInt64, plain.u) == reinterpret(UInt64, reused.u)
    @test _tt_substeps(plain) == _tt_substeps(reused)
end

@testset "A mixed map in a tolerance trial reads the pre-map state" begin
    model = Dict(
        "esm" => "2.1.0",
        "metadata" => Dict("name" => "mixed_map"),
        "solver" => Dict("time_span" => Dict("start" => 0, "end" => 1)),
        "models" => Dict(
            "Box" => Dict(
                "variables" => Dict(
                    "x" => Dict("type" => "unknown", "default" => 2.0),
                    "y" => Dict("type" => "unknown", "default" => 0.0),
                    "next" => Dict("type" => "unknown"),
                    "previous" => Dict("type" => "unknown"),
                    "p" => Dict("type" => "parameter", "default" => 0.0),
                ),
                "equations" => [
                    Dict("lhs" => Dict("op" => "D", "args" => ["x"], "wrt" => "t"), "rhs" => 0.0),
                    Dict("lhs" => Dict("op" => "D", "args" => ["y"], "wrt" => "t"), "rhs" => "p"),
                    Dict("lhs" => "next", "rhs" => Dict("op" => "+", "args" => Any["x", 1])),
                    Dict("lhs" => "previous", "rhs" => "x"),
                ],
            )
        ),
    )
    c = Dict(
        "esm_integrator" => string(TT.SPEC_VERSION),
        "operators" => Dict(
            "read" => Dict("select" => Dict("variables" => "Box.y")),
            "update" => Dict("map" => Dict("Box.x" => "Box.next", "Box.p" => "Box.previous")),
        ),
        "step" => Dict("dt" => 1),
        "schedule" => Dict(
            "subcycle" => Dict(
                "sequence" => [
                    Dict("leaf" => "read", "alg" => "ForwardEuler", "dt" => "step"),
                    Dict("map" => "update"),
                ]
            ),
            "limits" => [Dict("max" => 1.0)],
            "resolution" => "none",
            "tolerance" => Dict("reltol" => 1.0, "abstol" => 1.0),
        ),
    )
    run, pp, _ = _tt_run(c, model)
    @test run.retcode == "Success"
    maps = count(r -> r isa TT.MapRecord, run.tape.records)
    @test maps > 0
    @test only(_tt_values(run, pp, "Box.x")) == 2 + maps
    @test run.pcur[findfirst(==("Box.p"), run.prob.pnames)] == 1 + maps
end

@testset "A retry matches the held sample used by the Jacobian" begin
    input = TT.HeldInputs(["phase"], nothing, nothing, nothing, nothing, nothing)
    u, p, t = [1.0], [2.0], 0.0
    task_local_storage(:esi_jac_reuse, TT.TrialJacobians(t)) do
        task_local_storage(:esi_jac_leaf, ("ros", u, p)) do
            sample(phase) = begin
                values = task_local_storage(:esi_held_inputs)
                values[input] = TT.trial_held(() -> [[phase]], input)
                TT._trial_reuse(u)
            end
            TT.with_trial_holds(TT.trial_holds(["phase"])) do
                TT.with_held_inputs() do
                    reuse = sample(0.0)
                    TT._save_trial_jacobian!(reuse, u, t, TT.DenseJacobian(reshape([1.0], 1, 1)))
                    @test TT._trial_jacobian(sample(1.0), u, t) !== nothing
                end
            end
            TT.with_trial_holds(TT.trial_holds(["phase"])) do
                TT.with_held_inputs(() -> sample(1.0))
                # This half-step starts from the old point but uses the new
                # whole-step sample, even though its own phase would be zero.
                TT.with_held_inputs() do
                    @test TT._trial_jacobian(sample(0.0), u, t) === nothing
                end
            end
        end
    end
end

@testset "The Jacobian key shares the invocation's background and parameters" begin
    config = Dict(
        "esm_integrator" => string(TT.SPEC_VERSION), "model" => "toy:forced_decay",
        "step" => Dict("dt" => 1), "schedule" => Dict("leaf" => "decay", "alg" => "ROS2", "dt" => "step"),
    )
    run = TT.build_run(config; tspan = (0.0, 1.0))
    background = copy(run.u0)
    ctx = TT.ExecCtx(1, 1.0, Dict{String, Int}(), TT.ForwardMode(run.tape, run.controllers))
    task_local_storage(:esi_jac_reuse, TT.TrialJacobians(0.0)) do
        TT.advance!(run, ctx, run.root, background, 0.0, 1.0)
        cache = task_local_storage(:esi_jac_reuse)
        at = first(cache.leaves[run.root.id])
        @test at.model === background
        @test at.p === run.p
    end
end

@testset "tolerance.hold entries are checked" begin
    for name in ("Box.x", "Box.nobody")
        c, m = _tt_config("hold"), _tt_model()
        if name == "Box.nobody"
            bx = m["models"]["Box"]
            bx["variables"]["nobody"] = Dict("type" => "unknown", "shape" => ["cell"])
            push!(
                bx["equations"], Dict(
                    "lhs" => "nobody",
                    "rhs" => Dict(
                        "op" => "faq", "output_idx" => ["i"], "args" => [], "ranges" => Dict("i" => Dict("from" => "cell")),
                        "expr" => Dict("op" => "*", "args" => Any[2, Dict("op" => "index", "args" => ["x", "i"])])
                    )
                )
            )
        end
        c["schedule"]["sequence"][1]["tolerance"]["hold"] = ["Box.on", name]
        err = try
            TT.plan(_tt_inputs(c, m))
            nothing
        catch e
            e
        end
        @test err isa TT.PlannerRefusal
        @test err.code == "subcycle_hold_invalid"
        @test err.at == "/schedule/sequence/0/tolerance/hold/1"
    end
end

@testset "an order-two child takes fewer substeps" begin
    n, e = Int[], Float64[]
    for alg in ("ROS2", "BackwardEuler")
        c = _tt_config("hold")
        leaf = c["schedule"]["sequence"][1]["subcycle"]["sequence"][1]
        leaf["alg"] = alg
        alg == "BackwardEuler" && (leaf["implicit_solve"] = "linearized")
        c["schedule"]["sequence"][1]["tolerance"]["reltol"] = 1.0e-6
        run, pp, _ = _tt_run(c)
        y = _tt_values(run, pp, "Box.y")[1]
        push!(e, abs(y - exp(-4.0)) / exp(-4.0))
        push!(n, sum(r.groups[1] for r in run.tape.records if r isa TT.SubcycleRecord))
    end
    @test e[1] <= 1.0e-3 && e[1] < e[2]
    @test 4 * n[1] < n[2]
end

@testset "the first pair is estimated" begin
    c = _tt_config("hold")
    c["schedule"]["sequence"][1]["limits"] = [Dict("max" => 1.0)]
    run, pp, _ = _tt_run(c)
    @test abs(_tt_values(run, pp, "Box.y")[2] - exp(-100.0)) <= 1.0e-7
end

# toy_regime_locate (spec/toy-problems.md §1.19, D212): the regimes Box.on
# (through an operator definition) and Box.fast (elementwise) located by
# their switching functions.
const TL_FIX = joinpath(PFIX, "toy_regime_locate")
_tl_config(case) = JSON.parsefile(joinpath(TL_FIX, "$case.run.json"))
_tl_model() = JSON.parsefile(joinpath(TL_FIX, _tl_config("locate")["model"]))

struct TLCancelChild <: TT.Node
    failed::Threads.Atomic{Int}
    calls::Base.RefValue{Int}
end
function TT.advance!(run::TT.Run, ctx::TT.ExecCtx, child::TLCancelChild, u, a::Float64, b::Float64)
    child.calls[] += 1
    child.failed[] = 1
    return u
end

@testset "tolerance.locate entries are checked" begin
    for (hold, locate) in ((["Box.on"], ["Box.on", "Box.fast"]), (["Box.decay", "Box.on"], ["Box.on", "Box.decay"]))
        c = _tl_config("locate")
        c["schedule"]["sequence"][1]["tolerance"]["hold"] = hold
        c["schedule"]["sequence"][1]["tolerance"]["locate"] = locate
        err = try
            TT.plan(_tt_inputs(c, _tl_model()))
            nothing
        catch e
            e
        end
        @test err isa TT.PlannerRefusal
        @test err.code == "subcycle_locate_invalid"
        @test err.at == "/schedule/sequence/0/tolerance/locate/1"
    end
end

@testset "a located regime switches where it crosses" begin
    loc, pp, p = _tt_run(_tl_config("locate"), _tl_model())
    @testset "tolerance.locate plans a switching document" begin
        t = p["schedule"]["sequence"][1]["tolerance"]
        @test t["locate"] == ["Box.on", "Box.fast"]
        @test t["switching"] == ["Box.on", "Box.fast"]
        @test p["derived"]["derived/trials.switching.esm"]["kind"] == "switching"
        @test p["derived"]["derived/trials.switching.esm"]["operator"] == "trials"
    end
    held, hpp, _ = _tt_run(_tl_config("hold"), _tl_model())
    x, xh = _tt_values(loc, pp, "Box.x"), _tt_values(held, hpp, "Box.x")
    # Past the switch by the bracket and the margin (D312, D303): 2e-4 of a
    # trial of at most 1, times the slope's change, 3.
    @test all(abs.(x .- [5.0, 7.0]) .<= 6.0e-4)
    @test maximum(abs.(x .- [5.0, 7.0])) < maximum(abs.(xh .- [5.0, 7.0]))
    k = [2.0, 50.0]
    ts = log(2.0) ./ k
    ex = 0.5 .* exp.(-2 .* k .* (2.0 .- ts))
    y = _tt_values(loc, pp, "Box.y")
    @test all(abs.(y .- ex) .<= 1.0e-2 .* ex .+ 1.0e-7)
    # The same run again gives the same state, bit for bit.
    again, app, _ = _tt_run(_tl_config("locate"), _tl_model())
    @test _tt_values(again, app, "Box.x") == x && _tt_values(again, app, "Box.y") == y

    @testset "a failed earlier group stops a location before its next run" begin
        node = only(n for n in TT.allnodes(loc.root) if n isa TT.GroupedSubcycleNode)
        ctx = TT.ExecCtx(1, 1.0, Dict{String, Int}(), TT.ForwardMode(TT.Tape(), node.controllers[2]))
        lane = TT.TrialLane(loc, ctx, node, 2, copy(loc.u0), loc.tspan..., nothing)
        for _ in 1:1000
            lane.control.phase in (TT.TRY_FIRST, TT.DONE) && break
            TT.trial_run!(lane)
        end
        @test lane.control.phase === TT.TRY_FIRST
        @test lane.location !== nothing && !lane.location.margin
        child = TLCancelChild(Threads.Atomic{Int}(3), Ref(0))
        push!(lane.child.children, child)
        try
            @test TT._group_tolerance!(lane, nothing, child.failed) === nothing
            @test child.calls[] == 1
            @test lane.control.phase === TT.TRY_SECOND
        finally
            pop!(lane.child.children)
        end
        # A fresh invocation also stops before starting any run.
        iterates = TT.locate_stats()[3]
        ctx = TT.ExecCtx(1, 1.0, Dict{String, Int}(), TT.ForwardMode(TT.Tape(), node.controllers[2]))
        @test TT._group_tolerance!(loc, ctx, node, 2, copy(loc.u0), loc.tspan..., nothing, child.failed, nothing) === nothing
        @test isempty(ctx.mode.tape.records) && TT.locate_stats()[3] == iterates
    end

    @testset "a failed probe restores frozen values once per run" begin
        node = only(n for n in TT.allnodes(loc.root) if n isa TT.GroupedSubcycleNode)
        ctx = TT.ExecCtx(1, 1.0, Dict{String, Int}(), TT.ForwardMode(TT.Tape(), node.controllers[2]))
        lane = TT.TrialLane(loc, ctx, node, 2, copy(loc.u0), loc.tspan..., nothing)
        TT.trial_run!(lane)
        restores = Ref(0)
        push!(lane.frozen, (held = zeros(1), pending = Any[nothing]))
        push!(lane.start.held, ((restores[] += 1; x) for x in 1:1))
        probe = TT.located(lane.control, 0.005, 0.01)
        lane.E = 4.0
        whole = TT.compared(TT.ran_first(TT.ran_whole(probe)), lane.E)
        for t in (whole, TT.whole_ended(whole, true, lane.E))
            lane.control = t
            restores[] = 0
            TT._close_run!(lane, false)
            @test restores[] == 1
        end
    end
end

# The control of the trials alone (spec/methods.md §18.3, §18.6).
function _tc_halves(t, E)
    t.phase === TT.WHOLE && (t = TT.ran_whole(t))
    @test t.phase === TT.FIRST
    return TT.compared(TT.ran_first(t), E)
end

@testset "the trials' control" begin
    @testset "a rejected trial is made again shorter and the last ends at the invocation's end" begin
        t = TT.Trials(0.0, 1.0, 1, false)
        @test t.phase === TT.START && TT.needs_first_pair(t)
        t = TT.started(t, Inf, 5.0, false)
        @test t.phase === TT.WHOLE && t.b == 1.0
        t = _tc_halves(t, 4.0)
        @test t.phase === TT.WHOLE && t.b ≈ 0.45
        t = _tc_halves(t, NaN)
        @test t.b ≈ 0.09
        t = _tc_halves(t, 0.0)
        @test t.phase === TT.START && t.a == t.b && !TT.needs_first_pair(t)
        t = TT.started(t, 0.5, NaN, false)
        @test t.b ≈ 0.59
        t = TT.started(_tc_halves(t, 1.0), Inf, NaN, false)
        @test t.b == 1.0
        @test _tc_halves(t, 0.5).phase === TT.DONE
    end
    @testset "a crossing is located, checked and taken with the two halves alone" begin
        t = _tc_halves(TT.started(TT.Trials(0.0, 1.0, 1, true), Inf, 0.5, false), 0.5)
        @test t.phase === TT.ENDED
        t = TT.try_size(t, 0.25)
        @test TT.run_span(t) == (0.0, 0.125)
        t = TT.tried_first(t)
        @test TT.run_span(t) == (0.125, 0.25)
        t = TT.located(t, 0.2, 0.25)
        @test t.phase === TT.WHOLE && t.b == 0.2 && TT.opens_trial(t) && TT.is_probe(t)
        t = _tc_halves(t, 0.1)
        @test t.phase === TT.FIRST && t.b == 0.25 && TT.opens_trial(t)
        t = _tc_halves(t, 0.0)
        @test t.phase === TT.START && t.a == 0.25
        @test TT.started(t, Inf, NaN, false).b == 0.75   # the size of the trial that crossed
    end
    @testset "a failed check is judged by the quarters" begin
        t = _tc_halves(TT.started(TT.Trials(0.0, 1.0, 1, true), Inf, 1.0, false), 0.5)
        checked = TT.located(t, 0.5, 0.6)
        t = _tc_halves(checked, 9.0)
        @test t.phase === TT.WHOLE_END
        t = TT.whole_ended(t, true, 9.0)
        for k in 1:4
            @test t.phase === TT.QUARTER && TT.run_span(t) == (0.125 * (k - 1), 0.125 * k)
            t = k < 4 ? TT.ran_quarter(t) : TT.judged(t, 0.5)
        end
        @test t.phase === TT.FIRST && t.b == 0.6
        # Without quarters in the regime the first error stands.
        t = TT.whole_ended(_tc_halves(checked, 4.0), false, 4.0)
        @test t.phase === TT.WHOLE && !TT.is_event(t) && t.b ≈ 0.225
    end
    @testset "a start on a threshold is entered by a short run" begin
        t = TT.started(TT.Trials(0.0, 1.0, 1, true), Inf, 0.5, true)
        @test t.phase === TT.ENTER && TT.run_span(t) == (0.0, TT.start_run_size(0.0, 0.5))
        @test TT.entered(t).phase === TT.WHOLE
    end
    @test TT.started(TT.Trials(1.0, 2.0, 1, false), Inf, 1.0e-16, false).phase === TT.TOO_SHORT
end

# The switch locator alone (spec/methods.md §18.6, D214), as
# rust/earthsci-integrator/src/locate.rs tests it: a switch at `r` of a
# trial [a, a + h], the switched test x ≥ r and φ(x, switched).
# The tolerance is near the resolution of the times, where a location is
# hardest.
@testset "location tolerance" begin
    @test TT.location_tol(1.0, 1.5, 1.0e-3) == 5.0e-4
    @test TT.location_tol(-3.0, -1.0, 1.0e-6) == 2.0e-6
    @test TT.location_tol(1.0, 2.0, 1.0e-18) == 4 * eps(2.0)
end
_sl_tol(a, h) = TT.fine_location_tol(a, a + h)
function _sl_locate(a, h, r, φ = nothing)
    tol = _sl_tol(a, h)
    l = φ === nothing ? TT.SwitchLocator(h, tol, Inf, Inf, false) :
        TT.SwitchLocator(h, tol, φ(0.0, false), φ(h, true), true)
    lo = 0.0
    while (x = TT.locator_next(l)) !== nothing
        @assert lo < x < l.hi[1]
        s = x >= r
        TT.locator_update!(l, x, s, φ === nothing ? Inf : φ(x, s))
        s || (lo = x)
    end
    @test l.hi[1] - lo <= tol
    @test lo < r <= l.hi[1]
    return TT.locator_iterates(l)
end
_sl_bisections(a, h) = ceil(Int, log2(h / _sl_tol(a, h)))

@testset "the switch locator" begin
    r = 2.1095343
    # Without monitors: a switch within the first location tolerance of the
    # trial is found by the first iterate, one within the last by the
    # second; near the start, the logarithm of its distance in location
    # tolerances; in the middle, a few more than bisection.
    @test _sl_locate(0.0, 3.4e-5, 1.0e-20) == 1
    @test _sl_locate(40.0, 2.2, 2.2) == 2
    @test _sl_locate(40.0, 2.2, 2.2 - 1.0e-14) == 2
    @test _sl_locate(0.0, 3.4e-5, 300 * 100 * eps(3.4e-5)) <= 16
    @test _sl_locate(40.0, 2.2, r) <= _sl_bisections(40.0, 2.2) + 7
    # Continuous switching functions: a few iterates.
    for (φ, most) in (
            ((x, _) -> r - x, 3),
            ((x, _) -> exp(-3x) - exp(-3r), 10),
            ((x, _) -> r^2 - x^2, 8),
            ((x, _) -> exp(40 * (r - x)) - 1, 18),
            ((x, _) -> min(r - x, 3 * (r + 0.05 - x)), 4),
        )
        @test _sl_locate(40.0, 2.2, r, φ) <= most
    end
    # A switching function that jumps where the regime switches, far from
    # zero or to zero: steered by the side where it is continuous.
    @test _sl_locate(40.0, 2.2, r, (x, s) -> s ? min((r - x) * 1.0e-4, -1.0e-4) : (r - x) * 1.0e-4) <= 4
    @test _sl_locate(40.0, 2.2, r, (x, s) -> s ? -5.0 : (r - x) * 1.0e-8) <= 10
    @test _sl_locate(40.0, 2.2, r, (x, s) -> s ? 0.0 : (r - x) * 1.0e-4) <= 4
    # Misleading monitors: bounded by a few times bisection.
    for φ in ((x, _) -> r - 1.0e-6 - x, (x, _) -> r + 1.0e-6 - x, (x, _) -> (r - x)^3)
        @test _sl_locate(40.0, 2.2, r, φ) <= 3 * _sl_bisections(40.0, 2.2)
    end
end

# toy_regime_locate's variants of rust/earthsci-integrator/tests/locator_iterations.rs:
# a switch at the trial's start (y starts at yc, where `fast`'s switching
# function is zero), and a switching function that jumps at its switch
# (`slow` = (y + d fast < ys), switching with `fast`, its function going
# from 1/4 to -1/4 there).
@testset "located switches at a trial's start and with a jumping function" begin
    k = [2.0, 50.0]
    m = _tl_model()
    m["models"]["Box"]["variables"]["y"]["default"] = 0.5
    run, pp, _ = _tt_run(_tl_config("locate"), m)
    @test all(abs.(_tt_values(run, pp, "Box.x") .- [5.0, 7.0]) .<= 6.0e-4)
    ex = 0.5 .* exp.(-4 .* k)
    @test all(abs.(_tt_values(run, pp, "Box.y") .- ex) .<= 1.0e-2 .* ex .+ 1.0e-7)

    c, m = _tl_config("locate"), _tl_model()
    b = m["models"]["Box"]
    b["variables"]["slow"] = Dict("type" => "unknown", "shape" => ["cell"], "units" => "1")
    b["variables"]["d"] = Dict("type" => "parameter", "default" => -0.5)
    b["variables"]["ys"] = Dict("type" => "parameter", "default" => 0.25)
    push!(
        b["equations"], Dict(
            "lhs" => "slow", "rhs" => Dict(
                "op" => "ifelse", "args" => Any[
                    Dict("op" => "<", "args" => Any[Dict("op" => "+", "args" => Any["y", Dict("op" => "*", "args" => Any["d", "fast"])]), "ys"]), 1, 0,
                ]
            )
        )
    )
    dy = only(e for e in b["equations"] if e["lhs"] isa AbstractDict && e["lhs"]["args"] == ["y"])
    push!(dy["rhs"]["expr"]["args"][3]["args"], Dict("op" => "index", "args" => Any["slow", "i"]))
    t = c["schedule"]["sequence"][1]["tolerance"]
    t["hold"] = ["Box.fast", "Box.on", "Box.slow"]
    t["locate"] = ["Box.on", "Box.fast", "Box.slow"]
    run, pp, _ = _tt_run(c, m)
    @test all(abs.(_tt_values(run, pp, "Box.x") .- [5.0, 7.0]) .<= 6.0e-4)
    ex = 0.5 .* exp.(-3 .* k .* (2.0 .- log(2.0) ./ k))
    @test all(abs.(_tt_values(run, pp, "Box.y") .- ex) .<= 1.0e-2 .* ex .+ 1.0e-7)
end

# A located case with a leading solve: the algebraic z, z + z³ = x per
# cell, solved at each substep's start (`after`).
function _tl_with_leading_solve(case)
    rc, model = _tl_config(case), _tl_model()
    bx = model["models"]["Box"]
    bx["variables"]["z"] = Dict("type" => "unknown", "shape" => ["cell"], "default" => 0.0)
    zi = Dict("op" => "index", "args" => ["z", "i"])
    push!(
        bx["equations"], Dict(
            "lhs" => Dict(
                "op" => "faq", "output_idx" => ["i"], "args" => [], "ranges" => Dict("i" => Dict("from" => "cell")),
                "expr" => Dict(
                    "op" => "-", "args" => [
                        Dict("op" => "+", "args" => [zi, Dict("op" => "^", "args" => [zi, 3])]),
                        Dict("op" => "index", "args" => ["x", "i"]),
                    ]
                ),
            ),
            "rhs" => 0.0,
        )
    )
    # The residual reads x, so `dyn` keeps to the differential terms (their
    # provenance label is the component, the residual's its id).
    rc["operators"]["dyn"]["select"]["terms"] = ["Box"]
    rc["operators"]["alg"] = Dict("select" => Dict("terms" => ["Box.residual[1]"]))
    sub = rc["schedule"]["sequence"][1]
    leaf = sub["subcycle"]["sequence"][1]
    sub["subcycle"]["sequence"] = Any[
        Dict(
            "id" => "z_solve", "solve" => "alg", "unknowns" => ["Box.z"],
            "method" => Dict("newton" => Dict(), "converged" => Dict("residual" => 1.0e-12), "maxiter" => 50),
        ),
        leaf,
    ]
    sub["after"] = "z_solve"
    return rc, model
end

# A trial accepted at the end of the subcycle's interval leaves the state of
# its second run, as without `locate`: the leading nodes are not run at the
# interval's end (the next invocation runs them at its start), and every
# record of theirs is a substep's start, stamped with its length.
@testset "leading nodes at the interval end ($case)" for case in ("locate", "hold")
    rc, model = _tl_with_leading_solve(case)
    run, pp, _ = _tt_run(rc, model)
    substeps = sum(r.n for r in run.tape.records if r isa TT.SubcycleRecord)
    solves = [r for r in run.tape.records if r isa TT.SolveRecord]
    for r in solves
        k = parse(Float64, first(split(r.path, '/')))
        @test r.t < k + 1 && r.dt > 0 && r.t + r.dt <= k + 1 + 1.0e-12
    end
    # One run of the leading nodes per substep.
    @test length(solves) == substeps
    # At the end z is the value solved at the last substep's start, not
    # re-solved at the final x.
    x, z = _tt_values(run, pp, "Box.x"), _tt_values(run, pp, "Box.z")
    @test all(abs.(z .+ z .^ 3 .- x) .> 1.0e-6)
end

# The cross-language runtime golden (tests/conformance/README.md, "Runtime
# goldens"): each case's output states, the subcycles' substep counts per
# group and the leaf records' steps, which pin the first pair (D211), the
# controller (D210) and the held regime (D209). Julia writes it with
# ESI_WRITE_RUNTIME_GOLDENS=1; the Rust suite compares its run with it.
function _tt_runtime(run, pp)
    vars = ["Box.x", "Box.y"]
    outputs = [
        Dict("t" => t, "u" => Dict(v => u[(pp.layout.offset[v] + 1):(pp.layout.offset[v] + prod(pp.layout.extents[v]))] for v in vars))
            for (t, u) in run.outputs
    ]
    subcycles = [Dict("path" => r.path, "t" => r.t, "groups" => r.groups) for r in run.tape.records if r isa TT.SubcycleRecord]
    leaves = [
        Dict("path" => r.path, "t" => r.t, "dt" => r.dt, "steps" => [[s[1], s[2]] for s in r.steps])
            for r in run.tape.records if r isa TT.LeafRecord
    ]
    return Dict("outputs" => outputs, "subcycles" => subcycles, "leaves" => leaves)
end

function _tt_check_golden(case, run, pp)
    got = _tt_runtime(run, pp)
    path = joinpath(TT_FIX, "$case.runtime.json")
    if get(ENV, "ESI_WRITE_RUNTIME_GOLDENS", "") == "1"
        open(io -> JSON.print(io, got, 1), path, "w")
    end
    want = JSON.parsefile(path)
    # Within roundoff: the languages' linear solves may round differently.
    near(a, b) = abs(a - b) <= 1.0e-10 * max(abs(a), abs(b)) + 1.0e-20
    @test length(got["outputs"]) == length(want["outputs"])
    for (g, w) in zip(got["outputs"], want["outputs"])
        @test g["t"] == w["t"]
        for v in keys(w["u"])
            @test all(near.(g["u"][v], Float64.(w["u"][v])))
        end
    end
    @test [(s["path"], s["groups"]) for s in got["subcycles"]] == [(s["path"], Int.(s["groups"])) for s in want["subcycles"]]
    @test length(got["leaves"]) == length(want["leaves"])
    for (g, w) in zip(got["leaves"], want["leaves"])
        @test g["path"] == w["path"]
        @test near(g["t"], w["t"]) && near(g["dt"], w["dt"])
        @test length(g["steps"]) == length(w["steps"])
        @test all(all(near.(a, Float64.(b))) for (a, b) in zip(g["steps"], w["steps"]))
    end
    return
end

@testset "a held regime steps across the switch" begin
    held, pp, p = _tt_run(_tt_config("hold"))
    free, fpp, _ = _tt_run(_tt_config("nohold"))
    @testset "tolerance.hold is planned as a held input" begin
        @test p["schedule"]["sequence"][1]["tolerance"]["hold"] == ["Box.on"]
        @test p["operators"]["dyn"]["held"] == ["Box.on"]
    end
    @test _tt_substeps(held) < _tt_substeps(free)
    @test all(abs.(_tt_values(held, pp, "Box.x") .- [5.0, 7.0]) .<= 1.5)
    @test all(abs.(_tt_values(free, fpp, "Box.x") .- [5.0, 7.0]) .<= 1.0e-2)
    y = _tt_values(held, pp, "Box.y")
    ex = exp.(-2 .* [2.0, 50.0])
    @test all(abs.(y .- ex) .<= 1.0e-2 .* ex .+ 1.0e-7)
    @testset "runtime golden hold" begin
        _tt_check_golden("hold", held, pp)
    end
    @testset "runtime golden nohold" begin
        _tt_check_golden("nohold", free, fpp)
    end
end

@testset "the first pair falls back to the limit" begin
    # §9 with a NaN in the second evaluation is NaN (OrdinaryDiffEqCore's
    # max propagates it); with one in the first it is about eps(t), which
    # has no representable midpoint: the first pair is then the limit (D211).
    tol = TT.Tolerances(1.0e-4, [1.0e-8], [1])
    a = 1.5
    h, nf = TT.initial_step((out, u, t) -> (out[1] = u[1] == 1.0 ? -u[1] : NaN), [1.0], a, 2, tol, 0.0, 0.5)
    @test nf == 2 && isnan(h)
    h, nf = TT.initial_step((out, u, t) -> (out[1] = NaN), [1.0], a, 2, tol, 0.0, 0.5; small = 0.5e-6)
    @test nf == 1 && !(a < a + ((a + h) - a) / 2 < a + h)
    @test TT._first_pair_size(a, h, 0.5) == 0.5
    for h in (NaN, Inf, 0.0, -1.0)
        @test TT._first_pair_size(a, h, 0.5) == 0.5
    end
    @test TT._first_pair_size(a, 0.01, 0.5) == 0.01
    # `small` scales the near-steady estimate.
    est(small) = first(TT.initial_step((out, u, t) -> (out[1] = 1.0e-20 * (1 + u[1])), [0.0], 0.0, 1, tol, 0.0, 1.0e9; small))
    @test est(1.0e-6) ≈ 1.0e-4 rtol = 1.0e-12
    @test est(1.0) ≈ 100.0 rtol = 1.0e-12
end

function _tt_order(config, model = _tt_model())
    rc = _tt_inputs(config, model)
    out = joinpath(dirname(rc), "plan")
    mkpath(out)
    TT.write_plan(TT.plan(rc), out)
    run, _ = TT.build_plan_run(out)
    return run.root.children[1].order
end

@testset "the controller's order is structural" begin
    # D210: the leaf's order only when the child is one leaf that lags
    # nothing; a split substep or a lagged input is first order.
    c = _tt_config("hold")
    @test _tt_order(c) == 2
    be = deepcopy(c)
    leaf = be["schedule"]["sequence"][1]["subcycle"]["sequence"][1]
    leaf["alg"] = "BackwardEuler"
    leaf["implicit_solve"] = "linearized"
    @test _tt_order(be) == 1
    fr = deepcopy(c)
    delete!(fr["schedule"]["sequence"][1]["tolerance"], "hold")
    fr["schedule"]["sequence"][1]["subcycle"]["sequence"][1]["freeze"] = ["Box.on"]
    @test _tt_order(fr) == 1
    two = deepcopy(c)
    two["operators"] = Dict(
        "xdyn" => Dict("select" => Dict("variables" => "Box.x")),
        "ydyn" => Dict("select" => Dict("variables" => "Box.y")),
    )
    l = two["schedule"]["sequence"][1]["subcycle"]["sequence"][1]
    lx, ly = deepcopy(l), deepcopy(l)
    lx["leaf"], ly["leaf"] = "xdyn", "ydyn"
    two["schedule"]["sequence"][1]["subcycle"]["sequence"] = [lx, ly]
    @test _tt_order(two) == 1
end

# toy_regime_jump (spec/toy-problems.md §1.20, D215), as
# rust/earthsci-integrator/tests/regime_jump.rs tests it: where `poor`
# switches, the map after the leaf sets `z` to 0, and in the trial's held
# regime with `z` at 0 the state moves back across the switch. A trial or
# iterate whose midpoint is past the switch counts as crossed, and the event
# trial's error is checked on the pre-switch side. Whatever the trial
# sizes, each cell's switch is located once and the run reaches the exact
# solution.
_tj_model() = JSON.parsefile(joinpath(REPO, "tests", "conformance", "toys", "regime_jump.esm"))
_tj_config(max, reltol) = Dict(
    "esm_integrator" => "0.1.0",
    "model" => "model.esm",
    "operators" => Dict(
        "dyn" => Dict("select" => Dict("variables" => ["Box.x", "Box.z"])),
        "expel" => Dict("map" => Dict("Box.z" => "Box.z_kept")),
    ),
    "step" => Dict("dt" => 4),
    "schedule" => Dict(
        "sequence" => Any[
            Dict(
                "id" => "trials",
                "subcycle" => Dict(
                    "sequence" => Any[
                        Dict(
                            "leaf" => "dyn", "alg" => "ROS2", "dt" => "step", "linsolve" => "dense_lu",
                            "control" => Dict("dt_scope" => "global")
                        ),
                        Dict("map" => "expel"),
                    ]
                ),
                "group" => ["cell"],
                "limits" => Any[Dict("max" => max)],
                "resolution" => "none",
                "tolerance" => Dict(
                    "reltol" => reltol, "abstol" => 1.0e-8, "hold" => ["Box.poor"], "locate" => ["Box.poor"]
                ),
            ),
        ]
    ),
)

@testset "a located switch whose map jumps the state" begin
    k, xc, T = [1.0e-3, 1.3e-3], 0.99, 20.0
    ts = log(1 / xc) ./ k
    exact = xc .* exp.(-k .* (T .- ts) ./ 2)
    first = nothing
    for max in (0.5, 0.45, 0.37, 0.3, 0.23, 0.17), reltol in (1.0e-3, 1.0e-4)
        l0 = TT.locate_stats()[1]
        run, pp, _ = _tt_run(_tj_config(max, reltol), _tj_model())
        located = TT.locate_stats()[1] - l0
        x, z = _tt_values(run, pp, "Box.x"), _tt_values(run, pp, "Box.z")
        # In the regime poor = 0 with z = 0, x grows. The event trial passes
        # the switch by up to 2 reltol of the trial that crossed (D312,
        # D303), at a rate off by 3/2 k x.
        @test all(abs.(x .- exact) .<= 3 .* reltol .* max .* k)
        @test z == [0.0, 0.0]
        @test located == 2
        # The outcome does not depend on the trial sizes beyond that.
        first === nothing && (first = x)
        @test all(abs.(x .- first) .<= 3 .* (reltol * max + 1.0e-3 * 0.5) .* k)
    end
end

@testset "the trial's Jacobian (D273)" begin
    c = _tj_config(0.5, 1.0e-3)
    plain, pp, _ = _tt_run(c, _tj_model())
    x0 = _tt_values(plain, pp, "Box.x")
    # D273: every step of a trial on its start's Jacobian, and the second
    # half of a trial or of a location iterate on the first half's factors:
    # a trial factors once for its whole substep and once for its halves, an
    # iterate once. The leaf's Jacobian is constant, so only the first
    # half's step size in the second half's W moves the result.
    tol = c["schedule"]["sequence"][1]["tolerance"]
    tol["reuse_jacobian"] = true
    f0 = TT.JAC_REUSE_STATS[1][]
    _tt_run(c, _tj_model())
    formed_start = TT.JAC_REUSE_STATS[1][] - f0
    tol["reuse_jacobian"] = "trial"
    f0, l0 = TT.JAC_REUSE_STATS[1][], TT.locate_stats()[1]
    s0 = map(x -> x[], TT.TRIAL_FACTOR_STATS)
    run, pp, p = _tt_run(c, _tj_model())
    first, taken, own = map(x -> x[], TT.TRIAL_FACTOR_STATS) .- s0
    @test first > 0
    @test (taken, own) == (first, 0)
    @test p["schedule"]["sequence"][1]["tolerance"]["reuse_jacobian"] == "trial"
    @test TT.JAC_REUSE_STATS[1][] - f0 < formed_start
    @test TT.locate_stats()[1] - l0 == 2
    @test all(abs.(_tt_values(run, pp, "Box.x") .- x0) .<= 1.0e-12)
    @test _tt_values(run, pp, "Box.z") == [0.0, 0.0]
    # Other values are refused.
    for (key, value) in (("reuse_jacobian", "start"),)
        bad = deepcopy(c)
        bad["schedule"]["sequence"][1]["tolerance"][key] = value
        err = try
            _tt_run(bad, _tj_model())
            nothing
        catch e
            e
        end
        @test err !== nothing
    end
end

# D223: with Forward Euler, which decays faster than the solution, the
# single substep of the check before the switch reaches the switch ahead of
# the two halves the location followed, and the map after the leaf takes the
# new regime there: its difference from the halves is the jump of `z`, not
# an error of the smooth piece. Each cell's switch is still located once.
@testset "a check whose single substep passes the switch" begin
    k, xc, T = [1.0e-3, 1.3e-3], 0.99, 20.0
    ts = log(1 / xc) ./ k
    exact = xc .* exp.(-k .* (T .- ts) ./ 2)
    for max in (0.5, 0.37, 0.23)
        rc = _tj_config(max, 1.0e-4)
        rc["schedule"]["sequence"][1]["subcycle"]["sequence"][1] =
            Dict("leaf" => "dyn", "alg" => "ForwardEuler", "dt" => "step")
        l0 = TT.locate_stats()[1]
        run, pp, _ = _tt_run(rc, _tj_model())
        @test TT.locate_stats()[1] - l0 == 2
        @test _tt_values(run, pp, "Box.z") == [0.0, 0.0]
        @test all(abs.(_tt_values(run, pp, "Box.x") .- exact) .<= 1.0e-5)
    end
end

@testset "the quarter probe keeps the trial Jacobian" begin
    model = _tj_model()
    box = model["models"]["Box"]
    box["variables"]["h"] = Dict("type" => "parameter", "default" => 0.0)
    # Multiply the decay rate by 1 + h so the coarse probe crosses first
    # and its Jacobian differs from the one a quarter would form.
    box["equations"][3]["rhs"]["expr"]["args"][1] = Dict("op" => "-", "args" => [-1, "h"])
    rc = _tj_config(0.5, 1.0e-3)
    sub = rc["schedule"]["sequence"][1]
    sub["subcycle"]["sequence"][1]["bind_dt"] = Dict("Box.h" => "leaf")
    sub["tolerance"]["reuse_jacobian"] = "trial"
    jacobians = map(x -> x[], TT.JAC_REUSE_STATS)
    factors = map(x -> x[], TT.TRIAL_FACTOR_STATS)
    locations = (TT.locate_stats()..., TT.located_margins())
    was_enabled = profile_enabled()
    profile_reset!()
    profile_enable!()
    run, pp, _ = try
        _tt_run(rc, model)
    finally
        profile_enable!(was_enabled)
    end
    factored = sum(l["factorizations"] for l in profile_report()["leaves"])
    formed, reused = map(x -> x[], TT.JAC_REUSE_STATS) .- jacobians
    pairs, taken, own = map(x -> x[], TT.TRIAL_FACTOR_STATS) .- factors
    located, _, iterates, margins = (TT.locate_stats()..., TT.located_margins()) .- locations
    # One per cell: without the probe the jump rejects trial after trial and
    # 71 are located.
    @test located == 2
    @test _tt_values(run, pp, "Box.z") == [0.0, 0.0]
    @test formed == _tt_substeps(run) ÷ 2
    # Every trial and every location iterate is a pair of halves, whose second
    # half takes the first's factors. A location takes one more pair, just past
    # the switch, where its event trial ends (D303); it is counted apart from
    # the iterates. Every trial but the
    # one that crosses a located switch also takes the whole substep. What is
    # left is the two probes' eight quarters: each factors its own matrix, and
    # each uses the Jacobian its accepted pair formed.
    @test (taken, own) == (pairs, 0)
    wholes = pairs - iterates - margins - located
    @test factored == pairs + wholes + 8
    @test reused == 2 * pairs + wholes + 8 - _tt_substeps(run) ÷ 2
end

# toy_regime_fold (spec/toy-problems.md §1.21, D228), as
# rust/earthsci-integrator/tests/regime_fold.rs tests it: `path`'s comparison
# reads the regime `code`, so its switching function jumps where `x` crosses
# `xc`, and `late` switches within a location tolerance of it. The run
# past the switch (D303) sees both, giving `x = t` across trial sizes.
_tf_model() = JSON.parsefile(joinpath(REPO, "tests", "conformance", "toys", "regime_fold.esm"))
_tf_config(max, reltol, hold, locate) = Dict(
    "esm_integrator" => "0.1.0",
    "model" => "model.esm",
    "operators" => Dict("dyn" => Dict("select" => Dict("variables" => ["Box.x"]))),
    "step" => Dict("dt" => 1),
    "schedule" => Dict(
        "sequence" => Any[
            Dict(
                "id" => "trials",
                "subcycle" => Dict(
                    "leaf" => "dyn", "alg" => "ROS2", "dt" => "step", "linsolve" => "dense_lu",
                    "control" => Dict("dt_scope" => "global")
                ),
                "group" => ["cell"],
                "limits" => Any[Dict("max" => max)],
                "resolution" => "none",
                "tolerance" => Dict("reltol" => reltol, "abstol" => 1.0e-8, "hold" => hold, "locate" => locate),
            ),
        ]
    ),
)

@testset "a switch takes the regime past it" begin
    for max in (0.5, 0.37, 0.23), reltol in (1.0e-3, 1.0e-4)
        l0, j0 = TT.locate_stats()[1], TT.located_margins()
        run, pp, _ = _tt_run(_tf_config(max, reltol, ["Box.path", "Box.late"], ["Box.path", "Box.late"]), _tf_model())
        @test TT.locate_stats()[1] - l0 == 2
        @test TT.located_margins() - j0 == 2
        @test all(abs.(_tt_values(run, pp, "Box.x") .- 2.0) .<= 1.0e-9)
    end
end

@testset "an isolated jump stops at the relative tolerance" begin
    model = _tf_model()
    vars = model["models"]["Box"]["variables"]
    vars["eps"]["default"] = 10.0
    vars["rate_drop"]["default"] = 0.0
    rc = _tf_config(0.37, 1.0e-4, ["Box.path", "Box.late"], ["Box.path", "Box.late"])
    n, _, it = TT.locate_stats()
    _tt_run(rc, model)
    n1, _, it1 = TT.locate_stats()
    @test n1 - n == 2
    @test it1 - it <= 40
end

@testset "a jump leaves a separate later threshold inactive" begin
    model = _tf_model()
    vars = model["models"]["Box"]["variables"]
    vars["eps"]["default"] = 1.0e-8
    vars["rate_drop"]["default"] = 1.0
    vars["xc"]["default"] = [0.7, 1.4]
    rc = _tf_config(0.37, 1.0e-4, ["Box.path", "Box.late"], ["Box.path", "Box.late"])
    run, pp, _ = _tt_run(rc, model)
    @test _tt_values(run, pp, "Box.x") ≈ [0.7, 1.4] atol = 1.0e-8 rtol = 0
    # The two thresholds in one regime, 0, 1 and 2, with x stalled at 1: one
    # element switches, and two of its switching functions.
    op(name, args...) = Dict("op" => name, "args" => Any[args...])
    at(v) = op("index", v, "i")
    for e in model["models"]["Box"]["equations"]
        if e["lhs"] == "path"
            first_step = op("ifelse", op(">", at("x"), at("xc")), 1, 0)
            e["rhs"]["expr"] = op("ifelse", op(">", at("x"), op("*", at("xc"), op("+", 1, "eps"))), 2, first_step)
        elseif e["lhs"] isa AbstractDict
            e["rhs"]["expr"] = op("-", 1, op("*", at("path"), op("-", 2, at("path"))))
        end
    end
    run, pp, _ = _tt_run(_tf_config(0.37, 1.0e-4, ["Box.path"], ["Box.path"]), model)
    @test _tt_values(run, pp, "Box.x") ≈ [0.7, 1.4] atol = 1.0e-8 rtol = 0

    # With no monitor (late's comparison starts at zero), the first
    # probe at 1e-4 sees path alone and the margin sees late alone.
    model = _tf_model()
    vars = model["models"]["Box"]["variables"]
    vars["x"]["default"] = 1.0
    vars["xc"]["default"] = [1.00005, 1.00005]
    vars["rate_drop"]["default"] = 1.0
    for e in model["models"]["Box"]["equations"]
        if e["lhs"] == "path"
            e["rhs"]["expr"]["args"][1]["args"][1] = op("-", at("code"), at("late"))
        elseif e["lhs"] == "late"
            product = op("*", op("-", at("x"), 1), op("-", at("x"), 1.000100005))
            e["rhs"]["expr"]["args"][1] = op(">", product, 0)
        end
    end
    flags = ["Box.path", "Box.late"]
    run, pp, _ = _tt_run(_tf_config(1.0, 1.0e-4, flags, flags), model)
    @test _tt_values(run, pp, "Box.x") ≈ [1.00005, 1.00005] atol = 2.0e-8 rtol = 0

    # `path` alone at that probe's midpoint, neither at its end, `late` alone
    # at the margin: `code` is 1 for x - 1 in (4e-5, 6e-5], 2 past 1.00005e-4
    # and else 0, and an `==` has no switching function to narrow the bracket.
    past(o, a, b) = op("ifelse", op(">", at("x"), 1.0 + o), a, b)
    is(v) = op("ifelse", op("==", at("code"), v), 1, 0)
    for e in model["models"]["Box"]["equations"]
        if e["lhs"] == "code"
            e["rhs"]["expr"] = past(1.00005e-4, 2, past(6.0e-5, 0, past(4.0e-5, 1, 0)))
        elseif e["lhs"] == "path"
            e["rhs"]["expr"] = is(1)
        elseif e["lhs"] == "late"
            e["rhs"]["expr"] = is(2)
        end
    end
    run, pp, _ = _tt_run(_tf_config(1.0, 1.0e-4, flags, flags), model)
    @test _tt_values(run, pp, "Box.x") ≈ [1.00004, 1.00004] atol = 2.0e-8 rtol = 0
end

@testset "a located regime that only held ones read need not be held" begin
    # `code` is read by `path`'s definition alone, which is held.
    c = _tf_config(0.5, 1.0e-4, ["Box.path", "Box.late"], ["Box.path", "Box.late", "Box.code"])
    @test TT.plan(_tt_inputs(c, _tf_model())) !== nothing
    # The frozen RHS reads code directly, even though the primary leaf
    # reaches it only through held path.
    model = _tf_model()
    box_model = model["models"]["Box"]
    box_model["variables"]["y"] = Dict("type" => "unknown", "shape" => ["cell"], "default" => 0.0)
    push!(
        box_model["equations"], Dict(
            "lhs" => Dict("op" => "D", "args" => ["y"], "wrt" => "t"),
            "rhs" => Dict(
                "op" => "faq", "output_idx" => ["i"], "args" => [],
                "ranges" => Dict("i" => Dict("from" => "cell")),
                "expr" => Dict("op" => "index", "args" => ["code", "i"]),
            ),
        ),
    )
    c["operators"]["frozen_dyn"] = Dict("select" => Dict("variables" => ["Box.y"]))
    c["schedule"]["sequence"][1]["subcycle"]["frozen"] = ["frozen_dyn"]
    err = try
        TT.plan(_tt_inputs(c, model))
        nothing
    catch e
        e
    end
    @test err isa TT.PlannerRefusal
    @test err.code == "subcycle_locate_invalid"
    @test err.at == "/schedule/sequence/0/tolerance/locate/2"

    # `late` is read by the leaf: located, it must be held.
    c = _tf_config(0.5, 1.0e-4, ["Box.path"], ["Box.path", "Box.late"])
    err = try
        TT.plan(_tt_inputs(c, _tf_model()))
        nothing
    catch e
        e
    end
    @test err isa TT.PlannerRefusal
    @test err.code == "subcycle_locate_invalid"
    @test err.at == "/schedule/sequence/0/tolerance/locate/1"
end

@testset "event error is controlled after a cancelling trial" begin
    fixture(name) = JSON.parsefile(joinpath(REPO, "tests", "conformance", "toys", "$name.esm"))
    rc = Dict(
        "esm_integrator" => "0.1.0",
        "model" => "model.esm",
        "operators" => Dict("dyn" => Dict("select" => Dict("variables" => ["Box.x", "Box.z"]))),
        "step" => Dict("dt" => 1),
        "schedule" => Dict{String, Any}(
            "subcycle" => Dict("leaf" => "dyn", "alg" => "ForwardEuler", "dt" => "step"),
            "tolerance" => Dict(
                "reltol" => 1.0e-7, "abstol" => 1.0e-7, "error_outputs" => true,
                "hold" => ["Box.before"], "locate" => ["Box.before"]
            ),
        ),
    )
    run, pp, _ = _tt_run(rc, fixture("regime_event_error"))
    # Both first-trial estimates are zero, and an unchecked event trial
    # would leave z at 3/256 instead of 1/64.
    @test abs(only(_tt_values(run, pp, "Box.z")) - 1 / 64) < 5.0e-4

    # The coarse endpoint has crossed, but the error is smooth quadrature.
    run, pp, _ = _tt_run(rc, fixture("regime_event_smooth_error"))
    exact = 0.015594615780424856
    @test abs(only(_tt_values(run, pp, "Box.z")) - exact) < 5.0e-4

    # An insoluble leading solve on the coarse endpoint is harmless both
    # when a probe passes and when it is rejected and retried.
    rc["operators"]["dyn"] = Dict("select" => Dict("terms" => ["Box"]))
    rc["operators"]["alg"] = Dict("select" => Dict("terms" => ["Box.residual[1]"]))
    schedule = rc["schedule"]
    schedule["subcycle"] = Dict(
        "sequence" => [
            Dict(
                "id" => "q_solve", "solve" => "alg", "unknowns" => ["Box.q"],
                "method" => Dict("newton" => Dict(), "converged" => Dict("residual" => 1.0e-12), "maxiter" => 8)
            ),
            schedule["subcycle"],
        ]
    )
    schedule["after"] = "q_solve"
    schedule["limits"] = [Dict("max" => 1)]
    run, pp, _ = _tt_run(rc, fixture("regime_event_probe_solve"))
    @test abs(only(_tt_values(run, pp, "Box.z")) - exact) < 5.0e-4
    schedule["tolerance"]["abstol"] = 0.1
    run, pp, _ = _tt_run(rc, fixture("regime_event_probe_solve"))
    @test abs(only(_tt_values(run, pp, "Box.z")) - 0.011895671726826151) < 1.0e-8
end

# rust/earthsci-integrator/tests/regime_jump.rs tests the same (D303).
@testset "an amount at its limit after a switch" begin
    function at_limit(toy, states, flags; reltol = 1.0e-6)
        rc = Dict(
            "esm_integrator" => "0.1.0",
            "model" => "model.esm",
            "operators" => Dict("dyn" => Dict("select" => Dict("variables" => states))),
            "step" => Dict("dt" => 0.1),
            "schedule" => Dict{String, Any}(
                "id" => "trials",
                "subcycle" => Dict("leaf" => "dyn", "alg" => "ROS2", "dt" => "step", "linsolve" => "dense_lu"),
                "limits" => [Dict("max" => 0.05)],
                "tolerance" => Dict("reltol" => reltol, "abstol" => 1.0e-8, "hold" => flags, "locate" => flags),
            ),
        )
        before = TT.locate_stats()[1]
        run, pp, _ = _tt_run(rc, JSON.parsefile(joinpath(REPO, "tests", "conformance", "toys", toy)))
        return only(_tt_values(run, pp, "Box.s")), only(_tt_values(run, pp, "Box.r")), TT.locate_stats()[1] - before
    end
    s, r, located = at_limit("regime_used_up.esm", ["Box.s", "Box.z", "Box.q", "Box.r"], ["Box.on", "Box.late"])
    @test abs(s - (0.01 + 0.01 * (1.0e-5 * 0.08 - 0.08^2 / 2))) < 2.0e-8
    @test abs(r - 0.04) < 1.0e-7
    @test located == 2
    s, r, located = at_limit("regime_two_tests.esm", ["Box.s", "Box.r"], ["Box.dry", "Box.on"])
    @test abs(s - 0.01) < 1.1e-8
    @test abs(r - 0.08) < 1.1e-7
    @test located == 1

    # A reltol below the location share brackets the switch more closely
    # (D312) than the margin passes it. Its immediate reversal is held for the next 0.05 trial.
    _, r, located = at_limit("regime_pulse.esm", ["Box.s", "Box.r"], ["Box.on"]; reltol = 1.0e-14)
    @test abs(r - 0.05) < 1.0e-12
    @test located == 1
end

@testset "located regimes are compared without boxing" begin
    TR = EarthSciIntegrator
    loc = TR.GroupLocate(nothing, ["M.a", "M.b"], Int[], TR.HeldInputs[])
    values(n) = Any[fill(1.0, n), fill(NaN, n)]
    a, b = values(4), values(4)
    @test TR.locate_changed(loc, Any[nothing, nothing], a, b) == [false, false]
    b[1][3], b[2][2] = 2.0, 0.0
    @test TR.locate_changed(loc, Any[nothing, nothing], a, b) == [true, true]
    # Only the elements a mask holds count.
    @test TR.locate_changed(loc, Any[[true, true, false, true], BitVector([0, 1, 0, 0])], a, b) == [false, true]
    # The comparison is of bits: a signed zero is a change.
    @test TR.locate_changed(loc, Any[nothing, nothing], Any[[0.0], [0.0]], Any[[-0.0], [0.0]]) == [true, false]
    function bytes(n)
        masks, x, y = Any[fill(true, n), nothing], values(n), values(n)
        TR.locate_changed(loc, masks, x, y)
        return @allocated TR.locate_changed(loc, masks, x, y)
    end
    @test bytes(4000) == bytes(40)
end

@testset "located trials visit only active elements and reuse unchanged masks" begin
    TR = EarthSciIntegrator
    loc = TR.GroupLocate(nothing, ["M.a"], [1], TR.HeldInputs[])
    for n in (40, 4000)
        a = Any[ones(n), ones(n)]
        visits = Ref(0)
        active = ((visits[] += 1; e) for e in (n,))
        masks = Any[active, [n]]
        _, all_changed, changed = TR.locate_trial_changes(loc, masks, nothing, a, a, a)
        @test changed == all_changed == [false]
        @test visits[] == 2 # one element each at the endpoint and midpoint
    end

    a = Any[ones(3), ones(3)]
    b = Any[[2.0, 2.0, 2.0], -ones(3)]
    @test !TR.locate_on_threshold(loc, Any[[2], [2]], Any[a[1], [0.0, 1.0, 0.0]])
    @test TR.locate_on_threshold(loc, Any[[2], [2]], Any[a[1], [1.0, 0.0, 1.0]])
    post = Any[[1.0, 2.0, 1.0]]
    masks = Any[[2, 3], [2, 3]]
    live, all_changed, changed = TR.locate_trial_changes(loc, masks, (a, post), a, b, a)
    @test TR.locate_monitors(loc, live, changed, a, b) == [(2, 3, 1.0)]
    endpoint = Any[b[1], [1.0, 1.0, -1.0]]
    @test TR.locate_monitors(loc, masks, changed, a, endpoint, b) == [(2, 3, 1.0), (2, 2, 1.0)]
    live, all_changed, changed = TR.locate_trial_changes(loc, masks, (a, b), a, a, b)
    @test all_changed == [true]
    @test changed == [false]
end

# rust/earthsci-integrator/tests/regime_threshold_start.rs tests the same (D315).
@testset "a start on a threshold" begin
    flags = ["Box.on", "Box.along", "Box.back"]
    rc = Dict(
        "esm_integrator" => "0.1.0",
        "model" => "model.esm",
        "operators" => Dict("dyn" => Dict("select" => Dict("variables" => ["Box.$x" for x in "srzcqvw"]))),
        "step" => Dict("dt" => 0.1),
        "schedule" => Dict{String, Any}(
            "id" => "trials",
            "subcycle" => Dict("leaf" => "dyn", "alg" => "ROS2", "dt" => "step", "linsolve" => "dense_lu"),
            "limits" => [Dict("max" => 0.05)],
            "tolerance" => Dict{String, Any}("reltol" => 1.0e-6, "abstol" => 1.0e-8, "hold" => flags, "locate" => flags),
        ),
    )
    for first_pair in (false, true), reuse in (nothing, "trial")
        config = deepcopy(rc)
        model = JSON.parsefile(joinpath(REPO, "tests", "conformance", "toys", "regime_threshold_start.esm"))
        tol = config["schedule"]["tolerance"]
        # Both D211 estimates exceed the cap, so the first pair spans q's return.
        if first_pair
            model["models"]["Box"]["variables"]["r"]["default"] = 1
            tol["abstol"] = 1000
        end
        reuse === nothing || (tol["reuse_jacobian"] = reuse)
        before = TT.locate_stats()[1]
        run, pp, _ = _tt_run(config, model)
        @test TT.locate_stats()[1] - before == 1
        if first_pair
            leaf = first(r for r in run.tape.records if r isa TT.LeafRecord)
            @test abs(2 * leaf.dt - 0.04) < 1.0e-8
        end
        for (name, exact) in ("s" => 0.2, "r" => (first_pair ? 1.1 : 0.1), "z" => 0.0, "c" => 0.1, "w" => 0.04)
            @test abs(only(_tt_values(run, pp, "Box.$name")) - exact) < 1.0e-8
        end
    end
end
