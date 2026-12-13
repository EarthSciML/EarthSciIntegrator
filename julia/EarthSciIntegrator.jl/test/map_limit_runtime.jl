# A plan's maps and step limits (D132; spec/plan.md §6.8, spec/run-config.md
# §3.2, §4.8, §5) on toy_source_decay_map (spec/toy-problems.md §1.6).

using EarthSciIntegrator
using Test
using JSON
@isdefined(REPO) || include("paths.jl")

const ML = EarthSciIntegrator

function _sdm_run(case; edit = nothing)
    out = mktempdir()
    rc = joinpath(PFIX, "toy_source_decay_map", "$case.run.json")
    if edit !== nothing
        d = JSON.parsefile(rc)
        d["model"] = joinpath(PFIX, "toy_source_decay_map", d["model"])
        edit(d)
        rc = joinpath(mktempdir(), "$case.run.json")
        write(rc, JSON.json(d))
    end
    ML.write_plan(ML.plan(rc), out)
    run, pp = ML.build_plan_run(out)
    ML.forward!(run; history = true)
    return run, pp
end

# a = 1, r = 0.5, cfl = 0.5; the map u ← u e^{-rΔ}, ForwardEuler u + aΔ.
_sdm_step(u, Δ) = (u + 1.0 * Δ) * exp(-1 * 0.5 * Δ)

@testset "planned map and limits" begin
    @testset "map" begin
        run, pp = _sdm_run("map")
        @test run.retcode == "Success"
        u = 0.0
        for k in 0:7
            u = _sdm_step(u, 0.5)
        end
        @test run.outputs[end][1] == 4.0
        @test only(run.outputs[end][2]) ≈ u rtol = 1.0e-14
        @test run.reasons == fill("step.dt", 8)
    end
    @testset "limits" begin
        run, pp = _sdm_run("limits")
        @test run.retcode == "Success"
        # spec/run-config.md §5 by hand: min(cfl/(1+u), 0.3), floored at 0.01.
        u, t, bounds, reasons = 0.0, 0.0, [0.0], String[]
        while t != 4.0
            L, src = 0.5 / (1 + u), "Box.dtcap"
            0.3 < L && ((L, src) = (0.3, "max"))
            L = max(0.01, 0.01 * floor(L / 0.01))
            h, reason = L <= 4.0 - t ? (L, src) : (4.0 - t, "tstop")
            h, isstop = ML.stop_rule(t, h, 4.0)
            tb = isstop ? 4.0 : t + h
            u = _sdm_step(u, tb - t)
            push!(bounds, tb)
            push!(reasons, reason)
            t = tb
        end
        @test run.bounds == bounds
        @test run.reasons == reasons
        @test "max" in reasons && "Box.dtcap" in reasons
        @test only(run.outputs[end][2]) == u
        # The tape replays the run exactly.
        ur, _, _ = ML.replay(run)
        @test ur == run.u
    end
    @testset "subcycle" begin
        run, pp = _sdm_run("subcycle")
        @test run.retcode == "Success"
        u = 0.0
        nsub = Int[]
        for k in 0:3
            a, n = Float64(k), 0
            while a != k + 1.0
                h, isstop = ML.stop_rule(a, min(0.5 / (1 + u), k + 1.0 - a), k + 1.0)
                b = isstop ? k + 1.0 : a + h
                u += 1.0 * (b - a)
                a, n = b, n + 1
            end
            push!(nsub, n)
            u *= exp(-1 * 0.5 * 1.0)
        end
        @test only(run.outputs[end][2]) == u
        @test [r.n for r in run.tape.records if r isa ML.SubcycleRecord] == nsub
    end
    # D142: a subcycle's own resolution (0.05 s) instead of step.resolution
    # (0.1 s), or none; the state is exact either way (a constant source),
    # the substeps differ.
    @testset "subcycle resolution $case" for (case, n) in (("subcycle_own_resolution", [3, 5, 6, 6]), ("subcycle_no_resolution", [3, 4, 5, 6]))
        run, pp = _sdm_run(case)
        @test run.retcode == "Success"
        @test [r.n for r in run.tape.records if r isa ML.SubcycleRecord] == n
    end
    # spec/run-config.md §4.9: the map under `every`, period 1 s, on 0.5 s
    # macro steps: it fires on [0, 0.5), [1, 1.5), [2, 2.5), [3, 3.5), each
    # time over the time since its previous firing ended (D48).
    @testset "every" begin
        run, pp = _sdm_run("map"; edit = d -> (d["schedule"]["sequence"][2] = Dict("every" => Dict("map" => "decay"), "period" => 1)))
        @test run.retcode == "Success"
        u, last = 0.0, 0.0
        for k in 0:7
            ta, tb = 0.5k, 0.5(k + 1)
            u += 0.5
            if k % 2 == 0
                u *= exp(-1 * 0.5 * (tb - last))
                last = tb
            end
        end
        @test only(run.outputs[end][2]) ≈ u rtol = 1.0e-14
        ur, _, _ = ML.replay(run)
        @test ur == run.u
    end
    @testset "maps sample at the current firing" begin
        rc = joinpath(CONF, "run-configs", "valid", "every-map-clock.run.json")
        out = mktempdir()
        ML.write_plan(ML.plan(rc), out)
        run, pp = ML.build_plan_run(out)
        ML.forward!(run; history = true)
        @test run.retcode == "Success"
        t, u = run.outputs[end]
        @test t == 96.0
        # The last firing is at 77, in the step beginning at 72. The previous
        # firing's step ended at 60, giving an accumulated dt of 24.
        for (name, expected) in (
                ("Box.clock_time", 72.0), ("Box.duration", 24.0), ("Box.state_sample", 72.0),
                ("Box.step_time", 84.0), ("Box.subcycle_time", 78.0), ("Box.wrapped_time", 72.0),
            )
            @test only(u[ML.layout_dofs(pp, [name])]) == expected
        end
        tape = ML.read_tape(ML.tape_string(run.tape))
        substeps = [(r.t, r.dt, r.eval_time) for r in tape.records if r isa ML.MapRecord && startswith(r.path, "6/capture_substep_time")]
        @test substeps == [(60.0, 6.0, 72.0), (66.0, 6.0, 72.0), (72.0, 6.0, nothing), (78.0, 6.0, nothing)]
        ur, _, _ = ML.replay(run; tape)
        @test ur == run.u

        legacy = ML.Tape()
        for r in tape.records
            push!(legacy, r isa ML.MapRecord ? ML.MapRecord(r.path, r.t, r.dt, r.mask) : r)
        end
        ur, _, _ = ML.replay(run; tape = ML.read_tape(ML.tape_string(legacy)))
        @test only(ur[ML.layout_dofs(pp, ["Box.clock_time"])]) == 60.0
        @test only(ur[ML.layout_dofs(pp, ["Box.wrapped_time"])]) == 60.0
    end
    @testset "limits after a solve node (D138)" begin
        # toy_solve_limit (spec/toy-problems.md §1.13): lim = 0.1/(z + 0.01)
        # with z + z³ = 1, evaluated after the solve.
        z = 0.6823278038280195
        function _run(case; history = true)
            out = mktempdir()
            ML.write_plan(ML.plan(joinpath(PFIX, "toy_solve_limit", "$case.run.json")), out)
            run, pp = ML.build_plan_run(out)
            ML.forward!(run; history)
            return run, pp
        end
        run, pp = _run("after")
        @test run.retcode == "Success"
        Δ = diff(run.bounds)
        @test length(Δ) == 8 && all(abs.(Δ[1:7] .- 0.14) .< 1.0e-12) && abs(Δ[8] - 0.02) < 1.0e-12
        @test run.reasons == vcat(fill("Box.lim", 7), ["tstop"])
        sd = [r.dt for r in run.tape.records if r isa ML.SolveRecord]
        @test sd == Δ
        x = run.outputs[end][2][ML.layout_dofs(pp, ["Box.x"])]
        @test only(x) ≈ prod(1 .- z .* Δ) atol = 1.0e-12
        ur, _, _ = ML.replay(run)
        @test ur == run.u
        lean, _ = _run("after"; history = false)
        @test lean.retcode == "Success"
        @test lean.u == run.u && lean.outputs == run.outputs
        @test (lean.accepted, lean.rejected, lean.nf) == (run.accepted, run.rejected, run.nf)
        @test lean.bounds == [0.0, 1.0] && isempty(lean.reasons)
        @test length(lean.checkpoints) == 2 && isempty(lean.tape.records)
        run, pp = _run("before")
        @test run.reasons == ["max"] && run.bounds == [0.0, 1.0]
        @test only(run.outputs[end][2][ML.layout_dofs(pp, ["Box.x"])]) ≈ 1 - z atol = 1.0e-12
        e = try
            ML.plan(joinpath(CONF, "plans", "refusals", "step-after-not-solve", "run.json"))
            nothing
        catch x
            x
        end
        @test e isa ML.PlannerRefusal && (e.code, e.at) == ("step_after_invalid", "/step/after")
    end
    @testset "an algebraic operator solved at several nodes (D201)" begin
        # toy_resolve_decay (spec/toy-problems.md §1.17): 2z = x, x' = -z,
        # ForwardEuler steps; each solve sets z = x/2 from the x it finds.
        function _run(case)
            out = mktempdir()
            ML.write_plan(ML.plan(joinpath(PFIX, "toy_resolve_decay", "$case.run.json")), out)
            run, pp = ML.build_plan_run(out)
            ML.forward!(run; history = true)
            return run, pp
        end
        for (case, x1, nsolve) in (("resolve", 0.5625, 4), ("subcycle", 0.586181640625, 8))
            run, pp = _run(case)
            @test run.retcode == "Success"
            u = run.outputs[end][2]
            @test only(u[ML.layout_dofs(pp, ["Box.x"])]) ≈ x1 atol = 1.0e-14
            # The last solve saw the x the last leaf left.
            @test only(u[ML.layout_dofs(pp, ["Box.z"])]) ≈ x1 / 2 atol = 1.0e-12
            recs = [r for r in run.tape.records if r isa ML.SolveRecord]
            @test length(recs) == nsolve
            ur, _, _ = ML.replay(run)
            @test ur == run.u
        end
        e = try
            ML.plan(joinpath(CONF, "plans", "refusals", "solve-nodes-frozen-differ", "run.json"))
            nothing
        catch x
            x
        end
        @test e isa ML.PlannerRefusal && (e.code, e.at) == ("solve_nodes_inconsistent", "/schedule/sequence/1/method")
    end
    @testset "a subcycle sized by an expression limit after its solve (D182)" begin
        # toy_subcycle_limit (spec/toy-problems.md §1.14): zlim = 0.1/(z + 0.01),
        # its minimum over the cells, after the solve of z + z³ = c.
        z = [0.2367329038645632, 0.6823278038280195, 1.0]
        function _run(case; edit = nothing)
            fixture = joinpath(PFIX, "toy_subcycle_limit")
            rc = joinpath(fixture, "$case.run.json")
            out = mktempdir()
            if edit !== nothing
                config = JSON.parsefile(rc)
                config["model"] = joinpath(fixture, config["model"])
                edit(config)
                rc = joinpath(out, "edited.run.json")
                write(rc, JSON.json(config))
            end
            ML.write_plan(ML.plan(rc), joinpath(out, "plan"))
            run, pp = ML.build_plan_run(joinpath(out, "plan"))
            ML.forward!(run; history = true)
            return run, pp
        end
        for case in ("after", "scalar")
            run, pp = _run(case)
            @test run.retcode == "Success"
            @test [r.n for r in run.tape.records if r isa ML.SubcycleRecord] == [12]
            sd = [r.dt for r in run.tape.records if r isa ML.SolveRecord]
            @test length(sd) == 12 && all(abs.(sd[1:11] .- 0.09) .< 1.0e-12) && abs(sd[12] - 0.01) < 1.0e-12
            x = run.outputs[end][2][ML.layout_dofs(pp, ["Box.x"])]
            @test all(abs.(x .- (1 .- 0.09 .* z) .^ 11 .* (1 .- 0.01 .* z)) .< 1.0e-12)
            ur, _, _ = ML.replay(run)
            @test ur == run.u
        end
        run, pp = _run(
            "after"; edit = rc -> begin
                rc["time"] = Dict("start" => -1.0, "end" => 0.2)
                rc["step"]["dt"] = 2.0
                rc["schedule"]["limits"] = [Dict("max" => 2.0)]
            end
        )
        @test run.retcode == "Success"
        @test run.bounds == [-1.0, 0.2]
        @test [r.n for r in run.tape.records if r isa ML.SubcycleRecord] == [1]
        ur, _, _ = ML.replay(run)
        @test ur == run.u
        # A map among the leading nodes (D196): seed sets x ← k = z + 0.01
        # after the solve, and the limit 0.1/x reads what the map leaves.
        run, pp = _run("after_map")
        @test run.retcode == "Success"
        l = 0.1 / (1.0 + 0.01)
        a, dts = 0.0, Float64[]
        while a != 1.0
            h, isstop = ML.stop_rule(a, l <= 1.0 - a ? l : 1.0 - a, 1.0)
            b = isstop ? 1.0 : a + h
            push!(dts, b - a)
            a = b
        end
        @test [r.n for r in run.tape.records if r isa ML.SubcycleRecord] == [length(dts)]
        leafdt = [r.dt for r in run.tape.records if r isa ML.LeafRecord]
        @test length(leafdt) == length(dts) && all(abs.(leafdt .- dts) .< 1.0e-12)
        # The map's records carry the substep it leads.
        @test [r.dt for r in run.tape.records if r isa ML.MapRecord] == leafdt
        x = run.outputs[end][2][ML.layout_dofs(pp, ["Box.x"])]
        @test all(abs.(x .- (z .+ 0.01) .* (1 .- dts[end] .* z)) .< 1.0e-12)
        ur, _, _ = ML.replay(run)
        @test ur == run.u
        run, pp = _run("before")
        @test [r.n for r in run.tape.records if r isa ML.SubcycleRecord] == [1]
        @test all(abs.(run.outputs[end][2][ML.layout_dofs(pp, ["Box.x"])] .- (1 .- z)) .< 1.0e-12)
        for (dir, code, at) in (("subcycle-after-not-solve", "step_after_invalid", "/schedule/after"), ("subcycle-after-map-bind-dt", "step_after_invalid", "/schedule/after"), ("limit-expr-array-faq", "limit_expr_invalid", "/schedule/limits/0/expr"))
            e = try
                ML.plan(joinpath(CONF, "plans", "refusals", dir, "run.json"))
                nothing
            catch x
                x
            end
            @test e isa ML.PlannerRefusal && (e.code, e.at) == (code, at)
        end
    end
    @testset "a leaf's freeze: backward Euler of the frozen relaxation (D189)" begin
        # toy_freeze_relax (spec/toy-problems.md §1.15): heff = H0 (1 + c a)
        # frozen at each step's start.
        k, h0, c, h = 0.5, 2.0, 0.3, 1.0
        a, g = 1.0, 3.0
        for _ in 1:2
            x = 1 + h * k * h0 * (1 + c * a)
            T = a + g
            g1 = (T - a / x) / (1 + h * k / x)
            a, g = (a + h * k * g1) / x, g1
        end
        function _run(case)
            out = mktempdir()
            ML.write_plan(ML.plan(joinpath(PFIX, "toy_freeze_relax", "$case.run.json")), out)
            run, pp = ML.build_plan_run(out)
            ML.forward!(run)
            return run, pp
        end
        run, pp = _run("frozen")
        @test run.retcode == "Success"
        u = run.outputs[end][2]
        @test abs(only(u[ML.layout_dofs(pp, ["Box.a"])]) - a) < 1.0e-14
        @test abs(only(u[ML.layout_dofs(pp, ["Box.g"])]) - g) < 1.0e-14
        run, pp = _run("unfrozen")
        u = run.outputs[end][2]
        @test abs(only(u[ML.layout_dofs(pp, ["Box.a"])]) - a) > 1.0e-3
        @test abs(only(u[ML.layout_dofs(pp, ["Box.a"])]) + only(u[ML.layout_dofs(pp, ["Box.g"])]) - 4) < 1.0e-13
        e = try
            ML.plan(joinpath(CONF, "plans", "refusals", "freeze-not-observed", "run.json"))
            nothing
        catch y
            y
        end
        @test e isa ML.PlannerRefusal && (e.code, e.at) == ("freeze_invalid", "/schedule/freeze/0")
    end
end
