using EarthSciIntegrator
using EarthSciAST
using Test
@isdefined(REPO) || include("paths.jl")

# D249: EarthSciAST's optimization-pass switches as a run-time option of a
# plan's load (spec/operator-interface.md §8.1). Every document of the plan is
# built with them, every program's pass records are at hand, the summary says
# which passes ran, a backend pass switched off changes no result, and switches
# that would do nothing are refused.
@testset "Optimization-pass switches for every document of a plan" begin
    ESI = EarthSciIntegrator
    dir = joinpath(PFIX, "toy_advection_reaction", "strang.golden")
    row(s, name) = only(r for r in s.passes if r.name == name && r.backend === :native)
    function end_state(; kw...)
        run, pp = build_plan_run(dir; kw...)
        ESI.require_run_success(forward!(run))
        return run.outputs[end][2], pass_summary(pp)
    end

    @testset "a backend pass switched off runs in no build" begin
        ud, d = end_state()
        uo, o = end_state(; passes = "interning=off")
        @test d.builds == o.builds >= 2 && o.programs >= 2
        @test d.switches == "" && o.switches == "interning=off"
        # `interning` runs in every native build it is on for.
        @test row(d, "interning").on && row(d, "interning").builds == d.builds
        @test !row(o, "interning").on && row(o, "interning").builds == 0 && row(o, "interning").fired == 0
        # Each program's own records say so too.
        builds = pass_builds(plan_problem(dir; passes = "interning=off"))
        @test any(b -> b.program && b.label == "derived/reaction.rhs.esm", builds)
        for b in builds
            r = only(r for r in b.records if r.name == "interning")
            @test !r.ran && r.fired == 0
        end
        # The other backend passes are untouched.
        for (a, b) in zip(d.passes, o.passes)
            @test a.name == b.name
            a.level === :backend && a.name != "interning" && @test (a.on, a.builds) == (b.on, b.builds)
        end
        @test isempty(d.measuring) && isempty(o.measuring)
        @test ESI.bitwise_same(ud, uo)
        @test ESI.pass_summary_dict(o)["switches"] == "interning=off"
        io = IOBuffer()
        show(io, MIME"text/plain"(), o)
        @test occursin("interning", String(take!(io)))
    end

    @testset "every backend pass off, in any form the keyword takes" begin
        names = [p.name for p in EarthSciAST.optimization_passes() if p.level === :backend]
        ud, _ = end_state()
        uo, o = end_state(; passes = Dict(n => false for n in names))
        @test all(r -> !r.on && r.builds == 0, (r for r in o.passes if r.level === :backend))
        @test ESI.bitwise_same(ud, uo)
        @test ESI.pass_switches((interning = false,)) == Dict("interning" => false)
        @test ESI.pass_switches(["interning" => false]) == Dict("interning" => false)
    end

    @testset "documents a cache shares are built per switches" begin
        cache = Dict()
        d = pass_summary(plan_problem(dir; cache))
        o = pass_summary(plan_problem(dir; cache, passes = "interning=off"))
        again = pass_summary(plan_problem(dir; cache, passes = "interning=off"))
        @test row(d, "interning").builds == d.builds
        @test row(o, "interning").builds == 0
        # Taken from the cache, the documents still count as this plan's.
        @test again.builds == o.builds && row(again, "interning").builds == 0
    end

    @testset "projection pushdown reaches each derived document" begin
        pp = plan_problem(dir; passes = "projection_pushdown=on", eager_jacobians = true)
        summary = pass_summary(pp)
        projection = only(r for r in summary.passes if r.name == "projection_pushdown")
        @test projection.on && projection.builds == summary.builds >= 2
    end

    @testset "projection pushdown on frozen observeds selected after flattening" begin
        # EarthSciAST's projection pushdown rewrites a document before it is
        # flattened; a relaxation's frozen observeds are selected after.
        # EarthSciAST's `select_flat` makes the selection inside the build;
        # without it (0.21.1) the runtime applies the pass first.
        mktempdir() do out
            ESI.write_plan(ESI.plan(joinpath(PFIX, "box_relax_last", "last.run.json")), out)
            function final_state(; kwargs...)
                run, pp = build_plan_run(out; kwargs...)
                ESI.require_run_success(forward!(run))
                return run.outputs[end][2], pp
            end
            expected, _ = final_state()
            actual, pp = final_state(; passes = "projection_pushdown=on")
            @test ESI.bitwise_same(expected, actual)
            s = pass_summary(pp)
            @test only(r for r in s.passes if r.name == "projection_pushdown").builds == s.builds
            frozen = filter(b -> b.label == "derived/salt.frozen_residual.esm", pass_builds(pp))
            @test length(frozen) == 2
            @test all(b -> only(r for r in b.records if r.name == "projection_pushdown").ran, frozen)
        end
    end

    @testset "scoped lanes are cached per switches" begin
        cache = Dict()
        default = plan_problem(dir; cache).prob.operators["reaction"].rhs
        switched = plan_problem(dir; cache, passes = "interning=off").prob.operators["reaction"].rhs
        lanes = ESI.lane_program(default, ["cell"], 2)
        @test ESI.lane_program(switched, ["cell"], 2) !== lanes
        @test ESI.lane_program(default, ["cell"], 2) === lanes
        # A lane program is one of the plan's builds, with its own records.
        lb = only(b for b in pass_builds(switched.builds) if endswith(b.label, "(lanes)"))
        @test lb.program && !only(r for r in lb.records if r.name == "interning").ran
    end

    @testset "an unknown pass name is refused, never ignored" begin
        err = try
            plan_problem(dir; passes = "fuse=off")
            nothing
        catch e
            e
        end
        @test err isa ConfigError
        @test occursin("no optimization pass is named `fuse`", err.msg)
        @test occursin("passes", err.msg)
        @test_throws ConfigError plan_problem(dir; passes = "interning")
        @test_throws ConfigError plan_problem(dir; passes = Dict("interning" => 0))
    end

    @testset "a planner pass is refused, saying where it is switched" begin
        @test "kept_observeds" in ESI.planner_passes()
        for passes in ("kept_observeds=off", Dict("kept_observeds" => false))
            err = try
                plan_problem(dir; passes)
                nothing
            catch e
                e
            end
            @test err isa ConfigError && occursin("run config", err.msg) && occursin("planner", err.msg)
        end
    end

    # Every Problem the runtime builds goes through `build_problem`, which
    # sets the switches: no other runtime source calls `esm_problem` (the
    # planner builds at plan time, with EarthSciAST's defaults).
    @testset "one place builds a Problem" begin
        src = joinpath(@__DIR__, "..", "src")
        call = r"(?<![\w`])(EarthSciAST\.)?esm_problem(_unset_initial)?\("
        elsewhere = String[]
        for f in readdir(src; join = true)
            endswith(f, ".jl") || continue
            basename(f) == "pass_switches.jl" && continue
            for (i, line) in enumerate(eachline(f))
                code = replace(line, r"#.*$" => "", r"`[^`]*`" => "")
                occursin(call, code) && push!(elsewhere, "$(basename(f)):$i: $line")
            end
        end
        @test isempty(elsewhere)
    end
end
