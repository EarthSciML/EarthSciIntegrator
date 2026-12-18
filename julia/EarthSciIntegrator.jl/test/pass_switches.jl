using EarthSciIntegrator
using EarthSciAST
using Test
@isdefined(REPO) || include("paths.jl")

# D249: EarthSciAST's optimization-pass switches as a run-time option of a
# plan's load (spec/operator-interface.md §8.1). Every document of the plan is
# built with them, the summary says which passes ran, and a backend pass
# switched off changes no result.
@testset "Optimization-pass switches for every document of a plan" begin
    ESI = EarthSciIntegrator
    dir = joinpath(PFIX, "toy_advection_reaction", "strang.golden")
    row(s, name) = only(r for r in s.passes if r.name == name && r.backend === :native)
    function end_state(; kw...)
        run, pp = build_plan_run(dir; kw...)
        ESI.require_run_success(forward!(run))
        return run.outputs[end][2], pass_summary(pp)
    end

    @testset "a backend pass switched off runs for no document" begin
        ud, d = end_state()
        uo, o = end_state(; passes = "interning=off")
        @test d.documents == o.documents >= 2
        @test d.switches == "" && o.switches == "interning=off"
        # `interning` runs in every native build it is on for.
        @test row(d, "interning").on && row(d, "interning").documents == d.documents
        @test !row(o, "interning").on && row(o, "interning").documents == 0 && row(o, "interning").fired == 0
        # The other backend passes are untouched.
        for (a, b) in zip(d.passes, o.passes)
            @test a.name == b.name
            a.level === :backend && a.name != "interning" && @test (a.on, a.documents) == (b.on, b.documents)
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
        @test all(r -> !r.on && r.documents == 0, (r for r in o.passes if r.level === :backend))
        @test ESI.bitwise_same(ud, uo)
        @test ESI.pass_switches((interning = false,)) == Dict("interning" => false)
        @test ESI.pass_switches(["interning" => false]) == Dict("interning" => false)
    end

    @testset "documents a cache shares are built per switches" begin
        cache = Dict()
        d = pass_summary(plan_problem(dir; cache))
        o = pass_summary(plan_problem(dir; cache, passes = "interning=off"))
        again = pass_summary(plan_problem(dir; cache, passes = "interning=off"))
        @test row(d, "interning").documents == d.documents
        @test row(o, "interning").documents == 0
        # Taken from the cache, the documents still count as this plan's.
        @test again.documents == o.documents && row(again, "interning").documents == 0
    end

    @testset "projection pushdown reaches each derived document" begin
        pp = plan_problem(dir; passes = "projection_pushdown=on", eager_jacobians = true)
        summary = pass_summary(pp)
        projection = only(r for r in summary.passes if r.name == "projection_pushdown")
        @test projection.on && projection.documents == summary.documents >= 2
    end

    @testset "scoped lanes are cached per switches" begin
        cache = Dict()
        default = plan_problem(dir; cache).prob.operators["reaction"].rhs
        switched = plan_problem(dir; cache, passes = "interning=off").prob.operators["reaction"].rhs
        lanes = ESI.lane_program(default, ["cell"], 2)
        @test ESI.lane_program(switched, ["cell"], 2) !== lanes
        @test ESI.lane_program(default, ["cell"], 2) === lanes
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
