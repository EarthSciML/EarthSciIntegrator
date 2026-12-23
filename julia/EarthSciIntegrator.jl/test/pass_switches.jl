using EarthSciIntegrator
using EarthSciAST
using JSON
using Test
@isdefined(REPO) || include("paths.jl")

# D249: EarthSciAST's optimization-pass switches as a run-time option of a
# plan's load (spec/operator-interface.md §8.1). Every document of the plan is
# built with them, every program's pass records are at hand, the summary says
# which passes ran, a backend pass switched off changes no result, and switches
# that would do nothing are refused.
@testset "Optimization-pass switches for every document of a plan" begin
    ESI = EarthSciIntegrator
    supports_selection = hasmethod(EarthSciAST.esm_problem, Tuple{Any, Any}, (:select_flat,))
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
        # flattened; a relaxation selects frozen observeds after flattening.
        mktempdir() do out
            ESI.write_plan(ESI.plan(joinpath(PFIX, "box_relax_last", "last.run.json")), out)
            function final_state(; kwargs...)
                run, pp = build_plan_run(out; kwargs...)
                ESI.require_run_success(forward!(run))
                return run.outputs[end][2], run, pp
            end
            expected, _, _ = final_state()
            actual, run, pp = final_state(; passes = "projection_pushdown=on")
            @test ESI.bitwise_same(expected, actual)
            s = pass_summary(pp)
            @test only(r for r in s.passes if r.name == "projection_pushdown").builds == s.builds
            frozen = filter(b -> b.label == "derived/salt.frozen_residual.esm", pass_builds(pp))
            @test length(frozen) == 2
            projection(records) = only(r for r in records if r.name == "projection_pushdown")
            F = run.root.info.frozen
            @test F.gives_residual && F.observeds.prog !== F.resid.prog
            @test projection(EarthSciAST.pass_records(F.resid.prog)).ran
            # Check the installed API independently of the runtime's dispatch.
            @test F.observeds.projection_prepared == !supports_selection
            @test projection(EarthSciAST.pass_records(F.observeds.prog)).ran == supports_selection
            @test (only(F.observeds.load_builds).second === F.observeds.prog) == supports_selection
            @test all(b -> b.program && projection(b.records).ran, frozen)
        end
    end

    if supports_selection
        @testset "selected ICs that read forcing get a separate initial-state build" begin
            path = joinpath(CONF, "toys", "data_decay_ic.esm")
            doc = JSON.parsefile(path)
            vars = doc["models"]["Decay"]["variables"]
            delete!(vars["u"], "default")
            vars["s"]["default"] = [2.0, 3.0, 4.0]
            # Like the derived document, build from defaults. Runtime forcing
            # slots are supplied by the plan after this build.
            for source in values(doc["data_sources"])
                source["source"]["url_template"] = ESI.FORCING_STUB_URL
            end
            file = EarthSciAST.load_document(doc)
            source = ESI.SelectedSource(file, identity)
            builds = ESI.PassBuilds("projection_pushdown=on")
            d = ESI.build_plan_document(path, "decay", (0.0, 1.0); builds, parsed = (source, nothing))
            @test d.u0 == [2.0, 3.0, 4.0]
            @test d.prob.u0 == ones(3)
            @test length(d.load_builds) == 2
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

    # A program's type spells out its document's expressions, so a method
    # compiled for that type is compiled again for each document.
    @testset "what builds a document is not compiled for its program's type" begin
        end_state()
        PerDocument = Union{EarthSciAST.RhsProgram, EarthSciAST.EsmProblem}
        for f in (ESI.note_build!, ESI.program_slots, ESI.PlanDocument, ESI.DocWorkspace)
            compiled = [Base.unwrap_unionall(s.specTypes) for m in methods(f) for s in Base.specializations(m)]
            @test !isempty(compiled)
            @test !any(c -> any(T -> T isa Type && T !== Union{} && T <: PerDocument, c.parameters), compiled)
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
