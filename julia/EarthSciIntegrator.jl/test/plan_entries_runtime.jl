# The top-level entries of a plan (spec/plan.md §3, D305): a runtime refuses a
# plan with one it does not know, and every stored plan has only known ones.

using EarthSciIntegrator
using Test
using JSON
@isdefined(REPO) || include("paths.jl")

@testset "The entries of a plan" begin
    ESI = EarthSciIntegrator
    @testset "the runtime decides on every entry of the format" begin
        schema = JSON.parsefile(joinpath(REPO, "spec", "schemas", "plan.schema.json"))
        entries = sort!(collect(String, keys(schema["properties"])))
        entries == collect(ESI.PLAN_ENTRIES) || @error """
        spec/schemas/plan.schema.json and this runtime's PLAN_ENTRIES differ. A plan with an
        entry missing from the list is refused (D305): make the runtime read the entry, or
        refuse the plans that ask for it, then add it to PLAN_ENTRIES in src/plan_runtime.jl,
        and do the same in the Rust runtime's src/planned.rs.""" differing = symdiff(entries, ESI.PLAN_ENTRIES)
        @test entries == collect(ESI.PLAN_ENTRIES)
    end

    @testset "an entry it does not know is refused by name" begin
        mktempdir() do dir
            ESI.write_plan(ESI.plan(joinpath(PFIX, "no_operators", "auto.run.json")), dir)
            @test ESI.plan_problem(dir) isa ESI.PlanProblem
            path = joinpath(dir, "plan.json")
            plan = JSON.parsefile(path)
            @test ESI.plan_problem(dir, plan, nothing) isa ESI.PlanProblem
            @test_throws "plan_entry_unknown" ESI.plan_problem(dir, merge(plan, Dict("invented" => 1)), nothing)
            @test_throws "9.0.0" ESI.plan_problem(dir, merge(plan, Dict("esm_integrator" => "9.0.0")), nothing)
            lifted = JSON.parsefile(joinpath(REPO, "tests", "conformance", "plans", "valid", "recorded-lift.plan.json"))
            @test_throws "#377" ESI.plan_problem(dir, lifted, nothing)
            write(path, JSON.json(lifted))
            @test_throws "#377" ESI.plan_problem(dir)
            for (added, named) in ((["invented"], "invented"), (["zeta", "alpha"], "alpha"))
                write(path, JSON.json(merge(plan, Dict(k => 1 for k in added))))
                err = try
                    ESI.plan_problem(dir)
                catch e
                    e
                end
                @test err isa ESI.ConfigError
                @test startswith(err.msg, "plan_entry_unknown: ") && occursin("`$named`", err.msg)
            end
            # Another version is the first thing said about a plan.
            write(path, JSON.json(merge(plan, Dict("invented" => 1, "esm_integrator" => "9.0.0"))))
            @test_throws "9.0.0" ESI.plan_problem(dir)
        end
    end

    @testset "stored plans have only known entries" begin
        n = 0
        for (root, _, files) in walkdir(joinpath(REPO, "tests", "conformance")), f in files
            f == "plan.json" || continue
            @test ESI.check_plan_entries(JSON.parsefile(joinpath(root, f))) === nothing
            n += 1
        end
        @test n > 100
    end
end
