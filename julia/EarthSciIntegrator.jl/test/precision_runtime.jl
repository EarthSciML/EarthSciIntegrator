# The precision roles of a plan (spec/plan.md §7.5, D307): a plan with a role
# other than f64 is refused at the load, never run in f64 instead. The run
# configs are the Rust runtime's too (tests/precision_runtime.rs).

using EarthSciIntegrator
using JSON
using Test
@isdefined(REPO) || include("paths.jl")

@testset "The precision of a plan" begin
    message(dir) = try
        EarthSciIntegrator.plan_problem(dir)
        "loaded"
    catch e
        e isa UnsupportedError ? e.msg : rethrow()
    end
    only_f64 = "plans are executed in f64 only in this stage"
    for case in ("f64", "factors", "state")
        mktempdir() do dir
            run = joinpath(PFIX, "..", "runtime", "precision", "$case.run.json")
            EarthSciIntegrator.write_plan(EarthSciIntegrator.plan(run), dir)
            if case == "f64"
                run, _ = EarthSciIntegrator.build_plan_run(dir)
                @test all(isfinite, forward!(run).u)
                # Edit the resolved roles since the planner forbids rhs below state.
                path = joinpath(dir, "plan.json")
                original = read(path, String)
                for role in ("state", "rhs", "jacobian", "factors", "tables")
                    plan = JSON.parse(original)
                    plan["precision"]["root"][role] = "f32"
                    write(path, JSON.json(plan))
                    @test message(dir) == "precision $role = f32 on node root: $only_f64"
                end
            else
                @test message(dir) == "precision factors = f32 on node root: $only_f64"
            end
        end
    end
    # A stored plan of several leaves, one with factors in f32.
    @test message(joinpath(PFIX, "reseact_shaped", "named.golden")) == "precision factors = f32 on node chem: $only_f64"
end
