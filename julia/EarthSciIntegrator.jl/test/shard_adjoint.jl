# The adjoint of a `dt_scope: shard` leaf (spec/partitioning.md §11,
# spec/adjoint.md §5.1): reseact_mini's chemistry in shards of their own step
# sequences, re-composed every two macro steps, over a forcing record time
# (82800 s). The exact dot product, bitwise replay, central differences of the
# frozen tape, the same bits for every thread count and whatever the replay
# keeps, and agreement with the evaluation of every shard over the whole state.

using EarthSciIntegrator: plan, write_plan, plan_problem, build_run, build_plan_run, forward!, gradient

@isdefined(RESULTS_DIR) || include("conformance.jl")

function shard_adjoint_run(fixture, adjoint, dir; threads = 1, whole_state = false, tspan = (82500.0, 83400.0))
    fx = joinpath(PFIX, "reseact_mini")
    rc = JSON.parsefile(joinpath(fx, "$fixture.run.json"))
    rc["model"] = normpath(joinpath(fx, rc["model"]))
    chem = rc["schedule"]["sequence"][2]
    chem["control"]["dt_scope"] = "shard"
    chem["partition"] = Dict("shards" => 7, "reshard" => Dict("every" => 2))
    pd = joinpath(dir, fixture)
    if !isdir(pd)
        cfg = joinpath(dir, "$fixture.run.json")
        write(cfg, JSON.json(rc))
        write_plan(plan(cfg; tspan), pd)
    end
    adj = merge(rc["adjoint"], adjoint)
    return build_plan_run(pd; adjoint = adj, model = rc["model"], threads, whole_state)[1]
end

same_gradient(a, b) = a[1] === b[1] && a[2] == b[2] && isequal(a[3], b[3])

@testset "the adjoint of a shard leaf" begin
    dir = mktempdir()
    # Neither Mini.dtrec nor Mini.omega (m4.jl).
    scalars = ["params:Mini.$x" for x in ("dx", "e0", "j0", "k0", "kmix", "u", "vd")]
    for (fixture, fields) in (("adjoint_rosenbrock", []), ("adjoint_params", []), ("adjoint_fields", ["fields:Mini.escale"]))
        adjoint = Dict{String, Any}("wrt" => ["u0"; scalars; fields])
        @testset "$fixture" begin
            run = forward!(shard_adjoint_run(fixture, adjoint, dir))
            @test run.retcode == "Success"
            recs = [r for r in run.tape.records if r isa EarthSciIntegrator.LeafRecord && r.shards !== nothing]
            @test all(r -> length(r.shards) == 7, recs)
            # Shards take different steps, and the third macro step re-composes them.
            @test any(r -> length(unique(length(s.steps) for s in r.shards)) > 1, recs)
            @test any(r -> any(s -> s.cells !== nothing, r.shards), recs[2:end])
            grad = gradient(run)
            @test all(isfinite, grad[2]) && all(isfinite, grad[3][run.wrt_p])
            check_kept_steps(run, grad)
            if !isempty(fields)
                # The source is e0·escale with escale ≡ 1.
                names = run.prob.pnames
                e0 = findfirst(==("Mini.e0"), names)
                field = findall(startswith("Mini.escale["), names)
                @test length(field) == 24
                @test sum(grad[3][field]) ≈ run.p[e0] * grad[3][e0] rtol = 1.0e-10
            end
            # Every reverse product is evaluated at the shards' own cells.
            scopes = [l.scope for l in values(run.leaves) if l.scope !== nothing]
            @test length(scopes) == 1 && !isempty(only(scopes).lanes[1].products)
            @test isempty(EarthSciIntegrator.products_over_state(only(scopes)))
            case = Dict{String, Any}("id" => "shard.$fixture")
            check_dot_product(case, run, Dict("rtol" => 1.0e-12), grad)
            check_replay(case, run, Dict())
            check_fd_gradient(case, run, Dict("rtol" => 1.0e-6, "epsilons" => [1.0e-4, 1.0e-5, 1.0e-6]), grad)
            for threads in (2, 5)
                again = forward!(shard_adjoint_run(fixture, adjoint, dir; threads))
                @test same_gradient(gradient(again), grad)
            end
            whole = forward!(shard_adjoint_run(fixture, adjoint, dir; whole_state = true))
            @test whole.u == run.u
            g = gradient(whole)
            @test g[2] ≈ grad[2] rtol = 1.0e-11
            @test g[3][run.wrt_p] ≈ grad[3][run.wrt_p] rtol = 1.0e-11
        end
    end
end
