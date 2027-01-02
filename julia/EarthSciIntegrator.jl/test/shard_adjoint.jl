# The adjoint of a `dt_scope: shard` leaf (spec/partitioning.md §11,
# spec/adjoint.md §5.1): reseact_mini's chemistry in shards of their own step
# sequences, re-composed every two macro steps, over a forcing record time
# (82800 s). The exact dot product, bitwise replay, central differences of the
# frozen tape, the same bits for every thread count and whatever the replay
# keeps, and agreement with the evaluation of every shard over the whole state.

using EarthSciIntegrator: plan, write_plan, plan_problem, build_run, build_plan_run, forward!, gradient

@isdefined(RESULTS_DIR) || include("conformance.jl")
@isdefined(forcing_dot_mismatch) || include("forcing_dot.jl")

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

same_gradient(a, b) = a[1] === b[1] && a[2] == b[2] && isequal(a[3], b[3]) && isequal(a[4:end], b[4:end])

@testset "the adjoint of a shard leaf" begin
    dir = mktempdir()
    # Neither Mini.dtrec nor Mini.omega (m4.jl).
    scalars = ["params:Mini.$x" for x in ("dx", "e0", "j0", "k0", "kmix", "u", "vd")]
    cases = (
        ("adjoint_rosenbrock", []), ("adjoint_params", []), ("adjoint_fields", ["fields:Mini.escale"]),
        ("adjoint_forcing_rosenbrock", ["forcing:Mini.TS"]),
    )
    for (fixture, arrays) in cases
        adjoint = Dict{String, Any}("wrt" => ["u0"; scalars; arrays])
        @testset "$fixture" begin
            run = forward!(shard_adjoint_run(fixture, adjoint, dir))
            @test run.retcode == "Success"
            recs = [r for r in run.tape.records if r isa EarthSciIntegrator.LeafRecord && r.shards !== nothing]
            @test all(r -> length(r.shards) == 7, recs)
            # Shards take different steps, and the third macro step re-composes them.
            @test any(r -> length(unique(length(s.steps) for s in r.shards)) > 1, recs)
            @test any(r -> any(s -> s.cells !== nothing, r.shards), recs[2:end])
            held = EarthSciIntegrator.SHARD_ELEMENTS[]
            grad = gradient(run)
            # Together the shards hold each element once in an invocation.
            held = EarthSciIntegrator.SHARD_ELEMENTS[] - held
            @test fixture == "adjoint_fields" ? 0 < held <= 24 * length(recs) : held == 0
            @test all(isfinite, grad[2]) && all(isfinite, grad[3][run.wrt_p])
            check_kept_steps(run, grad)
            if fixture == "adjoint_fields"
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
            if length(grad) == 4
                # The identity with directions in the forcing's records too.
                @test first.(grad[4]["Mini.TS"]) == [79200.0, 82800.0, 86400.0]
                @test forcing_dot_mismatch("shard.$fixture", run, grad) <= 1.0e-11
            else
                check_dot_product(case, run, Dict("rtol" => 1.0e-12), grad)
            end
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
            for (x, records) in (length(grad) == 4 ? grad[4] : Dict()), (a, b) in zip(records, g[4][x])
                @test a[1] === b[1] && isapprox(a[2], b[2]; rtol = 1.0e-11)
            end
        end
    end
end

# Eight independent cells with different decay rates. Odd cells also have a
# sink that keeps clipping them after re-sharding. A ninth value stays held.
struct ShardDecay <: EarthSciIntegrator.AbstractOperator end
EarthSciIntegrator.opname(::ShardDecay) = "decay"
EarthSciIntegrator.structure(::ShardDecay) = EarthSciIntegrator.BlockDiagonalStructure(8, 1)
EarthSciIntegrator.writes(::ShardDecay, N) = collect(1:8)
EarthSciIntegrator.reads(::ShardDecay, N) = collect(1:8)
EarthSciIntegrator.depends_on_t(::ShardDecay) = false
EarthSciIntegrator.linear_in_u(::ShardDecay) = true
function EarthSciIntegrator.rhs!(::ShardDecay, out, u, p, t)
    for i in 1:8
        out[i] -= i * u[i] + (isodd(i) ? 10 : 0)
    end
    return out
end
EarthSciIntegrator.jvp_u!(op::ShardDecay, out, u, p, t, v) = EarthSciIntegrator.vjp_u!(op, out, u, p, t, v)
function EarthSciIntegrator.vjp_u!(::ShardDecay, out, u, p, t, w)
    for i in 1:8
        out[i] -= i * w[i]
    end
    return out
end

function shard_decay_run(over, every; pnames = String[])
    prob = EarthSciIntegrator.ToyProblem(
        "shard_decay", 9, ones(9), ones(length(pnames)), pnames, (0.0, 1.0),
        Dict("decay" => ShardDecay()), Dict(), ["x" => collect(1:9)], Function[], nothing, false
    )
    cfg = Dict(
        "esm_integrator" => "0.1.0", "step" => Dict("dt" => 0.25),
        "schedule" => Dict(
            "id" => "d", "leaf" => "decay", "alg" => "Tsit5",
            "control" => Dict("dt_scope" => "shard", "reltol" => 1.0e-6, "abstol" => 1.0e-8),
            "domain" => Dict("nonnegative" => "all", "on_violation" => "clip")
        ),
        "adjoint" => Dict("functional" => Dict("sum" => "x", "over" => over), "wrt" => ["u0"])
    )
    partition = Dict("shards" => Dict("d" => 2), "reshard" => Dict("d" => every))
    return forward!(build_run(cfg; prob, tspan = prob.tspan, partition, saveat = [0.375, 1.0]))
end

@testset "root shard observations, held integral and recorded clips" begin
    # A field the shards do not read costs them nothing.
    field = shard_decay_run("time", "none"; pnames = ["a[$i]" for i in 1:8])
    held = EarthSciIntegrator.SHARD_ELEMENTS[]
    @test gradient(field)[2] == gradient(shard_decay_run("time", "none"))[2]
    @test EarthSciIntegrator.SHARD_ELEMENTS[] == held
    for over in ("time", "saveat")
        run = shard_decay_run(over, Dict("every" => 2))
        @test run.retcode == "Success"
        recs = [r for r in run.tape.records if r isa EarthSciIntegrator.LeafRecord]
        @test any(s -> s.cells !== nothing, recs[3].shards)
        @test !isempty(recs[3].clips)
        if over == "time"
            @test run.q > 1.0
        else
            @test 0.375 ∉ run.bounds && any(o -> first(o) == 0.375, run.outputs)
        end
        _, du, _ = gradient(run)
        @test du[9] ≈ (over == "time" ? 1.0 : 2.0)
        J(u) = EarthSciIntegrator.functional_value(run, EarthSciIntegrator.replay(run, u)...)
        for i in eachindex(du)
            δ = zeros(9)
            δ[i] = 1.0e-5
            @test isapprox(du[i], (J(run.u0 + δ) - J(run.u0 - δ)) / 2.0e-5; atol = 1.0e-8)
        end
        if over == "saveat"
            # The fourth record inherits the third's composition, which
            # differs from the corresponding checkpoint of the static run.
            other = shard_decay_run(over, "none")
            @test all(s -> s.cells === nothing, recs[4].shards)
            cells = EarthSciIntegrator.recorded_shards(run, run.tape, "d", 3, 0)
            @test cells != EarthSciIntegrator.recorded_shards(other, other.tape, "d", 3, 0)
            @test cells == EarthSciIntegrator.recorded_shards(other, run.tape, "d", 3, 0)
            @test EarthSciIntegrator.replay(other; tape = run.tape) == EarthSciIntegrator.replay(run)
        end
    end
end
