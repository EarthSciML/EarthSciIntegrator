# A map that writes a solved unknown between its solves sets where the next
# solve starts (D207), on the plan fixture mapped_unknown's `solved` case: z
# is solved from 2 z = c + x, w from w + w^3 = z, and the decay leaf takes
# x <- x - Δ w x. The variant seeds z from the observed z_map = (c + x)/2
# right before z's solve: that is z's root, so under `warm_start: previous`
# the solve starts converged and takes no iteration, where the unseeded solve,
# starting from the last macro step's z, takes one. The results are the hand
# loop's either way. The Rust counterpart is
# rust/earthsci-integrator/tests/seeded_unknown_runtime.rs.

using EarthSciIntegrator
using JSON
using Test
@isdefined(REPO) || include("paths.jl")

@testset "a seed map sets where the next solve starts (D207)" begin
    MP = EarthSciIntegrator
    want = map((0.5, 1.0, 2.0)) do c
        x, z, w = 1.0, 0.0, 0.0
        for _ in 1:4
            z = 0.5 * (c + x)
            for _ in 1:100
                w -= (w + w^3 - z) / (1 + 3w^2)
            end
            x -= 0.25 * w * x
        end
        (x, z, w)
    end
    fx = joinpath(PFIX, "mapped_unknown")
    for seeded in (false, true)
        mktempdir() do out
            rc = JSON.parsefile(joinpath(fx, "solved.run.json"))
            rc["model"] = joinpath(fx, "model.esm")
            if seeded
                rc["operators"]["alg_z"]["seeded"] = ["Box.z"]
                rc["operators"]["z_seed"] = Dict("map" => Dict("Box.z" => "Box.z_map"))
                pushfirst!(rc["schedule"]["sequence"], Dict("id" => "z_seed", "map" => "z_seed"))
            end
            path = joinpath(out, "case.run.json")
            write(path, JSON.json(rc))
            dir = joinpath(out, "plan")
            MP.write_plan(MP.plan(path), dir)
            run, pp = MP.build_plan_run(dir)
            MP.forward!(run; history = true)
            @test run.retcode == "Success"
            time, u = run.outputs[end]
            @test time == 1.0
            at(v, i) = u[pp.layout.offset[v] + i]
            for i in 1:3
                @test at("Box.x", i) ≈ want[i][1] rtol = 1.0e-12
                @test at("Box.z", i) ≈ want[i][2] rtol = 1.0e-12
                @test at("Box.w", i) ≈ want[i][3] rtol = 1.0e-12
            end
            # Each macro step solves z, then w.
            iters = [r.iterations for r in run.tape.records if r isa MP.SolveRecord][1:2:end]
            @test length(iters) == 4
            if seeded
                @test iters == [0, 0, 0, 0]
            else
                @test all(>=(1), iters)
            end
        end
    end
end
