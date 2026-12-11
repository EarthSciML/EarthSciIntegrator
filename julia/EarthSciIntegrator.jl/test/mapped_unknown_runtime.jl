# An algebraic unknown provided by a map instead of a solve (D200) on the plan
# fixture mapped_unknown: z is solved from 2 z = c + x (case `solved`) or
# assigned from the observed z_map = (c + x)/2 by a map (case `mapped`), w
# solves w + w^3 = z, and the decay leaf takes x <- x - Δ w x. Both cases
# against a hand-written loop. The Rust counterpart is
# rust/earthsci-integrator/tests/mapped_unknown_runtime.rs.

using EarthSciIntegrator
using Test
@isdefined(REPO) || include("paths.jl")

@testset "a map provides the unknown a solve would (D200)" begin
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
    for case in ("solved", "mapped")
        mktempdir() do out
            MP.write_plan(MP.plan(joinpath(PFIX, "mapped_unknown", "$case.run.json")), out)
            run, pp = MP.build_plan_run(out)
            MP.forward!(run)
            @test run.retcode == "Success"
            time, u = run.outputs[end]
            @test time == 1.0
            at(v, i) = u[pp.layout.offset[v] + i]
            for i in 1:3
                @test at("Box.x", i) ≈ want[i][1] rtol = 1.0e-12
                @test at("Box.z", i) ≈ want[i][2] rtol = 1.0e-12
                @test at("Box.w", i) ≈ want[i][3] rtol = 1.0e-12
            end
        end
    end
end
