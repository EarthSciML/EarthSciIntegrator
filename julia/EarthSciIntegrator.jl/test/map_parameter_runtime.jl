# A map whose target is a scalar parameter (D146) on the plan fixture
# map_parameter: the decay leaf reads k_prev, held over each macro step and set
# at its end from k_now = c u. Against a hand-written loop. The Rust
# counterpart is rust/earthsci-integrator/tests/map_parameter_runtime.rs.

using EarthSciIntegrator
using Test
@isdefined(REPO) || include("paths.jl")

@testset "map onto a scalar parameter (D146)" begin
    out = mktempdir()
    MP = EarthSciIntegrator
    MP.write_plan(MP.plan(joinpath(PFIX, "map_parameter", "lagged.run.json")), out)
    run, pp = MP.build_plan_run(out)
    p0 = copy(run.p)
    MP.forward!(run; history = true)
    @test run.retcode == "Success"
    a, c, h = 0.5, 2.0, 0.25
    u, k = 1.0, 1.0
    for _ in 1:8
        u += h * (a - k * u)
        k = c * u
    end
    @test only(run.outputs[end][2]) ≈ u atol = 1.0e-14
    # Each checkpoint holds the parameters its macro step runs with, so a
    # macro step reruns from its checkpoint alone.
    for k in 0:7
        ur, = MP.rerun_macro(run, k)
        @test ur == run.checkpoints[k + 2].u
    end
    # The run's own parameters are unchanged, and a second run repeats the first.
    @test run.p == p0
    u1 = copy(run.outputs[end][2])
    MP.forward!(run)
    @test run.outputs[end][2] == u1
end
