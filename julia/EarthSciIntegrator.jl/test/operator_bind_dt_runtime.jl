using EarthSciIntegrator
using Test
@isdefined(REPO) || include("paths.jl")

# An operator's bind_dt applies wherever the operator is advanced
# (spec/run-config.md §4.4): on a leaf that gives no bind_dt of its own, and
# on a leaf that names the operator in `frozen`. Relax writes
# D(x) = (target - x)/dt, so a forward Euler step with dt bound to the step
# lands x on target = 2; unbound, dt is 1 and x moves by h (2 - x).
@testset "An operator's bind_dt reaches the leaf that runs it" begin
    ESI = EarthSciIntegrator
    fixture = joinpath(PFIX, "operator_bind_dt")
    for case in ("leaf", "frozen")
        mktempdir() do dir
            ESI.write_plan(ESI.plan(joinpath(fixture, "$case.run.json")), dir)
            run, pp = ESI.build_plan_run(dir; saveat = [0.25, 0.5, 0.75])
            ESI.forward!(run; history = true)
            @test run.retcode == "Success"
            xd = only(ESI.layout_dofs(pp, ["Relax.x"]))
            yd = only(ESI.layout_dofs(pp, ["Decay.y"]))
            @test length(run.outputs) == 4
            y = 1.0
            for i in 1:3
                u = run.outputs[i + 1][2]
                @test u[xd] == 2.0
                if case == "leaf"
                    y *= 1 - 0.25 * 0.5
                    @test u[yd] == y
                end
            end
            _, outputs, _ = ESI.replay(run)
            @test outputs == run.outputs[2:end]
        end
    end
end
