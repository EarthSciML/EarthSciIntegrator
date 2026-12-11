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

# `"node"` inside a subcycle (spec/run-config.md §4.4, §4.8): the Δ the leaf
# or coupled node received is the substep, 0.25/2, not the leaf's own step
# (0.0625) or the macro step (0.25). Each forward Euler step of 0.0625 with
# Relax.dt = 0.125 halves 2 - x: four steps per macro step. Bound to the
# leaf's step, x would land on 2; bound to the macro step, 2 - x would shrink
# by 3/4 per step.
@testset "An operator's node binding inside a subcycle is the substep" begin
    ESI = EarthSciIntegrator
    fixture = joinpath(PFIX, "operator_bind_dt")
    for case in ("subcycle", "coupled")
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
                @test u[xd] == 2.0 - 2.0^(1 - 4i)
                y *= case == "subcycle" ? 0.875 : (1 - 0.0625 * 0.5)^4
                @test u[yd] ≈ y rtol = 1.0e-14
            end
            _, outputs, _ = ESI.replay(run)
            @test outputs == run.outputs[2:end]
        end
    end
end
