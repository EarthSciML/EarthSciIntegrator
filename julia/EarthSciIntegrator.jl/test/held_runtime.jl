# Held inputs (spec/plan.md §5.4.1, D165) in the Julia runtime: the fixture
# `held_inputs`, whose boundary layer reads radiation's heating, planned and
# run, against the same steps written out by hand. The boundary layer's
# BackwardEuler leaf holds `Rad.heat` at its step's start, so its step is
# linear in `T` and its Newton iteration converges at once. The Rust
# counterpart is `rust/earthsci-integrator/tests/held_runtime.rs`.
@testset "held inputs (D165)" begin
    k, c, f, dt = 0.0002, 0.001, 0.5, 60.0
    heat(T) = -k * (T - 250.0) * (T / 290.0)
    function final(case)
        out = mktempdir()
        d = EarthSciIntegrator.plan(joinpath(PFIX, "held_inputs", "$case.run.json"))
        EarthSciIntegrator.write_plan(d, out)
        p = JSON.parsefile(joinpath(out, "plan.json"))
        run, _ = EarthSciIntegrator.build_plan_run(out)
        forward!(run)
        tspan = (Float64(p["time"]["start"]), Float64(p["time"]["end"]))
        n = round(Int, (tspan[2] - tspan[1]) / dt)
        return p, run.outputs[end][2], n
    end
    close(got, want) = all(abs(g - w) <= 1.0e-12 * abs(w) for (g, w) in zip(got, want))
    p, u, n = final("split")
    @test p["operators"]["pbl"]["held"] == ["Rad.heat"]
    @test !haskey(p["operators"]["radiation"], "held")
    @test haskey(p["derived"], "derived/pbl.held.esm")
    T, q = 290.0, 0.01
    for _ in 1:n
        h = heat(T)
        T = (T + dt * (c * 295.0 + f * h)) / (1.0 + dt * c)
        q = (q + dt * c * 0.015) / (1.0 + dt * c)
        T += dt * heat(T)
    end
    @test close(u, [T, q])
    p, u, n = final("frozen")
    @test p["operators"]["pbl"]["held"] == ["Rad.heat"]
    T, q = 290.0, 0.01
    for _ in 1:n
        h = heat(T)
        T = (T + dt * (c * 295.0 + f * h + h)) / (1.0 + dt * c)
        q = (q + dt * c * 0.015) / (1.0 + dt * c)
    end
    @test close(u, [T, q])
    p, _, _ = final("together")
    @test !haskey(p["operators"]["pbl"], "held")
    # D166 with D165: the boundary layer's step as one linearly implicit
    # step, Rad.heat held; linear in T given the held value.
    p, u, n = final("split_linearized")
    @test p["schedule"]["sequence"][1]["implicit_solve"] == "linearized"
    T, q = 290.0, 0.01
    for _ in 1:n
        h = heat(T)
        T += dt * (c * (295.0 - T) + f * h) / (1.0 + dt * c)
        q += dt * c * (0.015 - q) / (1.0 + dt * c)
        T += dt * heat(T)
    end
    @test close(u, [T, q])
    # D166: one linearly implicit step through Rad.heat, which converged
    # BackwardEuler would iterate on.
    p, u, n = final("together_linearized")
    T, q = 290.0, 0.01
    for _ in 1:n
        F = c * (295.0 - T) + (f + 1.0) * heat(T)
        J = -c - (f + 1.0) * k * (2.0 * T - 250.0) / 290.0
        T += dt * F / (1.0 - dt * J)
        q += dt * c * (0.015 - q) / (1.0 + dt * c)
    end
    @test close(u, [T, q])


    @testset "refresh held inputs before the first Euler stage" begin
        mktempdir() do dir
            source = joinpath(PFIX, "held_inputs")
            cp(joinpath(source, "model.esm"), joinpath(dir, "model.esm"))
            config = JSON.parsefile(joinpath(source, "split.run.json"))
            config["step"]["dt"] = 120
            pbl = config["schedule"]["sequence"][1]
            pbl["alg"] = "ForwardEuler"
            pbl["dt"] = 60
            delete!(pbl, "linsolve")
            input = joinpath(dir, "substeps.run.json")
            write(input, JSON.json(config))
            out = joinpath(dir, "plan")
            EarthSciIntegrator.write_plan(EarthSciIntegrator.plan(input), out)
            run, _ = EarthSciIntegrator.build_plan_run(out)
            forward!(run)
            T = 290.0
            for _ in 1:round(Int, run.tspan[2] / (2dt))
                for _ in 1:2
                    T += dt * (c * (295.0 - T) + f * heat(T))
                end
                T += 2dt * heat(T)
            end
            @test isapprox(run.outputs[end][2][1], T; rtol = 0, atol = 1.0e-10)
            @test EarthSciIntegrator.replay(run)[1] == run.outputs[end][2]
        end
    end
end
