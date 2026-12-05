using EarthSciIntegrator: build_plan_run, forward!, plan, plan_dict, replay, rerun_macro, write_plan

@testset "split_explicit plans and runs WRF RK3" begin
    dt, substeps, steps, epssm = 0.125, 4, 4, 0.2
    θ = (1 + epssm) / 2
    expr(op, args...) = Dict("op" => op, "args" => Any[args...])
    eq(lhs, rhs) = Dict("lhs" => lhs, "rhs" => rhs)
    deriv(x) = Dict("op" => "D", "args" => [x], "wrt" => "t")
    state(x) = Dict("type" => "unknown", "default" => x)
    observed = Dict("type" => "unknown")
    param(x) = Dict("type" => "parameter", "default" => x)
    comp(vars, eqs...) = Dict("variables" => vars, "equations" => collect(eqs))
    mul(args...) = expr("*", args...)
    plus(args...) = expr("+", args...)
    minus(x, y) = expr("-", x, y)
    models = Dict(
        "Fu" => comp(
            Dict("u" => state(1.0)), eq(
                deriv("u"), plus(
                    mul(-2, "Fp.p"), mul(-0.3, minus(mul("Fp.c", "Fp.p"), "Fp.pl")), mul(-0.2, "Fp.prev")
                )
            )
        ),
        "Fp" => comp(
            Dict("p" => state(0.5), "c" => observed, "pl" => observed, "prev" => observed, "flux" => observed),
            eq(deriv("p"), minus(mul(2, "Fu.u"), mul("c", "p"))),
            eq("c", plus(1, mul(0.25, "S.q"), mul(0.2, "p", "p"))),
            eq("pl", mul("c", "p")),
            eq("prev", "Fu.u"),
            eq("flux", mul("Fu.u", plus(1, "S.q")))
        ),
        "S" => comp(Dict("q" => state(2.0)), eq(deriv("q"), plus(mul(-0.4, "q"), mul(0.25, "Fp.p")))),
        "F" => comp(Dict("r" => state(1.0)), eq(deriv("r"), mul(-1, "r"))),
        "T" => comp(
            Dict("z" => state(0.25), "start" => observed, "d" => param(1), "e" => param(1)),
            eq(deriv("z"), plus(mul("d", "Fp.flux", "Fp.flux"), mul("e", "start"))),
            eq("start", "z")
        ),
        "Finish" => comp(Dict("w" => state(0.0), "d" => param(1)), eq(deriv("w"), mul("d", "S.q")))
    )
    body = Dict{String, Any}(
        "slow" => "S", "fast" => ["Fu", "Fp"], "alg" => "WRF_RK3", "substeps" => substeps,
        "hold" => ["Fp.c"], "lag" => ["Fp.pl"], "carry" => ["Fp.prev"],
        "scalar" => "T", "scalar_last" => ["T"], "average" => ["Fp.flux"], "step_start" => ["T.start"],
        "frozen" => [Dict("every" => "F", "period" => 2dt, "phase" => 0, "hold" => "tendency")],
        "bind_dt" => Dict("T.d" => "macro", "T.e" => "macro"), "finish_last" => "Finish"
    )
    config = Dict{String, Any}(
        "esm_integrator" => "0.1.0", "model" => "model.esm", "step" => Dict("dt" => dt),
        "schedule" => Dict("split_explicit" => body),
        "operators" => Dict(name => Dict{String, Any}("select" => Dict("components" => name)) for name in keys(models))
    )
    config["operators"]["T"]["bind_dt"] = Dict("T.d" => "leaf")
    config["operators"]["Finish"]["bind_dt"] = Dict("Finish.d" => "macro")

    function reference(implicit; macro_step = dt, scalar_correction = 0.0)
        p, u, q, r, z, w = 0.5, 1.0, 2.0, 1.0, 0.25, 0.0
        frozen = 0.0
        for i in 1:steps
            pn, un, qn, rn, zn = p, u, q, r, z
            isodd(i) && (frozen = -rn)
            carried = 0.0
            for (stage, (h, count)) in enumerate(((dt / 3, 1), (dt / 2, 2), (dt, 4)))
                c = 1 + 0.25q + 0.2p^2
                qstar = q
                slow = -0.4q + 0.25p
                p, u = pn, un
                previous_pressure, flux = c * p, 0.0
                τ = h / count
                for _ in 1:count
                    pressure = c * p
                    u += τ * (-2p - 0.3 * (pressure - previous_pressure) - 0.2carried)
                    p = implicit ? (p + τ * (2u - (1 - θ) * c * p)) / (1 + τ * θ * c) : p + τ * (2u - c * p)
                    previous_pressure, carried = pressure, u
                    flux += u * (1 + qstar)
                end
                q, r = qn + h * slow, rn + h * frozen
                z = zn + h * (h * (flux / count)^2 + macro_step * zn)
                if stage == 3
                    z += h * scalar_correction * zn
                    w += dt * macro_step * qstar
                end
            end
        end
        return [r, w, p, u, q, z]
    end

    mktempdir() do dir
        write(
            joinpath(dir, "model.esm"), JSON.json(
                Dict(
                    "esm" => "1.3.0", "metadata" => Dict("name" => "split-oscillator"),
                    "models" => models, "solver" => Dict("time_span" => Dict("start" => 0, "end" => steps * dt))
                )
            )
        )
        input = joinpath(dir, "split.run.json")
        for mode in ("implicit", "explicit")
            body["fast_alg"] = Dict("forward_backward" => Dict("vertical" => mode, "epssm" => epssm))
            write(input, JSON.json(config))
            draft = plan(input)
            data = plan_dict(draft)
            @test !haskey(data["derived"], "derived/S.jacobian.esm")
            @test !haskey(data["derived"], "derived/Fu.jacobian.esm")
            @test haskey(data["derived"], "derived/Fp.jacobian.esm") == (mode == "implicit")
            @test data["operators"]["Fu"]["held"] == ["Fp.c", "Fp.pl", "Fp.prev"]
            @test data["operators"]["Fu"]["lagged"] == ["Fp.pl"]
            @test data["operators"]["Fu"]["carried"] == ["Fp.prev"]
            @test data["operators"]["T"]["averaged"] == ["Fp.flux"]
            @test data["operators"]["T"]["step_start"] == ["T.start"]
            @test data["schedule"]["split_explicit"]["scalar_bind_dt"]["T"]["T.d"] == "leaf"
            @test data["schedule"]["split_explicit"]["finish_bind_dt"]["Finish"]["Finish.d"] == "macro"
            out = joinpath(dir, mode)
            write_plan(draft, out)
            run, _ = build_plan_run(out)
            forward!(run)
            @test run.retcode == "Success"
            @test run.u ≈ reference(mode == "implicit") rtol = 2.0e-12
            @test replay(run)[1] == run.u
            @test rerun_macro(run, steps - 1)[1] == run.u
            expected = copy(run.u)
            forward!(run)
            @test run.u == expected
        end

        # Nest two split invocations per macro step. A last-stage-only
        # contribution uses the step-start sample of each split invocation.
        correction = 0.2
        models["TL"] = comp(Dict("zl" => state(0.25)), eq(deriv("zl"), mul(correction, "T.start")))
        model["coupling"] = [Dict("type" => "operator_compose", "systems" => ["T", "TL"], "translate" => Dict("T.z" => "TL.zl"))]
        nested = deepcopy(config)
        nested["operators"]["TL"] = Dict("select" => Dict("components" => "TL"))
        nested["schedule"]["split_explicit"]["scalar_last"] = ["T", "TL"]
        nested["schedule"] = Dict("subcycle" => nested["schedule"], "n" => 2)
        nested["step"]["dt"] = 2dt
        write(model_path, JSON.json(model))
        write(input, JSON.json(nested))
        out = joinpath(dir, "nested")
        write_plan(plan(input), out)
        run, _ = build_plan_run(out)
        forward!(run)
        @test run.retcode == "Success"
        @test run.u ≈ reference(false; macro_step = 2dt, scalar_correction = correction) rtol = 2.0e-12
        @test replay(run)[1] == run.u
        @test rerun_macro(run, 1)[1] == run.u

        delete!(models, "TL")
        delete!(model, "coupling")
        write(model_path, JSON.json(model))
        for (key, value) in ("substeps" => 3, "fast" => ["S", "Fp"], "hold" => ["Fp.p"], "average" => ["Fp.pl"])
            bad = deepcopy(config)
            bad["schedule"]["split_explicit"][key] = value
            write(input, JSON.json(bad))
            err = try
                plan(input)
                nothing
            catch e
                e
            end
            @test err isa EarthSciIntegrator.PlannerRefusal
            @test err.code == "split_explicit_invalid"
        end
    end
end
