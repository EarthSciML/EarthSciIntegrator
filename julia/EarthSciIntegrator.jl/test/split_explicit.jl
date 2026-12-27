using EarthSciIntegrator: build_plan_run, forward!, odefunction, plan, plan_dict, replay, rerun_macro, write_plan
using LinearAlgebra: Bidiagonal, I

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
        model = Dict{String, Any}(
            "esm" => "1.3.0", "metadata" => Dict("name" => "split-oscillator"),
            "models" => models, "solver" => Dict("time_span" => Dict("start" => 0, "end" => steps * dt))
        )
        model_path = joinpath(dir, "model.esm")
        write(model_path, JSON.json(model))
        input = joinpath(dir, "split.run.json")
        for mode in ("implicit", "explicit")
            body["fast_alg"] = Dict("forward_backward" => Dict("vertical" => mode, "epssm" => epssm))
            write(input, JSON.json(config))
            draft = plan(input; validate = mode == "implicit" ? "full" : nothing)
            data = plan_dict(draft)
            @test !haskey(data["derived"], "derived/S.jacobian.esm")
            @test !haskey(data["derived"], "derived/Fu.jacobian.esm")
            # §6.2: only the implicit fast stage differentiates Fp, and its
            # band in column Fu.u falls outside its writes, so its Jacobian
            # document is the split one, with the own-column bands only; the
            # plan's structure keeps every band.
            @test !haskey(data["derived"], "derived/Fp.jacobian.esm")
            @test haskey(data["derived"], "derived/Fp.split_jacobian.esm") == (mode == "implicit")
            fp_bands = data["operators"]["Fp"]["structure"]["bands"]
            @test any(b -> b["col"] == "Fu.u", fp_bands)
            if mode == "implicit"
                @test data["derived"]["derived/Fp.split_jacobian.esm"]["kind"] == "split_jacobian"
                bytes = EarthSciIntegrator.derived_files(draft.ctx.backend)["derived/Fp.split_jacobian.esm"]
                fields = keys(JSON.parse(bytes)["models"]["JacobianEval"]["variables"])
                @test length(fields) == count(b -> b["col"] == "Fp.p", fp_bands)
                # §8.1: the numerical band check holds Fu.u at its sample.
                @test draft.ctx.backend.report["band_model"]["Fp"] <= 1.0e-10
            end
            # D151, D175: a split node's frozen operator is classified frozen,
            # the operators it advances split_explicit (as Rust's planner does).
            @test data["operators"]["F"]["stiffness"]["source"] == "frozen"
            @test data["operators"]["S"]["stiffness"]["source"] == "split_explicit"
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
            forward!(run; history = true)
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
        forward!(run; history = true)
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

        # D199: the plan carries implicit_solve and jacobian as written (as
        # Rust's planner writes them), the invalid pairs are refused, and the
        # Julia runtime refuses the linearized θ-step it does not implement
        # rather than run the converged one in its place.
        fb(v) = (c = deepcopy(config); merge!(c["schedule"]["split_explicit"]["fast_alg"]["forward_backward"], v); c)
        config["schedule"]["split_explicit"]["fast_alg"] = Dict("forward_backward" => Dict{String, Any}("epssm" => epssm))
        lin = fb(Dict("implicit_solve" => "linearized", "jacobian" => "stage"))
        write(input, JSON.json(lin))
        draft = plan(input)
        written = plan_dict(draft)["schedule"]["split_explicit"]["fast_alg"]["forward_backward"]
        @test written["implicit_solve"] == "linearized"
        @test written["jacobian"] == "stage"
        out = joinpath(dir, "linearized")
        write_plan(draft, out)
        @test_throws EarthSciIntegrator.UnsupportedError build_plan_run(out)
        for (v, key) in (
                Dict("implicit_solve" => "linearized", "vertical" => "explicit") => "implicit_solve",
                Dict("jacobian" => "stage") => "jacobian",
            )
            write(input, JSON.json(fb(v)))
            err = try
                plan(input)
                nothing
            catch e
                e
            end
            @test err isa EarthSciIntegrator.PlannerRefusal
            @test err.code == "split_explicit_invalid"
            @test err.at == "/schedule/split_explicit/fast_alg/forward_backward/$key"
        end
        # The defaults, written, run as before.
        write(input, JSON.json(fb(Dict("implicit_solve" => "converged", "jacobian" => "substep"))))
        out = joinpath(dir, "defaults")
        write_plan(plan(input), out)
        run, _ = build_plan_run(out)
        forward!(run)
        @test run.u ≈ reference(true) rtol = 2.0e-12
    end
end

@testset "split Jacobians with switching and frozen uses" begin
    expr(op, args...) = Dict("op" => op, "args" => Any[args...])
    function component(name, initial, rhs)
        return Dict(
            "variables" => Dict(name => Dict("type" => "unknown", "default" => initial)),
            "equations" => [Dict("lhs" => Dict("op" => "D", "args" => [name], "wrt" => "t"), "rhs" => rhs)]
        )
    end
    models = Dict(
        "S" => component("u", 1.0, -0.1),
        "F" => component(
            "p", 0.5, expr("-", "S.u", expr("ifelse", expr(">", "p", 0.0), "p", expr("*", expr("index", "k", 1), "p")))
        )
    )
    models["F"]["variables"]["k"] = Dict("type" => "parameter", "shape" => ["cell"], "default" => [2.0, 1.0])
    split = Dict("split_explicit" => Dict("slow" => "S", "fast" => "F", "alg" => "WRF_RK3", "substeps" => 2))
    config = Dict{String, Any}(
        "esm_integrator" => "0.1.0", "model" => "model.esm", "step" => Dict("dt" => 0.125),
        "schedule" => split,
        "operators" => Dict(name => Dict("select" => Dict("components" => name)) for name in keys(models))
    )
    model = Dict(
        "esm" => "1.3.0", "metadata" => Dict("name" => "split-jacobian"),
        "index_sets" => Dict("cell" => Dict("kind" => "interval", "size" => 2)),
        "models" => models, "solver" => Dict("time_span" => Dict("start" => 0, "end" => 0.25))
    )
    mktempdir() do dir
        model_path = joinpath(dir, "model.esm")
        input = joinpath(dir, "split.run.json")
        # The split's steps are fixed, so F has switching surfaces, and its
        # Jacobian a shifted form, only where an adaptive leaf names it too
        # (spec/methods.md §16.1).
        @testset "state-dependent switching in an implicit fast operator, $(located ? "" : "not ")located" for located in (false, true)
            m, c = deepcopy(model), deepcopy(config)
            if located
                m["models"]["L"] = component("q", 1.0, expr("*", -1, "q"))
                c["operators"]["L"] = Dict("select" => Dict("components" => "L"))
                c["schedule"] = Dict("sequence" => [split, Dict("leaf" => "L", "alg" => "Tsit5", "frozen" => ["F"])])
            end
            write(model_path, JSON.json(m))
            write(input, JSON.json(c))
            draft = plan(input)
            @test haskey(plan_dict(draft)["derived"], "derived/F.split_jacobian.esm")
            out = joinpath(dir, "switching_$located")
            write_plan(draft, out)
            run, _ = build_plan_run(out)
            forward!(run)
            @test run.retcode == "Success"

            ESI = EarthSciIntegrator
            if ESI.NAMED_ARRAY_SLOTS
                server = ESI.PlanServer(out; array_parameters = ["F.k"])
                op = server.pp.prob.operators["F"]
                @test (ESI.op_switching(op) !== nothing) == located
                j = only(ESI.layout_dofs(server.pp, ["F.p"]))
                for k in (3.0, 5.0)
                    served = ESI.serve_run!(server, Dict("F.k" => [k, 1.0]))
                    # The p <= 0 branch: forced at the positive initial state
                    # by the surface's shift, or at a negative one.
                    u, p = copy(served.u0), served.p
                    located ? (p = vcat(p, Inf)) : (u[j] = -0.5)
                    J = ESI.DenseJacobian{Float64}(length(u))
                    ESI.jac!(op, J, u, p, served.tspan[1])
                    @test J.A[j, j] == -k
                end
            end
        end
        @testset "implicit fast operator also frozen in an auto leaf" begin
            models["F"] = component("p", 0.5, expr("-", "S.u", "p"))
            models["L"] = component("q", 1.0, expr("*", -1, "q"))
            config["operators"]["L"] = Dict("select" => Dict("components" => "L"))
            config["schedule"] = Dict("sequence" => [split, Dict("leaf" => "L", "alg" => "auto", "frozen" => ["F"])])
            write(model_path, JSON.json(model))
            write(input, JSON.json(config))
            draft = plan(input)
            @test draft.stiffness["F"] == (:nonstiff, "split_explicit")
            @test haskey(plan_dict(draft)["derived"], "derived/F.split_jacobian.esm")
        end
    end
end

@testset "stage maps and implicit_after in a split_explicit plan" begin
    dt, ns, steps = 0.125, 4, 3
    expr(op, args...) = Dict("op" => op, "args" => Any[args...])
    eq(lhs, rhs) = Dict("lhs" => lhs, "rhs" => rhs)
    deriv(x) = Dict("op" => "D", "args" => [x], "wrt" => "t")
    state(x) = Dict("type" => "unknown", "default" => x)
    parameter = Dict("type" => "parameter", "default" => 1.0)
    observed = Dict("type" => "unknown")
    comp(vars, eqs...) = Dict("variables" => vars, "equations" => collect(eqs))
    models = Dict(
        "W" => comp(
            Dict("w" => state(0.4), "ph" => state(-0.3), "wt" => observed, "pht" => observed, "mapped" => observed),
            eq(deriv("w"), "wt"), eq("wt", expr("+", "A.fw", "Dm.f")),
            eq(deriv("ph"), "pht"), eq("pht", "A.fph"),
            eq("mapped", expr("+", "ph", expr("*", 0.1, "S.q"), expr("*", 0.01, "t")))
        ),
        "A" => comp(Dict("fw" => observed, "fph" => observed), eq("fw", expr("*", -1, "W.ph")), eq("fph", expr("*", 2, "W.w"))),
        "Dm" => comp(
            Dict("f" => observed, "h" => parameter),
            eq("f", expr("*", -1, expr("+", 2, "h"), expr("+", "W.w", "S.qh", expr("*", 0.2, "W.ph"))))
        ),
        "S" => comp(
            Dict("q" => state(0.05), "qh" => observed, "floor" => observed, "dk" => parameter),
            eq(deriv("q"), expr("+", expr("*", -0.5, "q"), "W.w", -4)), eq("qh", "q"),
            eq("floor", expr("max", "q", expr("*", -1, "dk")))
        )
    )
    operators = Dict(
        "slow" => Dict("select" => Dict("components" => "S")),
        "fast" => Dict("select" => Dict("components" => "A")),
        "damp" => Dict("select" => Dict("components" => "Dm"), "bind_dt" => Dict("Dm.h" => "leaf")),
        "clip" => Dict("map" => Dict("S.q" => "S.floor"), "bind_dt" => Dict("S.dk" => "node")),
        "shift" => Dict("map" => Dict("W.ph" => "W.mapped"))
    )
    after = [Dict("op" => "damp", "after" => "fast", "reform" => ["W.ph"])]
    body = Dict{String, Any}(
        "slow" => "slow", "fast" => "fast", "alg" => "WRF_RK3", "substeps" => ns,
        "hold" => ["S.qh"], "implicit_after" => after, "stage_map" => ["clip", "shift"]
    )
    config = Dict(
        "esm_integrator" => "0.1.0", "model" => "model.esm", "inline" => ["W"], "step" => Dict("dt" => dt),
        "operators" => operators, "schedule" => Dict("split_explicit" => body)
    )

    function reference(θ; frozen_first = false, hold_first = false)
        q, ph, w = 0.05, -0.3, 0.4
        for k in 0:(steps - 1)
            qn, pn, wn = q, ph, w
            for (stage, (dk, count)) in enumerate(((dt / 3, 1), (dt / 2, ns ÷ 2), (dt, ns)))
                rq = -0.5q + w - 4
                qheld = hold_first && stage > 1 ? 0.0 : q
                ph, w = pn, wn
                h = dk / count
                first = frozen_first && stage == 1 ? -3 * (wn + qn + 0.2pn) : 0.0
                for _ in 1:count
                    p0, w0 = ph, w
                    w1 = (w0 - h * p0 - 2h^2 * θ * (1 - θ) * w0 + h * first) / (1 + 2h^2 * θ^2)
                    γ = 2 + h
                    ph1 = p0 + 2h * (θ * w1 + (1 - θ) * w0)
                    w = frozen_first ? w1 : (w1 - h * γ * (qheld + 0.2ph1)) / (1 + h * γ)
                    ph = p0 + 2h * (θ * w + (1 - θ) * w0)
                end
                q = max(qn + dk * rq, -dk)
                ph += 0.1q + 0.01 * (k * dt + dk)
            end
        end
        return [q, ph, w]
    end

    mktempdir() do dir
        model = Dict(
            "esm" => "1.3.0", "metadata" => Dict("name" => "split-after-map"),
            "models" => models, "solver" => Dict("time_span" => Dict("start" => 0, "end" => steps * dt))
        )
        write(joinpath(dir, "model.esm"), JSON.json(model))
        input = joinpath(dir, "split.run.json")
        for (vertical, θ) in (("implicit", 0.6), ("explicit", 0.0))
            body["fast_alg"] = Dict("forward_backward" => Dict("vertical" => vertical, "epssm" => 0.2))
            write(input, JSON.json(config))
            draft = plan(input)
            data = plan_dict(draft)
            resolved = data["schedule"]["split_explicit"]
            @test resolved["stage_map"] == ["clip", "shift"]
            @test resolved["stage_map_bind_dt"] == Dict("clip" => Dict("S.dk" => "node"))
            @test resolved["implicit_after"] == after
            @test resolved["implicit_after_bind_dt"] == Dict("damp" => Dict("Dm.h" => "leaf"))
            @test data["operators"]["damp"]["held"] == ["S.qh"]
            @test any(b -> b["col"] == "W.ph", data["operators"]["damp"]["structure"]["bands"])
            @test haskey(data["derived"], "derived/damp.jacobian.esm")
            @test !haskey(data["derived"], "derived/damp.split_jacobian.esm")
            out = joinpath(dir, vertical)
            write_plan(draft, out)
            run, _ = build_plan_run(out)
            forward!(run; history = true)
            @test run.retcode == "Success"
            @test run.u ≈ reference(θ) rtol = 2.0e-12
            @test replay(run)[1] == run.u
        end
        first = deepcopy(config)
        first_body = first["schedule"]["split_explicit"]
        delete!(first_body, "implicit_after")
        delete!(first_body, "hold")
        first_body["frozen_first"] = "damp"
        # A frozen_first operator's own bind_dt has no specified step: refused
        # (unsupported_operator_bind_dt, spec/run-config.md §4.4).
        write(input, JSON.json(first))
        err = try
            plan(input)
            nothing
        catch e
            e
        end
        @test err isa EarthSciIntegrator.PlannerRefusal
        @test err.code == "unsupported_operator_bind_dt"
        @test err.at == "/operators/damp/bind_dt"
        delete!(first["operators"]["damp"], "bind_dt")
        for (vertical, θ) in (("implicit", 0.6), ("explicit", 0.0))
            first_body["fast_alg"] = Dict("forward_backward" => Dict("vertical" => vertical, "epssm" => 0.2))
            write(input, JSON.json(first))
            draft = plan(input)
            data = plan_dict(draft)
            @test data["schedule"]["split_explicit"]["frozen_first"] == ["damp"]
            @test !haskey(data["derived"], "derived/damp.jacobian.esm")
            out = joinpath(dir, "first_$vertical")
            write_plan(draft, out)
            run, _ = build_plan_run(out)
            forward!(run; history = true)
            @test run.retcode == "Success"
            @test run.u ≈ reference(θ; frozen_first = true) rtol = 2.0e-12
            @test replay(run)[1] == run.u
        end

        # D197: hold_first reads S.qh as held in stage 1 and as zero after.
        hf = deepcopy(config)
        hf["schedule"]["split_explicit"]["hold_first"] = ["S.qh"]
        for (vertical, θ) in (("implicit", 0.6), ("explicit", 0.0))
            hf["schedule"]["split_explicit"]["fast_alg"] = Dict("forward_backward" => Dict("vertical" => vertical, "epssm" => 0.2))
            write(input, JSON.json(hf))
            draft = plan(input)
            @test plan_dict(draft)["schedule"]["split_explicit"]["hold_first"] == ["S.qh"]
            out = joinpath(dir, "hold_first_$vertical")
            write_plan(draft, out)
            run, _ = build_plan_run(out)
            forward!(run; history = true)
            @test run.retcode == "Success"
            @test run.u ≈ reference(θ; hold_first = true) rtol = 2.0e-12
            @test !(run.u ≈ reference(θ))
        end

        for (key, value, code, pointer) in (
                ("stage_map", ["fast"], "operator_kind_mismatch", "/schedule/split_explicit/stage_map/0"),
                ("implicit_after", [Dict("op" => "damp", "after" => "fast", "reform" => ["W.w"])], "split_explicit_invalid", "/schedule/split_explicit/implicit_after/0/reform/0"),
                ("frozen_first", "damp", "split_explicit_invalid", "/schedule/split_explicit/frozen_first"),
                ("hold_first", ["W.mapped"], "split_explicit_invalid", "/schedule/split_explicit/hold_first/0"),
            )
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
            @test err.code == code
            @test err.at == pointer
        end

        # An ordinary invocation of damp holds S.qh, owned by the slow term.
        split = first["schedule"]
        first["schedule"] = Dict("sequence" => [split, Dict("leaf" => "damp", "alg" => "ForwardEuler", "dt" => "step")])
        write(input, JSON.json(first))
        err = try
            plan(input)
            nothing
        catch e
            e
        end
        @test err isa EarthSciIntegrator.PlannerRefusal
        @test err.code == "split_explicit_invalid"
        @test err.at == "/schedule/sequence/0/split_explicit/frozen_first"

        out = joinpath(dir, "explicit")
        manifest_path = joinpath(out, "plan.json")
        manifest = JSON.parsefile(manifest_path)
        manifest["schedule"]["split_explicit"]["frozen_first"] = ["damp"]
        write(manifest_path, JSON.json(manifest))
        @test_throws EarthSciIntegrator.ConfigError build_plan_run(out)
    end
end

@testset "interleaved block storage (Rust's interleaved_blocks)" begin
    ib = EarthSciIntegrator.interleaved_blocks
    # Leaf DOFs are model DOFs 1:3 and 8:13 (loc their leaf index). Leaf rows
    # 4 and 7 both couple to row 1; model DOF 5 is outside the leaf (held),
    # so its point does not enter the leaf's matrix.
    loc = zeros(Int, 13)
    for (i, d) in enumerate([1, 2, 3, 8, 9, 10, 11, 12, 13])
        loc[d] = i
    end
    points = [(1, 8, 1), (2, 1, 11), (3, 13, 5)]
    @test ib(loc, points, 9) == EarthSciIntegrator.BlockDiagonalStructure(3, 3)
    # One off-block dependency prevents the factorization.
    @test ib(loc, vcat(points, [(4, 8, 9)]), 9) === nothing
    # A purely diagonal Jacobian has one DOF per block.
    @test ib(loc, [(1, 8, 8)], 9) == EarthSciIntegrator.BlockDiagonalStructure(9, 1)
end

@testset "an implicit split fast stage factors independent $nz-level columns" for (nz, solver) in ((3, :block_lu), (123, :sparse_block_lu))
    # Fp's horizontal stencil reads Fu.u, held during Fp's step. Only the
    # vertical couplings of Fp.p enter the implicit solve.
    dt, substeps, steps, epssm, c, b = 0.125, 4, 4, 0.2, 1.5, 0.5
    θ = (1 + epssm) / 2
    nx = 3
    p0 = [0.5 + 0.05i + 0.002k for i in 1:nx, k in 1:nz]
    u0 = [1.0 + 0.1i - 0.003k for i in 1:nx, k in 1:nz]
    x, z = [1, nx], [1, nz]
    ix(v, i = "i", k = "k") = Dict("op" => "index", "args" => Any[v, i, k])
    faq(e, xr = x, zr = z) = Dict("op" => "faq", "args" => [], "output_idx" => ["i", "k"], "ranges" => Dict("i" => xr, "k" => zr), "expr" => e)
    pieces(regions, values) = Dict("op" => "makearray", "args" => [], "regions" => regions, "values" => values)
    state(a) = Dict("type" => "unknown", "shape" => ["x", "z"], "default" => [a[i, :] for i in 1:nx])
    deriv(x) = Dict("op" => "D", "args" => [x], "wrt" => "t")
    mul(a...) = Dict("op" => "*", "args" => Any[a...])
    plus(a...) = Dict("op" => "+", "args" => Any[a...])
    horizontal = pieces(
        [[[1, nx - 1], z], [[nx, nx], z]], [
            faq(ix("Fu.u", plus("i", 1)), [1, nx - 1]), faq(ix("Fu.u"), [nx, nx]),
        ]
    )
    vertical = pieces(
        [[x, [1, 1]], [x, [2, nz]]], [
            faq(mul(-c, ix("p")), x, [1, 1]),
            faq(plus(mul(-c, ix("p")), mul(b, ix("p", "i", plus("k", -1)))), x, [2, nz]),
        ]
    )
    models = Dict(
        "Fu" => Dict(
            "variables" => Dict("u" => state(u0)),
            "equations" => [Dict("lhs" => deriv("u"), "rhs" => faq(mul(-2, ix("Fp.p"))))]
        ),
        "Fp" => Dict(
            "variables" => Dict("p" => state(p0)),
            "equations" => [Dict("lhs" => deriv("p"), "rhs" => plus(horizontal, vertical))]
        ),
        "S" => Dict(
            "variables" => Dict("q" => Dict("type" => "unknown", "default" => 2.0)),
            "equations" => [Dict("lhs" => deriv("q"), "rhs" => mul(-0.4, "q"))]
        ),
    )
    model = Dict(
        "esm" => "1.3.0", "metadata" => Dict("name" => "split-blocks"),
        "index_sets" => Dict("x" => Dict("kind" => "interval", "size" => nx), "z" => Dict("kind" => "interval", "size" => nz)),
        "models" => models, "solver" => Dict("time_span" => Dict("start" => 0, "end" => steps * dt))
    )
    config = Dict(
        "esm_integrator" => "0.1.0", "model" => "model.esm", "step" => Dict("dt" => dt),
        "axes" => Dict("horizontal" => ["x"], "vertical" => "z"),
        "operators" => Dict(k => Dict("select" => Dict("components" => k)) for k in keys(models)),
        "schedule" => Dict(
            "split_explicit" => Dict(
                "slow" => "S", "fast" => ["Fu", "Fp"], "alg" => "WRF_RK3", "substeps" => substeps,
                "fast_alg" => Dict("forward_backward" => Dict("vertical" => "implicit", "epssm" => epssm))
            )
        )
    )
    function reference()
        A = Bidiagonal(fill(-c, nz), fill(b, nz - 1), :L)
        p, u = copy(p0), copy(u0)
        for _ in 1:steps
            pn, un = copy(p), copy(u)
            for (h, count) in ((dt / 3, 1), (dt / 2, 2), (dt, substeps))
                p, u = copy(pn), copy(un)
                τ = h / count
                for _ in 1:count
                    u .-= 2τ .* p
                    for i in 1:nx
                        col = p[i, :]
                        forcing = u[min(i + 1, nx), :]
                        p[i, :] = (I - τ * θ * A) \ (col + τ * (forcing + (1 - θ) * (A * col)))
                    end
                end
            end
        end
        return p, u
    end
    mktempdir() do dir
        write(joinpath(dir, "model.esm"), JSON.json(model))
        write(joinpath(dir, "split.run.json"), JSON.json(config))
        write_plan(plan(joinpath(dir, "split.run.json")), joinpath(dir, "plan"))
        run, pp = build_plan_run(joinpath(dir, "plan"))
        fp = only(l for l in run.root.fast if l.opnames == ["Fp"])
        @test only(fp.ops.ops).op.class == "stencil"
        @test EarthSciIntegrator.structure(fp.ops) == EarthSciIntegrator.BlockDiagonalStructure(nx, nz)
        @test fp.linsolve.kind === solver
        forward!(run)
        @test run.retcode == "Success"
        pref, uref = reference()
        p = run.u[EarthSciIntegrator.variable_dofs(pp.prob, "Fp.p")]
        u = run.u[EarthSciIntegrator.variable_dofs(pp.prob, "Fu.u")]
        @test p ≈ vec(pref) rtol = 1.0e-12
        @test u ≈ vec(uref) rtol = 1.0e-12
    end
end

@testset "own-column Jacobian across separate leaves" begin
    @isdefined(REPO) || include("paths.jl")
    cfg = JSON.parsefile(joinpath(PFIX, "toy_advection_reaction", "strang.run.json"))
    model = JSON.parsefile(joinpath(CONF, "toys", "advection_reaction.esm"))
    # Transport writes A. Reaction now writes only B, but still reads A.
    popfirst!(model["models"]["Reaction"]["equations"])
    model["coupling"][1]["require_match"] = false
    mktempdir() do dir
        cfg["model"] = "model.esm"
        write(joinpath(dir, cfg["model"]), JSON.json(model))
        input = joinpath(dir, "run.json")
        explicit = cfg["schedule"]
        cfg["schedule"] = "auto"
        write(input, JSON.json(cfg))
        draft = plan(input)
        @test haskey(plan_dict(draft)["derived"], "derived/reaction.split_jacobian.esm")
        @test draft.stiffness["reaction"][2] == "gershgorin"
        @test EarthSciIntegrator.gershgorin_bound(draft.ctx.backend, draft.ctx, draft.ctx.ops["reaction"]) == 25.0

        cfg["schedule"] = explicit
        reaction = explicit["strang"][2]
        reaction["alg"] = "RK4"
        reaction["dt"] = 0.001
        delete!(reaction, "jacobian")
        delete!(reaction, "linsolve")
        write(input, JSON.json(cfg))
        out = joinpath(dir, "plan")
        write_plan(plan(input), out)
        run, pp = build_plan_run(out; passes = "interning=off")
        @test forward!(run).retcode == "Success"
        op = pp.prob.operators["reaction"]
        handle = getfield(op, :jac)
        jac_label = "derived/reaction.split_jacobian.esm"
        @test handle isa EarthSciIntegrator.DeferredBuild
        @test !EarthSciIntegrator.provides(op, :vjp_u)
        @test handle.value === nothing
        @test !any(b -> b.label == jac_label, EarthSciIntegrator.pass_builds(pp))

        ops = EarthSciIntegrator.OperatorSum((pp.prob.operators["transport"], op))
        @test odefunction(ops).jac === nothing
        @test odefunction(ops; inplace = false).jac === nothing

        # A joint implicit leaf would need the omitted derivative dB'/dA.
        cfg = Dict{String, Any}("esm_integrator" => "0.1.0", "step" => pp.plan["step"])
        cfg["schedule"] = Dict(
            "leaf" => ["transport", "reaction"], "alg" => "BackwardEuler",
            "implicit_solve" => "linearized", "dt" => "step"
        )
        @test_throws r"operator 'reaction'.*does not provide jac" EarthSciIntegrator.build_run(cfg; tspan = pp.prob.tspan, prob = pp.prob)
        @test handle.value === nothing
        cfg["schedule"] = Dict("leaf" => ["transport", "reaction"], "alg" => "RK4", "dt" => 0.005)
        run = EarthSciIntegrator.build_run(cfg; tspan = pp.prob.tspan, prob = pp.prob)
        @test forward!(run).retcode == "Success"
        f = odefunction(run.root)
        @test f.jac === nothing
        @test f.jvp === nothing
        @test f.vjp === nothing
        @test odefunction(run.root; inplace = false).jac === nothing
        @test handle.value === nothing

        cfg["schedule"] = Dict("leaf" => "reaction", "alg" => "BackwardEuler", "implicit_solve" => "linearized", "dt" => "step")
        run = EarthSciIntegrator.build_run(cfg; tspan = pp.prob.tspan, prob = pp.prob)
        @test forward!(run).retcode == "Success"
        @test handle.value isa EarthSciIntegrator.PlanDocument
        jac_build = only(b for b in EarthSciIntegrator.pass_builds(pp) if b.label == jac_label)
        @test !only(r for r in jac_build.records if r.name == "interning").ran
    end
end
