# Held inputs (spec/plan.md §5.4.1, D165) in the Julia runtime: the fixture
# `held_inputs`, whose boundary layer reads radiation's heating, planned and
# run, against the same steps written out by hand. The boundary layer's
# BackwardEuler leaf holds `Rad.heat` at its step's start, so its step is
# linear in `T` and its Newton iteration converges at once. The Rust
# counterpart is `rust/earthsci-integrator/tests/held_runtime.rs`.
@testset "held inputs (D165)" begin
    k, c, f, dt = 0.0002, 0.001, 0.5, 60.0
    heat(T) = -k * (T - 250.0) * (T / 290.0)
    # The planner fixture tests regenerate these plans and check their bytes.
    held_plan(case) = joinpath(PFIX, "held_inputs", "$case.golden")
    function final(case)
        run, pp = EarthSciIntegrator.build_plan_run(held_plan(case))
        forward!(run)
        @test run.retcode == "Success"
        n = round(Int, (run.tspan[2] - run.tspan[1]) / dt)
        return pp.plan, run.outputs[end][2], n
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
    p = JSON.parsefile(joinpath(held_plan("together"), "plan.json"))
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

    # The fixture `held_switching_start`: x starts exactly on `x > 1`, and the
    # rate that decides its side is a held input. From the side the comparison
    # takes as written the first step would be a crossing located within
    # rounding of the start.
    @testset "a start on a switching surface, $case (§5.4.1)" for case in ("rodas4", "tsit5", "frozen")
        source = joinpath(PFIX, "held_switching_start")
        plan = joinpath(source, "$case.golden")
        if case == "frozen"
            # Only the frozen sum supplies x's positive starting rate.
            config = JSON.parsefile(joinpath(source, "rodas4.run.json"))
            config["model"] = joinpath(source, "model.esm")
            leaf = config["schedule"]["sequence"][1]
            leaf["leaf"] = "s"
            leaf["frozen"] = ["m"]
            dir = mktempdir()
            input = joinpath(dir, "frozen.run.json")
            write(input, JSON.json(config))
            plan = joinpath(dir, "plan")
            EarthSciIntegrator.write_plan(EarthSciIntegrator.plan(input), plan)
        end
        run, pp = EarthSciIntegrator.build_plan_run(plan)
        if case == "frozen"
            @test !haskey(pp.plan["operators"]["m"], "held")
        else
            @test pp.plan["operators"]["m"]["held"] == ["Rad.heat"]
        end
        forward!(run; history = true)
        @test run.retcode == "Success"
        records = [r for r in run.tape.records if r isa EarthSciIntegrator.LeafRecord]
        @test records[1].steps[1][2] > 1.0e-6
        state = Dict(zip(("M.x", "Rad.y", "S.c"), run.outputs[end][2]))
        @test close([state["M.x"], state["Rad.y"], state["S.c"]], [1.5, 0.5, 2.0])
    end

    @testset "firing inside the first step of the next invocation" begin
        source = joinpath(PFIX, "held_switching_start")
        model = JSON.parsefile(joinpath(source, "model.esm"))
        model["solver"]["time_span"]["end"] = 2
        rad = model["models"]["Rad"]
        rad["variables"]["y"]["default"] = 0
        rad["equations"][2]["rhs"] = 4
        config = JSON.parsefile(joinpath(source, "rodas4.run.json"))
        leaf = config["schedule"]["sequence"][1]
        leaf["leaf"] = "s"
        leaf["control"]["dt0"] = 1
        leaf["control"]["maxiters"] = 2
        leaf["frozen"] = [Dict("every" => "m", "period" => 2, "phase" => 1.5, "hold" => "tendency")]
        mktempdir() do dir
            write(joinpath(dir, "model.esm"), JSON.json(model))
            input = joinpath(dir, "every.run.json")
            write(input, JSON.json(config))
            plan = joinpath(dir, "plan")
            EarthSciIntegrator.write_plan(EarthSciIntegrator.plan(input), plan)
            run, _ = EarthSciIntegrator.build_plan_run(plan)
            forward!(run; history = true)
            @test run.retcode == "Success"
            # x stays on the surface until t=1. The firing at 1.5 replaces
            # its zero rate with +2 for the entire step, with no crossing.
            records = [r for r in run.tape.records if r isa EarthSciIntegrator.LeafRecord]
            @test records[3].steps == [(1.0, 1.0)]
            @test close(run.outputs[end][2], [3.0, 8.0, 3.0])
            @test EarthSciIntegrator.replay(run)[1] == run.outputs[end][2]
        end
    end

    @testset "a rejected first attempt whose retry leaves out a firing" begin
        source = joinpath(PFIX, "held_switching_start")
        model = JSON.parsefile(joinpath(source, "model.esm"))
        model["solver"]["time_span"]["end"] = 2
        rad = model["models"]["Rad"]
        rad["variables"]["y"]["default"] = 0
        rad["equations"][2]["rhs"] = 4
        # y is 0 in the first invocation and 4 in the second, where z's rate
        # makes the leaf reject its first attempt.
        s = model["models"]["S"]
        s["variables"]["z"] = Dict("type" => "unknown", "units" => "1", "default" => 0.0)
        rate = Dict("op" => "sin", "args" => [Dict("op" => "*", "args" => [40, "t"])])
        push!(
            s["equations"], Dict(
                "lhs" => Dict("op" => "D", "args" => ["z"], "wrt" => "t"),
                "rhs" => Dict("op" => "*", "args" => ["Rad.y", rate])
            )
        )
        config = JSON.parsefile(joinpath(source, "rodas4.run.json"))
        leaf = config["schedule"]["sequence"][1]
        leaf["leaf"] = "s"
        leaf["control"]["dt0"] = 1
        leaf["frozen"] = [Dict("every" => "m", "period" => 2, "phase" => 1.5, "hold" => "tendency")]
        mktempdir() do dir
            write(joinpath(dir, "model.esm"), JSON.json(model))
            input = joinpath(dir, "retry.run.json")
            write(input, JSON.json(config))
            plan = joinpath(dir, "plan")
            EarthSciIntegrator.write_plan(EarthSciIntegrator.plan(input), plan)
            run, pp = EarthSciIntegrator.build_plan_run(plan)
            forward!(run; history = true)
            @test run.retcode == "Success"
            record = [r for r in run.tape.records if r isa EarthSciIntegrator.LeafRecord][3]
            @test record.rejected > 0
            # x rests on the surface, where the comparison is false, until the
            # firing at 1.5. The first step that contains it crosses, and the
            # crossing is located at the firing: a shorter trial step leaves it
            # out and stays on the surface. So c's rate is 1 before 1.5, 2 after.
            @test any(((t, h),) -> t < 1.5 && isapprox(t + h, 1.5; atol = 1.0e-12), record.steps)
            total = only(run.outputs[end][2][EarthSciIntegrator.state_dofs(pp.layout, ["S.c"])])
            @test isapprox(total, 2.5; atol = 1.0e-9)
            @test EarthSciIntegrator.replay(run)[1] == run.outputs[end][2]
        end
    end

    # The model of `held_switching_start` after `edit!`, planned and run with
    # its config `case`; x starts at `x0`, whatever the model's own value is.
    function switching_start(edit!, case; x0 = 1.0, dt0 = nothing, freeze_m = false)
        source = joinpath(PFIX, "held_switching_start")
        model = JSON.parsefile(joinpath(source, "model.esm"))
        edit!(model)
        config = JSON.parsefile(joinpath(source, "$case.run.json"))
        config["model"] = "model.esm"
        leaf = config["schedule"]["sequence"][1]
        dt0 === nothing || (leaf["control"]["dt0"] = dt0)
        if freeze_m
            leaf["leaf"] = "s"
            leaf["frozen"] = ["m"]
        end
        return mktempdir() do dir
            write(joinpath(dir, "model.esm"), JSON.json(model))
            write(joinpath(dir, "run.json"), JSON.json(config))
            plan = joinpath(dir, "plan")
            EarthSciIntegrator.write_plan(EarthSciIntegrator.plan(joinpath(dir, "run.json")), plan)
            run, pp = EarthSciIntegrator.build_plan_run(plan)
            run.u0[EarthSciIntegrator.state_dofs(pp.layout, ["M.x"])] .= x0
            forward!(run; history = true)
            return run
        end
    end
    node(op, args...) = Dict{String, Any}("op" => op, "args" => collect(Any, args))

    @testset "crossing trials reuse a size-independent frozen sum" begin
        profile_reset!()
        profile_enable!(true)
        run = try
            switching_start("tsit5"; x0 = 0.75, dt0 = 1, freeze_m = true) do model
                # A constant rate removes the held input and crosses at t = 0.5.
                model["models"]["M"]["equations"][1]["rhs"] = 0.5
            end
        finally
            profile_enable!(false)
        end
        @test run.retcode == "Success"
        record = first(r for r in run.tape.records if r isa EarthSciIntegrator.LeafRecord)
        @test isapprox(record.steps[1][2], 0.5; atol = 1.0e-12)
        evaluations = sum(d["evaluations"] for d in profile_report()["documents"] if d["document"] == "m.rhs")
        # One freeze for the crossing attempt and one per accepted step.
        @test evaluations == record.accepted + 1
    end

    # The mode is decided once per invocation, also when the first attempt is
    # rejected or the first step's size is estimated: `m` is then evaluated
    # twice more, on the two sides of `x > 1`, than its leaf's steps need.
    @testset "one decision without frozen operators, dt0 $dt0" for dt0 in (nothing, 1)
        profile_reset!()
        profile_enable!(true)
        run = try
            switching_start("tsit5"; dt0) do model
                s = model["models"]["S"]
                s["variables"]["z"] = Dict("type" => "unknown", "units" => "1", "default" => 0.0)
                push!(
                    s["equations"], Dict(
                        "lhs" => Dict("op" => "D", "args" => ["z"], "wrt" => "t"),
                        "rhs" => node("*", 4, node("sin", node("*", 40, "t")))
                    )
                )
            end
        finally
            profile_enable!(false)
        end
        evaluations = sum(d["evaluations"] for d in profile_report()["documents"] if d["document"] == "m.rhs")
        record = first(r for r in run.tape.records if r isa EarthSciIntegrator.LeafRecord)
        dt0 === nothing || @test record.rejected > 1 && record.steps[1][2] < dt0
        # `run.nf` also counts the one evaluation of the ForwardEuler leaf.
        @test evaluations == run.nf - 1 + 2
    end

    # A fault in an evaluation that only a decision makes stops the run with
    # its message. Each document reads element 3 of an array of two.
    @testset "a fault while the sides are decided, $case" for case in ("rodas4", "tsit5")
        function array!(model, component, value)
            model["index_sets"] = Dict("k" => Dict("kind" => "interval", "size" => 2))
            model["models"][component]["variables"]["T"] =
                Dict("type" => "parameter", "shape" => ["k"], "default" => [value, value])
            return model["models"][component]["equations"]
        end
        fault = r"index 3 out of range 1\.\.2"
        # On the lower side at the start; the load evaluates the model's own x = 0.
        @test_throws fault switching_start(case) do model
            eqs = array!(model, "S", 1.0)
            model["models"]["M"]["variables"]["x"]["default"] = 0.0
            eqs[1]["rhs"]["args"][3] = node("index", "T", node("+", "M.x", 2))
            eqs[1]["rhs"] = node("-", eqs[1]["rhs"], "c")
        end
        # In the held value.
        @test_throws fault switching_start(case) do model
            eqs = array!(model, "Rad", 0.5)
            model["models"]["M"]["variables"]["x"]["default"] = 0.0
            eqs[1]["rhs"] = node("index", "T", node("+", "M.x", 2))
        end
        # On the upper side, when x reaches 1.25 at t = 0.5.
        @test_throws fault switching_start(case) do model
            eqs = array!(model, "S", 1.0)
            eqs[1]["rhs"]["args"][1]["args"][2] = 1.25
            eqs[1]["rhs"]["args"][2] = node("index", "T", node("+", "Rad.y", 2))
            eqs[1]["rhs"] = node("-", eqs[1]["rhs"], "c")
        end
    end

    # D187: the fixture `held_lifted_observed`, whose leaf `transfer` holds
    # Mtc.kg, an observed declared without a shape that its couplings lift
    # over x by y. Its held state is that array, not one scalar. Given the
    # held K = c0 (1 + a), the step is linear, so the linearized step is
    # backward Euler of each cell's relaxation, then Mtc's ForwardEuler step.
    @testset "held observed declared without a shape (D187)" begin
        out = joinpath(PFIX, "held_lifted_observed", "split.golden")
        run, pp = EarthSciIntegrator.build_plan_run(out)
        p = pp.plan
        @test p["operators"]["transfer"]["held"] == ["Mtc.kg"]
        forward!(run)
        @test run.retcode == "Success"
        u = run.outputs[end][2]
        c0, h = 0.5, 1.0
        a = [1.0 0.5; 2.0 1.5; 0.25 3.0]
        g = [3.0, 1.0, 2.0]
        age = 1.0
        n = round(Int, (p["time"]["end"] - p["time"]["start"]) / h)
        for _ in 1:n
            for i in 1:3
                w = [h * c0 * (1 + a[i, j]) / (1 + h * c0 * (1 + a[i, j])) for j in 1:2]
                gi = (g[i] + w[1] * a[i, 1] + w[2] * a[i, 2]) / (1 + w[1] + w[2])
                for j in 1:2
                    a[i, j] = (1 - w[j]) * a[i, j] + w[j] * gi
                end
                g[i] = gi
            end
            age += h * (-c0 * age)
        end
        # Host.a (column-major), Host.g, Mtc.age.
        @test close(u, [vec(a); g; age])
        @test length(u) == 10
    end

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
            forward!(run; history = true)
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
