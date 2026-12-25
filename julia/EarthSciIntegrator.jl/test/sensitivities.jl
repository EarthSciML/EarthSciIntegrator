# M4: forward sensitivities (spec/adjoint.md §2.3, spec/operator-interface.md
# §9). On the frozen tape the functional's derivative along each tangent is
# the gradient's dot product with its direction (§7.1), and the tangents do not
# depend on how many one replay carries. With step sizes that move they are
# the derivatives of what the run with its controller gives, which central
# differences check (§2.3).

using EarthSciIntegrator: plan, write_plan, build_plan_run, build_run, forward!, gradient, sensitivities

@isdefined(REPO) || include("paths.jl")
@isdefined(PFIX) || (const PFIX = joinpath(REPO, "tests", "conformance", "plans", "fixtures"))

"""Whether `a` is the sum of `terms` to `rtol` of the terms' magnitudes."""
near(a, terms; rtol = 1.0e-11) = abs(a - sum(terms)) <= rtol * sum(abs, terms)

"""`S` has the tangents of `R`, bit for bit."""
same_tangents(S, R) = S.names == R.names && S.times == R.times && S.states == R.states && S.functional == R.functional

@testset "M4: forward sensitivities" begin
    function toy_run(alg; adjoint = true)
        cfg = Dict{String, Any}(
            "esm_integrator" => string(EarthSciIntegrator.SPEC_VERSION), "model" => "toy:photostationary_cells",
            "schedule" => Dict("leaf" => "photochemistry", "alg" => alg, "dt" => 10.0), "step" => Dict("dt" => 60.0)
        )
        adjoint && (cfg["adjoint"] = Dict("functional" => Dict("mean" => "O3", "over" => "final"), "wrt" => ["u0", "params:numeric"]))
        run = build_run(cfg; prob = EarthSciIntegrator.photostationary_cells(4), tspan = (0.0, 120.0), saveat = [60.0, 120.0])
        return forward!(run; history = true)
    end

    @testset "toy problem, $alg" for alg in ("Tsit5", "Rosenbrock23")
        run = toy_run(alg)
        _, ū0, p̄ = gradient(run)
        names = run.prob.pnames
        n = length(run.u0)
        rng = Random.MersenneTwister(3)
        δu = [abs(v) * randn(rng) for v in run.u0]
        directions = ["state" => (; u0 = δu), "both" => Dict("u0" => δu, "params" => Dict(names[1] => 0.5))]
        S = sensitivities(run; wrt = ["params:numeric"], directions)
        P = length(run.wrt_p)
        @test S.names == [names[run.wrt_p]; "state"; "both"]
        @test S.times == [0.0, 60.0, 120.0]
        @test all(x -> size(x) == (n, P + 2), S.states)
        # The initial state moves as the direction says.
        @test iszero(S.states[1][:, 1:P]) && S.states[1][:, P + 1] == δu == S.states[1][:, P + 2]
        @test all(near(S.functional[q], [p̄[i]]) for (q, i) in enumerate(run.wrt_p))
        @test near(S.functional[P + 1], ū0 .* δu)
        @test near(S.functional[P + 2], [ū0 .* δu; 0.5 * p̄[1]])
        # The functional is the mean of O3 at the end.
        dofs = run.functional.dofs
        @test S.functional ≈ vec(sum(S.states[end][dofs, :]; dims = 1)) ./ length(dofs) rtol = 1.0e-13
        for chunk in (1, 2, 100)
            @test same_tangents(sensitivities(run; wrt = ["params:numeric"], directions, chunk), S)
        end
    end

    @testset "a run without a functional" begin
        run = toy_run("Tsit5"; adjoint = false)
        S = sensitivities(run; wrt = ["params:numeric"])
        @test S.functional === nothing
        @test S.states == sensitivities(toy_run("Tsit5"); wrt = ["params:numeric"]).states
    end

    """
    The largest difference of `S.states[end]`'s column `q`, times `scale`,
    from the fourth-order central difference of the end state of `rerun(s)`,
    `s` the signed step along the tangent, relative to the column's largest
    entry; the best of `steps`. Rounding in the error estimates, which cancel,
    rules out smaller steps. A larger one can cross a bound or dead band of
    the controller, where the step size has a kink or a jump.
    """
    function difference(S, q, rerun; scale = 1.0, steps = (1.0e-5, 1.0e-4, 1.0e-3))
        x = scale .* S.states[end][:, q]
        return minimum(steps) do s
            fd = (8 .* (rerun(s) .- rerun(-s)) .- (rerun(2s) .- rerun(-2s))) ./ 12s
            maximum(abs, fd .- x) / maximum(abs, x)
        end
    end

    @testset "moving steps, $alg, $controller" for (alg, controller) in (
            ("BS3", "PI"), ("BS3", "I"), ("BS3", "PID"), ("SSPRK43", "PI"), ("Rosenbrock23", "PI"), ("Rosenbrock23", "I"),
            ("Rosenbrock23", "PID"), ("Rodas3", "PI"), ("KPP_Rodas3", "KPP"),
        )
        # `dt0` too large: the first attempts are rejected, and the sizes after
        # them depend on their error estimates. Without it the first step is
        # estimated, and moves too.
        for dt0 in (nothing, 50.0)
            control = Dict{String, Any}("reltol" => 1.0e-5, "abstol" => 1.0e-8, "controller" => controller)
            dt0 === nothing || (control["dt0"] = dt0)
            cfg = Dict{String, Any}(
                "esm_integrator" => string(EarthSciIntegrator.SPEC_VERSION), "model" => "toy:photostationary_cells",
                "schedule" => Dict("leaf" => "photochemistry", "alg" => alg, "control" => control), "step" => Dict("dt" => 60.0),
                "adjoint" => Dict("functional" => Dict("mean" => "O3", "over" => "final"), "wrt" => ["u0", "params:numeric"])
            )
            function toy(q = 0, s = 0.0)
                r = build_run(cfg; prob = EarthSciIntegrator.photostationary_cells(4), tspan = (0.0, 120.0), saveat = [90.0, 120.0])
                q == 0 || (r.p[q] *= 1 + s)
                return forward!(r; history = true)
            end
            run = toy()
            dt0 === nothing || @test run.rejected > 0
            wrt = ["params:numeric"]
            S = sensitivities(run; wrt, dt_tangents = true)
            frozen = sensitivities(run; wrt)
            @test S.names == frozen.names && S.times == frozen.times == [0.0, 90.0, 120.0]
            for q in eachindex(S.names)
                @test difference(S, q, s -> toy(q, s).u; scale = run.p[q]) <= 1.0e-7
            end
            @test S.states[end] != frozen.states[end]
            dofs = run.functional.dofs
            @test S.functional ≈ vec(sum(S.states[end][dofs, :]; dims = 1)) ./ length(dofs) rtol = 1.0e-13
            @test same_tangents(sensitivities(run; wrt, dt_tangents = true, chunk = 1), S)
        end
    end

    @testset "moving steps with fixed sizes are the frozen ones" begin
        for alg in ("Tsit5", "TRBDF2")
            run = toy_run(alg)
            @test same_tangents(sensitivities(run; wrt = ["params:numeric"], dt_tangents = true), sensitivities(run; wrt = ["params:numeric"]))
        end
    end

    # A planned run with reseact's methods: an explicit transport leaf, then a
    # Rosenbrock chemistry leaf, each with its own state and controller.
    @testset "moving steps of a planned run" begin
        fxd = joinpath(PFIX, "reseact_mini")
        rc = JSON.parsefile(joinpath(fxd, "adjoint_forcing_rosenbrock.run.json"))
        rc["model"] = normpath(joinpath(fxd, rc["model"]))
        dir = mktempdir()
        cfg = joinpath(dir, "run.json")
        write(cfg, JSON.json(rc))
        write_plan(plan(cfg; tspan = (82500.0, 83400.0)), joinpath(dir, "plan"))
        run, _ = build_plan_run(joinpath(dir, "plan"); adjoint = rc["adjoint"])
        forward!(run; history = true)
        counts = (run.accepted, run.rejected)
        u0 = copy(run.u0)
        directions = ["state" => (; u0 = abs.(u0) .* randn(Random.MersenneTwister(7), length(u0)))]
        S = sensitivities(run; directions, dt_tangents = true)
        same_steps = true
        function rerun(s)
            run.u0 .= u0 .+ s .* S.states[1][:, 1]
            forward!(run; history = true)
            same_steps &= (run.accepted, run.rejected) == counts
            return copy(run.u)
        end
        @test difference(S, 1, rerun; steps = (1.0e-7, 1.0e-6)) <= 1.0e-5
        @test same_steps
    end

    # x' = -a x (1 + x) before t = `at` and 10 times that after: a leaf with a
    # switching surface keeps each step's mode, and a step that crosses the
    # surface is refused, since the crossing's time would move too.
    @testset "moving steps of a leaf with switching surfaces, $alg" for alg in ("BS3", "Rodas4")
        function switched(at)
            model = JSON.parsefile(joinpath(CONF, "toys", "switch_cross.esm"))
            m = model["models"]["M"]
            m["variables"]["x"]["default"] = 1.0
            m["variables"]["a"]["default"] = 0.01
            rate(c) = Dict("op" => "*", "args" => Any[c, "a", "x", Dict("op" => "+", "args" => Any[1, "x"])])
            m["equations"][1]["rhs"] = Dict("op" => "ifelse", "args" => Any[Dict("op" => "<", "args" => Any["t", at]), rate(-1), rate(-10)])
            rc = JSON.parsefile(joinpath(CONF, "switching", "cross.TRBDF2.run.json"))
            rc["schedule"]["alg"] = alg
            # At the case's tight tolerance the moving steps change the
            # derivative by less than differences can show.
            merge!(rc["schedule"]["control"], Dict("reltol" => 1.0e-5, "abstol" => 1.0e-7))
            alg == "Rodas4" && (rc["schedule"]["linsolve"] = "dense_lu")
            dir = mktempdir()
            write(joinpath(dir, "model.esm"), JSON.json(model))
            rc["model"] = joinpath(dir, "model.esm")
            write(joinpath(dir, "run.json"), JSON.json(rc))
            write_plan(plan(joinpath(dir, "run.json")), joinpath(dir, "plan"))
            run, _ = build_plan_run(joinpath(dir, "plan"))
            return forward!(run; history = true)
        end
        run = switched(1000)
        @test any(n -> n isa EarthSciIntegrator.LeafNode && EarthSciIntegrator.leaf_switching(n, run.p) !== nothing, EarthSciIntegrator.allnodes(run.root))
        S = sensitivities(run; wrt = ["params:M.a"], dt_tangents = true)
        @test S.states[end] != sensitivities(run; wrt = ["params:M.a"]).states[end]
        i = findfirst(==("M.a"), run.prob.pnames)
        a = run.p[i]
        rerun(s) = (run.p[i] = a * (1 + s); copy(forward!(run; history = true).u))
        @test difference(S, 1, rerun; scale = a) <= 1.0e-7
        crossing = switched(75)
        @test_throws "crosses a switching surface" sensitivities(crossing; wrt = ["params:M.a"], dt_tangents = true)
        @test all(isfinite, sensitivities(crossing; wrt = ["params:M.a"]).states[end])
    end

    # Every kind of input of a planned run, which starts from its `ic`
    # equation: a parameter, a field and data, the last two read by it too.
    @testset "planned run with fields, data and an initial condition" begin
        fxd = joinpath(PFIX, "initial_condition")
        rc = JSON.parsefile(joinpath(fxd, "auto.run.json"))
        rc["model"] = normpath(joinpath(fxd, rc["model"]))
        dir = mktempdir()
        cfg = joinpath(dir, "auto.run.json")
        write(cfg, JSON.json(rc))
        write_plan(plan(cfg; tspan = [81000, 91800]), joinpath(dir, "plan"))
        run, _ = build_plan_run(joinpath(dir, "plan"); adjoint = rc["adjoint"])
        forward!(run)
        @test run.retcode == "Success"
        @test EarthSciIntegrator.starts_from_ic(run)
        _, ū0, p̄, F̄ = gradient(run)
        pn = run.prob.pnames
        scalars = [i for i in run.wrt_p if !occursin('[', pn[i])]
        g = [findfirst(==("Decay.g[$i]"), pn) for i in 1:3]
        rng = Random.MersenneTwister(5)
        δu, δg = randn(rng, 3), randn(rng, 3)
        δF = Dict(t => randn(rng, length(v)) for (t, v) in F̄["Decay.F_k"])
        first_record = minimum(keys(δF))
        # The gradient's own form names a constant source's record NaN.
        constant = [(n, r) for (n, r) in F̄ if isnan(first(first(r)))]
        directions = Any[
            "state" => (; u0 = δu),
            "field" => (; fields = Dict("Decay.g" => δg)),
            "data" => (; forcing = Dict("Decay.F_k" => δF)),
            "first record" => (; forcing = Dict("Decay.F_k" => Dict(first_record => δF[first_record]))),
            "all" => (; u0 = δu, fields = Dict("Decay.g" => δg), forcing = Dict("Decay.F_k" => δF)),
        ]
        append!(directions, ["constant $n" => (; forcing = Dict(n => [(NaN, ones(length(r[1][2])))])) for (n, r) in constant])
        wrt = isempty(scalars) ? String[] : ["params:$(pn[i])" for i in scalars]
        S = sensitivities(run; wrt, directions)
        at = Dict(n => q for (q, n) in enumerate(S.names))
        J(n) = S.functional[at[n]]
        for i in scalars
            @test near(J(pn[i]), [p̄[i]])
        end
        state, field = ū0 .* δu, p̄[g] .* δg
        data = Dict(t => v .* δF[t] for (t, v) in F̄["Decay.F_k"])
        @test near(J("state"), state)
        @test near(J("field"), field)
        @test near(J("data"), reduce(vcat, values(data)))
        @test near(J("first record"), data[first_record])
        @test near(J("all"), [state; field; reduce(vcat, values(data))])
        for (n, r) in constant
            @test near(J("constant $n"), r[1][2])
        end
        # The field moves the initial state one for one (its `ic` adds it).
        @test S.states[1][:, at["field"]] ≈ δg rtol = 1.0e-14
        for chunk in (1, 3)
            @test same_tangents(sensitivities(run; wrt, directions, chunk), S)
        end

        refuses(msg; kw...) = @test_throws msg sensitivities(run; kw...)
        refuses("the run reads no record"; directions = ["x" => (; forcing = Dict("Decay.F_k" => Dict(1.0 => ones(3))))])
        refuses("values, not"; directions = ["x" => (; forcing = Dict("Decay.F_k" => Dict(first_record => ones(7))))])
        refuses("no data-fed parameter"; directions = ["x" => (; forcing = Dict("Decay.nope" => Dict(1.0 => ones(3))))])
        refuses("no gridded field"; directions = ["x" => (; fields = Dict("Decay.nope" => ones(3)))])
        refuses("values, not 3"; directions = ["x" => (; fields = Dict("Decay.g" => ones(2)))])
        refuses("field elements"; wrt = ["fields:Decay.g"])
        refuses("forcing data"; wrt = ["forcing:*"])
    end

    @testset "refusals" begin
        run = toy_run("Tsit5")
        refuses(msg; kw...) = @test_throws msg sensitivities(run; kw...)
        refuses("names an input")
        refuses("initial state, $(length(run.u0)) values"; wrt = ["u0"])
        refuses("matches nothing"; wrt = ["params:nope"])
        # Step sizes that `dt_tangents = true` does not follow.
        cfg = Dict{String, Any}(
            "esm_integrator" => string(EarthSciIntegrator.SPEC_VERSION), "model" => "toy:photostationary_cells",
            "schedule" => Dict("leaf" => "photochemistry", "alg" => "TRBDF2", "control" => Dict("reltol" => 1.0e-4, "abstol" => 1.0e-8)),
            "step" => Dict("dt" => 60.0)
        )
        implicit = forward!(build_run(cfg; prob = EarthSciIntegrator.photostationary_cells(4), tspan = (0.0, 60.0)); history = true)
        @test_throws "only explicit and Rosenbrock" sensitivities(implicit; wrt = ["params:numeric"], dt_tangents = true)
        @test sensitivities(implicit; wrt = ["params:numeric"]).names == implicit.prob.pnames
        refuses("chunk"; wrt = ["params:numeric"], chunk = 0)
        refuses("same name"; directions = ["a" => (; u0 = run.u0), "a" => (; u0 = run.u0)])
        refuses("not the state's"; directions = ["a" => (; u0 = [1.0])])
        refuses("no scalar parameter"; directions = ["a" => (; params = Dict("nope" => 1.0))])
        refuses("unknown entry"; directions = ["a" => (; nope = 1.0)])
    end
end
