# M4: forward sensitivities (spec/adjoint.md §2.3, spec/operator-interface.md
# §9) on the frozen tape. The functional's derivative along each tangent is
# the gradient's dot product with its direction (§7.1), and the tangents do not
# depend on how many one replay carries.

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
        refuses("dt_tangents"; wrt = ["params:numeric"], dt_tangents = true)
        refuses("chunk"; wrt = ["params:numeric"], chunk = 0)
        refuses("same name"; directions = ["a" => (; u0 = run.u0), "a" => (; u0 = run.u0)])
        refuses("not the state's"; directions = ["a" => (; u0 = [1.0])])
        refuses("no scalar parameter"; directions = ["a" => (; params = Dict("nope" => 1.0))])
        refuses("unknown entry"; directions = ["a" => (; nope = 1.0)])
    end
end
