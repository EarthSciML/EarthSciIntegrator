# A model with no operator (D226): its schedule is the empty `sequence`
# (spec/run-config.md §4.1, §4.7), and its plan's state document gives the
# layout, initial state and parameters (spec/plan.md §6.11). The run records
# its outputs, every state keeps its initial value, a model with no state has
# the empty state vector, and the gradient is that of the functional of the
# constant state.

using EarthSciIntegrator
using Test
using JSON
@isdefined(REPO) || include("paths.jl")

@testset "A model with no operator" begin
    ESI = EarthSciIntegrator
    @testset "constant states keep their initial values ($case)" for case in ("auto", "empty")
        mktempdir() do dir
            rcpath = joinpath(PFIX, "no_operators", "$case.run.json")
            ESI.write_plan(ESI.plan(rcpath), dir)
            pp = ESI.plan_problem(dir)
            @test isempty(pp.plan["operators"])
            @test pp.plan["schedule"] == Dict("id" => "root", "sequence" => Any[])
            @test haskey(pp.plan["derived"], "derived/state.esm")
            xd = only(ESI.layout_dofs(pp, ["M.x"]))
            yd = only(ESI.layout_dofs(pp, ["M.y"]))
            # `x` from its default, `y` from its `ic` equation, 2 k.
            @test pp.prob.u0[[xd, yd]] == [2.0, 3.0]
            run, _ = ESI.build_plan_run(dir; saveat = [0.25, 0.5, 0.75])
            ESI.forward!(run; history = true)
            @test run.retcode == "Success"
            @test first.(run.outputs) == [0.0, 0.25, 0.5, 0.75]
            @test all(o[2] == pp.prob.u0 for o in run.outputs)
            _, outputs, _ = ESI.replay(run)
            @test outputs == run.outputs[2:end]
            if case == "empty"
                # J = M.x at t_f: dJ/du0 picks out x, and no parameter moves it.
                cfg = Dict{String, Any}(
                    "esm_integrator" => pp.plan["esm_integrator"], "schedule" => pp.plan["schedule"],
                    "step" => pp.plan["step"], "adjoint" => JSON.parsefile(rcpath)["adjoint"]
                )
                adj = ESI.forward!(ESI.build_run(cfg; tspan = pp.prob.tspan, prob = pp.prob))
                J, ū0, p̄ = ESI.gradient(adj)
                @test J == 2.0
                @test ū0[xd] == 1.0 && ū0[yd] == 0.0
                @test all(iszero, p̄)
            end
        end
    end

    @testset "select a named axis of a constant array state" begin
        mktempdir() do dir
            fx = joinpath(PFIX, "no_operators")
            model = JSON.parsefile(joinpath(fx, "model.esm"))
            model["index_sets"] = Dict("lev" => Dict("kind" => "interval", "size" => 3))
            model["models"]["M"]["variables"]["x"]["shape"] = ["lev"]
            write(joinpath(dir, "model.esm"), JSON.json(model))
            cfg = JSON.parsefile(joinpath(fx, "empty.run.json"))
            cfg["adjoint"]["functional"]["where"] = Dict("lev" => 2)
            cfg["adjoint"]["wrt"] = ["u0"]
            rc = joinpath(dir, "empty.run.json")
            write(rc, JSON.json(cfg))
            pdir = joinpath(dir, "plan")
            ESI.write_plan(ESI.plan(rc), pdir)
            run, pp = ESI.build_plan_run(pdir; adjoint = cfg["adjoint"])
            ESI.forward!(run)
            J, ū0, _ = ESI.gradient(run)
            @test J == 2.0
            @test findall(!iszero, ū0) == [ESI.layout_dofs(pp, ["M.x"])[2]]
        end
    end

    @testset "a model with no state runs over the empty state" begin
        mktempdir() do dir
            ESI.write_plan(ESI.plan(joinpath(PFIX, "no_states", "auto.run.json")), dir)
            pp = ESI.plan_problem(dir)
            @test isempty(pp.layout.names)
            run, _ = ESI.build_plan_run(dir; saveat = [0.5])
            ESI.forward!(run)
            @test run.retcode == "Success"
            @test first.(run.outputs) == [0.0, 0.5]
            @test all(isempty(o[2]) for o in run.outputs)
            # Its observeds are read through the observed document over the
            # plan's empty layout (spec/operator-interface.md §8.5).
            O = ESI.ObservedDocument(JSON.parsefile(joinpath(PFIX, "no_states", "model.esm")), pp.layout, (0.0, 1.0))
            @test ESI.observed_values(O, Float64[], copy(O.built.pvec), 0.5) == Dict("S.b" => [4.5])
        end
    end
end
