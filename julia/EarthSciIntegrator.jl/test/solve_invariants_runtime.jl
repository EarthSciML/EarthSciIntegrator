# The solve-invariant observeds (spec/plan.md §6.13, spec/operator-interface.md
# §8.8, D251): a plan whose solve reads observeds that read none of its
# unknowns gives the bits of the same plan without the pass, also when a
# recovery that scales a parameter fires, and evaluates the invariant document
# once per invocation. The Rust counterpart is
# rust/earthsci-integrator/tests/solve_invariants_runtime.rs.

using EarthSciIntegrator
import JSON
using Test
@isdefined(REPO) || include("paths.jl")

@testset "solve-invariant observeds (D251)" begin
    MP = EarthSciIntegrator
    faq(expr) = Dict("op" => "faq", "output_idx" => ["i"], "args" => Any[], "ranges" => Dict("i" => Dict("from" => "k")), "expr" => expr)
    ix(x) = Dict("op" => "index", "args" => Any[x, "i"])
    op(o, args...) = Dict("op" => o, "args" => Any[args...])
    model = Dict(
        "esm" => "2.1.0", "metadata" => Dict("name" => "solve_invariants"),
        "index_sets" => Dict("k" => Dict("kind" => "interval", "size" => 4)),
        "models" => Dict(
            "Box" => Dict(
                "variables" => Dict(
                    "x" => Dict("type" => "unknown", "shape" => ["k"], "default" => 0.5),
                    "z" => Dict("type" => "unknown", "shape" => ["k"], "default" => 0.5),
                    "c" => Dict("type" => "parameter", "default" => 1.25),
                    "cap" => Dict("type" => "parameter", "default" => 1.0),
                    "b" => Dict("type" => "parameter", "shape" => ["k"], "default" => [1.0, 2.0, 3.0, 4.0]),
                    "q" => Dict("type" => "unknown", "shape" => ["k"]),
                    "s" => Dict("type" => "unknown", "shape" => ["k"])
                ),
                "equations" => Any[
                    Dict("lhs" => faq(Dict("op" => "D", "args" => Any[ix("x")], "wrt" => "t")), "rhs" => faq(op("*", -0.5, ix("x")))),
                    Dict("lhs" => "q", "rhs" => faq(op("*", op("exp", ix("x")), "c"))),
                    Dict("lhs" => "s", "rhs" => faq(op("*", "cap", op("+", 1.0, ix("x"))))),
                    Dict(
                        "lhs" => faq(op("-", op("+", op("*", ix("q"), ix("z")), op("^", ix("z"), 3)), op("*", ix("s"), ix("b")))),
                        "rhs" => 0.0
                    ),
                ]
            )
        ),
        "solver" => Dict("time_span" => Dict("start" => 0, "end" => 1))
    )
    config(method) = Dict(
        "esm_integrator" => "0.1.0", "model" => "model.esm",
        "operators" => Dict("eq" => Dict("select" => Dict("variables" => ["Box.z"]))),
        "step" => Dict("dt" => 0.25),
        "schedule" => Dict(
            "sequence" => Any[
                Dict("leaf" => "default_pointwise", "alg" => "ForwardEuler", "dt" => "step"),
                Dict("solve" => "eq", "unknowns" => ["Box.z"], "method" => method),
            ]
        )
    )
    function both(cfg, doc = model; switches = (true, false), operator = "eq")
        return map(switches) do on
            dir = mktempdir()
            write(joinpath(dir, "model.esm"), JSON.json(doc))
            c = deepcopy(cfg)
            on === nothing || (c["passes"] = Dict("solve_invariants" => on))
            write(joinpath(dir, "case.run.json"), JSON.json(c))
            out = joinpath(dir, "plan")
            MP.write_plan(MP.plan(joinpath(dir, "case.run.json")), out)
            run, pp = MP.build_plan_run(out; model = joinpath(dir, "model.esm"))
            MP.forward!(run; history = true)
            invs = [inv for inv in values(something(pp.invariants, Dict()))]
            (get(JSON.parsefile(joinpath(out, "plan.json"))["operators"][operator], "invariant", nothing), run, sum((i.evaluations for i in invs); init = 0))
        end
    end
    solves(run) = [r for r in run.tape.records if r isa MP.SolveRecord]
    recovers(run) = [r.recover for r in solves(run)]
    roots(run) = [r.z for r in solves(run)]
    (k1, r1, n1), (k0, r0, n0) = both(config(Dict("newton" => Dict(), "converged" => Dict("residual" => 1.0e-13), "maxiter" => 50)))
    @test k1 == ["Box.q", "Box.s"] && k0 === nothing
    @test r1.outputs == r0.outputs
    @test length(recovers(r1)) == 4 && n1 == 4 && n0 == 0
    (k1, r1, _), (k0, r0, _) = both(
        config(
            Dict(
                "ptc" => Dict("dt0" => 1.0e-6), "converged" => Dict("residual" => 1.0e-13), "maxiter" => 2,
                "recover" => Any[
                    Dict("scale_param" => "Box.cap", "by" => 1.5, "max" => 1),
                    Dict("method" => Dict("newton" => Dict(), "linesearch" => "backtracking", "maxiter" => 50)),
                ]
            )
        )
    )
    @test k1 == ["Box.q"]
    @test any(r -> "method" in r, recovers(r1))
    @test recovers(r1) == recovers(r0)
    @test r1.outputs == r0.outputs

    @testset "invariant reads served array overrides" begin
        served = deepcopy(model)
        equations = served["models"]["Box"]["equations"]
        equations[2]["rhs"] = faq(op("+", ix("x"), ix("b")))
        equations[4] = Dict("lhs" => faq(op("-", ix("z"), ix("q"))), "rhs" => 0.0)
        mktempdir() do dir
            write(joinpath(dir, "model.esm"), JSON.json(served))
            cfg = config(Dict("newton" => Dict()))
            cfg["passes"] = Dict("solve_invariants" => true)
            rc = joinpath(dir, "case.run.json")
            write(rc, JSON.json(cfg))
            out = joinpath(dir, "plan")
            MP.write_plan(MP.plan(rc), out)
            server = MP.PlanServer(out)
            @test haskey(server.pp.arrays, "Box.b")
            @test only(values(server.pp.invariants)).names == ["Box.q"]
            x = MP.layout_dofs(server.pp, ["Box.x"])
            z = MP.layout_dofs(server.pp, ["Box.z"])
            for b in ([1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0])
                run = MP.serve_run!(server, Dict("Box.b" => b))
                @test run.u[z] ≈ run.u[x] + b
            end
            @test only(values(server.pp.invariants)).evaluations == 8
        end
    end

    @testset "opt-in default" begin
        k, _, n = only(both(config(Dict("newton" => Dict())); switches = (nothing,)))
        @test k === nothing && n == 0
    end

    @testset "grouped solve reads another cell's observed" begin
        grouped = deepcopy(model)
        grouped["models"]["Box"]["equations"][4] =
            Dict("lhs" => faq(op("-", ix("z"), op("index", "q", 1))), "rhs" => 0.0)
        cfg = config(Dict("newton" => Dict()))
        seq = cfg["schedule"]["sequence"]
        seq[2] = Dict("subcycle" => seq[2], "group" => ["k"], "limits" => [Dict("max" => 0.25)])
        (k, run, n), (_, baseline, _) = both(cfg, grouped)
        @test k === nothing && n == 0
        @test !isempty(roots(run)) && roots(run) == roots(baseline)
    end

    @testset "frozen replay of an invariant bound" begin
        fixture = joinpath(REPO, "tests", "conformance", "plans", "fixtures", "box_state_bound")
        bounded = JSON.parsefile(joinpath(fixture, "model.esm"))
        decay = only(e for e in bounded["models"]["Box"]["equations"] if e["lhs"] isa AbstractDict && get(e["lhs"], "op", nothing) == "D")
        decay["rhs"] = op("*", -0.5, "x")
        cfg = JSON.parsefile(joinpath(fixture, "state_bound.run.json"))
        (k, run, _), (_, baseline, _) = both(cfg, bounded; operator = "box")
        @test k == ["Box.zcap"]
        u = copy(run.u0)
        x = only(findall(==(1.0), u)) # Only x starts at one.
        u[x] = 2.0
        MP.with_tight_newton() do
            reference = first(MP.replay(baseline, u))
            @test 0.5 in reference
            @test first(MP.replay(run, u)) == reference
        end
    end

    @testset "invariant reads the current data epoch" begin
        toys = joinpath(REPO, "tests", "conformance", "toys")
        source = JSON.parsefile(joinpath(toys, "data_decay.esm"))
        fed = deepcopy(model)
        fed["domain"] = source["domain"]
        fed["data_sources"] = Dict("Rate" => source["data_sources"]["Rate"])
        rate = fed["data_sources"]["Rate"]["source"]
        rate["url_template"] = joinpath(toys, rate["url_template"])
        fed["index_sets"]["k"]["size"] = 3
        fed["solver"]["time_span"] = Dict("start" => 79200, "end" => 86400)
        box = fed["models"]["Box"]
        box["variables"] = Dict{String, Any}(box["variables"])
        for n in ("b", "c", "s", "cap")
            delete!(box["variables"], n)
        end
        field = source["models"]["Decay"]["variables"]["F_k"]
        field["shape"] = ["k"]
        box["variables"]["temperature"] = field
        box["equations"][1]["rhs"] = faq(op("*", -0.00005, ix("x")))
        box["equations"][2]["rhs"] = faq(op("+", ix("x"), op("*", 1000, ix("temperature"))))
        deleteat!(box["equations"], 3)
        box["equations"][3] = Dict("lhs" => faq(op("-", ix("z"), ix("q"))), "rhs" => 0.0)
        cfg = config(Dict("newton" => Dict()))
        cfg["step"] = Dict("dt" => 3600, "hit" => ["forcing_refresh"])
        (k, run, n), (_, baseline, _) = both(cfg, fed)
        @test k == ["Box.q"] && n == 2
        @test roots(run) == roots(baseline)
        @test length(unique(roots(run))) == 2
    end
end
