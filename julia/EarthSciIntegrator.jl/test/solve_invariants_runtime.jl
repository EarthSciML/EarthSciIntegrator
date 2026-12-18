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
    function both(cfg)
        return map((true, false)) do on
            dir = mktempdir()
            write(joinpath(dir, "model.esm"), JSON.json(model))
            c = deepcopy(cfg)
            c["passes"] = Dict("solve_invariants" => on)
            write(joinpath(dir, "case.run.json"), JSON.json(c))
            out = joinpath(dir, "plan")
            MP.write_plan(MP.plan(joinpath(dir, "case.run.json")), out)
            run, pp = MP.build_plan_run(out)
            MP.forward!(run; history = true)
            invs = [inv for inv in values(something(pp.invariants, Dict()))]
            (get(JSON.parsefile(joinpath(out, "plan.json"))["operators"]["eq"], "invariant", nothing), run, sum((i.evaluations for i in invs); init = 0))
        end
    end
    recovers(run) = [r.recover for r in run.tape.records if r isa MP.SolveRecord]
    (k1, r1, n1), (k0, r0, n0) = both(config(Dict("newton" => Dict(), "converged" => Dict("residual" => 1.0e-13), "maxiter" => 50)))
    @test k1 == ["Box.q", "Box.s"] && k0 === nothing
    @test r1.outputs == r0.outputs
    @test length(recovers(r1)) == 4 && n1 == 4 && n0 == 0
    (k1, r1, _), (k0, r0, _) = both(
        config(Dict(
            "ptc" => Dict("dt0" => 1.0e-6), "converged" => Dict("residual" => 1.0e-13), "maxiter" => 2,
            "recover" => Any[
                Dict("scale_param" => "Box.cap", "by" => 1.5, "max" => 1),
                Dict("method" => Dict("newton" => Dict(), "linesearch" => "backtracking", "maxiter" => 50)),
            ]
        ))
    )
    @test k1 == ["Box.q"]
    @test any(r -> "method" in r, recovers(r1))
    @test recovers(r1) == recovers(r0)
    @test r1.outputs == r0.outputs
end
