using EarthSciIntegrator
using JSON
using Test

# D218: a plan loaded once and run once per request, each with its own
# defaults, as the Rust runtime's `run_plan --serve`.
@testset "Runs of a loaded plan with other defaults" begin
    ESI = EarthSciIntegrator
    model(a) = Dict(
        "esm" => "2.6.0", "metadata" => Dict("name" => "served"),
        "index_sets" => Dict("cell" => Dict("kind" => "interval", "size" => 2)),
        "models" => Dict(
            "M" => Dict(
                "variables" => Dict(
                    "x" => Dict("type" => "unknown", "shape" => ["cell"]),
                    "y" => Dict("type" => "unknown", "default" => 1.0),
                    "a" => Dict("type" => "parameter", "shape" => ["cell"], "default" => a),
                    "tab" => Dict("type" => "parameter", "shape" => ["cell"], "default" => [10.0, 20.0]),
                    "k" => Dict("type" => "parameter", "default" => 2.0),
                ),
                "equations" => [
                    Dict("lhs" => Dict("op" => "D", "args" => ["M.x"], "wrt" => "t"), "rhs" => "M.a"),
                    Dict("lhs" => Dict("op" => "ic", "args" => ["M.x"]), "rhs" => "M.a"),
                    # An array parameter read at a scalar parameter's value.
                    Dict(
                        "lhs" => Dict("op" => "D", "args" => ["M.y"], "wrt" => "t"),
                        "rhs" => Dict("op" => "index", "args" => ["M.tab", "M.k"]),
                    ),
                ],
            ),
        ),
        "solver" => Dict("time_span" => Dict("start" => 0, "end" => 1)),
    )
    config = Dict(
        "esm_integrator" => string(ESI.SPEC_VERSION), "model" => "model.esm",
        "operators" => Dict("main" => Dict("select" => Dict("components" => "M"))),
        "step" => Dict("dt" => 1), "schedule" => Dict("leaf" => "main", "alg" => "ForwardEuler", "dt" => "step"),
    )
    planned(dir, a) = begin
        mkpath(dir)
        write(joinpath(dir, "model.esm"), JSON.json(model(a)))
        write(joinpath(dir, "run.json"), JSON.json(config))
        ESI.write_plan(ESI.plan(joinpath(dir, "run.json")), joinpath(dir, "plan"))
        joinpath(dir, "plan")
    end
    mktempdir() do dir
        plan = planned(joinpath(dir, "base"), [1.0, 2.0])
        first, second, third = (joinpath(dir, "$k.json") for k in ("first", "second", "third"))
        input = IOBuffer(
            join(
                [
                    JSON.json(Dict("values" => Dict("M.a" => [3, 5]), "json" => first)),
                    # The array parameter holds; the scalar one is the plan's again.
                    JSON.json(Dict("json" => second)),
                    JSON.json(Dict("values" => Dict("M.x" => [7, 9], "M.y" => 0.5, "M.k" => 1), "json" => third)),
                    JSON.json(Dict("values" => Dict("M.nope" => 1))),
                    JSON.json(Dict("values" => Dict("M.a" => [1, 2, 3]))),
                    "not json",
                ], "\n"
            ) * "\n"
        )
        output, diagnostics = IOBuffer(), IOBuffer()
        serve_plan(plan; input, output, diagnostics)
        replies = [JSON.parse(l) for l in split(String(take!(output)), '\n'; keepempty = false)]
        @test length(replies) == 6
        @test all(r -> r["ok"], replies[1:3])
        @test !any(r -> r["ok"], replies[4:6])
        @test occursin("M.nope is no state, scalar parameter or array parameter", replies[4]["error"])
        @test occursin("M.a: 3 values for an array parameter of another size", replies[5]["error"])
        @test occursin("load", String(take!(diagnostics)))
        for path in (first, second)
            r = JSON.parsefile(path)
            @test r["t"] == [0.0, 1.0]
            # x starts at a (its `ic` equation, with the run's a) and grows by a.
            @test r["states"]["M.x"] == [[3.0, 5.0], [6.0, 10.0]]
            @test r["states"]["M.y"] == [[1.0], [21.0]]
        end
        r = JSON.parsefile(third)
        @test r["states"]["M.x"] == [[7.0, 9.0], [10.0, 14.0]]
        @test r["states"]["M.y"] == [[0.5], [10.5]]
        # The run is the run of the plan with its defaults edited.
        edited = planned(joinpath(dir, "edited"), [3.0, 5.0])
        run, _ = build_plan_run(edited)
        forward!(run)
        s = ESI.PlanServer(plan)
        served = ESI.serve_run!(s, Dict{String, Any}("M.a" => [3, 5]))
        @test served.outputs == run.outputs
    end
end
