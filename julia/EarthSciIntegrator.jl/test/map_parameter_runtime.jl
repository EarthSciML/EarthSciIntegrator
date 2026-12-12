# A map whose target is a scalar parameter (D146) on the plan fixture
# map_parameter: the decay leaf reads k_prev, held over each macro step and set
# at its end from k_now = c u. Against a hand-written loop. The Rust
# counterpart is rust/earthsci-integrator/tests/map_parameter_runtime.rs.

using EarthSciIntegrator
import EarthSciAST
import JSON
using Test
@isdefined(REPO) || include("paths.jl")

@testset "map onto a scalar parameter (D146)" begin
    out = mktempdir()
    MP = EarthSciIntegrator
    MP.write_plan(MP.plan(joinpath(PFIX, "map_parameter", "lagged.run.json")), out)
    run, pp = MP.build_plan_run(out)
    p0 = copy(run.p)
    MP.forward!(run; history = true)
    @test run.retcode == "Success"
    a, c, h = 0.5, 2.0, 0.25
    u, k = 1.0, 1.0
    for _ in 1:8
        u += h * (a - k * u)
        k = c * u
    end
    @test only(run.outputs[end][2]) ≈ u atol = 1.0e-14
    # Each checkpoint holds the parameters its macro step runs with, so a
    # macro step reruns from its checkpoint alone.
    for k in 0:7
        ur, = MP.rerun_macro(run, k)
        @test ur == run.checkpoints[k + 2].u
    end
    # The run's own parameters are unchanged, and a second run repeats the first.
    @test run.p == p0
    u1 = copy(run.outputs[end][2])
    MP.forward!(run)
    @test run.outputs[end][2] == u1
end

@testset "chained parameters feed select and map operators" begin
    MP = EarthSciIntegrator
    input = joinpath(REPO, "tests", "conformance", "run-configs", "valid", "chained-parameters.run.json")
    mktempdir() do out
        MP.write_plan(MP.plan(input), out)
        run, pp = MP.build_plan_run(out)
        MP.forward!(run)
        @test run.retcode == "Success"
        time, values = run.outputs[end]
        @test time == 2.0
        # Leaf.y advances by Init.a each step. The map then stores Init.a + Leaf.y.
        @test values[pp.layout.offset["Leaf.y"] + 1] == 12.0
        @test values[pp.layout.offset["Host.x"] + 1] == 18.0
    end
end

@testset "chained parameters preserve authored coupling semantics" begin
    MP = EarthSciIntegrator
    fixture = joinpath(REPO, "tests", "conformance", "toys", "chained_parameters.esm")
    edge(from, to, transform = "param_to_var"; fields...) = Dict{String, Any}(
        "type" => "variable_map", "from" => from, "to" => to, "transform" => transform,
        (String(k) => v for (k, v) in fields)...
    )
    flat(doc) = EarthSciAST.flatten(MP.resolve_parameter_chains(EarthSciAST.load_document(doc)))
    function leaf_rhs(doc)
        f = flat(doc)
        eq = only(eq for eq in f.equations if EarthSciAST.differential_lhs_variable(eq.lhs) == "Leaf.y")
        return eq.rhs
    end
    reads(expr, name) = expr isa EarthSciAST.VarExpr && expr.name == name

    @testset "long chains can point forward and backward" begin
        doc = JSON.parsefile(fixture)
        doc["models"]["Relay"] = Dict("variables" => Dict("p" => Dict("type" => "parameter", "default" => 1.0)), "equations" => [])
        chain = (edge("Init.a", "Host.p"), edge("Host.p", "Relay.p"), edge("Relay.p", "Leaf.p"))
        for order in ((1, 2, 3), (3, 2, 1), (2, 1, 3))
            doc["coupling"] = [chain[i] for i in order]
            @test reads(leaf_rhs(doc), "Init.a")
        end
    end

    @testset "broadcast preserves an independent pointwise lift" begin
        doc = JSON.parsefile(fixture)
        doc["index_sets"] = Dict("x" => Dict("kind" => "interval", "size" => 2))
        doc["models"]["Init"]["variables"]["a"]["shape"] = ["x"]
        leaf = doc["models"]["Leaf"]
        leaf["variables"]["w"] = copy(leaf["variables"]["p"])
        leaf["equations"][1]["rhs"] = "w"
        upstream, downstream = doc["coupling"]
        downstream["lifting"] = "broadcast"
        for chain in ([upstream, downstream], [downstream, upstream])
            doc["coupling"] = [chain; edge("Init.a", "Leaf.w")]
            @test flat(doc).state_variables["Leaf.y"].shape == ["x"]
        end
    end

    @testset "scalar data source keeps its authored shape" begin
        doc = JSON.parsefile(fixture)
        doc["index_sets"] = Dict("x" => Dict("kind" => "interval", "size" => 2))
        doc["data_sources"] = Dict("Supply" => Dict("kind" => "static", "source" => Dict("url_template" => "one.nc")))
        init = doc["models"]["Init"]
        empty!(init["equations"])
        init["variables"]["a"] = Dict(
            "type" => "parameter", "default" => 6.0, "shape" => String[],
            "update" => Dict("kind" => "data", "source" => "Supply", "from" => Dict("file_variable" => "a"))
        )
        leaf = doc["models"]["Leaf"]
        for name in ("p", "y")
            leaf["variables"][name]["shape"] = ["x"]
        end
        upstream, downstream = doc["coupling"]
        for lifting in (nothing, "broadcast")
            lifting === nothing || (downstream["lifting"] = lifting)
            for chain in ([upstream, downstream], [downstream, upstream])
                doc["coupling"] = chain
                f = flat(doc)
                @test isempty(f.parameters["Init.a"].shape)
                @test reads(leaf_rhs(doc), "Init.a")
            end
        end
    end

    @testset "mixed named substitutions use the first parameter binding" begin
        doc = JSON.parsefile(fixture)
        init = doc["models"]["Init"]
        empty!(init["equations"])
        init["variables"]["a"] = Dict("type" => "parameter", "default" => 2.0)
        doc["models"]["Scale"] = Dict("variables" => Dict("q" => Dict("type" => "parameter", "default" => 3.0)), "equations" => [])
        upstream, downstream = doc["coupling"]
        doc["coupling"] = [downstream, edge("Scale.q", "Init.a", "additive"; factor = 3.0), upstream]
        rhs = leaf_rhs(doc)
        @test rhs isa EarthSciAST.OpExpr && rhs.op == "*"
        @test rhs.args[1] == EarthSciAST.NumExpr(3.0)
        @test reads(rhs.args[2], "Scale.q")

        doc["coupling"] = [upstream, downstream, edge("Scale.q", "Host.p", "additive"; factor = 3.0)]
        @test reads(leaf_rhs(doc), "Init.a")

        doc["models"]["Relay"] = Dict("variables" => Dict("p" => Dict("type" => "parameter", "default" => 1.0)), "equations" => [])
        doc["coupling"] = [
            edge("Init.a", "Relay.p"), edge("Relay.p", "Host.p"),
            edge("Scale.q", "Relay.p", "additive"; factor = 3.0), downstream,
        ]
        @test reads(leaf_rhs(doc), "Init.a")
    end

    @testset "constant species can pass through a map chain" begin
        doc = JSON.parsefile(fixture)
        doc["reaction_systems"] = Dict(
            "Gas" => Dict(
                "species" => Dict("N2" => Dict("constant" => true, "default" => 1.0), "N" => Dict("default" => 0.0)),
                "parameters" => Dict("k" => Dict("default" => 0.1)),
                "reactions" => [
                    Dict(
                        "id" => "loss", "rate" => "k",
                        "substrates" => [Dict("species" => "N2", "stoichiometry" => 1)],
                        "products" => [Dict("species" => "N", "stoichiometry" => 2)]
                    ),
                ]
            )
        )
        doc["coupling"] = [edge("Init.a", "Gas.N2"), edge("Gas.N2", "Leaf.p")]
        @test reads(leaf_rhs(doc), "Init.a")
    end
end
