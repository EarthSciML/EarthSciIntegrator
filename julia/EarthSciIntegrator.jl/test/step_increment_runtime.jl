using EarthSciIntegrator
using JSON
using Test
@isdefined(REPO) || include("paths.jl")

@testset "Map reads net cell growth over a subcycle" begin
    ESI = EarthSciIntegrator
    fixture = joinpath(PFIX, "step_increment")
    mktempdir() do dir
        ESI.write_plan(ESI.plan(joinpath(fixture, "remap.run.json")), dir)
        run, pp = ESI.build_plan_run(dir; saveat = [0.25, 0.5, 0.625])
        p0 = copy(run.p)
        @testset "increment overlap uses the run's prefix index" begin
            ra = ESI.run_arrays(run)
            changed = [findfirst(==("Box.growth[$i]"), run.prob.pnames) for i in 1:4]
            for i in eachindex(p0)
                @test ra.last_changeable[i] == maximum((j for j in changed if j <= i); init = 0)
            end
            for lo in eachindex(p0), hi in lo:length(p0)
                @test ESI.run_fixed(ra, lo:hi) == !any(in(lo:hi), changed)
            end
            @test ESI.run_fixed(ra, (length(p0) + 1):(length(p0) + 2))
        end
        ESI.forward!(run; history = true)
        @test run.retcode == "Success"
        mdofs = ESI.layout_dofs(pp, ["Box.mass"])
        cdofs = ESI.layout_dofs(pp, ["Box.count"])
        mass, count = fill(1.0, 4), fill(3.0, 4)
        @test length(run.outputs) == 4
        for (i, h) in enumerate((0.25, 0.25, 0.125))
            before = copy(mass)
            for _ in 1:2
                mass .+= (h / 2) .* (0.125 .* (1:4) .* mass)
                count .+= (h / 2) .* (-0.125 .* count)
            end
            count .*= 1 .+ (mass .- before)
            u = run.outputs[i + 1][2]
            @test u[mdofs] == mass
            @test u[cdofs] == count
            rerun, = ESI.rerun_macro(run, i - 1)
            @test rerun == u
        end
        @test run.p == p0
        _, outputs, _ = ESI.replay(run)
        @test outputs == run.outputs[2:end]
    end
end

@testset "Invalid increment bindings are refused" begin
    ESI = EarthSciIntegrator
    fixture = joinpath(PFIX, "step_increment")
    mktempdir() do dir
        cp(joinpath(fixture, "model.esm"), joinpath(dir, "model.esm"))
        path = joinpath(dir, "case.json")
        base = JSON.parsefile(joinpath(fixture, "remap.run.json"))
        for (change, code, pointer) in (
                (
                    c -> c["schedule"]["sequence"][2]["uses_increment"][1]["from"] = "root.1",
                    "increment_source_invalid", "/schedule/sequence/1/uses_increment/0/from",
                ),
                (
                    c -> c["schedule"]["sequence"][2]["uses_increment"][1]["states"]["Box.growth"] = "Box.remapped",
                    "name_wrong_kind", "/schedule/sequence/1/uses_increment/0/states/Box.growth",
                ),
                (
                    c -> push!(c["schedule"]["sequence"][2]["uses_increment"], Dict("from" => "growth", "states" => Dict("Box.growth" => "Box.count"))),
                    "increment_binding_invalid", "/schedule/sequence/1/uses_increment/1/states/Box.growth",
                ),
                (
                    c -> c["adjoint"] = Dict("functional" => Dict("sum" => "Box.count", "over" => "final"), "wrt" => ["u0"]),
                    "unsupported_increment_adjoint", "/schedule/sequence/1/uses_increment",
                ),
            )
            c = deepcopy(base)
            change(c)
            write(path, JSON.json(c))
            try
                ESI.plan(path)
                @test false
            catch error
                error isa ESI.PlannerRefusal || rethrow()
                @test (error.code, error.at) == (code, pointer)
            end
        end
    end
end

@testset "Cell-scoped leaf reads the increment in its RHS" begin
    ESI = EarthSciIntegrator
    mktempdir() do dir
        ESI.write_plan(ESI.plan(joinpath(PFIX, "step_increment", "leaf.run.json")), dir)
        run, pp = ESI.build_plan_run(dir; saveat = [0.25, 0.5, 0.625])
        ESI.forward!(run)
        @test run.retcode == "Success"
        mdofs = ESI.layout_dofs(pp, ["Box.mass"])
        cdofs = ESI.layout_dofs(pp, ["Box.count"])
        mass, count = fill(1.0, 4), fill(3.0, 4)
        @test length(run.outputs) == 4
        for (i, h) in enumerate((0.25, 0.25, 0.125))
            before = copy(mass)
            mass .+= h .* (0.125 .* (1:4) .* mass)
            count .+= h .* ((-0.25 .+ (mass .- before)) .* count)
            u = run.outputs[i + 1][2]
            @test u[mdofs] == mass
            @test u[cdofs] == count
        end
    end
end

@testset "A solve reads increment bounds and scales and refuses rescaling" begin
    ESI = EarthSciIntegrator
    input = JSON.parsefile(joinpath(PFIX, "step_increment", "solve-input.json"))
    mktempdir() do dir
        write(joinpath(dir, "model.esm"), JSON.json(input["model"]))
        config = input["config"]
        path = joinpath(dir, "case.json")
        write(path, JSON.json(config))
        ESI.write_plan(ESI.plan(path), dir)
        run, pp = ESI.build_plan_run(dir; saveat = [1.0])
        method = ESI.SolveMethod(config["schedule"]["sequence"][3]["method"], "box")
        p = copy(run.p)
        for (j, v) in enumerate((0.25, 0.5))
            p[findfirst(==("Box.cap[$j]"), run.prob.pnames)] = v
        end
        scale = ESI.scale_values(run.prob.algebraic["box"], method, p, run.prob.pnames, Dict(), "box")
        @test scale == [0.25, 0.5]

        ESI.forward!(run)
        @test run.retcode == "Success"
        @test run.outputs[end][2][ESI.layout_dofs(pp, ["Box.z"])] == [0.25, 0.5]

        config["schedule"]["sequence"][3]["method"]["recover"] = [Dict("scale_param" => "Box.factor", "by" => 2)]
        write(path, JSON.json(config))
        try
            ESI.plan(path)
            @test false
        catch error
            error isa ESI.PlannerRefusal || rethrow()
            @test (error.code, error.at) == ("increment_binding_invalid", "/schedule/sequence/2/uses_increment/1/states/Box.factor")
        end
    end
end
