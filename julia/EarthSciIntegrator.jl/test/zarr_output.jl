using EarthSciIntegrator
using Test
import EarthSciIO

const ZARR_FIXTURE = normpath(joinpath(@__DIR__, "../../../tests/conformance/output"))

function zarr_fixture(dir)
    for name in ("model.esm", "zarr.run.json", "expected.json")
        cp(joinpath(ZARR_FIXTURE, name), joinpath(dir, name))
    end
    p = joinpath(dir, "moved", "plan")
    EarthSciIntegrator.write_plan(EarthSciIntegrator.plan(joinpath(dir, "zarr.run.json")), p)
    return p
end

zarr_json(path...) = EarthSciIntegrator.JSON.parsefile(joinpath(path...))
zarr_prefix(path...) = EarthSciIO.read_output_manifest(joinpath(path...)).n_records

struct ObserveZarr{O} <: EarthSciIntegrator.AbstractOperator
    op::O
    visit::Function
end
EarthSciIntegrator.opname(o::ObserveZarr) = EarthSciIntegrator.opname(o.op)
EarthSciIntegrator.structure(o::ObserveZarr) = EarthSciIntegrator.structure(o.op)
EarthSciIntegrator.writes(o::ObserveZarr, n) = EarthSciIntegrator.writes(o.op, n)
EarthSciIntegrator.jvp_u!(o::ObserveZarr, out, u, p, t, v) = EarthSciIntegrator.jvp_u!(o.op, out, u, p, t, v)
EarthSciIntegrator.vjp_u!(o::ObserveZarr, out, u, p, t, w) = EarthSciIntegrator.vjp_u!(o.op, out, u, p, t, w)
function EarthSciIntegrator.rhs!(o::ObserveZarr, out, u, p, t)
    o.visit(t)
    return EarthSciIntegrator.rhs!(o.op, out, u, p, t)
end

@testset "planned output validates sink time types" begin
    mktempdir() do dir
        plan_dir = zarr_fixture(dir)
        pp = EarthSciIntegrator.plan_problem(plan_dir)
        plan = deepcopy(pp.plan)
        # The Rust planner writes an integral time as a JSON integer.
        plan["output"]["times"] = Any[1, 2, 3]
        for (i, sink) in enumerate(plan["output"]["sinks"])
            sink["times"] = i == 1 ? Any[1, 2, 3] : Any[2, 3]
        end
        out = EarthSciIntegrator.planned_output(plan, pp.layout, (0.0, 3.0))
        @test out.times == [1.0, 2.0, 3.0]
        @test out.times isa Vector{Float64}

        plan["output"]["sinks"][1]["times"] = Any[true, 2, 3]
        @test_throws EarthSciIntegrator.ConfigError EarthSciIntegrator.planned_output(plan, pp.layout, (0.0, 3.0))
    end
end

@testset "Planned Zarr output" begin
    mktempdir() do dir
        plan_dir = zarr_fixture(dir)
        output = zarr_json(plan_dir, "plan.json")["output"]
        expected = zarr_json(dir, "expected.json")
        store = joinpath(dir, "results.zarr")
        @test_throws "serve mode does not support plans with Zarr output sinks" EarthSciIntegrator.PlanServer(plan_dir)
        @test !ispath(store)
        for sink in output["sinks"]
            @test sink["path"] == store
            sink["path"] = "/RUN_CONFIG_DIR/results.zarr"
        end
        @test output == expected["plan_output"]
        run, _ = EarthSciIntegrator.build_plan_run(plan_dir)
        EarthSciIntegrator.forward!(run; history = true)
        @test run.retcode == "Success"
        @test first.(run.outputs) == [0.0, 0.3]
        @test run.bounds == [0.0, 0.2, 0.3]
        for sink in output["sinks"]
            name = sink["group"]
            group = joinpath(store, name)
            times = [0.0; sink["times"]]
            @test zarr_prefix(group) == length(times)
            variable, v = only(sink["variables"])
            @test only(EarthSciIO.read_output_manifest(group).vars)["name"] == variable
            dims = ["time"; v["axes"]]
            shape = [length(times); [sink["axes"][a]["length"] for a in v["axes"]]]
            meta = zarr_json(group, variable, "zarr.json")
            @test meta["shape"] == shape
            @test meta["dimension_names"] == dims
            @test meta["data_type"] == "float64"
            @test meta["attributes"]["units"] == v["units"]
            @test zarr_json(group, "time", "zarr.json")["attributes"]["units"] == output["time_units"]
            for (i, t) in enumerate(times)
                @test only(EarthSciIO.read_record(group, "time", i - 1)) == t
                data = EarthSciIO.read_record(group, variable, i - 1)
                @test size(data) == Tuple(shape[2:end])
                @test eltype(data) == Float64
                decoded = ndims(data) == 2 ? vec(permutedims(data)) : vec(data)
                @test decoded ≈ expected["records"][name]["base"] .+ t .* expected["records"][name]["rate"] atol = 1.0e-12 rtol = 0
            end
            for (axis, a) in sink["axes"]
                data = EarthSciIO._read_box(group, axis, [axis], nothing, nothing, -1)
                @test data == a["values"]
                attrs = zarr_json(group, axis, "zarr.json")["attributes"]
                @test all(attrs[k] == v for (k, v) in get(a, "attrs", Dict()))
            end
        end
        manifest = joinpath(store, "grids/air", "output_manifest.json")
        before = read(manifest)
        replay, _, _ = EarthSciIntegrator.replay(run)
        @test replay == run.u
        @test read(manifest) == before
        @test_throws "existing output stream" EarthSciIntegrator.forward!(run)
        @test read(manifest) == before
    end

    mktempdir() do dir
        plan_dir = zarr_fixture(dir)
        original, pp = EarthSciIntegrator.build_plan_run(plan_dir)
        store = joinpath(dir, "results.zarr")
        saw_interior = Ref(false)
        injected = Ref(false)
        visit = function (t)
            if 0.12 <= t < 0.15
                @test zarr_prefix(store, "grids/air") == 2
                @test zarr_prefix(store, "grids/sea") == 1
                saw_interior[] = true
            end
            if t > 0.2 && !injected[]
                mkpath(joinpath(store, "grids/sea", "Sea.height", "c", "2", "0"))
                injected[] = true
            end
            return nothing
        end
        pp.prob.operators["trend"] = ObserveZarr(pp.prob.operators["trend"], visit)
        config = Dict(k => pp.plan[k] for k in ("esm_integrator", "schedule", "step"))
        run = EarthSciIntegrator.build_run(config; prob = pp.prob, tspan = pp.prob.tspan, planned_output = original.planned_output)
        err = try
            EarthSciIntegrator.forward!(run)
            ""
        catch e
            sprint(showerror, e)
        end
        @test saw_interior[]
        @test occursin("grids/sea", err) && occursin("t=0.3", err)
        @test occursin("grids/air\": 4", err)
        @test zarr_prefix(store, "grids/air") == 4
        @test zarr_prefix(store, "grids/sea") == 2
        @test length(EarthSciIO.read_record(joinpath(store, "grids/sea"), "Sea.height", 1)) == 4
        @test_throws "not committed" EarthSciIO.read_record(joinpath(store, "grids/sea"), "Sea.height", 2)
    end
end


@testset "Planned Zarr stops and adjoint" begin
    for case in (:shared_stop, :fine_cadence, :scoped, :adjoint)
        @testset "$case" begin
            mktempdir() do dir
                for name in ("model.esm", "zarr.run.json")
                    cp(joinpath(ZARR_FIXTURE, name), joinpath(dir, name))
                end
                rc = joinpath(dir, "zarr.run.json")
                config = zarr_json(rc)
                step, schedule, output = (config[k] for k in ("step", "schedule", "output"))
                resize!(output["sinks"], 1)
                sink = only(output["sinks"])
                if case === :shared_stop
                    schedule["dt"] = "step"
                    step["dt"] = step["hit_multiples"] = 0.1
                    pop!(output, "saveat")
                    sink["saveat"] = nextfloat(0.1)
                elseif case === :fine_cadence
                    t0, d = 2.0^20, 2.0^-26
                    config["time"] = Dict("start" => t0, "end" => t0 + 8d)
                    step["dt"] = 8d
                    pop!(output, "saveat")
                    sink["saveat"] = d
                elseif case === :scoped
                    model = joinpath(dir, "model.esm")
                    air_model = zarr_json(model)
                    delete!(air_model["models"], "Sea")
                    air = air_model["models"]["Air"]
                    # The released lane compiler uses scalar defaults to seed its virtual cells.
                    air["variables"]["T"]["default"] = 100
                    air["variables"]["rate"]["default"] = 1
                    air["equations"][2]["rhs"] = Dict("op" => "*", "args" => [-0.125, "tracer"])
                    open(io -> EarthSciIntegrator.JSON.print(io, air_model), model, "w")
                    config["operators"]["trend"]["select"]["components"] = ["Air"]
                    schedule["control"] = Dict("dt_scope" => "cell")
                else
                    step["dt"] = 0.1
                    config["adjoint"] = Dict("functional" => Dict("sum" => "Air.T", "over" => "saveat"), "wrt" => ["u0"])
                end
                open(io -> EarthSciIntegrator.JSON.print(io, config), rc, "w")
                if case === :fine_cadence
                    @test_throws "landing tolerance" EarthSciIntegrator.plan(rc)
                    @test !ispath(joinpath(dir, "results.zarr"))
                    return
                end
                p = joinpath(dir, "plan")
                EarthSciIntegrator.write_plan(EarthSciIntegrator.plan(rc), p)
                run, _ = EarthSciIntegrator.build_plan_run(p; saveat = case === :adjoint ? [0.3] : nothing)
                EarthSciIntegrator.forward!(run)
                @test run.retcode == "Success"
                air = joinpath(dir, "results.zarr", "grids", "air")
                @test zarr_prefix(air) == 4
                @test only(EarthSciIO.read_record(air, "time", 1)) == 0.1
                if case === :scoped
                    decoded = EarthSciIO.read_record(air, "Air.T", 1)
                    @test size(decoded) == (2, 3)
                    @test all(x -> x ≈ 100.1, decoded)
                elseif case === :adjoint
                    @test first.(run.outputs) == [0.0, 0.3]
                    J, λ, _ = EarthSciIntegrator.gradient(run)
                    @test J ≈ 1938.6
                    @test all(==(3.0), λ[EarthSciIntegrator.variable_dofs(run.prob, "Air.T")])
                end
            end
        end
    end
end

@testset "Planned restart (D198)" begin
    mktempdir() do dir
        for name in ("model.esm", "zarr.run.json")
            cp(joinpath(ZARR_FIXTURE, name), joinpath(dir, name))
        end
        rc = joinpath(dir, "zarr.run.json")
        config = zarr_json(rc)
        config["step"] = Dict("dt" => 0.1, "hit" => ["output", "restart"])
        config["restart"] = Dict("path" => "restart", "every" => 0.1, "from" => "latest")
        write_config(c) = open(io -> EarthSciIntegrator.JSON.print(io, c), rc, "w")
        write_config(config)
        p = joinpath(dir, "plan")
        EarthSciIntegrator.write_plan(EarthSciIntegrator.plan(rc), p)
        restart = zarr_json(p, "plan.json")["restart"]
        @test restart == Dict(
            "path" => joinpath(realpath(dir), "restart"), "times" => [0.1, 0.2, 0.3], "from" => "latest"
        )
        # The Rust runtime writes and reads restart files; this one refuses them.
        @test_throws EarthSciIntegrator.UnsupportedError EarthSciIntegrator.build_plan_run(p)
        for (key, value, message) in (
                ("step", Dict("dt" => 0.1, "hit" => ["output"]), "require restart in step.hit"),
                ("restart", Dict("path" => "restart", "every" => 0.15), "off the fixed step"),
            )
            c = deepcopy(config)
            c[key] = value
            write_config(c)
            @test_throws message EarthSciIntegrator.plan(rc)
        end
        c = deepcopy(config)
        c["adjoint"] = Dict("functional" => Dict("sum" => "Air.T", "over" => "final"), "wrt" => ["u0"])
        write_config(c)
        @test_throws "adjoint" EarthSciIntegrator.plan(rc)
        c = deepcopy(config)
        c["restart"] = Dict("path" => "r", "from" => "r/restart_0000000002.msgpack")
        c["step"] = Dict("dt" => 0.1, "hit" => ["output"])
        write_config(c)
        EarthSciIntegrator.write_plan(EarthSciIntegrator.plan(rc), p)
        restart = zarr_json(p, "plan.json")["restart"]
        @test restart["times"] == [0.3]
        @test restart["from"] == joinpath(realpath(dir), "r", "restart_0000000002.msgpack")
    end
end
