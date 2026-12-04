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

@testset "Planned Zarr output" begin
    mktempdir() do dir
        plan_dir = zarr_fixture(dir)
        output = zarr_json(plan_dir, "plan.json")["output"]
        expected = zarr_json(dir, "expected.json")
        store = joinpath(dir, "results.zarr")
        for sink in output["sinks"]
            @test sink["path"] == store
            sink["path"] = "/RUN_CONFIG_DIR/results.zarr"
        end
        @test output == expected["plan_output"]
        run, _ = EarthSciIntegrator.build_plan_run(plan_dir)
        EarthSciIntegrator.forward!(run)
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
