# Subcycles with group or tolerance (D196; spec/run-config.md §4.8,
# spec/methods.md §18) on toy_subcycle_groups (spec/toy-problems.md §1.16):
# each cell's result against a serial run of a one-cell model with that
# cell's parameters.

using EarthSciIntegrator
using Test
using JSON
@isdefined(REPO) || include("paths.jl")

const SG = EarthSciIntegrator
const SG_FIX = joinpath(PFIX, "toy_subcycle_groups")
const SG_C = [0.25, 2.0]
const SG_S = [1.0, 40.0]

"""Plan and run `config` (a run config object) whose model is the JSON `model`, written beside it; with the tape."""
function _sg_run(config, model)
    dir = mktempdir()
    write(joinpath(dir, "model.esm"), JSON.json(model))
    c = deepcopy(config)
    c["model"] = "model.esm"
    rc = joinpath(dir, "run.json")
    write(rc, JSON.json(c))
    out = joinpath(dir, "plan")
    mkpath(out)
    SG.write_plan(SG.plan(rc), out)
    run, pp = SG.build_plan_run(out)
    SG.forward!(run; history = true)
    return run, pp
end

_sg_model() = JSON.parsefile(joinpath(SG_FIX, JSON.parsefile(joinpath(SG_FIX, "limits.run.json"))["model"]))

"""The model with one cell, of cell `g`'s parameters."""
function _sg_cell_model(g)
    m = _sg_model()
    m["index_sets"]["cell"]["size"] = 1
    v = m["models"]["Box"]["variables"]
    v["c"]["default"] = [SG_C[g]]
    v["s"]["default"] = [SG_S[g]]
    return m
end

"""The subcycle node of a run config (the first child of the root sequence)."""
_sg_subcycle(c) = c["schedule"]["sequence"][1]

"""Variable `x`'s values in the final state."""
function _sg_values(run, pp, x)
    o, e = pp.layout.offset[x], prod(pp.layout.extents[x])
    return run.u[(o + 1):(o + e)]
end

"""The subcycle records of the tape, in order."""
_sg_records(run) = [r for r in run.tape.records if r isa SG.SubcycleRecord]

@testset "subcycle groups (D196)" begin
    for case in ("limits", "faq", "tolerance")
        @testset "$case" begin
            config = JSON.parsefile(joinpath(SG_FIX, "$case.run.json"))
            run, pp = _sg_run(config, _sg_model())
            @test run.retcode == "Success"
            recs = _sg_records(run)
            @test length(recs) == 1
            rec = only(recs)
            @test length(rec.groups) == 2
            @test rec.n == sum(rec.groups)
            # The stiff second cell takes many more substeps.
            @test rec.groups[2] > 10 * rec.groups[1]
            # Each cell against a run of a one-cell model with its parameters,
            # the subcycle without group.
            serial = deepcopy(config)
            delete!(_sg_subcycle(serial), "group")
            for g in 1:2
                srun, spp = _sg_run(serial, _sg_cell_model(g))
                @test srun.retcode == "Success"
                @test only(_sg_records(srun)).n == rec.groups[g]
                for x in ("Box.x", "Box.z")
                    @test _sg_values(run, pp, x)[g] ≈ only(_sg_values(srun, spp, x)) rtol = 1.0e-13 atol = 1.0e-300
                end
            end
            if case != "tolerance"
                # Under limits each substep but the last is 0.1/k at its cell,
                # k = s z: the solve records carry each substep's Δ.
                z = _sg_values(run, pp, "Box.z")
                dts = [r.dt for r in run.tape.records if r isa SG.SolveRecord && occursin("z_solve", r.path)]
                @test length(dts) == rec.n
                for (g, range) in ((1, 1:rec.groups[1]), (2, (rec.groups[1] + 1):rec.n))
                    for d in dts[range[1:(end - 1)]]
                        @test d ≈ 0.1 / (SG_S[g] * z[g]) rtol = 1.0e-12
                    end
                end
            else
                # Step doubling: every group takes pairs of substeps.
                @test all(iseven, rec.groups)
                x = _sg_values(run, pp, "Box.x")
                z = _sg_values(run, pp, "Box.z")
                for g in 1:2
                    @test abs(x[g] - exp(-SG_S[g] * z[g])) <= 1.0e-2 * exp(-SG_S[g] * z[g]) + 1.0e-6
                end
            end
        end
    end
    @testset "a block-solved leaf at each group" begin
        # The decay leaf as a linearized BackwardEuler step with block_lu:
        # each group's leaf holds its own cell's elements in its blocks.
        config = JSON.parsefile(joinpath(SG_FIX, "limits.run.json"))
        leaf = _sg_subcycle(config)["subcycle"]["sequence"][2]
        leaf["alg"] = "BackwardEuler"
        leaf["implicit_solve"] = "linearized"
        leaf["linsolve"] = Dict("block_lu" => Dict())
        run, pp = _sg_run(config, _sg_model())
        @test run.retcode == "Success"
        rec = only(_sg_records(run))
        serial = deepcopy(config)
        delete!(_sg_subcycle(serial), "group")
        for g in 1:2
            srun, spp = _sg_run(serial, _sg_cell_model(g))
            @test only(_sg_records(srun)).n == rec.groups[g]
            for x in ("Box.x", "Box.z")
                @test _sg_values(run, pp, x)[g] ≈ only(_sg_values(srun, spp, x)) rtol = 1.0e-13 atol = 1.0e-300
            end
        end
    end
    @testset "tolerance without group" begin
        config = JSON.parsefile(joinpath(SG_FIX, "tolerance_whole.run.json"))
        run, pp = _sg_run(config, _sg_model())
        @test run.retcode == "Success"
        rec = only(_sg_records(run))
        @test rec.groups == [rec.n]
        @test iseven(rec.n)
        x = _sg_values(run, pp, "Box.x")
        z = _sg_values(run, pp, "Box.z")
        for g in 1:2
            @test abs(x[g] - exp(-SG_S[g] * z[g])) <= 1.0e-2 * exp(-SG_S[g] * z[g]) + 1.0e-5
        end
    end
end
