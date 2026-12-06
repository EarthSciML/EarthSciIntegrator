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

"""Write a run config and its model together in a temporary directory."""
function _sg_inputs(config, model)
    dir = mktempdir()
    write(joinpath(dir, "model.esm"), JSON.json(model))
    c = deepcopy(config)
    c["model"] = "model.esm"
    rc = joinpath(dir, "run.json")
    write(rc, JSON.json(c))
    return rc
end

"""Plan and run `config` on `model` and retain the tape."""
function _sg_run(config, model)
    rc = _sg_inputs(config, model)
    dir = dirname(rc)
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
                @test run.accepted == sum(r.accepted for r in run.tape.records if r isa SG.LeafRecord)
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
        sub = run.root.children[1]
        leaves = [child.children[2] for child in sub.children]
        @test all(l -> l.state.loc isa SG.LeafDofMap, leaves)
        ops = [only(l.ops.ops) for l in leaves]
        @test all(o -> o.background === run.prob.u0 && isempty(o.pool), ops)
        @test ops[1].op.cache === ops[2].op.cache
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

@testset "step-doubling retry inside the landing tolerance" begin
    config = JSON.parsefile(joinpath(SG_FIX, "tolerance_whole.run.json"))
    model = _sg_model()
    a = 1.0e9
    b = nextfloat(a, 32)
    model["solver"]["time_span"] = Dict("start" => a, "end" => b)
    model["models"]["Box"]["variables"]["s"]["default"] = [1.0e6, 1.0e6]
    config["step"]["dt"] = b - a
    _sg_subcycle(config)["tolerance"]["reltol"] = 0.05
    run, _ = _sg_run(config, model)
    @test run.retcode == "Success"
    @test only(_sg_records(run)).n > 2
    @test last(run.outputs)[1] == b
end

@testset "discarded trials restore scheduled frozen tendencies" begin
    config = JSON.parsefile(joinpath(SG_FIX, "tolerance_whole.run.json"))
    model = _sg_model()
    model["models"]["Box"]["variables"]["s"]["default"] = [0.1, 0.1]
    config["step"]["dt"] = 0.5
    sub = _sg_subcycle(config)
    sub["tolerance"]["reltol"] = 0.1
    sub["subcycle"]["sequence"][2]["frozen"] = [
        Dict("every" => "vdecay", "period" => 100, "phase" => 0.875, "hold" => "tendency"),
    ]
    config["schedule"]["sequence"][2]["leaf"] = "mix"
    run, pp = _sg_run(config, model)
    @test run.retcode == "Success"
    @test [r.n for r in _sg_records(run)] == [2, 2]
    k = 0.1 * first(_sg_values(run, pp, "Box.z"))
    # The committed refresh is at the start of the second half, at 0.75.
    x = (1 - 0.25k)^3
    v = 0.925 * (1 - 0.025x)
    @test _sg_values(run, pp, "Box.v") ≈ [v, v]
end

@testset "group-local solve convergence" begin
    config = JSON.parsefile(joinpath(SG_FIX, "limits.run.json"))
    model = _sg_model()
    box = model["models"]["Box"]
    box["variables"]["w"]["default"] = 1.0e8
    box["variables"]["convergence"] = Dict("type" => "unknown", "shape" => ["cell"])
    push!(
        box["equations"], JSON.parse(
            """
            {"lhs":"convergence","rhs":{
              "op":"faq","args":[],"output_idx":["i"],"ranges":{"i":{"from":"cell"}},
              "expr":{"op":"+","args":[{"op":"index","args":["z","i"]},
                {"op":"*","args":[{"op":"-","args":["i",1]},{"op":"index","args":["w",1]}]}]}
            }}
            """
        )
    )
    sub = _sg_subcycle(config)
    sub["limits"] = [Dict("max" => 1.0)]
    method = sub["subcycle"]["sequence"][1]["method"]
    method["scale"] = Dict("Box.z" => "Box.s")
    method["converged"] = Dict("rel_change" => "Box.convergence", "tol" => 1.0e-4)
    run, pp = _sg_run(config, model)
    @test run.retcode == "Success"
    z = first(_sg_values(run, pp, "Box.z"))
    @test abs(z + z^3 - 0.25) < 1.0e-8
end

@testset "grouped subcycles refuse increment bindings" begin
    config = JSON.parsefile(joinpath(SG_FIX, "limits.run.json"))
    leaf = _sg_subcycle(config)["subcycle"]["sequence"][2]
    leaf["uses_increment"] = [Dict("from" => "z_solve", "states" => Dict("Box.s" => "Box.z"))]
    @test_throws r"subcycle_group_invalid.*uses_increment" SG.plan(_sg_inputs(config, _sg_model()))
end
