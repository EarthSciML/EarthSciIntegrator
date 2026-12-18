# The kept observeds (spec/plan.md §6.12, spec/operator-interface.md §8.7,
# D250) on the plan fixture kept_observeds: the plan made with the pass and
# the plan made without it give the same bits, with the run's parameters and
# with others given to a later run, which the kept values follow. The
# observed that reads the map's parameter target is not kept. The Rust
# counterpart is rust/earthsci-integrator/tests/kept_observeds_runtime.rs.

using EarthSciIntegrator
import JSON
using Test
@isdefined(REPO) || include("paths.jl")

@testset "kept observeds (D250)" begin
    MP = EarthSciIntegrator
    fx = joinpath(PFIX, "kept_observeds")
    backend = MP.DiffBackend()
    function planned(case)
        out = mktempdir()
        MP.write_plan(MP.plan(joinpath(fx, "$case.run.json"); backend), out)
        return out
    end
    shared, unshared = planned("shared"), planned("unshared")
    ps = JSON.parsefile(joinpath(shared, "plan.json"))
    pu = JSON.parsefile(joinpath(unshared, "plan.json"))
    @test ps["kept"] == ["Params.k", "Params.m"]
    @test ps["derived"]["derived/kept.esm"]["kind"] == "kept"
    @test !haskey(pu, "kept") && !haskey(pu["derived"], "derived/kept.esm")
    dv = JSON.parsefile(joinpath(shared, "derived", "dv.rhs.esm"))
    @test haskey(dv["data_sources"], "esm_integrator_kept")
    @test dv["models"]["Params"]["variables"]["k"]["type"] == "parameter"
    @test dv["models"]["Params"]["variables"]["g"]["type"] == "unknown"

    # Every output of a run with parameters `set` changed by name, after a
    # run with the plan's own; a third run with those repeats the first.
    function outputs(dir, set)
        run, pp = MP.build_plan_run(dir)
        p0 = copy(run.p)
        MP.forward!(run)
        @test run.retcode == "Success"
        first = deepcopy(run.outputs)
        p = copy(p0)
        for (name, v) in set
            p[findfirst(==(name), pp.prob.pnames)] = v
        end
        run.p = p
        MP.forward!(run)
        got = deepcopy(run.outputs)
        run.p = p0
        MP.forward!(run)
        @test run.outputs == first
        isempty(set) && @test got == first
        return got
    end
    base = outputs(shared, [])
    @test base == outputs(unshared, [])
    @test length(base) > 1
    set = ["Params.a" => 0.7, "Params.c" => 0.25]
    other = outputs(shared, set)
    @test other == outputs(unshared, set)
    @test other != base

    # A plan with no operators still needs a fresh backend for its documents.
    planned("shared")
    empty_plan = MP.plan(joinpath(PFIX, "no_operators", "auto.run.json"); backend)
    out = mktempdir()
    MP.write_plan(empty_plan, out)
    @test !haskey(MP.plan_problem(out).plan, "kept")
end

struct KeptParameterReads <: AbstractVector{Float64}
    values::Vector{Float64}
    reads::Vector{Int}
end
Base.size(p::KeptParameterReads) = size(p.values)
function Base.getindex(p::KeptParameterReads, i::Int)
    p.reads[i] += 1
    return p.values[i]
end

@testset "kept array parameters" begin
    MP = EarthSciIntegrator
    mktempdir() do dir
        fixture = joinpath(PFIX, "array_product")
        model = JSON.parsefile(joinpath(fixture, "model.esm"))
        # A scalar initial value also covers the cell program's padded lanes.
        model["models"]["Box"]["variables"]["x"]["default"] = 1.0
        write(joinpath(dir, "model.esm"), JSON.json(model))
        config = JSON.parsefile(joinpath(fixture, "named.run.json"))
        config["time"]["end"] = 1
        config["schedule"] = Dict(
            "group" => ["cell"], "limits" => [Dict("name" => "cap", "expr" => 0.25)],
            "subcycle" => Dict("leaf" => "decay", "alg" => "ForwardEuler", "dt" => "step")
        )
        rc = joinpath(dir, "run.json")
        function build(kept)
            config["passes"] = Dict("kept_observeds" => kept)
            write(rc, JSON.json(config))
            out = joinpath(dir, string(kept))
            MP.write_plan(MP.plan(rc), out)
            return MP.build_plan_run(out; array_parameters = true)
        end
        shared, pp = build(true)
        unshared, _ = build(false)
        rhs = pp.prob.operators["decay"].rhs
        inputs = rhs.array_inputs
        kv = inputs.kept
        @testset "first reader in a grouped subcycle" begin
            @test pp.plan["kept"] == ["Box.kr"]
            @test kv.generation == 0
            @test MP.EarthSciAST.cell_program(kv.F.resid.prog, ["cell"]) !== nothing
            MP.forward!(shared)
            MP.forward!(unshared)
            @test shared.retcode == unshared.retcode == "Success"
            @test isequal(shared.outputs, unshared.outputs)
        end
        @testset "one parameter scan per scope" begin
            # The cache is warm. Count the reads used to validate it while
            # lane submissions reuse a forcing set and then change epochs.
            kept_inputs = MP.ArrayInputs(inputs.kept_slots, kv)
            p = KeptParameterReads(shared.p, zeros(Int, length(shared.p)))
            fs = MP.EarthSciAST.default_forcing_set(rhs.prog)
            slot, _ = first(inputs.kept_slots)
            next_fs = MP.EarthSciAST.replace_forcing(fs, slot, fs.bufs[slot])
            @test !isempty(kv.watch)
            for visit in 1:2
                task_local_storage(:esi_scoped_array_inputs, MP.ScopedArrayInputs()) do
                    for set in (fs, fs, next_fs)
                        @test MP.with_array_inputs(kept_inputs, set, p).bufs[slot] == only(kv.values)
                    end
                end
                @test p.reads[kv.watch] == fill(visit, length(kv.watch))
            end
        end
    end
end
