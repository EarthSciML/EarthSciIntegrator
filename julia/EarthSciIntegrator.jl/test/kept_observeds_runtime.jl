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
    function planned(case)
        out = mktempdir()
        MP.write_plan(MP.plan(joinpath(fx, "$case.run.json")), out)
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
end
