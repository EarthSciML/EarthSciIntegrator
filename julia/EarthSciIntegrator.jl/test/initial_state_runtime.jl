# The initial-state document (spec/plan.md §6.16, spec/operator-interface.md
# §8.4.5): a run starts from the data an `ic` equation reads although no
# operator reads them, directly, through an observed and through a
# `param_to_var` coupling, and from the solution of an initialization system
# (esm-spec §11.4.3).

using EarthSciIntegrator
using Test
using JSON
@isdefined(REPO) || include("paths.jl")

@testset "The initial-state document" begin
    ESI = EarthSciIntegrator
    fx = joinpath(PFIX, "initial_state")
    s = [1.0, 1.25, 1.5]
    starts = Dict(
        "data" => Dict("Store.u" => s, "Store.v" => 2 .* s, "Store.w" => s),
        "system" => Dict("Store.u" => s, "Store.z" => s .+ 1),
        "system_no_data" => Dict("Store.u" => fill(2.0, 3), "Store.z" => fill(3.0, 3)),
    )
    for (case, want) in starts
        @testset "$case" begin
            mktempdir() do dir
                cfg = joinpath(fx, "$case.run.json")
                ESI.write_plan(ESI.plan(cfg), dir)
                model = joinpath(fx, JSON.parsefile(cfg)["model"])
                run, pp = ESI.build_plan_run(dir; model)
                @test pp.plan["derived"][ESI.INITIAL_STATE_DOCUMENT]["kind"] == "initial_state"
                for (x, v) in want
                    @test run.u0[ESI.layout_dofs(pp, [x])] == v
                end
                ESI.forward!(run)
                @test run.retcode == "Success"
                @test run.u ≈ run.u0 .* exp(-3.6) rtol = 1.0e-3
            end
        end
    end

    @testset "an older plan whose ic equations read data is refused" begin
        mktempdir() do dir
            # `data_decay_ic`: its operator reads the data too, so the first
            # operator's document shows that the start does.
            toys = joinpath(REPO, "tests", "conformance", "toys")
            cfg = JSON.parsefile(joinpath(PFIX, "initial_state", "data.run.json"))
            cfg["model"] = joinpath(toys, "data_decay_ic.esm")
            cfg["time"] = Dict("start" => 79200, "end" => 93600)
            cfg["operators"]["decay"]["select"]["components"] = "Decay"
            cfg["step"] = Dict("dt" => 14400, "hit" => ["forcing_refresh"])
            rc = joinpath(dir, "old.run.json")
            write(rc, JSON.json(cfg))
            out = joinpath(dir, "plan")
            ESI.write_plan(ESI.plan(rc), out)
            path = joinpath(out, "plan.json")
            p = JSON.parsefile(path)
            delete!(p["derived"], ESI.INITIAL_STATE_DOCUMENT)
            write(path, ESI.jcs(p))
            err = try
                ESI.plan_problem(out; model = cfg["model"])
                nothing
            catch e
                e
            end
            @test err isa ESI.ConfigError
            @test occursin("planned again", sprint(showerror, err))
        end
    end
end
