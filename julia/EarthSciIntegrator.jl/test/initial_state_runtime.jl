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
    indexed = ESI.EarthSciAST.flatten(ESI.EarthSciAST.load_path(joinpath(fx, "indexed.esm")))
    @test "Store.s" in ESI.ic_read_names(indexed)

    s = [1.0, 1.25, 1.5]
    starts = Dict(
        "data" => Dict("Store.u" => s, "Store.v" => 2 .* s, "Store.w" => s),
        "system" => Dict("Store.u" => s, "Store.z" => s .+ 1),
        "system_only" => Dict("Store.u" => fill(2.0, 3), "Store.z" => s .+ 2),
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
                if case == "system_only"
                    doc = JSON.parsefile(joinpath(dir, ESI.INITIAL_STATE_DOCUMENT))
                    @test doc["models"]["Store"]["variables"]["s"]["update"]["kind"] == "data"
                end
                for (x, v) in want
                    @test run.u0[ESI.layout_dofs(pp, [x])] == v
                end
                ESI.forward!(run)
                @test run.retcode == "Success"
                @test run.u ≈ run.u0 .* exp(-3.6) rtol = 1.0e-3
            end
        end
    end

    @testset "held inputs use the initialization solution" begin
        mktempdir() do dir
            held = joinpath(PFIX, "held_inputs")
            model = JSON.parsefile(joinpath(held, "model.esm"))
            model["esm"] = "2.5.0"
            asm = model["models"]["Asm"]
            asm["variables"]["T"]["default"] = -1.0
            ic(x) = Dict("op" => "ic", "args" => [x])
            push!(asm["equations"], Dict("lhs" => ic("T"), "rhs" => Dict("op" => "+", "args" => Any[ic("q"), 3.99])))
            # sqrt is undefined at the operator document's placeholder T.
            only(model["models"]["Rad"]["equations"])["rhs"] = Dict("op" => "sqrt", "args" => ["T_in"])
            write(joinpath(dir, "model.esm"), JSON.json(model))
            cfg = joinpath(dir, "split.run.json")
            cp(joinpath(held, "split.run.json"), cfg)
            out = joinpath(dir, "plan")
            ESI.write_plan(ESI.plan(cfg), out)
            # At the placeholder T the square root is NaN, not an error, so
            # only a count of the evaluations while loading shows that the
            # held values are not evaluated there first.
            layout = ESI._ProfileLayout("", NTuple{3, String}[], Dict{String, ESI._ProfileNode}())
            ESI.profile_reset!()
            ESI.profile_enable!()
            pp, evaluated = try
                loaded = task_local_storage(() -> ESI.plan_problem(out), :esi_profile_layout, layout)
                loaded, Dict(k => d.evaluations for (k, d) in ESI._PROFILE[].documents)
            finally
                ESI.profile_enable!(false)
                ESI.profile_reset!()
            end
            @test pp.prob.operators["pbl"].held.initial == [[2.0]]
            @test sum(n for ((path, _), n) in evaluated if occursin("pbl.held", path); init = 0) == 1
        end
    end

    toys = joinpath(REPO, "tests", "conformance", "toys")
    function decay_plan(dir, toy)
        cfg = JSON.parsefile(joinpath(fx, "data.run.json"))
        cfg["model"] = joinpath(toys, toy)
        cfg["time"] = Dict("start" => 79200, "end" => 93600)
        cfg["operators"]["decay"]["select"]["components"] = "Decay"
        cfg["step"] = Dict("dt" => 14400, "hit" => ["forcing_refresh"])
        rc = joinpath(dir, "decay.run.json")
        write(rc, JSON.json(cfg))
        out = joinpath(dir, "plan")
        ESI.write_plan(ESI.plan(rc), out)
        return out, cfg["model"]
    end

    # `data_decay_ic`'s operator reads the data too; in the fixture no
    # operator does. Without the document, each is the plan an older planner
    # wrote.
    @testset "an older plan whose ic equations read data is refused ($case)" for case in ("read by an operator", "read by none")
        mktempdir() do dir
            out, model = if case == "read by none"
                ESI.write_plan(ESI.plan(joinpath(fx, "data.run.json")), joinpath(dir, "plan"))
                joinpath(dir, "plan"), joinpath(fx, "model.esm")
            else
                decay_plan(dir, "data_decay_ic.esm")
            end
            path = joinpath(out, "plan.json")
            p = JSON.parsefile(path)
            delete!(p["derived"], ESI.INITIAL_STATE_DOCUMENT)
            write(path, ESI.jcs(p))
            err = try
                ESI.plan_problem(out; model)
                nothing
            catch e
                e
            end
            @test err isa ESI.ConfigError
            msg = sprint(showerror, err)
            @test occursin(case == "read by none" ? "File.s" : "Decay.s", msg)
            @test occursin("no initial-state document (spec/plan.md §6.16)", msg)
            @test occursin("has to be planned again", msg)
        end
    end

    @testset "a plan whose ic equations read no data loads" begin
        mktempdir() do dir
            out, model = decay_plan(dir, "data_decay.esm")
            @test !isfile(joinpath(out, ESI.INITIAL_STATE_DOCUMENT))
            @test ESI.plan_problem(out; model).prob.u0 == ones(3)
        end
    end
end
