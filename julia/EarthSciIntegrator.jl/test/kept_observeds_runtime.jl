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

@testset "kept observeds with a recovery (D250)" begin
    MP = EarthSciIntegrator
    src = joinpath(PFIX, "box_scaled")
    # Plans `model` with `cfg` with the pass on and off; each plan's `kept`
    # and its run.
    function both(model, cfg)
        return map((true, false)) do on
            dir = mktempdir()
            write(joinpath(dir, "model.esm"), JSON.json(model))
            c = deepcopy(cfg)
            c["model"] = "model.esm"
            c["passes"] = Dict("kept_observeds" => on)
            write(joinpath(dir, "case.run.json"), JSON.json(c))
            out = joinpath(dir, "plan")
            MP.write_plan(MP.plan(joinpath(dir, "case.run.json")), out)
            run, _ = MP.build_plan_run(out)
            MP.forward!(run; history = true)
            (get(JSON.parsefile(joinpath(out, "plan.json")), "kept", nothing), run)
        end
    end
    recover(run) = only(r for r in run.tape.records if r isa MP.SolveRecord).recover
    # The first method fails and the recovery fires; the observed bound
    # Box.zcap is kept.
    model = JSON.parsefile(joinpath(src, "model.esm"))
    (k1, r1), (k0, r0) = both(model, JSON.parsefile(joinpath(src, "recover_method.run.json")))
    @test k1 == ["Box.zcap"] && k0 === nothing
    @test recover(r1) == ["method"]
    @test r1.outputs == r0.outputs
    # A recovery that scales a parameter in place: the bound that reads it
    # is not kept; the scale observed Box.zscale is.
    bx = model["models"]["Box"]
    bx["variables"]["cap"] = Dict("type" => "parameter", "default" => 1.0)
    bx["equations"][2]["rhs"]["expr"]["args"][1] = Dict("op" => "*", "args" => Any[1.5, "cap"])
    cfg = JSON.parsefile(joinpath(src, "scaled_ptc.run.json"))
    cfg["schedule"]["method"] = Dict(
        "ptc" => Dict("dt0" => 1.0e-6), "scale" => Dict("Box.z" => "Box.zscale"),
        "converged" => Dict("residual" => 1.0e-12), "maxiter" => 2,
        "recover" => Any[
            Dict("scale_param" => "Box.cap", "by" => 1.5, "max" => 1),
            Dict("method" => Dict("newton" => Dict(), "linesearch" => "backtracking", "maxiter" => 50)),
        ]
    )
    (k1, r1), (k0, r0) = both(model, cfg)
    @test k1 == ["Box.zscale"]
    @test recover(r1) == ["scale_param", "method"]
    @test r1.outputs == r0.outputs
end

@testset "serve mode evaluates the kept values once per change (D250)" begin
    MP = EarthSciIntegrator
    faq(expr) = Dict("op" => "faq", "output_idx" => ["i"], "args" => Any[], "ranges" => Dict("i" => Dict("from" => "k")), "expr" => expr)
    ix(x) = Dict("op" => "index", "args" => Any[x, "i"])
    model = Dict(
        "esm" => "2.1.0", "metadata" => Dict("name" => "kept_serve"),
        "index_sets" => Dict("k" => Dict("kind" => "interval", "size" => 3)),
        "models" => Dict(
            "Box" => Dict(
                "variables" => Dict(
                    "x" => Dict("type" => "unknown", "shape" => ["k"], "default" => 1.0),
                    "w" => Dict("type" => "parameter", "shape" => ["k"], "default" => [1.0, 2.0, 3.0]),
                    "a" => Dict("type" => "parameter", "default" => 0.5),
                    "q" => Dict("type" => "unknown", "shape" => ["k"])
                ),
                "equations" => Any[
                    Dict("lhs" => "q", "rhs" => faq(Dict("op" => "*", "args" => Any["a", ix("w")]))),
                    Dict(
                        "lhs" => faq(Dict("op" => "D", "args" => Any[ix("x")], "wrt" => "t")),
                        "rhs" => faq(Dict("op" => "-", "args" => Any[Dict("op" => "*", "args" => Any[ix("q"), ix("x")])]))
                    ),
                ]
            )
        ),
        "solver" => Dict("time_span" => Dict("start" => 0, "end" => 1))
    )
    cfg = Dict(
        "esm_integrator" => "0.1.0", "model" => "model.esm",
        "operators" => Dict("decay" => Dict("select" => Dict("components" => "Box"))),
        "step" => Dict("dt" => 0.25),
        "schedule" => Dict("leaf" => "decay", "alg" => "ForwardEuler", "dt" => "step")
    )
    dir = mktempdir()
    write(joinpath(dir, "model.esm"), JSON.json(model))
    write(joinpath(dir, "case.run.json"), JSON.json(cfg))
    out = joinpath(dir, "plan")
    MP.write_plan(MP.plan(joinpath(dir, "case.run.json")), out)
    @test JSON.parsefile(joinpath(out, "plan.json"))["kept"] == ["Box.q"]
    s = MP.PlanServer(out)
    kv = s.pp.kept
    request(values) = deepcopy(MP.serve_run!(s, values).outputs[end][2])
    first = request(Dict{String, Any}("Box.w" => [2.0, 3.0, 4.0]))
    n1 = kv.evaluations
    @test n1 >= 1
    @test request(Dict{String, Any}("Box.w" => [2.0, 3.0, 4.0])) == first
    @test kv.evaluations == n1
    other = request(Dict{String, Any}("Box.w" => [1.0, 3.0, 4.0]))
    @test other != first
    @test kv.evaluations == n1 + 1
    scalar = request(Dict{String, Any}("Box.w" => [1.0, 3.0, 4.0], "Box.a" => 0.25))
    @test scalar != other
    @test kv.evaluations == n1 + 2
end
