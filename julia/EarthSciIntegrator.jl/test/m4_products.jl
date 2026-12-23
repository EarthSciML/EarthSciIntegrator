@testset "Rosenbrock products lower explicit broadcast" begin
    fixture = joinpath(PFIX, "field_source")
    model = JSON.parsefile(joinpath(fixture, "model.esm"))
    box = model["models"]["Box"]
    only(box["equations"])["rhs"] = Dict("op" => "broadcast", "fn" => "exp", "args" => ["u"])
    rc = JSON.parsefile(joinpath(fixture, "auto.run.json"))
    rc["schedule"]["alg"] = "Rodas4"
    rc["adjoint"]["wrt"] = ["u0"]
    mktempdir() do dir
        model_file, run_file = joinpath.(dir, ("model.esm", "run.json"))
        write(model_file, JSON.json(model))
        write(run_file, JSON.json(rc))
        pd = joinpath(dir, "plan")
        write_plan(plan(run_file), pd)
        @test isfile(joinpath(pd, "derived", "source.hess_u.esm"))
        @test plan_problem(pd).prob.N == 4
    end
end

@testset "Planned parameter products omit bind_dt and reject uncompiled columns" begin
    fixture = joinpath(PFIX, "field_source")
    model = JSON.parsefile(joinpath(fixture, "model.esm"))
    model["esm"] = "2.6.0"
    model["solver"]["time_span"]["end"] = 1
    box = model["models"]["Box"]
    delete!(box["variables"]["u"], "shape")
    delete!(box["variables"], "s")
    box["variables"]["h"] = Dict("type" => "parameter", "default" => 1.0)
    only(box["equations"])["rhs"] = Dict(
        "op" => "+", "args" => [Dict("op" => "*", "args" => ["k", "u"]), "e", Dict("op" => "loggamma", "args" => ["h"])],
    )
    rc = JSON.parsefile(joinpath(fixture, "auto.run.json"))
    rc["step"]["dt"] = 1
    rc["schedule"] = Dict("leaf" => "source", "alg" => "ForwardEuler", "dt" => "step", "bind_dt" => Dict("Box.h" => "macro"))
    rc["adjoint"]["wrt"] = ["params:numeric"]
    mktempdir() do dir
        model_file, run_file = joinpath.(dir, ("model.esm", "run.json"))
        write(model_file, JSON.json(model))
        write(run_file, JSON.json(rc))
        pd = joinpath(dir, "numeric")
        write_plan(plan(run_file), pd)
        pp = plan_problem(pd)
        @test Set(keys(pp.plan["operators"]["source"]["vjp"]["vjp"])) == Set(["Box.e", "Box.k"])

        rc["adjoint"]["wrt"] = ["params:Box.k"]
        write(run_file, JSON.json(rc))
        pd = joinpath(dir, "named")
        write_plan(plan(run_file), pd)
        pp = plan_problem(pd)
        cfg = Dict{String, Any}(
            "esm_integrator" => pp.plan["esm_integrator"], "schedule" => pp.plan["schedule"],
            "step" => pp.plan["step"], "adjoint" => rc["adjoint"],
        )
        run = forward!(build_run(cfg; prob = pp.prob, tspan = pp.prob.tspan))
        _, _, pbar = gradient(run)
        @test pbar[only(run.wrt_p)] == 1.0

        cfg["adjoint"]["wrt"] = ["params:Box.e"]
        @test_throws EarthSciIntegrator.ConfigError build_run(cfg; prob = pp.prob, tspan = pp.prob.tspan)
    end
end
@testset "Dual replay with fixed gridded field values" begin
    fixture = joinpath(PFIX, "field_source")
    cfg = joinpath(fixture, "auto.run.json")
    mktempdir() do dir
        write_plan(plan(cfg), dir)
        adjoint = JSON.parsefile(cfg)["adjoint"]
        run, _ = build_plan_run(dir; adjoint)
        forward!(run)
        at(n) = findfirst(==(n), run.prob.pnames)
        p = ForwardDiff.Dual.(run.p, 0.0)
        e, k = run.p[at("Box.e")], run.p[at("Box.k")]
        p[at("Box.e")] = ForwardDiff.Dual(e, 1.0)
        field = [2.0, 3.0, 4.0, 5.0]
        p[[at("Box.s[$i]") for i in 1:4]] .= ForwardDiff.Dual.(field, 0.0)
        u, _, _ = EarthSciIntegrator.replay(run, ForwardDiff.Dual.(run.u0, 1.0), p)
        decay = exp(-2k)
        source = field .* (1.0:0.25:1.75) .* ((1 - decay) / k)
        @test ForwardDiff.value.(u) ≈ decay .* run.u0 .+ e .* source
        @test first.(ForwardDiff.partials.(u)) ≈ decay .+ source
    end
end

struct CountedFieldParameters{T} <: AbstractVector{T}
    values::Vector{T}
    reads::Vector{Int}
end
Base.size(p::CountedFieldParameters) = size(p.values)
function Base.getindex(p::CountedFieldParameters, i::Int)
    p.reads[i] += 1
    return p.values[i]
end

@testset "Dual field elements are read once as states" begin
    fixture = joinpath(PFIX, "field_source")
    adjoint = JSON.parsefile(joinpath(fixture, "auto.run.json"))["adjoint"]
    run, pp = build_plan_run(joinpath(fixture, "auto.golden"); adjoint)
    d = pp.prob.operators["source"].rhs
    _, field = only(d.array_inputs.slots)
    p = CountedFieldParameters(ForwardDiff.Dual.(run.p, 1.0), zeros(Int, length(run.p)))
    EarthSciIntegrator.evaluate(copy, d, run.u0, p, 0.0)
    @test p.reads[field] == ones(Int, length(field))
end
