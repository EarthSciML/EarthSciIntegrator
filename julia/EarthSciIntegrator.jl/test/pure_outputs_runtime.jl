# The run's pure outputs take no part in error control (D213;
# spec/methods.md §7 and §18.3, spec/plan.md §7.1), as
# rust/earthsci-integrator/tests/pure_outputs_runtime.rs tests them: on
# toy_regime_switch (spec/toy-problems.md §1.17) with states added that
# nothing but outputs reads, the other states' trajectories are bit for bit
# those without them, under a step-doubling subcycle and under adaptive
# leaves; a state that reads itself is still controlled, and
# `error_outputs` keeps the pure outputs in the norm.

using EarthSciIntegrator
using Test
using JSON
@isdefined(REPO) || include("paths.jl")

const PO = EarthSciIntegrator
const PO_FIX = joinpath(PFIX, "toy_regime_switch")

_po_config() = JSON.parsefile(joinpath(PO_FIX, "hold.run.json"))
_po_base() = JSON.parsefile(joinpath(PO_FIX, _po_config()["model"]))
_po_at(v) = Dict("op" => "index", "args" => Any[v, "i"])

function _po_add!(model, rc, name, expr)
    bx = model["models"]["Box"]
    bx["variables"][name] = Dict("type" => "unknown", "shape" => ["cell"], "default" => 0.0)
    push!(
        bx["equations"], Dict(
            "lhs" => Dict("op" => "D", "args" => Any[name], "wrt" => "t"),
            "rhs" => Dict(
                "op" => "faq", "output_idx" => ["i"], "args" => Any[], "ranges" => Dict("i" => Dict("from" => "cell")),
                "expr" => expr
            )
        )
    )
    push!(rc["operators"]["dyn"]["select"]["variables"], "Box.$name")
    return model, rc
end

function _po_with_avg()
    m, rc = _po_base(), _po_config()
    _po_add!(m, rc, "avg", Dict("op" => "-", "args" => Any[_po_at("y"), _po_at("avg")]))
    return m, rc
end

function _po_with_outputs()
    m, rc = _po_with_avg()
    _po_add!(m, rc, "acc", Dict("op" => "*", "args" => Any[_po_at("x"), _po_at("y")]))
    _po_add!(m, rc, "acc2", _po_at("acc"))
    return m, rc
end

function _po_adaptive(rc, alg, scope)
    rc = deepcopy(rc)
    leaf = Dict{String, Any}(
        "id" => "adaptive", "leaf" => "dyn", "alg" => alg,
        "control" => Dict("reltol" => 1.0e-5, "abstol" => 1.0e-8, "dt_scope" => scope)
    )
    alg == "Tsit5" || (leaf["linsolve"] = "dense_lu")
    rc["schedule"]["sequence"][1] = leaf
    return rc
end

function _po_run(model, config)
    dir = mktempdir()
    write(joinpath(dir, "model.esm"), JSON.json(model))
    c = deepcopy(config)
    c["model"] = "model.esm"
    rc = joinpath(dir, "run.json")
    write(rc, JSON.json(c))
    out = joinpath(dir, "plan")
    mkpath(out)
    PO.write_plan(PO.plan(rc), out)
    run, pp = PO.build_plan_run(out)
    PO.forward!(run; history = true)
    @test run.retcode == "Success"
    return run, pp, JSON.parsefile(joinpath(out, "plan.json"))
end

function _po_history(run, pp, x)
    o, e = pp.layout.offset[x], prod(pp.layout.extents[x])
    return [reinterpret(UInt64, u[j]) for (_, u) in run.outputs for j in (o + 1):(o + e)]
end

function _po_same(a, b)
    ra, pa, _ = _po_run(a...)
    rb, pb, _ = _po_run(b...)
    @test length(ra.outputs) == length(rb.outputs)
    for v in ("Box.x", "Box.y", "Box.avg")
        @test _po_history(ra, pa, v) == _po_history(rb, pb, v)
    end
    @test length(ra.tape.records) == length(rb.tape.records)
end

_po_first(p) = p["schedule"]["sequence"][1]

@testset "the planner names the pure outputs" begin
    _, _, p = _po_run(_po_with_outputs()...)
    @test _po_first(p)["tolerance"]["uncontrolled"] == ["Box.acc", "Box.acc2"]
    @test _po_first(p)["subcycle"]["sequence"][1]["control"]["uncontrolled"] == ["Box.acc", "Box.acc2"]
    _, _, p = _po_run(_po_with_avg()...)
    @test !haskey(_po_first(p)["tolerance"], "uncontrolled")
end

@testset "error_outputs keeps them" begin
    m, rc = _po_with_outputs()
    rc["schedule"]["sequence"][1]["tolerance"]["error_outputs"] = true
    _, _, p = _po_run(m, rc)
    @test !haskey(_po_first(p)["tolerance"], "uncontrolled")
    @test !haskey(_po_first(p)["tolerance"], "error_outputs")
end

@testset "step doubling is bit for bit without them" begin
    _po_same(_po_with_avg(), _po_with_outputs())
end

@testset "included outputs change the steps" begin
    ma, ra = _po_with_avg()
    mb, rb = _po_with_outputs()
    rb["schedule"]["sequence"][1]["tolerance"]["error_outputs"] = true
    xa, pa, _ = _po_run(ma, ra)
    xb, pb, _ = _po_run(mb, rb)
    @test _po_history(xa, pa, "Box.y") != _po_history(xb, pb, "Box.y")
end

# `dt_scope: cell` is tested in Rust only: the Julia lane programs of this
# toy's two cells fail in EarthSciAST (`default[Box.x]: inline array data
# has shape (2,), which does not cover cell (3,)`), with or without the
# pure outputs.
@testset "adaptive leaves are bit for bit without them ($alg, $scope)" for (alg, scope) in
        (("Tsit5", "global"), ("Rodas4", "global"), ("Kvaerno3", "global"))
    ma, ra = _po_with_avg()
    mb, rb = _po_with_outputs()
    _, _, p = _po_run(mb, _po_adaptive(rb, alg, scope))
    @test _po_first(p)["control"]["uncontrolled"] == ["Box.acc", "Box.acc2"]
    _po_same((ma, _po_adaptive(ra, alg, scope)), (mb, _po_adaptive(rb, alg, scope)))
end
