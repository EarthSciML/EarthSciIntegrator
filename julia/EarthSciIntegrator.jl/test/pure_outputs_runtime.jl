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
    return @test length(ra.tape.records) == length(rb.tape.records)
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

# ∫₀ᵗ w(s) x(s) y(s) ds for the toy's exact solution at cell `c`, by
# Simpson's rule on each smooth piece (x has a kink where it crosses xc).
function _po_exact(c, t, w)
    x0, k = (0.0, 0.5)[c], (2.0, 50.0)[c]
    ts = 1 - x0
    f(s) = w(s) * (s < ts ? x0 + s : 1 + 4 * (s - ts)) * exp(-k * s)
    function simpson(a, b)
        n = 20_000
        h = (b - a) / n
        return sum((f(a + i * h) + 4 * f(a + i * h + h / 2) + f(a + i * h + h)) * h / 6 for i in 0:(n - 1))
    end
    return t <= ts ? simpson(0.0, t) : simpson(0.0, ts) + simpson(ts, t)
end

# The pure outputs are integrated, not only left out: at every output time
# acc = ∫ x·y and acc2 = ∫ acc = ∫ (t − s) x(s) y(s) ds, against the
# integrals of the toy's exact solution, under step doubling and an adaptive
# leaf. The regime is sampled at every step (case `nohold`), so x is within
# 1e-2 of its exact value (spec/toy-problems.md §1.17).
@testset "pure outputs integrate x·y ($case)" for case in ("doubling", "rodas4")
    m, rc = _po_with_outputs()
    rc["schedule"] = JSON.parsefile(joinpath(PO_FIX, "nohold.run.json"))["schedule"]
    case == "rodas4" && (rc = _po_adaptive(rc, "Rodas4", "global"))
    run, pp, _ = _po_run(m, rc)
    oa, o2 = pp.layout.offset["Box.acc"], pp.layout.offset["Box.acc2"]
    for (t, u) in run.outputs, c in 1:2
        ea, e2 = _po_exact(c, t, s -> 1.0), _po_exact(c, t, s -> t - s)
        @test abs(u[oa + c] - ea) <= 1.0e-2 * abs(ea) + 1.0e-9
        @test abs(u[o2 + c] - e2) <= 1.0e-2 * abs(e2) + 1.0e-9
    end
end

# A left-out entry takes no part in the norm, but a non-finite error or new
# value there makes it NaN, which rejects the step (spec/methods.md §7, D213).
@testset "a non-finite pure output makes the norm NaN" begin
    E = EarthSciIntegrator
    tol = E.Tolerances(1.0e-3, [1.0e-6, 1.0e-9, 1.0], [1, 3], nothing, [2])
    un, e = [1.0, 3.0, 5.0], [1.0e-3, 7.0, 0.5]
    without = E.error_norm([1.0e-3, 0.5], [1.0, 5.0], [2.0, 5.0], E.Tolerances(1.0e-3, [1.0e-6, 1.0]))
    @test E.error_norm(e, un, [2.0, 4.0, 5.0], tol) === without
    for (e2, u2) in ((NaN, 4.0), (1.0, Inf), (Inf, 4.0))
        @test isnan(E.error_norm([1.0e-3, e2, 0.5], un, [2.0, u2, 5.0], tol))
    end
end
