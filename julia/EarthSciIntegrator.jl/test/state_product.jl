# The state product `vjp_u` (spec/plan.md §6.6): `J(u)ᵀ w` from its own
# document where a reverse step forms no Jacobian. Each case is planned, the
# document's product compared with the Jacobian's transposed one and with the
# dual numbers' derivative of the right-hand side, the gradient with that of
# the same plan without the document (a plan written before the kind existed),
# and every step's adjoint with its tangent (spec/adjoint.md §7.1).

using EarthSciIntegrator: plan, write_plan, build_plan_run, forward!, gradient
using LinearAlgebra: dot

@isdefined(RESULTS_DIR) || include("conformance.jl")

"""Plan `rc` on the model file `model` over `tspan` into a new directory."""
function plan_state_product(dir, tag, model, rc, tspan)
    cfg = joinpath(dir, "$tag.run.json")
    write(cfg, JSON.json(merge(rc, Dict("esm_integrator" => "0.1.0", "model" => model))))
    pd = joinpath(dir, tag)
    write_plan(plan(cfg; tspan), pd)
    return pd
end

"""The operators whose entry in the plan at `pd` has a state product, each with its document."""
function state_products(pd)
    pj = JSON.parsefile(joinpath(pd, "plan.json"))
    with = sort!([n for (n, e) in pj["operators"] if haskey(e, "vjp_u")])
    for n in keys(pj["operators"])
        file = "derived/$n.vjp_u.esm"
        @test (n in with) == isfile(joinpath(pd, file)) == haskey(pj["derived"], file)
    end
    return with
end

"""A copy of the plan at `pd` as it was before the kind existed."""
function without_state_products(pd)
    old = pd * ".old"
    cp(pd, old)
    pj = JSON.parsefile(joinpath(old, "plan.json"))
    for e in values(pj["operators"])
        delete!(e, "vjp_u")
    end
    for (file, d) in collect(pj["derived"])
        d["kind"] == "vjp_u" || continue
        delete!(pj["derived"], file)
        rm(joinpath(old, file))
    end
    write(joinpath(old, "plan.json"), JSON.json(pj))
    return old
end

"""Each document of `run` against the Jacobian it stands for and the derivative of its right-hand side."""
function check_state_products(run, names)
    ESI = EarthSciIntegrator
    N = length(run.u0)
    rng = Random.MersenneTwister(20)
    ops = run.prob.operators
    for n in names, k in 0:3
        op = ops[n]
        t = run.tspan[1] + (run.tspan[2] - run.tspan[1]) * k / 4
        u = run.u0 .* (1 .+ 0.3 .* (rand(rng, N) .- 0.5)) .+ 1.0e-3 .* rand(rng, N)
        w = randn(rng, N)
        # Both add into what is there.
        a, b = fill(0.25, N), fill(0.25, N)
        ESI.state_product!(op, a, u, run.p, t, w)
        ESI.vjp_u!(op, b, u, run.p, t, w)
        @test a ≈ b rtol = 1.0e-12
        v = randn(rng, N)
        du = zeros(ForwardDiff.Dual{:tangent, Float64, 1}, N)
        ESI.rhs!(op, du, [ForwardDiff.Dual{:tangent}(x, y) for (x, y) in zip(u, v)], run.p, t)
        jv = [only(ForwardDiff.partials(x)) for x in du]
        @test dot(a .- 0.25, v) ≈ dot(w, jv) rtol = 1.0e-10
    end
    return nothing
end

"""Check the case planned at `pd`: its documents are those of `names`, and the gradient is right."""
function check_state_product_case(tag, pd, names, adjoint; model = nothing, rtol = 1.0e-12, step_rtol = 1.0e-11)
    @test state_products(pd) == names
    run, _ = build_plan_run(pd; adjoint, model)
    forward!(run)
    @test run.retcode == "Success"
    check_state_products(run, names)
    grad = gradient(run)
    old, _ = build_plan_run(without_state_products(pd); adjoint, model)
    forward!(old)
    J, ū0, p̄ = gradient(old)
    @test (old.accepted, old.rejected) == (run.accepted, run.rejected)
    @test grad[1] === J
    @test isapprox(grad[2], ū0; rtol)
    # p̄ is formed for the parameters of `wrt` only.
    @test isapprox(grad[3][run.wrt_p], p̄[run.wrt_p]; rtol)
    m = dot_product_mismatches(tag, run, grad)
    @test m.nsteps > 0
    @test max(m.worst_step, m.worst_macro, m.whole) < step_rtol
    return run, grad
end

const TOY_MODELS = joinpath(REPO, "tests", "conformance", "toys")

@testset "state product: every explicit method" begin
    dir = mktempdir()
    # Every explicit method, and `Theta` at 0.
    for alg in ("ForwardEuler", "Heun", "SSPRK33", "SSPRK43", "RK4", "Tsit5", "BS3", "SSPRK104", "WRF_RK3", "Theta")
        @testset "$alg" begin
            adjoint = Dict("functional" => Dict("sum" => "Oscillator.y", "over" => "final"), "wrt" => ["u0", "params:Oscillator.*"])
            rc = Dict(
                "operators" => Dict("oscillator" => Dict("select" => Dict("components" => "Oscillator"))),
                "schedule" => Dict("leaf" => "oscillator", "alg" => alg, "dt" => 0.05, "control" => Dict("dt_scope" => "global")),
                "step" => Dict("dt" => 0.5), "adjoint" => adjoint,
            )
            alg == "Theta" && (rc["schedule"]["theta"] = 0)    # forward Euler
            pd = plan_state_product(dir, "vdp_$alg", joinpath(TOY_MODELS, "van_der_pol_nonstiff.esm"), rc, (0.0, 2.0))
            check_state_product_case("state_product.$alg", pd, ["oscillator"], adjoint)
        end
    end
end

@testset "state product: a subcycled leaf in a Strang split with a Rosenbrock leaf" begin
    adjoint = Dict("functional" => Dict("sum" => "Reaction.A", "over" => "final"), "wrt" => ["u0", "params:Reaction.*"])
    transport = Dict("leaf" => "transport", "alg" => "SSPRK33", "dt" => "step", "control" => Dict("dt_scope" => "global"))
    reaction = Dict(
        "leaf" => "reaction", "alg" => "Rodas4", "jacobian" => "symbolic",
        "linsolve" => Dict("block_lu" => Dict("pivot" => false)), "dt" => "step", "control" => Dict("dt_scope" => "global"),
    )
    rc = Dict(
        "operators" => Dict(
            "transport" => Dict("select" => Dict("components" => "Transport")),
            "reaction" => Dict("select" => Dict("components" => "Reaction")),
        ),
        "schedule" => Dict("strang" => [Dict("subcycle" => transport, "n" => 4), reaction]),
        "step" => Dict("dt" => 0.01), "adjoint" => adjoint,
    )
    pd = plan_state_product(mktempdir(), "strang", joinpath(TOY_MODELS, "advection_reaction.esm"), rc, (0.0, 0.1))
    check_state_product_case("state_product.strang", pd, ["transport"], adjoint; rtol = 1.0e-11)
end

# Transport that reads hourly data, across a record time (82800 s), by an
# explicit leaf and as the explicit part of an IMEX step of both kinds, whose
# implicit part mixes the columns.
@testset "state product: data and the explicit part of an IMEX step" begin
    model = joinpath(TOY_MODELS, "reseact_mini.esm")
    adjoint = Dict(
        "functional" => Dict("mean" => "Mini.O3", "over" => "final"),
        "wrt" => ["u0", "params:Mini.e0", "params:Mini.kmix", "params:Mini.u", "params:Mini.vd"],
    )
    split = Dict("leaf" => ["transport", "mixing"], "alg" => "SSPRK43", "control" => Dict("reltol" => 1.0e-4, "abstol" => 1.0e-6, "dt0" => 15))
    imex(solve) = Dict(
        "leaf" => ["transport", "mixing"], "alg" => "IMEXEuler", "dt" => 15, "implicit_solve" => solve,
        "imex" => Dict("explicit" => ["transport"], "implicit" => ["mixing"]),
    )
    chemistry = Dict(
        "leaf" => "chemistry", "alg" => "TRBDF2",
        "control" => Dict("reltol" => 1.0e-4, "abstol" => 1.0e-9, "dt0" => 0.5, "dt_scope" => "global"),
    )
    dir = mktempdir()
    for (tag, leaf, names) in (
            ("split", split, ["mixing", "transport"]),
            ("imex_converged", imex("converged"), ["transport"]), ("imex_linearized", imex("linearized"), ["transport"]),
        )
        @testset "$tag" begin
            rc = Dict(
                "axes" => Dict("horizontal" => ["lon", "lat"], "vertical" => "lev"),
                "operators" => Dict(
                    "transport" => Dict("select" => Dict("locality" => "stencil")),
                    "mixing" => Dict("select" => Dict("locality" => "column")),
                    "chemistry" => Dict("select" => Dict("locality" => "pointwise")),
                ),
                "schedule" => Dict("sequence" => [leaf, chemistry]), "step" => Dict("dt" => 300, "hit" => ["forcing_refresh"]), "adjoint" => adjoint,
            )
            pd = plan_state_product(dir, tag, model, rc, (82500.0, 83400.0))
            _, grad = check_state_product_case("state_product.mini_$tag", pd, names, adjoint; model, rtol = 1.0e-11)
            # The thread budget changes no bit.
            two, _ = build_plan_run(pd; adjoint, model, threads = 2)
            forward!(two)
            g2 = gradient(two)
            @test g2[2] == grad[2] && isequal(g2[3], grad[3])
        end
    end
end

# A step that a switching surface ends holds its mode, and so does the
# document (spec/methods.md §16.7): x' = -a x before t = 75 and -10 a x after.
@testset "state product: a switching surface" begin
    doc = JSON.parsefile(joinpath(TOY_MODELS, "switch_cross.esm"))
    m = doc["models"]["M"]
    m["variables"]["x"]["default"] = 1.0
    m["variables"]["a"]["default"] = 0.001
    m["equations"][1]["rhs"] = Dict(
        "op" => "ifelse", "args" => [
            Dict("op" => "<", "args" => ["t", 75]), Dict("op" => "*", "args" => [-1, "a", "x"]), Dict("op" => "*", "args" => [-10, "a", "x"]),
        ],
    )
    dir = mktempdir()
    model = joinpath(dir, "switch_time.esm")
    write(model, JSON.json(doc))
    adjoint = Dict("functional" => Dict("mean" => "M.x", "over" => "final"), "wrt" => ["u0", "params:M.*"])
    for alg in ("SSPRK43", "Tsit5")
        rc = Dict(
            "operators" => Dict("m" => Dict("select" => Dict("components" => "M"))),
            "schedule" => Dict("leaf" => "m", "alg" => alg, "control" => Dict("reltol" => 1.0e-10, "abstol" => 1.0e-12, "dt0" => 1)),
            "step" => Dict("dt" => 200), "adjoint" => adjoint,
        )
        pd = plan_state_product(dir, "switch_$alg", model, rc, (0.0, 200.0))
        run, grad = check_state_product_case("state_product.switch_$alg", pd, ["m"], adjoint)
        a = findfirst(==("M.a"), run.prob.pnames)
        @test grad[3][a] ≈ -1325 * exp(-1.325) rtol = 1.0e-6
    end
end

# A document the plan has and the runtime cannot use is refused, not replaced
# by the Jacobian.
@testset "state product: an unusable document is refused" begin
    adjoint = Dict("functional" => Dict("sum" => "Oscillator.y", "over" => "final"), "wrt" => ["u0"])
    rc = Dict(
        "operators" => Dict("oscillator" => Dict("select" => Dict("components" => "Oscillator"))),
        "schedule" => Dict("leaf" => "oscillator", "alg" => "RK4", "dt" => 0.05, "control" => Dict("dt_scope" => "global")),
        "step" => Dict("dt" => 0.5), "adjoint" => adjoint,
    )
    pd = plan_state_product(mktempdir(), "unusable", joinpath(TOY_MODELS, "van_der_pol_nonstiff.esm"), rc, (0.0, 2.0))
    @test state_products(pd) == ["oscillator"]
    file = joinpath(pd, "plan.json")
    good = read(file, String)
    function refused(edit)
        pj = JSON.parse(good)
        edit(pj)
        write(file, JSON.json(pj))
        return try
            build_plan_run(pd; adjoint)
            ""
        catch e
            sprint(showerror, e)
        end
    end
    # The gradient does come from the document: with its outputs exchanged it
    # is another one.
    gradient_u0() = (run = first(build_plan_run(pd; adjoint)); forward!(run); gradient(run)[2])
    right = gradient_u0()
    pj = JSON.parse(good)
    io = pj["operators"]["oscillator"]["vjp_u"]["vjp"]
    io["Oscillator.z"], io["Oscillator.y"] = io["Oscillator.y"], io["Oscillator.z"]
    write(file, JSON.json(pj))
    @test !isapprox(gradient_u0(), right; rtol = 1.0e-3)
    e = refused(pj -> pj["operators"]["oscillator"]["vjp_u"]["vjp"]["Oscillator.y"] = "no_such_output")
    @test occursin("oscillator.vjp_u.esm", e) && occursin("no_such_output", e)
    e = refused(pj -> delete!(pj["operators"]["oscillator"], "vjp_u"))
    @test occursin("oscillator.vjp_u.esm", e)
    e = refused(pj -> delete!(pj["derived"], "derived/oscillator.vjp_u.esm"))
    @test occursin("oscillator.vjp_u.esm", e)
end
