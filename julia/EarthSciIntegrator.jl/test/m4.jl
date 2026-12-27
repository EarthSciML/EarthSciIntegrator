# M4 stage A: gradients with respect to parameters through planned operators
# (spec/plan.md §6.6, spec/operator-interface.md §8.3). Each M2 case below is
# planned with its M1 case's `adjoint` (the functional's variable qualified by
# the model), run, and checked: its gradient equals the hand-written M1 case's;
# the dot product against the frozen-tape tangent, which dual numbers give
# through the planned operators (spec/adjoint.md §2.3, §7.1); central
# differences of the frozen-tape map (§7.2); and bitwise replay (§7.4).

using EarthSciIntegrator: plan, write_plan, plan_problem, build_plan_run, build_run, forward!, gradient

@isdefined(RESULTS_DIR) || include("conformance.jl")
@isdefined(M2_CASES_FILE) || (const M2_CASES_FILE = joinpath(REPO, "tests", "conformance", "m2", "cases.json"))

"""The M2 case `case` with the M1 case `c1`'s adjoint: its run config and adjoint."""
function m4_config(case, c1)
    rc = deepcopy(case["run_config"])
    adj = deepcopy(c1["run_config"]["adjoint"])
    model = first(split(case["layout"][1], "."))
    f = adj["functional"]
    k = haskey(f, "sum") ? "sum" : "mean"
    f[k] = "$model.$(f[k])"
    rc["adjoint"] = adj
    return rc, adj
end

"""
A planned Rosenbrock step's adjoint takes the Jacobian values the replay kept:
every kept step holds some, and spoiled ones spoil the adjoint.
"""
function check_kept_bands(run)
    ESI = EarthSciIntegrator
    trace = Any[]
    ESI.with_kept_steps(() -> replay_macro(run, 0, copy(run.checkpoints[1].u), run.p; trace))
    seen = 0
    for entry in trace
        entry[1] === :leaf && entry[2].method isa ESI.RosenbrockMethod || continue
        for (u, t, h, pp, mask, _, tk1, kept) in entry[7]
            kept === nothing && continue
            @test !isempty(kept.bands)
            foreach(b -> fill!(b.vals, NaN), kept.bands)
            λn, _ = ESI.with_step_params(q -> leaf_step_adjoint(entry[2], u, q, t, h, mask, ones(length(u)), false, tk1; kept), pp)
            @test any(isnan, λn)
            seen += 1
        end
    end
    @test seen > 0
    return nothing
end

@testset "M4: planned parameter gradients" begin
    m1 = Dict(c["id"] => c for c in JSON.parsefile(CASES_FILE)["cases"])
    m2 = Dict(c["id"] => c for c in JSON.parsefile(M2_CASES_FILE)["cases"])
    dir = mktempdir()
    mkpath(joinpath(dir, "m2"))
    cp(joinpath(REPO, "tests", "conformance", "toys"), joinpath(dir, "toys"))
    for (id, rtol) in (
            ("m2.forced_decay.Tsit5.gradient", 1.0e-12), ("m2.forced_decay.Kvaerno3.gradient", 1.0e-10),
            ("m2.forced_decay.Theta.gradient", 1.0e-12), ("m2.forced_decay.IMEXEuler.gradient", 1.0e-12),
            ("m2.van_der_pol.stiff.TRBDF2.adaptive", 1.0e-6), ("m2.van_der_pol.stiff.Kvaerno4.adaptive", 1.0e-6),
            # Rosenbrock leaves: the second-order products (hess_u, hess_p).
            ("m2.van_der_pol.stiff.Rosenbrock23.adaptive", 1.0e-10), ("m2.van_der_pol.stiff.Rodas4.adaptive", 1.0e-10),
            ("m2.robertson.Rodas4.adaptive", 1.0e-6), ("m2.advection_reaction.lie.gradient", 1.0e-6),
        )
        @testset "$id" begin
            case, c1 = m2[id], m1[id[4:end]]
            rc, adj = m4_config(case, c1)
            cfg = joinpath(dir, "m2", "$id.json")
            write(cfg, JSON.json(rc))
            pd = joinpath(dir, id)
            write_plan(plan(cfg; tspan = case["tspan"]), pd)
            ops = EarthSciIntegrator.schedule_operators(JSON.parsefile(joinpath(pd, "plan.json"))["schedule"])
            @test all(o -> isfile(joinpath(pd, "derived", "$o.vjp.esm")), ops)
            pp = plan_problem(pd)
            run = forward!(
                build_run(
                    Dict{String, Any}(
                        "esm_integrator" => pp.plan["esm_integrator"], "schedule" => pp.plan["schedule"],
                        "step" => pp.plan["step"], "adjoint" => adj
                    ); tspan = pp.prob.tspan, prob = pp.prob
                )
            )
            @test run.retcode == "Success"
            grad = gradient(run)
            check_kept_steps(run, grad)
            occursin("Rodas4", id) && check_kept_bands(run)
            J, ū0, p̄ = grad
            r1 = forward!(build_case(c1))
            J1, ū1, p̄1 = gradient(r1)
            @test isapprox(J, J1; rtol)
            @test isapprox(ū0, ū1; rtol)
            for (k, n) in enumerate(run.prob.pnames)
                k1 = findfirst(==(split(n, "."; limit = 2)[2]), r1.prob.pnames)
                # A parameter the hand-written problem does not have
                # (advection_reaction's Transport.dx) has no counterpart;
                # transport conserves mass, so its gradient is roundoff.
                k1 === nothing && (@test abs(p̄[k]) < 1.0e-12; continue)
                @test isapprox(p̄[k], p̄1[k1]; rtol, atol = 1.0e-12 * maximum(abs, p̄1))
            end
            for chk in c1["checks"]
                name = chk["check"]
                if name in ("dot_product", "fd_gradient")
                    CHECKS[name](c1, run, chk, grad)
                elseif name == "replay"
                    check_replay(c1, run, chk)
                else
                    continue
                end
                @test last(OUTCOMES).passed
            end
        end
    end
end

# Three macro steps around the hourly forcing record at 82800 s exercise
# the split, the forcing change, and replay from intermediate checkpoints.
const M4_RESEACT_TSPAN = (82500.0, 83400.0)

# reseact_mini (spec/toy-problems.md §5.1): the planner fixture
# reseact_mini/adjoint_params, a data-fed TRBDF2
# chemistry leaf after an SSPRK43 transport leaf. The exact dot product
# (dual numbers through documents that read data), bitwise replay, and
# frozen-tape central differences with respect to u0 and the parameters
# whose frozen-tape map is smooth (see below).
@testset "M4: reseact_mini parameter gradient" begin
    fx = joinpath(PFIX, "reseact_mini")
    rc = JSON.parsefile(joinpath(fx, "adjoint_params.run.json"))
    rc["model"] = normpath(joinpath(fx, rc["model"]))
    dir = mktempdir()
    cfg = joinpath(dir, "adjoint_params.run.json")
    write(cfg, JSON.json(rc))
    pd = joinpath(dir, "plan")
    write_plan(plan(cfg; tspan = M4_RESEACT_TSPAN), pd)
    pp = plan_problem(pd)
    @test 82800.0 in pp.forcing.epochs
    # Not `Mini.dtrec`: the record interval sets where the blend weight
    # frac(t/dtrec) returns to 0, and moving that point off the fixed forcing
    # epoch boundary puts a jump in the frozen-tape map. Not `Mini.omega`:
    # the adjoint of an implicit step is exact only up to the forward Newton
    # tolerance (spec/adjoint.md §7.2), and the photolysis phase ωt (t ≈ 8e4 s)
    # makes ω's gradient the most sensitive to it: its central differences
    # plateau at 5.1e-4 at the chemistry's reltol 1e-4 and at 4.9e-6 at 1e-8.
    adj = Dict{String, Any}(
        "functional" => rc["adjoint"]["functional"],
        "wrt" => ["u0", "params:Mini.dx", "params:Mini.e0", "params:Mini.j0", "params:Mini.k0", "params:Mini.kmix", "params:Mini.u", "params:Mini.vd"]
    )
    run = forward!(
        build_run(
            Dict{String, Any}(
                "esm_integrator" => pp.plan["esm_integrator"], "schedule" => pp.plan["schedule"],
                "step" => pp.plan["step"], "adjoint" => adj
            ); tspan = pp.prob.tspan, prob = pp.prob
        )
    )
    @test run.retcode == "Success"
    @test any(cp -> cp.t == 82800.0, @view run.checkpoints[2:(end - 1)])
    case = Dict{String, Any}("id" => "m4.reseact_mini.adjoint_params")
    grad = gradient(run)
    check_kept_steps(run, grad)
    check_dot_product(case, run, Dict("rtol" => 1.0e-12), grad)
    check_replay(case, run, Dict())
    check_fd_gradient(case, run, Dict("rtol" => 1.0e-6, "epsilons" => [1.0e-4, 1.0e-5, 1.0e-6]), grad)
end

# A gridded field (M4): reseact_mini with its NO source scaled by the
# emission-scale field Mini.escale[lon, lat] (planner fixture
# reseact_mini/adjoint_fields), the problem built with the field as an input.
# With escale ≡ 1 the source is e0·escale[i,j]·max(0, 2 - k), so
# Σ_ij ∂J/∂escale[i,j] = e0 ∂J/∂e0 exactly (up to roundoff). The exact dot
# product, with directions in the field's elements too (D279), bitwise replay,
# and central differences on the field elements and e0.
@testset "M4: reseact_mini emission-scale field" begin
    fx = joinpath(PFIX, "reseact_mini")
    rc = JSON.parsefile(joinpath(fx, "adjoint_fields.run.json"))
    rc["model"] = normpath(joinpath(fx, rc["model"]))
    dir = mktempdir()
    cfg = joinpath(dir, "adjoint_fields.run.json")
    write(cfg, JSON.json(rc))
    pd = joinpath(dir, "plan")
    write_plan(plan(cfg; tspan = M4_RESEACT_TSPAN), pd)
    pp = plan_problem(pd; fields = ["Mini.escale"])
    @test 82800.0 in pp.forcing.epochs
    fieldidx = findall(n -> startswith(n, "Mini.escale["), pp.prob.pnames)
    @test length(fieldidx) == 24
    adj = Dict{String, Any}(
        "functional" => rc["adjoint"]["functional"],
        "wrt" => ["u0", "params:Mini.e0", "params:Mini.k0", "fields:Mini.escale"]
    )
    run = forward!(
        build_run(
            Dict{String, Any}(
                "esm_integrator" => pp.plan["esm_integrator"], "schedule" => pp.plan["schedule"],
                "step" => pp.plan["step"], "adjoint" => adj
            ); tspan = pp.prob.tspan, prob = pp.prob
        )
    )
    @test run.retcode == "Success"
    @test any(cp -> cp.t == 82800.0, @view run.checkpoints[2:(end - 1)])
    @test sort(run.wrt_p) == sort(vcat(findfirst(==("Mini.e0"), run.prob.pnames), findfirst(==("Mini.k0"), run.prob.pnames), fieldidx))
    grad = gradient(run)
    _, _, p̄ = grad
    ke0 = findfirst(==("Mini.e0"), run.prob.pnames)
    @test isapprox(sum(p̄[fieldidx]), run.p[ke0] * p̄[ke0]; rtol = 1.0e-10)
    # The field's gradient varies over the grid (the photolysis phase is
    # per longitude).
    @test length(unique(round.(p̄[fieldidx]; sigdigits = 8))) > 1
    case = Dict{String, Any}("id" => "m4.reseact_mini.adjoint_fields")
    check_dot_product(case, run, Dict("rtol" => 1.0e-12), grad)
    check_replay(case, run, Dict())
    check_fd_gradient(case, run, Dict("rtol" => 1.0e-6, "epsilons" => [1.0e-4, 1.0e-5, 1.0e-6]), grad)
    # Every entry outside wrt is NaN, scalar and gridded alike (spec/adjoint.md
    # §6.1): the field held but not in wrt, and k0.
    adj2 = Dict{String, Any}("functional" => rc["adjoint"]["functional"], "wrt" => ["u0", "params:Mini.e0"])
    run2 = forward!(
        build_run(
            Dict{String, Any}(
                "esm_integrator" => pp.plan["esm_integrator"], "schedule" => pp.plan["schedule"],
                "step" => pp.plan["step"], "adjoint" => adj2
            ); tspan = pp.prob.tspan, prob = pp.prob
        )
    )
    _, _, p̄2 = gradient(run2)
    @test run2.wrt_p == [ke0]
    @test all(i -> i == ke0 ? isfinite(p̄2[i]) : isnan(p̄2[i]), eachindex(p̄2))
    @test isapprox(p̄2[ke0], p̄[ke0]; rtol = 1.0e-12)
end

# A gridded field on a toy (planner fixture field_source): u_i' = -k u_i +
# e s_i c_i, c_i = 1 + (i-1)/4, J = Σ_i u_i(2), so ∂J/∂s_i = e c_i (1 -
# e^{-2k})/k; the source is linear in e·s_i, so Σ_i s_i ∂J/∂s_i = e ∂J/∂e.
@testset "M4: toy gridded field" begin
    fx = joinpath(PFIX, "field_source")
    # The planner fixture suite regenerates this plan and checks its bytes.
    pd = joinpath(fx, "auto.golden")
    rc = JSON.parsefile(joinpath(fx, "auto.run.json"))
    run, _ = build_plan_run(pd; adjoint = rc["adjoint"])
    forward!(run)
    @test run.retcode == "Success"
    grad = gradient(run)
    _, _, p̄ = grad
    at(n) = findfirst(==(n), run.prob.pnames)
    k, e = run.p[at("Box.k")], run.p[at("Box.e")]
    for i in 1:4
        @test isapprox(p̄[at("Box.s[$i]")], e * (1 + (i - 1) / 4) * (1 - exp(-2k)) / k; rtol = 1.0e-8)
    end
    @test isapprox(sum(p̄[at("Box.s[$i]")] for i in 1:4), e * p̄[at("Box.e")]; rtol = 1.0e-12)
    case = Dict{String, Any}("id" => "m4.field_source")
    check_dot_product(case, run, Dict("rtol" => 1.0e-12), grad)
    check_replay(case, run, Dict())
    check_fd_gradient(case, run, Dict("rtol" => 1.0e-6, "epsilons" => [1.0e-3, 1.0e-4, 1.0e-5]), grad)
end

# The dot product's parameter directions are those of `wrt` only. Planned with
# wrt = [u0, Box.e], the vjp_p document forms p̄ for Box.e only, while Box.k
# (the decay rate) still drives the run: a tangent in k is nonzero, and p̄ for
# k is not ∂J/∂k. A direction in k would compare the two and fail the check,
# as on the full-scale reseact, whose wrt leaves out NEIRegrid's geometry.
@testset "M4: dot product with a parameter outside wrt" begin
    fx = joinpath(PFIX, "field_source")
    rc = JSON.parsefile(joinpath(fx, "auto.run.json"))
    rc["model"] = joinpath(fx, rc["model"])
    rc["adjoint"]["wrt"] = ["u0", "params:Box.e"]
    dir = mktempdir()
    cfg = joinpath(dir, "wrt_e.run.json")
    write(cfg, JSON.json(rc))
    pd = joinpath(dir, "plan")
    write_plan(plan(cfg), pd)
    run, _ = build_plan_run(pd; adjoint = rc["adjoint"])
    forward!(run)
    @test run.retcode == "Success"
    at(n) = findfirst(==(n), run.prob.pnames)
    ke, kk = at("Box.e"), at("Box.k")
    @test run.wrt_p == [ke]
    J, ū0, p̄ = gradient(run)
    k = run.p[kk]
    # J = Σ_i u_i(2), u_i(2) = e^{-2k} u_i(0) + e c_i (1 - e^{-2k})/k.
    @test isapprox(p̄[ke], sum(1 + (i - 1) / 4 for i in 1:4) * (1 - exp(-2k)) / k; rtol = 1.0e-8)
    δk = zeros(length(run.p))
    δk[kk] = 1.0
    u, _, _ = replay(run, run.u0, dual(run.p, δk))
    dJdk = sum(partials(u))
    @test abs(dJdk) > 0.1
    @test !isapprox(p̄[kk], dJdk; rtol = 1.0e-3)
    case = Dict{String, Any}("id" => "m4.field_source.wrt_e")
    rtol = 1.0e-12
    check_dot_product(case, run, Dict{String, Any}("check" => "dot_product", "rtol" => rtol), (J, ū0, p̄))
    @test last(OUTCOMES).passed
    wrong_p̄ = copy(p̄)
    wrong_p̄[ke] = 0.0
    @test dot_product_mismatches(case["id"], run, (J, ū0, wrong_p̄)).whole > rtol
end

@testset "Field-only planned adjoint with a sink and Dual replay" begin
    mktempdir() do dir
        fx = joinpath(PFIX, "field_source")
        model = JSON.parsefile(joinpath(fx, "model.esm"))
        box = model["models"]["Box"]
        vars = box["variables"]
        delete!(vars, "k")
        delete!(vars, "e")
        vars["s"]["default"] = 3.0
        s_at_i = Dict("op" => "index", "args" => ["s", "i"])
        rhs = only(box["equations"])["rhs"]
        rhs["expr"] = s_at_i
        ic = deepcopy(rhs)
        ic["expr"] = Dict("op" => "log", "args" => [Dict("op" => "-", "args" => [s_at_i, 1])])
        push!(box["equations"], Dict("lhs" => Dict("op" => "ic", "args" => ["u"]), "rhs" => ic))
        write(joinpath(dir, "model.esm"), JSON.json(model))

        rc = JSON.parsefile(joinpath(fx, "auto.run.json"))
        rc["adjoint"]["wrt"] = ["u0", "fields:Box.*"]
        rc["output"] = Dict("sinks" => [Dict("format" => "zarr", "path" => "results.zarr", "variables" => ["Box.u"])])
        cfg = joinpath(dir, "fields.run.json")
        write(cfg, JSON.json(rc))
        pd = joinpath(dir, "plan")
        write_plan(plan(cfg), pd)
        run, pp = build_plan_run(pd)
        @test pp.prob.pnames == ["Box.s[$i]" for i in 1:4]
        @test run.u0 ≈ fill(log(2.0), 4)
        forward!(run)
        @test run.retcode == "Success"
        # u(2) = u(0) + 2s with u(0) = log(s - 1) from the ic equation: the
        # gradient includes the initial condition's part, 1/(s - 1) = 0.5
        # (spec/adjoint.md §6.2, D287).
        @test last(gradient(run)) ≈ fill(2.5, 4)

        # Prepared runs keep the checked source for the native Dual evaluator.
        rm(pd; recursive = true)
        du0 = [1.0, 0.0, 0.0, 0.0]
        u, _, _ = replay(run, dual(run.u0, du0), run.p)
        @test partials(u) ≈ du0
        # A direction in the field s carries through its live buffer (D279):
        # u' = s, so ∂u(2)/∂s₁ = 2 in the first cell, and through the initial
        # state, u(0) = log(s - 1), 0.5 more (D287).
        u, _, _ = replay(run, run.u0, dual(run.p, du0))
        @test partials(u) ≈ 2.5 .* du0
        # From a caller's initial state the run takes it as given.
        u, _, _ = replay(run, run.u0 .+ 0.0 .* du0 .+ 1.0e-3, dual(run.p, du0))
        @test partials(u) ≈ 2 .* du0
    end
end
