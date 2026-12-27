# M4: gradients with respect to forcing data (spec/adjoint.md §6.3, D286):
# per provider record, on the data's own grid, in memory or written to Zarr
# stores (spec/run-config.md §7.2). Each case checks the whole-run dot
# product with directions in the records (§7.1): the frozen-tape tangent,
# which dual numbers give through the planned documents with each matched
# parameter's buffer a state of the document (D279), against
# ū₀·δu + p̄·δp + Σ F̄·δF.

using EarthSciIntegrator: plan, write_plan, build_plan_run, forward!, gradient, replay, functional_value
import EarthSciIO

@isdefined(REPO) || include("paths.jl")
@isdefined(M2_PLANS) || (const M2_PLANS = joinpath(get(ENV, "EARTHSCIINTEGRATOR_RESULTS", joinpath(@__DIR__, "results")), "m2-plans"))
if !@isdefined(direction)
    direction(rng, x) = [randn(rng) * (iszero(v) ? 1.0 : abs(v)) for v in x]
    dual(x, dx) = [ForwardDiff.Dual{:tangent}(a, b) for (a, b) in zip(x, dx)]
end
# The data cases' helpers (m2_data.jl), when it has not run.
if !@isdefined(plan_data_case)
    function plan_data_case(id, rc, tspan)
        mkpath(joinpath(M2_PLANS, "m2"))
        isdir(joinpath(M2_PLANS, "toys")) || cp(joinpath(REPO, "tests", "conformance", "toys"), joinpath(M2_PLANS, "toys"))
        cfg = joinpath(M2_PLANS, "m2", "$id.json")
        write(cfg, JSON.json(rc))
        dir = joinpath(M2_PLANS, id)
        write_plan(plan(cfg; tspan), dir)
        return dir
    end
    decay_config(model) = Dict(
        "esm_integrator" => "0.1.0", "model" => "../toys/$model",
        "operators" => Dict("decay" => Dict("select" => Dict("components" => "Decay"))),
        "schedule" => Dict("leaf" => "decay", "alg" => "Tsit5", "control" => Dict("reltol" => 1.0e-8, "abstol" => 1.0e-12, "dt_scope" => "global")),
        "step" => Dict("dt" => 14400, "hit" => ["forcing_refresh", "output"])
    )
    function write_toy(name, doc)
        isdir(joinpath(M2_PLANS, "toys")) || cp(joinpath(REPO, "tests", "conformance", "toys"), joinpath(M2_PLANS, "toys"))
        write(joinpath(M2_PLANS, "toys", name), JSON.json(doc))
        return name
    end
    toy_doc(name) = JSON.parsefile(joinpath(REPO, "tests", "conformance", "toys", name))
end
@isdefined(M4_RESEACT_TSPAN) || (const M4_RESEACT_TSPAN = (82500.0, 83400.0))

"""Plan `rc` (a Dict) as case `id`, beside the copied toys, and build its run with the run config's adjoint."""
function forcing_case(id, rc, tspan)
    dir = plan_data_case(id, rc, tspan)
    adj = Dict{String, Any}(k => v for (k, v) in rc["adjoint"] if k != "output")
    run, pp = build_plan_run(dir; adjoint = adj)
    forward!(run)
    @test run.retcode == "Success"
    return run, pp, dir
end

"""
The whole-run dot-product mismatch (spec/adjoint.md §7.1) with random
directions in u₀, the parameters of `wrt` and the records `F̄` holds.
"""
function forcing_dot_mismatch(id, run, grad)
    rng = Random.MersenneTwister(hash(id))
    _, ū0, p̄, F̄ = grad
    F = EarthSciIntegrator.problem_forcing(run.prob)
    δu = run.wrt_u0 ? direction(rng, run.u0) : zeros(length(run.u0))
    δp = zeros(length(run.p))
    δp[run.wrt_p] .= direction(rng, run.p[run.wrt_p])
    δF = Dict{String, Dict{Float64, Vector{Float64}}}()
    rhs = dot(ū0, δu) + dot(p̄[run.wrt_p], δp[run.wrt_p])
    scale = sum(abs, ū0 .* δu) + sum(abs, p̄[run.wrt_p] .* δp[run.wrt_p])
    for n in sort!(collect(keys(F̄)))
        δF[n] = Dict{Float64, Vector{Float64}}()
        for (a, v) in F̄[n]
            d = randn(rng, length(v))
            δF[n][isnan(a) ? EarthSciIntegrator.CONST_RECORD : a] = d
            rhs += dot(v, d)
            scale += sum(abs, v .* d)
        end
    end
    J = EarthSciIntegrator.with_forcing_tangent(F, δF) do
        functional_value(run, replay(run, dual(run.u0, δu), dual(run.p, δp))...)
    end
    δJ = ForwardDiff.partials(J)[1]
    return abs(δJ - rhs) / max(abs(δJ), scale, floatmin())
end

@testset "single-vector scratch reuse" begin
    scratch = EarthSciIntegrator.ScratchVectors()
    EarthSciIntegrator.with_zeros(sum, scratch, 16)
    @test (@allocated EarthSciIntegrator.with_zeros(sum, scratch, 16)) == 0
end

"""Check warmed allocations of planned products and their leaf calls."""
function check_product_allocations(run)
    ESI = EarthSciIntegrator
    F = ESI.problem_forcing(run.prob)
    F.adjoint = ESI.ForcingAdjoint(F, run.wrt_forcing)
    u, p, t = run.u0, run.p, run.tspan[1]
    v, op̄, ou = ones(length(u)), zeros(length(p)), zeros(length(u))
    function note(f, name)
        return @testset "$name" begin
            f()
            # Catch both per-DOF boxing and a single fresh model-sized buffer.
            @test (@allocations f()) < length(u) ÷ 2
            @test (@allocated f()) < sizeof(u)
        end
    end
    for (name, op) in run.prob.operators
        op isa ESI.PlannedOperator || continue
        ops, leaf = ESI.bind_planned_leaf([op], run.prob, name)
        o = ESI.with_background(only(ops), u)
        x, w = u[leaf.dofs], ones(length(leaf.dofs))
        ox = zeros(length(x))
        op.vjp === nothing || note(() -> ESI.vjp_p!(op, op̄, u, p, t, v), "$name.vjp_p")
        for kind in keys(op.hvp)
            if kind == "vjp_u" # of first order: one cotangent
                note(() -> ESI.state_product!(op, ou, u, p, t, v), "$name.$kind")
                note(() -> ESI.state_product!(o, ox, x, p, t, w), "$name leaf $kind")
                continue
            end
            pairs = startswith(kind, "ft") ? [(v, 1.0)] : [(v, v)]
            note(() -> ESI._hvp!(op, kind, endswith(kind, "_u") ? ou : op̄, u, p, t, pairs), "$name.$kind")
            call = getfield(ESI, Symbol(kind, "!"))
            out = endswith(kind, "_u") ? ox : op̄
            μ = startswith(kind, "ft") ? w : [(w, w)]
            note(() -> call(o, out, x, p, t, μ), "$name leaf $kind")
        end
        for (kind, doc) in ESI.FORCING_KINDS
            haskey(op.fprod, doc) || continue
            input = kind === :hess ? [(v, v)] : v
            note(() -> ESI.forcing_cotangent!(op, kind, u, p, t, input), "$name.$doc")
            leaf_input = kind === :hess ? [(w, w)] : w
            note(() -> ESI.forcing_cotangent!(o, kind, x, p, t, leaf_input), "$name leaf $doc")
        end
        note(() -> ESI.rhs!(o, ox, x, p, t), "$name leaf rhs")
        note(() -> ESI.vjp_u!(o, ox, x, p, t, w), "$name leaf vjp_u by the Jacobian")
        op.vjp === nothing || note(() -> ESI.vjp_p!(o, op̄, x, p, t, w), "$name leaf vjp_p")
    end
    F.adjoint = nothing
    return nothing
end

"""The forcing gradients of the stores under `root` (spec/run-config.md §7.2), as `F̄` holds them."""
function read_gradient_stores(root, go, F)
    out = Dict{String, Vector{Tuple{Float64, Vector{Float64}}}}()
    for st in values(go["stores"])
        path = joinpath(root, st["path"])
        m = EarthSciIO.read_output_manifest(path)
        entries = m["records"]["entries"]
        @test all(e -> e["committed"], entries)
        times = Float64[e["t"] for e in entries]
        @test issorted(times)
        @test m["time_mode"]["kind"] == "indexed"
        for v in m["vars"]
            @test v["attrs"]["absent_record_fill"] == "NaN" && haskey(v["attrs"], "per_unit_of") && haskey(v["attrs"], "records_per_sample")
        end
        for n in st["parameters"]
            node = EarthSciIntegrator.stream_node(n)
            if EarthSciIntegrator.epoch_record_times(F, n, 1) == [EarthSciIntegrator.CONST_RECORD]
                out[n] = [(NaN, vec(EarthSciIO.read_static(path, node)))]
                continue
            end
            recs = Tuple{Float64, Vector{Float64}}[]
            for (i, t) in enumerate(times)
                v = vec(EarthSciIO.read_record(path, node, i - 1))
                all(isnan, v) || push!(recs, (t, v))
            end
            out[n] = recs
        end
    end
    return out
end

"""The bytes a second call of `accumulate_forcing!` allocates, adding an output of `len` ones at offset `off` for parameter `n` at `t`."""
function accumulate_allocations(A, n, t, off, len, bx)
    du = ones(off + len)
    perm = collect(1:(off + len))
    EarthSciIntegrator.accumulate_forcing!(A, n, t, du, perm, off, 1.0, len, bx)
    return @allocated EarthSciIntegrator.accumulate_forcing!(A, n, t, du, perm, off, 1.0, len, bx)
end

same_bits(a, b) = length(a) == length(b) && all(((x, y),) -> isequal(x[1], y[1]) && reinterpret(UInt64, x[2]) == reinterpret(UInt64, y[2]), zip(a, b))

const FORCING_TSPAN = [81000, 91800]   # 22:30 to 01:30: records partly used at both ends

@testset "M4: forcing gradients" begin
    adjoint_decay(wrt) = Dict{String, Any}("functional" => Dict("sum" => "Decay.u", "over" => "final"), "wrt" => wrt)
    function decay_rc(model, alg; wrt = ["u0", "forcing:Decay.*"], output = nothing)
        rc = decay_config(model)
        rc["schedule"]["alg"] = alg
        rc["step"]["dt"] = 3600
        rc["adjoint"] = adjoint_decay(wrt)
        output === nothing || (rc["adjoint"]["output"] = Dict("path" => output))
        return rc
    end

    @testset "two-record blend, $alg" for alg in ("Tsit5", "Rosenbrock23", "TRBDF2")
        run, pp, _ = forcing_case("forcing.decay.$alg", decay_rc("data_decay.esm", alg), FORCING_TSPAN)
        grad = gradient(run)
        @test length(grad) == 4
        F̄ = grad[4]
        @test sort(collect(keys(F̄))) == ["Decay.F_k", "Decay.s"]
        # Each hour from 22:00 (before t₀) to 02:00 (after t_f); the scale's one record.
        @test first.(F̄["Decay.F_k"]) == [79200.0, 82800.0, 86400.0, 90000.0, 93600.0]
        @test all(r -> length(r[2]) == 3, F̄["Decay.F_k"])
        if alg == "Tsit5"
            A = EarthSciIntegrator.ForcingAdjoint(EarthSciIntegrator.problem_forcing(run.prob), ["Decay.F_k"])
            complete(t) = EarthSciIntegrator.complete_records!(A, t)["Decay.F_k"]
            @test isempty(complete(90000.0))
            @test complete(86400.0) == [93600.0]
            @test isempty(complete(86400.0))
            @test complete(-Inf) == [90000.0, 86400.0, 82800.0, 79200.0]
        end
        @test length(F̄["Decay.s"]) == 1 && isnan(F̄["Decay.s"][1][1])
        # u' = -s F u: every record lowers J.
        @test all(r -> all(<(0), r[2]), F̄["Decay.F_k"])
        r = forcing_dot_mismatch("forcing.decay.$alg", run, grad)
        @test r <= 1.0e-11
    end

    # Linearized implicit steps (spec/adjoint.md §4.2 with one stage, D166,
    # D43): their reverse step takes the operator's second-order products,
    # the forcing one too, though u' = -s F u is linear in the state; with
    # a parameter in `wrt`, hess_p; and for u' = -s F u², hess_u.
    @testset "linearized implicit step, $alg, $wrt, $model" for alg in ("BackwardEuler", "IMEXEuler"),
            wrt in (["u0", "forcing:Decay.*"], ["forcing:Decay.F_k"], ["u0", "params:Decay.dtrec", "forcing:Decay.*"]),
            model in ("data_decay.esm", "data_decay_square.esm")
        if model == "data_decay_square.esm"
            doc = toy_doc("data_decay.esm")
            prod = doc["models"]["Decay"]["equations"][2]["rhs"]["values"][1]["expr"]["args"][1]
            @test prod["op"] == "*" && last(prod["args"]) == Dict("op" => "index", "args" => Any["Decay.u", "i"])
            push!(prod["args"], Dict("op" => "index", "args" => Any["Decay.u", "i"]))
            write_toy(model, doc)
        end
        rc = decay_rc(model, alg; wrt)
        rc["schedule"]["dt"] = 900
        rc["schedule"]["implicit_solve"] = "linearized"
        alg == "IMEXEuler" && (rc["schedule"]["imex"] = Dict("implicit" => ["decay"]))
        id = "forcing.$(first(splitext(model))).$alg.linearized.$(length(wrt))"
        run, pp, dir = forcing_case(id, rc, FORCING_TSPAN)
        pj = JSON.parsefile(joinpath(dir, "plan.json"))
        @test haskey(pj["operators"]["decay"], "hess_forcing")
        @test haskey(pj["operators"]["decay"], "hess_u") == (model == "data_decay_square.esm")
        @test haskey(pj["operators"]["decay"], "hess_p") == ("params:Decay.dtrec" in wrt)
        @test !haskey(pj["operators"]["decay"], "ft_vjp_forcing")
        grad = gradient(run)
        F̄ = grad[4]
        @test first.(F̄["Decay.F_k"]) == [79200.0, 82800.0, 86400.0, 90000.0, 93600.0]
        @test all(r -> all(<(0), r[2]), F̄["Decay.F_k"])
        @test forcing_dot_mismatch(id, run, grad) <= 1.0e-11
    end

    # An operator with switching surfaces: u' = -s F u (1 + 2 [u < 0.6]) per
    # cell, a crossing each cell locates. The step that ends on the surface
    # takes its mode's shifted products (spec/methods.md §16.7, D254), the
    # forcing products too.
    @testset "switching surfaces, $alg" for alg in ("Tsit5", "Rosenbrock23")
        doc = toy_doc("data_decay.esm")
        eq = doc["models"]["Decay"]["equations"][2]["rhs"]["values"][1]
        ui = Dict("op" => "index", "args" => Any["Decay.u", "i"])
        mode = Dict("op" => "ifelse", "args" => Any[Dict("op" => "<", "args" => Any[ui, 0.6]), 3, 1])
        eq["expr"] = Dict("op" => "*", "args" => Any[mode, eq["expr"]])
        model = write_toy("data_decay_switching.esm", doc)
        run, pp, _ = forcing_case("forcing.switching.$alg", decay_rc(model, alg), FORCING_TSPAN)
        op = only(o for o in values(run.prob.operators) if o isa EarthSciIntegrator.PlannedOperator)
        sw = EarthSciIntegrator.built_switching(op)
        @test sw !== nothing
        grad = gradient(run)
        # The located steps took the shifted forcing product.
        @test sw.products["vjp_forcing"].value !== nothing
        @test forcing_dot_mismatch("forcing.switching.$alg", run, grad) <= 1.0e-11
        cmp = get(ENV, "FORCING_COMPARE_DIR", "")
        if !isempty(cmp)
            J, ū0, p̄, F̄ = grad
            out = Dict(
                "J" => J, "u0" => ū0, "p" => Dict(run.prob.pnames[i] => p̄[i] for i in run.wrt_p),
                "forcing" => Dict(n => [Dict("t" => t, "values" => v) for (t, v) in recs] for (n, recs) in F̄)
            )
            mkpath(cmp)
            write(joinpath(cmp, "julia.switching.$alg.json"), JSON.json(out; allownan = true))
            cp(joinpath(M2_PLANS, "toys", model), joinpath(cmp, model); force = true)
        end
    end

    @testset "one-record field: monthly emissions after a unit conversion" begin
        rc = Dict(
            "esm_integrator" => "0.1.0", "model" => "../toys/data_monthly.esm",
            "operators" => Dict("emis" => Dict("select" => Dict("components" => "Emis"))),
            "schedule" => Dict("leaf" => "emis", "alg" => "Tsit5", "control" => Dict("reltol" => 1.0e-8, "abstol" => 1.0e-12, "dt_scope" => "global")),
            "step" => Dict("dt" => 4320000, "hit" => ["forcing_refresh", "output"]),
            "adjoint" => Dict("functional" => Dict("sum" => "Emis.c", "over" => "final"), "wrt" => ["u0", "forcing:*"])
        )
        tspan = [1641600, 5961600]
        run, pp, _ = forcing_case("forcing.monthly", rc, tspan)
        _, ū0, _, F̄ = gradient(run)
        @test ū0 ≈ ones(3)
        (n, recs), = collect(F̄)
        # c' = E: J = Σc(t_f) gains, per unit of each month's E (as the model
        # receives it, after the conversion), the seconds the run spends in
        # that month: 20 January – 1 February, February 2016, 1 – 11 March.
        @test first.(recs) == [0.0, 2678400.0, 5184000.0]
        for ((_, v), dt) in zip(recs, (2678400.0 - 1641600.0, 5184000.0 - 2678400.0, 5961600.0 - 5184000.0))
            @test v ≈ fill(dt, 3) rtol = 1.0e-12
        end
        @test forcing_dot_mismatch("forcing.monthly", run, (0.0, ū0, Float64[], F̄)) <= 1.0e-12
    end

    @testset "inputs with different cadences, written to Zarr stores" begin
        doc = toy_doc("data_decay.esm")
        scale = deepcopy(doc["data_sources"]["Rate"])
        scale["temporal"]["frequency"] = "PT2H"
        scale["temporal"]["records_per_file"] = 12
        doc["data_sources"]["Scale"] = scale
        doc["models"]["Decay"]["variables"]["s"]["update"]["from"]["file_variable"] = "K"
        model = write_toy("data_decay_forcing_cadences.esm", doc)
        out = joinpath(M2_PLANS, "forcing.cadences.grads")
        rm(out; force = true, recursive = true)
        run, pp, dir = forcing_case("forcing.cadences", decay_rc(model, "Tsit5"; output = out), FORCING_TSPAN)
        go = JSON.parsefile(joinpath(dir, "plan.json"))["gradient_output"]
        @test sort(collect(keys(go["stores"]))) == ["Rate", "Scale"]
        @test run.gradient_output !== nothing
        g = gradient(run)
        @test isempty(g[4])
        F = EarthSciIntegrator.problem_forcing(run.prob)
        files = read_gradient_stores(go["path"], go, F)
        # The same run's gradients in memory, bit for bit.
        run.gradient_output = nothing
        grad = gradient(run)
        F̄ = grad[4]
        # Decay.s takes one record per sample, every two hours: the one in
        # effect at t₀ (22:00) and the one from 00:00.
        @test first.(F̄["Decay.s"]) == [79200.0, 86400.0]
        for n in keys(F̄)
            @test same_bits(files[n], F̄[n])
        end
        @test forcing_dot_mismatch("forcing.cadences", run, grad) <= 1.0e-11
        # An existing store is refused when the run is built.
        adj = Dict{String, Any}(k => v for (k, v) in JSON.parsefile(joinpath(M2_PLANS, "m2", "forcing.cadences.json"))["adjoint"] if k != "output")
        @test_throws ConfigError build_plan_run(dir; adjoint = adj)
    end

    @testset "reseact_mini, $fx" for fx in ("adjoint_forcing", "adjoint_forcing_rosenbrock")
        fxd = joinpath(PFIX, "reseact_mini")
        rc = JSON.parsefile(joinpath(fxd, "$fx.run.json"))
        rc["model"] = normpath(joinpath(fxd, rc["model"]))
        dir = mktempdir()
        cfg = joinpath(dir, "$fx.run.json")
        write(cfg, JSON.json(rc))
        pd = joinpath(dir, "plan")
        write_plan(plan(cfg; tspan = M4_RESEACT_TSPAN), pd)
        run, pp = build_plan_run(pd; adjoint = rc["adjoint"])
        forward!(run)
        @test run.retcode == "Success"
        grad = gradient(run)
        F̄ = grad[4]
        @test collect(keys(F̄)) == ["Mini.TS"]
        @test first.(F̄["Mini.TS"]) == [79200.0, 82800.0, 86400.0]
        @test all(r -> length(r[2]) == 24, F̄["Mini.TS"])
        # The tape records the epochs (spec/tape.md §2), and they read back.
        @test first(run.tape.epochs) == (M4_RESEACT_TSPAN[1] => Dict("Mini.TS" => [79200.0, 82800.0]))
        @test EarthSciIntegrator.read_tape(EarthSciIntegrator.tape_string(run.tape)).epochs == run.tape.epochs
        @test forcing_dot_mismatch("m4.reseact_mini.$fx", run, grad) <= 1.0e-11
        check_product_allocations(run)
        # For the comparison with Rust's.
        cmp = get(ENV, "FORCING_COMPARE_DIR", "")
        if !isempty(cmp)
            J, ū0, p̄, _ = grad
            doc = Dict(
                "J" => J, "u0" => ū0, "p" => Dict(run.prob.pnames[i] => p̄[i] for i in run.wrt_p),
                "forcing" => Dict(n => [Dict("t" => t, "values" => v) for (t, v) in recs] for (n, recs) in F̄)
            )
            mkpath(cmp)
            write(joinpath(cmp, "julia.$fx.json"), JSON.json(doc; allownan = true))
        end
    end

    # spec/adjoint.md §6.2 (D287): ic(u) = c s + g + 1e4 F_k[1] reads a scalar
    # parameter, a field and both data-fed parameters; the record of F_k in
    # effect at t₀ is read by the initial condition and the first epoch's steps.
    @testset "through the initial condition, $fx" for fx in ("auto", "fields_only")
        fxd = joinpath(PFIX, "initial_condition")
        rc = JSON.parsefile(joinpath(fxd, "$fx.run.json"))
        rc["model"] = normpath(joinpath(fxd, rc["model"]))
        dir = mktempdir()
        cfg = joinpath(dir, "$fx.run.json")
        write(cfg, JSON.json(rc))
        pd = joinpath(dir, "plan")
        write_plan(plan(cfg; tspan = FORCING_TSPAN), pd)
        run, pp = build_plan_run(pd; adjoint = rc["adjoint"])
        @test run.prob.initial !== nothing
        @test EarthSciIntegrator.starts_from_ic(run)
        forward!(run)
        @test run.retcode == "Success"
        grad = gradient(run)
        J, ū0, p̄ = grad
        pn = run.prob.pnames
        g = [findfirst(==("Decay.g[$i]"), pn) for i in 1:3]
        # ∂u₀/∂g = I: the field's gradient is the initial state's.
        @test p̄[g] ≈ ū0 rtol = 1.0e-14
        F̄ = length(grad) == 4 ? grad[4] : Dict{String, Vector{Tuple{Float64, Vector{Float64}}}}()
        if fx == "auto"
            # The record in effect at t₀ (22:00) gains 1e4 ū₀ from the initial
            # condition, on its own record-axis element (F_k[1]).
            @test first.(F̄["Decay.F_k"]) == [79200.0, 82800.0, 86400.0, 90000.0, 93600.0]
            @test forcing_dot_mismatch("ic.$fx", run, grad) <= 1.0e-11
        else
            @test length(grad) == 3
            rng = Random.MersenneTwister(7)
            δp = zeros(length(run.p))
            δp[run.wrt_p] .= direction(rng, run.p[run.wrt_p])
            δu = direction(rng, run.u0)
            δJ = ForwardDiff.partials(functional_value(run, replay(run, dual(run.u0, δu), dual(run.p, δp))...))[1]
            rhs = dot(ū0, δu) + dot(p̄[run.wrt_p], δp[run.wrt_p])
            @test abs(δJ - rhs) <= 1.0e-11 * max(abs(δJ), abs(rhs))
        end
        cmp = get(ENV, "FORCING_COMPARE_DIR", "")
        if !isempty(cmp)
            doc = Dict(
                "J" => J, "u0" => ū0, "p" => Dict(pn[i] => p̄[i] for i in run.wrt_p),
                "forcing" => Dict(n => [Dict("t" => t, "values" => v) for (t, v) in recs] for (n, recs) in F̄)
            )
            mkpath(cmp)
            write(joinpath(cmp, "julia.initial_condition.$fx.json"), JSON.json(doc; allownan = true))
        end
    end

    # Data that only an `ic` equation reads (D287): the right-hand side's `s`
    # replaced by 1, so only ic(u) = c s + g + 1e4 F_k[1] reads `s`. Its one
    # record's gradient is c ū0, the initial condition's term alone.
    @testset "data only the initial condition reads" begin
        fxd = joinpath(PFIX, "initial_condition")
        doc = JSON.parsefile(joinpath(fxd, "model.esm"))
        for src in values(doc["data_sources"])
            d, f = splitdir(src["source"]["url_template"])
            src["source"]["url_template"] = joinpath(normpath(joinpath(fxd, d)), f)
        end
        prod = doc["models"]["Decay"]["equations"][2]["rhs"]["values"][1]["expr"]["args"][1]
        @test prod["args"][1] == Dict("op" => "index", "args" => Any["Decay.s", "i"])
        prod["args"][1] = 1.0
        dir = mktempdir()
        write(joinpath(dir, "model.esm"), JSON.json(doc))
        rc = JSON.parsefile(joinpath(fxd, "auto.run.json"))
        rc["model"] = joinpath(dir, "model.esm")
        rc["adjoint"]["wrt"] = Any["u0", "params:Decay.c", "forcing:Decay.s"]
        cfg = joinpath(dir, "ic_only.run.json")
        write(cfg, JSON.json(rc))
        pd = joinpath(dir, "plan")
        write_plan(plan(cfg; tspan = FORCING_TSPAN), pd)
        run, pp = build_plan_run(pd; adjoint = rc["adjoint"])
        forward!(run)
        @test run.retcode == "Success"
        grad = gradient(run)
        J, ū0, p̄, F̄ = grad
        c = run.p[findfirst(==("Decay.c"), run.prob.pnames)]
        @test length(F̄["Decay.s"]) == 1
        @test last(only(F̄["Decay.s"])) ≈ c .* ū0 rtol = 1.0e-14
        @test forcing_dot_mismatch("ic.only", run, grad) <= 1.0e-11
        # The same run with respect to c alone: no forcing product reads s,
        # and ∂u₀/∂c is still s as the provider gives it, (1, 1.25, 1.5),
        # not its declared default 1.
        rc["adjoint"]["wrt"] = Any["u0", "params:Decay.c"]
        write(cfg, JSON.json(rc))
        pd2 = joinpath(dir, "plan_params")
        write_plan(plan(cfg; tspan = FORCING_TSPAN), pd2)
        run2, _ = build_plan_run(pd2; adjoint = rc["adjoint"])
        forward!(run2)
        @test run2.u0 == run.u0
        J2, ū02, p̄2 = gradient(run2)
        @test J2 == J && ū02 == ū0
        ic = findfirst(==("Decay.c"), run.prob.pnames)
        @test p̄2[ic] ≈ dot([1.0, 1.25, 1.5], ū0) rtol = 1.0e-14
        @test p̄2[ic] ≈ p̄[ic] rtol = 1.0e-14

        # Replace the remaining rate data in the RHS with a constant rate.
        prod["args"][2] = Dict("op" => "/", "args" => Any[1.0, "Decay.dtrec"])
        write(rc["model"], JSON.json(doc))
        for wrt in (["forcing:Decay.s"], ["params:Decay.c"])
            rc["adjoint"]["wrt"] = wrt
            write(cfg, JSON.json(rc))
            path = mktempdir()
            write_plan(plan(cfg; tspan = FORCING_TSPAN), path)
            only_ic, _ = build_plan_run(path; adjoint = rc["adjoint"])
            forward!(only_ic)
            result = gradient(only_ic)
            if startswith(only(wrt), "forcing:")
                @test last(only(result[4]["Decay.s"])) ≈ c .* result[2]
            else
                @test result[3][only(only_ic.wrt_p)] ≈ dot(result[2], [1.0, 1.25, 1.5])
            end
        end
        cmp = get(ENV, "FORCING_COMPARE_DIR", "")
        if !isempty(cmp)
            out = Dict(
                "J" => J, "u0" => ū0, "p" => Dict(run.prob.pnames[i] => p̄[i] for i in run.wrt_p),
                "forcing" => Dict(n => [Dict("t" => t, "values" => v) for (t, v) in recs] for (n, recs) in F̄)
            )
            mkpath(cmp)
            write(joinpath(cmp, "julia.initial_condition.ic_only.json"), JSON.json(out; allownan = true))
        end
    end

    # The planner fixture initial_data (D226, D287): no operator, and
    # ic(u[i]) = c s[i] g[i] with s fed by data (1, 1.25, 1.5; default 1),
    # c = 2, g = 0.5. J = Σ u(t_f) = Σ c s g, so ∂J/∂c = Σ s g = 1.875,
    # ∂J/∂g = c s and ∂J/∂s = c g, each with the provider's s, whichever
    # of them `wrt` names.
    @testset "initial_data fixture, $case" for case in ("all", "params_only", "fields_only")
        fxd = joinpath(PFIX, "initial_data")
        rc = JSON.parsefile(joinpath(fxd, "$case.run.json"))
        rc["model"] = normpath(joinpath(fxd, rc["model"]))
        dir = mktempdir()
        cfg = joinpath(dir, "$case.run.json")
        write(cfg, JSON.json(rc))
        pd = joinpath(dir, "plan")
        write_plan(plan(cfg), pd)
        run, pp = build_plan_run(pd; adjoint = rc["adjoint"])
        forward!(run)
        @test run.retcode == "Success"
        s, c, g = [1.0, 1.25, 1.5], 2.0, 0.5
        @test run.u0 ≈ c .* s .* g rtol = 1.0e-15
        grad = gradient(run)
        J, ū0, p̄ = grad
        @test J ≈ sum(c .* s .* g) rtol = 1.0e-15
        pn = run.prob.pnames
        wrt = rc["adjoint"]["wrt"]
        "params:Store.c" in wrt && @test p̄[findfirst(==("Store.c"), pn)] ≈ sum(s .* g) rtol = 1.0e-15
        if "fields:Store.g" in wrt
            @test p̄[[findfirst(==("Store.g[$i]"), pn) for i in 1:3]] ≈ c .* s rtol = 1.0e-15
        end
        if "forcing:Store.s" in wrt
            F̄ = grad[4]
            @test length(F̄["Store.s"]) == 1
            @test last(only(F̄["Store.s"])) ≈ c .* g .* ones(3) rtol = 1.0e-15
            @test forcing_dot_mismatch("initial_data.$case", run, grad) <= 1.0e-11
        end
        cmp = get(ENV, "FORCING_COMPARE_DIR", "")
        if !isempty(cmp)
            F̄ = length(grad) == 4 ? grad[4] : Dict()
            out = Dict(
                "J" => J, "u0" => ū0, "p" => Dict(pn[i] => p̄[i] for i in run.wrt_p),
                "forcing" => Dict(n => [Dict("t" => t, "values" => v) for (t, v) in recs] for (n, recs) in F̄)
            )
            mkpath(cmp)
            write(joinpath(cmp, "julia.initial_data.$case.json"), JSON.json(out; allownan = true))
        end
    end

    # The records complete as the reverse pass passes their earliest epoch
    # (spec/adjoint.md §6.3): over 46 hours of data_decay, 47 records, each
    # record is compared with the pass's time once when it completes and
    # each completion compares at most one record that is not yet complete,
    # so the comparisons are at most the records plus the completions, not
    # the unfinished records at every completion.
    @testset "records complete without rescanning the unfinished ones" begin
        rc = decay_rc("data_decay.esm", "Tsit5"; wrt = ["forcing:Decay.F_k"])
        run, pp, _ = forcing_case("forcing.decay.long", rc, [3600, 165600])
        c0, k0 = EarthSciIntegrator.forcing_completion_work()
        grad = gradient(run)
        c1, k1 = EarthSciIntegrator.forcing_completion_work()
        records = length(grad[4]["Decay.F_k"])
        @test records == 47
        @test c1 - c0 >= 46
        @test k1 - k0 <= records + (c1 - c0)
    end

    @testset "validate forcing boxes at binding" begin
        box = Dict("offset" => [1, 2], "shape" => [1, 3])
        layout = EarthSciIntegrator.forcing_box(box, [2, 5], 3, error)
        @test layout.base == 5
        @test layout.jumps == [(1, 1), (3, 4)]
        @test_throws ErrorException EarthSciIntegrator.forcing_box(box, [2, 4], 3, error)
        @test_throws ErrorException EarthSciIntegrator.forcing_box(nothing, [2, 5], 3, error)
    end

    # The boxes of forcing products (spec/plan.md §6.6, D286): operator a
    # reads Met.F at cells 3-5, b at the grid's last cells 10-12, c through a
    # wrapped index (the whole grid); the records keep the data's shape,
    # zero at the cells no operator reads (6-9).
    function box_model(; n = 12, wrapped = true)
        fxd = joinpath(PFIX, "forcing_box")
        doc = JSON.parsefile(joinpath(fxd, "model.esm"))
        for src in values(doc["data_sources"])
            d, f = splitdir(src["source"]["url_template"])
            src["source"]["url_template"] = joinpath(normpath(joinpath(fxd, d)), replace(f, "field12_" => "field$(n)_"))
        end
        doc["index_sets"]["gx"]["size"] = n
        if !wrapped
            delete!(doc["models"], "C")
            e = doc["models"]["A"]["equations"][1]["rhs"]["values"][1]["expr"]["args"][2]["args"][2]
            @test e["op"] == "+"
            doc["models"]["A"]["equations"][1]["rhs"]["values"][1]["expr"]["args"][2]["args"][2] =
                Dict("op" => "index", "args" => Any["B.b", "i"])
        end
        return doc
    end
    function box_run(case, doc; ops = ("a", "b", "c"))
        fxd = joinpath(PFIX, "forcing_box")
        dir = mktempdir()
        write(joinpath(dir, "model.esm"), JSON.json(doc))
        rc = JSON.parsefile(joinpath(fxd, "$case.run.json"))
        rc["model"] = joinpath(dir, "model.esm")
        for o in collect(keys(rc["operators"]))
            o in ops || delete!(rc["operators"], o)
        end
        filter!(o -> o in ops, rc["schedule"]["sequence"][1]["leaf"])
        cfg = joinpath(dir, "run.json")
        write(cfg, JSON.json(rc))
        pd = joinpath(dir, "plan")
        write_plan(plan(cfg; tspan = (79200.0, 90000.0)), pd)
        run, pp = build_plan_run(pd; adjoint = rc["adjoint"])
        forward!(run)
        @test run.retcode == "Success"
        return run, JSON.parsefile(joinpath(pd, "plan.json"))
    end
    @testset "boxes at the grid's edge and unbounded, $case" for case in ("tsit5", "rosenbrock")
        run, pj = box_run(case, box_model())
        want = Dict(
            "a" => Dict("offset" => [0, 2], "shape" => [2, 3]),
            "b" => Dict("offset" => [0, 9], "shape" => [2, 3]),
            "c" => Dict("offset" => [0, 0], "shape" => [2, 12]),
        )
        for (op, b) in want
            @test pj["operators"][op]["vjp_forcing"]["boxes"]["Met.F"] == b
        end
        if case == "rosenbrock"
            for (op, b) in want, kind in ("hess_forcing", "ft_vjp_forcing")
                @test pj["operators"][op][kind]["boxes"]["Met.F"] == b
            end
        end
        grad = gradient(run)
        J, ū0, p̄, F̄ = grad
        recs = F̄["Met.F"]
        @test !isempty(recs)
        for (t, v) in recs
            @test length(v) == 12
            @test all(iszero, v[6:9])
        end
        for cells in (3:5, 10:12, 1:2)
            @test any(r -> any(!iszero, r[2][cells]), recs)
        end
        @test forcing_dot_mismatch("box.$case", run, grad) <= 1.0e-11
        cmp = get(ENV, "FORCING_COMPARE_DIR", "")
        if !isempty(cmp)
            out = Dict(
                "J" => J, "u0" => ū0, "p" => Dict(run.prob.pnames[i] => p̄[i] for i in run.wrt_p),
                "forcing" => Dict(n => [Dict("t" => t, "values" => v) for (t, v) in rs] for (n, rs) in F̄)
            )
            mkpath(cmp)
            write(joinpath(cmp, "julia.forcing_box.$case.json"), JSON.json(out; allownan = true))
        end
    end
    # The elements a reverse pass adds into the records, per output, are its
    # box's (2 records x 3 cells), not the data grid's: the same on a grid of
    # 12 cells as on one of 48.
    @testset "work per call does not grow with the data grid" begin
        seen = Tuple{Int, Int}[]
        for n in (12, 48)
            run, _ = box_run("tsit5", box_model(; n, wrapped = false); ops = ("a", "b"))
            o0, e0 = EarthSciIntegrator.forcing_work()
            grad = gradient(run)
            o1, e1 = EarthSciIntegrator.forcing_work()
            outs, elems = o1 - o0, e1 - e0
            @test outs > 0
            @test elems == 6 * outs
            @test length(grad[4]["Met.F"][1][2]) == n
            push!(seen, (outs, elems))
        end
        @test seen[1] == seen[2]
    end
    # A forcing output's box is checked and laid out once, when its product
    # is bound: adding an output into the records allocates nothing, for a
    # box (operators a and b) and for the whole buffer (c).
    @testset "adding an output allocates nothing" begin
        run, _ = box_run("tsit5", box_model())
        F = EarthSciIntegrator.problem_forcing(run.prob)
        F.adjoint = EarthSciIntegrator.ForcingAdjoint(F, run.wrt_forcing)
        try
            for o in ("a", "b", "c")
                FP = run.prob.operators[o].fprod["vjp_forcing"]
                for (n, off, len, bx) in FP.outs
                    @test accumulate_allocations(F.adjoint, n, F.epochs[1], off, len, bx) == 0
                end
            end
        finally
            F.adjoint = nothing
        end
    end
end
