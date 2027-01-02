# The M1 conformance cases (spec/toy-problems.md §2, tests/conformance/m1/cases.json).
#
# Every case whose leaves all use implemented methods runs with all its checks.
# Cases that need an unimplemented method or construct are reported as skipped
# by name (`@test_skip`). The `cross_language` check is not run here: CI compares
# the result files and tapes written to RESULTS_DIR with Rust's
# (tests/conformance/m1/compare_results.py).

using EarthSciIntegrator: Run, LeafNode, LeafRecord, MapRecord, leaf_replay, leaf_step, leaf_step_adjoint,
    macro_adjoint, replay_macro, rerun_macro, functional_value, write_tape, read_tape, tape_string, stop_rule,
    next_stop, result_json, map_jvp!, map_vjp!
using TOML

@isdefined(REPO) || include("paths.jl")
const CASES_FILE = joinpath(REPO, "tests", "conformance", "m1", "cases.json")
const REFERENCE_DIR = joinpath(REPO, "tests", "conformance", "m1", "reference")
const RESULTS_DIR = results_dir()

@testset "M1 reference generator declares its Verner dependency" begin
    deps = TOML.parsefile(joinpath(REFERENCE_DIR, "Project.toml"))["deps"]
    @test haskey(deps, "OrdinaryDiffEqVerner")
end

"""A check's outcome, printed in the summary: the measured quantity and the threshold."""
struct CheckOutcome
    case::String
    check::String
    passed::Bool
    detail::String
end
const OUTCOMES = CheckOutcome[]
const SKIPPED = Tuple{String, String}[]

function record!(case, check, passed, detail)
    push!(OUTCOMES, CheckOutcome(case, check, passed, detail))
    passed || @error "check $check of $case failed: $detail"
    return @test passed
end

maxabs(x) = maximum(abs, x; init = 0.0)
relerr(a, b) = maxabs(a .- b) / max(maxabs(b), floatmin())

function build_case(case; modify = identity, kwargs...)
    cfg = modify(deepcopy(case["run_config"]))
    return build_run(cfg; tspan = case["tspan"], saveat = get(case, "saveat", nothing), kwargs...)
end

function load_reference(id)
    path = joinpath(REFERENCE_DIR, "$id.json")
    isfile(path) || return nothing
    return JSON.parsefile(path)
end

# ---------------------------------------------------------------------------
# Checks

function check_order(case, run, chk)
    id = case["id"]
    errs = Float64[]
    dts = Float64.(chk["dts"])
    target = if chk["against"] == "exact"
        run.prob.exact(run.tspan[2])
    else
        ref = load_reference(id)
        ref === nothing && return record!(id, "order", false, "no reference result for $id")
        Float64.(ref["u"][end])
    end
    for dt in dts
        modify = if chk["vary"] == "leaf"
            cfg -> (
                for n in leaf_specs(cfg["schedule"])
                    haskey(n, "dt") && n["dt"] isa Real && (n["dt"] = dt)
                end; cfg
            )
        else
            cfg -> (cfg["step"]["dt"] = dt; cfg)
        end
        r = forward!(build_case(case; modify); history = true)
        r.retcode == "Success" || return record!(id, "order", false, "run at dt = $dt ended with $(r.retcode)")
        push!(errs, maxabs(r.u .- target))
    end
    x, y = log.(dts), log.(errs)
    slope = sum((x .- mean(x)) .* (y .- mean(y))) / sum((x .- mean(x)) .^ 2)
    return record!(
        id, "order", slope >= chk["expected"] - 0.3,
        "observed order $(round(slope; digits = 3)) (errors $(errs)), expected ≥ $(chk["expected"] - 0.3)"
    )
end

mean(x) = sum(x) / length(x)

function leaf_specs(node, acc = Any[])
    if haskey(node, "leaf")
        push!(acc, node)
    end
    for k in ("sequence", "strang")
        haskey(node, k) && foreach(c -> leaf_specs(c, acc), node[k])
    end
    haskey(node, "subcycle") && leaf_specs(node["subcycle"], acc)
    return acc
end

function check_oracle(case, run, chk)
    id = case["id"]
    sol = oracle_solve(run, ode_alg(run.root.tab.name))
    SciMLBase.successful_retcode(sol) ||
        return record!(id, "oracle", false, "OrdinaryDiffEq's solve with the imposed steps ended with $(sol.retcode)")
    err = relerr(run.u, sol.u[end])
    return record!(id, "oracle", err <= chk["rtol"], "end-state relative difference $err, rtol $(chk["rtol"])")
end

function check_invariant(case, run, chk)
    id = case["id"]
    worst = 0.0
    for inv in run.prob.invariants
        I0 = inv(run.u0)
        for (t, u) in run.outputs
            worst = max(worst, relerr(inv(u), I0))
        end
    end
    return record!(id, "invariant", worst <= chk["rtol"], "largest relative invariant drift $worst, rtol $(chk["rtol"])")
end

function check_exact_discrete(case, run, chk)
    id = case["id"]
    run.prob.name == "source_decay_map" || return record!(id, "exact_discrete", false, "no exact discrete solution for $(run.prob.name)")
    a, r = run.p
    u = run.u0[1]
    for k in 1:(length(run.bounds) - 1)
        Δ = run.bounds[k + 1] - run.bounds[k]
        u = (u + a * Δ) * exp(-r * Δ)
    end
    err = abs(run.u[1] - u) / abs(u)
    return record!(id, "exact_discrete", err <= chk["rtol"], "relative difference from the exact discrete solution $err, rtol $(chk["rtol"])")
end

function check_reference(case, run, chk)
    id = case["id"]
    ref = load_reference(id)
    ref === nothing && return record!(id, "reference", false, "no reference result for $id")
    rt = Float64.(ref["t"])
    ru = [Float64.(x) for x in ref["u"]]
    scale = [maximum(abs(ru[i][j]) for i in eachindex(ru)) for j in eachindex(ru[1])]
    worst = 0.0
    for (t, u) in run.outputs
        i = findfirst(==(t), rt)
        i === nothing && return record!(id, "reference", false, "reference has no output at t = $t")
        worst = max(worst, maximum(abs(u[j] - ru[i][j]) / max(scale[j], floatmin()) for j in eachindex(u)))
    end
    return record!(id, "reference", worst <= chk["rtol"], "largest scaled difference from the reference $worst, rtol $(chk["rtol"])")
end

"""Random direction for (u, p): normal entries scaled by each value's magnitude (1 where it is zero)."""
direction(rng, x) = [randn(rng) * (iszero(v) ? 1.0 : abs(v)) for v in x]

dual(x, dx) = [ForwardDiff.Dual{:tangent}(a, b) for (a, b) in zip(x, dx)]
partials(x) = [ForwardDiff.partials(v)[1] for v in x]

# spec/adjoint.md §7.1 (as amended in PR #9): the mismatch of the two sides
# divided by the larger of the summed magnitudes of their individual terms,
# max(Σ|λ_{n+1,i} δu_{n+1,i}|, Σ|λ_{n,i} δu_i| + Σ|p̄_k δp_k|).
function dot_mismatch(λ1, δu1, λn, δu, p̄, δp, active_params)
    # Excluded cotangents may be NaN, even where the direction is zero.
    p̄ = view(p̄, active_params)
    δp = view(δp, active_params)
    lhs = dot(λ1, δu1)
    rhs = dot(λn, δu) + dot(p̄, δp)
    scale = max(sum(abs, λ1 .* δu1), sum(abs, λn .* δu) + sum(abs, p̄ .* δp), floatmin())
    return abs(lhs - rhs) / scale
end

function update_worst_leaf_step(worst_step, worst_info, r, t)
    # Keep the first NaN and its location so the tolerance check fails on it.
    if isnan(r) ? !isnan(worst_step) : r > worst_step
        return r, "worst step at t = $t"
    end
    return worst_step, worst_info
end

@testset "dot product rejects a NaN leaf-step mismatch" begin
    worst_step, worst_info = 0.0, ""
    for (t, r) in enumerate((1.0e-13, NaN, 2.0e-13))
        worst_step, worst_info = update_worst_leaf_step(worst_step, worst_info, r, t)
    end
    worst = max(worst_step, 0.0, 0.0) # Finite macro-step and whole-run mismatches.
    @test isnan(worst)
    @test !(worst <= 1.0e-12)
end

# The parameter directions are those of `wrt` (`run.wrt_p`), as in
# `check_fd_gradient`: p̄ is the derivative with respect to those parameters,
# and an operator need not form the rest (spec/adjoint.md §7.1; a planned
# problem writes parameter documents for `wrt` only). A gridded field's
# elements are parameters like the others (D279).
function dot_product_mismatches(id, run, grad)
    rng = Random.MersenneTwister(hash(id))
    worst_step, worst_macro, nsteps = 0.0, 0.0, 0
    worst_info = ""
    P = length(run.p)
    pmask = falses(P)
    pmask[run.wrt_p] .= true
    active_params = findall(pmask)
    # Every step of a leaf's replay, `states` as `leaf_replay` keeps them.
    function check_steps(leaf, states, stops)
        for (u, t, h, pp, mask, tnew, tk1) in states
            _, isstop = stop_rule(t, h, next_stop(stops, t))
            skipped = isstop && h < eps(abs(t))
            # A switching leaf's steps record its mode's shifts after
            # the parameters (D254): constants of the step, not perturbed.
            δu, δp, λ = direction(rng, u), direction(rng, view(pp, 1:P)) .* pmask, randn(rng, length(u))
            δp = vcat(δp, zeros(length(pp) - P))
            λn, p̄ = leaf_step_adjoint(leaf, u, pp, t, h, mask, λ, skipped, tk1)
            if leaf.ψ === nothing
                u1 = skipped ? dual(u, δu) : leaf_step(leaf, dual(u, δu), dual(pp, δp), t, h, mask, tk1)
                r = dot_mismatch(λ, partials(u1), λn, δu, p̄, δp, active_params)
            else
                # The integrating leaf's step also maps to Δq, with q̄ = 1.
                u1, dq = skipped ? (dual(u, δu), 0.0) :
                    leaf_step(leaf, dual(u, δu), dual(pp, δp), t, h, mask, tk1; withq = true)
                δdq = dq isa ForwardDiff.Dual ? ForwardDiff.partials(dq)[1] : 0.0
                r = dot_mismatch(vcat(λ, 1.0), vcat(partials(u1), δdq), λn, δu, p̄, δp, active_params)
            end
            worst_step, worst_info = update_worst_leaf_step(worst_step, worst_info, r, t)
            nsteps += 1
        end
        return nothing
    end
    for k in 0:(length(run.bounds) - 2)
        trace = Any[]
        replay_macro(run, k, copy(run.checkpoints[k + 1].u), run.p; trace)
        # Every step of every leaf invocation, and every map invocation.
        for entry in trace
            if entry[1] === :leaf
                _, leaf, rec, uin, pinv, stops = entry
                states = []
                leaf_replay(leaf, uin, pinv, rec, stops; states)
                check_steps(leaf, states, stops)
            elseif entry[1] === :shards
                # Every step of every shard, over the shard's own state.
                _, leaf, _, x, bg, units, stops, traces, pnames, tspan = entry
                @assert leaf.scope.threads == 1
                EarthSciIntegrator.each_shard(leaf, leaf.scope, units, x, bg, pnames, tspan) do i, ul, _
                    check_steps(ul, traces[i], stops)
                end
            else
                _, node, rec, uin, pm, t = entry
                δu, δp, λ = direction(rng, uin), direction(rng, pm) .* pmask, randn(rng, length(uin))
                jv = zeros(length(uin))
                map_jvp!(node.op, jv, uin, pm, t, rec.dt, rec.mask, δu, δp)
                λb, p̄ = zeros(length(uin)), zeros(P)
                map_vjp!(node.op, λb, p̄, uin, pm, t, rec.dt, rec.mask, λ)
                worst_step = max(worst_step, dot_mismatch(λ, jv, λb, δu, p̄, δp, active_params))
                nsteps += 1
            end
        end
        # The whole macro step.
        u = run.checkpoints[k + 1].u
        δu, δp, λ = direction(rng, u), direction(rng, run.p) .* pmask, randn(rng, length(u))
        timefun = run.functional.over === :time
        qacc = timefun ? Ref{Any}(0.0) : nothing
        u1 = replay_macro(run, k, dual(u, δu), dual(run.p, δp); qacc)
        λn, p̄ = macro_adjoint(run, k, λ)
        p̄[run.bound_params] .= 0
        δp[run.bound_params] .= 0
        λ1, δu1 = λ, partials(u1)
        if timefun
            λ1, δu1 = vcat(λ, 1.0), vcat(δu1, qacc[] isa ForwardDiff.Dual ? ForwardDiff.partials(qacc[])[1] : 0.0)
        end
        worst_macro = max(worst_macro, dot_mismatch(λ1, δu1, λn, δu, p̄, δp, active_params))
    end
    # The whole run: the frozen-tape tangent of J against the gradient.
    δu, δp = direction(rng, run.u0), direction(rng, run.p) .* pmask
    δp[run.bound_params] .= 0
    # Evaluate the objective itself on the Dual replay, independently of the
    # reverse pass's functional weights.
    J = functional_value(run, replay(run, dual(run.u0, δu), dual(run.p, δp))...)
    δJ = ForwardDiff.partials(J)[1]
    _, ū0, p̄ = grad
    whole = dot_mismatch([1.0], [δJ], ū0, δu, p̄, δp, active_params)
    return (; worst_step, worst_macro, whole, nsteps, worst_info)
end

@testset "whole-run dot product differentiates the final O3 mean" begin
    cfg = Dict{String, Any}(
        "esm_integrator" => string(SPEC_VERSION),
        "model" => "toy:photostationary_cells",
        "schedule" => Dict("leaf" => "photochemistry", "alg" => "Tsit5", "dt" => 10.0),
        "step" => Dict("dt" => 60.0),
        "adjoint" => Dict(
            "functional" => Dict("mean" => "O3", "over" => "final"),
            "wrt" => ["u0", "params:numeric"]
        )
    )
    # Save only an earlier state. The final mean uses the end of the replay.
    prob = EarthSciIntegrator.photostationary_cells(4)
    run = forward!(build_run(cfg; prob, tspan = (0.0, 120.0), saveat = [60.0]); history = true)
    @test run.retcode == "Success"
    J, ū0, p̄ = gradient(run)
    id, rtol = "photostationary_cells.final_mean", 1.0e-12
    @test dot_product_mismatches(id, run, (J, ū0, p̄)).whole <= rtol
    # A sum seed would multiply both cotangents by the number of cells.
    n = length(run.functional.dofs)
    @test dot_product_mismatches(id, run, (J, n .* ū0, n .* p̄)).whole > rtol
end

@testset "replay charges each step's saved original matrix" begin
    E = EarthSciIntegrator
    step(original) = E.KeptStep(E.DenseLU(ones(8, 8), collect(1:8), ones(8), true, original), Any[])
    first = step(nothing)
    room = E.KeptRoom(2 * E._kept_bytes(first))
    @test E.fit_kept!(room, first) === first
    @test E.fit_kept!(room, step((ones(8, 8), false))) === nothing
    @test room.left == E._kept_bytes(first)
end

@testset "replay accounts for reserved sparse factor storage" begin
    E = EarthSciIntegrator
    n = 128
    W = E.SparseBlockJacobian{Float64}(E.BlockDiagonalStructure(n, 1), n)
    for i in 1:n
        E.addentry!(W, i, i, 1.0)
    end
    F = E.with_kept_steps(() -> E.lu_factor(W, true))
    @test F.ok && all(isempty, (F.lidx, F.uidx, F.lval, F.uval))
    fixed = sum(sizeof, (F.rs, F.perm, F.diag, F.lptr, F.uptr, F.seq, F.elim))
    room = E.KeptRoom(fixed)
    keep = E.KeptStep(F, Any[])
    if isdefined(Core, :Memory)
        @test E.fit_kept!(room, keep) === nothing
        @test E._kept_bytes(keep) >= fixed + 2n * (sizeof(Int) + sizeof(Float64))
    else
        @test E.fit_kept!(room, keep) === keep
    end
end

@testset "replay does not charge a layout the steps share" begin
    E = EarthSciIntegrator
    owned(cells) = begin
        s = E.cell_block_layout(2cells, [[2k - 1, 2k] for k in 1:cells])
        J = E.CellBlockJacobian{Float64}(s, zeros(4cells))
        F = E.lu_factor(E.form_W(J, 1.0), true)
        @test F.ok && F.s === s
        saved = F.original === nothing ? 0 : sizeof(F.original[1].data)
        return E._kept_bytes(E.KeptStep((; F, U = (ones(2cells), nothing)), Any[])), sizeof(F.F) + sizeof(F.perm) + sizeof(F.rs) + saved + 16cells
    end
    for cells in (3, 300)
        bytes, arrays = owned(cells)
        @test bytes == arrays
    end
end

@testset "restored bands use the current parameter scope or the saved copy" begin
    E = EarthSciIntegrator
    cache = E.BandCache()
    p = [1.0]
    b = (;
        op = (; cache), slots = nothing, u = [0.0], vals = [2.0], only = nothing,
        p = copy(p), pvalid = true, t = 0.0, fkey = (0, 0), held = nothing,
    )
    E.with_param_scope(p) do
        E.put_bands!(Any[b], p)
        @test cache.pscope == E.scope_of(p).id
        @test isempty(cache.p)
    end
    E.put_bands!(Any[b], p)
    @test cache.p === b.p
    @test !E._band_params_same(cache, nothing, [3.0])
end

"""
What the replay keeps for the adjoint steps changes no bit of the gradient:
with none of it, and with room for only some steps, it is `grad`.
"""
function check_kept_steps(run, grad)
    limit = EarthSciIntegrator.KEPT_STEPS_LIMIT
    whole = limit[]
    try
        for bytes in (0, 64 * length(run.u0) * sizeof(Float64))
            limit[] = bytes
            @test isequal(gradient(run), grad)
        end
    finally
        limit[] = whole
    end
    return nothing
end

function check_dot_product(case, run, chk, grad = gradient(run))
    id = case["id"]
    (; worst_step, worst_macro, whole, nsteps, worst_info) = dot_product_mismatches(id, run, grad)
    worst = max(worst_step, worst_macro, whole)
    return record!(
        id, "dot_product", worst <= chk["rtol"],
        "largest relative mismatch $worst over $nsteps steps (per step $worst_step, per macro step $worst_macro, whole run $whole; $worst_info), rtol $(chk["rtol"])"
    )
end

function check_fd_gradient(case, run, chk, grad = gradient(run))
    id = case["id"]
    rng = Random.MersenneTwister(hash(id) + 1)
    _, ū0, p̄ = grad
    # A state component that starts at zero is perturbed on the scale of its
    # largest magnitude over the run's checkpoints and outputs, not 1 (as the
    # Rust harness does): robertson's y₂ peaks near 4e-5, and a unit
    # perturbation at ε = 1e-3 leaves the stable region of the frozen steps.
    scale = [
        maximum(abs(x[j]) for x in vcat([c.u for c in run.checkpoints], [o[2] for o in run.outputs]))
            for j in eachindex(run.u0)
    ]
    u0dir = [iszero(v) && !iszero(scale[j]) ? scale[j] : v for (j, v) in enumerate(run.u0)]
    δu = run.wrt_u0 ? direction(rng, u0dir) : zeros(length(run.u0))
    δp = zeros(length(run.p))
    δp[run.wrt_p] .= direction(rng, run.p[run.wrt_p])
    # Only the parameters in wrt are differentiated: p̄ need not be formed for
    # the others (it is NaN through a leaf whose operators provide no vjp_p).
    D = dot(ū0, δu) + dot(p̄[run.wrt_p], δp[run.wrt_p])
    # Implicit stages are converged to roundoff on these replays (spec/adjoint.md
    # §7.2): the adjoint is the exact implicit-function derivative, while central
    # differences of a loosely converged Newton carry an error of order tol/ε.
    J(ε) = EarthSciIntegrator.with_tight_newton() do
        functional_value(run, replay(run, run.u0 .+ ε .* δu, run.p .+ ε .* δp)...)
    end
    errs = Float64[]
    for ε in chk["epsilons"]
        fd = (J(ε) - J(-ε)) / (2ε)
        push!(errs, abs(fd - D) / max(abs(D), floatmin()))
    end
    best = minimum(errs)
    return record!(
        id, "fd_gradient", best <= chk["rtol"],
        "relative error of central differences at ε = $(chk["epsilons"]): $errs (directional derivative $D), rtol $(chk["rtol"])"
    )
end

const REVERSEDIFF_BROKEN = Set(["Kvaerno4"])

function check_reverse_diff(case, run, chk, grad = gradient(run))
    id = case["id"]
    alg = ode_alg(run.root.tab.name)
    F = run.functional
    F.over in (:final, :time) || error("reverse_diff check implemented for final-time and time-integrated functionals")
    prob, kw = reverse_diff_problem(run)
    N = length(run.u0)
    w = F.over === :time ? vcat(zeros(N), 1.0) : EarthSciIntegrator.phi_gradient(F, N)
    # ReverseDiff tapes every scalar operation of OrdinaryDiffEq's dense LU,
    # about N³ per step, too much for photostationary_cells' 49 states over 733
    # steps. Above N³ × steps = 1e7 the same OrdinaryDiffEq solve (same
    # method, same imposed steps, same map) is differentiated in forward mode
    # with ForwardDiff instead, and the check says so.
    nsteps = sum(length(r.steps) for r in run.tape.records if r isa LeafRecord)
    too_large = length(prob.u0)^3 * nsteps > 10^7
    # ReverseDiffAdjoint through OrdinaryDiffEqSDIRK 2.9.8's Kvaerno4 returns a zero
    # gradient (van_der_pol.stiff.Kvaerno4.adaptive: exactly zero for u0 and p, where
    # ForwardDiff through the same solve and our adjoint agree to 1e-8), so the same
    # solve is differentiated in forward mode there too.
    untraceable = run.root.tab.name in REVERSEDIFF_BROKEN
    forward_mode = too_large || untraceable
    if forward_mode
        fprob, _ = oracle_problem(run; inplace = false)
        if run.root.ψ !== nothing
            ψ, f0, J0 = run.root.ψ, fprob.f.f, fprob.f.jac
            faug(x, p, t) = (u = x[1:(end - 1)]; vcat(f0(u, p, t), ψ(u)))
            jaug = function (x, p, t)
                Ju = J0(x[1:N], p, t)
                J = zeros(eltype(Ju), N + 1, N + 1)
                J[1:N, 1:N] .= Ju
                J[N + 1, 1:N] .= ψ.w
                return J
            end
            fprob = remake(
                fprob; f = SciMLBase.ODEFunction{false}(faug; jac = jaug, tgrad = FtOf(run.root.ops, true)),
                u0 = vcat(fprob.u0, 0.0)
            )
        end
        M = length(fprob.u0)
        lossx = x -> dot(w, solve(remake(fprob; u0 = x[1:M], p = x[(M + 1):end]), alg; kw...).u[end])
        gx = ForwardDiff.gradient(lossx, vcat(fprob.u0, run.p))
        gu, gp = gx[1:N], gx[(M + 1):end]
    else
        loss = function (u0, p)
            sol = solve(remake(prob; u0, p), alg; sensealg = ReverseDiffAdjoint(), kw...)
            return dot(w, sol.u[end])
        end
        gu, gp = Zygote.gradient(loss, copy(prob.u0), copy(run.p))
        gu = gu[1:N]
    end
    _, ū0, p̄ = grad
    eu = run.wrt_u0 ? relerr(ū0, gu) : 0.0
    ep = isempty(run.wrt_p) ? 0.0 : relerr(p̄[run.wrt_p], gp[run.wrt_p])
    err = max(eu, ep)
    how = too_large ? "ForwardDiff through the same OrdinaryDiffEq solve (too large for ReverseDiffAdjoint's tape)" :
        untraceable ? "ForwardDiff through the same OrdinaryDiffEq solve (ReverseDiffAdjoint returns a zero gradient through OrdinaryDiffEq's $(run.root.tab.name))" :
        "ReverseDiffAdjoint"
    return record!(
        id, "reverse_diff", err <= chk["rtol"],
        "relative difference from $how: u0 $eu, p $ep; rtol $(chk["rtol"])"
    )
end

bitwise_equal(a, b) = length(a) == length(b) && all(i -> reinterpret(UInt64, Float64(a[i])) == reinterpret(UInt64, Float64(b[i])), eachindex(a))

function steps_equal(t1, t2)
    r1 = [r for r in t1.records if r isa LeafRecord]
    r2 = [r for r in t2.records if r isa LeafRecord]
    length(r1) == length(r2) || return false
    for (a, b) in zip(r1, r2)
        (a.path == b.path && a.accepted == b.accepted && a.rejected == b.rejected && length(a.steps) == length(b.steps)) || return false
        all(bitwise_equal(collect(x), collect(y)) for (x, y) in zip(a.steps, b.steps)) || return false
    end
    return true
end

function check_replay(case, run, chk)
    id = case["id"]
    problems = String[]
    # 1. Replay from the start with the tape: end state bitwise.
    u, _, q = replay(run)
    bitwise_equal(u, run.u) || push!(problems, "replayed end state differs (max |Δ| = $(maxabs(u .- run.u)))")
    q === nothing || bitwise_equal([q], [run.q]) || push!(problems, "replayed integrated functional differs ($q, $(run.q))")
    # 2. Every macro step replayed from its checkpoint lands bitwise on the next one,
    #    and every replayed step ends where the tape's next step starts.
    for k in 0:(length(run.bounds) - 2)
        trace = Any[]
        uk = replay_macro(run, k, copy(run.checkpoints[k + 1].u), run.p; trace)
        bitwise_equal(uk, run.checkpoints[k + 2].u) || push!(problems, "macro step $k: replay differs from checkpoint $(k + 1)")
        for entry in trace
            entry[1] === :leaf || continue
            _, leaf, rec, uin, pinv, stops = entry
            states = []
            leaf_replay(leaf, uin, pinv, rec, stops; states)
            ends = [s[6] for s in states]
            starts = [s[2] for s in states]
            bitwise_equal(ends[1:(end - 1)], starts[2:end]) || push!(problems, "$(rec.path): step end times do not chain")
            isempty(ends) || ends[end] == last(stops) || push!(problems, "$(rec.path): last step does not end at the interval end")
        end
        # 3. Re-running the macro step with the controllers on (restored from the
        #    checkpoint) reproduces the steps, the end state and the controller state.
        ur, tape_r, ctrls = rerun_macro(run, k)
        bitwise_equal(ur, run.checkpoints[k + 2].u) || push!(problems, "macro step $k: rerun with controller differs")
        sub = EarthSciIntegrator.Tape()
        for r in run.tape.records
            startswith(r.path, "$k/") && push!(sub, r)
        end
        steps_equal(sub, tape_r) || push!(problems, "macro step $k: rerun took different steps")
        all(ctrls[id] == run.checkpoints[k + 2].controllers[id] for id in keys(ctrls)) ||
            push!(problems, "macro step $k: controller state differs from checkpoint $(k + 1)")
    end
    # 4. The JSON Lines tape reads back bitwise and replays to the same end state.
    s = tape_string(run.tape)
    t2 = read_tape(s)
    tape_string(t2) == s || push!(problems, "tape does not round-trip through JSON Lines")
    u2, _ = replay(run; tape = t2)
    bitwise_equal(u2, run.u) || push!(problems, "replay from the serialized tape differs")
    return record!(id, "replay", isempty(problems), isempty(problems) ? "bitwise ($(run.accepted) accepted steps)" : join(problems, "; "))
end

# ---------------------------------------------------------------------------

const CHECKS = Dict(
    "order" => check_order, "oracle" => check_oracle, "invariant" => check_invariant,
    "exact_discrete" => check_exact_discrete, "reference" => check_reference, "dot_product" => check_dot_product,
    "fd_gradient" => check_fd_gradient, "reverse_diff" => check_reverse_diff, "replay" => check_replay,
)

function run_case(case)
    id = case["id"]
    run = try
        build_case(case)
    catch e
        e isa UnsupportedError || rethrow()
        push!(SKIPPED, (id, e.msg))
        @testset "$id (skipped)" begin
            @test_skip "needs: $(e.msg)" == ""
        end
        return
    end
    return @testset "$id" begin
        forward!(run; history = true)
        @test run.retcode == "Success"
        run.retcode == "Success" || return
        grad = run.functional === nothing ? nothing : gradient(run)
        grad === nothing || check_kept_steps(run, grad)
        mkpath(RESULTS_DIR)
        write(joinpath(RESULTS_DIR, "$id.json"), result_json(id, run; gradient = grad))
        open(io -> write_tape(io, run.tape), joinpath(RESULTS_DIR, "$id.tape.jsonl"), "w")
        for chk in case["checks"]
            name = chk["check"]
            name == "cross_language" && continue  # compared in CI, see the header
            @testset "$name" begin
                check = CHECKS[name]
                if name in ("dot_product", "fd_gradient", "reverse_diff")
                    check(case, run, chk, grad)
                else
                    check(case, run, chk)
                end
            end
        end
    end
end

@testset "M1 conformance cases" begin
    cases = JSON.parsefile(CASES_FILE)["cases"]
    @test length(cases) == 51
    @test JSON.parsefile(CASES_FILE)["esm_integrator"] == string(SPEC_VERSION)
    # EARTHSCIINTEGRATOR_CASES, a regular expression, runs only the matching
    # cases (for development; CI runs them all).
    only = get(ENV, "EARTHSCIINTEGRATOR_CASES", "")
    for case in cases
        isempty(only) || occursin(Regex(only), case["id"]) || continue
        run_case(case)
    end
    ran = unique(o.case for o in OUTCOMES)
    println(
        "\nM1 conformance: $(length(ran)) cases run, $(length(SKIPPED)) skipped, ",
        count(o -> o.passed, OUTCOMES), "/", length(OUTCOMES), " checks passed (cross_language is compared in CI)"
    )
    for o in OUTCOMES
        println(rpad(o.passed ? "  pass" : "  FAIL", 7), rpad(o.case, 42), rpad(o.check, 15), o.detail)
    end
    println("Skipped cases:")
    for (id, why) in SKIPPED
        println("  ", rpad(id, 46), why)
    end
end

"""Validate result files against spec/schemas/result.schema.json with python3's jsonschema, or skip when it is absent."""
function validate_result_files(files)
    @test !isempty(files)
    validator = """
    import json, sys
    from jsonschema import Draft202012Validator
    schema = json.load(open(sys.argv[1]))
    bad = 0
    for path in sys.argv[2:]:
        errs = list(Draft202012Validator(schema).iter_errors(json.load(open(path))))
        if errs:
            bad += 1
            print(path, errs[0].message)
    sys.exit(1 if bad else 0)
    """
    python = Sys.which("python3")
    has_jsonschema = python !== nothing && success(`$python -c "import jsonschema"`)
    return if has_jsonschema
        schema = joinpath(REPO, "spec", "schemas", "result.schema.json")
        @test success(pipeline(`$python -c $validator $schema $files`; stdout, stderr))
    else
        @test_skip "python3 with jsonschema not available" == ""
    end
end

@testset "result files validate against result.schema.json" begin
    validate_result_files(filter(f -> endswith(f, ".json"), readdir(RESULTS_DIR; join = true)))
end
