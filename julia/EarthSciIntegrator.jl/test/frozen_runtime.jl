# `frozen` operators on a leaf (spec/run-config.md §4.6, D145): each step
# evaluates their sum once at its start state and adds it to every stage.
# Against a hand-written RK4 loop on toy:advection_reaction, with reaction
# frozen into the transport leaf (reaction also writes B, which transport does
# not, so the leaf advances B by the frozen tendency alone). The Rust
# counterpart is rust/earthsci-integrator/tests/frozen_runtime.rs.

import EarthSciIntegrator
using EarthSciIntegrator: build_run, forward!, toy_problem, rhs!, gradient, fires_in, replay
@isdefined(REPO) || include("paths.jl")

fz_cfg(sch, dt; adjoint = nothing) = (
    c = Dict{String, Any}("esm_integrator" => "0.1.0", "model" => "toy:advection_reaction", "schedule" => sch, "step" => Dict("dt" => dt));
    adjoint === nothing || (c["adjoint"] = adjoint); c
)

@testset "frozen operators (D145)" begin
    t0, t1, dt = 0.0, 0.5, 0.005
    prob = toy_problem("toy:advection_reaction")
    run = build_run(fz_cfg(Dict("leaf" => "transport", "alg" => "RK4", "dt" => "step", "frozen" => ["reaction"]), dt); tspan = (t0, t1))
    forward!(run)
    got = run.outputs[end][2]
    tr, re, p = prob.operators["transport"], prob.operators["reaction"], prob.p
    f(op, x, t) = rhs!(op, zeros(length(x)), x, p, t)
    u = copy(prob.u0)
    for k in 0:(round(Int, (t1 - t0) / dt) - 1)
        t = t0 + k * dt
        c = f(re, u, t)
        g(x, τ) = f(tr, x, τ) .+ c
        k1 = g(u, t)
        k2 = g(u .+ (dt / 2) .* k1, t + dt / 2)
        k3 = g(u .+ (dt / 2) .* k2, t + dt / 2)
        k4 = g(u .+ dt .* k3, t + dt)
        u = u .+ (dt / 6) .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
    end
    @test maximum(abs.(got .- u)) <= 1.0e-13 * maximum(abs.(u))
    # Frozen is not the same as advancing reaction in the leaf.
    full = build_run(fz_cfg(Dict("leaf" => ["transport", "reaction"], "alg" => "RK4", "dt" => 0.0005), dt); tspan = (t0, t1))
    forward!(full)
    @test maximum(abs.(got .- full.outputs[end][2])) > 1.0e-6
    # The adjoint through a frozen leaf is refused.
    adj = Dict("functional" => Dict("sum" => "A", "over" => "final"), "wrt" => ["u0"])
    @test_throws EarthSciIntegrator.UnsupportedError build_run(
        fz_cfg(Dict("leaf" => "transport", "alg" => "RK4", "dt" => "step", "frozen" => ["reaction"]), 0.05; adjoint = adj); tspan = (0.0, 0.1)
    )
    # A frozen every entry (WRF radt): re-evaluated on steps that contain a
    # firing time and held in between.
    period = 0.02
    run = build_run(
        fz_cfg(
            Dict(
                "leaf" => "transport", "alg" => "RK4", "dt" => "step",
                "frozen" => [Dict("every" => "reaction", "period" => period, "hold" => "tendency")]
            ), dt
        ); tspan = (t0, t1)
    )
    forward!(run; history = true)
    got = run.outputs[end][2]
    u = copy(prob.u0)
    c = nothing
    for k in 0:(round(Int, (t1 - t0) / dt) - 1)
        t, tn = t0 + k * dt, t0 + (k + 1) * dt
        (c === nothing || fires_in(period, 0.0, t, tn)) && (c = f(re, u, t))
        g(x, τ) = f(tr, x, τ) .+ c
        k1 = g(u, t)
        k2 = g(u .+ (dt / 2) .* k1, t + dt / 2)
        k3 = g(u .+ (dt / 2) .* k2, t + dt / 2)
        k4 = g(u .+ dt .* k3, t + dt)
        u = u .+ (dt / 6) .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
    end
    @test maximum(abs.(got .- u)) <= 1.0e-13 * maximum(abs.(u))
    # Replay of the held run reproduces it bitwise: the held tendency carries
    # from one invocation to the next.
    _, routs, _ = replay(run)
    @test routs[end][2] == run.outputs[end][2]
    # Each checkpoint holds the held tendency, so a macro step reruns from its
    # checkpoint alone.
    @test all(k -> EarthSciIntegrator.rerun_macro(run, k)[1] == run.checkpoints[k + 2].u, 0:(length(run.checkpoints) - 2))
    # An adaptive leaf whose controller rejects an attempt that spans a firing
    # time its retry does not reach: the rejected attempt's firing is not
    # held, so the run is the replay of its own accepted steps, bitwise. The
    # Rust counterpart is frozen_every_entry_ignores_rejected_attempts.
    run = build_run(
        fz_cfg(
            Dict(
                "leaf" => "transport", "alg" => "Tsit5",
                "control" => Dict("dt0" => 0.1, "reltol" => 1.0e-4, "abstol" => 1.0e-6),
                "frozen" => [Dict("every" => "reaction", "period" => 0.05, "hold" => "tendency")]
            ), 0.5
        ); tspan = (0.0, 0.5)
    )
    forward!(run; history = true)
    @test run.rejected > 0
    _, routs, _ = replay(run)
    @test routs[end][2] == run.outputs[end][2]
end

# A planned frozen leaf (fixture assembly_inline, D144, D145, D151): pbl runs
# only frozen, so its plan has no Jacobian document and the runtime builds it
# from its right-hand side alone; with ForwardEuler a frozen operator's step
# is the same as advancing it in the leaf, so case `frozen` reproduces case
# `together`. The Rust counterpart is `planned_frozen_forward_euler_equals_together`.
@testset "planned frozen leaf without a Jacobian document (D151)" begin
    # The planner fixture tests regenerate these plans and check their bytes.
    # Use those same artifacts here to exercise the runtime without replanning.
    finals = map(("frozen", "together")) do case
        plan_dir = joinpath(PFIX, "assembly_inline", "$case.golden")
        case == "frozen" && @test !isfile(joinpath(plan_dir, "derived", "pbl.jacobian.esm"))
        run, _ = EarthSciIntegrator.build_plan_run(plan_dir)
        forward!(run)
        @test run.retcode == "Success"
        run.outputs[end][2]
    end
    @test maximum(abs.(finals[1] .- finals[2]) ./ max.(abs.(finals[2]), 1.0e-300)) <= 1.0e-14
end
