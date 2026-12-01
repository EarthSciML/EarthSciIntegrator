# `frozen` operators on a leaf (spec/run-config.md §4.6, D145): each step
# evaluates their sum once at its start state and adds it to every stage.
# Against a hand-written RK4 loop on toy:advection_reaction, with reaction
# frozen into the transport leaf (reaction also writes B, which transport does
# not, so the leaf advances B by the frozen tendency alone). The Rust
# counterpart is rust/earthsci-integrator/tests/frozen_runtime.rs.

using EarthSciIntegrator: build_run, forward!, toy_problem, rhs!, gradient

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
    @test_throws Exception begin
        r = build_run(fz_cfg(Dict("leaf" => "transport", "alg" => "RK4", "dt" => "step", "frozen" => ["reaction"]), 0.05; adjoint = adj); tspan = (0.0, 0.1))
        forward!(r)
        gradient(r)
    end
    # A frozen every entry (WRF radt): re-evaluated on steps that contain a
    # firing time and held in between.
    period = 0.02
    run = build_run(fz_cfg(Dict("leaf" => "transport", "alg" => "RK4", "dt" => "step",
        "frozen" => [Dict("every" => "reaction", "period" => period, "hold" => "tendency")]), dt); tspan = (t0, t1))
    forward!(run)
    got = run.outputs[end][2]
    u = copy(prob.u0)
    c = nothing
    for k in 0:(round(Int, (t1 - t0) / dt) - 1)
        t, tn = t0 + k * dt, t0 + (k + 1) * dt
        (c === nothing || EarthSciIntegrator.fires_in(period, 0.0, t, tn)) && (c = f(re, u, t))
        g(x, τ) = f(tr, x, τ) .+ c
        k1 = g(u, t)
        k2 = g(u .+ (dt / 2) .* k1, t + dt / 2)
        k3 = g(u .+ (dt / 2) .* k2, t + dt / 2)
        k4 = g(u .+ dt .* k3, t + dt)
        u = u .+ (dt / 6) .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
    end
    @test maximum(abs.(got .- u)) <= 1.0e-13 * maximum(abs.(u))
end
