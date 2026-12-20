# A document evaluated at the inputs of its last whole-domain evaluation, bit
# for bit, takes that evaluation's output without running its program again,
# as the Rust runtime's `Program::eval_packed` does; a change of any one input
# (the state, a scalar or array parameter, the time, a held input) evaluates
# it again. Each check below first fills the pooled workspaces' output with
# NaN: a call that ran the program gives numbers, one that took the kept
# output gives the NaN.
using EarthSciIntegrator
using JSON
using Test
@isdefined(REPO) || include("paths.jl")

poison!(d) = lock(() -> foreach(w -> fill!(w.du, NaN), d.pool), d.lock)

@testset "Document evaluations at the last inputs" begin
    ESI = EarthSciIntegrator
    model = Dict(
        "esm" => "2.6.0", "metadata" => Dict("name" => "memo"),
        "index_sets" => Dict("cell" => Dict("kind" => "interval", "size" => 2)),
        "models" => Dict(
            "M" => Dict(
                "variables" => Dict(
                    "x" => Dict("type" => "unknown", "shape" => ["cell"], "default" => [1.0, 2.0]),
                    "a" => Dict("type" => "parameter", "shape" => ["cell"], "default" => [3.0, 4.0]),
                    "k" => Dict("type" => "parameter", "default" => 2.0),
                ),
                "equations" => [
                    Dict(
                        "lhs" => Dict("op" => "D", "args" => ["M.x"], "wrt" => "t"),
                        "rhs" => Dict("op" => "+", "args" => [Dict("op" => "*", "args" => ["M.k", "M.a", "M.x"]), "t"]),
                    ),
                ],
            ),
        ),
        "solver" => Dict("time_span" => Dict("start" => 0, "end" => 1)),
    )
    config = Dict(
        "esm_integrator" => string(ESI.SPEC_VERSION), "model" => "model.esm",
        "operators" => Dict("main" => Dict("select" => Dict("components" => "M"))),
        "step" => Dict("dt" => 1), "schedule" => Dict("leaf" => "main", "alg" => "ForwardEuler", "dt" => "step"),
    )
    mktempdir() do dir
        write(joinpath(dir, "model.esm"), JSON.json(model))
        write(joinpath(dir, "run.json"), JSON.json(config))
        ESI.write_plan(ESI.plan(joinpath(dir, "run.json")), joinpath(dir, "plan"))
        run, pp = ESI.build_plan_run(joinpath(dir, "plan"); array_parameters = true)
        d = pp.prob.operators["main"].rhs
        # M.a is a run-time array parameter, read from the plan's array store.
        @test length(d.array_inputs.stored) == 1
        pi = Dict(n => i for (i, n) in enumerate(pp.prob.pnames))
        u, p = copy(run.u0), copy(run.p)
        # D(x) = k a x + t, x and a in cell order.
        f(u, p, t) = ESI.evaluate(du -> du[d.perm], d, u, p, t)
        want(x, a, k, t) = k .* a .* x .+ t
        @test f(u, p, 0.0) == want([1.0, 2.0], [3.0, 4.0], 2.0, 0.0)
        poison!(d)
        @test all(isnan, f(u, p, 0.0))          # the same inputs: not evaluated again
        u2 = [1.0, 5.0]
        poison!(d)
        @test f(u2, p, 0.0) == want(u2, [3.0, 4.0], 2.0, 0.0)
        p2 = copy(p)
        p2[pi["M.k"]] = 3.0
        poison!(d)
        @test f(u2, p2, 0.0) == want(u2, [3.0, 4.0], 3.0, 0.0)
        poison!(d)
        @test f(u2, p2, 0.5) == want(u2, [3.0, 4.0], 3.0, 0.5)
        # Only the run-time array parameter changes: a new forcing set, so the
        # document is evaluated again.
        @test ESI.set_array!(pp.arrays["M.a"], [6.0, 7.0])
        p3 = p2
        poison!(d)
        @test f(u2, p3, 0.5) == want(u2, [6.0, 7.0], 3.0, 0.5)
        poison!(d)
        @test all(isnan, f(u2, p3, 0.5))
        # -0.0 and 0.0 differ by their bits.
        @test f(u2, p3, 0.0) == want(u2, [6.0, 7.0], 3.0, 0.0)
        poison!(d)
        @test f(u2, p3, -0.0) == want(u2, [6.0, 7.0], 3.0, 0.0)
    end
end

@testset "Document evaluations at changed held inputs" begin
    ESI = EarthSciIntegrator
    run, pp = ESI.build_plan_run(joinpath(PFIX, "held_inputs", "split.golden"))
    op = pp.prob.operators["pbl"]
    d = op.rhs
    @test d.held !== nothing
    _, h = d.held
    u, p = copy(run.u0), copy(run.p)
    f(vals) = ESI.with_held_inputs() do
        task_local_storage(:esi_held_inputs)[h] = vals
        ESI.evaluate(copy, d, u, p, 0.0)
    end
    a = f([[-0.5]])
    poison!(d)
    @test all(isnan, f([[-0.5]]))
    # Only the held input changes, the state, parameters and time as before.
    poison!(d)
    b = f([[-0.25]])
    @test !any(isnan, b) && b != a
end
