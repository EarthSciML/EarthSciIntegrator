# Checks beyond cases.json that this stage's code paths need: every explicit
# method's adjoint on nonlinear and block-diagonal problems, the combinator
# adjoints with explicit leaves (cases.json exercises them only with Rodas4
# leaves, which arrive in a later stage), the I and PID controllers, domain
# clipping and its adjoint, and the return codes.

xcase(id, model, schedule, step, tspan; adjoint = nothing, saveat = nothing, checks = Dict{String, Any}[]) = begin
    cfg = Dict{String, Any}("esm_integrator" => "0.1.0", "model" => model, "schedule" => schedule, "step" => step)
    adjoint === nothing || (cfg["adjoint"] = adjoint)
    c = Dict{String, Any}("id" => id, "run_config" => cfg, "tspan" => tspan, "checks" => checks)
    saveat === nothing || (c["saveat"] = saveat)
    c
end
const XGRAD = [
    Dict{String, Any}("check" => "dot_product", "rtol" => 1.0e-12),
    Dict{String, Any}("check" => "fd_gradient", "rtol" => 1.0e-6, "epsilons" => [1.0e-3, 1.0e-4, 1.0e-5]),
    Dict{String, Any}("check" => "replay"),
]
xgrad(q, over = "final", how = "sum") = Dict{String, Any}(
    "functional" => Dict{String, Any}(how => q, "over" => over),
    "wrt" => ["u0", "params:numeric"]
)

function run_xcase(c; kwargs...)
    return @testset "$(c["id"])" begin
        run = forward!(build_case(c; kwargs...); history = true)
        @test run.retcode == "Success"
        for chk in c["checks"]
            CHECKS[chk["check"]](c, run, chk)
        end
    end
end

const EXPLICIT = ["ForwardEuler", "Heun", "RK4", "BS3", "Tsit5", "WRF_RK3", "SSPRK33", "SSPRK43", "SSPRK104"]
const ADAPTIVE_EXPLICIT = ["Heun", "RK4", "BS3", "Tsit5", "SSPRK43"]

@testset "explicit methods beyond cases.json" begin
    n0 = length(OUTCOMES)
    for alg in EXPLICIT
        # Nonlinear, autonomous; gradient of the final y and of y at every output time.
        run_xcase(
            xcase(
                "x.van_der_pol.$alg.fixed", "toy:van_der_pol/nonstiff",
                Dict("leaf" => "oscillator", "alg" => alg, "dt" => 0.05), Dict("dt" => 0.5), [0, 2.0];
                adjoint = xgrad("y", "saveat"), saveat = [1.0, 2.0], checks = XGRAD
            )
        )
        # Four phase-shifted blocks for the time-dependent mean O3 gradient.
        run_xcase(
            xcase(
                "x.photostationary.$alg.fixed", "toy:photostationary_cells",
                Dict("leaf" => "photochemistry", "alg" => alg, "dt" => 10.0), Dict("dt" => 600), [0, 1200.0];
                adjoint = xgrad("O3", "final", "mean"), checks = XGRAD
            ); prob = EarthSciIntegrator.photostationary_cells(4)
        )
    end
    for alg in ADAPTIVE_EXPLICIT
        # Adaptive, with interior output times as stops inside the root leaf.
        tol = Dict("reltol" => 1.0e-7, "abstol" => 1.0e-9)
        run_xcase(
            xcase(
                "x.van_der_pol.$alg.adaptive", "toy:van_der_pol/nonstiff",
                Dict("leaf" => "oscillator", "alg" => alg, "control" => tol), Dict("dt" => 6.3), [0, 6.3];
                adjoint = xgrad("y", "saveat"), saveat = [1.0, 3.0, 6.3],
                checks = vcat(XGRAD, [Dict{String, Any}("check" => "oracle", "rtol" => 1.0e-12)])
            )
        )
    end
    for ctrl in ("I", "PID")
        run_xcase(
            xcase(
                "x.van_der_pol.Tsit5.$ctrl", "toy:van_der_pol/nonstiff",
                Dict("leaf" => "oscillator", "alg" => "Tsit5", "control" => Dict("reltol" => 1.0e-8, "abstol" => 1.0e-10, "controller" => ctrl)),
                Dict("dt" => 6.3), [0, 6.3]; saveat = [1.0, 3.0, 6.3],
                checks = [Dict{String, Any}("check" => "oracle", "rtol" => 1.0e-12), Dict{String, Any}("check" => "replay")]
            )
        )
    end
    # Combinators with explicit leaves: sequence, strang, subcycle, adaptive leaves inside.
    transport = Dict("leaf" => "transport", "alg" => "SSPRK43", "control" => Dict("reltol" => 1.0e-8, "abstol" => 1.0e-10))
    reaction = Dict("leaf" => "reaction", "alg" => "Tsit5", "control" => Dict("reltol" => 1.0e-8, "abstol" => 1.0e-10))
    for (name, node) in [
            ("lie", Dict("sequence" => [transport, reaction])), ("strang", Dict("strang" => [transport, reaction])),
            (
                "subcycle", Dict(
                    "sequence" => [
                        Dict("subcycle" => Dict("leaf" => "transport", "alg" => "SSPRK33", "dt" => "step"), "n" => 4),
                        Dict("leaf" => "reaction", "alg" => "RK4", "dt" => 2.0e-3),
                    ]
                ),
            ),
        ]
        run_xcase(
            xcase(
                "x.advection_reaction.$name", "toy:advection_reaction", node, Dict("dt" => 0.025), [0, 0.1];
                adjoint = xgrad("B"), checks = vcat(XGRAD, [Dict{String, Any}("check" => "invariant", "rtol" => 1.0e-12)])
            )
        )
    end
    # Splitting order with explicit leaves against the unsplit reference.
    for (name, node, order) in [("lie", Dict("sequence" => [transport, reaction]), 1), ("strang", Dict("strang" => [transport, reaction]), 2)]
        c = xcase(
            "advection_reaction.$name.order", "toy:advection_reaction", node, Dict("dt" => 0.05), [0, 0.5];
            checks = [
                Dict{String, Any}(
                    "check" => "order", "vary" => "macro", "dts" => [0.05, 0.025, 0.0125, 0.00625],
                    "expected" => order, "against" => "reference"
                ),
            ]
        )
        c["id"] = "advection_reaction.$name.order"       # reads that case's reference
        run_xcase(c)
    end
    # Domain clipping (forced_decay crosses zero) and its adjoint.
    run_xcase(
        xcase(
            "x.forced_decay.clip", "toy:forced_decay",
            Dict(
                "leaf" => "decay", "alg" => "SSPRK43", "control" => Dict("reltol" => 1.0e-6, "abstol" => 1.0e-8),
                "domain" => Dict("nonnegative" => "all", "on_violation" => "clip")
            ), Dict("dt" => 2), [0, 2.0];
            adjoint = xgrad("u"), checks = XGRAD
        )
    )
    # A leaf whose operators write a subset of the state: transport writes A only,
    # so its state vector is A's 64 DOFs (spec/operator-interface.md §1, §8.2),
    # and its tolerances, error norm and first step are over them (spec/methods.md
    # §7, §9). B is not part of it and stays as it was.
    tr = xcase(
        "x.advection_reaction.transport_only", "toy:advection_reaction",
        Dict("leaf" => "transport", "alg" => "Tsit5", "control" => Dict("reltol" => 1.0e-8, "abstol" => 1.0e-10)),
        Dict("dt" => 0.1), [0, 0.1]; adjoint = xgrad("A"),
        checks = vcat(XGRAD, [Dict{String, Any}("check" => "oracle", "rtol" => 1.0e-12)])
    )
    run_xcase(tr)
    let run = build_case(tr)
        @test run.root.state.dofs == collect(1:64)
        @test run.root.tol.dofs == collect(1:64) && length(run.root.tol.abstol) == 64
        forward!(run)
        @test run.u[65:128] == run.u0[65:128]
        # The same operator advancing the whole state, with the error norm
        # over all 128 DOFs, takes different steps: the leaf-sized norm is
        # what sets the step sequence above.
        l = run.root
        whole = EarthSciIntegrator.Tolerances(l.tol.reltol, fill(1.0e-10, 128))
        @test whole.dofs == collect(1:128)
        ops = EarthSciIntegrator.OperatorSum([run.prob.operators["transport"]])
        lw = EarthSciIntegrator.LeafNode(
            l.id, l.opnames, ops, l.tab, l.method, l.dt, whole, l.dt0, l.dtmin, l.dtmax,
            l.controller, l.maxiters, l.nonnegative, l.on_violation, l.bindings, l.linsolve, l.check_stages, l.ψ, l.imex, nothing
        )
        cs = EarthSciIntegrator.ControllerState(l.tab.controller)
        ub = EarthSciIntegrator.leaf_forward(lw, cs, copy(run.u0), run.p, 0.0, 0.1, "0/root", 0.1, [0.1])
        @test ub.record.retcode == "Success"
        @test ub.record.steps != [s for r in run.tape.records if r isa LeafRecord for s in r.steps]
        @test ub.u[1:64] ≈ run.u[1:64] rtol = 1.0e-6
    end
    # bind_dt: the leaf's step bound to a parameter, which gets no cotangent.
    run_xcase(
        xcase(
            "x.forced_decay.bind_dt", "toy:forced_decay",
            Dict("leaf" => "decay", "alg" => "RK4", "dt" => 0.1, "bind_dt" => Dict("omega" => "node")), Dict("dt" => 0.5), [0, 2.0];
            adjoint = xgrad("u"), checks = XGRAD
        )
    )
    # spec/methods.md §3.3: a first-same-as-last value evaluated with a
    # bind_dt "leaf" parameter is reused only by a step of the same size. Heun
    # with dt 0.3 over macro steps of 1 takes 0.3, 0.3, 0.3, 0.1; the last step
    # evaluates its first stage with ω = 0.1 (the Rust test
    # bind_dt_leaf_invalidates_first_same_as_last).
    heun_bound = xcase(
        "x.forced_decay.Heun.bind_dt_leaf", "toy:forced_decay",
        Dict("leaf" => "decay", "alg" => "Heun", "dt" => 0.3, "bind_dt" => Dict("omega" => "leaf")), Dict("dt" => 1), [0, 2.0];
        adjoint = xgrad("u"), checks = XGRAD
    )
    run_xcase(heun_bound)
    let run = forward!(build_case(heun_bound))
        k = 2.0
        u = 1.0
        for m in 0:1
            t = Float64(m)
            for i in 0:3
                h = i < 3 ? 0.3 : (m + 1) - t
                f(x, τ) = -k * x + sin(h * τ)
                k1 = f(u, t)
                k2 = f(u + h * k1, t + h)
                u = u + (h * 0.5) * k1 + (h * 0.5) * k2
                t += h
            end
        end
        @test abs(run.u[1] - u) < 1.0e-12
        # Per macro step: 3 evaluations on the first step, 2 on the two steps of
        # the same size, 3 on the shortened last one.
        @test run.nf == 2 * (3 + 2 + 2 + 3)
        @test replay(run)[1] == run.u
    end
    # Adaptive: every step size differs, and rejections retry at new sizes.
    let c = xcase(
            "x.forced_decay.Tsit5.bind_dt_leaf", "toy:forced_decay",
            Dict(
                "leaf" => "decay", "alg" => "Tsit5", "bind_dt" => Dict("omega" => "leaf"),
                "control" => Dict("reltol" => 1.0e-6, "abstol" => 1.0e-8, "dt0" => 0.5)
            ), Dict("dt" => 1), [0, 2.0];
            adjoint = xgrad("u", "saveat"), saveat = [1.0, 2.0], checks = XGRAD
        )
        run_xcase(c)
        @test forward!(build_case(c)).rejected > 0
    end
    # Clips on the tape (spec/tape.md §2): [[k, [i, ...]], ...], k the 0-based step
    # index within `steps`, i the 0-based clipped DOFs; absent when nothing clipped.
    let run = forward!(
            build_case(
                xcase(
                    "x.forced_decay.clip", "toy:forced_decay",
                    Dict(
                        "leaf" => "decay", "alg" => "SSPRK43", "control" => Dict("reltol" => 1.0e-6, "abstol" => 1.0e-8),
                        "domain" => Dict("nonnegative" => "all", "on_violation" => "clip")
                    ), Dict("dt" => 2), [0, 2.0]
                )
            ); history = true
        )
        line = first(split(EarthSciIntegrator.tape_string(run.tape), '\n'))
        d = JSON.parse(line)
        @test haskey(d, "clips") && !isempty(d["clips"])
        @test all(c -> c[2] == [0] && 0 <= c[1] < length(d["steps"]), d["clips"])
        rec = run.tape.records[1]
        @test all(k -> run.tape.records[1].steps[k + 1][1] >= 0, first.(rec.clips))
        # A run that clips nothing writes no clips key.
        r2 = forward!(
            build_case(
                xcase(
                    "x.nc", "toy:forced_decay", Dict(
                        "leaf" => "decay", "alg" => "RK4", "dt" => 0.1,
                        "domain" => Dict("nonnegative" => "all", "on_violation" => "clip")
                    ), Dict("dt" => 0.5), [0, 0.5]
                )
            ); history = true
        )
        @test !occursin("clips", EarthSciIntegrator.tape_string(r2.tape))
    end
    for o in OUTCOMES[(n0 + 1):end]
        println(rpad(o.passed ? "  pass" : "  FAIL", 7), rpad(o.case, 42), rpad(o.check, 15), o.detail)
    end
end

@testset "return codes" begin
    base(leaf) = xcase("rc", "toy:forced_decay", leaf, Dict("dt" => 2), [0, 2.0])
    clipped = run -> any(r -> r isa LeafRecord && !isempty(r.clips), run.tape.records)
    r = forward!(
        build_case(
            base(
                Dict(
                    "leaf" => "decay", "alg" => "Tsit5", "dt" => 0.1,
                    "domain" => Dict("nonnegative" => ["u"])
                )
            )
        )
    )
    @test r.retcode == "DomainViolation"
    @test occursin("root", r.failure)
    r = forward!(
        build_case(
            base(
                Dict(
                    "leaf" => "decay", "alg" => "Tsit5", "control" => Dict("reltol" => 1.0e-6, "abstol" => 1.0e-8),
                    "domain" => Dict("nonnegative" => "all")
                )
            )
        )
    )
    @test r.retcode in ("Unstable", "DtLessThanMin")
    r = forward!(
        build_case(
            base(
                Dict(
                    "leaf" => "decay", "alg" => "Tsit5", "control" => Dict(
                        "reltol" => 1.0e-6, "abstol" => 1.0e-8,
                        "dtmin" => 1.0e-3
                    ), "domain" => Dict("nonnegative" => "all")
                )
            )
        )
    )
    @test r.retcode == "DtLessThanMin"
    r = forward!(build_case(base(Dict("leaf" => "decay", "alg" => "Tsit5", "control" => Dict("reltol" => 1.0e-10, "maxiters" => 5)))))
    @test r.retcode == "MaxIters"
    r = forward!(build_case(base(Dict("leaf" => "decay", "alg" => "ForwardEuler", "dt" => 2.0))))
    @test r.retcode == "Success"
    # Explicit Euler far beyond its stability limit on stiff van der Pol: non-finite state.
    c = xcase("rc", "toy:van_der_pol/stiff", Dict("leaf" => "oscillator", "alg" => "ForwardEuler", "dt" => 0.1), Dict("dt" => 1), [0, 1.0])
    @test forward!(build_case(c)).retcode == "Unstable"
end

# Stops near the start, against OrdinaryDiffEqCore 4.19.0's Tsit5 with these
# tstops (van der Pol, nonstiff, reltol 1e-8, abstol 1e-10). With dt0 the first
# step lands on the first stop and the next proposal comes from the
# unshortened size (spec/methods.md §8.6, D61); without dt0 the automatic first
# step is capped at the first stop (§9).
@testset "proposal after a stop and the first-step cap" begin
    vdp(control, saveat) = forward!(
        build_case(
            xcase(
                "x.vdp.stops", "toy:van_der_pol/nonstiff",
                Dict("leaf" => "oscillator", "alg" => "Tsit5", "control" => control), Dict("dt" => 6.3), [0, 6.3]; saveat
            )
        )
    )
    tol = Dict{String, Any}("reltol" => 1.0e-8, "abstol" => 1.0e-10)
    for (dt0, saveat, counts, ode) in [
            (0.1, [0.002, 1.0, 3.0, 6.3], (161, 6, 1003), [1.832135188412958, 1.161899074957998]),
            (0.05, [0.01, 1.0, 3.0, 6.3], (162, 4, 997), [1.8321351883177492, 1.161899075326617]),
            (0.5, [0.02, 1.0, 3.0, 6.3], (159, 5, 985), [1.832135188369107, 1.161899075127413]),
            (nothing, [0.002, 1.0, 3.0, 6.3], (165, 3, 1011), [1.8321351883562347, 1.1618990751839322]),
            (nothing, [0.01, 1.0, 3.0, 6.3], (165, 2, 1005), [1.832135188414688, 1.1618990749463005]),
        ]
        control = dt0 === nothing ? tol : merge(tol, Dict{String, Any}("dt0" => dt0))
        run = vdp(control, saveat)
        @test run.retcode == "Success"
        @test (run.accepted, run.rejected, run.nf) == counts
        @test maximum(abs.(last(run.outputs)[2] .- ode)) < 1.0e-12
    end
    # spec/methods.md §12: a step at or below dtmin ends the leaf unless the
    # previous attempt was accepted and the step lands on a stop; the first
    # attempt of the run follows no accepted step (OrdinaryDiffEq: DtLessThanMin
    # with the stop at 1e-4, Success with 12 accepted steps with it at 0.1001).
    decay(saveat) = forward!(
        build_case(
            xcase(
                "x.decay.dtmin", "toy:forced_decay",
                Dict(
                    "leaf" => "decay", "alg" => "Tsit5",
                    "control" => Dict("reltol" => 1.0e-3, "abstol" => 1.0e-6, "dt0" => 0.1, "dtmin" => 1.0e-3)
                ),
                Dict("dt" => 2.0), [0, 2.0]; saveat
            )
        )
    )
    @test decay([1.0e-4, 2.0]).retcode == "DtLessThanMin"
    let run = decay([0.1001, 2.0])
        @test run.retcode == "Success"
        @test run.accepted == 12
    end
end

@testset "file-backed checkpoint replay" begin
    c = xcase(
        "disk", "toy:van_der_pol/nonstiff", Dict("leaf" => "oscillator", "alg" => "RK4", "dt" => 0.1),
        Dict("dt" => 0.25), [0.0, 1.0]
    )
    lean = forward!(build_case(c))
    run = forward!(build_case(c); history = true)
    original = run.checkpoints
    @test isempty(lean.tape.records) && isempty(lean.tape.index)
    @test isempty(lean.every_at)
    @test [cp.t for cp in lean.checkpoints] == [0.0, 1.0]
    @test (lean.accepted, lean.rejected, lean.nf) == (run.accepted, run.rejected, run.nf)
    @test lean.outputs == run.outputs
    @test lean.u == run.u
    mktempdir() do dir
        cd(dir) do
            mkpath("checkpoints")
            forward!(run; checkpoint_dir = "checkpoints")
        end
        saved = run.checkpoints
        @test dirname(saved.path) == joinpath(realpath(dir), "checkpoints")
        @test length(saved) == length(original) > 1
        @test [cp.u for cp in saved] == [cp.u for cp in original]
        @test_throws BoundsError saved[0]
        for k in 0:(length(saved) - 2)
            @test first(EarthSciIntegrator.rerun_macro(run, k)) == original[k + 2].u
        end
        forward!(run)
        @test run.checkpoints isa Vector
        @test saved[end].u == run.u

        # A failed attempt on an already successful run must clear its success status.
        @test_throws Union{SystemError, Base.IOError} forward!(run; checkpoint_dir = joinpath(dir, "missing"))
        @test run.retcode == "Failure"
        @test !isempty(run.failure)
        forward!(run; checkpoint_dir = dir)
        @test run.retcode == "Success"
        @test isempty(run.failure)

        # A short write must never create a readable entry in the index.
        short = IOBuffer(; maxsize = 1)
        index = EarthSciIntegrator.FileCheckpoints(saved.path, Int64[])
        @test_throws "short write to checkpoint file" EarthSciIntegrator.save_checkpoint!(index, short, first(original))
        @test isempty(index)

        adjoint = deepcopy(c)
        adjoint["run_config"]["adjoint"] = xgrad("y", "saveat")
        adjoint["saveat"] = [0.25, 0.75, 1.0]
        adj = forward!(build_case(adjoint))
        expected = gradient(adj)
        @test length(adj.checkpoints) == length(original)
        @test !isempty(adj.tape.records)
        forward!(adj; checkpoint_dir = dir)
        @test gradient(adj) == expected
    end
end

# spec/methods.md §3.3 (D263): a leaf with dt "step" that is not the schedule's
# root takes one step per invocation and evaluates no end-of-step value; the same
# leaf with a numeric dt of the macro step evaluates it once per invocation. Same
# bits; only the counts differ. The Rust counterpart is
# one_step_leaves_skip_the_end_of_step_value in tests/explicit_m1.rs.
@testset "one-step leaves skip the end-of-step value (D263)" begin
    # A power of two makes every macro interval Δ equal to H exactly.
    # At H = 0.005 the third interval is an ulp shorter than H, so the
    # numeric dt's stop step of min(dt, Δ) (§10 of spec/methods.md) matches
    # "step". The fourth interval is an ulp longer, so numeric dt keeps H
    # while "step" takes the full Δ, which can change the result's bits.
    H = 1 / 256
    oc(sch) = Dict{String, Any}(
        "esm_integrator" => "0.1.0", "model" => "toy:advection_reaction", "schedule" => sch, "step" => Dict("dt" => H)
    )
    for (alg, stages) in (("ForwardEuler", 1), ("Heun", 2), ("RK4", 4), ("Rosenbrock23", 2))
        seq(dt) = Dict(
            "sequence" => [
                Dict("leaf" => "transport", "alg" => "SSPRK33", "dt" => "step"),
                Dict("leaf" => "reaction", "alg" => alg, "dt" => dt),
            ]
        )
        one = forward!(build_run(oc(seq("step")); tspan = (0, 4H)))
        fixed = forward!(build_run(oc(seq(H)); tspan = (0, 4H)))
        @test reinterpret(UInt64, one.u) == reinterpret(UInt64, fixed.u)
        @test one.nf == 4 * (3 + stages)
        @test fixed.nf == 4 * (3 + stages + 1)
    end
    # The root leaf is given interior stops, so it keeps the value.
    root = forward!(build_run(oc(Dict("leaf" => "reaction", "alg" => "Heun", "dt" => "step")); tspan = (0, 4H)))
    @test root.nf == 4 * 3
end

@testset "scoped one-step leaves skip the end-of-step value (D263)" begin
    H = 1 / 256
    for (scope, units) in (("cell", 64), ("shard", 2))
        sch = Dict(
            "sequence" => [
                Dict("leaf" => "transport", "alg" => "SSPRK33", "dt" => "step"),
                Dict(
                    "id" => "react", "leaf" => "reaction", "alg" => "ForwardEuler", "dt" => "step",
                    "control" => Dict("dt_scope" => scope)
                ),
            ]
        )
        c = xcase("d263.$scope", "toy:advection_reaction", sch, Dict("dt" => H), [0.0, H])
        run = forward!(build_case(c; partition = Dict("shards" => Dict("react" => 2))))
        @test run.accepted == 1 + units
        @test run.nf == 3 + units
    end
end

@testset "accumulated leaves skip the end-of-step value (D263)" begin
    H = 1 / 256
    sch = Dict(
        "every" => Dict("leaf" => "decay", "alg" => "Heun", "dt" => "accumulated"),
        "period" => 2H, "phase" => H
    )
    # Check the totals through each firing and the step recorded for each invocation.
    for firings in 1:2
        c = xcase("d263.accumulated", "toy:forced_decay", sch, Dict("dt" => H), [0.0, firings * 2H])
        run = forward!(build_case(c); history = true)
        @test run.nf == 2firings
        invocations = filter(r -> r isa EarthSciIntegrator.LeafRecord, run.tape.records)
        @test length(invocations) == firings
        for (i, record) in enumerate(invocations)
            @test record.accepted == 1
            @test record.steps == [((i - 1) * 2H, 2H)]
        end
    end
end
