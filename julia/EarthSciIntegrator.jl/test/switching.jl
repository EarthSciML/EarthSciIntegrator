# Switching surfaces of `ifelse` predicates (spec/methods.md §16) on the toy
# problems of spec/toy-problems.md §1.12, as
# rust/earthsci-integrator/tests/switching.rs tests them: issue #81's sliding
# mode, its control that crosses once, and a trajectory that leaves the
# surface it slides on.

using EarthSciIntegrator
using ForwardDiff
using Test
using JSON
@isdefined(REPO) || include("paths.jl")

const SW = EarthSciIntegrator

"""`x` at each output time of the case's run config with its method replaced by `alg`, the run, and its replay's outputs."""
_switch_run(case, alg) = ((xs, run, routs) = _switch_cells(case, alg); ([(t, x[1]) for (t, x) in xs], run, routs))

"""The plan of the case's run config with its method replaced by `alg` and `edit!` applied (a `model_json` it sets is written as the model)."""
function _switch_plan(case, alg, edit! = identity)
    src = joinpath(CONF, "switching", "$case.TRBDF2.run.json")
    rc = JSON.parsefile(src)
    rc["schedule"]["alg"] = alg
    rc["model"] = normpath(joinpath(CONF, "switching", rc["model"]))
    dir = mktempdir()
    edit!(rc)
    if haskey(rc, "model_json")
        write(joinpath(dir, "model.esm"), JSON.json(pop!(rc, "model_json")))
        rc["model"] = joinpath(dir, "model.esm")
    end
    rcp = joinpath(dir, "run.json")
    write(rcp, JSON.json(rc))
    out = joinpath(dir, "plan")
    SW.write_plan(SW.plan(rcp), out)
    return out
end

"""Every cell of `x` at each output time, as [`_switch_run`](@ref); with `edit!` applied to the run config, `tag` naming the variant."""
function _switch_cells(case, alg, tag = "", edit! = identity)
    out = _switch_plan(case, alg, edit!)
    run, pp = SW.build_plan_run(out; saveat = collect(0.0:5.0:200.0))
    SW.forward!(run; history = true)
    js = SW.layout_dofs(pp, ["M.x"])
    xs = [(t, u[js]) for (t, u) in run.outputs]
    # The outputs bit for bit, one line per output, for comparing with the
    # Rust implementation's (rust/earthsci-integrator/tests/switching.rs).
    dump = get(ENV, "SWITCHING_DUMP", "")
    if !isempty(dump)
        open(dump, "a") do io
            for (t, x) in xs
                println(io, case, tag, " ", alg, " ", t, " ", join((string(reinterpret(UInt64, v); base = 16, pad = 16) for v in x), " "))
            end
        end
    end
    _, routs, _ = SW.replay(run)
    return xs, run, routs
end

_at(xs, t) = only(x for (s, x) in xs if s == t)

"""The exact solutions (spec/toy-problems.md §1.12)."""
function _exact(case, t)
    a, xc = 0.01, 1.0
    t <= 100 && return a * t
    case == "slide" && return xc
    case == "cross" && return xc + 10a * (t - 100)
    t <= 150 && return xc
    return xc + 1.0e-4 * (t - 150) * (t - 150) / 2
end

# The replay's outputs (which leave out the run's start) are the forward run's, bitwise.
function _bitwise(rep, fwd)
    fwd = [o for o in fwd if o[1] > first(fwd)[1]]
    return length(rep) == length(fwd) && all(i -> rep[i][1] === fwd[i][1] && SW.bitwise_same(rep[i][2], fwd[i][2]), eachindex(rep))
end

# Methods that integrate a sliding mode; a Rosenbrock method locates crossings
# but refuses to slide (spec/methods.md §16.5). BackwardEuler slides too, but
# accepts the first step of every invocation untested (spec/methods.md §5.5),
# so it is left out of the accuracy checks.
const _SW_METHODS = ("TRBDF2", "Kvaerno4", "Tsit5")

mutable struct SimultaneousSwitches <: SW.AbstractOperator
    n::Int
    probes::Int
    fields::Int
end
SW.switches(op::SimultaneousSwitches) = collect(1:op.n)
SW.switch_zero_sides(op::SimultaneousSwitches) = [i => Int8(-1) for i in 1:op.n]
SW.switch_state_free(op::SimultaneousSwitches) = [i => true for i in 1:op.n]
function SW.switching!(op::SimultaneousSwitches, out, u, p, t)
    op.probes += 1
    return fill!(out, t - 0.5)
end
function SW.eval_rhs!(out, op::SimultaneousSwitches, u, p, t)
    op.fields += 1
    return fill!(out, 0.0)
end

@testset "switching surfaces (spec/methods.md §16)" begin
    @testset "documents" begin
        doc = JSON.parsefile(joinpath(CONF, "toys", "switch_slide.esm"))
        # A document's own models, as a derived document names them.
        rhs = Dict{String, Any}(
            "models" => Dict{String, Any}(
                "M" => Dict{String, Any}(
                    "variables" => doc["models"]["M"]["variables"],
                    "equations" => Any[
                        Dict{String, Any}(
                            "lhs" => Dict{String, Any}("op" => "D", "args" => Any["M.x"], "wrt" => "t"),
                            "rhs" => Dict{String, Any}(
                                "op" => "ifelse", "args" => Any[
                                    Dict{String, Any}("op" => "<", "args" => Any["M.x", "M.x_c"]),
                                    "M.a",
                                    Dict{String, Any}(
                                        "op" => "ifelse", "args" => Any[
                                            Dict{String, Any}("op" => ">", "args" => Any["M.x_c", "M.x"]), 1, 2,
                                        ]
                                    ),
                                ]
                            ),
                        ),
                    ],
                )
            )
        )
        found = SW.discover(rhs)
        # `M.x_c > M.x` is the surface of `M.x < M.x_c`; `M.a` is a parameter.
        @test length(found) == 1 && found[1].a == "M.x" && found[1].b == "M.x_c"
        # `M.x < M.x_c` is true where g = 0 is not: its zero side is +1 (D180).
        @test found[1].zero == 1
        sh = SW.with_shifts(rhs, [1 => found[1]])
        e = sh["models"]["M"]["equations"][1]["rhs"]
        @test e["args"][1]["args"][2] == Dict("op" => "+", "args" => Any["M.x_c", "SwitchingEval.shift_1"])
        @test e["args"][3]["args"][1]["args"][2] == Dict("op" => "-", "args" => Any["M.x", "SwitchingEval.shift_1"])
        @test sh["models"]["SwitchingEval"]["variables"]["shift_1"]["type"] == "unknown"
        g = SW.switching_document(rhs, [1 => found[1]])
        @test g["models"]["M"]["equations"][1]["rhs"] == 0.0
        @test g["models"]["SwitchingEval"]["equations"][1]["rhs"] == Dict("op" => "-", "args" => Any["M.x", "M.x_c"])
    end

    @testset "the zero side of a site is its first comparison's (D180)" begin
        cmp(op, a, b) = Dict{String, Any}("op" => op, "args" => Any[a, b])
        eq(x, c) = Dict{String, Any}(
            "lhs" => Dict{String, Any}("op" => "D", "args" => Any[x], "wrt" => "t"),
            "rhs" => Dict{String, Any}("op" => "ifelse", "args" => Any[c, 1.0, 0.0]),
        )
        var = Dict{String, Any}("type" => "unknown", "default" => 0.0)
        still(x) = Dict{String, Any}("lhs" => Dict{String, Any}("op" => "D", "args" => Any[x], "wrt" => "t"), "rhs" => 0.0)
        rhs = Dict{String, Any}(
            "models" => Dict{String, Any}(
                "M" => Dict{String, Any}(
                    "variables" => Dict{String, Any}(v => var for v in ("s", "q", "c", "d", "e", "f", "h")),
                    "equations" => Any[
                        # `M.s` and `M.q` are states that stay 0.
                        still("M.s"), still("M.q"),
                        eq("M.c", cmp(">", "M.s", 0.0)), eq("M.d", cmp(">=", "M.q", 0.0)),
                        eq("M.e", cmp("<", 0.0, "M.s")), eq("M.f", cmp(">=", "M.s", 0.0)),
                        eq("M.h", cmp("<=", "M.h", 1.0)),
                    ],
                )
            )
        )
        found = SW.discover(rhs)
        # `0 < M.s` and `M.s >= 0` are cells of the site of `M.s > 0`.
        @test [(s.a, s.zero) for s in found] == [("M.s", -1), ("M.q", 1), ("M.h", -1)]
        @test [SW.zero_side(op) for op in (">", "<=", ">=", "<")] == [-1, -1, 1, 1]
    end

    @testset "a site reads a state or is a function of t and data alone (D266)" begin
        cmp(op, a, b) = Dict{String, Any}("op" => op, "args" => Any[a, b])
        mul(a, b) = Dict{String, Any}("op" => "*", "args" => Any[a, b])
        eq(x, c) = Dict{String, Any}(
            "lhs" => Dict{String, Any}("op" => "D", "args" => Any[x], "wrt" => "t"),
            "rhs" => Dict{String, Any}("op" => "ifelse", "args" => Any[c, 1.0, 0.0]),
        )
        var(ty) = Dict{String, Any}("type" => ty, "default" => 0.0)
        rhs = Dict{String, Any}(
            "models" => Dict{String, Any}(
                "M" => Dict{String, Any}(
                    "variables" => merge(
                        Dict{String, Any}(v => var("unknown") for v in ("s", "o", "r", "a", "b", "c", "d", "e", "f", "g", "u")),
                        Dict{String, Any}("k" => var("parameter")),
                    ),
                    "equations" => Any[
                        Dict{String, Any}(
                            "lhs" => Dict{String, Any}("op" => "D", "args" => Any["M.s"], "wrt" => "t"), "rhs" => 1.0
                        ),
                        # `M.o` is fed by a parameter and `t`, `M.r` by a state.
                        Dict{String, Any}("lhs" => "M.o", "rhs" => mul("M.k", "t")),
                        Dict{String, Any}("lhs" => "M.r", "rhs" => mul("M.s", "t")),
                        eq("M.a", cmp(">", "M.o", 0.0)),
                        eq("M.b", cmp(">=", "t", 1.0)),
                        eq("M.c", cmp("<", "M.k", "t")),
                        eq("M.d", cmp(">", "M.r", 0.0)),
                        eq("M.e", cmp(">", "M.s", "M.o")),
                        # `M.u` is declared, not a parameter, and has no
                        # equation: it is taken to be a state.
                        eq("M.f", cmp(">", Dict{String, Any}("op" => "+", "args" => Any["M.u", "t"]), 0.0)),
                    ],
                )
            )
        )
        found = SW.discover(rhs)
        @test [(s.a, s.state_free) for s in found] ==
            [("M.o", true), ("t", true), ("M.k", true), ("M.r", false), ("M.s", false), (Dict("op" => "+", "args" => Any["M.u", "t"]), false)]
    end

    @testset "shared observed dependencies are classified once" begin
        expr(op, args...) = Dict("op" => op, "args" => collect(Any, args))
        array = Dict("type" => "unknown", "shape" => ["cell"])
        vars = Dict("q0" => array)
        eqs = [Dict{String, Any}("lhs" => "M.q0", "rhs" => "t")]
        for i in 1:35
            vars["q$i"] = array
            prev = "M.q$(i - 1)"
            push!(eqs, Dict("lhs" => "M.q$i", "rhs" => expr("+", prev, prev)))
        end
        for i in 0:1
            vars["x$i"] = array
            operand = expr("+", "t", expr("index", "M.q35", "i"))
            faq = Dict(
                "op" => "faq", "args" => [], "output_idx" => ["i"], "ranges" => Dict("i" => [1, 2]),
                "expr" => expr("ifelse", expr(">", operand, i), 1, 0)
            )
            push!(eqs, Dict("lhs" => merge(expr("D", "M.x$i"), Dict("wrt" => "t")), "rhs" => faq))
        end
        sites = SW.discover(Dict("models" => Dict("M" => Dict("variables" => vars, "equations" => eqs))))
        @test length(sites) == 2 && all(s -> SW.site_cells(s) == 2 && s.state_free, sites)
    end

    @testset "a surface that reads no state is decided without fields (D266)" begin
        out = _switch_plan("state_free", "TRBDF2")
        function go(on)
            SW._STATE_FREE_RATES[] = on
            try
                run, pp = SW.build_plan_run(out)
                profile_reset!()
                profile_enable!()
                try
                    SW.forward!(run; history = true)
                finally
                    profile_enable!(false)
                end
                r = profile_report()
                _, routs, _ = SW.replay(run)
                n = sum(d["evaluations"] for d in r["documents"] if endswith(d["document"], ".rhs"); init = 0)
                return run, pp, n, _bitwise(routs, run.outputs)
            finally
                SW._STATE_FREE_RATES[] = true
            end
        end
        fast, pp, nfast, same = go(true)
        slow, _, nslow, sslow = go(false)
        @test same && sslow
        # The same decisions, so the same steps and states, bit for bit.
        @test length(fast.outputs) == length(slow.outputs) &&
            all(i -> fast.outputs[i][1] === slow.outputs[i][1] && SW.bitwise_same(fast.outputs[i][2], slow.outputs[i][2]), eachindex(fast.outputs))
        # 41 surfaces start at g = 0 in the first invocation, decided in at
        # least two passes, and 39 in the second; only `M.s > 0` needs the
        # fields, two per pass. Another 40 surfaces cross inside the first invocation.
        @test nslow - nfast >= 2 * (2 * 40 + 39 + 40)
        u = fast.outputs[end][2]
        x = u[SW.layout_dofs(pp, ["M.x"])]
        @test x ≈ [(i == 3 ? 2.0 : -2.0) + 2.0 - 0.375 / (i == 3 ? 1.5 : i == 7 ? 0.5 : 1.0) for i in 1:40] atol = 1.0e-9
        @test u[SW.layout_dofs(pp, ["M.s", "M.z"])] ≈ [2.0, 5.0] atol = 1.0e-9
    end

    @testset "simultaneous crossings share one working mode" begin
        n = 4096
        op = SimultaneousSwitches(n, 0, 0)
        sw = SW.SwitchState(op, 0, true)
        u = p = Float64[]
        SW.sw_start!(sw, u, p, 0.5)
        # One initial g and two probes shared across both passes.
        @test (op.probes, op.fields) == (3, 0)
        @test all(==(1), sw.mode.side)
        SW.sw_start!(sw, u, p, 0.0)
        before = sw.mode
        start, stop = SW.monitors(sw, u, p, 0.0), SW.monitors(sw, u, p, 1.0)
        SW.sw_after!(sw, start, stop, u, p, 1.0) # warm up before measuring
        sw.mode = before
        op.probes = op.fields = 0
        # Copying an n-byte side vector for each slot alone would use n² bytes.
        @test (@allocated SW.sw_after!(sw, start, stop, u, p, 1.0)) < n^2 ÷ 2
        # One ending g and two probes shared across all slots.
        @test (op.probes, op.fields) == (3, 0)
        @test all(==(-1), before.side) && all(==(1), sw.mode.side)
    end

    @testset "a comparison exactly at 0 starts on its side as written (issue #136, D180)" begin
        fix = joinpath(CONF, "plans", "fixtures", "zero_side")
        function ends(case, alg = nothing)
            rc = JSON.parsefile(joinpath(fix, "$case.run.json"))
            rc["model"] = joinpath(fix, "model.esm")
            if alg !== nothing
                rc["schedule"]["alg"] = alg
                alg == "Tsit5" || (rc["schedule"]["jacobian"] = "symbolic"; rc["schedule"]["linsolve"] = "dense_lu")
            end
            dir = mktempdir()
            rcp = joinpath(dir, "run.json")
            write(rcp, JSON.json(rc))
            out = joinpath(dir, "plan")
            SW.write_plan(SW.plan(rcp), out)
            run, pp = SW.build_plan_run(out)
            SW.forward!(run; history = true)
            _, routs, _ = SW.replay(run)
            x = run.outputs[end][2][SW.layout_dofs(pp, ["M.c", "M.d", "M.e", "M.f"])]
            return x, _bitwise(routs, run.outputs)
        end
        # A fixed-step leaf locates no surfaces: every comparison as written.
        x, _ = ends("forward_euler")
        @test x ≈ [1.0, 2.0, 1.0, 2.0] atol = 1.0e-12
        # `M.s >= 0` is a cell of the site of `M.s > 0`, held on its side.
        for alg in ("Tsit5", "TRBDF2", "Kvaerno4", "Rodas4", "BackwardEuler")
            x, same = ends("tsit5", alg)
            @test x ≈ [1.0, 2.0, 1.0, 1.0] atol = 1.0e-12
            @test same
        end
    end

    @testset "the outgoing modes settle before checking startup sliding" begin
        out = _switch_plan(
            "slide", "Rodas4", rc -> begin
                rc["model"] = joinpath(CONF, "toys", "switch_zero_start.esm")
                rc["operators"]["f"] = Dict("select" => Dict("components" => "F"))
                rc["schedule"]["frozen"] = ["f"]
                rc["step"]["dt"] = 1
            end
        )
        run, pp = SW.build_plan_run(out)
        SW.forward!(run; history = true)
        _, routs, _ = SW.replay(run)
        names = ["M.x", "M.y", "M.c", "M.n", "F.d"]
        u = run.outputs[end][2][SW.layout_dofs(pp, names)]
        # The outgoing y mode makes x cross rather than slide. The active
        # comparison of s wins over the frozen one. NaN keeps its old side.
        @test u ≈ [2.0, 2.0, 0.0, 2.0, 2.0] atol = 1.0e-12
        @test _bitwise(routs, run.outputs)
    end

    @testset "issue #81 slides" begin
        for alg in (_SW_METHODS..., "BackwardEuler")
            xs, run, routs = _switch_run("slide", alg)
            # Issue #81's checks.
            @test isapprox(_at(xs, 50.0), 0.5; rtol = 1.0e-6)
            @test isapprox(_at(xs, 200.0), 1.0; atol = 1.0e-3)
            # The sliding solution stays on the surface (spec/toy-problems.md
            # §1.12: BackwardEuler has the issue's checks only).
            if alg in _SW_METHODS
                for t in (100.0, 150.0, 200.0)
                    @test abs(_at(xs, t) - 1.0) <= 1.0e-8
                end
            end
            @test _bitwise(routs, run.outputs)
        end
    end

    @testset "the control crosses once" begin
        for alg in _SW_METHODS
            xs, run, routs = _switch_run("cross", alg)
            for (t, x) in xs
                @test abs(x - _exact("cross", t)) <= 1.0e-7 * max(_exact("cross", t), 1.0)
            end
            @test _bitwise(routs, run.outputs)
        end
    end

    @testset "the trajectory leaves the surface" begin
        for alg in _SW_METHODS
            xs, run, routs = _switch_run("leave", alg)
            for (t, x) in xs
                @test abs(x - _exact("leave", t)) <= 1.0e-7 * max(_exact("leave", t), 1.0)
            end
            @test _bitwise(routs, run.outputs)
        end
    end

    @testset "a Rosenbrock leaf crosses and refuses to slide" begin
        xs, run, routs = _switch_run("cross", "Rodas4")
        for (t, x) in xs
            @test abs(x - _exact("cross", t)) <= 1.0e-7 * max(_exact("cross", t), 1.0)
        end
        @test _bitwise(routs, run.outputs)
        err = try
            _switch_run("slide", "Rodas4")
            nothing
        catch e
            e
        end
        @test err isa SW.UnsupportedError && occursin("sliding mode", err.msg) && occursin("Rosenbrock", err.msg)
    end

    @testset "one surface per cell: cells slide, cross and leave" begin
        # The exact solution of cell `c` of switch_cells (spec/toy-problems.md §1.13).
        exact(c, t) = c == 1 ? (t <= 100 ? 0.01t : 1.0) :
            c == 2 ? (t <= 125 ? 0.008t : 1 + 0.1 * (t - 125)) :
            c == 3 ? (t <= 80 ? 0.0125t : t <= 150 ? 1.0 : 1 + 5.0e-5 * (t - 150) * (t - 150)) :
            (t <= 175 ? 0.02t : 3.5)
        for case in ("cells", "cells_elementwise"), alg in _SW_METHODS
            xs, run, routs = _switch_cells(case, alg)
            for (t, x) in xs
                @test length(x) == 4
                for c in 1:4
                    @test abs(x[c] - exact(c, t)) <= 1.0e-7 * max(exact(c, t), 1.0)
                end
            end
            @test _bitwise(routs, run.outputs)
        end
    end

    @testset "event steps are not held to dtmin" begin
        # A located crossing's event step is sized by its bracket, not the
        # controller (spec/methods.md §16.6): issue #81's sliding mode with
        # dtmin set, over invocations that start on the surface.
        for alg in _SW_METHODS
            xs, run, routs = _switch_cells(
                "slide", alg, "_dtmin", rc -> (rc["step"]["dt"] = 10; rc["schedule"]["control"]["dtmin"] = 1.0e-6)
            )
            for (t, x) in xs
                @test abs(x[1] - _exact("slide", t)) <= 1.0e-7 * max(_exact("slide", t), 1.0)
            end
            @test _bitwise(routs, run.outputs)
        end
    end

    @testset "deferred switching with kept observeds after the plan directory is removed" begin
        function edit!(rc)
            doc = JSON.parsefile(rc["model"])
            m = doc["models"]["M"]
            m["variables"]["a"] = Dict("type" => "unknown", "units" => "1/s")
            m["variables"]["b"]["default"] = 0.005
            push!(m["equations"], Dict("lhs" => "a", "rhs" => Dict("op" => "*", "args" => [2, "b"])))
            rc["model_json"] = doc
        end
        out = _switch_plan("cross", "TRBDF2", edit!)
        @test JSON.parsefile(joinpath(out, "plan.json"))["kept"] == ["M.a"]
        run, pp = SW.build_plan_run(out; saveat = [200.0])
        op = only(values(pp.prob.operators))
        @test SW.built_switching(op) === nothing
        rm(out; recursive = true)
        SW.forward!(run)
        @test run.retcode == "Success"
        @test only(_at(run.outputs, 200.0)) ≈ _exact("cross", 200.0)
    end

    @testset "the Jacobian and time derivative follow the held side" begin
        # switch_cells with arms that read the state, `a - k x` below the
        # threshold and `c t - b - 2k x` above it, so that the derived
        # Jacobian and time-derivative documents keep the comparison in the
        # planner's own forms (a `faq`, for the elementwise one too).
        for case in ("cells", "cells_elementwise")
            doc = JSON.parsefile(joinpath(CONF, "toys", "switch_$case.esm"))
            ew = case == "cells_elementwise"
            x = ew ? "x" : Dict{String, Any}("op" => "index", "args" => Any["x", "i"])
            eq = doc["models"]["M"]["equations"][1]["rhs"]
            e = ew ? eq : eq["values"][1]["expr"]
            @test e["op"] == "ifelse"
            kx = Dict{String, Any}("op" => "*", "args" => Any["k", x])
            e["args"][2] = Dict{String, Any}("op" => "-", "args" => Any[e["args"][2], kx])
            e["args"][3] = Dict{String, Any}("op" => "-", "args" => Any[e["args"][3], Dict{String, Any}("op" => "*", "args" => Any[2, kx])])
            doc["models"]["M"]["variables"]["k"] = Dict{String, Any}("type" => "parameter", "units" => "1/s", "default" => 1.0e-4)
            out = _switch_plan(case, "Rodas4", rc -> (rc["model_json"] = doc))
            pp = SW.plan_problem(out; threads = 2)
            N = pp.prob.N
            js = SW.layout_dofs(pp, ["M.x"])
            op = only(values(Dict(pp.prob.operators)))
            expected_threads = applicable(SW.EarthSciAST.rhs_workspace, op.rhs.prog, 2) ? min(2, Threads.nthreads()) : 1
            k, c = 1.0e-4, (0.0, 0.0, 1.0e-4, 0.0)
            # x = 0, below every threshold. An ordinary RHS call stays lazy.
            u = zeros(N)
            SW.rhs!(op, zeros(N), u, pp.prob.p, 50.0)
            @test SW.built_switching(op) === nothing
            # The first Jacobian call shifts every cell to the upper branch.
            local vals
            for (shift, below) in ((-Inf, false), (nothing, true), (Inf, true))
                p = shift === nothing ? copy(pp.prob.p) : vcat(pp.prob.p, fill(shift, 4))
                J = SW.DenseJacobian{Float64}(N)
                SW.jac!(op, J, u, p, 50.0)
                if shift === -Inf
                    vals = op.cache.vals
                else
                    @test op.cache.vals === vals
                end
                ft = SW.ft!(op, zeros(N), u, p, 50.0)
                for (cell, j) in enumerate(js)
                    @test J.A[j, j] ≈ (below ? -k : -2k) rtol = 1.0e-12
                    @test ft[j] ≈ (below ? 0.0 : c[cell]) rtol = 1.0e-12
                end
            end
            sw = SW.built_switching(op)
            # A subset reader gets the shifted document's values in the plan's slot order.
            slot = first(s for (s, row, col) in op.points if row == col == first(js))
            p = ForwardDiff.Dual.(vcat(pp.prob.p, fill(-Inf, 4)), 0.0)
            value = SW.with_band_values(op, u, p, 50.0, du -> du[slot]) do _
                error("subset evaluation gathered the full band")
            end
            @test ForwardDiff.value(value) ≈ -2k rtol = 1.0e-12
            @test sw === SW.op_switching(op)
            @test sw.rhs.d.threads == op.rhs.threads == expected_threads
            # Every whole-domain document takes the plan's worker budget.
            @test sw.jac.d.threads == sw.time.d.threads == expected_threads
            @test sw.g.threads == expected_threads
        end
    end

    @testset "a state read in an arm equal to the condition reads it (§8.1 non_empty)" begin
        AST = SW.EarthSciAST
        m = SW.plan_model(SW.read_inputs(joinpath(CONF, "switching", "slide.TRBDF2.run.json")))
        s = AST.VarExpr("M.x")
        e = AST.OpExpr("ifelse", AST.ASTExpr[s, s, AST.NumExpr(0.0)])
        @test SW.names_outside_conditions(m, e) == ["M.x"]
        cond = AST.OpExpr("<", AST.ASTExpr[AST.VarExpr("M.x"), AST.VarExpr("M.x_c")])
        @test SW.names_outside_conditions(m, AST.OpExpr("ifelse", AST.ASTExpr[cond, AST.VarExpr("M.a"), AST.NumExpr(0.0)])) == ["M.a"]
    end

    @testset "coupled sliding modes are refused" begin
        err = try
            _switch_run("coupled", "TRBDF2")
            nothing
        catch e
            e
        end
        @test err isa SW.UnsupportedError && occursin("coupled", err.msg)
    end

    # The adjoint and the tangent of a switching leaf (spec/methods.md §16.7,
    # D254): on the frozen tape a located step is a recorded step, so each
    # step keeps the mode the forward run took, and a sliding step is refused.
    @testset "the adjoint holds each step's mode (D254)" begin
        @isdefined(RESULTS_DIR) || include("conformance.jl")
        adj = Dict{String, Any}("functional" => Dict{String, Any}("mean" => "M.x", "over" => "final"), "wrt" => ["u0", "params:M.*"])
        function adjoint_run(case, alg, model = nothing; remove_plan = false, threads = 1)
            out = _switch_plan(
                case, alg, rc -> begin
                    rc["adjoint"] = adj
                    alg == "Rodas4" && (rc["schedule"]["linsolve"] = "dense_lu")
                    if case == "cells"
                        rc["schedule"]["control"]["reltol"] = 1.0e-10
                        rc["schedule"]["control"]["abstol"] = 1.0e-12
                    end
                    model === nothing || (rc["model_json"] = model)
                end
            )
            run, _ = SW.build_plan_run(out; adjoint = adj, threads)
            remove_plan && rm(out; recursive = true)
            SW.forward!(run)
            @test run.retcode == "Success"
            return run
        end
        at(run, n) = findfirst(==(n), run.prob.pnames)
        # A switch on time alone, x' = -a x before t = 75 and -10 a x after:
        # its crossing does not depend on the state or the parameters, so the
        # frozen-tape gradient is the gradient, J = x(200) = x0 exp(-1325 a).
        model = JSON.parsefile(joinpath(CONF, "toys", "switch_cross.esm"))
        m = model["models"]["M"]
        m["variables"]["x"]["default"] = 1.0
        m["variables"]["a"]["default"] = 0.001
        m["equations"][1]["rhs"] = Dict(
            "op" => "ifelse", "args" => Any[
                Dict("op" => "<", "args" => Any["t", 75]),
                Dict("op" => "*", "args" => Any[-1, "a", "x"]),
                Dict("op" => "*", "args" => Any[-10, "a", "x"]),
            ]
        )
        for alg in ("TRBDF2", "Rodas4")
            run = adjoint_run("cross", alg, model; threads = 2)
            J, ū0, p̄ = SW.gradient(run)
            limit = SW.KEPT_STEPS_LIMIT
            whole = limit[]
            try
                limit[] = 0
                @test isequal(SW.gradient(run), (J, ū0, p̄))
            finally
                limit[] = whole
            end
            if alg == "Rodas4"
                op = only(values(run.prob.operators))
                sw = SW.built_switching(op)
                expected_threads = applicable(SW.EarthSciAST.rhs_workspace, op.rhs.prog, 2) ? min(2, Threads.nthreads()) : 1
                for kind in ("vjp", "hess_p")
                    product, _ = sw.products[kind].value
                    @test product.doc.threads == expected_threads
                end
            end
            a = run.p[at(run, "M.a")]
            @test isapprox(J, exp(-1325a); rtol = 1.0e-5)
            @test isapprox(p̄[at(run, "M.a")], -1325 * J; rtol = 1.0e-5)
            @test isapprox(only(ū0), J; rtol = 1.0e-6)
            @test p̄[at(run, "M.x_c")] == 0
            case = Dict{String, Any}("id" => "switching.time.$alg")
            for chk in (
                    Dict{String, Any}("check" => "dot_product", "rtol" => 1.0e-12), Dict{String, Any}("check" => "replay"),
                    Dict{String, Any}("check" => "fd_gradient", "rtol" => 1.0e-6, "epsilons" => [1.0e-3, 1.0e-4, 1.0e-5]),
                )
                CHECKS[chk["check"]](case, run, chk)
                @test last(OUTCOMES).passed
            end
        end
        @testset "Rodas4 reverse stages return only parameter cotangents" begin
            run = adjoint_run("cross", "Rodas4", model)
            trace = Any[]
            SW.replay_macro(run, 0, copy(run.u0), run.p; trace)
            _, leaf, _, _, _, _, states = only(trace)
            u, t, h, pp, mask, _, tk1 = first(states)
            @test length(pp) > length(run.p)
            _, p̄ = SW.leaf_step_adjoint(leaf, u, pp, t, h, mask, ones(length(u)), false, tk1; np = length(run.p))
            @test length(p̄) == length(run.p)
        end
        @testset "scalar parameter products reduce over the switching grid" begin
            model["index_sets"] = Dict("cell" => Dict("kind" => "interval", "size" => 4))
            m["variables"]["x"]["shape"] = ["cell"]
            m["variables"]["x"]["default"] = [1.0, 2.0, 3.0, 4.0]
            m["variables"]["b"]["default"] = 0.002
            x = Dict("op" => "index", "args" => ["x", "i"])
            m["equations"][1]["rhs"] = Dict(
                "op" => "faq", "args" => [], "output_idx" => ["i"], "ranges" => Dict("i" => [1, 4]),
                "expr" => Dict(
                    "op" => "ifelse", "args" => Any[
                        Dict("op" => "<", "args" => Any["t", 75]),
                        Dict("op" => "*", "args" => Any[-1, "a", x]),
                        Dict("op" => "*", "args" => Any[-1, "b", x]),
                    ]
                )
            )
            run = adjoint_run("cells", "TRBDF2", model)
            J, _, p̄ = SW.gradient(run)
            @test isapprox(p̄[at(run, "M.a")] / J, -75; atol = 1.0e-4)
            @test isapprox(p̄[at(run, "M.b")] / J, -125; atol = 1.0e-4)
            case = Dict{String, Any}("id" => "switching.cells.TRBDF2")
            chk = Dict{String, Any}("check" => "fd_gradient", "rtol" => 1.0e-6, "epsilons" => [1.0e-3, 1.0e-4, 1.0e-5])
            CHECKS[chk["check"]](case, run, chk)
            @test last(OUTCOMES).passed
        end
        @testset "loaded switching products survive plan removal" begin
            run = adjoint_run("cross", "Rodas4"; remove_plan = true)
            _, _, p̄ = SW.gradient(run)
            @test isapprox(p̄[at(run, "M.a")], 1100; atol = 1.0e-3)
        end
        # A crossing of the state, x' = a below x_c and 10 a above, from 0:
        # the frozen tape keeps the located step, so the gradient is that of
        # J = a t* + 10 a (200 - t*) with t* = x_c/a = 100 held, 1100 in a,
        # 0 in x_c (the crossing time's own dependence is not taken), 1 in x0.
        for alg in ("TRBDF2", "Rodas4")
            run = adjoint_run("cross", alg)
            _, ū0, p̄ = SW.gradient(run)
            @test isapprox(p̄[at(run, "M.a")], 1100; rtol = 1.0e-6)
            @test p̄[at(run, "M.x_c")] == 0
            @test only(ū0) == 1
            case = Dict{String, Any}("id" => "switching.cross.$alg")
            for chk in (Dict{String, Any}("check" => "dot_product", "rtol" => 1.0e-12), Dict{String, Any}("check" => "replay"))
                CHECKS[chk["check"]](case, run, chk)
                @test last(OUTCOMES).passed
            end
        end
        # A step sliding on the surface combines both sides; its adjoint is
        # not implemented.
        run = adjoint_run("slide", "TRBDF2")
        err = try
            SW.gradient(run)
            nothing
        catch e
            e
        end
        @test err isa SW.UnsupportedError && occursin("sliding", err.msg)
        k = length(run.bounds) - 2
        u0 = run.checkpoints[k + 1].u
        @test SW.replay_macro(run, k, u0, Float32.(run.p)) ≈ run.u
        u = ForwardDiff.Dual.(u0, 1.0)
        p = ForwardDiff.Dual.(run.p, 0.0)
        @test_throws SW.UnsupportedError SW.replay_macro(run, k, u, p)
    end
end
