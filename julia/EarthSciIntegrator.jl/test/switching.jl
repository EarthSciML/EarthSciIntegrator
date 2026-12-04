# Switching surfaces of `ifelse` predicates (spec/methods.md §16) on the toy
# problems of spec/toy-problems.md §1.12, as
# rust/earthsci-integrator/tests/switching.rs tests them: issue #81's sliding
# mode, its control that crosses once, and a trajectory that leaves the
# surface it slides on.

using EarthSciIntegrator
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
    SW.forward!(run)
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
        sh = SW.with_shifts(rhs, [1 => found[1]])
        e = sh["models"]["M"]["equations"][1]["rhs"]
        @test e["args"][1]["args"][2] == Dict("op" => "+", "args" => Any["M.x_c", "SwitchingEval.shift_1"])
        @test e["args"][3]["args"][1]["args"][2] == Dict("op" => "-", "args" => Any["M.x", "SwitchingEval.shift_1"])
        @test sh["models"]["SwitchingEval"]["variables"]["shift_1"]["type"] == "unknown"
        g = SW.switching_document(rhs, [1 => found[1]])
        @test g["models"]["M"]["equations"][1]["rhs"] == 0.0
        @test g["models"]["SwitchingEval"]["equations"][1]["rhs"] == Dict("op" => "-", "args" => Any["M.x", "M.x_c"])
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
            @test op.sw.rhs.d.threads == op.rhs.threads == expected_threads
            @test op.sw.jac.d.threads == op.sw.time.d.threads == 1
            @test op.sw.g.threads == 1
            k, c = 1.0e-4, (0.0, 0.0, 1.0e-4, 0.0)
            # x = 0, below every threshold: g < 0.
            u = zeros(N)
            for (shift, below) in ((nothing, true), (Inf, true), (-Inf, false))
                p = shift === nothing ? copy(pp.prob.p) : vcat(pp.prob.p, fill(shift, 4))
                J = SW.DenseJacobian{Float64}(N)
                SW.jac!(op, J, u, p, 50.0)
                ft = SW.ft!(op, zeros(N), u, p, 50.0)
                for (cell, j) in enumerate(js)
                    @test J.A[j, j] ≈ (below ? -k : -2k) rtol = 1.0e-12
                    @test ft[j] ≈ (below ? 0.0 : c[cell]) rtol = 1.0e-12
                end
            end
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
end
