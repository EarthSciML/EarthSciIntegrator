# What a group's leaf reads at other groups' cells (spec/methods.md §18.3,
# §18.5, §18.6; D283, D284, D290), as
# rust/earthsci-integrator/tests/held_outside_group.rs and
# reuse_held_inputs.rs test it.

using EarthSciIntegrator
using Test
using JSON

const HO = EarthSciIntegrator

_ho_op(o, a...) = Dict{String, Any}("op" => o, "args" => Any[a...])
_ho_at(x, i...) = _ho_op("index", x, i...)
_ho_faq(e, extra...) = merge(
    _ho_op("faq"), Dict(
        "output_idx" => ["i"; first.(extra)...],
        "ranges" => Dict("i" => Dict("from" => "cell"), (k => Dict("from" => s) for (k, s) in extra)...), "expr" => e
    )
)
"""The cell `k` after `i` of `n`, at most the last."""
_ho_after(k, n = 4) = _ho_op("min", _ho_op("+", "i", k), n)

"""
The plan of boxes with `x' = rate`, the parameters `c` and `parameters`, the
observeds `observeds` (name => (shape, definition)), one group per cell and
the leaf's and the subcycle's further entries.
"""
function _ho_plan(rate, observeds; c, parameters = Dict(), leaf = Dict(), subcycle = Dict())
    unknown(shape) = Dict("type" => "unknown", "shape" => shape, "description" => "a held input")
    variables = merge(
        Dict{String, Any}(
            "x" => Dict("type" => "unknown", "shape" => ["cell"], "default" => Float64.(eachindex(c))),
            "c" => Dict("type" => "parameter", "shape" => ["cell"], "default" => c)
        ), parameters, Dict(o => unknown(shape) for (o, (shape, _)) in observeds)
    )
    equations = Any[Dict("lhs" => merge(_ho_op("D", "x"), Dict("wrt" => "t")), "rhs" => _ho_faq(rate))]
    append!(equations, [Dict("lhs" => o, "rhs" => rhs) for (o, (_, rhs)) in observeds])
    model = Dict(
        "esm" => "2.1.0", "metadata" => Dict("name" => "held_outside_group"),
        "index_sets" => Dict(s => Dict("kind" => "interval", "size" => n) for (s, n) in ("cell" => length(c), "level" => 2)),
        "models" => Dict("Box" => Dict("variables" => variables, "equations" => equations)),
        "solver" => Dict("time_span" => Dict("start" => 0, "end" => 2))
    )
    inner = merge(
        Dict(
            "leaf" => "relax", "alg" => "ROS2", "dt" => "step", "linsolve" => "dense_lu",
            "control" => Dict("dt_scope" => "global")
        ), leaf
    )
    config = Dict(
        "esm_integrator" => "0.1.0", "model" => "model.esm",
        "operators" => Dict("relax" => Dict("select" => Dict("components" => "Box"))), "step" => Dict("dt" => 1),
        "schedule" => Dict("sequence" => Any[merge(Dict("id" => "groups", "group" => ["cell"], "subcycle" => inner), subcycle)])
    )
    dir = mktempdir()
    write(joinpath(dir, "model.esm"), JSON.json(model))
    write(joinpath(dir, "run.json"), JSON.json(config))
    out = mkpath(joinpath(dir, "plan"))
    HO.write_plan(HO.plan(joinpath(dir, "run.json")), out)
    return out
end

function _ho_run(out; threads = 1)
    run, pp = HO.build_plan_run(out; threads)
    HO.forward!(run; history = true)
    @test run.retcode == "Success"
    return run, pp
end

"""How often each document ran at cells, and over the whole domain inside a group."""
function _ho_scopes(out)
    HO.profile_reset!()
    HO.profile_enable!()
    docs = try
        _ho_run(out)
        HO.profile_report()["documents"]
    finally
        HO.profile_enable!(false)
        HO.profile_reset!()
    end
    count(name, at, key) = sum(d -> d["document"] == name && d["at"] == at ? get(d, key, 0) : 0, docs; init = 0)
    return name -> (count(name, "cells", "evaluations"), count(name, "domain", "in_groups"))
end

# `c` is the time each cell's regime turns on: cell 2's alone switches before
# the end, t = 2, at 0.125, and a cell that reads it grows by 1.875. The switch is
# located to `reltol` of the trial (D312).
const HO_C = [10.0, 0.125, 10.0, 10.0]
_ho_flag() = _ho_faq(_ho_op("ifelse", _ho_op(">", "t", _ho_at("c", "i")), 1, 0))
_ho_trials(; tol...) = Dict(
    "limits" => Any[Dict("max" => 0.25)], "resolution" => "none",
    "tolerance" => merge(Dict("reltol" => 1.0e-4, "abstol" => 1.0e-8), Dict(String(k) => v for (k, v) in tol))
)

"""Runs `out` on 1 and 4 threads: cell 2's switch reaches the cells `readers` and ends a trial of `split` groups."""
function _ho_check(out, readers, split)
    for threads in (1, 4)
        before = first(HO.locate_stats())
        run, _ = _ho_run(out; threads)
        @test first(HO.locate_stats()) - before == split
        @test run.u ≈ [i + (i in readers ? 1.875 : 0.0) for i in 1:4] atol = 2.0e-4
    end
    return
end

@testset "a switch of another group's regime that a leaf reads ends the trial (D290)" begin
    on(i) = _ho_at("on", i)
    branch = _ho_op("ifelse", _ho_op("<", "t", 10.0), on("i"), on(2))
    # `H` is held and read, and adds nothing. Both arms of a branch count as
    # read, so a switch in the one not taken ends the trial too.
    for (case, regime, held, readers, split) in (
            ("on next", on(_ho_after(1)), "i", [1], 1),
            ("on next but one", on(_ho_after(2)), "i", [], 0),
            ("on own, H next", on("i"), _ho_after(1), [2], 1),
            ("on at cell 2", on(2), "i", [1, 2, 3, 4], 4),
            ("both own", on("i"), "i", [2], 1),
            ("arm not taken", branch, "i", [2], 4),
        )
        @testset "$case" begin
            out = _ho_plan(
                _ho_op("+", regime, _ho_op("*", 0.0, _ho_at("H", held))),
                ["on" => (["cell"], _ho_flag()), "H" => (["cell"], _ho_faq(_ho_op("*", _ho_at("c", "i"), 1.0e-3)))];
                c = HO_C, subcycle = _ho_trials(hold = ["Box.on", "Box.H"], locate = ["Box.on"])
            )
            _ho_check(out, readers, split)
            # The regimes are evaluated at the cells read, whatever evaluates
            # the leaf; its held inputs whole when the leaf is.
            scopes = _ho_scopes(out)
            cells, whole = scopes("groups.switching")
            @test cells > 0 && whole == 0
            cells, whole = scopes("relax.held")
            @test (cells > 0, whole > 0) == (case == "both own" ? (true, false) : (false, true))
        end
    end
end

@testset "a regime that only a held regime's definition reads (D228, D290)" begin
    # It is compared at the group's cell and at those whose held regimes the
    # group reads, even where, above a threshold of 5, the held regime never
    # changes.
    for (case, at, threshold, readers, split) in (
            ("own", "i", 0.5, [2], 1), ("next", _ho_after(1), 0.5, [1], 2),
            ("own, held regime unchanged", "i", 5.0, [], 1), ("next, held regime unchanged", _ho_after(1), 5.0, [], 2),
        )
        @testset "$case" begin
            through = _ho_faq(_ho_op("ifelse", _ho_op(">", _ho_at("flag", "i"), threshold), 1, 0))
            out = _ho_plan(
                _ho_at("on", at), ["flag" => (["cell"], _ho_flag()), "on" => (["cell"], through)];
                c = HO_C, subcycle = _ho_trials(hold = ["Box.on"], locate = ["Box.on", "Box.flag"])
            )
            _ho_check(out, readers, split)
        end
    end
end

@testset "a kept Jacobian's key has the held elements the leaf reads (D284, D290)" begin
    # x' = -k x with the held rate `k = c (1 + by)`; `h` is the leaf's step
    # size, which the key leaves out.
    c = [0.5, 1.0, 2.0, 4.0]
    function outcome(k, by; reuse, threads = 1, shape = ["cell"], parameters = Dict())
        extra = "level" in shape ? ("l" => "level",) : ()
        out = _ho_plan(
            _ho_op("*", -1, _ho_op("*", k, _ho_at("x", "i"))),
            ["k" => (shape, _ho_faq(_ho_op("*", _ho_at("c", "i"), _ho_op("+", 1, by)), extra...))];
            c, parameters = merge(Dict("h" => Dict("type" => "parameter", "default" => 0.0)), parameters),
            leaf = Dict("freeze" => ["Box.k"], "bind_dt" => Dict("Box.h" => "leaf")),
            subcycle = Dict("tolerance" => Dict("reltol" => 1.0e-6, "abstol" => 1.0e-9, "reuse_jacobian" => reuse))
        )
        before = map(getindex, HO.JAC_REUSE_STATS)
        run, _ = _ho_run(out; threads)
        return reinterpret(UInt64, run.u), map(getindex, HO.JAC_REUSE_STATS) .- before
    end
    weights(shape, w) = Dict("w" => Dict("type" => "parameter", "shape" => shape, "default" => w))
    level(w) = (shape = ["cell", "level"], parameters = weights(["level"], w))
    for (case, k, by, reuses, kw) in (
            ("the step size", _ho_at("k", "i"), "h", false, (;)),
            ("the state", _ho_at("k", "i"), _ho_at("x", "i"), true, (;)),
            # At groups 1 and 3 the group's own rate is the same in both steps
            # and the one the leaf reads is not.
            (
                "next cell", _ho_at("k", _ho_after(1)), _ho_op("*", "h", _ho_at("w", "i")), false,
                (parameters = weights(["cell"], [0.0, 1.0, 0.0, 1.0]),),
            ),
            # A sample over the whole domain gives no key, though none of it changes.
            ("cell 1", _ho_at("k", 1), 0, false, (;)),
            # Of its cell's two rates the leaf reads the first.
            ("two levels, other", _ho_at("k", "i", 1), _ho_op("*", "h", _ho_at("w", "l")), true, level([0.0, 1.0])),
            ("two levels, read", _ho_at("k", "i", 1), _ho_op("*", "h", _ho_at("w", "l")), false, level([1.0, 0.0])),
        )
        @testset "$case" begin
            without, _ = outcome(k, by; reuse = false, kw...)
            with, counts = outcome(k, by; reuse = true, kw...)
            @test with == without
            @test counts[1] > 0
            @test (counts[2] > 0) == reuses
            @test outcome(k, by; reuse = true, threads = 4, kw...) == (with, counts)
        end
    end
    @testset "trial reuse with a neighboring held rate" begin
        before = HO.TRIAL_FACTOR_STATS[2][]
        _, (formed, reused) = outcome(_ho_at("k", _ho_after(1)), 0; reuse = "trial")
        @test formed > 0
        @test reused > 0
        @test HO.TRIAL_FACTOR_STATS[2][] > before
    end
end
