# `newton.chord: "subcycle"` (spec/methods.md §15.3, D310) on toy_kept_chord
# (spec/toy-problems.md §1.22): the solve's Jacobian outlives the solve, for
# one invocation of the subcycle around it, and never a located switch.

using EarthSciIntegrator, JSON, Test
const KC = EarthSciIntegrator

"""
`chord` in a subcycle over a leaf and the solve, from 0 to `stop`, one macro
step: `kind` :trials (per cell, step doubling), :limits (per cell, substeps
of 1/2), :adaptive (the same over both cells, each a block of one solve) or
:fixed (20 substeps, as :adaptive).
"""
function _kc_config(kind, chord, stop, maxiter)
    method = Dict{String, Any}("newton" => Dict("chord" => chord), "converged" => Dict("residual" => 1.0e-12), "maxiter" => maxiter)
    if kind in (:adaptive, :fixed, :global)
        method["step_scope"] = "block"
        method["linsolve"] = Dict("block_lu" => Dict())
    end
    if kind === :global
        method["converged"] = Dict("residual" => 1.0e-12, "rel_change" => "Box.c", "tol" => 1.0e-8)
    end
    leaf = Dict("leaf" => "dyn", "alg" => "ROS2", "dt" => "step", "linsolve" => "dense_lu", "control" => Dict("dt_scope" => "global"))
    solve = Dict("id" => "alg_solve", "solve" => "alg", "unknowns" => ["Box.z"], "method" => method)
    node = Dict{String, Any}("id" => "sub", "subcycle" => Dict("sequence" => [leaf, solve]))
    if kind === :fixed
        node["n"] = 20
    else
        node["limits"] = [Dict("max" => 0.5)]
        node["resolution"] = "none"
    end
    kind in (:trials, :limits) && (node["group"] = ["cell"])
    kind === :trials && (node["tolerance"] = Dict("reltol" => 1.0e-2, "abstol" => 1.0e-2, "locate" => ["Box.poor"]))
    return Dict{String, Any}(
        "esm_integrator" => "0.1.0", "model" => "model.esm",
        "operators" => Dict("dyn" => Dict("select" => Dict("variables" => ["Box.x", "Box.s"], "locality" => "pointwise")), "alg" => Dict("select" => Dict("variables" => ["Box.z"]))),
        "time" => Dict("start" => 0, "end" => stop), "step" => Dict("dt" => stop),
        "schedule" => Dict("sequence" => [node])
    )
end

"""The final `s`, the Jacobians the solve formed and the switches located."""
function _kc_run(kind, chord, stop, maxiter = 20; threshold = false)
    dir = mktempdir()
    toy = joinpath(@__DIR__, "..", "..", "..", "tests", "conformance", "toys", "kept_chord.esm")
    rc = _kc_config(kind, chord, stop, maxiter)
    if threshold
        model = JSON.parsefile(toy)
        box = model["models"]["Box"]
        box["variables"]["x"]["default"] = 0.5
        # A 10% jump lets a stale chord converge without a fresh-Jacobian retry.
        box["equations"][2]["rhs"]["expr"]["args"][2]["args"][2]["args"][1] = 0.1
        write(joinpath(dir, "model.esm"), JSON.json(model))
        node = only(rc["schedule"]["sequence"])
        reverse!(node["subcycle"]["sequence"])
        node["after"] = "alg_solve"
    else
        cp(toy, joinpath(dir, "model.esm"))
    end
    write(joinpath(dir, "run.json"), JSON.json(rc))
    out = joinpath(dir, "plan")
    mkpath(out)
    KC.write_plan(KC.plan(joinpath(dir, "run.json")), out)
    run, pp = KC.build_plan_run(out)
    located = KC.LOCATE_STATS[1][]
    @test only(run.root.children).keep_chords == (chord == "subcycle")
    was_enabled = profile_enabled()
    profile_reset!()
    profile_enable!()
    try
        KC.forward!(run)
    finally
        profile_enable!(was_enabled)
    end
    formed = sum(s["jacobians"] for s in profile_report()["solves"])
    o = pp.layout.offset["Box.s"]
    return run.u[(o + 1):(o + 2)], formed, KC.LOCATE_STATS[1][] - located
end

@testset "newton.chord \"subcycle\" (D310)" begin
    close(a, b) = all(abs.(a .- b) .< 1.0e-10)
    # Up to t = 4 no cell switches. Under limits each group forms one matrix
    # for its 8 substeps; where the two cells are blocks of one solve, one
    # evaluation forms both. In a trial the whole step and each half start
    # from what the trial's start holds, so the first trial forms three.
    for (kind, per_solve, kept) in ((:trials, nothing, 6), (:limits, 16, 2), (:adaptive, 8, 1), (:global, 8, 1), (:fixed, 20, 1))
        s0, j0, _ = _kc_run(kind, true, 4)
        s, j, _ = _kc_run(kind, "subcycle", 4)
        @test close(s, s0)
        @test j == kept
        @test per_solve === nothing ? j0 >= 48 : j0 == per_solve
        # With `maxiter` 1 an attempt on a kept Jacobian fails, the residual
        # being linear, and is taken again with its own.
        s, j, _ = _kc_run(kind, "subcycle", 4, 1)
        @test close(s, s0)
        @test j == j0
    end
    # D315: each cell forms a matrix at x = 0.5, then fresh ones at the
    # first midpoint and endpoint after the start probe enters poor.
    _, formed, located = _kc_run(:trials, "subcycle", 0.1; threshold = true)
    @test (formed, located) == (6, 0)

    # Up to t = 10 each cell switches once, and its solve's coefficient with
    # it, tenfold; past it the solves form their Jacobians again.
    s0, j0, l0 = _kc_run(:trials, true, 10)
    s, j, l = _kc_run(:trials, "subcycle", 10)
    @test close(s, s0)
    @test l0 == l == 2
    @test 2j < j0
end

@testset "the Jacobians a trial hands on (D310)" begin
    J(v) = Dict((1, 1) => v)
    first_kept(ng = 1) = (b = KC.held_chords("s", ng); b === nothing ? nothing : b[1][(1, 1)])
    KC.keep_chords!("s", [1], [true], J(1.0))
    @test first_kept() === nothing
    KC.with_kept_chords() do kept
        KC.keep_chords!("s", [1], [true], J(1.0))
        @test first_kept() === nothing        # a trial starts with its start's
        KC.accept_chords!(kept)
        @test first_kept() == 1.0
        KC.keep_chords!("s", [1], [true], J(2.0))
        KC.discard_chords!(kept)
        KC.accept_chords!(kept)
        @test first_kept() == 1.0
        KC.with_kept_chords() do inner
            @test first_kept() === nothing    # an inner subcycle has its own
        end
        @test first_kept() == 1.0
        KC.clear_chords!(kept)
        @test first_kept() === nothing
    end
end
