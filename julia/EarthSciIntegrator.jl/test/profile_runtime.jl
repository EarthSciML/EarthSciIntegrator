# The run profile (spec/profile.md, D247) on toy plans, as
# rust/earthsci-integrator/tests/profile_runtime.rs tests it: the counts agree
# with the tape and are the ones the Rust runtime counts.

using EarthSciIntegrator
using Test
using JSON
@isdefined(REPO) || include("paths.jl")

const PR = EarthSciIntegrator

function _profile_case(fixture, case; tspan = nothing, threads = 1, model = nothing)
    out = mktempdir()
    path = joinpath(PFIX, fixture, "$case.run.json")
    PR.write_plan(PR.plan(path; tspan), out)
    adjoint = get(JSON.parsefile(path), "adjoint", nothing)
    run, _ = PR.build_plan_run(out; threads, model, adjoint)
    return run
end

function _run_profiled!(run)
    profile_reset!()
    profile_enable!()
    try
        PR.forward!(run; history = true)
    finally
        profile_enable!(false)
    end
    return run, profile_report()
end

function _profiled_case(fixture, case; kwargs...)
    run, r = _run_profiled!(_profile_case(fixture, case; kwargs...))
    PR.require_run_success(run)
    return run, r
end

_row(r, section, path) = only(x for x in r[section] if x["path"] == path)

"""
Every node the tape records was invoked as often as the profile counts, and every leaf took the steps the profile
counts, but under `trials`, the path of a subcycle with `tolerance`: the tape keeps its accepted substeps only, the
profile counts every trial's.
"""
function _agrees_with_tape(run, r; trials = nothing)
    skipped(path) = trials !== nothing && startswith(path, trials * "/")
    invocations = Dict{String, Int}()
    steps = Dict{String, Tuple{Int, Int}}()
    for rec in run.tape.records
        rec isa Union{PR.LeafRecord, PR.MapRecord, PR.SolveRecord, PR.SubcycleRecord} || continue
        id = first(split(split(rec.path, '/'; limit = 2)[2], '#'))
        invocations[id] = get(invocations, id, 0) + 1
        if rec isa PR.LeafRecord
            a, b = get(steps, id, (0, 0))
            steps[id] = (a + rec.accepted, b + rec.rejected)
        end
    end
    for n in r["nodes"]
        skipped(n["path"]) && continue
        id = last(split(n["path"], '/'))
        haskey(invocations, id) && @test n["invocations"] == invocations[id]
    end
    for (id, (a, b)) in steps
        l = only(x for x in r["leaves"] if endswith(x["path"], id))
        skipped(l["path"]) && continue
        @test l["steps"] == a
        @test l["rejected"] == b
    end
    return nothing
end

struct _ProfileInterruptedLimit
    started::Channel{Nothing}
    resume::Channel{Nothing}
end

function PR.frozen_values(limit::_ProfileInterruptedLimit, u, p, t)
    t == 0.0 && return [[0.01]]
    put!(limit.started, nothing)
    take!(limit.resume)
    return [[0.0]]
end

# `reached` is whether the second group starts before the first one fails: as
# lanes of one batch the groups run together, alone one after another.
function _overlapping_profiles(expected_groups; reached)
    sensitivity = _profile_case("toy_robertson", "adjoint_rodas4")
    failed = _profile_case("toy_subcycle_groups", "tolerance")
    healthy = _profile_case("toy_subcycle_groups", "tolerance")
    failed.root = PR.SequenceNode("interrupted", failed.root.children, failed.root.increments)
    limit = _ProfileInterruptedLimit(Channel{Nothing}(1), Channel{Nothing}(1))
    group = failed.root.children[1]
    group.probs[1].limits["xlim"] = limit

    profile_reset!()
    profile_enable!()
    try
        PR.forward!(sensitivity; history = true)
        PR.require_run_success(sensitivity)
        snapshot = profile_report()
        PR.replay(sensitivity)
        PR.gradient(sensitivity)
        @test profile_report() == snapshot

        worker = Threads.@spawn PR.forward!(failed; history = true)
        try
            @test timedwait(() -> isready(limit.started) || istaskdone(worker), 30.0) == :ok
            @test isready(limit.started)
            snapshot = profile_report()
            PR.replay(sensitivity)
            PR.gradient(sensitivity)
            @test profile_report() == snapshot
            PR.forward!(healthy; history = true)
            PR.require_run_success(healthy)
        finally
            put!(limit.resume, nothing)
            fetch(worker)
        end
        @test failed.retcode == "DtLessThanMin"
        PR.forward!(healthy; history = true)
        PR.require_run_success(healthy)
    finally
        profile_enable!(false)
    end
    report = profile_report()
    aborted = _row(report, "subcycles", "interrupted/groups")
    @test aborted["trials_by_group"] == [1, reached ? 1 : 0]
    @test aborted["substeps_by_group"] == [2, reached ? 2 : 0]
    @test _row(report, "subcycles", "root/groups")["trials_by_group"] == 2 .* expected_groups

    roots = filter(n -> n["path"] == "root", report["nodes"])
    @test [n["kind"] for n in roots] == ["leaf", "sequence"]
    @test [n["invocations"] for n in roots] == [1, 2]
    @test roots[1]["layout"] == "b4ef9f69e4719cc542bffbdd75b3889ed7cde9f9727f8445f001a32bedfd07b9"
    @test roots[1]["layout"] != roots[2]["layout"]
    @test roots[1]["self_seconds"] == roots[1]["seconds"]
    @test occursin("  layout ", sprint(io -> profile_table(io, report)))
    return nothing
end

@testset "run profile (D247)" begin
    profile_reset!()
    @test profile_report()["run"]["runs"] == 0
    @test !profile_enabled()

    # A relax solve at cells (D190): cell 1 stops after pass 4, cell 2 after pass 9.
    run, r = _profiled_case("box_relax_group", "grouped")
    _agrees_with_tape(run, r)
    @test r["format"] == "earthsci-integrator profile"
    @test r["run"]["runs"] == 1
    path = r["nodes"][1]["path"]
    s = _row(r, "solves", path)
    @test (s["invocations"], s["attempts"], s["iterations"], s["blocks_iterated"]) == (1, 1, 9, 13)
    @test (s["jacobians"], s["factorizations"], s["start_evaluations"], s["observed_evaluations"]) == (0, 0, 1, 0)
    docs = Dict("$(d["document"])@$(d["at"])" => (d["evaluations"], d["served"]) for d in r["documents"])
    # The frozen residual document gives the residual (D245): the bounds'
    # evaluation at the warm start serves pass 1 (one start evaluation), pass
    # 1's snap evaluates it at the cell that snapped, passes 2 to 4 over the
    # whole domain, and passes 5 to 9 at cell 2 alone, once per pass; the
    # residual document is not evaluated.
    @test !haskey(docs, "salt.residual@cells") && !haskey(docs, "salt.residual@domain")
    @test docs["salt.frozen_residual@cells"] == (6, 6)
    @test docs["salt.frozen_residual@domain"][1] == 4
    io = IOBuffer()
    profile_table(io, r)
    @test occursin("schedule nodes account for", String(take!(io)))
    file = tempname() * ".json"
    profile_write_json(file, r)
    @test JSON.parsefile(file)["solves"][1]["iterations"] == 9

    # A group's solve that converges per block evaluates its documents at the
    # cells of the blocks that need them (D256): the Jacobian where it is
    # refreshed, the residual where the unknowns moved. The bits are
    # the ungrouped solve's, which evaluates the whole domain.
    @testset "section_blocks grouped by cell: $case" for case in ("newton_block", "ptc_block", "chord")
        chord = case == "chord"
        fixture = chord ? "newton_block" : case
        dir, out = mktempdir(), mktempdir()
        rc = JSON.parsefile(joinpath(PFIX, "section_blocks", "$fixture.run.json"))
        cp(joinpath(PFIX, "section_blocks", "model.esm"), joinpath(dir, "model.esm"))
        if chord
            rc["schedule"]["method"]["newton"]["chord"] = true
            write(joinpath(dir, "whole.run.json"), JSON.json(rc))
            whole, _ = _profiled_case(dir, "whole")
        else
            whole, _ = _profiled_case("section_blocks", case)
        end
        rc["schedule"] = Dict("subcycle" => rc["schedule"], "group" => ["cell"], "limits" => [Dict("max" => 1)])
        write(joinpath(dir, "run.json"), JSON.json(rc))
        PR.write_plan(PR.plan(joinpath(dir, "run.json")), out)
        run, _ = PR.build_plan_run(out)
        _run_profiled!(run)
        r = profile_report()
        PR.require_run_success(run)
        @test reinterpret(UInt64, run.u) == reinterpret(UInt64, whole.u)
        solve = only(r["solves"])
        served(kind) = only(d for d in r["documents"] if d["at"] == "cells" && occursin(kind, d["document"]))
        jac, res = served("jacobian"), served("residual")
        @test jac["evaluations"] == solve["jacobians"]
        if chord
            # Some active sections reuse their Jacobian while others refresh it.
            @test (jac["evaluations"], jac["served"], solve["blocks_iterated"]) == (13, 23, 91)

            # Each substep starts from the initial state. Keeping the selectively
            # refreshed rows leaves just 9 evaluations over 13 blocks on step 2.
            rc["schedule"]["subcycle"]["method"]["newton"]["chord"] = "subcycle"
            rc["schedule"]["limits"] = [Dict("max" => 0.5)]
            write(joinpath(dir, "kept.run.json"), JSON.json(rc))
            kept, report = _profiled_case(dir, "kept")
            @test all(abs.(kept.u .- whole.u) .< 1.0e-10)
            cached = only(report["solves"])
            rows = only(d for d in report["documents"] if d["document"] == jac["document"] && d["at"] == "cells")
            @test cached["invocations"] == 4
            @test cached["jacobians"] == rows["evaluations"] == jac["evaluations"] + 9
            @test rows["served"] == jac["served"] + 13
        else
            @test jac["served"] == solve["blocks_iterated"]
        end
        @test solve["blocks_iterated"] < 4 * solve["iterations"]
        @test res["evaluations"] < res["served"] < 4 * res["evaluations"]
    end

    # Step doubling of grouped trials, with a Newton solve and a leaf.
    run, r = _profiled_case("toy_subcycle_groups", "tolerance")
    _agrees_with_tape(run, r; trials = "root/groups")
    sub = _row(r, "subcycles", "root/groups")
    rec = only(x for x in run.tape.records if x isa PR.SubcycleRecord && !isempty(x.groups))
    @test sub["substeps_by_group"] == rec.groups
    @test sub["trials_by_group"] == sub["substeps_by_group"] .÷ 2 .+ sub["rejected_by_group"]
    # The same counts as the Rust runtime's (profile_runtime.rs): each trial runs the leaf three times, a whole
    # substep and two halves,; the subcycle runs its child
    # sequence's children itself.
    @test sub["trials_by_group"] == [8, 504]
    @test sub["rejected_by_group"] == [0, 0]
    invoked(p) = _row(r, "nodes", "root/groups/$p")["invocations"]
    @test invoked("root.0.subcycle") == 0
    @test invoked("root.0.subcycle/z_solve") == 1024
    @test invoked("root.0.subcycle/root.0.subcycle.1") == 1536
    @test _row(r, "leaves", "root/groups/root.0.subcycle/root.0.subcycle.1")["steps"] == 1536
    solve = _row(r, "solves", "root/groups/root.0.subcycle/z_solve")
    @test (solve["invocations"], solve["attempts"], solve["iterations"], solve["blocks_iterated"]) == (1024, 1024, 11, 0)
    @test (solve["jacobians"], solve["factorizations"], solve["start_evaluations"], solve["observed_evaluations"]) ==
        (11, 11, 0, 0)

    if Threads.nthreads() > 1
        @testset "threaded grouped trials" begin
            threaded, threaded_report = _profiled_case("toy_subcycle_groups", "tolerance"; threads = 2)
            @test all(>(0), threaded.root.children[1].costs)
            @test threaded.u == run.u
            for section in ("leaves", "solves", "subcycles")
                @test threaded_report[section] == r[section]
            end
        end
    end

    @testset "overlapping forward runs and replay" begin
        lanes = EarthSciIntegrator.LANE_CALLS
        for on in (true, false)
            before, lanes.on = lanes.on, on
            try
                _overlapping_profiles(sub["trials_by_group"]; reached = on)
            finally
                lanes.on = before
            end
        end
    end

    @testset "singular first attempt" begin
        # With Rodas4 and h = 1 only the first cell has W = 4 - 4.
        # Zero states give zero error on both the retry and the remainder.
        run = _profile_case(joinpath(REPO, "tests", "profile"), "singular")
        _, r = _run_profiled!(run)
        PR.require_run_success(run)
        _agrees_with_tape(run, r)
        leaf = _row(r, "leaves", "chem_leaf")
        @test (leaf["singular"], leaf["rejected"], leaf["steps"]) == (1, 1, 3)
        @test (leaf["jacobians"], leaf["factorizations"]) == (3, 4)

        # Earlier version-1 reports did not record singular rejections.
        delete!(leaf, "singular")
        @test occursin("N/A", sprint(io -> profile_table(io, r)))
    end

    @testset "scoped Rosenbrock leaf" begin
        model = joinpath(CONF, "toys", "reseact_mini.esm")
        for threads in (1, 2)
            run = _profile_case("reseact_mini", "cell"; tspan = (79200.0, 79500.0), threads, model)
            threads == 1 && (run.root.children[2].scope.capacity = 1)
            _, r = _run_profiled!(run)
            PR.require_run_success(run)
            _agrees_with_tape(run, r)
            leaf = _row(r, "leaves", "root/chem")
            attempts = leaf["steps"] + leaf["rejected"]
            @test attempts > 0
            @test leaf["factorizations"] == attempts
            # One Jacobian a step: an attempt after a rejection keeps it.
            @test leaf["rejected"] > 0
            @test leaf["jacobians"] == leaf["steps"]
            docs = Dict(d["document"] => d["served"] for d in r["documents"] if d["at"] == "lanes")
            @test docs["chemistry.rhs"] > 0
            @test docs["chemistry.jacobian"] == leaf["steps"]
        end
    end

    @testset "failed limit after a leading solve" begin
        run = _profile_case("toy_solve_limit", "after")
        run.limits.entries[1] = 0.0
        _, r = _run_profiled!(run)
        @test run.retcode == "DtLessThanMin"
        root = _row(r, "nodes", "root")
        child = _row(r, "nodes", "root/z_solve")
        @test root["invocations"] == child["invocations"] == 1
        @test root["seconds"] >= child["seconds"] > 0
        @test root["self_seconds"] >= 0
    end
end
