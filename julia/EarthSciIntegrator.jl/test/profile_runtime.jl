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
    PR.write_plan(PR.plan(joinpath(PFIX, fixture, "$case.run.json"); tspan), out)
    run, _ = PR.build_plan_run(out; threads, model)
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
    @test (s["jacobians"], s["factorizations"], s["start_evaluations"], s["observed_evaluations"]) == (0, 0, 2, 0)
    docs = Dict("$(d["document"])@$(d["at"])" => (d["evaluations"], d["served"]) for d in r["documents"])
    # Passes 5 to 9 evaluate the residual and the frozen observeds at cell 2 alone.
    @test docs["salt.residual@cells"] == (5, 5)
    @test docs["salt.frozen_residual@cells"][2] == 5
    io = IOBuffer()
    profile_table(io, r)
    @test occursin("schedule nodes account for", String(take!(io)))
    file = tempname() * ".json"
    profile_write_json(file, r)
    @test JSON.parsefile(file)["solves"][1]["iterations"] == 9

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
            @test leaf["jacobians"] == leaf["factorizations"] == attempts
            docs = Dict(d["document"] => d["served"] for d in r["documents"] if d["at"] == "lanes")
            @test docs["chemistry.rhs"] > 0
            @test docs["chemistry.jacobian"] == attempts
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
