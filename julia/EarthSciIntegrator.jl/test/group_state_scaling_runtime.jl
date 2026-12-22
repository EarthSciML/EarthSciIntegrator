# A grouped subcycle's nodes write their targets into the state the group
# owns (D278, spec/methods.md §18.4): what a node invocation inside a group
# allocates does not grow with the number of cells. When each invocation
# copied the whole model state, it grew linearly with the cells, and a
# step's cost with their square.

using EarthSciIntegrator
using Test
using JSON
@isdefined(REPO) || include("paths.jl")

const GSS = EarthSciIntegrator
const GSS_FIX = joinpath(PFIX, "toy_subcycle_groups")

"""The plan of toy_subcycle_groups' `limits` case over `n` cells, every cell the first's parameters."""
function _gss_plan(n)
    config = JSON.parsefile(joinpath(GSS_FIX, "limits.run.json"))
    model = JSON.parsefile(joinpath(GSS_FIX, config["model"]))
    model["index_sets"]["cell"]["size"] = n
    v = model["models"]["Box"]["variables"]
    v["c"]["default"] = fill(0.25, n)
    v["s"]["default"] = fill(1.0, n)
    dir = mktempdir()
    write(joinpath(dir, "model.esm"), JSON.json(model))
    config["model"] = "model.esm"
    write(joinpath(dir, "run.json"), JSON.json(config))
    out = joinpath(dir, "plan")
    mkpath(out)
    GSS.write_plan(GSS.plan(joinpath(dir, "run.json")), out)
    return out
end

"""Bytes a forward run allocates per invocation of the subcycle's solve and leaf, and the number of invocations."""
function _gss_bytes_per_invocation(out)
    GSS.forward!(first(GSS.build_plan_run(out)))   # compiles
    run, _ = GSS.build_plan_run(out)
    bytes = @allocated GSS.forward!(run; history = true)
    @test run.retcode == "Success"
    # Each substep of each group runs the solve and then the leaf.
    k = 2 * count(r -> r isa GSS.SolveRecord, run.tape.records)
    return bytes / k, k
end

@testset "a group's node invocation allocates independently of the cells (D278)" begin
    check = isdefined(GSS, :GROUP_WRITE_CHECK) ? GSS.GROUP_WRITE_CHECK[] : false
    isdefined(GSS, :GROUP_WRITE_CHECK) && (GSS.GROUP_WRITE_CHECK[] = false)
    try
        n = 256
        small, k1 = _gss_bytes_per_invocation(_gss_plan(n))
        large, k4 = _gss_bytes_per_invocation(_gss_plan(4n))
        # Four times the groups, so four times the invocations.
        @test k4 == 4 * k1
        # A copy of the model state per invocation would make `large` about
        # 12 KiB more than `small` at these sizes.
        @test large <= 1.25 * small
    finally
        isdefined(GSS, :GROUP_WRITE_CHECK) && (GSS.GROUP_WRITE_CHECK[] = check)
    end
end
