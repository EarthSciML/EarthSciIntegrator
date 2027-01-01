# A step after the first is to allocate nothing (EarthSciML/EarthSciIntegrator#394).
# The runtime is not there yet: `ALLOWED` is what such a step of three small
# plans allocates now. It may only be lowered: a change that allocates less
# lowers its figures here as well, and at zero the table goes.
module StepAllocations

using EarthSciIntegrator, JSON, Test
const E = EarthSciIntegrator
const PLANS = joinpath(@__DIR__, "..", "..", "..", "tests", "conformance", "plans", "fixtures")

"""The run of one plan fixture over ten steps; `edit!` may change its run config."""
function built(dir, case, edit!)
    config = JSON.parsefile(joinpath(PLANS, dir, case))
    config["model"] = abspath(joinpath(PLANS, dir, config["model"]))
    config["time"] = Dict("start" => 0, "duration" => 10 * config["step"]["dt"])
    edit!(config)
    return mktempdir() do tmp
        path = joinpath(tmp, "run.json")
        write(path, JSON.json(config))
        E.write_plan(E.plan(path), mkpath(joinpath(tmp, "plan")))
        first(E.build_plan_run(joinpath(tmp, "plan")))
    end
end

"""
Bytes that each of the steps 6 to 10 allocates: what a run of that many steps
allocates less what one a step shorter does, so that neither the first step nor
the start and end of a run count. A run ends with its list of step bounds.
"""
function later_steps(run)
    bounds = copy(run.bounds)
    bytes(steps) = (append!(empty!(run.bounds), view(bounds, 1:(steps + 1))); @allocated E.forward!(run))
    bytes(10)   # compiles
    bytes(10)
    return diff([minimum(_ -> bytes(steps), 1:3) for steps in 5:10])
end

sparse!(config) = config["schedule"]["sequence"][1]["subcycle"]["sequence"][1]["linsolve"] = "sparse_block_lu"

const CASES = (
    ("error-controlled substeps of groups", "toy_regime_locate", "locate.run.json", sparse!),
    ("relaxation of groups, fixed rule", "box_relax_group", "grouped.run.json", identity),
    ("Newton with blocks, fixed rule", "section_blocks", "newton_block.run.json", identity),
)

function measured()
    # The checks of the other tests allocate; a run does not make them.
    scopes, writes = E._PARAM_CHECKS[], E.GROUP_WRITE_CHECK[]
    E.check_parameter_scopes!(false)
    E.GROUP_WRITE_CHECK[] = false
    try
        return [minimum(later_steps(built(dir, case, edit!))) for (_, dir, case, edit!) in CASES]
    finally
        E.check_parameter_scopes!(scopes)
        E.GROUP_WRITE_CHECK[] = writes
    end
end

# The least of the steps 6 to 10, in the order of `CASES`: the highest of the
# settings `-O0 --check-bounds=yes`, `--check-bounds=yes` and none, each with one
# and four threads and measured 100 times. Julia's arrays take other sizes from
# 1.11 on. All figures were the same each time but the first on 1.13, which was
# 48 bytes lower in 60 of 100 measurements; the 48 added there allow for as much
# the other way.
const ALLOWED = VERSION < v"1.11" ? (1_164_800, 58_560, 299_520) : (1_003_664 + 48, 52_000, 279_216)

@testset "what a step after the first allocates" begin
    for ((name, _...), bytes, allowed) in zip(CASES, measured(), ALLOWED)
        @testset "$name" begin
            @test bytes <= allowed
        end
    end
end

end
