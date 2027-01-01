# A step after the first is to allocate nothing (EarthSciML/EarthSciIntegrator#394).
# The runtime is not there yet: `ALLOWED` is what such a step of three small
# plans allocates now. A change that lowers a figure lowers it here as well, and
# none may raise one; at zero the table goes. Julia's arrays take other sizes
# from 1.11 on, and `-O0` with bounds checks allocates a little more than a plain
# run: each figure is the highest of a version's build settings, and the same
# from run to run, with one thread and with four.
module StepAllocations

using EarthSciIntegrator, JSON, Test
const E = EarthSciIntegrator
const PLANS = joinpath(@__DIR__, "..", "..", "..", "tests", "conformance", "plans", "fixtures")

"""The run of one plan fixture over `steps` steps; `edit!` may change its run config."""
function built(dir, case, steps, edit! = identity)
    config = JSON.parsefile(joinpath(PLANS, dir, case))
    config["model"] = abspath(joinpath(PLANS, dir, config["model"]))
    config["time"] = Dict("start" => 0, "duration" => steps * config["step"]["dt"])
    edit!(config)
    return mktempdir() do tmp
        path = joinpath(tmp, "run.json")
        write(path, JSON.json(config))
        E.write_plan(E.plan(path), mkpath(joinpath(tmp, "plan")))
        first(E.build_plan_run(joinpath(tmp, "plan")))
    end
end

"""
Bytes the sixth step allocates: a run of six steps less one of five, so that
neither the first step nor the start and end of a run count. Each run is made
twice before it is measured, so that compiling does not count either.
"""
function later_step(dir, case, edit! = identity)
    bytes = map((5, 6)) do steps
        run = built(dir, case, steps, edit!)
        E.forward!(run)
        E.forward!(run)
        # Other tasks may allocate beside a run, never less than the run itself.
        minimum(_ -> (@allocated E.forward!(run)), 1:3)
    end
    return bytes[2] - bytes[1]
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
        return [later_step(dir, case, edit!) for (_, dir, case, edit!) in CASES]
    finally
        E.check_parameter_scopes!(scopes)
        E.GROUP_WRITE_CHECK[] = writes
    end
end

const ALLOWED = VERSION < v"1.11" ? (1_164_800, 58_560, 300_400) : (1_003_664, 52_000, 280_096)

@testset "what a step after the first allocates" begin
    for ((name, _...), bytes, allowed) in zip(CASES, measured(), ALLOWED)
        @testset "$name" begin
            @test bytes <= allowed
        end
    end
end

end
