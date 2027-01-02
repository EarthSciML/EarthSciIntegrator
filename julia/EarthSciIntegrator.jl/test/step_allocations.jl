# A step after the first is to allocate nothing (EarthSciML/EarthSciIntegrator#394).
# The runtime is not there yet: `ALLOWED` is what such a step of three small
# plans allocates now. It may only be lowered: a change that allocates less
# lowers its figures here as well, and at zero the table goes.
module StepAllocations

using EarthSciIntegrator, JSON, Test
const E = EarthSciIntegrator
const PLANS = joinpath(@__DIR__, "..", "..", "..", "tests", "conformance", "plans", "fixtures")

@testset "sparse buffers on pool hits, replay and consecutive trial reuses" begin
    ls = E.LinsolveSpec(:sparse_block_lu, true)
    order = ls.sparse_order
    cycle(cache) = E._give_scratch!(cache, E._take_scratch!(cache))
    cycle(order)
    hit = @allocated cycle(order)
    empty!(order.spare.scratch)
    miss = @allocated cycle(order)
    @test hit < miss

    ctx = E.RosenbrockContext(E.ForcedDecay(), ls, E.BlockDiagonalStructure(1, 1), true, Int[])
    m = E.method_for(E.TABLEAUS["ROS2"])
    u, p = [2.0], [1.0, 3.0]
    cache = E.TrialJacobians(0.0, nothing, true)
    task_local_storage(:esi_jac_reuse, cache) do
        task_local_storage(:esi_jac_leaf, ("leaf", Float64[], p)) do
            J, _, _ = E.rosenbrock_linearization(m, ctx, u, p, 0.0, 0.5)
            entries = only(order.spare.entries)
            for t in (0.5, 1.0)
                @test first(E.rosenbrock_linearization(m, ctx, u, p, t, 0.5)) === cache.leaves["leaf"][1].J
                @test only(order.spare.entries) === entries
            end
            E.with_kept_steps() do
                E.kept_room().left = 0
                before = length(order.spare.matrices)
                for _ in 1:3
                    @test E.factor_W(J, 0.5, ls).original === nothing
                end
                @test length(order.spare.matrices) == before
            end
        end
    end
end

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

# The least of the steps 6 to 10, in the order of `CASES`, measured ten times
# where the suite runs this file (`-O0 --check-bounds=yes`, four threads): the
# highest of each. Every figure was the same each time but the first on 1.13,
# which took three values up to 48 bytes apart. Julia's arrays take other sizes
# from 1.11 on. Run alone, this file gives lower figures on 1.13: part of the
# difference comes with the number of entries in the caller's task storage, and
# the cause of the rest is not known.
#
# A limit of the method: a step is the difference of two run lengths, so what
# the shorter run allocates by chance lowers it. That is why each length is run
# three times first. Without the kept buffers of a Rosenbrock step the first
# figure is well above its ceiling.
const ALLOWED = VERSION < v"1.11" ? (1_161_824, 58_560, 299_520) : (1_015_728, 52_800, 281_056)

@testset "what a step after the first allocates" begin
    for ((name, _...), bytes, allowed) in zip(CASES, measured(), ALLOWED)
        @testset "$name" begin
            @test bytes <= allowed
        end
    end
end

end
