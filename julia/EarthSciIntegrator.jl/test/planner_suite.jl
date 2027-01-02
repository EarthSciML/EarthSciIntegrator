using EarthSciIntegrator
using ForwardDiff
using JSON
using Test

check_parameter_scopes!(true)
EarthSciIntegrator.GROUP_WRITE_CHECK[] = true

@testset verbose = true "Planner and runtime tests" begin
    for file in (
            "planner_pure.jl",
            "planner.jl",
            "planner_fixtures.jl",
            "map_limit_runtime.jl",
            "named_abstol_runtime.jl",
            "subcycle_groups_runtime.jl",
            "held_outside_group_runtime.jl",
            "tolerance_trials_runtime.jl",
            "group_lanes_runtime.jl",
            "kept_chord_runtime.jl",
            "group_state_scaling_runtime.jl",
            "profile_runtime.jl",
            "pure_outputs_runtime.jl",
            "held_runtime.jl",
            "kept_observeds_runtime.jl",
            "solve_invariants_runtime.jl",
            "algebraic_runtime.jl",
            "cell_block_runtime.jl",
        )
        @testset "$file" begin
            include(file)
        end
    end
end
