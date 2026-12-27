using EarthSciIntegrator
using ForwardDiff
using JSON
using Test

check_parameter_scopes!(true)
EarthSciIntegrator.GROUP_WRITE_CHECK[] = true

@testset verbose = true "Planner" begin
    for file in ("planner_pure.jl", "planner.jl", "planner_fixtures.jl")
        @testset "$file" begin
            include(file)
        end
    end
end
