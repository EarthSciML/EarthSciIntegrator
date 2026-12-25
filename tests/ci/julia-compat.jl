using Pkg
using Test

const PACKAGE = joinpath(@__DIR__, "..", "..", "julia", "EarthSciIntegrator.jl")

@testset "EarthSciAST compatibility floor" begin
    for path in (joinpath(PACKAGE, "Project.toml"), joinpath(PACKAGE, "test", "Project.toml"))
        @testset "$path" begin
            compat = Pkg.Types.read_project(path).compat["EarthSciAST"].val
            @test v"0.21.1" ∉ compat
            @test v"0.22.0" ∉ compat
            @test v"0.23.0" in compat
        end
    end
end
