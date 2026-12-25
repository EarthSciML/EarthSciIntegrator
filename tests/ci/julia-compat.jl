using Pkg
using Test
using TOML

const PACKAGE = joinpath(@__DIR__, "..", "..", "julia", "EarthSciIntegrator.jl")

@testset "EarthSciAST compatibility floor" begin
    for path in (joinpath(PACKAGE, "Project.toml"), joinpath(PACKAGE, "test", "Project.toml"))
        @testset "$path" begin
            compat = Pkg.Types.read_project(path).compat["EarthSciAST"].val
            @test v"0.22.0" ∉ compat
            @test v"0.23.0" in compat
        end
    end
end

@testset "Both planners pin the same EarthSciASTDiff patch" begin
    pin = TOML.parsefile(joinpath(PACKAGE, "Project.toml"))["compat"]["EarthSciASTDiff"]
    @test occursin(r"^=\d+\.\d+\.\d+$", pin)
    for crate in ("earthsci-integrator", "earthsci-integrator-planner")
        path = joinpath(@__DIR__, "..", "..", "rust", crate, "Cargo.toml")
        @test TOML.parsefile(path)["dependencies"]["earthsci-astdiff"] == pin
    end
end
