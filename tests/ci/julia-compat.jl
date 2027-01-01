using Pkg
using Test
using TOML

const PACKAGE = joinpath(@__DIR__, "..", "..", "julia", "EarthSciIntegrator.jl")

@testset "EarthSciAST compatibility floor" begin
    for crate in ("earthsci-integrator", "earthsci-integrator-planner")
        path = joinpath(@__DIR__, "..", "..", "rust", crate, "Cargo.toml")
        floor = TOML.parsefile(path)["dependencies"]["earthsci-ast"]["version"]
        @test VersionNumber(floor) >= v"0.23.2"
    end
    for path in (joinpath(PACKAGE, "Project.toml"), joinpath(PACKAGE, "test", "Project.toml"))
        @testset "$path" begin
            compat = Pkg.Types.read_project(path).compat["EarthSciAST"].val
            @test v"0.23.0" ∉ compat
            @test v"0.23.2" in compat
        end
    end
end

# A patch release of EarthSciAST may change the derived documents (0.23.1 changed one), which the
# planners must build alike (spec/README.md, "Upstream versions"). Rust's version is the one in
# its lock file; Julia has no committed manifest, so its `[compat]` pins that version.
@testset "Both planners build with the same EarthSciAST revision" begin
    lock = TOML.parsefile(joinpath(@__DIR__, "..", "..", "rust", "Cargo.lock"))
    locked = only(p for p in lock["package"] if p["name"] == "earthsci-ast")
    for path in (joinpath(PACKAGE, "Project.toml"), joinpath(PACKAGE, "test", "Project.toml"))
        @testset "$path" begin
            @test TOML.parsefile(path)["compat"]["EarthSciAST"] == "=" * locked["version"]
            ast = TOML.parsefile(path)["sources"]["EarthSciAST"]
            @test ast["subdir"] == "pkg/EarthSciAST.jl"
            @test locked["source"] == "git+$(ast["url"])?rev=$(ast["rev"])#$(ast["rev"])"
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
