@testset "results directory lifecycle" begin
    # Only the child exits, so we can inspect what Julia cleaned up.
    mktempdir() do root
        code = """
            include(ARGS[1])
            delete!(ENV, "EARTHSCIINTEGRATOR_RESULTS")
            delete!(ENV, "EARTHSCIINTEGRATOR_KEEP_RESULTS")
            a, b = results_dir(), results_dir()
            @assert isdir(a) && isdir(b)
            ENV["EARTHSCIINTEGRATOR_KEEP_RESULTS"] = "1"
            kept = results_dir()
            ENV["EARTHSCIINTEGRATOR_RESULTS"] = ARGS[2]
            @assert results_dir() == ARGS[2]
            println(a)
            println(b)
            println(kept)
            """
        paths = joinpath(@__DIR__, "paths.jl")
        cmd = `$(Base.julia_cmd()) --startup-file=no -e $code $paths $root`
        message, a, b, kept = readlines(addenv(cmd, "TMPDIR" => root))
        @test a != b
        @test !ispath(a)
        @test !ispath(b)
        @test isdir(kept)
        @test occursin(kept, message)
    end
end
