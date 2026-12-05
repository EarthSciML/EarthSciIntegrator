# The plan cache (spec/plan.md §11, D195): a hit writes the files a plan
# writes, any change to an input misses, a damaged entry is replaced, and the
# scan follows every ref.

using EarthSciIntegrator: plan, plan_into, write_plan
using Test

@isdefined(REPO) || include("paths.jl")

function _plan_tree(dir)
    out = Dict{String, Vector{UInt8}}()
    for (root, _, files) in walkdir(dir), f in files
        p = joinpath(root, f)
        out[relpath(p, dir)] = read(p)
    end
    return out
end

@testset "plan cache" begin
    work = mktempdir()
    case = joinpath(work, "case")
    mkpath(case)
    for f in ("model.esm", "frozen.run.json")
        cp(joinpath(PFIX, "assembly_inline", f), joinpath(case, f))
    end
    rc = joinpath(case, "frozen.run.json")
    cache = joinpath(work, "cache")
    write_plan(plan(rc), joinpath(work, "plain"))
    want = _plan_tree(joinpath(work, "plain"))

    @test plan_into(rc, joinpath(work, "a"); cache) === :miss
    @test _plan_tree(joinpath(work, "a")) == want
    @test plan_into(rc, joinpath(work, "b"); cache) === :hit
    @test _plan_tree(joinpath(work, "b")) == want
    @test plan_into(rc, joinpath(work, "off"); cache = nothing) === :off
    @test _plan_tree(joinpath(work, "off")) == want

    # A damaged entry misses and is replaced.
    m = EarthSciIntegrator.plan_cache_manifest(rc)
    key = EarthSciIntegrator.plan_cache_key(m)
    write(joinpath(cache, "v1", key, "files", "plan.json"), "{}")
    @test plan_into(rc, joinpath(work, "c"); cache) === :miss
    @test _plan_tree(joinpath(work, "c")) == want
    @test plan_into(rc, joinpath(work, "c"); cache) === :hit

    # Any change to the run config or the model, or to the options, is a new key.
    write(rc, read(rc, String) * "\n")
    k2 = EarthSciIntegrator.plan_cache_key(EarthSciIntegrator.plan_cache_manifest(rc))
    @test k2 != key
    @test plan_into(rc, joinpath(work, "d"); cache) === :miss
    write(joinpath(case, "model.esm"), read(joinpath(case, "model.esm"), String) * "\n")
    @test EarthSciIntegrator.plan_cache_key(EarthSciIntegrator.plan_cache_manifest(rc)) != k2
    @test EarthSciIntegrator.plan_cache_key(EarthSciIntegrator.plan_cache_manifest(rc; validate = "full")) !=
        EarthSciIntegrator.plan_cache_key(EarthSciIntegrator.plan_cache_manifest(rc))
    @test all(n -> length(n) == 64, readdir(joinpath(cache, "v1")))

    # The scan: every `ref`, `${VAR}` expanded, bundled refs skipped; a ref
    # that names no file, or a URL, gives no key.
    lib = joinpath(work, "scan", "lib")
    mkpath(lib)
    root = joinpath(work, "scan", "root.esm")
    write(root, """{"models": {"A": {"subsystems": {"B": {"ref": "lib/b.esm"}, "S": {"ref": "esm:std/interp.esm"}}}}}""")
    write(joinpath(lib, "b.esm"), """{"imports": [{"ref": "\${ESI_CACHE_TEST_LIB}/c.esm"}, {"ref": "./c.esm"}]}""")
    write(joinpath(lib, "c.esm"), "not json")
    srcrc = joinpath(work, "scan", "x.run.json")
    write(srcrc, """{"esm_integrator": "0.1.0", "model": "root.esm"}""")
    withenv("ESI_CACHE_TEST_LIB" => lib) do
        m = EarthSciIntegrator.plan_cache_manifest(srcrc)
        @test m isa AbstractDict
        @test [basename(f["path"]) for f in m["files"]] == ["b.esm", "c.esm", "root.esm"]
        @test m["environment"]["ESI_CACHE_TEST_LIB"] == lib
        write(joinpath(lib, "b.esm"), """{"ref": "missing.esm"}""")
        @test occursin("names no file", EarthSciIntegrator.plan_cache_manifest(srcrc))
        write(joinpath(lib, "b.esm"), """{"ref": "https://example.org/x.esm"}""")
        @test occursin("URL", EarthSciIntegrator.plan_cache_manifest(srcrc))
    end
end
