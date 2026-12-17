# The plan cache (spec/plan.md §11, D195): a hit writes the files a plan
# writes, any change to an input misses, a damaged entry is replaced, and the
# scan follows every ref.

using EarthSciIntegrator: plan, plan_into, write_plan
using JSON
using Test

@isdefined(REPO) || include("paths.jl")

@testset "time bands use contiguous document slots" begin
    EI = EarthSciIntegrator
    fixture = joinpath(PFIX, "field_source")
    model = JSON.parsefile(joinpath(fixture, "model.esm"))
    model["index_sets"]["cell"]["size"] = 64
    model["index_sets"]["level"] = Dict("kind" => "interval", "size" => 64)
    box = model["models"]["Box"]
    push!(box["variables"]["u"]["shape"], "level")
    eq = only(box["equations"])
    eq["rhs"]["output_idx"] = ["i", "j"]
    eq["rhs"]["ranges"]["j"] = Dict("from" => "level")
    eq["rhs"]["expr"] = "t"
    rc = JSON.parsefile(joinpath(fixture, "auto.run.json"))
    delete!(rc, "adjoint")
    rc["schedule"]["alg"] = "Rodas4"
    rc["schedule"]["linsolve"] = "dense_lu"
    mktempdir() do dir
        write(joinpath(dir, "model.esm"), JSON.json(model))
        cfg = joinpath(dir, "run.json")
        write(cfg, JSON.json(rc))
        out = joinpath(dir, "plan")
        write_plan(plan(cfg), out)
        pp = EI.plan_problem(out)
        op = pp.prob.operators["source"]
        entry = pp.plan["operators"]["source"]
        # Isolate time-band setup from Jacobian scattering and native compilation.
        rebuild() = EI.planned_operator("source", entry, pp.layout, op.rhs, nothing, op.time; nparams = length(pp.prob.p))
        built = rebuild()
        @test built.time_points == [
            (1, op.time.slots["JacobianEval.J_1[$i,$j]"], i + 64 * (j - 1)) for j in 1:64 for i in 1:64
        ]
        # Allow space for the scatter points and vector growth. Per-cell name
        # formatting and parsing would allocate several times this budget.
        @test (@allocated rebuild()) < 128 * length(built.time_points)
    end
end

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

    @test plan_into(rc, joinpath(work, "values-miss"); bandvalues = true, cache) === :miss
    @test plan_into(rc, joinpath(work, "values-hit"); bandvalues = true, cache) === :hit
    @test isdir(joinpath(work, "values-miss", "validation"))
    @test isdir(joinpath(work, "values-hit", "validation"))
    @test _plan_tree(joinpath(work, "values-miss")) == _plan_tree(joinpath(work, "values-hit"))

    # The interval key uses the same conversion as the planner.
    rational_time = (1 // 2, 121 // 2)
    @test plan_into(rc, joinpath(work, "time-miss"); tspan = rational_time, cache) === :miss
    @test plan_into(rc, joinpath(work, "time-hit"); tspan = (0.5, 60.5), cache) === :hit
    @test _plan_tree(joinpath(work, "time-miss")) == _plan_tree(joinpath(work, "time-hit"))

    # A config's lexical name is part of the plan, even when the bytes are shared.
    if !Sys.iswindows()
        alias = joinpath(case, "alias.run.json")
        symlink(rc, alias)
        @test plan_into(alias, joinpath(work, "alias"); cache) === :miss
        @test JSON.parsefile(joinpath(work, "alias", "plan.json"))["inputs"]["run_config"]["path"] == "alias.run.json"
    end

    # A damaged entry misses and is replaced.
    m = EarthSciIntegrator.plan_cache_manifest(rc)
    key = EarthSciIntegrator.plan_cache_key(m)
    write(joinpath(cache, "v1", key, "files", "plan.json"), "{}")
    @test plan_into(rc, joinpath(work, "c"); cache) === :miss
    @test _plan_tree(joinpath(work, "c")) == want
    @test plan_into(rc, joinpath(work, "c"); cache) === :hit
    entry = joinpath(cache, "v1", key, "entry.json")
    record = JSON.parsefile(entry)
    record["files"] = nothing
    write(entry, JSON.json(record))
    @test plan_into(rc, joinpath(work, "c"); cache) === :miss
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
    write(joinpath(lib, "c.esm"), "{}")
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

    # A source document can have different local dependencies at each mount.
    if !Sys.iswindows()
        left = mkpath(joinpath(work, "scan", "left"))
        right = mkpath(joinpath(work, "scan", "right"))
        shared = joinpath(work, "scan", "shared.esm")
        write(shared, """{"imports": [{"ref": "local.esm"}]}""")
        write(joinpath(root), """{"imports": [{"ref": "left/alias.esm"}, {"ref": "right/alias.esm"}]}""")
        for d in (left, right)
            symlink(shared, joinpath(d, "alias.esm"))
            write(joinpath(d, "local.esm"), "{}")
        end
        before = EarthSciIntegrator.plan_cache_manifest(srcrc)
        @test Set(f["path"] for f in before["files"]) == Set(
            [
                root, joinpath(left, "alias.esm"), joinpath(left, "local.esm"),
                joinpath(right, "alias.esm"), joinpath(right, "local.esm"),
            ]
        )
        write(joinpath(left, "local.esm"), "{ }")
        @test EarthSciIntegrator.plan_cache_manifest(srcrc) != before
    end

    # Fingerprinting a checkout ignores outputs and explicitly nested caches.
    package = mkpath(joinpath(work, "package"))
    source = mkpath(joinpath(package, "src"))
    code = joinpath(source, "Package.jl")
    write(code, "module Package; end")
    baseline = EarthSciIntegrator._tree_hash(package)
    nested_cache = mkpath(joinpath(source, ".cache", "v1"))
    entry_name = repeat("a", 64)
    entry_dir = mkpath(joinpath(nested_cache, entry_name))
    write(joinpath(entry_dir, "entry.json"), "{}")
    out_dir = mkpath(joinpath(source, "out"))
    write(joinpath(out_dir, "plan.json"), "{}")
    write(joinpath(out_dir, "plan.report.json"), "{}")
    @test EarthSciIntegrator._tree_hash(package, nested_cache, out_dir) == baseline
    @test EarthSciIntegrator._tree_hash(package) == baseline
    write(code, "module Package; answer = 42; end")
    @test EarthSciIntegrator._tree_hash(package, nested_cache, out_dir) != baseline
end

# A whole-domain document has millions of state elements; its slot map and the
# canonical layout's element names are held per variable rather than per
# element, and behave as the per-element dictionary and name list did.
@testset "compact document slots and canonical layout names" begin
    EI = EarthSciIntegrator
    s = EI.DocSlots(Dict("a" => (1, [2, 3]), "b" => (7, Int[]), "e" => (8, [0])), ["a", "b", "e"], 7)
    full = Dict("a[$i,$j]" => 1 + (i - 1) + 2 * (j - 1) for i in 1:2, j in 1:3)
    full["b"] = 7
    @test length(s) == 7
    @test Dict(s) == full
    @test all(s[k] == v for (k, v) in full)
    @test !haskey(s, "a[3,1]") && !haskey(s, "a[1]") && !haskey(s, "a") && !haskey(s, "b[1]") && !haskey(s, "c")
    @test get(s, "a[0,1]", -1) == -1 && get(() -> -2, s, "a[x,1]") == -2
    @test_throws KeyError s["e[1]"]
    @test EI.block_slots(s, "a") == 1:6 && EI.block_slots(s, "c") === nothing

    # The build's layout check compares EarthSciAST's StateLayout with the
    # slots block by block, and agrees with the element-by-element check.
    vm = EI.EarthSciAST.StateLayout(["s"], ["a" => ([1, 1], [2, 3]), "b" => ([1], [2])])
    ok = EI.DocSlots(Dict("s" => (1, Int[]), "a" => (2, [2, 3]), "b" => (8, [2])), ["s", "a", "b"], 9)
    @test Dict(String(k) => Int(v) for (k, v) in vm) == Dict(ok)
    @test EI.same_layout(ok, vm)
    moved = EI.DocSlots(Dict("s" => (1, Int[]), "b" => (2, [2]), "a" => (4, [2, 3])), ["s", "b", "a"], 9)
    @test !EI.same_layout(moved, vm)
    @test !EI.same_layout(EI.DocSlots(Dict("s" => (1, Int[]), "a" => (2, [3, 2]), "b" => (8, [2])), ["s", "a", "b"], 9), vm)
    halo = EI.EarthSciAST.StateLayout(["s"], ["a" => ([0, 1], [1, 3]), "b" => ([1], [2])])
    @test !EI.same_layout(ok, halo)
    @test !EI.same_layout(ok, Dict(ok))

    ext = Dict("y" => [2], "x" => [2, 2], "s" => Int[], "z" => [0], "w" => [1])
    L = EI.DofLayout(ext)
    names = String[]
    for v in sort!(collect(keys(ext)))
        append!(names, EI.element_name(v, c) for c in EI.cells(ext[v]))
    end
    @test collect(L.names) == names
    @test all(L.offset[v] == findfirst(n -> n == v || startswith(n, v * "["), names) - 1 for v in ("s", "w", "x", "y"))
    @test L.names == EI.DofLayout(copy(ext)).names
    @test L.names != EI.DofLayout(Dict("y" => [2])).names

    # Positions of one layout's elements in another: whole variables where
    # their extents agree, element by element where they do not.
    Lf = EI.DofLayout(Dict("x" => [2, 2], "y" => [3], "s" => Int[], "w" => [1], "z" => [0], "F" => [2]))
    Ls = EI.DofLayout(Dict("x" => [2, 2], "y" => [2], "s" => Int[], "w" => [1], "z" => [0]))
    at = Dict(n => i for (i, n) in enumerate(Lf.names))
    @test EI.layout_positions(n -> error(n), Lf, Ls) == [at[n] for n in Ls.names]
    @test_throws ErrorException EI.layout_positions(n -> error(n), Ls, Lf)
end
