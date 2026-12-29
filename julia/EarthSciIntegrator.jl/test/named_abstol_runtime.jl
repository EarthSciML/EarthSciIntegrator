# Named absolute tolerances (spec/run-config.md §4.2) on toy_scaled_decay
# (spec/toy-problems.md §1.23): `x` is `y` divided by a power of two at each
# level and its tolerance is `y`'s divided by the same number, so every step of
# `x` is `y`'s, bit for bit. As rust/earthsci-integrator/tests/named_abstol_runtime.rs.

using EarthSciIntegrator
using Test
using JSON
@isdefined(REPO) || include("paths.jl")

const _NA_CASES = ("leaf", "leaf_cell", "group_limits", "group_tolerance")

function _na_build(case; edit = (run, model) -> nothing)
    M = EarthSciIntegrator
    dir, out = mktempdir(), mktempdir()
    run = JSON.parsefile(joinpath(PFIX, "toy_scaled_decay", "$case.run.json"))
    model = JSON.parsefile(joinpath(PFIX, "toy_scaled_decay", run["model"]))
    edit(run, model)
    run["model"] = "model.esm"
    write(joinpath(dir, "model.esm"), JSON.json(model))
    write(joinpath(dir, "run.json"), JSON.json(run))
    M.write_plan(M.plan(joinpath(dir, "run.json")), out)
    r, _ = M.build_plan_run(out)
    return r
end

function _na_run(case; kw...)
    M = EarthSciIntegrator
    r = _na_build(case; kw...)
    M.forward!(r; history = true)
    m = repeat([1.0, 4.0, 1024.0]; inner = 2)
    at(name) = M.variable_dofs(r.prob, name)
    ys = [u[at("Box.y")] for (_, u) in r.outputs]
    xs = [u[at("Box.x")] .* m for (_, u) in r.outputs]
    return ys, xs, (r.accepted, r.rejected), (r.retcode, r.failure)
end

# Every node's `abstol`, wherever the case gives it: `f(k, value)` for node `k`.
function _na_abstols!(f, run)
    for (k, node) in enumerate(run["schedule"]["sequence"])
        for at in (("control",), ("subcycle", "control"), ("tolerance",))
            c = foldl((d, key) -> d === nothing ? nothing : get(d, key, nothing), at; init = node)
            c !== nothing && haskey(c, "abstol") && (c["abstol"] = f(k, c["abstol"]))
        end
    end
    return
end

# `Box.tol` made `a` times the state `state` of kind 1, less a constant.
function _na_of_state!(model, state, less)
    eq = only(e for e in model["models"]["Box"]["equations"] if e["lhs"] == "tol")
    index = Dict("op" => "index", "args" => Any[state, 1, "l"])
    eq["rhs"]["expr"] = Dict("op" => "-", "args" => Any[Dict("op" => "*", "args" => Any["a", index]), less])
    return
end

@testset "named absolute tolerance: $case" for case in _NA_CASES
    @testset "a scaled state takes the unscaled steps" begin
        y, x, steps, (code, _) = _na_run(case)
        @test code == "Success"
        @test y == x
        # One number for every level is another criterion.
        y1, x1, other = _na_run(case; edit = (r, _) -> _na_abstols!((_, v) -> v isa Real ? v : 1.0e-6, r))
        @test y1 == y
        @test x1 != x
        @test other != steps
    end
    @testset "a tolerance may depend on the state" begin
        of(state, node) = _na_run(
            case; edit = (r, m) -> begin
                _na_of_state!(m, state, 0.0)
                # The other tight enough for the smallest level of `x`: a looser one
                # lets a step cross to where the exact solution leaves every bound.
                _na_abstols!((k, _) -> k == node ? Dict("Box.$state" => "Box.tol") : (0.001, 1.0e-6)[k], r)
            end
        )
        @test of("y", 1)[1] == of("x", 2)[2]
    end
    @testset "a value that is not positive ends the run" begin
        failure(edit) = _na_run(case; edit)[4]
        code, zero_a = failure((_, m) -> m["models"]["Box"]["variables"]["a"]["default"] = 0.0)
        @test code == "InvalidTolerance"
        @test occursin("absolute tolerance Box.tol", zero_a)
        @test occursin("at Box.x[1, 1]", zero_a)
        # `y[1, 1]` falls through 0.9 within the first macro step: the
        # tolerance of `x`, whose node runs first, fails at the second.
        code, falls = failure() do r, m
            _na_of_state!(m, "y", 0.0009)
            _na_abstols!((_, v) -> v isa Real ? v : Dict("Box.x" => "Box.tol"), r)
            reverse!(r["schedule"]["sequence"])
        end
        @test code == "InvalidTolerance"
        @test occursin("at t = 0.5", falls)
    end
end

@testset "tolerance reads invocation bindings" for case in ("leaf", "leaf_cell", "group_limits"), kind in ("node", "macro")
    result = _na_run(
        case; edit = (r, m) -> begin
            m["models"]["Box"]["variables"]["a"]["default"] = 0.0
            node = r["schedule"]["sequence"][2]
            leaf = get(node, "subcycle", node)
            leaf["bind_dt"] = Dict("Box.a" => kind)
        end
    )
    @test result[4][1] == "Success"
end

@testset "a group selects one level of a mixed tolerance" begin
    M = EarthSciIntegrator
    r = _na_build("group_tolerance")
    node = last(r.root.children)
    named = last(node.tol)[3]
    @test length(only(named.fdofs)) == 1
    @test [node.writes[3][i] for (i, _, _, _) in named.at] == node.errdofs[3]
    x, y = (M.variable_dofs(r.prob, n) for n in ("Box.x", "Box.y"))
    ds = sort([x[5], x[6], y[6]])
    a, n = M.resolve_abstol(r.prob, Dict("Box.x" => "Box.tol", "Box.y" => 0.001), Dict("Box.x" => [2]), ds, "mixed")
    @test a[findfirst(==(y[6]), ds)] == 0.001
    @test n.fdofs == named.fdofs
end
