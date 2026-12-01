# The banded column solve (D131; spec/operator-interface.md §4, spec/methods.md
# §4.2) and the column toy (spec/toy-problems.md §1.12).

using EarthSciIntegrator
using Test
using Random: MersenneTwister
using JSON
@isdefined(REPO) || include("paths.jl")

const CR = EarthSciIntegrator

@testset "banded column solve" begin
    @testset "banded LU against dense_lu per column ($ncols, $n, $nv, $stride, $kl, $ku)" for (ncols, n, nv, stride, kl, ku) in (
            (1, 1, 7, 1, 1, 1), (3, 1, 6, 3, 2, 0), (2, 2, 5, 1, 3, 1), (4, 3, 4, 2, 5, 2), (2, 2, 6, 2, 1, 4),
        )
        rng = MersenneTwister(ncols + 10n + 100kl + 1000ku)
        s = CR.ColumnStructure(ncols, n, nv, stride, kl, ku)
        m, N = n * nv, ncols * n * nv
        J = CR.BandedJacobian{Float64}(s)
        for col in 0:(ncols - 1), a in 0:(m - 1), b in 0:(m - 1)
            -ku <= a - b <= kl || continue
            ra, cb = CR.column_dof(s, col, a), CR.column_dof(s, col, b)
            @test CR.column_local(s, ra) == (col, a)
            CR.addentry!(J, ra + 1, cb + 1, 2 * rand(rng) - 1)
        end
        # An entry outside the band, or across columns, is an error, never dropped.
        ku + 1 <= m - 1 && @test_throws ArgumentError CR.addentry!(J, CR.column_dof(s, 0, 0) + 1, CR.column_dof(s, 0, ku + 1) + 1, 1.0)
        ncols > 1 && @test_throws ArgumentError CR.addentry!(J, CR.column_dof(s, 0, 0) + 1, CR.column_dof(s, 1, 0) + 1, 1.0)
        W = CR.form_W(J, 0.3)
        Wd = CR.todense(W)                # before lu_factor, which factors W in place
        F = CR.lu_factor(W, true)
        @test CR.issuccess_lu(F)
        b = 2 .* rand(rng, N) .- 1
        x, xt = CR.lu_solve(F, b), CR.lu_solve_transpose(F, b)
        swaps = 0
        for col in 0:(ncols - 1)
            d = [CR.column_dof(s, col, l) + 1 for l in 0:(m - 1)]
            Fd = CR.lu_factor(Wd[d, d], true)
            @test F.perm[(col * m + 1):((col + 1) * m)] .+ 1 == Fd.perm
            swaps += count(k -> Fd.perm[k] != k, 1:m)
            @test x[d] == CR.lu_solve(Fd, b[d])          # bitwise (methods.md §4.2)
            @test isapprox(xt[d], CR.lu_solve_transpose(Fd, b[d]); rtol = 1.0e-12)
        end
        @test Wd * x ≈ b
        @test transpose(Wd) * xt ≈ b
    end
end

"""Plan toy_column_imex `case` (with `linsolve` replaced when given), run it, and return the run and its problem."""
function _column_run(case; linsolve = nothing)
    dir = mktempdir()
    fx = joinpath(PFIX, "toy_column_imex")
    cp(joinpath(fx, "model.esm"), joinpath(dir, "model.esm"))
    rc = JSON.parsefile(joinpath(fx, "$case.run.json"))
    if linsolve !== nothing
        sch = rc["schedule"]
        leaf = haskey(sch, "sequence") ? sch["sequence"][end] : sch
        leaf["linsolve"] = linsolve
    end
    write(joinpath(dir, "$case.run.json"), JSON.json(rc))
    out = mktempdir()
    CR.write_plan(CR.plan(joinpath(dir, "$case.run.json")), out)
    run, pp = CR.build_plan_run(out)
    CR.forward!(run)
    return run, pp
end

"""Every `LeafNode` reachable from `x` through its fields."""
function _leaves(x, acc = Any[], seen = IdDict())
    haskey(seen, x) && return acc
    seen[x] = true
    x isa CR.LeafNode && return push!(acc, x)
    if x isa AbstractVector || x isa Tuple
        foreach(y -> _leaves(y, acc, seen), x)
    elseif isstructtype(typeof(x)) && !(x isa AbstractArray || x isa AbstractDict || x isa Module || x isa Function)
        for f in fieldnames(typeof(x))
            isdefined(x, f) && _leaves(getfield(x, f), acc, seen)
        end
    end
    return acc
end

@testset "column_imex $case" for case in ("rodas4", "trbdf2", "imex")
    run, pp = _column_run(case)
    @test run.retcode == "Success"
    # The implicit leaf solves per column: two variables, A and B, coupled at
    # one level, so kl = ku = 2 in level-major order (toy-problems.md §1.12).
    leaf = only(l for l in _leaves(run.root) if l.linsolve.kind === :banded)
    st = CR.structure(leaf.ops)
    @test st isa CR.ColumnStructure
    @test (st.ncols, st.n, st.nv, st.kl, st.ku) == (4, 2, 6, 2, 2)
    ref, _ = _column_run(case; linsolve = Dict("dense_lu" => Dict()))
    @test ref.retcode == "Success"
    u, ur = run.outputs[end][2], ref.outputs[end][2]
    @test isapprox(u, ur; rtol = 1.0e-12)
    @test length(run.tape.records) == length(ref.tape.records)
    u0 = run.outputs[1][2]
    @test isapprox(sum(u), sum(u0); rtol = 1.0e-12)
end
