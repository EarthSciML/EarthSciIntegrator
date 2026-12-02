# The banded column solve (D131; spec/operator-interface.md §4, spec/methods.md
# §4.2) and the column toy (spec/toy-problems.md §1.12).

using EarthSciIntegrator
using Test
using Random: MersenneTwister
using LinearAlgebra: I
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

    # Mixed shapes (D153): th on 4 levels and w on its 5 faces in 3 columns
    # (shapes [x, lev] and [x, lev_nodes], stride 3), a decoupled scalar s and
    # a decoupled [x, soil] state that the columns read. Against dense_lu on
    # the whole leaf, to roundoff (0-based leaf indices throughout).
    @testset "mixed shapes and decoupled DOFs" begin
        ncols, nl = 3, 4
        s0, soil = 0, 1
        th = soil + 2ncols
        w = th + ncols * nl
        n = w + ncols * (nl + 1)
        thd(i, k) = th + i + ncols * k
        wd(i, k) = w + i + ncols * k
        entries = Tuple{Int, Int}[]
        for i in 0:(ncols - 1)
            for k in 0:(nl - 1)
                push!(entries, (thd(i, k), thd(i, k)), (thd(i, k), wd(i, k)), (thd(i, k), wd(i, k + 1)), (thd(i, k), s0))
            end
            for k in 0:nl
                push!(entries, (wd(i, k), wd(i, k)))
                k > 0 && push!(entries, (wd(i, k), thd(i, k - 1)))
                k < nl && push!(entries, (wd(i, k), thd(i, k)))
            end
            push!(entries, (thd(i, 0), soil + i), (wd(i, 0), soil + ncols + i))
        end
        vars = [CR.ColumnVar(th, nl, ncols), CR.ColumnVar(w, nl + 1, ncols)]
        s = CR.column_layout(n, ncols, vars, entries)
        @test s isa CR.ColumnStructure
        @test s.m == 2nl + 1
        @test s.decoupled == collect(0:(th - 1))
        @test CR.column_local(s, thd(1, 2)) == (1, 4)
        @test CR.column_local(s, wd(1, 2)) == (1, 5)
        @test CR.column_local(s, wd(2, nl)) == (2, 2nl)
        @test CR.column_local(s, s0) === nothing
        @test (s.kl, s.ku) == (3, 3)
        @test length(s.couplings) == ncols * (nl + 2)
        @test CR.column_layout(n, ncols, vars, [(thd(0, 0), thd(1, 0))]) isa String
        @test CR.column_layout(n, ncols, vars, [(s0, thd(1, 0))]) isa String
        rng = MersenneTwister(5)
        J = CR.BandedJacobian{Float64}(s)
        Jd = zeros(n, n)
        for (a, b) in entries
            v = 2 * rand(rng) - 1
            CR.addentry!(J, a + 1, b + 1, v)
            Jd[a + 1, b + 1] += v
        end
        CR.addentry!(J, s0 + 1, s0 + 1, 0.0)
        @test CR.todense(J) == Jd
        @test_throws ArgumentError CR.addentry!(J, s0 + 1, thd(0, 0) + 1, 1.0)
        for α in (0.3, 7.0)
            F = CR.lu_factor(CR.form_W(J, α), true)
            @test CR.issuccess_lu(F)
            Wd = α * I - Jd
            b = 2 .* rand(rng, n) .- 1
            @test isapprox(CR.lu_solve(F, b), Wd \ b; rtol = 1.0e-12)
            @test isapprox(CR.lu_solve_transpose(F, b), transpose(Wd) \ b; rtol = 1.0e-12)
        end
        # An algebraic decoupled row (mass 0) is singular.
        mass = falses(n)
        mass[s0 + 1] = true
        @test !CR.issuccess_lu(CR.lu_factor(CR.form_W(J, 1.0, mass), true))
    end
end

"""Plan fixture `fixture`'s `case` (with `linsolve` replaced when given), run it, and return the run and its problem."""
function _column_run(case; linsolve = nothing, fixture = "toy_column_imex")
    dir = mktempdir()
    fx = joinpath(PFIX, fixture)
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
    @test (st.ncols, st.m, st.kl, st.ku) == (4, 12, 2, 2)
    @test isempty(st.decoupled)
    ref, _ = _column_run(case; linsolve = Dict("dense_lu" => Dict()))
    @test ref.retcode == "Success"
    u, ur = run.outputs[end][2], ref.outputs[end][2]
    @test isapprox(u, ur; rtol = 1.0e-12)
    @test length(run.tape.records) == length(ref.tape.records)
    u0 = run.outputs[1][2]
    @test isapprox(sum(u), sum(u0); rtol = 1.0e-12)
end

# A column leaf whose states are not one shape (D153; toy_column_staggered):
# th on x × lev and w on its faces x × lev_nodes share each column's
# level-major order, and q, Ts and Tsk, which only the frozen operator phys
# writes, are decoupled, q coupled into th's rows. The Rust counterpart is
# rust/earthsci-integrator/tests/column_runtime.rs.
@testset "column_staggered $case" for case in ("trbdf2", "rodas4", "linearized")
    run, pp = _column_run(case; fixture = "toy_column_staggered")
    @test run.retcode == "Success"
    leaf = only(l for l in _leaves(run.root) if l.linsolve.kind === :banded)
    st = CR.structure(leaf.ops)
    @test st isa CR.ColumnStructure
    # 3 columns of 4 levels of th and 5 faces of w; q (12), Ts (6) and Tsk
    # decoupled; th_k reads w_k and w_{k+1}, w_k reads th_{k-1} and th_k, so
    # kl = ku = 3; th's 12 rows read q.
    @test (st.ncols, st.m, st.kl, st.ku) == (3, 9, 3, 3)
    @test length(st.decoupled) == 19
    @test length(st.couplings) == 12
    ref, _ = _column_run(case; linsolve = Dict("dense_lu" => Dict()), fixture = "toy_column_staggered")
    @test ref.retcode == "Success"
    u, ur = run.outputs[end][2], ref.outputs[end][2]
    @test isapprox(u, ur; rtol = 1.0e-12)
    @test length(run.tape.records) == length(ref.tape.records)
end
