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
        vars = [CR.ColumnVar(th, nl, ncols, ncols), CR.ColumnVar(w, nl + 1, ncols, ncols)]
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

    # Three variables on x × lev that do not couple, each tridiagonal in its
    # column plus a full first column (every level reads level 0, as a
    # surface flux does): level-major interleaving makes kl = 3(nv - 1), the
    # variable-major order nv - 1, and the layout takes the narrower one
    # (operator-interface.md §4). Its solve equals the level-major layout's
    # bitwise. The Rust counterpart is linalg.rs's
    # banded_layout_takes_the_variable_major_order_when_narrower.
    @testset "variable-major order when narrower" begin
        ncols, nv, nvar = 3, 6, 3
        n = ncols * nv * nvar
        vars = [CR.ColumnVar(i * ncols * nv, nv, ncols, ncols) for i in 0:(nvar - 1)]
        dd(i, k, c) = i * ncols * nv + k * ncols + c
        entries = Tuple{Int, Int}[]
        for i in 0:(nvar - 1), c in 0:(ncols - 1), k in 0:(nv - 1)
            for kk in max(k - 1, 0):min(k + 1, nv - 1)
                push!(entries, (dd(i, k, c), dd(i, kk, c)))
            end
            push!(entries, (dd(i, k, c), dd(i, 0, c)))
        end
        s = CR.column_layout(n, ncols, vars, entries)
        @test (s.kl, s.ku) == (nv - 1, 1)
        lm = CR.ColumnStructure(ncols, nvar, nv, ncols, nvar * (nv - 1), nvar)
        @test (2s.kl + s.ku + 1) < (2lm.kl + lm.ku + 1)
        rng = MersenneTwister(23)
        J, Jl = CR.BandedJacobian{Float64}(s), CR.BandedJacobian{Float64}(lm)
        for (a, b) in entries
            v = 2 * rand(rng) - 1
            CR.addentry!(J, a + 1, b + 1, v)
            CR.addentry!(Jl, a + 1, b + 1, v)
        end
        @test CR.todense(J) == CR.todense(Jl)
        for α in (2.0, 7.0)
            F, Fl = CR.lu_factor(CR.form_W(J, α), true), CR.lu_factor(CR.form_W(Jl, α), true)
            b = 2 .* rand(rng, n) .- 1
            @test CR.lu_solve(F, b) == CR.lu_solve(Fl, b)
            @test CR.lu_solve_transpose(F, b) == CR.lu_solve_transpose(Fl, b)
            @test isapprox(CR.lu_solve(F, b), (α * I - CR.todense(J)) \ b; rtol = 1.0e-12)
        end
    end

    # D268: a particle state over x × lev × comp beside a number over x ×
    # lev, every element mixed on its own (tridiagonal over its levels):
    # level-major gives kl = ku = w + 1, variable-major w, element-major 1,
    # and the layout takes element-major. Its solves equal the level-major
    # layout's bitwise. The Rust counterpart is linalg.rs's
    # banded_layout_takes_the_element_major_order_when_narrower.
    @testset "element-major order when narrower" begin
        ncols, nv, w = 2, 7, 4
        rlen = ncols * nv * w
        vars = [
            CR.ColumnVar(0, [(ncols, :horizontal), (nv, :vertical), (w, :other)]),
            CR.ColumnVar(rlen, nv, ncols, ncols),
        ]
        frozen = rlen + ncols * nv
        n = frozen + 1
        dd(e, k, c) = e * ncols * nv + k * ncols + c
        entries = Tuple{Int, Int}[]
        for e in 0:w, c in 0:(ncols - 1), k in 0:(nv - 1)
            for kk in max(k - 1, 0):min(k + 1, nv - 1)
                push!(entries, (dd(e, k, c), dd(e, kk, c)))
            end
        end
        # A frozen DOF's couplings use leaf indices in every order.
        push!(entries, (frozen - 1, frozen), (0, frozen), (frozen - 1, frozen))
        s = CR.column_layout(n, ncols, vars, entries)
        @test (s.kl, s.ku) == (1, 1)
        @test s.couplings == [(0, frozen), (frozen - 1, frozen)]
        column = [(v, CR.column_nv(v)) for v in vars]
        m = nv * (w + 1)
        function in_order(order)
            t = CR._column_tables(n, ncols, m, 0, nv, column, CR.ColumnVar[], order)
            tw = CR._column_widths(t, entries)
            return CR.ColumnStructure(ncols, m, 0, tw[1], tw[2], t.dof, t.slot, t.decoupled, tw[3])
        end
        vm, lm = in_order(:variable), in_order(:level)
        @test (vm.kl, vm.ku) == (w, w)
        @test (lm.kl, lm.ku) == (w + 1, w + 1)
        rng = MersenneTwister(31)
        J, Jl = CR.BandedJacobian{Float64}(s), CR.BandedJacobian{Float64}(lm)
        for (a, b) in entries
            v = 2 * rand(rng) - 1
            CR.addentry!(J, a + 1, b + 1, v)
            CR.addentry!(Jl, a + 1, b + 1, v)
        end
        @test CR.todense(J) == CR.todense(Jl)
        for α in (0.5, 2.0, 7.0)
            F, Fl = CR.lu_factor(CR.form_W(J, α), true), CR.lu_factor(CR.form_W(Jl, α), true)
            b = 2 .* rand(rng, n) .- 1
            x, xl = CR.lu_solve(F, b), CR.lu_solve(Fl, b)
            xt, xtl = CR.lu_solve_transpose(F, b), CR.lu_solve_transpose(Fl, b)
            @test all(isfinite, x) && isequal(x, xl)
            @test all(isfinite, xt) && isequal(xt, xtl)
        end
    end

    @testset "element-major must not increase elimination work" begin
        nv, w = 59, 128
        vars = [CR.ColumnVar(0, [(w, :other), (nv, :vertical)])]
        entries = Tuple{Int, Int}[]
        for k in 0:(nv - 1), e in 0:(w - 1)
            r = k * w + e
            k + 1 < nv && push!(entries, (r, r + w))
            e > 0 && push!(entries, (r, r - 1))
        end
        t = CR._column_tables(nv * w, 1, nv * w, 0, nv, [(only(vars), nv)], CR.ColumnVar[], :element)
        kl, ku, _ = CR._column_widths(t, entries)
        @test (kl, ku) == (nv, 1)
        s = CR.column_layout(nv * w, 1, vars, entries)
        @test (s.kl, s.ku) == (1, w)
        @test 2kl + ku < 2s.kl + s.ku
    end

    @testset "band order can change the sign of zero" begin
        vars = [CR.ColumnVar(0, [(2, :other), (2, :vertical)])]
        entries = [(0, 2), (2, 0), (1, 3), (3, 1)]
        s = CR.column_layout(4, 1, vars, entries)
        # The level-major indices are already in leaf order.
        lm = CR.ColumnStructure(1, 1, 4, 1, 2, 2)
        F = CR.lu_factor(CR.form_W(CR.BandedJacobian{Float64}(s), 1.0), true)
        Fl = CR.lu_factor(CR.form_W(CR.BandedJacobian{Float64}(lm), 1.0), true)
        b = [1.0, -0.0, -1.0, -1.0]
        x, xl = CR.lu_solve(F, b), CR.lu_solve(Fl, b)
        @test x == xl == b
        @test signbit(x[2])
        @test !signbit(xl[2])
    end

    @testset "bordered columns preserve the order of Schur sums" begin
        vars = [CR.ColumnVar(0, 2, 1, 1), CR.ColumnVar(2, 2, 1, 1), CR.ColumnVar(4, [(1, :horizontal)])]
        large = 2.0^54
        entries = [
            (0, 0, 1.0), (1, 1, 1.0), (2, 2, 1.0), (3, 3, 1.0), (3, 2, 1.0),
            (0, 4, large), (1, 4, 1.0), (2, 4, -large), (3, 4, -large),
            (4, 0, 1.0), (4, 1, 1.0), (4, 2, 1.0),
        ]
        s = CR.column_layout(5, 1, vars, ((r, c) for (r, c, _) in entries))
        # Level-major sums `large - large + 1`. Variable-major saves two
        # storage rows but rounds `large + 1 - large` to zero.
        @test (s.kl, s.ku) == (2, 0)
        W = CR.BandedJacobian{Float64}(s)
        for (r, c, v) in entries
            CR.addentry!(W, r + 1, c + 1, v)
        end
        F = CR.lu_factor(W, true)
        @test CR.issuccess_lu(F)
        @test CR.lu_solve(F, [0.0, 0.0, 0.0, 0.0, 1.0]) == [large, 1.0, -large, 0.0, -1.0]
    end

    # Other axes inside a level and a bordered column (D191): n on x × lev ×
    # bin, r on lev × bin × comp × x (the horizontal axis last) and w on x ×
    # lev_nodes in the bands, the per-column scalar Tsk on x and Ts on x × soil
    # in the border, and a decoupled q on x × lev. Against dense_lu on the
    # whole leaf, to roundoff, with and without a mass mask on a border DOF.
    # The Rust counterpart is linalg.rs's banded_lu_other_axes_and_border.
    @testset "other axes and a border" begin
        ncols, q, n = 2, 18, 68
        vars = [
            CR.ColumnVar(0, [(2, :horizontal)]),
            CR.ColumnVar(2, [(2, :horizontal), (2, :other)]),
            CR.ColumnVar(6, [(2, :horizontal), (3, :vertical), (2, :other)]),
            CR.ColumnVar(24, [(3, :vertical), (2, :other), (3, :other), (2, :horizontal)]),
            CR.ColumnVar(60, [(2, :horizontal), (4, :vertical)]),
        ]
        probe = CR.column_layout(n, ncols, vars, ())
        @test (probe.m, probe.nbd) == (28, 3)
        @test probe.decoupled == collect(q:(q + 5))
        # Level 0 of column 0: n's two bins, r's six elements, w's face.
        @test CR.column_local(probe, 12) == (0, 1)
        @test CR.column_local(probe, 24 + 3) == (0, 3)
        @test CR.column_local(probe, 60) == (0, 8)
        # Level 1 of column 1 starts with n at bin 0; the top face is last.
        @test CR.column_local(probe, 6 + 1 + 2) == (1, 9)
        @test CR.column_local(probe, 60 + 1 + 2 * 3) == (1, 27)
        @test CR.column_border_local(probe, 1) == (1, 0)
        @test CR.column_border_local(probe, 2 + 1 + 2) == (1, 2)
        @test CR.column_local(probe, 1) === nothing
        entries = Tuple{Int, Int}[]
        for col in 0:(ncols - 1)
            m, nb = probe.m, probe.nbd
            for a in 0:(m - 1)
                for c in max(0, a - 7):min(m - 1, a + 7)
                    push!(entries, (CR.column_dof(probe, col, a), CR.column_dof(probe, col, c)))
                end
                for j in 0:(nb - 1)
                    push!(entries, (CR.column_dof(probe, col, a), CR.column_border_dof(probe, col, j)))
                    push!(entries, (CR.column_border_dof(probe, col, j), CR.column_dof(probe, col, a)))
                end
            end
            for i in 0:(nb - 1)
                for j in 0:(nb - 1)
                    push!(entries, (CR.column_border_dof(probe, col, i), CR.column_border_dof(probe, col, j)))
                end
                push!(entries, (CR.column_border_dof(probe, col, i), q + col))
            end
            push!(entries, (CR.column_dof(probe, col, 0), q + col + 2))
        end
        s = CR.column_layout(n, ncols, vars, entries)
        @test (s.kl, s.ku) == (7, 7)
        @test length(s.couplings) == 4ncols
        # A border entry across columns, and a variable over other horizontal positions.
        @test CR.column_layout(n, ncols, vars, [(CR.column_border_dof(probe, 0, 0), CR.column_dof(probe, 1, 0))]) isa String
        bad = copy(vars)
        bad[2] = CR.ColumnVar(2, [(4, :horizontal)])
        @test CR.column_layout(n, ncols, bad, ()) isa String
        rng = MersenneTwister(17)
        J = CR.BandedJacobian{Float64}(s)
        Jd = zeros(n, n)
        for (a, b) in entries
            v = 2 * rand(rng) - 1
            CR.addentry!(J, a + 1, b + 1, v)
            Jd[a + 1, b + 1] += v
        end
        @test CR.todense(J) == Jd
        mass = falses(n)
        mass[CR.column_border_dof(s, 1, 1) + 1] = true
        for (α, mk) in ((2.0, nothing), (7.0, nothing), (7.0, mass))
            F = CR.lu_factor(CR.form_W(J, α, mk), true)
            @test CR.issuccess_lu(F)
            Wd = -copy(Jd)
            for i in 1:n
                (mk === nothing || !mk[i]) && (Wd[i, i] += α)
            end
            b = 2 .* rand(rng, n) .- 1
            @test isapprox(CR.lu_solve(F, b), Wd \ b; rtol = 1.0e-11)
            @test isapprox(CR.lu_solve_transpose(F, b), transpose(Wd) \ b; rtol = 1.0e-11)
        end
    end

    @testset "a singular band uses a border row as a pivot" begin
        vars = [CR.ColumnVar(0, 2, 2, 2), CR.ColumnVar(4, [(2, :horizontal)])]
        entries = [(6, 6, 2.0), (4, 6, -12.0), (1, 6, 1.0)]
        # A later band pivot fails in column 0, after its band has been
        # overwritten. Column 1 still uses the Schur complement.
        for (dofs, block) in (
                    ((0, 2, 4), [1.0 1.0 2.0; 2.0 2.0 5.0; 3.0 6.0 4.0]),
                    ((1, 3, 5), [4.0 1.0 2.0; 1.0 5.0 1.0; 3.0 2.0 6.0]),
                ),
                (i, r) in enumerate(dofs), (j, c) in enumerate(dofs)
            push!(entries, (r, c, block[i, j]))
        end
        s = CR.column_layout(7, 2, vars, ((r, c) for (r, c, _) in entries))
        W = CR.BandedJacobian{Float64}(s)
        for (r, c, v) in entries
            CR.addentry!(W, r + 1, c + 1, v)
        end
        Wd = CR.todense(W)
        F = CR.lu_factor(W, true)
        @test CR.issuccess_lu(F)
        @test F.rs == CR.lu_factor(copy(Wd), true).rs
        @test haskey(F.dense_columns, 0)
        @test !haskey(F.dense_columns, 1)
        rhs = [2.0, 7.0, -1.0, 3.0, 5.0, -2.0, 4.0]
        @test CR.lu_solve(F, rhs) ≈ Wd \ rhs
        @test CR.lu_solve_transpose(F, rhs) ≈ transpose(Wd) \ rhs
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
    CR.forward!(run; history = true)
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

# A column leaf whose states have other axes inside a level and states without
# a vertical axis in a border (D191; toy_column_mixed): n on x × lev × bin, r on
# x × lev × bin × comp and w on x × lev_nodes share each column's level-major
# order; Ts on x × soil and Tsk on x are frozen-only and decoupled in `mixed`,
# and in each column's border when `land` is in the leaf. With no horizontal
# axis (`single`) x is an other axis and the leaf one column. The Rust
# counterpart is rust/earthsci-integrator/tests/column_runtime.rs.
@testset "column_mixed $case" for (case, layout) in (
        ("mixed", (2, 22, 0, 13, 13, 12, 36)),
        ("linearized", (2, 22, 0, 13, 13, 12, 36)),
        ("bordered", (2, 22, 3, 13, 13, 6, 24)),
        ("auto", (2, 22, 3, 13, 13, 6, 24)),
        ("single", (1, 44, 6, 26, 26, 6, 24)),
    )
    run, pp = _column_run(case; fixture = "toy_column_mixed")
    @test run.retcode == "Success"
    leaf = only(l for l in _leaves(run.root) if l.linsolve.kind === :banded)
    st = CR.structure(leaf.ops)
    @test st isa CR.ColumnStructure
    @test (st.ncols, st.m, st.nbd, st.kl, st.ku, length(st.decoupled), length(st.couplings)) == layout
    ref, _ = _column_run(case; linsolve = Dict("dense_lu" => Dict()), fixture = "toy_column_mixed")
    @test ref.retcode == "Success"
    u, ur = run.outputs[end][2], ref.outputs[end][2]
    @test isapprox(u, ur; rtol = 1.0e-12)
    @test length(run.tape.records) == length(ref.tape.records)
    @test u != run.outputs[1][2]
end
