# Rosenbrock family and linear solvers beyond what cases.json exercises: the
# LU arithmetic against LinearAlgebra, block_lu against dense_lu, the KPP
# methods' orders and adjoints, singular W, and the refusals.

using EarthSciIntegrator: LinsolveSpec, DenseJacobian, BlockJacobian, form_W, lu_factor, lu_solve, lu_solve_transpose,
    issuccess_lu, todense, RosenbrockMethod
import LinearAlgebra
using LinearAlgebra: I

@testset "Rosenbrock family" begin
    rng = Random.MersenneTwister(4242)

    @testset "block stage reuse across sizes, FSAL and estimation modes" begin
        E = EarthSciIntegrator
        m = E.method_for(TABLEAUS["Rosenbrock23"])
        ws = E.new_workspace(m)
        p = E.toy_problem("toy:photostationary_cells").p
        for nc in (3, 5, 2), pivot in (false, true), useft in (false, true)
            op = E.Photochemistry(nc)
            ctx = E.RosenbrockContext(op, E.LinsolveSpec(:block_lu, pivot), E.structure(op), useft, Int[])
            u = vcat(fill(10.0, nc), fill(5.0, nc), fill(40.0, nc))
            tol = E.Tolerances(1.0e-5, fill(1.0e-8, length(u)))
            for k in (nothing, fill(0.1, length(u))), estimate in (false, true)
                step(w, h = 0.5) = E.rosenbrock_step(m, ctx, u, p, 130.0, h, k, true, tol; estimate, workspace = w)
                expected, actual = step(nothing), step(ws)
                @test all(isequal(getfield(expected, f), getfield(actual, f)) for f in propertynames(expected))
                # The next attempt must not overwrite either returned array.
                u1, fsal = copy(actual.u), copy(actual.fsal)
                step(ws, 0.25)
                @test actual.u == u1 && actual.fsal == fsal
            end
        end
    end

    @testset "block stage arithmetic keeps concrete element types" begin
        m = EarthSciIntegrator.method_for(TABLEAUS["Rosenbrock23"])
        op = EarthSciIntegrator.Photochemistry(205)
        ctx = EarthSciIntegrator.RosenbrockContext(op, LinsolveSpec(:block_lu, true), EarthSciIntegrator.structure(op), true, Int[])
        u = repeat([10.0, 5.0, 40.0]; inner = 205)
        p = toy_problem("toy:photostationary_cells").p
        ws = EarthSciIntegrator.new_workspace(m)
        tol = EarthSciIntegrator.Tolerances(1.0e-5, fill(1.0e-8, length(u)))
        step() = EarthSciIntegrator.rosenbrock_step(m, ctx, u, p, 130.0, 0.5, nothing, true, tol; workspace = ws)
        step()
        # The result owns its end state and FSAL vector. Allow space for those
        # outputs and fixed overhead, while catching scalar boxing in the stages.
        @test (@allocated step()) < 6 * sizeof(u) + 16384
    end

    @testset "allocating Rosenbrock23 stages preserve promoted residuals" begin
        E = EarthSciIntegrator
        m = E.method_for(TABLEAUS["Rosenbrock23"])
        op = E.Photochemistry(2)
        ctx = E.RosenbrockContext(op, LinsolveSpec(:block_lu, true), E.structure(op), true, Int[])
        u = Float32[10, 11, 5, 6, 40, 42]
        p = Float32.(toy_problem("toy:photostationary_cells").p)
        fsal = fill(1 / 3, length(u))
        h = 0.5
        st = E.rosenbrock_stages(m, ctx, u, p, 130.0, h, fsal)
        dtγ = h * m.d[1]
        σ = inv(dtγ)
        k1 = lu_solve(st.F, fsal .+ dtγ .* st.ft) .* σ
        k2 = lu_solve(st.F, st.fv[2] .- k1) .* σ .+ k1
        @test st.k[1] == k1
        @test st.k[2] == k2
    end

    @testset "dense LU against LinearAlgebra" begin
        N = 7
        A = randn(rng, N, N)
        α = 3.5
        for pivot in (true, false)
            W = form_W(DenseJacobian(copy(A)), α)
            @test W == α * I - A
            F = lu_factor(copy(W), pivot)
            @test issuccess_lu(F)
            b = randn(rng, N)
            @test lu_solve(F, b) ≈ W \ b rtol = 1.0e-12
            @test lu_solve_transpose(F, b) ≈ W' \ b rtol = 1.0e-12
        end
        # Julia's generic_lufact! with RowMaximum on the row-equilibrated
        # matrix (D194) gives the same factors bitwise (LAPACK's blocked
        # getrf, which `lu` calls for Float64, does not). The row scales are
        # powers of two that put each row's largest magnitude in [1, 2).
        W = form_W(DenseJacobian(copy(A)), α)
        F = lu_factor(copy(W), true)
        @test all(i -> 1 <= maximum(abs, F.rs[i] .* W[i, :]) < 2, 1:N)
        @test all(r -> r == exp2(round(log2(r))), F.rs)
        G = LinearAlgebra.generic_lufact!(F.rs .* W, LinearAlgebra.RowMaximum())
        @test F.F == G.factors
        @test F.perm == G.ipiv
        # A zero pivot makes W singular.
        @test !issuccess_lu(lu_factor(zeros(3, 3), true))
        @test !issuccess_lu(lu_factor([0.0 1.0; 1.0 0.0], false))
        @test issuccess_lu(lu_factor([0.0 1.0; 1.0 0.0], true))
        # Dual numbers pass through.
        Wd = ForwardDiff.Dual.(W, 1.0)
        Fd = lu_factor(Wd, true)
        @test ForwardDiff.value.(lu_solve(Fd, ones(N))) ≈ W \ ones(N)
    end

    @testset "row equilibration (D194): the badly scaled ASTEM step" begin
        # One level of EqWeFiC's ASTEM leaf with the mass-transfer coefficient
        # frozen (D189), at the first linearized step (h = 35.6 s): nitrate of
        # sections 7 and 8 and chloride of section 8 (about 1e-11), then gaseous
        # HCl, HNO3 and NH3 (about 1e11). W = I/h - J. Unscaled partial pivoting
        # takes the gas rows' 1e17 entries as the particle columns' pivots and
        # loses the solution (a residual of about 4e4 in units of the states'
        # scales, against a right-hand side of 8). The Rust counterpart is
        # linalg.rs's row_equilibration_solves_the_badly_scaled_astem_step.
        E = EarthSciIntegrator
        h = 35.61938432419775
        Jm = [
            -0.043504948594975744 0.0 0.0 -4.097332095657873e-26 1.883882040953221e-26 5.830476610950344e-26
            0.0 -0.0005799325060119857 0.010323678719465457 -1.3444688696596941e-26 1.3352625158270894e-26 1.894608057426792e-26
            0.0 7.53674845026795e-5 -0.021089915436578652 2.7465727613909696e-26 -1.7352946407616464e-27 2.9513159436413845e-27
            0.0 -1730036948392662.0 4.841123885786668e17 -0.0011994909576799407 3.983314375788523e-8 -6.774653104812624e-8
            9.98642438498204e17 1.33121686307444e16 -2.369768043323153e17 1.2491483294050415e-6 -0.0009167710685150423 -1.7732689360594185e-6
            9.986424384982036e17 1.1582131682351736e16 2.471355842463515e17 -8.554908259887874e-7 -6.99111384137172e-7 -0.0017519955492881667
        ]
        f = [4.212418649395754e-15, -3.146819609047049e-15, -8.200739134587435e-16, -8759106.81600366, -131191973.67393093, 21305482.176278774]
        # W⁻¹ f to 20 digits (50-digit arithmetic on the Float64 W).
        xref = [5.8413838693782008791e-14, -1.1737458360901347317e-13, -1.6824798455466321204e-14, -299489308.66332410118, -4523168434.9678915062, 716196958.29397421162]
        σ = 1 / h
        W = [i == j ? σ - Jm[i, j] : -Jm[i, j] for i in 1:6, j in 1:6]
        # Componentwise backward error |W x - b| <= tol (|W| |x| + |b|).
        backward(A, x, b) = maximum(abs.(A * x .- b) ./ (abs.(A) * abs.(x) .+ abs.(b)))
        function check(name, J, lanes, at)
            for i in 1:6, j in 1:6
                (Jm[i, j] != 0 || i == j) || continue
                for c in 1:lanes
                    E.addentry!(J, at(i, c), at(j, c), Jm[i, j])
                end
            end
            F = E.factor_W(J, σ, LinsolveSpec(name, true))
            @test issuccess_lu(F)
            b = zeros(6 * lanes)
            for i in 1:6, c in 1:lanes
                b[at(i, c)] = f[i]
            end
            x, xt = lu_solve(F, b), lu_solve_transpose(F, b)
            for c in 1:lanes
                xc, xtc = [x[at(i, c)] for i in 1:6], [xt[at(i, c)] for i in 1:6]
                @test backward(W, xc, f) < 1.0e-13
                @test backward(transpose(W), xtc, f) < 1.0e-13
                @test maximum(abs.(xc .- xref) ./ abs.(xref)) < 1.0e-12
            end
        end
        check(:dense_lu, DenseJacobian{Float64}(6), 1, (i, c) -> i)
        check(:block_lu, BlockJacobian{Float64}(2, 6), 2, (i, c) -> (i - 1) * 2 + c)
        check(:block_lu, E.CellBlockJacobian{Float64}(E.cell_block_layout(6, [collect(1:6)])), 1, (i, c) -> i)
        check(:sparse_block_lu, E.SparseBlockJacobian{Float64}(E.BlockDiagonalStructure(1, 6), 6), 1, (i, c) -> i)
        check(:banded, E.BandedJacobian{Float64}(E.ColumnStructure(1, 6, 1, 1, 5, 5)), 1, (i, c) -> i)
        # The scales are powers of two putting each row's largest magnitude
        # in [1, 2), unless the row's smallest nonzero magnitude would leave
        # the normal range; a zero or non-finite row keeps 1; the scale is a
        # normal number of the type.
        @test E._row_scale(Float64, (1.999, 1.999)) == 1.0
        @test E._row_scale(Float64, (2.0, 2.0)) == 0.5
        @test E._row_scale(Float64, (9.986424384982036e17, 9.986424384982036e17)) == exp2(-59)
        @test E._row_scale(Float64, (1.0e-300, 1.0e-300)) == exp2(997)
        @test E._row_scale(Float64, (5.0e-324, 5.0e-324)) == exp2(1023)
        @test E._row_scale(Float64, (floatmax(Float64), floatmax(Float64))) == exp2(-1022)
        @test all(m -> E._row_scale(Float64, (m, m)) == 1.0, (0.0, Inf, NaN))
        @test E._row_scale(Float32, (1.0e-40, 1.0e-40)) === exp2(127.0f0)
        @test E._row_scale(Float32, (3.0e38, 3.0e38)) === exp2(-126.0f0)
        # The smallest nonzero entry stays normal, and the largest finite.
        @test E._row_scale(Float64, (exp2(300), exp2(-780))) == exp2(-242)
        @test E._row_scale(Float64, (exp2(1023), 5.0e-324)) == 1.0
    end

    @testset "equilibration retries when factors or substitutions leave range" begin
        E = EarthSciIntegrator
        function check(A, b, expected; transpose = false)
            cols = E.ColumnStructure(1, 2, 1, 1, 1, 1)
            cells = E.cell_block_layout(2, [[1, 2]])
            structures = (
                (DenseJacobian{Float64}(2), true),
                (BlockJacobian{Float64}(1, 2), true),
                (BlockJacobian{Float64}(1, 2), false),
                (E.CellBlockJacobian{Float64}(cells), true),
                (E.BandedJacobian{Float64}(cols), true),
                (E.SparseBlockJacobian{Float64}(E.BlockDiagonalStructure(1, 2), 2), true),
            )
            for (W, pivot) in structures
                for j in 1:2, i in 1:2
                    E.addentry!(W, i, j, A[i, j])
                end
                F = lu_factor(W isa DenseJacobian ? W.A : W, pivot)
                @test issuccess_lu(F)
                x = transpose ? lu_solve_transpose(F, b) : lu_solve(F, b)
                @test all(isapprox.(x, expected; rtol = 1.0e-15))
            end
        end
        p(e) = ldexp(1.0, e)
        tiny = nextfloat(0.0)
        m = p(1022)
        check([m (1 - p(-53)); m 1.0], [m, m], [1.0, 0.0])
        check([2.0 tiny; floatmin(Float64) 1.0], [p(100), 0.0], [p(99), -p(-923)])
        a = 1.5 * p(-1023)
        check([a 0.0; 0.0 1.0], [2.0, 0.0], [2 / a, 0.0])
        check([1.0 p(1000); 0.0 1.0], [p(-100), 0.0], [p(-100), 0.0])
        check([p(1023) 1.0; p(1023) 2.0], [0.0, 4.0], [-4.0, 4.0]; transpose = true)
        a = 1.5 * p(-1000)
        check([a a; a -a], [0.0, tiny], [p(-74) / 3, -p(-74) / 3]; transpose = true)
        min = floatmin(Float64)
        check([1.5 1.5; a -a], [min, min + tiny], [min / 1.5, -p(-74) / 3]; transpose = true)
        d(x, dx = 0.0) = ForwardDiff.Dual{Nothing}(x, dx)
        W = [d(p(1000)) d(0.0, p(-100)); d(0.0) d(1.0)]
        F = lu_factor(W, true)
        @test issuccess_lu(F)
        @test ForwardDiff.partials(lu_solve(F, [d(0.0), d(p(100))])[1], 1) == -p(-1000)
    end

    @testset "block LU over the lane-innermost layout" begin
        nc, n = 5, 3
        B = BlockJacobian{Float64}(nc, n, randn(rng, n * n * nc))
        α = 2.0
        for pivot in (true, false)
            Wb = form_W(B, α)
            D = todense(Wb)
            Fb = lu_factor(Wb, pivot)
            @test issuccess_lu(Fb)
            b = randn(rng, nc * n)
            @test lu_solve(Fb, b) ≈ D \ b rtol = 1.0e-12
            @test lu_solve_transpose(Fb, b) ≈ D' \ b rtol = 1.0e-12
            # The same arithmetic per cell as the dense LU of that cell's block, bitwise.
            Fd = lu_factor(form_W(DenseJacobian(todense(B)), α), pivot)
            @test lu_solve(Fb, b) == lu_solve(Fd, b)
        end
        # One singular lane makes W singular.
        data = randn(rng, n * n * nc)
        for i in 0:(n - 1), j in 0:(n - 1)
            data[(i * n + j) * nc + 3] = 0.0
        end
        @test !issuccess_lu(lu_factor(form_W(BlockJacobian{Float64}(nc, n, data), 0.0), false))
    end

    base(alg; kw...) = Dict{String, Any}(
        "esm_integrator" => "0.1.0", "model" => "toy:forced_decay",
        "schedule" => Dict{String, Any}("leaf" => "decay", "alg" => alg, (String(k) => v for (k, v) in kw)...), "step" => Dict("dt" => 2)
    )

    @testset "KPP methods: order and adjoint on forced_decay" begin
        prob = toy_problem("toy:forced_decay")
        exact = prob.exact(2.0)[1]
        for (alg, p) in (("KPP_Ros2", 2), ("KPP_Ros3", 3), ("KPP_Ros4", 4), ("KPP_Rodas3", 3), ("KPP_Rodas4", 4))
            dts = alg == "KPP_Ros2" ? [0.025, 0.0125, 0.00625, 0.003125] : [0.1, 0.05, 0.025, 0.0125]
            errs = [abs(forward!(build_run(base(alg; dt = dt); tspan = (0, 2))).u[1] - exact) for dt in dts]
            x, y = log.(dts), log.(errs)
            slope = sum((x .- mean(x)) .* (y .- mean(y))) / sum((x .- mean(x)) .^ 2)
            @test slope >= p - 0.3
            # Adaptive with a gradient: the adjoint against ForwardDiff on the frozen tape.
            cfg = base(alg; control = Dict("reltol" => 1.0e-6, "abstol" => 1.0e-8))
            cfg["adjoint"] = Dict("functional" => Dict("sum" => "u", "over" => "final"), "wrt" => ["u0", "params:numeric"])
            run = forward!(build_run(cfg; tspan = (0, 2)))
            @test run.retcode == "Success"
            J, ū0, p̄ = gradient(run)
            g = ForwardDiff.gradient(x -> replay(run, x[1:1], x[2:3])[1][1], vcat(run.u0, run.p))
            @test isapprox(vcat(ū0, p̄), g; rtol = 1.0e-12)
        end
    end

    @testset "f reuse: a stage whose time and state equal an earlier stage's (D264)" begin
        gains = String[]
        for (name, tab) in TABLEAUS
            (tab.family === :rosenbrock && tab.form !== :rosenbrock23) || continue
            m = RosenbrockMethod(tab)
            # Stage i's state is uₙ + Σ_{j<i} Aᵢⱼ kⱼ: compare whole rows of A.
            for i in 1:m.s
                equal = [e for e in 1:(i - 1) if m.c[i] == m.c[e] && m.A[i, :] == m.A[e, :]]
                @test m.reuse_f[i] == !isempty(equal)
                if m.reuse_f[i]
                    # The equal stage is always the previous one: one f value is held.
                    @test equal == [i - 1]
                    push!(gains, "$name $i")
                end
            end
        end
        @test sort(gains) == ["KPP_Rodas3 2", "KPP_Ros3 3", "KPP_Ros4 4", "ROS3P 3", "Rodas3 2"]
        # One f per stage except reused ones: ROS3P at fixed dt takes 2 per step.
        run = forward!(build_run(base("ROS3P"; dt = 0.5); tspan = (0, 2)))
        @test run.nf == 2 * 4
        # Rodas3 reuses its first stage's f in its second: 3 per step.
        run = forward!(build_run(base("Rodas3"; dt = 0.5); tspan = (0, 2)))
        @test run.nf == 3 * 4
        # Rosenbrock23 evaluates f(u_{n+1}) every step, fixed dt included (first same as last).
        run = forward!(build_run(base("Rosenbrock23"; dt = 0.5); tspan = (0, 2)))
        @test run.nf == 1 + 2 * 4
    end

    @testset "Rodas3 stage state reuse with domain checking" begin
        E = EarthSciIntegrator
        op = E.ForcedDecay()
        ctx = E.RosenbrockContext(op, LinsolveSpec(:dense_lu, true), E.structure(op), true, [1])
        p = toy_problem("toy:forced_decay").p
        for alg in ("Rodas3", "KPP_Rodas3")
            m = RosenbrockMethod(TABLEAUS[alg])
            st = E.rosenbrock_stages(m, ctx, [-1.0], p, 0.0, 0.5)
            @test st.U[2] === st.U[1]
            for buffers in (st.U, st.fv)
                @test E._owned_bytes(buffers) == sizeof(buffers) + (m.s - 1) * sizeof(buffers[1])
            end
            @test st.violation
        end
    end

    @testset "a step on a reused matrix that leaves a non-finite state is retaken (D273)" begin
        # forced_decay has J = -k: with k = 1e200 and a trial start's
        # Jacobian of 0, the first stage is of order 1e200 and the second
        # of 1e400. With its own Jacobian the step is finite.
        E = EarthSciIntegrator
        op = E.ForcedDecay()
        ctx = E.RosenbrockContext(op, LinsolveSpec(:dense_lu, true), E.structure(op), true, Int[])
        m = E.method_for(TABLEAUS["ROS2"])
        u, p = [2.0], [1.0e200, 3.0]
        own = E.rosenbrock_stages(m, ctx, u, p, 0.0, 0.5)
        @test all(isfinite, own.u1)
        cache = E.TrialJacobians(0.0, nothing, true)
        cache.leaves["leaf"] = [E.JacAt(Float64[], u, 0.0, p, nothing, E.DenseJacobian(zeros(1, 1))), nothing]
        retaken = E.TRIAL_FACTOR_STATS[5][]
        got = task_local_storage(:esi_jac_reuse, cache) do
            task_local_storage(:esi_jac_leaf, ("leaf", Float64[], p)) do
                failed, reused = E._rosenbrock_stages(m, ctx, u, p, 0.0, 0.5)
                @test reused && !all(isfinite, failed.u1)
                @test failed.nf == 2
                E.rosenbrock_stages(m, ctx, u, p, 0.0, 0.5)
            end
        end
        @test isequal(got.u1, own.u1)
        @test got.nf == 4
        @test E.TRIAL_FACTOR_STATS[5][] == retaken + 1
    end

    @testset "the first trial step uses its own Jacobian" begin
        E = EarthSciIntegrator
        op = E.ForcedDecay()
        ctx = E.RosenbrockContext(op, LinsolveSpec(:dense_lu, true), E.structure(op), true, Int[])
        m = E.method_for(TABLEAUS["ROS2"])
        u, p = [1.0e200], [1.0e200, 3.0]
        cache = E.TrialJacobians(0.0, nothing, true)
        retaken = E.TRIAL_FACTOR_STATS[5][]
        st = task_local_storage(:esi_jac_reuse, cache) do
            task_local_storage(:esi_jac_leaf, ("leaf", Float64[], p)) do
                E.rosenbrock_stages(m, ctx, u, p, 0.0, 0.5)
            end
        end
        @test !all(isfinite, st.u1)
        @test st.nf == 2
        @test E.TRIAL_FACTOR_STATS[5][] == retaken
    end

    @testset "the second run releases unmatched trial factors" begin
        E = EarthSciIntegrator
        op = E.ForcedDecay()
        ctx = E.RosenbrockContext(op, LinsolveSpec(:dense_lu, true), E.structure(op), true, Int[])
        m = E.method_for(TABLEAUS["ROS2"])
        u, p = [2.0], [1.0, 3.0]
        cache = E.TrialJacobians(0.0, nothing, true)
        task_local_storage(:esi_jac_reuse, cache) do
            task_local_storage(:esi_jac_leaf, ("leaf", Float64[], p)) do
                E.rosenbrock_stages(m, ctx, u, p, 0.0, 1.0)
                pair = E.new_pair()
                first, unmatched = E.with_trial_role(true, :first, pair) do
                    step = E.rosenbrock_stages(m, ctx, u, p, 0.0, 0.5)
                    @test E._trial_keeps(step.F)
                    next = E.rosenbrock_stages(m, ctx, step.u1, p, 0.5, 0.5)
                    @test E._trial_keeps(next.F)
                    @test !E._trial_keeps(step.F)
                    step, next
                end
                second = E.with_trial_role(true, :second, pair) do
                    E.rosenbrock_stages(m, ctx, unmatched.u1, p, 1.0, 0.5)
                end
                @test second.F === first.F
                @test all(isempty, values(cache.factors))
            end
        end
    end

    @testset "block_lu and dense_lu give the same run" begin
        cfg(ls) = Dict(
            "esm_integrator" => "0.1.0", "model" => "toy:photostationary_cells",
            "schedule" => Dict(
                "leaf" => "photochemistry", "alg" => "Rodas4", "linsolve" => ls,
                "control" => Dict("reltol" => 1.0e-6, "abstol" => 1.0e-6)
            ), "step" => Dict("dt" => 600)
        )
        rb = forward!(build_run(cfg(Dict("block_lu" => Dict("pivot" => false))); tspan = (0, 1200)))
        rd = forward!(build_run(cfg("dense_lu"); tspan = (0, 1200)))
        @test rb.accepted == rd.accepted
        @test isapprox(rb.u, rd.u; rtol = 1.0e-12)
    end

    @testset "retry without a workspace keeps dense storage" begin
        E = EarthSciIntegrator
        m = E.method_for(TABLEAUS["Rodas4"])
        op = E.Photochemistry(32)
        ls = LinsolveSpec(:dense_lu, true)
        ctx = E.RosenbrockContext(op, ls, E.structure(op), false, Int[])
        u = zeros(96)
        p = toy_problem("toy:photostationary_cells").p
        J = DenseJacobian{Float64}(length(u))
        kept = E.KeptJacobian(true, J)
        retry() = E._rosenbrock_linearization(m, ctx, u, p, 0.0, 1.0, nothing, kept)
        factor() = E.factor_W(J, inv(m.gamma), ls)
        @test first(retry()) === J
        factor()
        @test (@allocated retry()) < (@allocated factor()) + sizeof(J.A) ÷ 2
    end

    @testset "singular W" begin
        # forced_decay has J = -k, so k = -1/(hγ) makes Ŵ = 1/(hγ) - J exactly zero.
        γ = TABLEAUS["Rodas4"].gamma
        h = 0.1
        prob = toy_problem("toy:forced_decay")
        p = [-1 / (h * γ), 3.0]
        run = forward!(build_run(base("Rodas4"; dt = h); tspan = (0, 2), p))
        @test run.retcode == "Unstable"
        # Adaptive: the step is rejected and the controller shrinks it.
        cfg = base("Rodas4"; control = Dict("dt0" => h, "reltol" => 1.0e-3))
        run = forward!(build_run(cfg; tspan = (0, 0.5), p); history = true)
        @test run.rejected >= 1
        @test first(r for r in run.tape.records if r isa LeafRecord).steps[1][2] < h
    end

    @testset "refusals" begin
        refused(cfg) = try
            build_run(cfg; tspan = (0, 2)); nothing
        catch e
            e
        end
        @test refused(base("Rodas4"; dt = 0.1, linsolve = "block_lu")) isa ConfigError   # forced_decay is dense
        @test refused(base("Rodas4"; dt = 0.1, linsolve = "gmres")) isa UnsupportedError
        @test refused(base("Rodas4"; dt = 0.1, jacobian = "fd")) isa UnsupportedError
        @test refused(base("Rodas4"; dt = 0.1, jacobian = "symbolic", linsolve = "dense_lu")) === nothing
        @test refused(base("Tsit5"; dt = 0.1, domain = Dict("check_stages" => true))) isa UnsupportedError
        # A functional over time needs a single-leaf schedule.
        smap = Dict(
            "esm_integrator" => "0.1.0", "model" => "toy:source_decay_map",
            "schedule" => Dict("sequence" => [Dict("leaf" => "source", "alg" => "RK4", "dt" => "step"), Dict("map" => "decay")]),
            "step" => Dict("dt" => 0.5), "adjoint" => Dict("functional" => Dict("sum" => "u", "over" => "time"), "wrt" => ["u0"])
        )
        @test refused(smap) isa UnsupportedError
    end

    @testset "functional over time" begin
        # ∫u dt on forced_decay with explicit and Rosenbrock leaves: q against
        # the exact integral, and the gradient against ForwardDiff on the frozen tape.
        prob = toy_problem("toy:forced_decay")
        k, ω = prob.p
        A(s) = (k * sin(ω * s) - ω * cos(ω * s)) / (k^2 + ω^2)
        Aint(s) = (-k * cos(ω * s) / ω - sin(ω * s)) / (k^2 + ω^2)
        c = prob.u0[1] - A(0.0)
        exact = c * (1 - exp(-2k)) / k + Aint(2.0) - Aint(0.0)
        for alg in ("RK4", "Tsit5", "Rosenbrock23", "Rodas4", "Rodas5P")
            cfg = base(alg; dt = 0.01)
            cfg["adjoint"] = Dict("functional" => Dict("sum" => "u", "over" => "time"), "wrt" => ["u0", "params:numeric"])
            run = forward!(build_run(cfg; tspan = (0, 2)))
            # Second order for Rosenbrock23, whose state error at dt 0.01 is about 1e-5.
            @test isapprox(run.q, exact; rtol = alg == "Rosenbrock23" ? 1.0e-4 : 1.0e-6)
            J, ū0, p̄ = gradient(run)
            @test J == run.q
            @test replay(run)[3] == run.q
            g = ForwardDiff.gradient(x -> replay(run, x[1:1], x[2:3])[3], vcat(run.u0, run.p))
            @test isapprox(vcat(ū0, p̄), g; rtol = 1.0e-12)
        end
    end
end

# `static_block_lu` (D246, spec/methods.md §4.2): the factorization and both
# solves equal `block_lu` with `pivot: false` on the block with its rows and
# columns in the elimination order, bit for bit; the fill is the symbolic
# elimination's; a zero pivot or nonfinite factors fail. linalg.rs's
# `static_block` tests are the same.
@testset "static_block_lu" begin
    E = EarthSciIntegrator
    rng = Random.MersenneTwister(246)
    for (n, nc, per_row) in ((12, 1, 2), (40, 3, 3), (64, 5, 12), (5, 2, 5))
        edges = Tuple{Int, Int}[(i, rand(rng, 0:(n - 1))) for i in 0:(n - 1) for _ in 1:per_row]
        order = Random.randperm(rng, n) .- 1
        P = E.StaticBlockPattern(n, order, edges)
        J = BlockJacobian{Float64}(nc, n)
        for c in 1:nc
            for (i, j) in edges
                J.data[(i * n + j) * nc + c] = (2 * rand(rng) - 1) * 10.0^(2 * rand(rng) - 1)
            end
            for i in 0:(n - 1)
                J.data[(i * n + i) * nc + c] = 8 + (2 * rand(rng) - 1)
            end
        end
        Jp = BlockJacobian{Float64}(nc, n)
        for p in 0:(n - 1), q in 0:(n - 1), c in 1:nc
            Jp.data[(p * n + q) * nc + c] = J.data[(order[p + 1] * n + order[q + 1]) * nc + c]
        end
        F = E.lu_factor_static(J, P)
        G = lu_factor(Jp, false)
        @test issuccess_lu(F) && issuccess_lu(G)
        b = 2 .* rand(rng, n * nc) .- 1
        perm(v) = vcat((v[(order[p + 1] * nc + 1):(order[p + 1] * nc + nc)] for p in 0:(n - 1))...)
        @test reinterpret(UInt64, perm(lu_solve(F, b))) == reinterpret(UInt64, lu_solve(G, perm(b)))
        @test reinterpret(UInt64, perm(lu_solve_transpose(F, b))) == reinterpret(UInt64, lu_solve_transpose(G, perm(b)))
        # The fill is a dense boolean elimination's.
        pos = invperm(order .+ 1) .- 1
        nz = falses(n, n)
        for i in 1:n
            nz[i, i] = true
        end
        for (i, j) in edges
            nz[pos[i + 1] + 1, pos[j + 1] + 1] = true
        end
        for p in 1:n, i in (p + 1):n, j in (p + 1):n
            nz[i, p] && nz[p, j] && (nz[i, j] = true)
        end
        expected = Set((order[i], order[j]) for i in 1:n for j in 1:n if nz[i, j])
        @test Set(E.static_entries(P)) == expected
        @test length(P) == length(expected) < n^2
    end
    # A zero pivot, also one made by elimination, and nonfinite factors fail.
    P = E.StaticBlockPattern(4, [3, 2, 1, 0], [(0, 1), (1, 0), (2, 3), (3, 2), (1, 2)])
    J = BlockJacobian{Float64}(1, 4)
    for i in 0:3
        J.data[i * 4 + i + 1] = 1.0
    end
    @test issuccess_lu(E.lu_factor_static(J, P))
    J.data[3 * 4 + 3 + 1], J.data[3 * 4 + 2 + 1], J.data[2 * 4 + 3 + 1] = 2.0, 1.0, 2.0
    @test !issuccess_lu(E.lu_factor_static(J, P))
    J.data[3 * 4 + 3 + 1], J.data[3 * 4 + 2 + 1], J.data[2 * 4 + 3 + 1] = 1.0e-300, 1.0e300, 1.0e300
    @test !issuccess_lu(E.lu_factor_static(J, P))
    J.data[3 * 4 + 3 + 1] = NaN
    @test !issuccess_lu(E.lu_factor_static(J, P))
    @test_throws ArgumentError E.StaticBlockPattern(3, [0, 1], Tuple{Int, Int}[])
    @test_throws ArgumentError E.StaticBlockPattern(3, [0, 1, 1], Tuple{Int, Int}[])
    @test_throws ArgumentError E.StaticBlockPattern(3, [0, 1, 2], [(0, 3)])
    @test E.parse_linsolve("static_block_lu", E.BlockDiagonalStructure(2, 3), "l").kind === :static_block_lu
    @test_throws ConfigError E.parse_linsolve(Dict("static_block_lu" => Dict("pivot" => false)), E.BlockDiagonalStructure(2, 3), "l")
    @test_throws ConfigError E.parse_linsolve("static_block_lu", E.DenseStructure(), "l")
end
