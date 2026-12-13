@testset "forward solver workspaces" begin
    E = EarthSciIntegrator

    @testset "compatible schedule leaves share a run's scratch" begin
        algorithms = ("Rosenbrock23", "Rodas4", "SSPRK43", "SSPRK43", "SSPRK33")
        cfg = Dict(
            "esm_integrator" => string(E.SPEC_VERSION), "model" => "toy:photostationary_cells",
            "schedule" => Dict("sequence" => [Dict("leaf" => "photochemistry", "alg" => alg, "dt" => "step") for alg in algorithms]),
            "step" => Dict("dt" => 0.5)
        )
        run = E.build_run(cfg; tspan = (0.0, 1.0))
        other = E.build_run(cfg; tspan = (0.0, 1.0))
        pools = [leaf.method.workspaces for leaf in run.root.children]
        @test pools[1] === pools[2]
        @test pools[3] === pools[4]
        @test pools[3] !== pools[5]
        @test pools[1] !== other.root.children[1].method.workspaces
        @test pools[3] !== other.root.children[3].method.workspaces
        E.forward!(run; history = true)
        @test run.retcode == "Success"
        @test length(pools[1].available) == length(pools[3].available) == length(pools[5].available) == 1
        @test isequal(first(E.replay(run)), run.u)
    end

    @testset "Shu–Osher step results survive scratch reuse" begin
        m = E.method_for(E.TABLEAUS["SSPRK43"])
        ws = E.new_workspace(m)
        f! = (out, u, t) -> (@. out = t - u)
        step(u, t, h, tol, work) = E.erk_step(m, f!, u, t, h, nothing, true, tol; workspace = work)
        saved = Pair{Vector{Float64}, Vector{Float64}}[]
        for n in (128, 11, 128)
            u = Float64.(1:n)
            tol = E.Tolerances(1.0e-5, fill(1.0e-8, n))
            for h in (0.5, 0.125)
                ref = step(u, 1.0, h, tol, nothing)
                out = step(u, 1.0, h, tol, ws)
                @test isequal(out.u, ref.u) && isequal(out.E, ref.E) && out.nf == ref.nf
                push!(saved, out.u => copy(ref.u))
            end
        end
        @test all(isequal(a, b) for (a, b) in saved)

        u = ones(4096)
        tol = E.Tolerances(1.0e-5, fill(1.0e-8, length(u)))
        step(u, 1.0, 0.5, tol, ws)
        step(u, 1.0, 0.5, tol, nothing)
        fresh_bytes = @allocated step(u, 1.0, 0.5, tol, nothing)
        reused_bytes = @allocated step(u, 1.0, 0.5, tol, ws)
        @test fresh_bytes - reused_bytes >= 2 * sizeof(u)

        # Nested and throwing invocations must return independent scratch to the pool.
        E.with_workspace(m) do outer
            @test_throws ErrorException E.with_workspace(m) do inner
                @test inner !== outer
                error("stop this invocation")
            end
            @test only(m.workspaces.available) !== outer
        end
        @test length(m.workspaces.available) == 2
    end

    @testset "block Jacobians are rebuilt on reuse" begin
        m = E.method_for(E.TABLEAUS["Rosenbrock23"])
        ws = E.new_workspace(m)
        p = E.toy_problem("toy:photostationary_cells").p
        for nc in (16, 3, 16), pivot in (false, true)
            op = E.Photochemistry(nc)
            ctx = E.RosenbrockContext(op, E.LinsolveSpec(:block_lu, pivot), E.structure(op), true, Int[])
            u = vcat(fill(10.0, nc), fill(5.0, nc), fill(40.0, nc))
            b = ones(length(u))
            for (t, h) in ((0.0, 0.5), (1.0, 0.125))
                # Poison the old Jacobian (operators add to it) and the old LU factors.
                fill!(ws.jacobian, NaN)
                fill!(ws.iteration_matrix, NaN)
                J, ft, F = E.rosenbrock_linearization(m, ctx, u, p, t, h, ws)
                Jref, ftref, Fref = E.rosenbrock_linearization(m, ctx, u, p, t, h)
                @test J.data === ws.jacobian && F.F === ws.iteration_matrix
                @test isequal(J.data, Jref.data) && isequal(ft, ftref)
                @test isequal(E.lu_solve(F, b), E.lu_solve(Fref, b))
            end
        end
    end
end
