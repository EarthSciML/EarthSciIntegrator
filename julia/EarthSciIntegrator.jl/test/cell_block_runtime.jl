# `block_lu` on `cell_block` storage (D179; spec/operator-interface.md §4,
# §8.3, spec/methods.md §4.2): a leaf whose states have mixed shapes factors
# one dense block per cell of its operators' cell axes. The Rust counterpart
# is rust/earthsci-integrator/tests/cell_block_runtime.rs.

using EarthSciIntegrator
using Test
using Random: MersenneTwister
using JSON
@isdefined(REPO) || include("paths.jl")

const CB = EarthSciIntegrator

@testset "cell block LU" begin
    # Three blocks of sizes 3, 1 and 4 interleaved over 8 DOFs.
    blocks = [[1, 4, 6], [2], [3, 5, 7, 8]]
    s = CB.cell_block_layout(8, blocks)
    @test s isa CB.CellBlockStructure
    @test s.of[5] == (3, 2)
    @test CB.cell_block_layout(8, [[1, 2], [2, 3]]) isa String
    @test CB.cell_block_layout(8, [[1, 2]]) isa String
    @testset "pivot = $pivot" for pivot in (true, false)
        rng = MersenneTwister(pivot ? 1 : 2)
        J = CB.CellBlockJacobian{Float64}(s)
        for b in blocks, i in b, j in b
            CB.addentry!(J, i, j, 2 * rand(rng) - 1 + (i == j ? 3.0 : 0.0))
        end
        # An entry between two blocks is an error, never dropped.
        @test_throws ArgumentError CB.addentry!(J, 1, 2, 1.0)
        W = CB.form_W(J, 0.7)
        Wd = CB.todense(W)
        F = CB.lu_factor(W, pivot)
        @test CB.issuccess_lu(F)
        bvec = 2 .* rand(rng, 8) .- 1
        x, xt = CB.lu_solve(F, bvec), CB.lu_solve_transpose(F, bvec)
        for blk in blocks
            Fd = CB.lu_factor(Wd[blk, blk], pivot)
            @test x[blk] == CB.lu_solve(Fd, bvec[blk])           # dense_lu's arithmetic per block, bitwise
            @test xt[blk] == CB.lu_solve_transpose(Fd, bvec[blk])
        end
        @test Wd * x ≈ bvec
        @test transpose(Wd) * xt ≈ bvec
        # Against dense_lu over the whole matrix, to roundoff.
        Fall = CB.lu_factor(copy(Wd), true)
        @test isapprox(x, CB.lu_solve(Fall, bvec); rtol = 1.0e-12)
    end
    # A singular block makes W singular.
    J = CB.CellBlockJacobian{Float64}(s)
    @test !CB.issuccess_lu(CB.lu_factor(CB.form_W(J, 0.0), true))
end

"""Plan and run a fixture, optionally replacing its model or solver."""
function _cell_block_run(case; fixture = "cell_block_leaf", bins = nothing, solver = nothing, macro_dt = nothing, configure! = (model, config) -> nothing)
    return mktempdir() do dir
        fx = joinpath(PFIX, fixture)
        model = JSON.parsefile(joinpath(fx, "model.esm"))
        if bins !== nothing
            model["index_sets"]["bin"]["size"] = bins
            vars = model["models"]["Cond"]["variables"]
            vars["k"]["default"] = fill(5.0, bins)
            vars["K"]["default"] = fill(1.0, bins)
        end
        config = JSON.parsefile(joinpath(fx, "$case.run.json"))
        solver === nothing || (config["schedule"]["linsolve"] = solver)
        configure!(model, config)
        write(joinpath(dir, "model.esm"), JSON.json(model))
        macro_dt === nothing || (config["step"] = Dict("dt" => macro_dt))
        input = joinpath(dir, "case.run.json")
        write(input, JSON.json(config))
        out = joinpath(dir, "plan")
        CB.write_plan(CB.plan(input), out)
        run, _ = CB.build_plan_run(out)
        CB.forward!(run)
        run
    end
end

"""Every `LeafNode` reachable from `x` through its fields."""
function _cb_leaves(x, acc = Any[], seen = IdDict())
    haskey(seen, x) && return acc
    seen[x] = true
    x isa CB.LeafNode && return push!(acc, x)
    if x isa AbstractVector || x isa Tuple
        foreach(y -> _cb_leaves(y, acc, seen), x)
    elseif isstructtype(typeof(x)) && !(x isa AbstractArray || x isa AbstractDict || x isa Module || x isa Function)
        for f in fieldnames(typeof(x))
            isdefined(x, f) && _cb_leaves(getfield(x, f), acc, seen)
        end
    end
    return acc
end

# cell_block_leaf: Cond.g over lev (3) and Cond.r over lev × bin (3 × 2), one
# 3 × 3 block per level (r[l, 1], r[l, 2] and g[l] in leaf order: Cond.g's
# DOFs 1–3 come before Cond.r's 4–9). Against the same leaf with dense_lu,
# to roundoff, with the same steps.
@testset "cell_block_leaf $case" for (case, ref) in (
        ("linearized", "linearized_dense"), ("rodas4", "rodas4_dense"), ("trbdf2_nopivot", "trbdf2_dense"),
    )
    run = _cell_block_run(case)
    @test run.retcode == "Success"
    leaf = only(_cb_leaves(run.root))
    @test leaf.linsolve.kind === :block_lu
    st = CB.structure(leaf.ops)
    @test st isa CB.CellBlockStructure
    @test st.blocks == [[1, 4, 7], [2, 5, 8], [3, 6, 9]]
    dense = _cell_block_run(ref)
    @test dense.retcode == "Success"
    @test only(_cb_leaves(dense.root)).linsolve.kind === :dense_lu
    u, ud = run.outputs[end][2], dense.outputs[end][2]
    @test isapprox(u, ud; rtol = 1.0e-12)
    @test length(run.tape.records) == length(dense.tape.records)
    @test u != run.outputs[1][2]
end

@testset "sparse block LU with pivoting, fill and a mass mask" begin
    s = CB.cell_block_layout(5, [[1, 3, 5], [2, 4]])
    J = CB.SparseBlockJacobian{Float64}(s, 5)
    dense = CB.DenseJacobian{Float64}(5)
    entries = ((3, 1, 2.0), (3, 5, -3.0), (5, 1, 1.0), (5, 3, -1.0), (1, 3, 2.0), (1, 5, 1.0), (2, 4, 0.5))
    for (i, j, v) in entries
        CB.addentry!(J, i, j, v)
        CB.addentry!(dense, i, j, v)
    end
    @test_throws ArgumentError CB.addentry!(J, 1, 2, 1.0)
    mass = [true, false, false, false, false]
    F = CB.lu_factor(CB.form_W(J, 0.5, mass), true)
    @test CB.issuccess_lu(F)
    @test F.perm[1] == 3
    W = CB.form_W(dense, 0.5, mass)
    b = [5.0, 4.0, 3.0, 2.0, 1.0]
    @test W * CB.lu_solve(F, b) ≈ b
    @test transpose(W) * CB.lu_solve_transpose(F, b) ≈ b
    @test !CB.issuccess_lu(CB.lu_factor(CB.form_W(J, 0.0), true))
end

@testset "sparse block LU with a subnormal pivot" begin
    for s in (1.0e-310, Float32(1.0e-40))
        T = typeof(s)
        W = CB.SparseBlockJacobian{T}(CB.BlockDiagonalStructure(1, 2), 2)
        CB.addentry!(W, 1, 1, 2s)
        CB.addentry!(W, 2, 1, s)
        CB.addentry!(W, 2, 2, one(T))
        F = CB.lu_factor(W, true)
        @test CB.issuccess_lu(F)
        b = T[2s, 1]
        @test CB.lu_solve(F, b) == T[1, 1]
        @test CB.lu_solve_transpose(F, b) == T[0.5, 1]
    end
end

@testset "sparse leaf uses scalar unknowns for auto selection" begin
    for (bins, kind) in ((15, :block_lu), (16, :sparse_block_lu))
        run = _cell_block_run("rodas4"; bins)
        @test run.retcode == "Success"
        leaf = only(_cb_leaves(run.root))
        @test leaf.linsolve.kind === kind
        @test length(first(CB.structure(leaf.ops).blocks)) == bins + 1
        if bins == 16
            dense = _cell_block_run("rodas4"; bins, solver = "dense_lu")
            @test dense.retcode == "Success"
            @test run.outputs[end][2] ≈ dense.outputs[end][2] rtol = 1.0e-12
        end
    end
end

@testset "frozen-only states participate in cell block selection" begin
    function add_frozen!(model, config, shape)
        model["models"]["Frozen"] = Dict(
            "variables" => Dict("q" => Dict("type" => "unknown", "shape" => shape, "default" => 0.1)),
            "equations" => [Dict("lhs" => Dict("op" => "D", "args" => ["q"], "wrt" => "t"), "rhs" => "q")],
        )
        config["operators"]["extra"] = Dict("select" => Dict("components" => "Frozen"))
        config["schedule"]["frozen"] = ["extra"]
    end
    run = _cell_block_run("rodas4"; bins = 15, configure! = (m, c) -> add_frozen!(m, c, ["lev"]))
    @test run.retcode == "Success"
    leaf = only(_cb_leaves(run.root))
    @test leaf.linsolve.kind === :sparse_block_lu
    @test length(first(CB.structure(leaf.ops).blocks)) == 17
    @test_throws r"auto_strategy_unavailable" _cell_block_run("rodas4"; bins = 16, configure! = (m, c) -> add_frozen!(m, c, String[]))
end

@testset "explicit mixed-shape leaf keeps its Jacobian deferred" begin
    function make_explicit!(_, config)
        config["schedule"]["alg"] = "RK4"
        config["schedule"]["dt"] = 0.001
        config["schedule"]["control"]["dt_scope"] = "global"
    end
    run = _cell_block_run("rodas4"; macro_dt = 0.01, configure! = make_explicit!)
    @test run.retcode == "Success"
    handle = getfield(run.prob.operators["cond"], :jac)
    @test handle isa CB.DeferredBuild
    @test handle.value === nothing
end

@testset "sparse leaf with linearized BackwardEuler" begin
    run = _cell_block_run("linearized"; solver = Dict("sparse_block_lu" => Dict("refine" => 0)))
    ref = _cell_block_run("linearized_dense")
    @test run.retcode == ref.retcode == "Success"
    @test run.outputs[end][2] ≈ ref.outputs[end][2] rtol = 1.0e-12
end

@testset "sparse leaf with cell-scoped steps" begin
    run = _cell_block_run("named"; fixture = "pointwise_chemistry", solver = "sparse_block_lu", macro_dt = 600)
    ref = _cell_block_run("named"; fixture = "pointwise_chemistry", macro_dt = 600)
    @test run.retcode == ref.retcode == "Success"
    leaf = only(_cb_leaves(run.root))
    @test leaf.linsolve.kind === :sparse_block_lu
    @test leaf.scope !== nothing
    @test run.outputs[end][2] ≈ ref.outputs[end][2] rtol = 1.0e-12
end
