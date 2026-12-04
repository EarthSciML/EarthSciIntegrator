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

"""Plan fixture `cell_block_leaf`'s `case`, run it, and return the run."""
function _cell_block_run(case)
    dir = mktempdir()
    fx = joinpath(PFIX, "cell_block_leaf")
    cp(joinpath(fx, "model.esm"), joinpath(dir, "model.esm"))
    cp(joinpath(fx, "$case.run.json"), joinpath(dir, "$case.run.json"))
    out = mktempdir()
    CB.write_plan(CB.plan(joinpath(dir, "$case.run.json")), out)
    run, _ = CB.build_plan_run(out)
    CB.forward!(run)
    return run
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
