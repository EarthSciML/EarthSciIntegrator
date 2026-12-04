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

"""
Plan `case` of fixture `fixture` and return the plan directory; `edit`
changes the run config first.
"""
function _cell_block_plan(fixture, case; edit = identity)
    dir = mktempdir()
    fx = joinpath(PFIX, fixture)
    cp(joinpath(fx, "model.esm"), joinpath(dir, "model.esm"))
    rc = edit(JSON.parsefile(joinpath(fx, "$case.run.json")))
    write(joinpath(dir, "$case.run.json"), JSON.json(rc))
    out = mktempdir()
    CB.write_plan(CB.plan(joinpath(dir, "$case.run.json")), out)
    return out
end

"""Plan `case` of fixture `fixture`, run it, and return the run."""
function _cell_block_run(fixture, case)
    run, _ = CB.build_plan_run(_cell_block_plan(fixture, case))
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
# DOFs 1–3 come before Cond.r's 4–9). cell_block_wide: 16 gases over lev
# (DOFs 1–48) and Cond.r (49–54), one 18 × 18 block per level, its linsolve
# omitted: 17 block variables still resolve to block_lu (D179). Against the
# same leaf with dense_lu, to roundoff, with the same steps.
const _CB_WIDE = [[[l + 3 * g for g in 0:15]; [48 + l, 51 + l]] for l in 1:3]
@testset "$fixture $case" for (fixture, case, ref, blocks) in (
        ("cell_block_leaf", "linearized", "linearized_dense", [[1, 4, 7], [2, 5, 8], [3, 6, 9]]),
        ("cell_block_leaf", "rodas4", "rodas4_dense", [[1, 4, 7], [2, 5, 8], [3, 6, 9]]),
        ("cell_block_leaf", "trbdf2_nopivot", "trbdf2_dense", [[1, 4, 7], [2, 5, 8], [3, 6, 9]]),
        ("cell_block_wide", "rodas4", "rodas4_dense", _CB_WIDE),
    )
    run = _cell_block_run(fixture, case)
    @test run.retcode == "Success"
    leaf = only(_cb_leaves(run.root))
    @test leaf.linsolve.kind === :block_lu
    st = CB.structure(leaf.ops)
    @test st isa CB.CellBlockStructure
    @test st.blocks == blocks
    dense = _cell_block_run(fixture, ref)
    @test dense.retcode == "Success"
    dleaf = only(_cb_leaves(dense.root))
    @test dleaf.linsolve.kind === :dense_lu
    # A dense_lu leaf asks for no cell_block storage, so the states' shapes
    # are never read for it.
    @test !(CB.structure(dleaf.ops) isa CB.CellBlockStructure)
    @test last(only(dleaf.ops.ops).op.cellblock).shapes === nothing
    u, ud = run.outputs[end][2], dense.outputs[end][2]
    @test isapprox(u, ud; rtol = 1.0e-12)
    @test length(run.tape.records) == length(dense.tape.records)
    @test u != run.outputs[1][2]
end

# Binding a leaf reads the states' shapes and resolves a deferred Jacobian's
# band points only for block_lu (D179), and a band point that joins two cells
# refuses the leaf with the operator and the two cell blocks named.
@testset "cell_block binding" begin
    # An explicit leaf's Jacobian is built on first use (deferred); binding
    # the leaf neither builds it nor reads the states' shapes.
    explicit = _cell_block_plan(
        "cell_block_leaf", "rodas4_dense";
        edit = rc -> (rc["schedule"]["alg"] = "Tsit5"; delete!(rc["schedule"], "linsolve"); rc)
    )
    run, _ = CB.build_plan_run(explicit)
    eop = only(only(_cb_leaves(run.root)).ops.ops).op
    @test getfield(eop, :points) isa CB.DeferredPoints
    @test getfield(eop, :points).data.value === nothing
    @test last(eop.cellblock).shapes === nothing
    pp = CB.plan_problem(_cell_block_plan("cell_block_leaf", "rodas4_dense"))
    op = pp.prob.operators["cond"]
    ops, _ = CB.bind_planned_leaf(CB.AbstractOperator[op], pp.prob, "root"; block_lu = false)
    @test !(CB.structure(only(ops)) isa CB.CellBlockStructure)
    @test last(op.cellblock).shapes === nothing
    ops, leaf = CB.bind_planned_leaf(CB.AbstractOperator[op], pp.prob, "root"; block_lu = true)
    @test CB.structure(only(ops)) isa CB.CellBlockStructure
    @test last(op.cellblock).shapes !== nothing
    # g[1] (model DOF 1, cell 1) read by g[2]'s row (model DOF 2, cell 2).
    names = fieldnames(typeof(op))
    fields = Any[getfield(op, f) for f in names]
    fields[findfirst(==(:points), names)] = [collect(op.points); (1, 2, 1)]
    bad = CB.PlannedOperator(fields...)
    L = op.layout
    vars = sort!(collect(keys(L.offset)))
    why = CB.cell_block_structure([bad], L, leaf.loc, vars, length(leaf.dofs))
    @test why == "operator cond: entry (2, 1) couples cell blocks 2 and 1"
    err = try
        CB.bind_planned_leaf(CB.AbstractOperator[bad], pp.prob, "root"; block_lu = true)
        nothing
    catch e
        e
    end
    @test err isa CB.ConfigError
    @test occursin("leaf root: block_lu needs block_diagonal or cell_block storage", err.msg)
    @test occursin("operator cond: entry (2, 1) couples cell blocks 2 and 1", err.msg)
end
