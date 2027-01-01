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

struct CountedReads <: AbstractVector{Int}
    values::AbstractVector{Int}
    reads::Base.RefValue{Int}
end
CountedReads(v) = CountedReads(v, Ref(0))
Base.size(v::CountedReads) = size(v.values)
Base.getindex(v::CountedReads, i::Int) = (v.reads[] += 1; v.values[i])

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

"""Run `f` on the fixture's plan directory after applying optional input changes."""
function _with_cell_block_plan(f, case; fixture = "cell_block_leaf", bins = nothing, solver = nothing, macro_dt = nothing, configure! = (model, config) -> nothing)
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
        f(out)
    end
end

"""Plan and run a fixture, optionally replacing its model or solver."""
function _cell_block_run(case; kwargs...)
    return _with_cell_block_plan(case; kwargs...) do out
        run, _ = CB.build_plan_run(out)
        CB.forward!(run; history = true)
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
# DOFs 1–3 come before Cond.r's 4–9). cell_block_wide: 16 gases over lev
# (DOFs 1–48) and Cond.r (49–54), one 18 × 18 block per level, its linsolve
# omitted: 18 unknowns resolve to sparse_block_lu. Against the
# same leaf with dense_lu, to roundoff, with the same steps.
const _CB_WIDE = [[[l + 3 * g for g in 0:15]; [48 + l, 51 + l]] for l in 1:3]
@testset "$fixture $case" for (fixture, case, ref, blocks, kind) in (
        ("cell_block_leaf", "linearized", "linearized_dense", [[1, 4, 7], [2, 5, 8], [3, 6, 9]], :block_lu),
        ("cell_block_leaf", "rodas4", "rodas4_dense", [[1, 4, 7], [2, 5, 8], [3, 6, 9]], :block_lu),
        ("cell_block_leaf", "trbdf2_nopivot", "trbdf2_dense", [[1, 4, 7], [2, 5, 8], [3, 6, 9]], :block_lu),
        ("cell_block_wide", "rodas4", "rodas4_dense", _CB_WIDE, :sparse_block_lu),
    )
    run = _cell_block_run(case; fixture)
    @test run.retcode == "Success"
    leaf = only(_cb_leaves(run.root))
    @test leaf.linsolve.kind === kind
    st = CB.structure(leaf.ops)
    @test st isa CB.CellBlockStructure
    @test st.blocks == blocks
    dense = _cell_block_run(ref; fixture)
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

@testset "land cell blocks with an atmospheric vertical axis" begin
    input = joinpath(CONF, "plans", "runtime", "land_cell_block", "case.run.json")
    mktempdir() do out
        CB.write_plan(CB.plan(input), out)
        plan = JSON.parsefile(joinpath(out, "plan.json"))
        @test plan["operators"]["land"]["structure"]["block"]["cell_axes"] == ["x", "y"]
        run, _ = CB.build_plan_run(out)
        land = first(_cb_leaves(run.root))
        @test land.linsolve.kind === :block_lu
        @test CB.structure(land.ops).blocks == [[cell, cell + 6] for cell in 1:6]
        CB.forward!(run; history = true)
        @test run.retcode == "Success"
        @test run.outputs[end][2][1:12] ≈ fill(0.25, 12)
    end
end

# D224: `vert`'s one term, -c * divz(M = Mz), is column by its argument band
# (the reference reads Mz at the faces above and below each level) and
# pointwise by its state bands. Its coupling is pointwise, so the plan gives
# it structure.block while its locality stays column, and block_lu factors it
# per cell, to roundoff of dense_lu.
@testset "parameter stencil keeps a block" begin
    fx = joinpath(CONF, "plans", "runtime", "parameter_stencil_block")
    finals = Dict{String, Vector{Float64}}()
    for case in ("block", "dense")
        mktempdir() do out
            CB.write_plan(CB.plan(joinpath(fx, "$case.run.json")), out)
            vert = JSON.parsefile(joinpath(out, "plan.json"))["operators"]["vert"]
            @test vert["locality"]["class"] == "column"
            @test vert["structure"]["class"] == "block_diagonal"
            @test vert["structure"]["block"]["vars"] == ["Col.c"]
            run, _ = CB.build_plan_run(out)
            leaf = only(l for l in _cb_leaves(run.root) if l.id == "root.0")
            @test leaf.linsolve.kind === (case == "block" ? :block_lu : :dense_lu)
            case == "block" && @test CB.structure(leaf.ops) isa CB.BlockDiagonalStructure
            CB.forward!(run; history = true)
            @test run.retcode == "Success"
            @test run.outputs[end][2] != run.outputs[1][2]
            finals[case] = run.outputs[end][2]
        end
    end
    @test isapprox(finals["block"], finals["dense"]; rtol = 1.0e-12)
end

@testset "wide explicit land operator and horizontal coupling" begin
    fx = joinpath(CONF, "plans", "runtime", "land_cell_block")
    model = JSON.parsefile(joinpath(fx, "model.esm"))
    config = JSON.parsefile(joinpath(fx, "case.run.json"))
    layers = 2048
    model["index_sets"]["soil"]["size"] = layers
    config["schedule"]["sequence"][1]["alg"] = "ForwardEuler"
    mktempdir() do dir
        input = joinpath(dir, "case.run.json")
        out = joinpath(dir, "plan")
        write(input, JSON.json(config))
        function plan_land()
            write(joinpath(dir, "model.esm"), JSON.json(model))
            CB.write_plan(CB.plan(input), out)
            return JSON.parsefile(joinpath(out, "plan.json"))["operators"]["land"]["structure"]
        end
        structure = plan_land()
        @test structure["class"] == "cell_block"
        block = structure["block"]
        @test length(block["pattern"]) == 2 * layers - 1
        @test block["lu_pattern"] == block["pattern"]
        @test block["ordering"] == collect(1:layers)

        model["models"]["M"]["equations"][1]["rhs"]["expr"] = Dict(
            "op" => "index",
            "args" => ["s", Dict("op" => "min", "args" => [Dict("op" => "+", "args" => ["i", 1]), 3]), "j", "k"]
        )
        structure = plan_land()
        @test structure["class"] == "general"
        @test !haskey(structure, "block")
    end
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

# A block solver's cell_block storage needs the states' shapes and the
# Jacobian's band points. A band point joining two cells is refused with
# the operator and both blocks named.
@testset "cell_block binding" begin
    # An explicit leaf's Jacobian is built on first use (deferred); binding
    # the leaf neither builds it nor reads the states' shapes.
    function make_explicit!(_, config)
        config["schedule"]["alg"] = "Tsit5"
        delete!(config["schedule"], "linsolve")
    end
    _with_cell_block_plan("rodas4_dense"; configure! = make_explicit!) do explicit
        run, _ = CB.build_plan_run(explicit)
        eop = only(only(_cb_leaves(run.root)).ops.ops).op
        @test getfield(eop, :points) isa CB.DeferredPoints
        @test getfield(eop, :points).data.value === nothing
        @test last(eop.cellblock).shapes === nothing
    end
    _with_cell_block_plan("rodas4_dense") do plan
        pp = CB.plan_problem(plan)
        op = pp.prob.operators["cond"]
        ops, _ = CB.bind_planned_leaf(CB.AbstractOperator[op], pp.prob, "root")
        @test !(CB.structure(only(ops)) isa CB.CellBlockStructure)
        @test last(op.cellblock).shapes === nothing
        ops, leaf = CB.bind_planned_leaf(CB.AbstractOperator[op], pp.prob, "root"; block_solver = "block_lu")
        @test CB.structure(only(ops)) isa CB.CellBlockStructure
        @test last(op.cellblock).shapes !== nothing
        # g[1] (model DOF 1, cell 1) read by g[2]'s row (model DOF 2, cell 2).
        names = fieldnames(typeof(op))
        fields = Any[getfield(op, f) for f in names]
        fields[findfirst(==(:points), names)] = [collect(op.points); (1, 2, 1)]
        bad = CB.PlannedOperator(fields...)
        L = op.layout
        # A first point at distance one rules out interleaving immediately.
        fields[findfirst(==(:points), names)] = [(1, 2, 1); collect(op.points)]
        loc = CountedReads(leaf.loc)
        @test CB.interleaved_blocks(CB.PlannedOperator(fields...), loc, leaf.dofs) === nothing
        @test loc.reads[] <= 4
        why = CB.cell_block_structure([bad], L, leaf.loc, CB.dofs_by_variable(L, leaf.dofs), leaf.dofs)
        @test why == "operator cond: entry (2, 1) couples cell blocks 2 and 1"
        for solver in ("block_lu", "sparse_block_lu")
            err = try
                CB.bind_planned_leaf(CB.AbstractOperator[bad], pp.prob, "root"; block_solver = solver)
                nothing
            catch e
                e
            end
            @test err isa CB.ConfigError
            @test occursin("leaf root: $solver needs block_diagonal or cell_block storage", err.msg)
            @test occursin("operator cond: entry (2, 1) couples cell blocks 2 and 1", err.msg)
        end
    end
end

# `static_block_lu` (D246, spec/methods.md §4.2) on a box per cell of six
# species reacting, the network of rust/earthsci-integrator/tests/
# subcycle_groups_runtime.rs's `network_inputs`: its block is sparse and
# fills when eliminated in the plan's order, which is not the leaf order.
# Against dense_lu and block_lu without pivoting, to roundoff, on a leaf over
# every cell and on a grouped subcycle; and on the cell-scoped leaf of
# pointwise_chemistry.
function _with_network_plan(f, linsolve; grouped = false, n = 12, theta = nothing)
    r = theta === nothing ? [0.3 * 10.0^(5 * (i - 1) / (n - 1)) for i in 1:n] : fill(0.7, n)
    x(v) = Dict("op" => "index", "args" => [v, "i"])
    op(o, a...) = Dict("op" => o, "args" => collect(Any, a))
    faq(e) = Dict("op" => "faq", "args" => [], "output_idx" => ["i"], "ranges" => Dict("i" => Dict("from" => "cell")), "expr" => e)
    eq(s, rhs) = Dict("lhs" => Dict("op" => "D", "args" => [s], "wrt" => "t"), "rhs" => faq(rhs))
    r1 = op("*", x("r"), op("*", x("a"), x("b")))
    r2 = x("c")
    r3 = op("*", op("*", x("r"), 0.1), op("*", x("c"), x("e")))
    r4 = op("*", 2, x("d"))
    r5 = op("*", x("r"), x("f"))
    r6 = op("*", 0.1, x("e"))
    state(v) = Dict("type" => "unknown", "shape" => ["cell"], "default" => v)
    model = Dict(
        "esm" => "1.3.0", "metadata" => Dict("name" => "static_block_network"),
        "index_sets" => Dict("cell" => Dict("kind" => "interval", "size" => n)),
        "models" => Dict(
            "Box" => Dict(
                "variables" => Dict(
                    "a" => state(1.0), "b" => state(0.8), "c" => state(0.1), "d" => state(0.05), "e" => state(0.5), "f" => state(0.2),
                    "r" => Dict("type" => "parameter", "shape" => ["cell"], "default" => r)
                ),
                "equations" => [
                    eq("a", op("-", r2, r1)), eq("b", op("+", op("-", 0, r1), r4)), eq("c", op("-", op("-", r1, r2), r3)),
                    eq("d", op("-", r3, r4)), eq("e", op("-", op("-", r5, r3), r6)), eq("f", op("-", r4, r5)),
                ]
            )
        ),
        "solver" => Dict("stiffness" => "high", "time_span" => Dict("start" => 0, "end" => 8))
    )
    leaf = Dict(
        "leaf" => "chem", "alg" => "KPP_Rodas3", "jacobian" => "symbolic", "linsolve" => linsolve,
        "control" => Dict("controller" => "KPP", "dt0" => 0.01, "reltol" => 1.0e-4, "abstol" => 1.0e-9, "dt_scope" => "global")
    )
    if theta !== nothing
        merge!(leaf, Dict("alg" => "Theta", "theta" => theta, "dt" => 0.25))
        delete!(leaf, "control")
    end
    node = grouped ? Dict("id" => "groups", "subcycle" => leaf, "group" => ["cell"], "limits" => [Dict("max" => 2)], "resolution" => "none") :
        merge(leaf, Dict("id" => "chem_all"))
    config = Dict(
        "esm_integrator" => "0.1.0", "model" => "model.esm", "operators" => Dict("chem" => Dict("select" => Dict("components" => "Box"))),
        "step" => Dict("dt" => 4), "schedule" => Dict("sequence" => [node])
    )
    return mktempdir() do dir
        write(joinpath(dir, "model.esm"), JSON.json(model))
        input = joinpath(dir, "case.run.json")
        write(input, JSON.json(config))
        out = joinpath(dir, "plan")
        CB.write_plan(CB.plan(input), out)
        f(out)
    end
end

function _network_run(linsolve; kwargs...)
    return _with_network_plan(linsolve; kwargs...) do out
        run, _ = CB.build_plan_run(out)
        CB.forward!(run; history = true)
        run
    end
end

_largest_relative_difference(a, b) = maximum(
    abs(x - y) / max(abs(x), abs(y), 1.0e-12) for ((_, ua), (_, ub)) in zip(a.outputs, b.outputs) for (x, y) in zip(ua, ub)
)

@testset "static_block_lu" begin
    run = _network_run("static_block_lu")
    @test run.retcode == "Success"
    leaf = only(_cb_leaves(run.root))
    @test leaf.linsolve.kind === :static_block_lu
    P = leaf.linsolve.pattern
    @test P.n == 6 && P.order != 0:5 && length(P) < 36
    # The order is the one the plan's own fill belongs to: eliminating in it
    # fills the plan's `lu_pattern` and nothing else.
    block = _with_network_plan("static_block_lu") do out
        JSON.parsefile(joinpath(out, "plan.json"))["operators"]["chem"]["structure"]["block"]
    end
    place = invperm(P.order .+ 1)
    @test sort!([(place[e ÷ 6 + 1], place[e % 6 + 1]) for e in P.entries]) == [(p[1], p[2]) for p in block["lu_pattern"]]
    st = CB.structure(leaf.ops)
    J = CB.jacobian_storage(leaf.linsolve, st, Float64, st.ncells * st.n)
    @test length(J.data) == st.ncells * length(P)
    ws = CB.new_workspace(leaf.method)
    J = CB.workspace_jacobian(st, ws, P)
    F = CB.workspace_factor(J, 1.0, (; ls = leaf.linsolve, mass = nothing), ws)
    @test CB.issuccess_lu(F) && length(F.F) == length(J.data)
    @test isempty(ws.iteration_matrix)
    for ref in (_network_run(Dict("dense_lu" => Dict())), _network_run(Dict("block_lu" => Dict("pivot" => false))))
        @test ref.retcode == "Success"
        @test _largest_relative_difference(run, ref) < 1.0e-9
    end
    grouped = _network_run("static_block_lu"; grouped = true)
    @test grouped.retcode == "Success"
    leaves = _cb_leaves(grouped.root)
    @test length(leaves) == st.ncells
    first_pattern = first(leaves).linsolve.pattern
    @test all(l -> l.linsolve.pattern === first_pattern, leaves)
    @test first_pattern.order == P.order
    @test first_pattern.entries == P.entries
    @test _largest_relative_difference(grouped, _network_run(Dict("dense_lu" => Dict()); grouped = true)) < 1.0e-9

    scoped = _cell_block_run("named"; fixture = "pointwise_chemistry", solver = "static_block_lu", macro_dt = 600)
    ref = _cell_block_run("named"; fixture = "pointwise_chemistry", macro_dt = 600)
    @test scoped.retcode == ref.retcode == "Success"
    leaf = only(_cb_leaves(scoped.root))
    @test leaf.linsolve.kind === :static_block_lu
    @test leaf.scope !== nothing
    @test scoped.outputs[end][2] ≈ ref.outputs[end][2] rtol = 1.0e-12
end


# The same factorization on `cell_block` storage whose blocks all hold the same
# elements, in the order the plan records for them: to roundoff of dense_lu.
@testset "static_block_lu over cell blocks: $fixture $case" for (fixture, case, ref) in (
        ("cell_block_leaf", "rodas4", "rodas4_dense"),
        ("cell_block_leaf", "trbdf2_nopivot", "trbdf2_dense"),
        ("cell_block_wide", "rodas4", "rodas4_dense"),
    )
    run = _cell_block_run(case; fixture, solver = "static_block_lu")
    dense = _cell_block_run(ref; fixture)
    @test run.retcode == dense.retcode == "Success"
    leaf = only(_cb_leaves(run.root))
    @test leaf.linsolve.kind === :static_block_lu
    @test CB.structure(leaf.ops) == CB.BlockDiagonalStructure(3, leaf.linsolve.pattern.n)
    @test length(run.outputs) == length(dense.outputs)
    @test run.outputs[end][2] != run.outputs[1][2]
    @test run.outputs[end][2] ≈ dense.outputs[end][2] rtol = 1.0e-12
end

# A state that holds the cell axis after another one has its cells apart.
@testset "static_block_lu refuses cells that are not innermost" begin
    swap!(x) = nothing
    function swap!(x::AbstractVector)
        x == ["r", "l", "b"] && return (x[2], x[3] = "b", "l")
        x == ["l", "b"] && return (x[1], x[2] = "b", "l")
        return foreach(swap!, x)
    end
    swap!(x::AbstractDict) = foreach(swap!, values(x))
    function configure!(model, config)
        cond = model["models"]["Cond"]
        cond["variables"]["r"]["shape"] = ["bin", "lev"]
        return swap!(cond["equations"])
    end
    err = try
        _cell_block_run("rodas4"; solver = "static_block_lu", configure!)
        nothing
    catch e
        e
    end
    @test err isa CB.ConfigError
    @test occursin("cell axes as its first axes", err.msg)
end

@testset "static_block_lu Theta endpoint" begin
    for theta in (0.0, 0.5)
        statik = _network_run("static_block_lu"; theta, n = 2)
        dense = _network_run("dense_lu"; theta, n = 2)
        @test statik.retcode == dense.retcode == "Success"
        leaf = only(_cb_leaves(statik.root))
        @test (leaf.linsolve.pattern === nothing) == iszero(theta)
        @test _largest_relative_difference(statik, dense) <= (iszero(theta) ? 0 : 1.0e-10)
    end
end

@testset "sparse block LU eliminates single-entry places first (D276)" begin
    # Place 1's row holds the diagonal alone, place 4's column too; as in
    # rust/earthsci-integrator-solvers/src/sparse_block.rs's test.
    for scale in (1.0, 1.0e3)
        W = CB.SparseBlockJacobian{Float64}(CB.BlockDiagonalStructure(1, 4), 4)
        A = zeros(4, 4)
        for (r, c, v) in (
                (1, 1, 1.0), (2, 1, 5.0 * scale), (3, 1, 1.0), (2, 2, 4.0), (3, 2, 1.0),
                (2, 3, 1.0), (3, 3, 3.0), (4, 4, 2.0), (4, 2, 1.0), (4, 3, 1.0),
            )
            CB.addentry!(W, r, c, v)
            A[r, c] += v
        end
        F = CB.lu_factor(CB._copy_W(W), true)
        @test CB.issuccess_lu(F)
        @test F.elim == [1, 4, 2, 3]
        x0 = [1.0, -2.0, 0.5, 3.0]
        @test CB.lu_solve(F, A * x0) ≈ x0 rtol = 1.0e-12
        @test CB.lu_solve_transpose(F, transpose(A) * x0) ≈ x0 rtol = 1.0e-12
    end
end

@testset "sparse block LU reuses the order of a stored pattern" begin
    s = CB.BlockDiagonalStructure(1, 3)
    ls = CB.LinsolveSpec(:sparse_block_lu, true)
    function jac(v, other = 1)
        J = CB.SparseBlockJacobian{Float64}(s, 3)
        CB.addentry!(J, 2, other, v)
        CB.addentry!(J, other, 2, v)
        return J
    end

    F = CB.factor_W(jac(1.0), 4.0, ls)
    G = CB.factor_W(jac(0.0), 4.0, ls)
    @test CB.issuccess_lu(F) && CB.issuccess_lu(G)
    @test G.elim === F.elim
    @test G.elim == [3, 1, 2]
    @test G.original !== nothing
    W, pivot = G.original
    H = CB.lu_factor(CB._copy_W(W), pivot; equilibrate = false)
    @test H.elim === G.elim
    @test CB.lu_solve(G, [4.0, 8.0, 12.0]) == [1.0, 2.0, 3.0]

    # The stored counts are the same, but the coupling moves.
    K = CB.factor_W(jac(1.0, 3), 4.0, ls)
    @test CB.issuccess_lu(K)
    @test K.elim == [1, 2, 3]
end

# A leaf restricted to a group (D196) is bound once per group, so binding it
# must cost the group's elements: going through the whole domain for each
# group costs the square of the cells.
@testset "whole leaf cell IDs are indexed once" begin
    for n in (12, 96)
        ids = CountedReads(collect(1:n))
        @test CB.cell_blocks(repeat(1:n, 3), ids) == [[i, i + n, i + 2n] for i in 1:n]
        @test ids.reads[] <= n
    end
end

"""What a leaf's binding finds, by going through every element of the model and every Jacobian point of `op`."""
function _scanned_leaf(op, L, loc, n)
    dofs(x) = (L.offset[x] + 1):(L.offset[x] + prod(L.extents[x]))
    vars = [x for x in sort!(collect(keys(L.offset))) if any(d -> loc[d] > 0, dofs(x))]
    elements = [findall(d -> loc[d] > 0, dofs(x)) for x in vars]
    same = allequal(L.extents[x] for x in vars) && allequal(elements)
    points = [(k, loc[r], loc[c]) for (k, (_, r, c)) in enumerate(op.points) if loc[r] > 0 && loc[c] > 0]
    ncells = gcd(n, (abs(r - c) for (_, r, c) in points)...)
    # The cell axis is each variable's first.
    blocks = Dict{Int, Vector{Int}}()
    for (x, es) in zip(vars, elements), e in es
        push!(get!(() -> Int[], blocks, (e - 1) % first(L.extents[x])), loc[L.offset[x] + e])
    end
    return (;
        held = [(x, loc[first(dofs(x)) + first(es) - 1]:loc[first(dofs(x)) + last(es) - 1]) for (x, es) in zip(vars, elements)],
        block = same ? CB.BlockDiagonalStructure(length(first(elements)), length(vars)) : CB.DenseStructure(),
        points, interleaved = ncells > 1 ? CB.BlockDiagonalStructure(ncells, n ÷ ncells) : nothing,
        blocks = [sort!(blocks[c]) for c in sort!(collect(keys(blocks)))],
    )
end

"""`f(plan directory)` for `n` cells: six species of one shape, or with `mixed` states of two shapes."""
function _with_grouped_theta_plan(f, mixed, n)
    mixed || return _with_network_plan(f, "static_block_lu"; grouped = true, n, theta = 0.5)
    return _with_cell_block_plan(
        f, "rodas4"; configure! = function (model, config)
            model["index_sets"]["lev"]["size"] = n
            model["models"]["Cond"]["variables"]["s"]["default"] = fill(0.5, n)
            return config["schedule"] = Dict(
                "id" => "groups", "group" => ["lev"], "limits" => [Dict("max" => 2)], "resolution" => "none",
                "subcycle" => Dict("leaf" => "cond", "alg" => "Theta", "theta" => 0.5, "dt" => 0.005)
            )
        end
    )
end

@testset "a two-species leaf scans bands in order on a five-species grid" for n in (64, 512)
    dofs = 1:2n
    loc = [collect(dofs); zeros(Int, 3n)]
    pts = [(1, r, r) for r in 1:5n]
    append!(pts, [(2, r, r + n) for r in 1:n])
    rows = CB.DeferredBuild{Tuple{Vector{Int}, Vector{Int}}}(() -> CB.points_by_row(pts, 5n))
    projected = CB._leaf_points((; by_row = rows), pts, loc, dofs)
    @test projected == [(k, r, c) for (k, (_, r, c)) in enumerate(pts) if r in dofs]
    # A scan avoids sorting a growing number of interleaved band points.
    @test rows.value === nothing
end

@testset "a group's leaf is bound at its own elements ($(mixed ? "two shapes" : "one shape"))" for mixed in (false, true)
    counts = map((12, 96)) do n
        _with_grouped_theta_plan(mixed, n) do plan
            pp = CB.plan_problem(plan)
            op = only(values(pp.prob.operators))
            L, N = op.layout, pp.prob.N
            loads = N ÷ n                              # a group's elements, one cell's
            keeps = first(CB.group_dofs(L, Dict(x => [1] for x in keys(L.offset)), "groups"))
            probs = CB.restrict_problems(pp.prob, keeps)
            @test all(only(values(q.operators)).writes == filter(in(keep), op.writes) for (q, keep) in zip(probs, keeps))
            reads = Dict{Symbol, Int}()
            for prob in (pp.prob, probs[2], probs[end])
                o = only(values(prob.operators))
                leaf = CB.leaf_state([o], N, "root")
                nleaf = length(leaf.dofs)
                @test nleaf == (prob === pp.prob ? N : loads)
                want = _scanned_leaf(o, L, leaf.loc, nleaf)
                empty!(reads)
                function counted(f, name)
                    dofs, loc = CountedReads(leaf.dofs), CountedReads(leaf.loc)
                    out = f(dofs, loc)
                    reads[name] = dofs.reads[] + loc.reads[]
                    return out
                end
                held = counted((dofs, _) -> CB.dofs_by_variable(L, dofs), :variables)
                @test held == want.held
                @test counted((dofs, loc) -> CB.leaf_points(o, loc, dofs), :points) == want.points
                if nleaf < N
                    rows = map(CountedReads, CB.resolve(o.by_row))
                    indexed = (; by_row = CB.DeferredBuild{typeof(rows)}(() -> rows))
                    @test CB._leaf_points(indexed, CB.point_vector(o.points), leaf.loc, leaf.dofs) == want.points
                    reads[:row_index] = sum(v.reads[] for v in rows)
                    @test first(rows).reads[] == 2nleaf
                end
                @test counted((dofs, _) -> CB.block_structure(L, held, dofs), :block) == want.block
                @test counted((dofs, loc) -> CB.interleaved_blocks(o, loc, dofs), :interleaved) == want.interleaved
                if mixed
                    s = counted((dofs, loc) -> CB.cell_block_structure([o], L, loc, held, dofs), :cell_block)
                    @test s isa CB.CellBlockStructure && s.blocks == want.blocks
                end
                # What the binding itself chooses, with and without a block solver.
                bound(; kw...) = only(first(CB.bind_planned_leaf([o], prob, "root"; kw...)))
                b = bound(; interleave = true)
                @test collect(b.points) == want.points
                @test CB.structure(b) == (want.block isa CB.DenseStructure ? something(want.interleaved, want.block) : want.block)
                b = bound(; block_solver = "block_lu")
                @test mixed ? CB.structure(b).blocks == want.blocks : CB.structure(b) == want.block
            end
            reads                                      # the last group's
        end
    end
    @test counts[1][mixed ? :interleaved : :block] > 0
    # Eight times the cells: the same work for one group.
    for (name, few) in counts[1]
        @testset "$name" begin
            @test counts[2][name] <= 2 * few
        end
    end
    # A run of the grouped plan binds each group's leaf this way.
    run = _with_grouped_theta_plan(mixed, 12) do plan
        run, _ = CB.build_plan_run(plan)
        CB.forward!(run)
        run
    end
    @test run.retcode == "Success"
    @test length(_cb_leaves(run.root)) == 12
end

@testset "threaded sparse groups leave the parent LU buffer untouched" begin
    _with_network_plan("sparse_block_lu"; grouped = true, n = 4) do out
        run, _ = CB.build_plan_run(out; threads = 2)
        scratch = fill!(CB._block_work(Float64, 36), NaN)
        CB.forward!(run)
        @test run.retcode == "Success"
        @test all(isnan, scratch)
    end
end

@testset "sparse pattern allocation scales with the number of cells" begin
    pattern(n) = CB.SparseBlockPattern(CB.BlockDiagonalStructure(n, 1), n, Int[], Int[])
    pattern(1)
    small = @allocated pattern(256)
    large = @allocated pattern(2048)
    @test large <= 16 * small
end

@testset "a sparse Jacobian's entries are summed whatever order they come in" begin
    s = CB.cell_block_layout(5, [[1, 3, 5], [2, 4]])
    ls = CB.LinsolveSpec(:sparse_block_lu, true)
    entries = [(3, 1, 2.0), (3, 5, -3.0), (5, 1, 1.0), (5, 3, -1.0), (1, 3, 2.0), (3, 1, 0.25), (1, 5, 1.0), (2, 4, 0.5)]
    function jac(list)
        J = CB.jacobian_storage(ls, s, Float64, 5)
        foreach(e -> CB.addentry!(J, e...), list)
        return J
    end
    dense(list) = (A = zeros(5, 5); foreach(((i, j, v),) -> A[i, j] += v, list); A)
    stored(J) = [CB._entry(J, i, j) for i in 1:5, j in 1:5]
    first_ = jac(entries)
    @test stored(first_) == dense(entries)
    # The same entries in the same order take the pattern found before.
    again = jac(entries)
    @test CB.seal!(again) === CB.seal!(first_)
    # Only sealing reveals that the tracked pattern is too long.
    prefix = jac(entries[1:4])
    @test prefix.tracked === CB.seal!(first_)
    @test stored(prefix) == dense(entries[1:4])
    # Another order, one more, and one that leaves the pattern half way.
    for list in (reverse(entries), [entries; (4, 2, 7.0)], [entries[1:3]; (1, 5, 4.0); entries[4:end]])
        @test stored(jac(list)) == dense(list)
    end
    # Entries added after the matrix was read, to it and not to its copy.
    copied = CB._jac_snapshot(again)
    CB.addentry!(again, 4, 2, 7.0)
    @test stored(again) == dense([entries; (4, 2, 7.0)])
    @test stored(copied) == dense(entries)
    @test_throws ArgumentError CB.addentry!(jac(entries[1:3]), 1, 2, 1.0)
    # A factorization leaves the Jacobian and its W as they are.
    W = CB.form_W(copied, 40.0)
    before = copy(W.nz)
    @test CB.issuccess_lu(CB.lu_factor(W, true))
    @test W.nz == before && stored(copied) == dense(entries)
end
