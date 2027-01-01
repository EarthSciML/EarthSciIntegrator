# A grouped subcycle's nodes write their targets into the state the group
# owns (D278, spec/methods.md §18.4): what a node invocation inside a group
# allocates does not grow with the number of cells. When each invocation
# copied the whole model state, it grew linearly with the cells, and a
# step's cost with their square.
# Cell counts change array lengths, so warming the smaller run also
# compiles the history-recording path for the larger run.

using EarthSciIntegrator
using Test
using JSON
@isdefined(REPO) || include("paths.jl")

const GSS = EarthSciIntegrator
const GSS_FIX = joinpath(PFIX, "toy_subcycle_groups")

"""
The plan of toy_subcycle_groups' `limits` case over `n` cells, every cell the
first's parameters, and the run config's `passes` where given; with `bounded`, the solve's unknown has an observed of the
cell's own state as its upper bound, which it never reaches; with `relaxed`,
the solve is a relaxation grouped by cell.
"""
function _gss_plan(n; bounded = false, relaxed = false, grouped_method = true, passes = nothing)
    config = JSON.parsefile(joinpath(GSS_FIX, "limits.run.json"))
    passes === nothing || (config["passes"] = passes)
    model = JSON.parsefile(joinpath(GSS_FIX, config["model"]))
    model["index_sets"]["cell"]["size"] = n
    v = model["models"]["Box"]["variables"]
    v["c"]["default"] = fill(0.25, n)
    v["s"]["default"] = fill(1.0, n)
    if bounded
        v["z"]["ub"] = "zmax"
        v["zmax"] = Dict("type" => "unknown", "shape" => ["cell"])
        push!(
            model["models"]["Box"]["equations"], Dict(
                "lhs" => "zmax", "rhs" => Dict(
                    "op" => "faq", "output_idx" => ["i"], "args" => [], "ranges" => Dict("i" => Dict("from" => "cell")),
                    "expr" => Dict("op" => "+", "args" => Any[10.0, Dict("op" => "index", "args" => ["x", "i"])])
                )
            )
        )
    end
    if relaxed
        at(x) = Dict("op" => "index", "args" => [x, "i"])
        cube = Dict("op" => "^", "args" => Any[at("z"), 3])
        miss = Dict("op" => "-", "args" => Any[at("c"), Dict("op" => "+", "args" => Any[at("z"), cube])])
        for (o, rhs) in (("room", Dict("op" => "+", "args" => Any[at("c"), 0.0])), ("miss", miss))
            v[o] = Dict("type" => "unknown", "shape" => ["cell"])
            push!(
                model["models"]["Box"]["equations"], Dict(
                    "lhs" => o, "rhs" => Dict(
                        "op" => "faq", "output_idx" => ["i"], "args" => [], "ranges" => Dict("i" => Dict("from" => "cell")), "expr" => rhs
                    )
                )
            )
        end
        v["z"]["lb"] = 0.0
        config["schedule"]["sequence"][1]["subcycle"]["sequence"][1]["method"] = Dict(
            "relax" => Dict("capacity" => Dict("Box.z" => "Box.room"), "measure" => Dict("Box.z" => "Box.miss"), "group" => ["cell"]),
            "converged" => Dict("residual" => 1.0e-3), "maxiter" => 400
        )
        grouped_method || delete!(config["schedule"]["sequence"][1]["subcycle"]["sequence"][1]["method"]["relax"], "group")
    end
    dir = mktempdir()
    write(joinpath(dir, "model.esm"), JSON.json(model))
    config["model"] = "model.esm"
    write(joinpath(dir, "run.json"), JSON.json(config))
    out = joinpath(dir, "plan")
    mkpath(out)
    GSS.write_plan(GSS.plan(joinpath(dir, "run.json")), out)
    return out
end

"""Bytes a forward run allocates per invocation of the subcycle's solve and leaf, and the number of invocations."""
function _gss_bytes_per_invocation(out; warmup)
    warmup && GSS.forward!(first(GSS.build_plan_run(out)); history = true)
    run, _ = GSS.build_plan_run(out)
    bytes = @allocated GSS.forward!(run; history = true)
    @test run.retcode == "Success"
    # Each substep of each group runs the solve and then the leaf.
    k = 2 * count(r -> r isa GSS.SolveRecord, run.tape.records)
    return bytes / k, k
end

@testset "a group's node invocation allocates independently of the cells (D278)" begin
    check = isdefined(GSS, :GROUP_WRITE_CHECK) ? GSS.GROUP_WRITE_CHECK[] : false
    isdefined(GSS, :GROUP_WRITE_CHECK) && (GSS.GROUP_WRITE_CHECK[] = false)
    try
        n = 256
        small, k1 = _gss_bytes_per_invocation(_gss_plan(n); warmup = true)
        large, k4 = _gss_bytes_per_invocation(_gss_plan(4n); warmup = false)
        # Four times the groups, so four times the invocations.
        @test k4 == 4 * k1
        # A copy of the model state per invocation would make `large` about
        # 12 KiB more than `small` at these sizes.
        @test large <= 1.25 * small
    finally
        isdefined(GSS, :GROUP_WRITE_CHECK) && (GSS.GROUP_WRITE_CHECK[] = check)
    end
end

@testset "a group's solve takes its bounds at its own elements" begin
    check = GSS.GROUP_WRITE_CHECK[]
    GSS.GROUP_WRITE_CHECK[] = false
    try
        n = 256
        small, k1 = _gss_bytes_per_invocation(_gss_plan(n; bounded = true); warmup = true)
        large, k4 = _gss_bytes_per_invocation(_gss_plan(4n; bounded = true); warmup = false)
        @test k4 == 4 * k1
        # The bound's observed copied whole, once and to keep it, would make
        # `large` 12 KiB more than `small` per solve.
        @test large <= 1.25 * small
        # By default the bound reads the operator's invariant document (spec/plan.md §6.13).
        by_default, dpp = GSS.build_plan_run(_gss_plan(3; bounded = true))
        @test "Box.zmax" in dpp.plan["operators"]["alg"]["invariant"]
        # The unrestricted operator uses dense, directly indexed bounds. They
        # are evaluated here outside a solve, where an operator that reads
        # invariant observeds is refused (spec/plan.md §6.13).
        run, pp = GSS.build_plan_run(_gss_plan(3; bounded = true, passes = Dict("solve_invariants" => false)))
        info = pp.prob.algebraic["alg"]
        method = GSS.SolveMethod(Dict("newton" => Dict(), "maxiter" => 50, "converged" => Dict("residual" => 1.0e-12)), "z_solve")
        obs = GSS.box_observeds(GSS.SolveEvals(), [pp.prob.operators["alg"]], info, method, pp.prob.u0, pp.prob.u0[info.dofs], pp.prob.p, 0.0)
        @test obs["Box.zmax"] isa Vector{Float64}
        free, fpp = GSS.build_plan_run(_gss_plan(3))
        foreach(r -> GSS.forward!(r; history = true), (run, by_default, free))
        for o in ("Box.x", "Box.z")
            @test run.u[GSS.variable_dofs(pp.prob, o)] == free.u[GSS.variable_dofs(fpp.prob, o)]
            @test by_default.u[GSS.variable_dofs(dpp.prob, o)] == free.u[GSS.variable_dofs(fpp.prob, o)]
        end
    finally
        GSS.GROUP_WRITE_CHECK[] = check
    end
end

@testset "a group's relaxation takes its observeds at its own elements" begin
    check = GSS.GROUP_WRITE_CHECK[]
    GSS.GROUP_WRITE_CHECK[] = false
    try
        n = 256
        for grouped_method in (true, false)
            small, k1 = _gss_bytes_per_invocation(_gss_plan(n; relaxed = true, grouped_method); warmup = true)
            large, k4 = _gss_bytes_per_invocation(_gss_plan(4n; relaxed = true, grouped_method); warmup = false)
            @test k4 == 4 * k1
            # The two observeds copied whole would add 12 KiB per solve, twice.
            @test large <= 1.25 * small
            # Taken whole, they give the same iterates.
            out = _gss_plan(3; relaxed = true, grouped_method)
            results = map((true, false)) do own
                run, _ = GSS.build_plan_run(out)
                subcycle = only(m for m in GSS.allnodes(run.root) if m isa GSS.GroupedSubcycleNode)
                solves = GSS.SolveNode[m for g in subcycle.children for m in GSS.allnodes(g) if m isa GSS.SolveNode]
                @test length(solves) == 3
                for m in solves
                    @test (m.cells !== nothing) == grouped_method
                    @test m.take[].at == [[only(m.info.elems) + 1] for _ in m.info.frozen.names]
                    own || (m.take[] = nothing)
                end
                GSS.forward!(run; history = true)
                run.u, [r.z for r in run.tape.records if r isa GSS.SolveRecord]
            end
            @test results[1] == results[2]
        end
        # An element the solve did not take is an error, not another cell's value.
        o = GSS.ObservedElements(4, [2, 3], [1.0, 2.0])
        @test o[2] == 1.0 && copy(o).values !== o.values
        @test_throws ErrorException o[1]
        @test_throws ErrorException o[4] = 0.0
    finally
        GSS.GROUP_WRITE_CHECK[] = check
    end
end

@testset "a repeated crossing suppresses only matching domain elements" begin
    loc = GSS.GroupLocate(nothing, ["on"], [1, 1], GSS.HeldInputs[])
    gc = GSS.GroupCells(GSS.CellPrograms(["cell"]), first(GSS.group_cells([4])))
    # Element 3 is second in the regime and first in each switch. Only
    # the first switch has the same domain size as the regime.
    elements = [[1, 3], [3, 4], [3, 4]]
    gc.located[loc.located] = GSS.LocateScope(nothing, elements, elements, [4, 4, 5])
    task_local_storage(:esi_group_cells, gc) do
        a = [[0.0, 0.0], ones(2), ones(2)]
        b = [[1.0, 1.0], -ones(2), -ones(2)]
        pre = [[0.0, 1.0]]
        masks = GSS.locate_without_repeats(loc, GSS.locate_masks(loc), (pre, a), a, b)
        @test masks[1] == [1]
        changed = GSS.locate_changed(loc, masks, a, b)
        @test GSS.locate_monitors(loc, masks, changed, a, b) == [(2, 2, 1.0), (3, 1, 1.0), (3, 2, 1.0)]
    end
end

"""Bytes a forward run of toy_regime_locate's `locate` case over `n` equal cells allocates per substep, and the number of substeps."""
function _gss_located_bytes_per_trial(n; warmup)
    fix = joinpath(PFIX, "toy_regime_locate")
    config = JSON.parsefile(joinpath(fix, "locate.run.json"))
    model = JSON.parsefile(joinpath(fix, config["model"]))
    model["index_sets"]["cell"]["size"] = n
    for v in values(model["models"]["Box"]["variables"])
        get(v, "default", nothing) isa Vector && (v["default"] = fill(first(v["default"]), n))
    end
    dir = mktempdir()
    write(joinpath(dir, "model.esm"), JSON.json(model))
    config["model"] = "model.esm"
    write(joinpath(dir, "run.json"), JSON.json(config))
    out = mkpath(joinpath(dir, "plan"))
    GSS.write_plan(GSS.plan(joinpath(dir, "run.json")), out)
    warmup && GSS.forward!(first(GSS.build_plan_run(out)); history = true)
    run, pp = GSS.build_plan_run(out)
    bytes = @allocated GSS.forward!(run; history = true)
    @test run.retcode == "Success"
    x = run.u[GSS.variable_dofs(pp.prob, "Box.x")]
    @test all(==(first(x)), x) && abs(first(x) - 5.0) < 1.0e-7
    k = sum(sum(r.groups) for r in run.tape.records if r isa GSS.SubcycleRecord)
    return bytes / k, k
end

@testset "a group's located regimes are taken and compared at its own elements" begin
    check = GSS.GROUP_WRITE_CHECK[]
    GSS.GROUP_WRITE_CHECK[] = false
    try
        n = 128
        small, k1 = _gss_located_bytes_per_trial(n; warmup = true)
        large, k4 = _gss_located_bytes_per_trial(4n; warmup = false)
        @test k4 == 4 * k1
        # One copy of the two regimes over the domain would add 6 KiB to each.
        @test large <= 1.1 * small
    finally
        GSS.GROUP_WRITE_CHECK[] = check
    end
end

"""A parameter map followed by a grouped leaf with separate node and leaf bindings."""
function _gss_bound_plan(n, samples, tolerance)
    config = JSON.parsefile(joinpath(GSS_FIX, "limits.run.json"))
    model = JSON.parsefile(joinpath(GSS_FIX, config["model"]))
    model["index_sets"]["cell"]["size"] = n
    model["index_sets"]["sample"] = Dict("kind" => "interval", "size" => samples)
    box = model["models"]["Box"]
    v = box["variables"]
    v["table"] = Dict("type" => "parameter", "shape" => ["sample"], "default" => fill(2.0, samples))
    v["start_rate"] = Dict("type" => "unknown")
    v["dn"] = Dict("type" => "parameter", "default" => 0.0)
    v["dl"] = Dict("type" => "parameter", "default" => 0.0)
    for name in ("c", "s", "z", "k", "w", "v", "x1")
        delete!(v, name)
    end
    eq = box["equations"][2]
    eq["rhs"]["expr"] = Dict(
        "op" => "*", "args" => [
            "m", Dict("op" => "+", "args" => ["dn", "dl"]),
        ]
    )
    box["equations"] = [eq, Dict("lhs" => "start_rate", "rhs" => Dict("op" => "index", "args" => Any["table", 1]))]
    sub = first(config["schedule"]["sequence"])
    leaf = last(sub["subcycle"]["sequence"])
    leaf["bind_dt"] = Dict("Box.dn" => "node", "Box.dl" => "leaf")
    leaf["dt"] = tolerance ? "step" : 0.25
    sub["subcycle"] = leaf
    sub["limits"] = [Dict("max" => 1.0)]
    delete!(sub, "after")
    tolerance && (sub["tolerance"] = Dict("reltol" => 1.0, "abstol" => 1.0))
    config["schedule"]["sequence"] = [Dict("map" => "initialize"), sub]
    config["operators"] = Dict(
        "decay" => config["operators"]["decay"],
        "initialize" => Dict("map" => Dict("Box.m" => "Box.start_rate")),
    )
    dir = mktempdir()
    write(joinpath(dir, "model.esm"), JSON.json(model))
    config["model"] = "model.esm"
    write(joinpath(dir, "run.json"), JSON.json(config))
    out = joinpath(dir, "plan")
    mkpath(out)
    GSS.write_plan(GSS.plan(joinpath(dir, "run.json")), out)
    return out
end

@testset "Grouped step bindings reuse buffers after a parameter map" begin
    n, samples = 128, 8192
    check = GSS.GROUP_WRITE_CHECK[]
    GSS.GROUP_WRITE_CHECK[] = false
    try
        # Measure binding and rollback allocations without the per-group
        # array forcing sets built by the threaded executor.
        for tolerance in (false, true)
            function measure(m)
                out = _gss_bound_plan(n, m, tolerance)
                pp = GSS.plan_problem(out; fields = ["Box.table"])
                cfg = Dict(k => pp.plan[k] for k in ("esm_integrator", "schedule", "step"))
                build() = GSS.build_run(cfg; prob = pp.prob, tspan = pp.prob.tspan)
                GSS.forward!(build(); history = true)
                run = build()
                bytes = @allocated GSS.forward!(run; history = true)
                @test run.retcode == "Success"
                return bytes, run
            end
            small, ref = measure(1)
            large, run = measure(samples)
            extra = length(run.p) - length(ref.p)
            @test extra == samples - 1
            @test run.u == ref.u
            @test all(==(first(run.u)), run.u)
            if !tolerance
                @test all(==(3.5), run.u)
                @test run.pcur !== nothing
                @test GSS._group_run(run).pcur === run.pcur
            end
            # The parameter field is copied into a handful of buffers for
            # the invocation, even with many groups and several attempts.
            @test large <= small + 24 * sizeof(Float64) * extra
        end
    finally
        GSS.GROUP_WRITE_CHECK[] = check
    end
end

function _gss_first_held_samples(h, u, p, scopes)
    for scope in scopes
        task_local_storage(:esi_group_cells, scope) do
            GSS.held_values(h, u, p, 0.0)
        end
    end
    return
end

"""toy_regime_switch's `hold` case: bytes per first sample and substep, and the substep count."""
function _gss_held_bytes_per_trial(n, reads; warmup)
    fix = joinpath(PFIX, "toy_regime_switch")
    config = JSON.parsefile(joinpath(fix, "hold.run.json"))
    model = JSON.parsefile(joinpath(fix, config["model"]))
    model["index_sets"]["cell"]["size"] = n
    box = model["models"]["Box"]
    for v in values(box["variables"])
        haskey(v, "default") && v["default"] isa Vector && (v["default"] = fill(first(v["default"]), n))
    end
    singleton = reads === :singleton_jacobian
    jacobian = reads === :mixed_jacobian || singleton
    mixed = reads === :mixed || jacobian || reads === :mixed_operator
    if reads !== :local
        # Use the same cross-cell forcing as the grouped runtime test.
        box["variables"]["on"]["units"] = "s"
        on, x, y = box["equations"][1:3]
        at(name, i, j = "j") = Dict("op" => "index", "args" => (singleton ? Any[name, i, j] : Any[name, i]))
        k = at("k", "i")
        # With a constant held forcing, the scalar operator has an exact
        # solution independent of each group's adaptive step sizes.
        on["rhs"]["expr"] = reads === :mixed_operator ? k : Dict("op" => "+", "args" => Any["t", k])
        fixed = at("on", 1, 1)
        own = at("on", "i")
        if mixed
            box["variables"]["k"]["default"] = repeat([2.0, 3.0], n ÷ 2)
        end
        tendency = mixed ? Dict("op" => "-", "args" => [own, fixed]) : fixed
        if jacobian
            box["variables"]["x"]["default"] = 1.0
            tendency = Dict("op" => "*", "args" => [at("x", "i"), tendency])
        elseif reads in (:operator, :mixed_operator)
            box["operators"] = Dict(
                "twice" => Dict(
                    "params" => ["s"], "body" => Dict("op" => "*", "args" => Any[2.0, "s"])
                )
            )
            arg = mixed ? own : fixed
            call = Dict(
                "op" => "apply_operator", "args" => [], "name" => "twice", "bindings" => Dict("s" => arg)
            )
            tendency = mixed ? Dict("op" => "-", "args" => [call, fixed]) : call
        end
        x["rhs"]["expr"] = tendency
        y["rhs"]["expr"] = 0.0
        if singleton
            model["index_sets"]["layer"] = Dict("kind" => "interval", "size" => 1)
            box["equations"] = [on, x, y]
            delete!(box["variables"], "xr")
            for name in ("on", "x", "y", "k")
                push!(box["variables"][name]["shape"], "layer")
            end
            box["variables"]["k"]["default"] = [[v] for v in box["variables"]["k"]["default"]]
            for eq in box["equations"]
                push!(eq["rhs"]["output_idx"], "j")
                eq["rhs"]["ranges"]["j"] = Dict("from" => "layer")
            end
        end
    end
    dir = mktempdir()
    write(joinpath(dir, "model.esm"), JSON.json(model))
    config["model"] = "model.esm"
    config["schedule"]["sequence"][1]["tolerance"]["reuse_jacobian"] = true
    write(joinpath(dir, "run.json"), JSON.json(config))
    out = joinpath(dir, "plan")
    mkpath(out)
    GSS.write_plan(GSS.plan(joinpath(dir, "run.json")), out)
    warmup && GSS.forward!(first(GSS.build_plan_run(out)); history = true)
    run, pp = GSS.build_plan_run(out)
    h = only(GSS.values_of_held(pp.prob)).held
    @test h.names == ["Box.on"]
    cps = GSS.CellPrograms(["cell"])
    cells = GSS.group_cells([n])
    u, p = pp.prob.u0, pp.prob.p
    _gss_first_held_samples(h, u, p, [GSS.GroupCells(cps, first(cells))])
    scopes = [GSS.GroupCells(cps, cell) for cell in cells]
    first_bytes = @allocated _gss_first_held_samples(h, u, p, scopes)
    if reads !== :local
        task_local_storage(:esi_group_cells, last(scopes)) do
            # A leaf that reads another cell is evaluated over the whole
            # domain, and its held inputs are sampled there whole (D283).
            @test GSS.held_values(h, u, p, 0.0) == [mixed ? repeat([2.0, 3.0], n ÷ 2) : fill(2.0, n)]
        end
    end
    bytes = @allocated GSS.forward!(run; history = true)
    @test run.retcode == "Success"
    if mixed
        x = run.u[GSS.variable_dofs(pp.prob, "Box.x")]
        odd, even = @view(x[1:2:end]), @view(x[2:2:end])
        if jacobian
            @test all(==(1.0), odd)
            @test all(v -> isapprox(v, exp(2); rtol = 0.002), even)
        elseif reads === :mixed_operator
            @test all(v -> v ≈ 4.0, odd)
            @test all(v -> v ≈ 8.0, even)
        else
            @test all(iszero, odd)
            @test all(v -> v ≈ 2.0, even)
        end
    end
    k = sum(sum(r.groups) for r in run.tape.records if r isa GSS.SubcycleRecord)
    return first_bytes / n, bytes / k, k
end

@testset "a group's trial with a held input allocates independently of the cells (D281)" begin
    check = GSS.GROUP_WRITE_CHECK[]
    GSS.GROUP_WRITE_CHECK[] = false
    try
        n = 128
        for reads in (:local, :fixed, :mixed, :operator, :mixed_jacobian, :mixed_operator, :singleton_jacobian)
            @testset "$reads held reads" begin
                first_small, small, k1 = _gss_held_bytes_per_trial(n, reads; warmup = true)
                first_large, large, k4 = _gss_held_bytes_per_trial(4n, reads; warmup = false)
                @test k4 == 4 * k1
                reads === :local || continue
                # A field-sized Bool mask would add 384 bytes to each first sample.
                @test first_large <= first_small + 256
                @test large <= 1.05 * small
            end
        end
    finally
        GSS.GROUP_WRITE_CHECK[] = check
    end
end

"""A state or Jacobian output that counts its reads."""
struct GSSCountedOutput <: AbstractVector{Float64}
    values::Vector{Float64}
    reads::Base.RefValue{Int}
end
Base.size(x::GSSCountedOutput) = size(x.values)
Base.getindex(x::GSSCountedOutput, i::Int) = (x.reads[] += 1; x.values[i])

@testset "a group's Jacobian reads its own band points" begin
    config = JSON.parsefile(joinpath(GSS_FIX, "limits.run.json"))
    config["schedule"]["sequence"][1]["subcycle"]["sequence"][2]["alg"] = "Rodas4"
    counts = Tuple{Int, Int}[]
    for n in (8, 32)
        model = JSON.parsefile(joinpath(GSS_FIX, config["model"]))
        model["index_sets"]["cell"]["size"] = n
        v = model["models"]["Box"]["variables"]
        v["c"]["default"], v["s"]["default"] = fill(0.25, n), fill(1.0, n)
        dir = mktempdir()
        write(joinpath(dir, "model.esm"), JSON.json(model))
        write(joinpath(dir, "run.json"), JSON.json(merge(config, Dict("model" => "model.esm"))))
        out = mktempdir()
        GSS.write_plan(GSS.plan(joinpath(dir, "run.json")), out)
        run, _ = GSS.build_plan_run(out)
        GSS.forward!(run; history = true)
        @test run.retcode == "Success"
        groups = first(run.root.children)
        @test length(groups.children) == n
        leaf = only(l for l in GSS.allnodes(groups.children[2]) if l isa GSS.LeafNode)
        o = only(leaf.ops.ops)
        slots, pts = GSS.point_vector(o.op.points), GSS.point_vector(o.points)
        @test length(slots) == n && length(pts) == 1
        # The run's groups gathered their own points alone.
        @test length(something(o.op.cache.only)) == 1
        du = GSSCountedOutput(rand(maximum(first, slots)), Ref(0))
        k = first(only(pts))
        vals = GSS._band_gather!(Float64[], du, o.op.points, pts)
        @test du.reads[] == 1 && vals[k] == du.values[first(slots[k])]
        du.reads[] = 0
        GSS._band_gather!(Float64[], du, o.op.points, nothing)
        @test du.reads[] == n
        # The group's Jacobian is the one gathered from the whole band.
        x, u = copy(run.u[leaf.state.dofs]), copy(run.u)
        bound = GSS.with_background(o, u)
        inside, outside = GSS.DenseJacobian{Float64}(length(x)), GSS.DenseJacobian{Float64}(length(x))
        task_local_storage(() -> GSS.jac!(bound, inside, x, run.p, 0.0), :esi_group_cells, groups.cells[2])
        # Another caller in the group does not take the group's points for the band.
        whole = task_local_storage(:esi_group_cells, groups.cells[2]) do
            GSS.with_band_values(copy, o.op, u, run.p, 0.0)
        end
        @test o.op.cache.only === nothing && whole[k] == only(inside.A)
        GSS.jac!(bound, outside, x, run.p, 0.0)
        @test reinterpret(UInt64, inside.A) == reinterpret(UInt64, outside.A)
        @test !iszero(only(inside.A))
        # Both points are evaluated in this group, but each request gathers one.
        cells = GSS.GroupCells(groups.cells[1].programs, hcat(groups.cells[1].cells, groups.cells[2].cells))
        first_leaf = only(l for l in GSS.allnodes(groups.children[1]) if l isa GSS.LeafNode)
        other = GSS.point_vector(only(first_leaf.ops.ops).points)
        j = first(only(other))
        @test j != k
        expected = GSS.with_band_values(v -> v[j], o.op, u, run.p, 0.0)
        state = GSSCountedOutput(u, Ref(0))
        task_local_storage(:esi_group_cells, cells) do
            GSS.with_band_values(identity, o.op, state, run.p, 0.0; only = pts)
            miss = state.reads[]
            o.op.cache.vals[j] = NaN
            value = GSS.with_band_values(v -> v[j], o.op, state, run.p, 0.0; only = other)
            @test value == expected
            state.reads[] = 0
            fail = _ -> error("unexpected cache miss")
            @test GSS.with_band_values(v -> v[j], o.op, state, run.p, 0.0, fail; only = other) == value
            push!(counts, (miss, state.reads[]))
            @test 0 < state.reads[] < miss
            i = first(i for (_, i) in o.op.cache.slots if i != 0)
            u[i] += 1
            @test GSS.with_band_values(_ -> false, o.op, state, run.p, 0.0, _ -> true; only = other)
        end
        @test length(o.op.cache.vals) == n
    end
    @test counts[1] == counts[2]
end
