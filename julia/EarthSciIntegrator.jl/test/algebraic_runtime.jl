# The runtime of algebraic equations on the toy problems with exact answers
# (spec/toy-problems.md §1.7–§1.11; spec/methods.md §14, §15).

using EarthSciIntegrator
using Test
using Random: MersenneTwister
using LinearAlgebra: dot
using JSON
@isdefined(REPO) || include("paths.jl")

const AR = EarthSciIntegrator

struct CountedFrozenDocument
    doc::AR.PlanDocument
    perm::Vector{Int}
    calls::Base.RefValue{Int}
end
function AR.evaluate(f, d::CountedFrozenDocument, args...; kwargs...)
    d.calls[] += 1
    return AR.evaluate(f, d.doc, args...; kwargs...)
end

"""A model state that records the DOFs read from it."""
struct ARReadState <: AbstractVector{Float64}
    values::Vector{Float64}
    reads::Vector{Int}
end
Base.size(u::ARReadState) = size(u.values)
function Base.getindex(u::ARReadState, j::Int)
    push!(u.reads, j)
    return u.values[j]
end

# The planner fixture suite regenerates these plans and checks their bytes.
_algebraic_golden(fixture, case) = joinpath(PFIX, fixture, "$case.golden")
# Several solver settings use the same residual and Jacobian documents.
const ALGEBRAIC_DOCUMENT_CACHE = Dict()

function _separate_residual(i)
    F = i.frozen
    F2 = AR.FrozenDocs(F.names, F.observeds, F.jac, F.nf, F.tolf, F.fdofs, F.points)
    return AR.AlgebraicInfo(i.dofs, i.names, i.lower, i.upper, F2, i.blocks, i.doc, i.extents, i.vjp, i.fvjp, i.elems, i.keep)
end

"""Run the fixture's checked plan and return the run and its problem."""
function _run_case(fixture, case)
    run, pp = AR.build_plan_run(_algebraic_golden(fixture, case); cache = ALGEBRAIC_DOCUMENT_CACHE)
    AR.forward!(run; history = true)
    return run, pp
end

_end(run, pp, v) = run.outputs[end][2][AR.layout_dofs(pp, [v])]

# D271's pinned iterates, the same in the Rust runtime's tests.
const VALLEY_ITERATIONS = 6
const VALLEY_B_BITS = 0x3fdff7d0f16c2e08
const TRIPLE_ITERATIONS = 5
const TRIPLE_BITS = UInt64[0, 0, 0x3fd6666666666aa0]
_solve_record(run) = only(r for r in run.tape.records if r isa AR.SolveRecord)


struct RecordedBreakpointOperator{F, J} <: AR.AbstractOperator
    residual::F
    jacobian::J
    calls::Vector{Tuple{Vector{Float64}, Float64}}
end
RecordedBreakpointOperator(f, j) = RecordedBreakpointOperator(f, j, Tuple{Vector{Float64}, Float64}[])

function AR.rhs!(op::RecordedBreakpointOperator, out, z, p, t)
    push!(op.calls, (copy(z), t))
    out .+= op.residual(z, t)
    return nothing
end

function AR.jac!(op::RecordedBreakpointOperator, out, z, p, t)
    for (i, j, v) in op.jacobian(z, t)
        AR.addentry!(out, i, j, v)
    end
    return nothing
end

@testset "projected breakpoint trials" begin
    function attempt(op, z, lower, upper, blocks; newton = Dict(), maxiter = 50, time = 0.0)
        n = length(z)
        info = AR.AlgebraicInfo(
            collect(1:n), fill("z", n), Any[(:const, v) for v in lower], Any[(:const, v) for v in upper],
            nothing, blocks, nothing, Dict("z" => [n]), Any[], Any[], nothing, nothing, true
        )
        method = AR.SolveMethod(
            Dict(
                "newton" => newton, "linsolve" => Dict("block_lu" => Dict()), "step_scope" => "block",
                "linesearch" => "backtracking", "converged" => Dict("residual" => 1.0e-12), "maxiter" => maxiter
            ), "breakpoints"
        )
        return AR.solve_attempt([op], info, z, z, Float64[], time, method, lower, upper, 1.0)
    end

    @testset "rejected breakpoint keeps the invocation time and minimum residual" begin
        # The Newton step points toward the lower bound, but the curvature
        # rejects the whole ladder and the breakpoint at that bound.
        op = RecordedBreakpointOperator(
            (z, t) -> [t / 8 + (z[1] - 0.5) + 4096 * (z[1] - 0.5)^2],
            (z, t) -> [(1, 1, 1 + 8192 * (z[1] - 0.5))]
        )
        z, ok, n = attempt(op, [0.5], [0.4], [1.0], [[1]]; time = 2.0, maxiter = 1)
        @test !ok && n == 1
        @test z == [0.5 - 0.25 / 1024]
        @test first(op.calls[end]) == [0.4]
        @test all(call -> last(call) == 2.0, op.calls)
        @test count(call -> first(call) == z, op.calls) == 1
    end

    @testset "independent ladder and valley blocks match standalone solves" begin
        function valley(z, t)
            v = 0.5 - (0.3 * z[1] + z[2])
            return [4.62 * v - 0.3 - 0.001 * z[1], v - 0.001 * z[2]]
        end
        valley_jac(z, t) = [(1, 1, -4.62 * 0.3 - 0.001), (1, 2, -4.62), (2, 1, -0.3), (2, 2, -1.001)]
        ladder(z, t) = [0.75 - z[end]]
        ladder_jac(z, t) = [(length(z), length(z), -1.0)]
        combined = RecordedBreakpointOperator((z, t) -> vcat(valley(z, t), ladder(z, t)), (z, t) -> vcat(valley_jac(z, t), ladder_jac(z, t)))
        function solve(op, blocks, n)
            return attempt(op, fill(0.1, n), zeros(n), ones(n), blocks; newton = Dict("shift" => 1.0))
        end
        a, oka, na = solve(RecordedBreakpointOperator(valley, valley_jac), [[1, 2]], 2)
        b, okb, nb = solve(RecordedBreakpointOperator(ladder, ladder_jac), [[1]], 1)
        z, ok, n = solve(combined, [[1, 2], [3]], 3)
        @test oka && okb && ok
        @test reinterpret(UInt64, z) == reinterpret(UInt64, vcat(a, b))
        @test na == VALLEY_ITERATIONS
        @test n == max(na, nb)
    end
end

"""Run the fixture's checked plan with its run config's `adjoint`."""
function _adjoint_run(fixture, case)
    rcpath = joinpath(PFIX, fixture, "$case.run.json")
    pp = AR.plan_problem(_algebraic_golden(fixture, case); cache = ALGEBRAIC_DOCUMENT_CACHE)
    cfg = Dict{String, Any}(
        "esm_integrator" => pp.plan["esm_integrator"], "schedule" => pp.plan["schedule"], "step" => pp.plan["step"],
        "adjoint" => JSON.parsefile(rcpath)["adjoint"]
    )
    run = AR.forward!(AR.build_run(cfg; tspan = pp.prob.tspan, prob = pp.prob))
    return run, pp
end

@testset "bounded restricted solve refuses an adjoint" begin
    input = joinpath(PFIX, "toy_resolve_decay", "resolve.run.json")
    cfg = JSON.parsefile(input)
    model = JSON.parsefile(joinpath(dirname(input), cfg["model"]))
    box = model["models"]["Box"]
    # x' = -x supports the leaf adjoint; 2z = x still needs d(residual)/dx.
    box["equations"][2]["rhs"]["args"][2] = "x"
    box["variables"]["z"]["lb"] = 0.0
    popfirst!(cfg["schedule"]["sequence"])
    mktempdir() do dir
        cfg["model"] = "model.esm"
        write(joinpath(dir, cfg["model"]), JSON.json(model))
        path = joinpath(dir, "run.json")
        write(path, JSON.json(cfg))
        draft = AR.plan(path)
        @test haskey(AR.plan_dict(draft)["derived"], "derived/alg.split_jacobian.esm")
        out = joinpath(dir, "plan")
        AR.write_plan(draft, out)
        run, pp = AR.build_plan_run(out)
        @test AR.forward!(run).retcode == "Success"
        @test _end(run, pp, "Box.z") ≈ _end(run, pp, "Box.x") ./ 2

        rc = Dict{String, Any}(
            "esm_integrator" => "0.1.0", "schedule" => pp.plan["schedule"], "step" => pp.plan["step"],
            "adjoint" => Dict("functional" => Dict("sum" => "Box.z", "over" => "final"), "wrt" => ["u0"])
        )
        @test_throws r"solve node z_after does not provide vjp_u" AR.build_run(rc; tspan = pp.prob.tspan, prob = pp.prob)
    end
end

"""
The relative error of central differences of the frozen-tape functional
(spec/adjoint.md §7.2) against the gradient's directional derivative, the
smallest over `eps`. A state that starts at zero is perturbed on the scale
of its largest magnitude over the run's checkpoints and outputs (as the
conformance check does: robertson's y₂ perturbed by 1e-3 diverges), a
parameter that is zero on the scale 1.
"""
function _fd_error(run; eps = (1.0e-3, 1.0e-4, 1.0e-5), seed = 1)
    rng = MersenneTwister(seed)
    _, ū0, p̄ = AR.gradient(run)
    mag(v) = [x == 0 ? 1.0 : abs(x) for x in v]
    states = vcat([c.u for c in run.checkpoints], [o[2] for o in run.outputs])
    umag = [x != 0 ? abs(x) : max(maximum(abs(s[j]) for s in states), floatmin()) for (j, x) in enumerate(run.u0)]
    δu = run.wrt_u0 ? randn(rng, length(run.u0)) .* umag : zeros(length(run.u0))
    δp = zeros(length(run.p))
    δp[run.wrt_p] = randn(rng, length(run.wrt_p)) .* mag(run.p[run.wrt_p])
    D = dot(ū0, δu) + dot(p̄[run.wrt_p], δp[run.wrt_p])
    J(ε) = AR.with_tight_newton() do
        AR.functional_value(run, AR.replay(run, run.u0 .+ ε .* δu, run.p .+ ε .* δp)...)
    end
    errs = [abs((J(ε) - J(-ε)) / (2ε) - D) / max(abs(D), 1.0e-14) for ε in eps]
    return minimum(errs), D
end

"""
The per-invocation dot-product identity of a solve (spec/adjoint.md §7.1,
§4.6): ⟨λ, dz⟩ against ⟨λₙ, δu⟩ + ⟨p̄, δp⟩ for the implicit-function tangent
and the adjoint at the same converged `z`, relative to the terms' magnitude.
"""
function _node_dot(ops, info, u, z, p, t, held, up, wrt_p; seed = 2)
    rng = MersenneTwister(seed)
    N, P = length(u), length(p)
    δu = randn(rng, N)
    δp = zeros(P)
    δp[wrt_p] = randn(rng, length(wrt_p))
    dz = AR.solve_tangent(ops, info, u, z, p, t, held, up, δu, δp)
    λ = zeros(N)
    λ[info.dofs] = randn(rng, length(info.dofs))
    p̄ = zeros(P)
    λn = AR.solve_adjoint(ops, info, u, z, p, t, held, up, λ, p̄)
    lhs = dot(λ[info.dofs], dz)
    rhs = dot(λn, δu) + dot(p̄, δp)
    scale = max(sum(abs, λ[info.dofs] .* dz), sum(abs, λn .* δu) + sum(abs, p̄ .* δp))
    return abs(lhs - rhs) / max(scale, floatmin()), p̄
end

# Julia boxes a variable that an inner function captures and that is assigned
# more than once; every use of it is then a dynamic call. Lowering decides
# that, so the answer is the same for every plan.
function _boxed_variables(m::Method)
    ci = Base.uncompressed_ast(m)
    makes_box(s) = Meta.isexpr(s, :(=)) && s.args[1] isa Core.SlotNumber && occursin("Core.Box(", string(s.args[2]))
    return String[String(ci.slotnames[s.args[1].id]) for s in ci.code if makes_box(s)]
end
function _boxed_variables(f)
    out = String[]
    for m in methods(f)
        append!(out, _boxed_variables(m))
        # A method with keywords has its body in a function of its own.
        body = Base.bodyfunction(m)
        body === nothing || body === f || foreach(b -> append!(out, _boxed_variables(b)), methods(body))
    end
    return unique!(out)
end
function _boxed_argument(v; by = 1)
    read() = v
    v = v + by
    return read()
end
function _boxed_local(v)
    w = v
    read() = w
    w = v + 1
    return read()
end

@testset "algebraic runtime" begin
    @testset "planned Jacobian entry selection" begin
        let out = _algebraic_golden("toy_cubic_roots", "newton")
            run, _ = AR.build_plan_run(out; cache = ALGEBRAIC_DOCUMENT_CACHE)
            node = run.root
            op = only(node.ops)
            u = copy(run.u0)
            p = run.p
            dofs = node.info.dofs
            u[dofs] .= eachindex(dofs)
            @testset "broad solves leave the row index unbuilt" begin
                for rows in (dofs, reverse(dofs)[1:3])
                    J = AR.residual_jacobian(node.ops, rows, u, u[rows], p, 0.0)
                    @test all(i -> J[(i, i)] == -1 - 3u[rows[i]]^2, eachindex(rows))
                    @test op.by_row.value === nothing
                end
            end
            @testset "group misses leave the full band cache intact" begin
                AR.with_param_scope(p) do
                    # Use a new time to seed the full cache under this scope.
                    t = 1.0
                    full = AR.residual_jacobian(node.ops, collect(eachindex(u)), u, u, p, t)
                    vals = op.cache.vals
                    expected_vals = copy(vals)
                    @test op.cache.pscope == AR.scope_of(p).id
                    on_miss = _ -> error("expected a same-scope band cache hit")
                    @test AR.with_band_values(cached -> cached === vals, op, u, p, t, on_miss)
                    programs = AR.CellPrograms(["cell"])
                    for (cell, d) in enumerate(dofs)
                        jac = () -> AR.residual_jacobian(node.ops, [d], u, [u[d]], p, t)
                        expected = Dict((1, 1) => full[(d, d)])
                        @test isequal(jac(), expected)
                        group = AR.GroupCells(programs, reshape(Int32[cell], 1, 1))
                        @test isequal(task_local_storage(jac, :esi_group_cells, group), expected)
                        @test op.cache.valid && op.cache.group === nothing
                        @test op.cache.vals === vals
                        @test isequal(vals, expected_vals)
                    end
                end
            end
        end
    end

    @testset "cubic_roots $case" for case in ("newton", "newton_inexact", "ptc")
        run, pp = _run_case("toy_cubic_roots", case)
        @test run.outputs[end][1] == 1.0
        @test _end(run, pp, "Cubic.z") ≈ [0.6823278038280193, 1.0, 1.2134116627622296, 1.378796700129551] atol = 1.0e-11
        @test isempty(_solve_record(run).active)
        # block_diagonal: one 1 × 1 block per cell.
        @test pp.prob.algebraic["cubic"].blocks == [[1], [2], [3], [4]]
    end
    @testset "box_lcp $case" for case in ("newton", "newton_inexact", "ptc")
        run, pp = _run_case("toy_box_lcp", case)
        # Both bounds active: z₁ at its referenced upper bound, z₂ at 0 (§1.8).
        @test _end(run, pp, "Box.z") == [0.25, 0.0]
        @test _solve_record(run).active == Dict("Box.z" => ([1], [0], Int[]))
        # The tape's JSON Lines form reads back the same record (spec/tape.md §5).
        r2 = AR.read_tape(AR.tape_string(run.tape))
        @test only(r for r in r2.records if r isa AR.SolveRecord).active == _solve_record(run).active
    end
    @testset "phase_joint $case" for case in ("ptc", "per_cell")
        run, pp = _run_case("toy_phase_joint", case)
        # s column-major over cell × salt; cell 1 saturates salt 1 (§1.9).
        @test _end(run, pp, "Phase.s") ≈ [1.0, 0.0, 0.0, 0.0] atol = 1.0e-11
        @test _end(run, pp, "Phase.w") ≈ [1.0, 0.75] atol = 1.0e-11
        # per_cell's block_lu factors one 3 × 3 block per cell: s[c, 1],
        # s[c, 2], w[c] (positions among the unknowns s then w, column-major).
        case == "per_cell" && @test pp.prob.algebraic["phase"].blocks == [[1, 3, 5], [2, 4, 6]]
    end
    @testset "picard_roots $case" for (case, tol) in (("picard", 1.0e-12), ("rel_change", 1.0e-11), ("newton_rel_change", 1.0e-11))
        run, pp = _run_case("toy_picard_roots", case)
        # The roots of z + z³ = c, c = i/4 (§1.11).
        @test _end(run, pp, "Picard.z") ≈ [0.2367329038645632, 0.4238537990697833, 0.5673642266809228, 0.6823278038280195] atol = tol
        # Picard with ν frozen is the fixed point z ← c/ν(z): linear
        # convergence, at rate 0.64 in the slowest cell; Newton is quadratic.
        it = _solve_record(run).iterations
        @test case == "newton_rel_change" ? it <= 8 : 30 <= it <= 100
    end
    @testset "Picard reuses observeds from rel_change for the Jacobian" begin
        run, _ = _run_case("toy_picard_roots", "rel_change")
        node = run.root
        i = node.info
        F = i.frozen
        d = CountedFrozenDocument(F.resid, F.resid.perm, Ref(0))
        counted = AR.FrozenDocs(F.names, d, F.jac, F.nf, F.tolf, F.fdofs, F.points)
        info = AR.AlgebraicInfo(i.dofs, i.names, i.lower, i.upper, counted, i.blocks)
        u = run.u0
        l, h = AR.bound_values(info, run.p)
        for frelax in (Tuple{Int, Float64}[], [(1, 0.9)])
            d.calls[] = 0
            _, ok, it = AR.solve_attempt(node.ops, info, u, u[i.dofs], run.p, 0.0, node.method, l, h, 1.0; frelax)
            @test ok
            @test d.calls[] == it + 1
        end
    end
    @testset "picard_faces l1_by (D137)" begin
        run, pp = _run_case("toy_picard_roots", "l1_by_face")
        # §1.11 over cell × face, column-major, c = ((0.25, 0.5), (0.75, 1.0)).
        @test _end(run, pp, "Picard.z") ≈ [0.2367329038645632, 0.5673642266809228, 0.4238537990697833, 0.6823278038280195] atol = 1.0e-11
        @test 30 <= _solve_record(run).iterations <= 100
        # The norm itself: slices of stride 2 have change 1-norms (7, 0) and
        # value 1-norms (3, 7); stride 1, count 2 slices (1, 3 | 2, 4).
        o, prev = [1.0, 2.0, 3.0, 4.0], [-2.0, -2.0, 3.0, 4.0]
        r = 7 / sqrt(58)
        @test AR._rel_met(o, prev, r * 1.000001, (2, 2)) && !AR._rel_met(o, prev, r * 0.999999, (2, 2))
        r = 5 / sqrt(52)
        @test AR._rel_met(o, prev, r * 1.000001, (1, 2)) && !AR._rel_met(o, prev, r * 0.999999, (1, 2))
        r = 5 / sqrt(30)
        @test AR._rel_met(o, prev, r * 1.000001, nothing) && !AR._rel_met(o, prev, r * 0.999999, nothing)
    end
    @testset "picard underrelax_frozen (D139)" begin
        # §1.11 with c = 2.5 i: plain Picard diverges; ν under-relaxed by 0.5 converges.
        run, pp = _run_case("toy_picard_roots", "underrelax_frozen")
        @test _end(run, pp, "Picard.z") ≈ [1.1147471097045167, 1.5159802276928207, 1.787609408374904, 2.0] atol = 1.0e-11
        rec = _solve_record(run)
        @test rec.recover == ["underrelax_frozen"]
        @test rec.iterations <= 60
        e = try
            AR.plan(joinpath(CONF, "plans", "refusals", "underrelax-frozen-not-frozen", "run.json"))
            nothing
        catch x
            x
        end
        @test e isa AR.PlannerRefusal && (e.code, e.at) == ("name_wrong_kind", "/schedule/method/recover/0/underrelax_frozen/Picard.c")
    end
    @testset "box_scaled $case" for case in ("scaled_ptc", "recover_method")
        run, pp = _run_case("box_scaled", case)
        # z[1] at the state-free observed upper bound 1.5 zmax[1] = 0.375,
        # z[2] at 0 (D125).
        @test _end(run, pp, "Box.z") == [0.375, 0.0]
        rec = _solve_record(run)
        @test rec.active == Dict("Box.z" => ([1], [0], Int[]))
        @test rec.recover == (case == "recover_method" ? ["method"] : String[])
    end
    @testset "newton.chord refreshes the Jacobian when a bound releases (D220)" begin
        dir = mktempdir()
        src = joinpath(PFIX, "box_scaled")
        model = JSON.parsefile(joinpath(src, "model.esm"))
        bx = model["models"]["Box"]
        bx["variables"]["z"]["default"] = 1.0
        bx["variables"]["zmax"]["default"] = [10.0, 10.0]
        dz = Dict("op" => "-", "args" => Any[Dict("op" => "index", "args" => Any["z", "i"]), 1.0])
        bx["equations"][1]["lhs"]["expr"] = Dict("op" => "+", "args" => Any[2.0, Dict("op" => "*", "args" => Any[2.25, dz, dz, dz])])
        write(joinpath(dir, "model.esm"), JSON.json(model))
        cfg = JSON.parsefile(joinpath(src, "recover_method.run.json"))
        cfg["schedule"]["method"] = Dict("newton" => Dict("chord" => true), "converged" => Dict("residual" => 1.0e-12))
        write(joinpath(dir, "chord.run.json"), JSON.json(cfg))
        out = mktempdir()
        AR.write_plan(AR.plan(joinpath(dir, "chord.run.json")), out)
        run, pp = AR.build_plan_run(out)
        AR.forward!(run; history = true)
        # The first step moves the held row to zero, reducing the residual
        # norm from 1 to 0.25; the derivative at the old iterate is zero, so
        # a kept Jacobian would be singular on the released row.
        root = 1 - cbrt(8 / 9)
        @test isapprox(_end(run, pp, "Box.z"), [root, root]; atol = 1.0e-12)
    end
    @testset "a scale that is not positive fails the invocation" begin
        out = joinpath(mktempdir(), "plan")
        cp(_algebraic_golden("box_scaled", "recover_method"), out)
        f = joinpath(out, "plan.json")
        pj = JSON.parsefile(f)
        pj["schedule"]["method"]["scale"]["Box.z"] = -1.0
        write(f, AR.JSON.json(pj))
        run, pp = AR.build_plan_run(out)
        # forward! records a run failure rather than throwing it.
        AR.forward!(run)
        @test run.retcode == "SolveFailure"
        @test occursin("not positive", run.failure)
    end
    @testset "guess_start observed: a guess the residual does not read (D170)" begin
        run, pp = _run_case("guess_start", "observed")
        z = _end(run, pp, "Cubic.z")
        @test all(abs.(z .+ z .^ 3 .- [1.0, 2.0, 3.0, 4.0]) .<= 1.0e-12)
    end
    @testset "box_state_scale: a scale that reads a state (D169)" begin
        # The forward-Euler leaf moves x from 1 to 0; 0.5 + x scales the
        # residual by 0.5 at the state the solve sees and the box converges.
        run, pp = _run_case("box_state_scale", "state_scale")
        @test _end(run, pp, "Box.x") == [0.0]
        @test isapprox(_end(run, pp, "Box.z"), [0.5, 0.0]; atol = 1.0e-12)
        @test _solve_record(run).active["Box.z"][1] == [1]
        # x - 0.5 is 0.5 at the start and -0.5 at the solve's state: the
        # invocation fails.
        out = _algebraic_golden("box_state_scale", "late_scale")
        run2, _ = AR.build_plan_run(out; cache = ALGEBRAIC_DOCUMENT_CACHE)
        AR.forward!(run2)
        @test run2.retcode == "SolveFailure"
        @test occursin("not positive", run2.failure)
    end
    @testset "box_state_bound: an upper bound that reads a state (D171)" begin
        # The forward-Euler leaf moves x from 1 to 0; zmax (1 + x) caps z at
        # (0.25, 10) at the state the solve sees, so z[1] ends at its upper
        # bound (at the run's start the cap would be 0.5).
        run, pp = _run_case("box_state_bound", "state_bound")
        @test _end(run, pp, "Box.x") == [0.0]
        @test isapprox(_end(run, pp, "Box.z"), [0.25, 0.0]; atol = 1.0e-12)
        @test _solve_record(run).active["Box.z"][1] == [1]
        @test _solve_record(run).active["Box.z"][2] == [0]
    end
    @testset "box_held_step: a held component's step is zero exactly (D225)" begin
        # z[1] is held at 0 at every pseudo-time step and the LU pivots on
        # row 2; at the seventh step the solved s_1 is 4.6e-18. Kept, it moved
        # z[1] off its bound and the next step threw the iterate to (10, 0),
        # where the attempt stalled. With s_1 = 0, z[2] reaches its cap
        # zmax[2] (1 + x) = 0.18, read at the state the solve sees (D171).
        run, pp = _run_case("box_held_step", "held_step")
        @test _end(run, pp, "Box.x") == [0.0]
        @test _end(run, pp, "Box.z") == [0.0, 0.18]
        rec = _solve_record(run)
        @test rec.iterations == 8
        @test rec.active["Box.z"][1] == [0]
        @test rec.active["Box.z"][2] == [1]
    end
    @testset "held nonzero step in a Newton Krylov solve" begin
        for (newton, linsolve) in (
                (Dict("inexact" => true), Dict("dense_lu" => Dict())),
                (Dict(), Dict("gmres" => Dict("precond" => "none", "rtol" => 0.1))),
            )
            mktempdir() do dir
                fx = joinpath(PFIX, "box_held_step")
                model = JSON.parsefile(joinpath(fx, "model.esm"))
                vars = model["models"]["Box"]["variables"]
                vars["z"]["lb"] = -1.0
                vars["zmax"]["default"] = [1.0e-6, 1.0]
                vars["a"]["default"] = [[1.0, 0.0], [100.0, 1.0]]
                vars["b"]["default"] = [2.0e-6, 1.0e-5]
                write(joinpath(dir, "model.esm"), JSON.json(model))
                rc = JSON.parsefile(joinpath(fx, "held_step.run.json"))
                rc["schedule"]["sequence"][2]["method"] = Dict(
                    "newton" => newton, "linsolve" => linsolve, "linesearch" => "none",
                    "converged" => Dict("residual" => 9.5e-7), "maxiter" => 1,
                )
                rcpath = joinpath(dir, "run.json")
                write(rcpath, JSON.json(rc))
                out = mkpath(joinpath(dir, "plan"))
                AR.write_plan(AR.plan(rcpath), out)
                run, pp = AR.build_plan_run(out)
                AR.forward!(run)
                @test run.retcode == "Success"
                z = _end(run, pp, "Box.z")
                @test z[1] == 1.0e-6
                @test isapprox(z[2], -9.0e-5; atol = 1.0e-16, rtol = 0)
            end
        end
    end
    @testset "block_steps: step control per block (D172)" begin
        # The arctangent cell's backtracking does not shorten the exponential
        # cell's Newton steps under step_scope block; same roots.
        iters = Dict{String, Int}()
        for case in ("newton_global", "newton_block", "ptc_block")
            run, pp = _run_case("block_steps", case)
            @test isapprox(_end(run, pp, "Pair.z"), [0.0, log(100.0)]; atol = 1.0e-11)
            iters[case] = _solve_record(run).iterations
        end
        @test iters["newton_global"] == 11
        @test iters["newton_block"] == 6
        @test iters["ptc_block"] == 70
    end
    @testset "step_limit: singular scalar and coupled zero rate" begin
        held, d = falses(2), ones(2)
        # G = 1 + 2z at zero gives σ = 2, exactly the Jacobian.
        B = AR.SolveBlocks([[1], [2]], [(1, 1), (2, 1)])
        A = Dict((1, 1) => 2.0, (2, 2) => -2.0)
        share, width, grp, g = fill(0.5, 2), ones(2), [1, 2], ones(2)
        limit = AR._limit_sigma!(zeros(2), share, width, grp, g, held)
        s = AR._linsolve(A, copy(limit), held, g, B, true; limit)
        AR._limit_step!(s, share, width, grp, g, d, held, limit, zeros(2), zeros(2))
        @test s == [0.5, 0.25]

        # Ordinary shifted step for G = (y - x + 0.5, 1 - y) at (0.5, 0).
        share, width, grp, g = [0.1], [1.0, Inf], [1, 1], [0.0, 1.0]
        limit = AR._limit_sigma!(zeros(1), share, width, grp, g, held)
        @test limit == [0.0]
        s = [0.25, 0.5]
        AR._limit_step!(s, share, width, grp, g, d, held, limit, zeros(1), zeros(1))
        @test s == [0.1, 0.2]
    end
    @testset "salt_dip: steps limited to a share of the box (D313)" begin
        # Two traced aerosol sections' residuals. Newton stays in cell 2's
        # local minimum, which holds no root; limited steps reach each cell's
        # first stable root, whatever the share. Just below cell 1's unstable
        # root the flow falls back to the first.
        want = [0.12722830699125282, 0.14639355366290574]
        function dip(change!, z0 = 0.0)
            return mktempdir() do dir
                model = JSON.parsefile(joinpath(PFIX, "salt_dip", "model.esm"))
                model["models"]["Salt"]["variables"]["z"]["default"] = z0
                write(joinpath(dir, "model.esm"), JSON.json(model))
                rc = JSON.parsefile(joinpath(PFIX, "salt_dip", "step_limit.run.json"))
                change!(rc["schedule"]["method"])
                write(joinpath(dir, "dip.run.json"), JSON.json(rc))
                out = joinpath(dir, "plan")
                AR.write_plan(AR.plan(joinpath(dir, "dip.run.json")), out)
                run, pp = AR.build_plan_run(out)
                AR.forward!(run; history = true)
                return run, pp
            end
        end
        run, _ = dip() do method
            delete!(method, "ptc")
            method["newton"] = Dict{String, Any}()
            method["linesearch"] = "backtracking"
        end
        @test run.retcode == "SolveFailure"
        function limited(share, z0)
            run, pp = dip(method -> method["ptc"]["step_limit"] = share, z0)
            @test run.retcode == "Success"
            @test isapprox(_end(run, pp, "Salt.z"), want; atol = 1.0e-9, rtol = 0)
            return _solve_record(run).iterations
        end
        for (n, most) in ((8, 25), (16, 35), (64, 80))
            @test limited(1 / n, 0.0) <= most
        end
        limited(1 / 16, 0.136)
    end
    @testset "section_blocks: blocks as small as the coupling, each converging on its own (D256)" begin
        # Stopped blocks have no matrix, even when their rows were evaluated.
        B = AR.SolveBlocks([[1], [2]], [(1, 1), (2, 1)])
        matrices = AR._block_matrices(Dict((1, 1) => -1.0, (2, 2) => -2.0), 0.0, falses(2), B, [false, true])
        @test matrices[1] === nothing
        @test only(matrices[2]) == 2.0
        # w[cell, sec], s[cell, sec, salt], column-major.
        T1 = [2.0 3.0 0.4 0.2; 0.5 4.0 1.5 5.0]
        T2 = [1.0 1.0 1.0 0.3; 1.0 2.0 0.5 1.0]
        w = [T1[c, q] > T2[c, q] ? T2[c, q] : (T1[c, q] + T2[c, q]) / 2 for c in 1:2, q in 1:4]
        s = zeros(2, 4, 2)
        for c in 1:2, q in 1:4
            T1[c, q] > T2[c, q] && (s[c, q, 1] = T1[c, q] - T2[c, q])
        end
        for case in ("newton_block", "newton_global", "ptc_block")
            run, pp = _run_case("section_blocks", case)
            @test isapprox(_end(run, pp, "Phase.w"), vec(w); atol = 1.0e-10)
            @test isapprox(_end(run, pp, "Phase.s"), vec(s); atol = 1.0e-10)
        end
        # Under step_scope block, changing T1[2, 4] leaves section (1, 1)'s
        # bits unchanged.
        fixture = joinpath(PFIX, "section_blocks")
        for case in ("newton_block", "ptc_block")
            ends = map((nothing, 9.0)) do t1
                model = JSON.parsefile(joinpath(fixture, "model.esm"))
                t1 === nothing || (model["models"]["Phase"]["variables"]["T1"]["default"][2][4] = t1)
                dir, out = mktempdir(), mktempdir()
                write(joinpath(dir, "model.esm"), JSON.json(model))
                cp(joinpath(fixture, "$case.run.json"), joinpath(dir, "$case.run.json"))
                AR.write_plan(AR.plan(joinpath(dir, "$case.run.json")), out)
                run, pp = AR.build_plan_run(out)
                AR.forward!(run; history = true)
                (_end(run, pp, "Phase.w"), _end(run, pp, "Phase.s"))
            end
            (wa, sa), (wb, sb) = ends
            @test wa[1] === wb[1]
            @test sa[1] === sb[1] && sa[9] === sb[9]
            @test wa[8] != wb[8]
        end
    end
    @testset "box_relax: MOSAIC's relaxation (D173)" begin
        # Cell 2 snaps to 0 on the first pass, cell 3 stops when its solid
        # passes 98% of its total (pass 4), cell 1 when its measure is within
        # 0.01 (pass 9). With 3 passes and on_maxiter accept the solve keeps
        # the third pass's iterate.
        run, pp = _run_case("box_relax", "relax")
        @test isapprox(_end(run, pp, "Salt.E"), [6.0232220185800935, 0.0, 9.933]; atol = 1.0e-12)
        rec = _solve_record(run)
        @test rec.iterations == 9
        @test rec.active["Salt.E"][1] == [1]
        @test isempty(rec.active["Salt.E"][3])
        run, pp = _run_case("box_relax", "relax_accept")
        @test isapprox(_end(run, pp, "Salt.E"), [8.986666666666666, 0.0, 9.933]; atol = 1.0e-12)
        @test _solve_record(run).iterations == 3
    end
    @testset "partial snaps read only the current slots" begin
        vals = [ARReadState([1.0, 0.0], Int[])]
        cell_vals = [ARReadState([0.0, 1.0], Int[])]
        cs = (; vals, cell_vals, hit = Bool[true, false], cells = (cell_of = [2, 1],))
        stopped = falses(2)
        AR._relax_stop!(stopped, [[1], [2]], cs, [(1, 1), (1, 2)], ones(2), 0.0)
        @test all(stopped)
        @test only(vals).reads == [1]
        @test only(cell_vals).reads == [2]
    end

    @testset "relax evaluates a snapped cell again" begin
        # The stop observed of a pass is read at its snapped iterate: cell 2
        # stops once its salt 1 is 0, which the first pass's snap makes it, so
        # its salt 2 never leaves 0. Cell 1 snaps nothing and goes on.
        mktempdir() do dir
            fixture = joinpath(PFIX, "box_relax_group")
            model = JSON.parsefile(joinpath(fixture, "model.esm"))
            rhs = model["models"]["Salt"]["equations"][6]["rhs"]
            op(name, args...) = Dict("op" => name, "args" => Any[args...])
            snapped = op("and", op("==", "i", 2), op("==", op("index", "E", "i", 1), 0.0))
            rhs["expr"] = op("ifelse", snapped, 1.0, rhs["expr"])
            write(joinpath(dir, "model.esm"), JSON.json(model))
            path = joinpath(dir, "run.json")
            cp(joinpath(fixture, "grouped.run.json"), path)
            out = joinpath(dir, "plan")
            mkpath(out)
            AR.write_plan(AR.plan(path), out)
            run, pp = AR.build_plan_run(out)
            AR.forward!(run; history = true)
            @test isapprox(_end(run, pp, "Salt.E"), [8.986666666666666, 0.0, 9.933, 0.0]; atol = 1.0e-12)
            @test _solve_record(run).iterations == 4
        end
    end
    @testset "a later snap in one cell leaves the others their pass's values" begin
        # Cell 2 snaps salt 1 on pass 1 and salt 2 on pass 3 or 4; cell 1 never
        # snaps. On pass 3 cell 1 still steps by its liquid, which every pass
        # changes, and on pass 4 its salt 2 has just reached 98% solid, which
        # stops the cell. Values of an earlier pass would change the end state,
        # and in the second case the number of passes.
        for start in (0.03, 0.3)
            mktempdir() do dir
                fixture = joinpath(PFIX, "box_relax_group")
                model = JSON.parsefile(joinpath(fixture, "model.esm"))
                vars = model["models"]["Salt"]["variables"]
                vars["T"]["default"][2] = [1.0, 1.0]
                vars["E0"]["default"][2] = [0.005, start]
                write(joinpath(dir, "model.esm"), JSON.json(model))
                path = joinpath(dir, "run.json")
                cp(joinpath(fixture, "grouped.run.json"), path)
                out = joinpath(dir, "plan")
                mkpath(out)
                AR.write_plan(AR.plan(path), out)
                run, pp = AR.build_plan_run(out)
                AR.forward!(run; history = true)
                @test run.root.cells !== nothing
                @test isapprox(_end(run, pp, "Salt.E"), [8.986666666666666, 0.0, 9.933, 0.0]; atol = 1.0e-12)
                @test _solve_record(run).iterations == 4
            end
        end
    end
    @testset "later snaps in a grouped subcycle, which takes only its own observeds" begin
        # The same with one group per salt, whose solves hold the observeds at
        # their own elements alone. In each group cell 2 snaps on pass 1 and
        # cell 3 on pass 3 (salt 1) or 4 (salt 2); cell 1 never snaps.
        mktempdir() do dir
            fixture = joinpath(PFIX, "box_relax_group")
            model = JSON.parsefile(joinpath(fixture, "model.esm"))
            model["index_sets"]["cell"]["size"] = 3
            vars = model["models"]["Salt"]["variables"]
            vars["T"]["default"] = [[10.0, 10.0], [1.0, 1.0], [1.0, 1.0]]
            vars["K"]["default"] = [[4.0, 0.1], [2.0, 2.0], [2.0, 2.0]]
            vars["E0"]["default"] = [[0.0, 0.0], [0.005, 0.005], [0.03, 0.3]]
            write(joinpath(dir, "model.esm"), JSON.json(model))
            rc = JSON.parsefile(joinpath(fixture, "grouped.run.json"))
            rc["schedule"]["method"]["relax"]["group"] = ["cell", "salt"]
            rc["schedule"] = Dict("subcycle" => rc["schedule"], "group" => ["salt"], "limits" => [Dict("max" => 1)])
            path = joinpath(dir, "run.json")
            write(path, JSON.json(rc))
            out = joinpath(dir, "plan")
            mkpath(out)
            AR.write_plan(AR.plan(path), out)
            run, pp = AR.build_plan_run(out)
            subcycle = only(m for m in AR.allnodes(run.root) if m isa AR.GroupedSubcycleNode)
            solves = [m for g in subcycle.children for m in AR.allnodes(g) if m isa AR.SolveNode]
            @test length(solves) == 2
            @test all(m -> m.cells !== nothing, solves)
            @test all(m -> all(at -> length(at) == 3, m.take[].at), solves)
            AR.forward!(run; history = true)
            @test isapprox(_end(run, pp, "Salt.E"), [6.0232220185800935, 0.0, 0.0, 9.933, 0.0, 0.0]; atol = 1.0e-12)
            @test [r.iterations for r in run.tape.records if r isa AR.SolveRecord] == [9, 4]
        end
    end
    @testset "box_relax_last: last_pass (D221)" begin
        # Salt.W is the liquid L = T - E at the iterate each cell's last pass
        # started from: cell 2 snaps on its first pass, so its liquid is the
        # one before the snap; with 3 passes cells 1 and 3 report the liquid
        # after two passes, one step behind the solids kept.
        run, pp = _run_case("box_relax_last", "last")
        @test isapprox(_end(run, pp, "Salt.E"), [6.0232220185800935, 0.0, 9.933]; atol = 1.0e-12)
        w = _end(run, pp, "Salt.W")
        @test isapprox(w, [10.0 - 6.0232220185800935, 0.995, 10.0 - 9.933]; atol = 1.0e-12)
        rec = _solve_record(run)
        @test rec.iterations == 9
        @test rec.last_pass == w
        run, pp = _run_case("box_relax_last", "last_accept")
        @test isapprox(_end(run, pp, "Salt.E"), [8.986666666666666, 0.0, 9.933]; atol = 1.0e-12)
        @test isapprox(_end(run, pp, "Salt.W"), [0.8, 0.995, 0.67]; atol = 1.0e-12)
    end
    @testset "box_relax_last in a grouped subcycle: a record holds its group's last_pass values" begin
        # One cell per group: each solve's record holds its own cell's value
        # and no other's (spec/tape.md §2).
        mktempdir() do dir
            fixture = joinpath(PFIX, "box_relax_last")
            cp(joinpath(fixture, "model.esm"), joinpath(dir, "model.esm"))
            rc = JSON.parsefile(joinpath(fixture, "last.run.json"))
            rc["schedule"] = Dict("subcycle" => rc["schedule"], "group" => ["cell"], "limits" => [Dict("max" => 1)])
            path = joinpath(dir, "run.json")
            write(path, JSON.json(rc))
            out = joinpath(dir, "plan")
            mkpath(out)
            AR.write_plan(AR.plan(path), out)
            run, pp = AR.build_plan_run(out)
            AR.forward!(run; history = true)
            w = _end(run, pp, "Salt.W")
            @test isapprox(w, [10.0 - 6.0232220185800935, 0.995, 10.0 - 9.933]; atol = 1.0e-12)
            records = [r for r in run.tape.records if r isa AR.SolveRecord]
            @test [r.last_pass for r in records] == [[x] for x in w]
        end
    end
    @testset "box_relax_group: relax grouped by index sets (D174)" begin
        # E[cell, salt], column-major. Grouped by cell, salt 2 of cell 1
        # reaching 98% solid (pass 4) stops salt 1 of cell 1 too; cell 2
        # stops at pass 9. Ungrouped, the plan's blocks are one per element.
        run, pp = _run_case("box_relax_group", "grouped")
        @test isapprox(_end(run, pp, "Salt.E"), [8.986666666666666, 0.0, 9.933, 3.0116110092900468]; atol = 1.0e-12)
        rec = _solve_record(run)
        @test rec.iterations == 9
        @test rec.active["Salt.E"][1] == [1]
        @testset "a solve is restricted to all its groups in one pass" begin
            info = run.root.info
            keeps = [Set(info.dofs[run.root.cells.cell_of .== g]) for g in 1:2]
            group_of = ARReadState(Float64[d in keeps[1] ? 1 : d in keeps[2] ? 2 : 0 for d in eachindex(run.u0)], Int[])
            for (keep, got) in zip(keeps, AR.restrict_infos(info, group_of, keeps))
                sel = findall(in(keep), info.dofs)
                @test got.dofs == info.dofs[sel] && got.names == info.names[sel]
                @test isequal((got.lower, got.upper), (info.lower[sel], info.upper[sel]))
                @test got.blocks == filter(!isempty, [Int[findfirst(==(i), sel) for i in b if i in sel] for b in info.blocks])
                @test got.elems == AR.element_offsets(info)[sel]
                @test got.keep == keep
            end
            @test group_of.reads == info.dofs
        end
        if isdefined(AR.EarthSciAST, :cell_program)
            @testset "a one-cell relax solve makes no partial-pass state copy" begin
                node = run.root
                op = only(node.ops)
                keep = Set(node.info.dofs[node.cells.cell_of .== 1])
                info = AR.restrict_info(node.info, keep)
                cells = AR.relax_cells(op, info, ["cell"])
                @test size(cells.cells, 2) == 1
                # Restricting the solve must reuse the whole solve's
                # inverse bindings and block geometry for both documents.
                for (restricted, full) in ((cells.rreads, node.cells.rreads), (cells.freads, node.cells.freads))
                    @test restricted.canonical === full.canonical
                    @test restricted.blocks === full.blocks
                end
                u = Float64.(run.u0)
                z0 = u[info.dofs]
                a, b = ARReadState(u, Int[]), ARReadState(u, Int[])
                plain = AR.run_solve(node.ops, info, a, run.p, 0.0, node.method, z0, z0, pp.prob.pnames)
                scoped = AR.run_solve(node.ops, info, b, run.p, 0.0, node.method, z0, z0, pp.prob.pnames; cells)
                @test reinterpret(UInt64, scoped.z) == reinterpret(UInt64, plain.z)
                @test (scoped.ok, scoped.iterations) == (true, 4)
                @test b.reads == a.reads
            end
        end
        run, pp = _run_case("box_relax_group", "ungrouped")
        @test isapprox(_end(run, pp, "Salt.E"), [6.0232220185800935, 0.0, 9.933, 3.0116110092900468]; atol = 1.0e-12)
        @test _solve_record(run).iterations == 9
    end
    @testset "an evaluation at cells keeps its workspace typed" begin
        # A captured variable assigned twice is boxed, and every value read
        # from it then goes through a dynamic call, parameter by parameter.
        code = Base.uncompressed_ast(only(methods(AR._relax_cells_eval))).code
        @test !isempty(code)
        @test !any(x -> occursin("Core.Box", string(x)), code)
    end
    @testset "box_relax_group: relax evaluates only the groups still iterating (D190)" begin
        # Grouped by cell, cell 1 stops at pass 4 and cell 2 at pass 9; from
        # pass 5 the node evaluates cell 2's documents alone, to the iterate
        # evaluating every cell gives, bit for bit. With six passes and
        # on_maxiter accept, cell 2 is still iterating at the cap.
        for (maxiter, want, iters) in (
                (80, [8.986666666666666, 0.0, 9.933, 3.0116110092900468], 9),
                (6, [8.986666666666666, 0.0, 9.933, 2.881127485005571], 6),
            )
            dir = mktempdir()
            model = JSON.parsefile(joinpath(PFIX, "box_relax_group", "model.esm"))
            rc = JSON.parsefile(joinpath(PFIX, "box_relax_group", "grouped.run.json"))
            if maxiter == 80
                # A large state outside the solve makes a full copy visible.
                rc["axes"] = Dict("horizontal" => ["cell", "salt"])
                model["index_sets"]["extra"] = Dict("kind" => "interval", "size" => 1 << 14)
                model["models"]["Extra"] = Dict(
                    "variables" => Dict("x" => Dict("type" => "unknown", "shape" => ["extra"], "default" => 0.0)),
                    "equations" => [Dict("lhs" => Dict("op" => "D", "args" => ["x"], "wrt" => "t"), "rhs" => 0.0)],
                )
            end
            write(joinpath(dir, "model.esm"), JSON.json(model))
            rc["schedule"]["method"]["maxiter"] = maxiter
            maxiter == 80 || (rc["schedule"]["method"]["on_maxiter"] = "accept")
            path = joinpath(dir, "grouped.run.json")
            write(path, JSON.json(rc))
            out = mktempdir()
            AR.write_plan(AR.plan(path), out)
            run, pp = AR.build_plan_run(out)
            node = run.root
            @test node isa AR.SolveNode
            @test (node.cells !== nothing) == isdefined(AR.EarthSciAST, :cell_program)
            u = Float64.(run.u0)
            init = u[node.info.dofs]
            o = AR.run_solve(node.ops, node.info, u, run.p, 0.0, node.method, init, init, pp.prob.pnames; cells = node.cells)
            w = AR.run_solve(node.ops, node.info, u, run.p, 0.0, node.method, init, init, pp.prob.pnames)
            @test reinterpret(UInt64, o.z) == reinterpret(UInt64, w.z)
            @test (o.ok, o.iterations) == (w.ok, w.iterations) == (true, iters)
            @test isapprox(o.z, want; atol = 1.0e-12)
            node.cells === nothing && continue
            # The cells evaluated in one call are a setting, which changes no value.
            op = only(node.ops)
            sets = AR._relax_sets(node.method, op)
            info2 = _separate_residual(node.info)
            batch = AR.RELAX_BATCH_CELLS[]
            for n in (1, 2 * batch)
                AR.RELAX_BATCH_CELLS[] = n
                cells, cells2 = try
                    AR.relax_cells(op, node.info, sets), AR.relax_cells(op, info2, sets)
                finally
                    AR.RELAX_BATCH_CELLS[] = batch
                end
                @test cells.fcp.lanes.C == cells.bcp.lanes.C == n
                @test cells2.fcp.lanes.C == cells2.rcp.lanes.C == n
                b = AR.run_solve(node.ops, node.info, u, run.p, 0.0, node.method, init, init, pp.prob.pnames; cells)
                @test reinterpret(UInt64, b.z) == reinterpret(UInt64, o.z) && b.iterations == o.iterations
            end
            if maxiter == 80
                # Several passes run only cell 2.
                @test length(u) >= 1 << 14
                start = copy(u)
                task_local_storage(:esi_group_owned, true) do
                    solve() = AR.run_solve(node.ops, node.info, u, run.p, 0.0, node.method, init, init, pp.prob.pnames; cells = node.cells)
                    owned = solve()
                    @test owned.z == o.z
                    @test owned.iterations == o.iterations
                    @test u == start
                    @test (@allocated solve()) < sizeof(u)
                end
            end
            # An evaluation at a cell reads the model state at that cell's
            # elements only, and writes the values at that cell only, the
            # values of the evaluation at every cell.
            rc = node.cells
            names = node.ops[1].layout.names
            x = copy(u)
            x[node.info.dofs] = o.z
            all_cells = collect(1:size(rc.cells, 2))
            gall = AR.relax_residual!(fill(NaN, length(o.z)), rc, x, run.p, 0.0, all_cells)
            vall = AR.relax_frozen!(AR.frozen_values(rc.F, x, run.p, 0.0), rc, x, run.p, 0.0, all_cells)
            for c in all_cells
                at_cell = Set(i for (i, n) in enumerate(names) if parse(Int, match(r"\[(\d+)", n)[1]) == rc.cells[1, c])
                xr = ARReadState(copy(x), Int[])
                g = AR.relax_residual!(fill(NaN, length(o.z)), rc, xr, run.p, 0.0, [c])
                @test !isempty(xr.reads) && issubset(xr.reads, at_cell)
                on = rc.cell_of .== c
                @test reinterpret(UInt64, g[on]) == reinterpret(UInt64, gall[on]) && all(isnan, g[.!on])
                xr = ARReadState(copy(x), Int[])
                v = AR.relax_frozen!([fill(NaN, length(w)) for w in vall], rc, xr, run.p, 0.0, [c])
                @test !isempty(xr.reads) && issubset(xr.reads, at_cell)
                written = Set((k, e) for (k, e, _) in rc.fcat[c])
                for (k, values) in enumerate(v), e in eachindex(values)
                    @test (k, e) in written ? values[e] === vall[k][e] : isnan(values[e])
                end
            end
        end
    end
    @testset "relax stops active blocks by observed or measure" begin
        blocks = [[1, 2], [3, 4], [5, 6], [7]]
        stopped = BitVector([false, false, false, true])
        vals = [[-1.0, 0.0, 0.0]]
        stop = AR.RelaxSlotTable([nothing, (1, 1), (1, 2), nothing, (1, 3), nothing, nothing])
        φ = [1.0, 1.0, -0.125, 0.0, 0.0, 1.0, 1.0]
        AR._relax_stop!(stopped, blocks, vals, stop, φ, 0.125)
        @test stopped == [true, true, false, true]
    end
    @testset "relax active-cell buffer" begin
        on = trues(194)
        buf = Int[]
        @test AR._relax_active_cells!(buf, on) === nothing
        @test isempty(buf)

        fill!(on, false)
        on[[2, 129, 194]] .= true
        @test AR._relax_active_cells!(buf, on) === buf
        @test buf == [2, 129, 194]
        on[129] = false
        @test AR._relax_active_cells!(buf, on) == [2, 194]
    end
    @testset "relax slots are cached by frozen layout and part mapping" begin
        F = AR.FrozenDocs(
            ["field", "scalar", "wrong_size"], nothing, nothing, 9,
            [1, 2, 3], [[4, 5], [6], [7, 8, 9]], NTuple{3, Int}[]
        )
        info = AR.AlgebraicInfo([1, 2, 3], ["z", "z", "w"], fill(nothing, 3), fill(nothing, 3), F)
        part = Dict("z" => "field")
        same = Dict("z" => "field")
        @test same !== part
        slots = AR._relax_slots(info, F, part)
        @test slots == [(1, 1), (1, 2), nothing]
        @test AR._relax_slots(info, F, same) === slots
        rebound = AR.FrozenDocs(F.names, Ref(:residual), Ref(:jacobian), F.nf, F.tolf, F.fdofs, F.points)
        @test AR._relax_slots(info, rebound, same) === slots

        renamed = AR.FrozenDocs(["scalar", "field", "wrong_size"], F.resid, F.jac, F.nf, F.tolf, F.fdofs, F.points)
        renamed_slots = AR._relax_slots(info, renamed, same)
        @test renamed_slots !== slots
        @test renamed_slots == [(2, 1), (2, 1), nothing]

        resized = AR.FrozenDocs(F.names, F.resid, F.jac, F.nf, F.tolf, [[4], [6], [7, 8, 9]], F.points)
        resized_slots = AR._relax_slots(info, resized, same)
        @test resized_slots !== slots
        @test resized_slots == [(1, 1), (1, 1), nothing]

        other = AR._relax_slots(info, F, Dict("z" => "scalar"))
        @test other !== slots
        @test other == [(2, 1), (2, 1), nothing]
        @test_throws AR.ConfigError AR._relax_slots(info, F, Dict("z" => "wrong_size"))
    end
    @testset "box_relax_last: one evaluation per relax pass (D245)" begin
        # The frozen residual document gives the residual: a pass evaluates
        # it once, at cells or over the whole domain, and the last-pass
        # observeds come from the passes. The iterate, the passes and the
        # last-pass values are those of the two documents, bit for bit.
        out = _algebraic_golden("box_relax_last", "last")
        @test JSON.parsefile(joinpath(out, "plan.json"))["operators"]["salt"]["frozen_gives_residual"] === true
        run, pp = AR.build_plan_run(out; cache = ALGEBRAIC_DOCUMENT_CACHE)
        node = run.root
        @test node isa AR.SolveNode
        F = node.info.frozen
        @test F.gives_residual
        # The same documents, read as two: G from the residual document.
        info2 = _separate_residual(node.info)
        sets = AR._relax_sets(node.method, only(node.ops))
        cells2 = AR.relax_cells(only(node.ops), info2, sets)
        if node.cells !== nothing
            @test node.cells.rcp === nothing
            @test cells2.rcp !== nothing
        end
        u = Float64.(run.u0)
        init = u[node.info.dofs]
        solve(info, cells) = AR.run_solve(node.ops, info, u, run.p, 0.0, node.method, init, init, pp.prob.pnames; cells)
        bits(o) = (reinterpret(UInt64, o.z), o.ok, o.iterations, [reinterpret(UInt64, v) for v in o.last_pass])
        one = solve(node.info, node.cells)
        @test one.ok && one.iterations == 9
        @test isapprox(only(one.last_pass), [10.0 - 6.0232220185800935, 0.995, 10.0 - 9.933]; atol = 1.0e-12)
        for o in (solve(node.info, nothing), solve(info2, cells2), solve(info2, nothing))
            @test bits(o) == bits(one)
        end
        # The memo of an invocation's last evaluation: G at the same
        # unknowns and parameters is the stored one, a different z evaluates.
        E = AR.SolveEvals()
        g1 = AR.eval_residual!(E, node.ops, node.info.dofs, u, init, run.p, 0.0)
        @test E.g == g1 && E.vals === nothing
        v, g2 = AR.eval_both!(E, node.ops, F, node.info.dofs, u, init, run.p, 0.0)
        @test reinterpret(UInt64, g2) == reinterpret(UInt64, g1) && E.vals == v
        z2 = init .+ 0.5
        g3 = AR.eval_residual!(E, node.ops, node.info.dofs, u, z2, run.p, 0.0)
        @test E.z == z2 && E.vals === nothing && g3 != g1
        # -0.0 is not 0.0 to the memo.
        @test !AR._same_values([0.0], [-0.0]) && AR._same_values([NaN], [NaN])
    end
    @testset "relax snap evaluates only the frozen observeds" begin
        fixture = joinpath(PFIX, "box_relax_last")
        mktempdir() do dir
            model = JSON.parsefile(joinpath(fixture, "model.esm"))
            model["index_sets"]["class"] = Dict("kind" => "interval", "size" => 2)
            salt = model["models"]["Salt"]
            # Cells 1 and 3 are already at equilibrium. Cell 2 snaps and
            # stops on its first pass, when only its observeds are needed.
            salt["variables"]["T"]["default"] = [4.0, 1.0, 0.1]
            salt["variables"]["class"] = Dict("type" => "parameter", "default" => 2.0)
            salt["variables"]["table"] = Dict("type" => "parameter", "shape" => ["class"], "default" => [0.0, 1.0])
            lhs = only(e["lhs"] for e in salt["equations"] if e["lhs"] isa AbstractDict && e["lhs"]["op"] == "faq")
            op(name, args...) = Dict("op" => name, "args" => Any[args...])
            snapped = op("and", op("==", op("index", "T", "i"), 1.0), op("==", op("index", "E", "i"), 0.0))
            lookup = op("index", "table", op("floor", op("ifelse", snapped, "class", 1)))
            lhs["expr"] = op("+", lhs["expr"], lookup)
            write(joinpath(dir, "model.esm"), JSON.json(model))

            rc = JSON.parsefile(joinpath(fixture, "last.run.json"))
            rc["schedule"]["method"]["relax"]["group"] = ["cell"]
            path = joinpath(dir, "last.run.json")
            write(path, JSON.json(rc))
            AR.write_plan(AR.plan(path), dir)
            run, pp = AR.build_plan_run(dir)
            node = run.root
            @test node.info.frozen.gives_residual

            # The table is valid at planning defaults. With the runtime
            # class, its out-of-bounds index is read only after the snap.
            p = copy(run.p)
            p[findfirst(==("Salt.class"), pp.prob.pnames)] = 4.0
            u = Float64.(run.u0)
            init = u[node.info.dofs]
            result = AR.run_solve(node.ops, node.info, u, p, 0.0, node.method, init, init, pp.prob.pnames)
            @test result.ok
            @test result.iterations == 1
            @test result.z == zeros(3)
            @test only(result.last_pass)[2] == 0.995
        end
    end
    @testset "solve memo misses do not copy unrelated gridded parameters" begin
        run, _ = _run_case("box_relax_last", "last")
        node = run.root
        u = run.u0
        dofs = node.info.dofs
        z = u[dofs]
        p = vcat(run.p, zeros(100_000))
        E = AR.SolveEvals()
        AR.eval_residual!(E, node.ops, dofs, u, z, p, 0.0)
        z2 = z .+ 0.5
        @test (@allocated AR.eval_residual!(E, node.ops, dofs, u, z2, p, 0.0)) < sizeof(p)
    end
    @testset "a change of the rows held at bounds is found without a list" begin
        z, g, l, h = [0.0, 1.0, 2.0, 3.0], [-1.0, 0.5, 1.0, NaN], zeros(4), fill(3.0, 4)
        held = AR._bound_held(z, g, l, h)
        @test held == [true, false, true, false]
        changed(held) = AR._bound_changed(held, z, g, l, h)
        @test !changed(held)
        for i in eachindex(held)
            other = copy(held)
            other[i] = !other[i]
            @test changed(other)
        end
        bytes() = @allocated AR._bound_changed(held, z, g, l, h)
        bytes()
        @test bytes() == 0
    end
    @testset "a solve keeps no variable in an untyped box" begin
        # The check itself: an argument and a local variable it must find.
        @test _boxed_variables(_boxed_argument) == ["v"]
        @test _boxed_variables(_boxed_local) == ["w"]
        for f in (AR.solve_attempt, AR._run_solve, AR.eval_block_residual!, AR.relax_attempt, AR._owned_residual_at)
            @test isempty(_boxed_variables(f))
        end
    end
    @testset "reusing a planner backend releases frozen observeds" begin
        backend = AR.DiffBackend()
        AR.plan(joinpath(PFIX, "toy_picard_roots", "rel_change.run.json"); backend)
        @test Set(keys(backend.frozen_observeds)) == Set(["picard"])
        AR.plan(joinpath(PFIX, "box_relax_last", "last.run.json"); backend)
        @test Set(keys(backend.frozen_observeds)) == Set(["salt"])
    end
    @testset "relax reads file forcing only in the residual" begin
        ref, rp = _run_case("box_relax_last", "last")
        mktempdir() do dir
            toy = joinpath(CONF, "toys", "data_decay.esm")
            data = JSON.parsefile(toy)["data_sources"]["Scale"]
            cp(joinpath(dirname(toy), data["source"]["url_template"]), joinpath(dir, "scale.nc"))
            data["source"]["url_template"] = "scale.nc"
            fixture = joinpath(PFIX, "box_relax_last")
            model = JSON.parsefile(joinpath(fixture, "model.esm"))
            model["data_sources"] = Dict("Scale" => data)
            model["index_sets"]["class"] = Dict("kind" => "interval", "size" => 2)
            salt = model["models"]["Salt"]
            salt["variables"]["land"] = Dict(
                "type" => "parameter", "shape" => ["cell"], "default" => 4.0,
                "update" => Dict("kind" => "data", "source" => "Scale", "from" => Dict("file_variable" => "S"))
            )
            salt["variables"]["table"] = Dict("type" => "parameter", "shape" => ["class"], "default" => [0.0, 1.0])
            lhs = only(e["lhs"] for e in salt["equations"] if e["lhs"] isa AbstractDict && e["lhs"]["op"] == "faq")
            land = Dict("op" => "index", "args" => ["land", "i"])
            lookup = Dict("op" => "index", "args" => ["table", Dict("op" => "floor", "args" => [land])])
            lhs["expr"] = Dict("op" => "+", "args" => [lhs["expr"], lookup])
            write(joinpath(dir, "model.esm"), JSON.json(model))
            path = joinpath(dir, "last.run.json")
            write(path, read(joinpath(fixture, "last.run.json"), String))
            AR.write_plan(AR.plan(path), dir)
            @testset "indexed recurrence = $indexed" for indexed in (false, true)
                if indexed
                    # Exercise the loader with an indexed recurrence in the combined
                    # artifact. EarthSciAST 0.20's planner build cannot bind a live
                    # array read inside a sweep. With the file's first class (1),
                    # the recurrence adds zero to G. With the default (4), log faults.
                    rel = "derived/salt.frozen_residual.esm"
                    combined = JSON.parsefile(joinpath(dir, rel))
                    salt = combined["models"]["Salt"]
                    salt["variables"]["accum"] = Dict("type" => "unknown", "shape" => ["cell"])
                    op(name, args...) = Dict("op" => name, "args" => Any[args...])
                    region(expr) = Dict("op" => "faq", "args" => [], "output_idx" => ["i"], "ranges" => Dict("i" => Dict("from" => "cell")), "expr" => expr)
                    lag = op("index", "Salt.accum", op("-", "i", 1))
                    input = op("log", op("-", 2, op("floor", op("index", "Salt.land", 1))))
                    push!(
                        salt["equations"], Dict(
                            "lhs" => region(op("index", "Salt.accum", "i")),
                            "rhs" => region(op("ifelse", op("<=", "i", 1), input, op("+", lag, input)))
                        )
                    )
                    rate = only(e["rhs"] for e in salt["equations"] if e["lhs"] isa AbstractDict && e["lhs"]["op"] == "D" && e["lhs"]["args"] == ["Salt.E"])
                    rate["expr"] = op("+", rate["expr"], op("index", "Salt.accum", only(rate["output_idx"])))
                    bytes = JSON.json(combined)
                    write(joinpath(dir, rel), bytes)
                    planpath = joinpath(dir, "plan.json")
                    plan = JSON.parsefile(planpath)
                    plan["derived"][rel]["sha256"] = bytes2hex(AR.sha256(bytes))
                    write(planpath, JSON.json(plan))
                end
                run, pp = AR.build_plan_run(dir)
                @test pp.plan["operators"]["salt"]["frozen_gives_residual"] === true
                AR.forward!(run; history = true)
                @test run.retcode == "Success"
                @test _end(run, pp, "Salt.E") == _end(ref, rp, "Salt.E")
                @test _end(run, pp, "Salt.W") == _end(ref, rp, "Salt.W")
            end
        end
    end
    @testset "robertson_dae" begin
        ode, opp = _run_case("toy_robertson", "rodas4")
        @testset "$case" for (case, rtol) in (("rodas4", 1.0e-8), ("kvaerno4", 1.0e-6), ("trbdf2", 1.0e-4), ("inconsistent", 1.0e-8))
            run, pp = _run_case("toy_robertson_dae", case)
            @test run.outputs[end][1] == 40.0
            y = [_end(run, pp, "Rober.y1")[1], _end(run, pp, "Rober.y2")[1], _end(run, pp, "Rober.y3")[1]]
            @test isapprox(y[1], _end(ode, opp, "Kinetics.y1")[1]; rtol)
            @test isapprox(y[2], _end(ode, opp, "Kinetics.y2")[1]; rtol)
            # The algebraic equation holds exactly at the step ends (stiffly accurate methods).
            @test abs(1 - sum(y)) <= 1.0e-14
        end
    end
    # The adjoint of a solve (spec/adjoint.md §4.6, D127): the parameter
    # products, a parameter and an observed bound, the per-invocation
    # dot-product identity, finite differences of the frozen-tape map
    # (the active set held), and the exact replay.
    @testset "solve adjoint $fixture/$case" for (fixture, case) in (("adjoint_cubic", "newton"), ("adjoint_box", "newton"), ("toy_phase_joint", "adjoint"))
        run, pp = _adjoint_run(fixture, case)
        @test run.retcode == "Success"
        rec = _solve_record(run)
        node = run.root
        @test node isa AR.SolveNode
        held, up = AR.held_set(node.info, rec.active)
        u = run.checkpoints[1].u
        mis, p̄ = _node_dot(node.ops, node.info, u, rec.z, run.p, rec.t, held, up, run.wrt_p)
        @test mis <= 1.0e-12
        err, D = _fd_error(run)
        @test err <= 1.0e-6
        @test D != 0
        # The tape replays exactly (spec/adjoint.md §7.4).
        ur, _, _ = AR.replay(run)
        @test ur == run.u
        if fixture == "adjoint_box"
            # Both bounds active: dz₁/dcap = zmax₁ through the frozen residual's
            # product, dz₂/dzlo = 1 through the parameter bound, and b does not
            # move an unknown held at a bound.
            _, _, g = AR.gradient(run)
            pn = pp.prob.pnames
            @test g[findfirst(==("Box.cap"), pn)] ≈ 0.25 atol = 1.0e-14
            @test g[findfirst(==("Box.zlo"), pn)] ≈ 1.0 atol = 1.0e-14
            @test g[findfirst(==("Box.beta"), pn)] == 0.0
        elseif fixture == "adjoint_cubic"
            # Σ dz/da = Σ cᵢ / (1 + 3zᵢ²).
            _, _, g = AR.gradient(run)
            z = _end(run, pp, "Cubic.z")
            @test only(g) ≈ sum([1.0, 2.0, 3.0, 4.0] ./ (1 .+ 3 .* z .^ 2)) rtol = 1.0e-12
        end
    end
    # D234: after Newton fails, the first PTC step crosses the rise in G from
    # 0.003 to 0.3. Switched evolution relaxation then shrinks the step from
    # 0.1 to 0.001 and keeps it there on the plateau, too small to reach the
    # final descent in 200 iterations. The floor prevents that shrink.
    @testset "ptc dt_min crosses a plateau" begin
        zi = Dict("op" => "index", "args" => ["z", "i"])
        function edge(amplitude, center, width)
            x = Dict("op" => "/", "args" => [Dict("op" => "-", "args" => [zi, center]), width])
            step = Dict("op" => "+", "args" => [1.0, Dict("op" => "tanh", "args" => [x])])
            return Dict("op" => "*", "args" => [amplitude, step])
        end
        rise = Dict("op" => "+", "args" => [0.003, edge(0.1485, 0.00015, 0.00001)])
        # The equation is -G ~ 0, so its residual 0 - (-G) is the rate G.
        minus_g = Dict("op" => "-", "args" => [edge(0.65, 0.95, 0.02), rise])
        model = Dict(
            "esm" => "2.1.0", "metadata" => Dict("name" => "ptc_plateau", "description" => "D234: a rate with a plateau"),
            "index_sets" => Dict("k" => Dict("kind" => "interval", "size" => 2)),
            "models" => Dict(
                "Box" => Dict(
                    "variables" => Dict("z" => Dict("type" => "unknown", "shape" => ["k"], "default" => 0.0, "lb" => 0.0)),
                    "equations" => [
                        Dict(
                            "lhs" => Dict(
                                "op" => "faq", "output_idx" => ["i"], "args" => [],
                                "ranges" => Dict("i" => Dict("from" => "k")), "expr" => minus_g
                            ), "rhs" => 0.0
                        ),
                    ]
                )
            ),
            "solver" => Dict("time_span" => Dict("start" => 0, "end" => 1))
        )
        function plateau(dt_min)
            dir = mktempdir()
            write(joinpath(dir, "model.esm"), JSON.json(model))
            rc = JSON.parsefile(joinpath(PFIX, "adjoint_box", "newton.run.json"))
            delete!(rc, "adjoint")
            ptc = Dict{String, Any}("dt0" => 0.1)
            dt_min === nothing || (ptc["dt_min"] = dt_min)
            rc["schedule"]["method"] = Dict(
                "newton" => Dict(), "converged" => Dict("residual" => 1.0e-12), "maxiter" => 1,
                "recover" => [Dict("method" => Dict("ptc" => ptc, "maxiter" => 200))]
            )
            write(joinpath(dir, "plateau.run.json"), JSON.json(rc))
            out = mktempdir()
            AR.write_plan(AR.plan(joinpath(dir, "plateau.run.json")), out)
            return AR.build_plan_run(out)
        end
        run, _ = plateau(nothing)
        node = run.root
        warm = run.u0[node.info.dofs]
        failed = AR.run_solve(node.ops, node.info, run.u0, run.p, first(run.tspan), node.method, warm, warm, run.prob.pnames)
        @test !failed.ok
        @test failed.recover == ["method"]
        @test failed.iterations == 200
        AR.forward!(run; history = true)
        @test run.retcode == "SolveFailure"
        run, pp = plateau(0.1)
        AR.forward!(run; history = true)
        @test run.retcode == "Success"
        @test _solve_record(run).recover == ["method"]
        want = 0.95 + 0.02 * atanh(0.3 / 0.65 - 1)
        @test all(abs.(_end(run, pp, "Box.z") .- want) .<= 1.0e-10)
    end
    @testset "newton shift skips a converged singular block" begin
        fixture = joinpath(PFIX, "block_steps")
        model = JSON.parsefile(joinpath(fixture, "model.esm"))
        pair = model["models"]["Pair"]
        pair["variables"]["z0"]["default"][1] = 0.0
        pair["variables"]["c"]["default"][2] = 1.0
        args = pair["equations"][1]["lhs"]["expr"]["args"]
        z = Dict("op" => "index", "args" => ["z", "i"])
        args[1]["args"][2] = Dict("op" => "*", "args" => [z, z, z])
        args[2]["args"][2]["args"][1] = z
        rc = JSON.parsefile(joinpath(fixture, "newton_block.run.json"))
        rc["schedule"]["method"]["linsolve"] = Dict("block_lu" => Dict())
        rc["schedule"]["method"]["newton"] = Dict("shift" => 1.0)
        dir, out = mktempdir(), mktempdir()
        write(joinpath(dir, "model.esm"), JSON.json(model))
        path = joinpath(dir, "shift.run.json")
        write(path, JSON.json(rc))
        AR.write_plan(AR.plan(path), out)
        run, pp = AR.build_plan_run(out)
        AR.forward!(run; history = true)
        # At the warm start, cell 1 has G = G_z = 0, and cell 2 has G = 1.
        @test run.retcode == "Success"
        z_end = _end(run, pp, "Pair.z")
        @test z_end[1] == 0.0
        @test z_end[2] ≈ 1.0 atol = 1.0e-12 rtol = 0
    end
    @testset "newton shift retries unusable mixed-bound Newton steps" begin
        fixture = joinpath(PFIX, "adjoint_box")
        model = JSON.parsefile(joinpath(fixture, "model.esm"))
        delete!(model, "index_sets")
        dy = Dict("op" => "-", "args" => ["y", 1.0])
        model["models"]["Box"] = Dict(
            "variables" => Dict(
                "x" => Dict("type" => "unknown", "default" => 0.0, "lb" => 0.0, "ub" => 1.0),
                "y" => Dict("type" => "unknown", "default" => 1.0, "lb" => 0.0)
            ),
            "equations" => [
                Dict("lhs" => Dict("op" => "+", "args" => [1.0, "x"]), "rhs" => 0.0),
                Dict("lhs" => Dict("op" => "*", "args" => [dy, dy, dy]), "rhs" => Dict("op" => "+", "args" => [1.0, "x"])),
            ]
        )
        rc = JSON.parsefile(joinpath(fixture, "newton.run.json"))
        delete!(rc, "adjoint")
        rc["schedule"]["unknowns"] = ["Box.x", "Box.y"]
        rc["schedule"]["method"] = Dict("newton" => Dict("shift" => 1.0), "linsolve" => Dict("dense_lu" => Dict()), "maxiter" => 1)
        equations = model["models"]["Box"]["equations"]
        small_pivot = Dict(
            "lhs" => Dict(
                "op" => "+", "args" => [
                    Dict("op" => "*", "args" => [1.0e-4, "y"]),
                    Dict("op" => "*", "args" => ["y", "y", "y"]),
                ]
            ), "rhs" => 1.0
        )
        for (equation, root) in ((equations[2], 2.0), (Dict("lhs" => dy, "rhs" => 1000.0), 1001.0), (small_pivot, nothing))
            equations[2] = equation
            model["models"]["Box"]["variables"]["y"]["default"] = root === nothing ? 0.0 : 1.0
            rc["schedule"]["method"]["linesearch"] = root === nothing ? "backtracking" : "none"
            rc["schedule"]["method"]["maxiter"] = root === nothing ? 4 : 1
            dir, out = mktempdir(), mktempdir()
            write(joinpath(dir, "model.esm"), JSON.json(model))
            path = joinpath(dir, "shift.run.json")
            write(path, JSON.json(rc))
            AR.write_plan(AR.plan(path), out)
            run, pp = AR.build_plan_run(out)
            AR.forward!(run; history = true)
            @test run.retcode == "Success"
            @test _end(run, pp, "Box.x") == [0.0]
            y = only(_end(run, pp, "Box.y"))
            @test root === nothing ? abs(1.0e-4 * y + y * y * y - 1.0) <= 1.0e-10 : y == root
        end
    end
    # D235's degenerate triple, a toy of MOSAIC's MESA with letovicite: salts
    # A (ion P), B (ion Q) and C = A + B in [0, 1] exchange with a liquid
    # p = 1 - a - c, q = 1 - b - c, rates g = (p - 0.7, q - 0.8, p + q - 1.3).
    # g_C - g_A - g_B = 0.2 everywhere, so with all three free (the start) the
    # Newton system is exactly singular along (+1, +1, -1). The solution is
    # C = 0.35 alone. Plain Newton fails at its first linear solve; with
    # newton.shift the iteration converges.
    @testset "newton shift solves a degenerate triple" begin
        e(k) = Dict("op" => "index", "args" => ["z", k])
        liquid(s) = Dict("op" => "-", "args" => [Dict("op" => "-", "args" => [1.0, e(s)]), e(3)])
        at(v) = Dict("op" => "index", "args" => [v, "i"])
        g = Dict(
            "op" => "-", "args" => [
                Dict("op" => "+", "args" => [Dict("op" => "*", "args" => [at("alpha"), liquid(1)]), Dict("op" => "*", "args" => [at("beta"), liquid(2)])]),
                at("K"),
            ]
        )
        model = Dict(
            "esm" => "2.1.0", "metadata" => Dict("name" => "degenerate_triple", "description" => "D235: three salts, one the sum of the other two"),
            "index_sets" => Dict("salt" => Dict("kind" => "interval", "size" => 3)),
            "models" => Dict(
                "Box" => Dict(
                    "variables" => Dict(
                        "z" => Dict("type" => "unknown", "shape" => ["salt"], "default" => 0.0, "lb" => 0.0, "ub" => 1.0),
                        "K" => Dict("type" => "parameter", "shape" => ["salt"], "default" => [0.7, 0.8, 1.3]),
                        "alpha" => Dict("type" => "parameter", "shape" => ["salt"], "default" => [1.0, 0.0, 1.0]),
                        "beta" => Dict("type" => "parameter", "shape" => ["salt"], "default" => [0.0, 1.0, 1.0]),
                    ),
                    "equations" => [
                        # The equation is -g ~ 0, so its residual 0 - (-g) is the rate g.
                        Dict(
                            "lhs" => Dict(
                                "op" => "faq", "output_idx" => ["i"], "args" => [],
                                "ranges" => Dict("i" => Dict("from" => "salt")), "expr" => Dict("op" => "-", "args" => [g])
                            ), "rhs" => 0.0
                        ),
                    ]
                )
            ),
            "solver" => Dict("time_span" => Dict("start" => 0, "end" => 1))
        )
        function triple(newton)
            dir = mktempdir()
            write(joinpath(dir, "model.esm"), JSON.json(model))
            rc = JSON.parsefile(joinpath(PFIX, "adjoint_box", "newton.run.json"))
            delete!(rc, "adjoint")
            rc["schedule"]["method"] = Dict(
                "newton" => newton, "linesearch" => "backtracking", "converged" => Dict("residual" => 1.0e-12), "maxiter" => 50
            )
            write(joinpath(dir, "triple.run.json"), JSON.json(rc))
            out = mktempdir()
            AR.write_plan(AR.plan(joinpath(dir, "triple.run.json")), out)
            run, pp = AR.build_plan_run(out)
            AR.forward!(run; history = true)
            return run, pp
        end
        run, _ = triple(Dict{String, Any}())
        @test run.retcode == "SolveFailure"
        for c in (0.1, 1.0, 10.0)
            run, pp = triple(Dict{String, Any}("shift" => c))
            @test run.retcode == "Success"
            rec = _solve_record(run)
            @test isempty(rec.recover)
            @test rec.iterations <= 12
            @test all(abs.(_end(run, pp, "Box.z") .- [0.0, 0.0, 0.35]) .<= 1.0e-12)
        end
        # D271: a search the halving ladder decides takes no breakpoint
        # trial, so its iterates are those it took before the breakpoints,
        # bit for bit (the values are pinned from the runtime before D271,
        # as the Rust runtime's test pins them).
        run, pp = triple(Dict{String, Any}("shift" => 1.0))
        @test reinterpret.(UInt64, _end(run, pp, "Box.z")) == TRIPLE_BITS
        @test _solve_record(run).iterations == TRIPLE_ITERATIONS
    end
    # D271's valley, a toy of a MOSAIC MESA cell rich in sulfate: two salts a
    # (letovicite) and b (ammonium bisulfate) in [0, 1] whose rates depend
    # almost only on one combination of them, g_i = α_i (0.5 - (0.3 a + b)) -
    # K_i - 1e-3 z_i with α = (4.62, 1) and K = (0.3, 0). The shifted Newton
    # step runs along the near-null direction, on which the merit is flat;
    # the root, a = 0 and b = 0.5 / 1.001, is on the face where a is absent.
    # The halving ladder alone creeps at the forced 2^-10 and does not
    # converge in 50 iterations; the breakpoint where a reaches 0 crosses the
    # valley at once. The iterates are pinned bit for bit, as the Rust
    # runtime's test pins them.
    @testset "line search breakpoints cross a flat valley" begin
        e(k) = Dict("op" => "index", "args" => ["z", k])
        at(v) = Dict("op" => "index", "args" => [v, "i"])
        u = Dict("op" => "+", "args" => [Dict("op" => "*", "args" => [0.3, e(1)]), e(2)])
        g = Dict(
            "op" => "-", "args" => [
                Dict(
                    "op" => "-", "args" => [
                        Dict("op" => "*", "args" => [at("alpha"), Dict("op" => "-", "args" => [0.5, u])]),
                        at("K"),
                    ]
                ),
                Dict("op" => "*", "args" => [0.001, at("z")]),
            ]
        )
        model = Dict(
            "esm" => "2.1.0", "metadata" => Dict("name" => "valley", "description" => "D271: two salts with nearly proportional rates, the root on a face"),
            "index_sets" => Dict("salt" => Dict("kind" => "interval", "size" => 2)),
            "models" => Dict(
                "Box" => Dict(
                    "variables" => Dict(
                        "z" => Dict("type" => "unknown", "shape" => ["salt"], "default" => 0.1, "lb" => 0.0, "ub" => 1.0),
                        "K" => Dict("type" => "parameter", "shape" => ["salt"], "default" => [0.3, 0.0]),
                        "alpha" => Dict("type" => "parameter", "shape" => ["salt"], "default" => [4.62, 1.0]),
                    ),
                    "equations" => [
                        # The equation is -g ~ 0, so its residual 0 - (-g) is the rate g.
                        Dict(
                            "lhs" => Dict(
                                "op" => "faq", "output_idx" => ["i"], "args" => [],
                                "ranges" => Dict("i" => Dict("from" => "salt")), "expr" => Dict("op" => "-", "args" => [g])
                            ), "rhs" => 0.0
                        ),
                    ]
                )
            ),
            "solver" => Dict("time_span" => Dict("start" => 0, "end" => 1))
        )
        dir = mktempdir()
        write(joinpath(dir, "model.esm"), JSON.json(model))
        rc = JSON.parsefile(joinpath(PFIX, "adjoint_box", "newton.run.json"))
        delete!(rc, "adjoint")
        rc["schedule"]["method"] = Dict(
            "newton" => Dict("shift" => 1.0), "linesearch" => "backtracking", "converged" => Dict("residual" => 1.0e-12), "maxiter" => 50
        )
        write(joinpath(dir, "valley.run.json"), JSON.json(rc))
        out = mktempdir()
        AR.write_plan(AR.plan(joinpath(dir, "valley.run.json")), out)
        run, pp = AR.build_plan_run(out)
        AR.forward!(run; history = true)
        @test run.retcode == "Success"
        rec = _solve_record(run)
        @test isempty(rec.recover)
        @test rec.iterations == VALLEY_ITERATIONS
        z = _end(run, pp, "Box.z")
        @test z[1] == 0.0
        @test abs(z[2] - 0.5 / 1.001) <= 1.0e-12
        @test reinterpret(UInt64, z[2]) == VALLEY_B_BITS
    end
    # D235: on a nonsingular problem the shift changes the iterates but not
    # the solution beyond the tolerance; with inexact it is refused.
    @testset "newton shift keeps the solution" begin
        run0, pp0 = _run_case("adjoint_box", "newton")
        function shifted(newton)
            dir = mktempdir()
            cp(joinpath(PFIX, "adjoint_box", "model.esm"), joinpath(dir, "model.esm"))
            rc = JSON.parsefile(joinpath(PFIX, "adjoint_box", "newton.run.json"))
            rc["schedule"]["method"]["newton"] = newton
            write(joinpath(dir, "shift.run.json"), JSON.json(rc))
            out = mktempdir()
            AR.write_plan(AR.plan(joinpath(dir, "shift.run.json")), out)
            return out
        end
        run1, pp1 = AR.build_plan_run(shifted(Dict{String, Any}("shift" => 1.0)))
        AR.forward!(run1; history = true)
        @test run1.retcode == "Success"
        @test all(abs.(_end(run1, pp1, "Box.z") .- _end(run0, pp0, "Box.z")) .<= 1.0e-12)
        @test_throws AR.UnsupportedError AR.build_plan_run(shifted(Dict{String, Any}("shift" => 1.0, "inexact" => true)))
    end
    # spec/methods.md §15.7: a scale_param action rescales a parameter, and
    # a bound that reads it (adjoint_box's observed upper bound zcap = cap
    # zmax) is evaluated again from the scaled value; the adjoint carries
    # the recorded factor on the bound's cotangent.
    @testset "scale_param re-evaluates a bound that reads the parameter" begin
        dir = mktempdir()
        cp(joinpath(PFIX, "adjoint_box", "model.esm"), joinpath(dir, "model.esm"))
        rc = JSON.parsefile(joinpath(PFIX, "adjoint_box", "newton.run.json"))
        rc["schedule"]["method"] = Dict(
            "ptc" => Dict("dt0" => 1.0e-6), "converged" => Dict("residual" => 1.0e-12), "maxiter" => 1,
            "recover" => [Dict("scale_param" => "Box.cap", "by" => 1.5, "max" => 1), Dict("method" => Dict("newton" => Dict(), "maxiter" => 50))]
        )
        write(joinpath(dir, "scaled.run.json"), JSON.json(rc))
        out = mktempdir()
        AR.write_plan(AR.plan(joinpath(dir, "scaled.run.json")), out)
        pp = AR.plan_problem(out)
        cfg = Dict{String, Any}(
            "esm_integrator" => pp.plan["esm_integrator"], "schedule" => pp.plan["schedule"], "step" => pp.plan["step"],
            "adjoint" => rc["adjoint"]
        )
        run = AR.forward!(AR.build_run(cfg; tspan = pp.prob.tspan, prob = pp.prob))
        @test run.retcode == "Success"
        rec = _solve_record(run)
        @test rec.recover == ["scale_param", "method"]
        # z₁ at 1.5 cap zmax₁ = 0.375, not at the unscaled 0.25.
        @test _end(run, pp, "Box.z") == [0.375, 0.0]
        _, _, g = AR.gradient(run)
        @test g[findfirst(==("Box.cap"), pp.prob.pnames)] ≈ 0.375 atol = 1.0e-14
        err, D = _fd_error(run)
        @test err <= 1.0e-6
    end
    @testset "DAE initialization stops each independent block (D256)" begin
        mktempdir() do dir
            fixture = joinpath(PFIX, "block_steps")
            model = JSON.parsefile(joinpath(fixture, "model.esm"))
            pair = model["models"]["Pair"]
            pair["variables"]["a"]["default"] = [1.0e-8, 1.0]
            pair["variables"]["z0"]["default"] = [0.0, 0.0]
            delete!(pair["variables"], "c")
            idx(v) = Dict("op" => "index", "args" => [v, "i"])
            # G = a[i] * (1 - z[i]); only the second cell needs a Newton step.
            only(pair["equations"])["lhs"]["expr"] =
                Dict("op" => "*", "args" => [idx("a"), Dict("op" => "-", "args" => [1, idx("z")])])
            write(joinpath(dir, "model.esm"), JSON.json(model))
            rc = JSON.parsefile(joinpath(fixture, "newton_block.run.json"))
            rc["schedule"] = Dict(
                "coupled" => ["pair"], "alg" => "Rodas4",
                "initialize" => Dict(
                    "newton" => Dict(), "linsolve" => "block_lu", "step_scope" => "block",
                    "converged" => Dict("residual" => 1.0e-6),
                ),
            )
            rcpath = joinpath(dir, "run.json")
            write(rcpath, JSON.json(rc))
            out = mkpath(joinpath(dir, "plan"))
            AR.write_plan(AR.plan(rcpath), out)
            run, _ = AR.build_plan_run(out)
            node = run.root
            ctx = AR.ExecCtx(1, 1.0, Dict{String, Int}(), AR.ForwardMode(run.tape, run.controllers))
            u = AR.dae_initialize(run, ctx, node, run.u0, 0.0)
            @test u[node.dae.info.dofs] == [0.0, 1.0]
        end
    end
    # The adjoint of an index-1 DAE (spec/adjoint.md §5.10, D127) with respect
    # to the initial state: ESDIRK steps with σM − J and the consistent
    # initialization as a §4.6 solve; finite differences of the frozen-tape
    # map, the initialization's per-invocation identity, the exact replay.
    @testset "dae adjoint $case" for (case, rtol) in (("kvaerno4_adjoint", 1.0e-5), ("trbdf2_adjoint", 1.0e-5))
        run, pp = _adjoint_run("toy_robertson_dae", case)
        @test run.retcode == "Success"
        err, D = _fd_error(run)
        @test err <= rtol
        @test D != 0
        _, ū0, _ = AR.gradient(run)
        # y₃ is algebraic: its initial value only starts the initialization.
        @test ū0[only(AR.layout_dofs(pp, ["Rober.y3"]))] == 0.0
        d = run.root.dae
        u = run.checkpoints[1].u
        o = AR.run_solve(d.ops, d.info, u, run.p, 0.0, d.init, u[d.info.dofs], u[d.info.dofs], pp.prob.pnames)
        nz = length(o.z)
        mis, _ = _node_dot(d.ops, d.info, u, o.z, run.p, 0.0, falses(nz), falses(nz), Int[])
        @test mis <= 1.0e-12
        ur, _, _ = AR.replay(run)
        @test ur == run.u
    end
    # D136: a solve node's gmres linsolve with ILU(0), or no preconditioner
    # and a short restart, against the direct solve of the same run config.
    @testset "gmres $fixture/$case" for (fixture, case) in (
            ("toy_cubic_roots", "newton"), ("toy_cubic_roots", "ptc"), ("toy_box_lcp", "newton"),
            ("toy_box_lcp", "newton_inexact"), ("toy_phase_joint", "ptc"), ("toy_picard_roots", "picard"),
            ("picard_pairing", "picard"),
        )
        function solve_with_gmres(ls, precond, restart)
            rc = JSON.parsefile(joinpath(PFIX, fixture, "$case.run.json"))
            rc["model"] = joinpath(PFIX, fixture, rc["model"])
            rc["schedule"]["method"]["linsolve"] = ls
            f = joinpath(mktempdir(), "rc.json")
            write(f, JSON.json(rc))
            out = mktempdir()
            AR.write_plan(AR.plan(f), out)
            run, _ = AR.build_plan_run(out; cache = ALGEBRAIC_DOCUMENT_CACHE)
            node = only(n for n in AR.allnodes(run.root) if n isa AR.SolveNode)
            gmres = node.method.gmres
            @test gmres !== nothing && (gmres.precond, gmres.restart) == (precond, restart)
            AR.forward!(run)
            @test run.retcode == "Success"
            return run.outputs[end][2]
        end
        direct, _ = AR.build_plan_run(_algebraic_golden(fixture, case); cache = ALGEBRAIC_DOCUMENT_CACHE)
        AR.forward!(direct)
        @test direct.retcode == "Success"
        for (options, precond, restart) in ((Dict(), :ilu0, 0), (Dict("precond" => "none", "restart" => 2), :none, 2))
            result = solve_with_gmres(Dict("gmres" => options), precond, restart)
            @test isapprox(result, direct.outputs[end][2]; rtol = 1.0e-10, atol = 1.0e-10)
        end
    end
end
