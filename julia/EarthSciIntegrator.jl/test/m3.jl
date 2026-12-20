# The M3 cases (spec/toy-problems.md §5, spec/partitioning.md §9,
# tests/conformance/m3/cases.json).
#
# Each case is planned once per `invariance` variant (an override of the
# leaf partitions, `shards` and `lanes`) and run on the variant's thread
# count; the runs must be the same bit for bit: the output states, every
# scoped leaf record's per-cell or per-shard counts and steps, and the return
# codes. `scope_agreement` compares a case with the one that differs only in
# `dt_scope`. The base run's result file and tape go to RESULTS_DIR for the
# `cross_language` comparison, which CI runs on both implementations' files.
# Plans are written to RESULTS_DIR/m3-plans/. Threads run in parallel up to
# Julia's own thread count (`julia -t 4`); with fewer, the executor tasks
# interleave, which must not change a value either.

using EarthSciIntegrator: build_plan_run, layout_dofs, result_json, write_tape, LeafRecord, LeafOperator,
    PlannedOperator, BlockJacobian, lane_ops, lane_rhs!, lane_jac!, lane_ft!, rhs!, jac!, ft!, CellRatios, estimate_norm,
    begin_attempt!, add_cell_ratios!
const sha256 = EarthSciIntegrator.sha256

@isdefined(RESULTS_DIR) || include("conformance.jl")
const M3_CASES_FILE = joinpath(REPO, "tests", "conformance", "m3", "cases.json")
const M3_PLANS = joinpath(RESULTS_DIR, "m3-plans")
const M3_CACHE = Dict{Any, Any}()
const M3_BASES = Dict{String, Tuple{EarthSciIntegrator.Run, EarthSciIntegrator.PlanProblem}}()

"""The case's run config with every leaf that has a `partition` given the variant's `shards` and `lanes`, and its model as an absolute path."""
function m3_run_config(case, variant)
    rc = deepcopy(case["run_config"])
    rc["model"] = abspath(joinpath(REPO, "tests", "conformance", "m3", rc["model"]))
    function walk(x)
        if x isa AbstractDict
            if haskey(x, "leaf") && haskey(x, "partition")
                for k in ("shards", "lanes")
                    haskey(variant, k) && (x["partition"][k] = variant[k])
                end
            end
            foreach(walk, values(x))
        elseif x isa AbstractVector
            foreach(walk, x)
        end
        return
    end
    walk(rc)
    return rc
end

"""Write the case's plan for `variant` and return the plan directory and model path."""
function m3_plan(case, variant)
    id = case["id"]
    rc = m3_run_config(case, variant)
    text = JSON.json(rc)
    model_hash = bytes2hex(open(sha256, rc["model"]))
    tag = bytes2hex(sha256(text * model_hash))[1:12]
    mkpath(M3_PLANS)
    cfg = joinpath(M3_PLANS, "$id.$tag.run.json")
    write(cfg, text)
    plandir = joinpath(M3_PLANS, "$id.$tag")
    isfile(joinpath(plandir, "plan.json")) || write_plan(plan(cfg; tspan = case["tspan"]), plandir)
    return plandir, rc["model"]
end

"""Plan the case's run config for `variant` and build it on the variant's threads."""
function m3_build(case, variant; whole_state = false)
    plandir, model = m3_plan(case, variant)
    run, pp = build_plan_run(
        plandir; saveat = case["saveat"], tspan = case["tspan"], model, cache = M3_CACHE,
        cache_root = joinpath(M3_PLANS, "data-cache"), threads = get(variant, "threads", 1), whole_state
    )
    return run, pp
end

"""Plan the case's run config for `variant`, build it on the variant's threads and run it."""
function m3_run(case, variant; whole_state = false)
    run, pp = m3_build(case, variant; whole_state)
    forward!(run; history = true)
    return run, pp
end

"""The default forward run used by the conformance, tape, and checkpoint checks."""
m3_base(case) = get!(() -> m3_run(case, Dict{String, Any}()), M3_BASES, case["id"])

"""Every leaf record of the run's tape, as what the invariance check compares: steps, counts, per-cell counts, per-shard records, return code."""
unit_records(run) = [unit_record(r) for r in run.tape.records if r isa LeafRecord]
unit_record(r::LeafRecord) = (
    r.path, reinterpret(UInt64, Float64[x for s in r.steps for x in s]), r.accepted, r.rejected, r.retcode, r.cells,
    r.shards === nothing ? nothing :
        [(s.cells, reinterpret(UInt64, Float64[x for st in s.steps for x in st]), s.accepted, s.rejected) for s in r.shards],
    r.failed_unit,
)

"""Whether two runs are the same bit for bit (spec/partitioning.md §9.1); a reason when not."""
function bitwise_diff(a, b)
    a.retcode == b.retcode || return "return codes $(a.retcode) and $(b.retcode)"
    first.(a.outputs) == first.(b.outputs) || return "output times differ"
    for ((t, x), (_, y)) in zip(a.outputs, b.outputs)
        i = findfirst(j -> reinterpret(UInt64, x[j]) != reinterpret(UInt64, y[j]), eachindex(x))
        i === nothing || return "state at t = $t, DOF $i: $(x[i]) against $(y[i])"
    end
    ra, rb = unit_records(a), unit_records(b)
    length(ra) == length(rb) || return "$(length(ra)) leaf records against $(length(rb))"
    for (x, y) in zip(ra, rb)
        x == y || return "leaf record $(x[1]) differs"
    end
    return nothing
end

"""`scope_agreement`: the output states agree to `rtol` relative to each component's largest magnitude over the run in either result."""
function scope_agreement(a, b, dofs, rtol)
    length(a.outputs) == length(b.outputs) || return false, "$(length(a.outputs)) outputs against $(length(b.outputs))"
    worst = 0.0
    for j in dofs
        scale = max(maximum(abs(x[j]) for (_, x) in a.outputs), maximum(abs(x[j]) for (_, x) in b.outputs), floatmin())
        for ((_, x), (_, y)) in zip(a.outputs, b.outputs)
            worst = max(worst, abs(x[j] - y[j]) / scale)
        end
    end
    return worst <= rtol, "worst relative difference $worst, rtol $rtol"
end

@testset "M3 cases" begin
    cases = JSON.parsefile(M3_CASES_FILE)["cases"]
    pat = get(ENV, "EARTHSCIINTEGRATOR_CASES", "")
    only_case(cs, id) = cs[findfirst(c -> c["id"] == id, cs)]
    mkpath(RESULTS_DIR)
    for case in cases
        id = case["id"]
        isempty(pat) || occursin(Regex(pat), id) || continue
        @testset "$id" begin
            run, pp = m3_base(case)
            @test run.retcode == "Success"
            dofs = layout_dofs(pp, case["layout"])
            write(joinpath(RESULTS_DIR, "$id.json"), result_json(id, run; dofs))
            open(io -> write_tape(io, run.tape), joinpath(RESULTS_DIR, "$id.tape.jsonl"), "w")
            for chk in case["checks"]
                name = chk["check"]
                if name == "invariance"
                    @testset "invariance" begin
                        EarthSciIntegrator.EXECUTOR_THREADS[] = 0
                        EarthSciIntegrator.MIXED_TIME_LANES[] = 0
                        runs = [m3_run(case, v)[1] for v in chk["variants"]]
                        # §3.2, U19: the cell variants exercise mixed-time batches.
                        if id == "m3.reseact_mini.cell"
                            @testset "a lane pool serves cells at different times in one call" begin
                                @test all(r -> r.retcode == "Success", runs)
                                @test EarthSciIntegrator.MIXED_TIME_LANES[] > 1
                            end
                        end
                        # With several Julia threads, the variants with
                        # several executor threads run on several (CI runs
                        # the tests on four).
                        if Threads.nthreads() > 1 && any(v -> get(v, "threads", 1) > 1, chk["variants"]) && !occursin("global", id)
                            @test EarthSciIntegrator.EXECUTOR_THREADS[] > 1
                        end
                        @info "$id: executor tasks on at most $(EarthSciIntegrator.EXECUTOR_THREADS[]) threads"
                        @info "$id: invariance over $(length(runs)) variants"
                        for (k, r) in enumerate(runs)
                            k == 1 && continue
                            why = bitwise_diff(runs[1], r)
                            ok = why === nothing
                            @test ok
                            record!(id, "invariance", ok, ok ? "variant $(chk["variants"][k]) equals $(chk["variants"][1]) bit for bit" : "variant $(chk["variants"][k]): $why")
                        end
                    end
                elseif name == "scope_agreement"
                    @testset "scope_agreement" begin
                        other = only_case(cases, chk["against"])
                        orun, opp = m3_base(other)
                        ok, detail = scope_agreement(run, orun, dofs, chk["rtol"])
                        @test ok
                        record!(id, "scope_agreement", ok, "with $(chk["against"]): $detail")
                        @info "$id: scope_agreement with $(chk["against"]): $detail"
                    end
                else
                    @test name == "cross_language"   # compared in CI
                end
            end
        end
    end

    # spec/partitioning.md §3.1 rule 4, §9.3: a cell run through the lane
    # programs equals the same run evaluating every operator over the whole
    # leaf state; the Rosenbrock case calls rhs, jac and ft, the shard case
    # runs several cells per lane call. Three macro steps around midnight
    # cross a forcing-file boundary and reach the first re-shard.
    @testset "lane programs equal the whole-domain program in a run" begin
        for (id, v) in (("m3.reseact_mini.cell", Dict{String, Any}()), ("m3.reseact_mini.shard", Dict{String, Any}("lanes" => 3)))
            isempty(pat) || occursin(Regex(pat), id) || continue
            case = deepcopy(only_case(cases, id))
            case["id"] *= ".midnight"
            case["tspan"] = [86100.0, 87000.0]
            case["saveat"] = [86400.0, 86700.0, 87000.0]
            case["run_config"]["output"]["saveat"] = 300
            lanes, pp = m3_run(case, v)
            whole, _ = m3_run(case, v; whole_state = true)
            @test lanes.retcode == "Success"
            @test 86400.0 in pp.forcing.epochs
            if id == "m3.reseact_mini.shard"
                scope = lanes.leaves["chem"].scope
                @test scope.reshard_every !== nothing && scope.macro_step >= scope.reshard_every
            end
            why = bitwise_diff(lanes, whole)
            @test why === nothing
            why === nothing || @info "$id: lanes against the whole state: $why"
        end
    end

    # §9.3: for every cell, the lane-program values of rhs, jac and ft at
    # capacities 1, 3 and 8, with the cell in every lane position and with
    # padding, equal the whole-domain values bit for bit.
    @testset "lane programs are lane-exact" begin
        case = only_case(cases, "m3.reseact_mini.cell")
        if isempty(pat) || occursin(Regex(pat), case["id"])
            _, pp = m3_base(case)
            op = pp.prob.operators["chemistry"]
            L = pp.layout
            species = ["Mini.NO", "Mini.NO2", "Mini.O3"]
            nc = 120
            rng = Random.MersenneTwister(3)
            u = Float64[(startswith(L.names[j], "Mini.O3") ? 40.0 : 10.0) * (0.5 + rand(rng)) for j in eachindex(L.names)]
            p, t = pp.prob.p, 80400.0
            F = op.forcing
            EarthSciIntegrator.epoch_buffers(F, EarthSciIntegrator.epoch_of(F, t))
            whole_f = rhs!(op, zeros(length(u)), u, p, t)
            whole_ft = ft!(op, zeros(length(u)), u, p, t)
            whole_J = BlockJacobian{Float64}(nc, 3)
            jac!(op, whole_J, u, p, t)
            bad = 0
            for cap in (1, 3, 8)
                lo = lane_ops(op, species, cap, pp.prob.pnames, pp.prob.tspan)
                for c in 1:nc, pos in 1:cap, nb in (cap, max(pos, cap - 1))
                    pos <= nb || continue
                    # nb cells, the cell at position pos, the others drawn at
                    # random; nb < cap pads the call.
                    cells = [k == pos ? c : rand(rng, 1:nc) for k in 1:nb]
                    x = Float64[u[L.offset[s] + cc] for s in species for cc in cells]
                    f = lane_rhs!(lo, zeros(3 * nb), cells, x, u, p, t)
                    g = lane_ft!(lo, zeros(3 * nb), cells, x, u, p, t)
                    J = lane_jac!(lo, BlockJacobian{Float64}(nb, 3), cells, x, u, p, t)
                    for i in 1:3
                        d = L.offset[species[i]] + c
                        bad += reinterpret(UInt64, f[(i - 1) * nb + pos]) != reinterpret(UInt64, whole_f[d])
                        bad += reinterpret(UInt64, g[(i - 1) * nb + pos]) != reinterpret(UInt64, whole_ft[d])
                        for j in 1:3
                            a = EarthSciIntegrator._entry(J, (i - 1) * nb + pos, (j - 1) * nb + pos)
                            w = EarthSciIntegrator._entry(whole_J, (i - 1) * nc + c, (j - 1) * nc + c)
                            bad += reinterpret(UInt64, a) != reinterpret(UInt64, w)
                        end
                    end
                end
                # Returning the workspace preserves the slices but releases
                # its reference to the full forcing set.
                w = only(lo.rhs.pool)
                @test w.inputs.fs[] === nothing
                @test w.input_epoch == EarthSciIntegrator.EarthSciAST.forcing_epoch(EarthSciIntegrator.lane_forcing(lo.rhs, F, t))
            end
            @test bad == 0
        end
    end
end

# spec/partitioning.md §2.3, §2.4: an IMEX Euler leaf of pointwise operators
# runs per cell and per shard, each unit's implicit part solved alone (as the
# Rust runtime's units do). Its NO2 terms are the explicit part, the rest the
# implicit part. With `dt_scope` omitted the planner resolves the leaf to
# `cell` (spec/plan.md §7.4). Every scope agrees with `global` to the Newton
# iteration's tolerance, and each is the same bit for bit on any threads and
# lanes.
@testset "M3: IMEX Euler leaves per cell and per shard" begin
    pat = get(ENV, "EARTHSCIINTEGRATOR_CASES", "")
    if isempty(pat) || occursin(Regex(pat), "m3.imex")
        model = JSON.parsefile(joinpath(REPO, "tests", "conformance", "toys", "photostationary_cells.esm"))
        model["index_sets"]["cell"]["size"] = 8  # At least one multi-cell shard with seven shards.
        mkpath(M3_PLANS)
        model_path = joinpath(M3_PLANS, "photostationary-eight.esm")
        write(model_path, JSON.json(model))
        function imex_case(scope)
            control = Dict{String, Any}("reltol" => 1.0e-8, "abstol" => 1.0e-12)
            scope === nothing || (control["dt_scope"] = scope)
            leaf = Dict{String, Any}(
                "leaf" => ["photo_no2", "photo_rest"], "alg" => "IMEXEuler", "dt" => 60,
                "imex" => Dict("explicit" => ["photo_no2"], "implicit" => ["photo_rest"]),
                "control" => control, "partition" => Dict{String, Any}("shards" => 3),
            )
            rc = Dict{String, Any}(
                "esm_integrator" => "0.1.0", "model" => model_path,
                "operators" => Dict(
                    "photo_no2" => Dict("select" => Dict("variables" => ["Photo.NO2"])),
                    "photo_rest" => Dict("select" => Dict("variables" => ["Photo.NO", "Photo.O3"])),
                ),
                "schedule" => leaf, "step" => Dict("dt" => 600, "hit" => ["output"]), "output" => Dict("saveat" => 600),
            )
            return Dict{String, Any}(
                "id" => "m3.imex.$(something(scope, "auto"))", "run_config" => rc, "tspan" => [0.0, 3600.0],
                "saveat" => [600.0 * k for k in 1:6],
            )
        end
        # The omitted scope has the same resolved plan as an explicit cell
        # scope. The input run-config path and hash describe different files.
        function check_imex_default_scope(case, variant, explicit_plan)
            auto_dir, _ = m3_plan(case, variant)
            auto_plan = JSON.parsefile(joinpath(auto_dir, "plan.json"))
            cell_plan = copy(explicit_plan)
            cell_plan["inputs"] = copy(cell_plan["inputs"])
            delete!(cell_plan["inputs"], "run_config")
            delete!(auto_plan["inputs"], "run_config")
            @test auto_plan == cell_plan
            return
        end
        layout = ["Photo.NO2", "Photo.NO", "Photo.O3"]
        global_run, gpp = m3_run(imex_case("global"), Dict{String, Any}())
        @test global_run.retcode == "Success"
        dofs = layout_dofs(gpp, layout)
        auto = imex_case(nothing)
        for scope in ("cell", "shard")
            case = imex_case(scope)
            base, pp = m3_run(case, Dict{String, Any}())
            scope == "cell" && check_imex_default_scope(auto, Dict{String, Any}(), pp.plan)
            @test base.retcode == "Success"
            recs = [r for r in base.tape.records if r isa LeafRecord]
            @test !isempty(recs)
            # The leaf ran per cell (per shard): its records carry per-unit counts.
            @test all(r -> (scope == "shard" ? r.shards !== nothing : r.cells !== nothing), recs)
            ok, detail = scope_agreement(base, global_run, dofs, 1.0e-6)
            @test ok
            ok || @info "$(case["id"]) against global: $detail"
            # Under `shard` the shards are the units, so only lanes and
            # threads vary (§9.1).
            variants = scope == "shard" ? (Dict("lanes" => 4, "threads" => 2), Dict("lanes" => 5, "threads" => 4)) :
                (Dict("lanes" => 4, "threads" => 2), Dict("shards" => 7, "lanes" => 5, "threads" => 4))
            for v in variants
                variant_run, variant_pp = m3_run(case, v)
                scope == "cell" && check_imex_default_scope(auto, v, variant_pp.plan)
                why = bitwise_diff(base, variant_run)
                @test why === nothing
                why === nothing || @info "$(case["id"]) $v: $why"
            end
        end
    end
end

# spec/partitioning.md §3.1 rule 4, §9.1: a lane's value is its own cell's,
# whichever cells share its lane-program call. The photolysis rate here is an
# observed over the second lane set only (`J[y]`, as reseact's latitude
# coordinates), read where the first lane set carries the lane index; a lane
# program that read it at lane 1's cell gave every lane of a call lane 1's
# rate, so the result depended on how cells were grouped into calls (lane
# capacity, threads). Every variant equals the whole-state oracle bit for bit.
@testset "M3: lanes read an observed over the second lane set at their own cells" begin
    pat = get(ENV, "EARTHSCIINTEGRATOR_CASES", "")
    if isempty(pat) || occursin(Regex(pat), "m3.second_set")
        ix(a, s...) = Dict("op" => "index", "args" => Any[a, s...])
        op(o, a...) = Dict("op" => o, "args" => Any[a...])
        xy = Dict("i" => Dict("from" => "x"), "j" => Dict("from" => "y"))
        # J[j] * (1 + sin(ωt + φ i)) NO2 - k NO O3, as photostationary_cells.
        photo = op("*", ix("Photo.J", "j"), op("+", 1, op("sin", op("+", op("*", "Photo.omega", "t"), op("*", 0.7, "i")))), ix("NO2", "i", "j"))
        loss = op("*", "k", ix("NO", "i", "j"), ix("O3", "i", "j"))
        rate(sign) = Dict(
            "op" => "faq", "args" => Any[], "output_idx" => Any["i", "j"], "ranges" => xy,
            "expr" => sign > 0 ? op("-", photo, loss) : op("-", loss, photo)
        )
        st(d) = Dict("type" => "unknown", "shape" => ["x", "y"], "default" => d)
        model = Dict(
            "esm" => "1.3.0", "metadata" => Dict("name" => "second_set"),
            # Five cells per row make an eight-lane pack cross rows. Ten
            # cells also leave a partial pack at lane widths three and eight.
            "index_sets" => Dict("x" => Dict("kind" => "interval", "size" => 5), "y" => Dict("kind" => "interval", "size" => 2)),
            "models" => Dict(
                "Photo" => Dict(
                    "variables" => Dict(
                        "NO2" => st(10), "NO" => st(5), "O3" => st(40), "J" => Dict("type" => "unknown", "shape" => ["y"]),
                        "j0" => Dict("type" => "parameter", "default" => 0.01), "k" => Dict("type" => "parameter", "default" => 0.00044),
                        "omega" => Dict("type" => "parameter", "default" => 0.0017453292519943296),
                    ),
                    "equations" => Any[
                        Dict(
                            "lhs" => "J", "rhs" => Dict(
                                "op" => "faq", "args" => Any[], "output_idx" => Any["j"],
                                "ranges" => Dict("j" => Dict("from" => "y")), "expr" => op("*", "j0", op("^", 2.0, "j"))
                            )
                        ),
                        Dict("lhs" => Dict("op" => "D", "args" => Any["NO2"], "wrt" => "t"), "rhs" => rate(-1)),
                        Dict("lhs" => Dict("op" => "D", "args" => Any["NO"], "wrt" => "t"), "rhs" => rate(1)),
                        Dict("lhs" => Dict("op" => "D", "args" => Any["O3"], "wrt" => "t"), "rhs" => rate(1)),
                    ],
                )
            ),
        )
        mkpath(M3_PLANS)
        mpath = joinpath(M3_PLANS, "second_set.esm")
        write(mpath, JSON.json(model))
        rc = Dict{String, Any}(
            "esm_integrator" => "0.1.0", "model" => mpath,
            "operators" => Dict("photochemistry" => Dict("select" => Dict("components" => "Photo"))),
            "schedule" => Dict(
                "leaf" => "photochemistry", "alg" => "Rosenbrock23",
                "control" => Dict("reltol" => 1.0e-6, "abstol" => 1.0e-9, "dt_scope" => "cell"),
                "partition" => Dict{String, Any}("shards" => 3),
            ),
            "step" => Dict("dt" => 600, "hit" => ["output"]), "output" => Dict("saveat" => 600),
        )
        case = Dict{String, Any}("id" => "m3.second_set", "run_config" => rc, "tspan" => [0.0, 3600.0], "saveat" => [600.0 * k for k in 1:6])
        whole, _ = m3_run(case, Dict{String, Any}("lanes" => 8); whole_state = true)
        @test whole.retcode == "Success"
        for v in (Dict("lanes" => 1), Dict("lanes" => 3), Dict("lanes" => 8), Dict("lanes" => 8, "threads" => 4), Dict("lanes" => 3, "shards" => 7, "threads" => 2))
            run, _ = m3_run(case, Dict{String, Any}(v))
            why = bitwise_diff(whole, run)
            @test why === nothing
            why === nothing || @info "m3.second_set $v against the whole-state oracle: $why"
        end
    end
end

# spec/partitioning.md §6.2: which attempts add to a shard unit's R_c. Only
# the ratios of the norm the controller decides on (`estimate_norm`), never
# another norm's (`error_norm`, a Newton increment's); an attempt with no
# estimate, or a non-finite one, adds nothing; attempts add in order.
@testset "M3: the re-sharding signal's attempts" begin
    m = 2
    tol = Tolerances(0.0, ones(2m), collect(1:(2m)), CellRatios(m))
    u = zeros(2m)
    e = [1.0, 2.0, 3.0, 4.0]        # species-major: cell 1 has DOFs 1 and 3
    # An attempt whose only norm is not the estimate adds nothing.
    begin_attempt!(tol)
    error_norm(e, u, u, tol)
    add_cell_ratios!(tol, 0.5)
    @test tol.cells.acc == [0.0, 0.0]
    # The estimate's ratios, in species order per cell.
    begin_attempt!(tol)
    E = estimate_norm(e, u, u, tol)
    error_norm(100 .* e, u, u, tol)  # a later norm of another kind changes nothing
    add_cell_ratios!(tol, E)
    @test tol.cells.acc == [1.0 + 9.0, 4.0 + 16.0]
    # A non-finite estimate adds nothing, and neither does the next attempt
    # when it computes no estimate (the stale ratios stay unused).
    begin_attempt!(tol)
    E = estimate_norm([Inf, 0.0, 0.0, 0.0], u, u, tol)
    add_cell_ratios!(tol, E)
    begin_attempt!(tol)
    add_cell_ratios!(tol, 2.0)
    @test tol.cells.acc == [10.0, 20.0]

    # The shard case: the tape writes a shard's cells on the first record and
    # after the composition changed only (§11), and every checkpoint holds the
    # signal summed so far.
    cases = JSON.parsefile(M3_CASES_FILE)["cases"]
    case = cases[findfirst(c -> c["id"] == "m3.reseact_mini.shard", cases)]
    pat = get(ENV, "EARTHSCIINTEGRATOR_CASES", "")
    if isempty(pat) || occursin(Regex(pat), case["id"])
        run, _ = m3_base(case)
        recs = [r for r in run.tape.records if r isa LeafRecord && r.shards !== nothing]
        @test !isempty(recs)
        @test all(sh -> sh.cells !== nothing, recs[1].shards)
        # Each shard's cells as last listed; a record lists them exactly when
        # they changed. Shards are in order of their smallest cell (§2.4).
        prev = [sh.cells for sh in recs[1].shards]
        listed = 0
        sorted = issorted(first.(prev))
        for r in recs[2:end]
            for (i, sh) in enumerate(r.shards)
                sh.cells === nothing && continue
                @test sh.cells != prev[i]
                prev[i] = sh.cells
                listed += 1
            end
            sorted &= issorted(first.(prev))
        end
        @test sorted
        @info "m3.reseact_mini.shard: $(length(recs)) records, $listed later shard entries list their cells"
        @test listed < (length(recs) - 1) * length(recs[1].shards)
        saved = [cp.units["chem"] for cp in run.checkpoints]
        @test all(sv -> length(sv.signal) == 120 && all(isfinite, sv.signal), saved)
        @test any(sv -> any(>(0), sv.signal), saved)
        s = EarthSciIntegrator.ScopeState(:shard, 120, 3, 4, 2, 8)
        EarthSciIntegrator.restore!(s, saved[3])
        @test s.signal == saved[3].signal && s.shards == saved[3].shards && s.macro_step == saved[3].macro_step
    end
end

"""Every unit's controller state of the scoped leaf `id`, bit for bit."""
unit_controllers(run, id) = [
    (reinterpret(UInt64, Float64[c.h, c.Eold, c.q11, c.q, c.pid_eps..., c.dt_factor]), c.accepted_any)
        for c in run.leaves[id].scope.units
]

"""Run `run` forward; the exception it throws, or `nothing`."""
function forward_catching(run)
    try
        forward!(run; history = true)
        return nothing
    catch e
        return e
    end
end

# spec/partitioning.md §2.3, §2.4: a failing unit changes nothing of the
# others, and what a failing invocation leaves (its tape record, the run's
# totals, the units' controllers, what it throws) depends on no thread count,
# lane capacity or shard count. Every unit is integrated; the record merges
# every unit's counts in unit order, its code the first non-success in unit
# order; an exception a unit throws is rethrown after the merge, the first in
# unit order. Six cells, each with dA/dt = -k (7 - i) A and
# dB/dt = c acosh(1 + A - a + 10 (i - 4)²): with ForwardEuler at k Δt = 0.18,
# cell 0 steps A below zero (DomainViolation); with a = 0.4, cell 3 takes
# `acosh` below 1 once its A falls below 0.4, which throws. (`acosh` below 1
# is binding-defined and throws in Julia; `sqrt` of a negative number is NaN
# under EarthSciAST 0.22, esm-spec §4.2.)
# (The planner's samples of A are at least 0.5.)
@testset "M3: a failing unit fails alone, the same on any threads" begin
    pat = get(ENV, "EARTHSCIINTEGRATOR_CASES", "")
    if isempty(pat) || occursin(Regex(pat), "m3.failing")
        ix(a, s...) = Dict("op" => "index", "args" => Any[a, s...])
        op(o, a...) = Dict("op" => o, "args" => Any[a...])
        faq(e) = Dict("op" => "faq", "args" => Any[], "output_idx" => Any["i"], "ranges" => Dict("i" => Dict("from" => "x")), "expr" => e)
        st(d) = Dict("type" => "unknown", "shape" => ["x"], "default" => d)
        par(v) = Dict("type" => "parameter", "default" => v)
        D(x) = Dict("op" => "D", "args" => Any[x], "wrt" => "t")
        function failing_case(name, k, a, sched)
            model = Dict(
                "esm" => "1.3.0", "metadata" => Dict("name" => name),
                "index_sets" => Dict("x" => Dict("kind" => "interval", "size" => 6)),
                "models" => Dict(
                    "F" => Dict(
                        "variables" => Dict("A" => st(1.0), "B" => st(1.0), "k" => par(k), "a" => par(a), "c" => par(1.0e-3)),
                        "equations" => Any[
                            Dict("lhs" => D("A"), "rhs" => faq(op("-", 0, op("*", op("*", "k", op("-", 7, "i")), ix("A", "i"))))),
                            Dict("lhs" => D("B"), "rhs" => faq(op("*", "c", op("acosh", op("+", 1, op("+", op("-", ix("A", "i"), "a"), op("*", 10, op("^", op("-", "i", 4), 2)))))))),
                        ],
                    )
                ),
            )
            mkpath(M3_PLANS)
            mpath = joinpath(M3_PLANS, "$name.esm")
            write(mpath, JSON.json(model))
            rc = Dict{String, Any}(
                "esm_integrator" => "0.1.0", "model" => mpath,
                "operators" => Dict("cells" => Dict("select" => Dict("components" => "F"))),
                "schedule" => merge(Dict{String, Any}("id" => "f", "leaf" => "cells", "partition" => Dict{String, Any}("shards" => 2)), sched),
                "step" => Dict("dt" => 600, "hit" => ["output"]), "output" => Dict("saveat" => 600),
            )
            return Dict{String, Any}("id" => "m3.failing.$name", "run_config" => rc, "tspan" => [0.0, 3600.0], "saveat" => [600.0 * j for j in 1:6])
        end
        euler(scope) = Dict{String, Any}(
            "alg" => "ForwardEuler", "dt" => 60, "control" => Dict("dt_scope" => scope),
            "domain" => Dict("nonnegative" => "all", "on_violation" => "reject"),
        )
        variants(scope) = scope == "cell" ?
            [Dict{String, Any}("lanes" => l, "threads" => t, "shards" => sh) for (l, t, sh) in ((1, 1, 1), (8, 1, 2), (3, 2, 3), (8, 3, 5), (2, 4, 6))] :
            [Dict{String, Any}("lanes" => l, "threads" => t) for (l, t) in ((1, 1), (8, 2), (3, 3), (2, 4))]
        @testset "Editing a model at the same path invalidates its plan" begin
            variant = first(variants("cell"))
            case = failing_case("cache_invalidation", 0.003, -100.0, euler("cell"))
            before, _ = m3_plan(case, variant)
            failing_case("cache_invalidation", 0.003, 0.4, euler("cell"))
            after, _ = m3_plan(case, variant)
            @test after != before
        end
        # What a run leaves: the exception it threw, its return code and
        # totals, its tape's leaf records, its outputs and the units' controllers.
        function outcome(case, v)
            run, _ = m3_build(case, v)
            e = forward_catching(run)
            ctrl = unit_controllers(run, "f")
            return (
                e === nothing ? nothing : typeof(e), run.retcode, run.accepted, run.rejected, run.nf, unit_records(run),
                [(t, reinterpret(UInt64, x)) for (t, x) in run.outputs], ctrl,
            )
        end
        # A non-success code in cell 0: every other cell still runs and counts.
        for scope in ("cell", "shard")
            case = failing_case("violation", 0.003, -100.0, euler(scope))
            outs = [outcome(case, v) for v in variants(scope)]
            o = outs[1]
            @test o[1] === nothing
            @test o[2] == "DomainViolation"
            last = o[6][end]
            @test last[5] == "DomainViolation"
            @test last[8] == (scope == "cell" ? "cell 0" : "shard 0")
            # Each of the six cells takes ten steps of 60 s, the failing one
            # none past its first.
            scope == "cell" && @test last[6] == ([0, 10, 10, 10, 10, 10], [0, 0, 0, 0, 0, 0])
            for (v, x) in zip(variants(scope)[2:end], outs[2:end])
                @test x == o
                x == o || @info "m3.failing.violation $scope $v differs from $(variants(scope)[1])"
            end
        end
        # Cell 0's code and cell 3's exception in one invocation: the
        # exception is thrown, the same on any threads, and no record of the
        # invocation is kept.
        for scope in ("cell", "shard")
            case = failing_case("violation_throw", 0.003, 0.4, euler(scope))
            outs = [outcome(case, v) for v in variants(scope)]
            o = outs[1]
            @test o[1] == DomainError
            @test isempty(o[6]) && o[3] == 0
            for (v, x) in zip(variants(scope)[2:end], outs[2:end])
                @test x == o
                x == o || @info "m3.failing.violation_throw $scope $v differs from $(variants(scope)[1])"
            end
        end
        # §3.2: one lane's error fails that lane only. An adaptive leaf whose
        # cell 3 throws once its A falls below 0.4, a little after 3000 s
        # (e^{-3k t} = 0.4 at t = 3300 s): the other cells of its
        # lane-program calls are evaluated again alone, and every cell but
        # cell 3 ends the invocation as with one lane per call.
        case = failing_case("late_throw", log(2.5) / (3 * 3300), 0.4, Dict{String, Any}("alg" => "Tsit5", "control" => Dict("dt_scope" => "cell", "reltol" => 1.0e-6, "abstol" => 1.0e-9)))
        EarthSciIntegrator.RETRIED_LANES[] = 0
        outs = [outcome(case, v) for v in variants("cell")]
        o = outs[1]
        @test o[1] == DomainError
        @test length(o[6]) == 5                   # macro steps 0-4 recorded
        @test count(c -> !c[2], o[8]) == 0        # every cell has stepped
        @test EarthSciIntegrator.RETRIED_LANES[] > 0
        for (v, x) in zip(variants("cell")[2:end], outs[2:end])
            @test x == o
            x == o || @info "m3.failing.late_throw $v differs from $(variants("cell")[1])"
        end
        function rhs_profile(variant)
            run, _ = m3_build(case, variant)
            profile_reset!()
            profile_enable!()
            try
                @test forward_catching(run) isa DomainError
            finally
                profile_enable!(false)
            end
            return only(d for d in profile_report()["documents"] if d["document"] == "cells.rhs" && d["at"] == "lanes")
        end
        single, batched = rhs_profile.(variants("cell")[1:2])
        @test single["evaluations"] > single["served"]
        @test single["served"] == batched["served"]
    end
end

# spec/partitioning.md §6.2, §11: a checkpoint holds a scoped leaf's units'
# controllers, its composition and its re-sharding signal, and a run resumed
# from it re-shards exactly as the uninterrupted run did. Each macro step is
# rerun from its checkpoint (in the run itself, and in a fresh run of the same
# plan on other threads and lanes) and gives the uninterrupted run's state
# and leaf records bit for bit, the re-sharding steps included.
@testset "M3: a shard leaf resumed from a checkpoint re-shards exactly" begin
    cases = JSON.parsefile(M3_CASES_FILE)["cases"]
    case = cases[findfirst(c -> c["id"] == "m3.reseact_mini.shard", cases)]
    pat = get(ENV, "EARTHSCIINTEGRATOR_CASES", "")
    if isempty(pat) || occursin(Regex(pat), case["id"])
        run, _ = m3_base(case)
        @test run.retcode == "Success"
        fresh, _ = m3_build(case, Dict{String, Any}("lanes" => 3, "threads" => 2))
        append!(fresh.checkpoints, run.checkpoints)
        K = length(run.bounds) - 1
        bad = 0
        for k in 0:(K - 1), r in (run, fresh)
            u, tape, _ = EarthSciIntegrator.rerun_macro(r, k)
            bad += reinterpret(UInt64, u) != reinterpret(UInt64, run.checkpoints[k + 2].u)
            recs = [x for x in tape.records if x isa LeafRecord]
            bad += isempty(recs)
            for x in recs
                bad += unit_record(x) != unit_record(run.tape[x.path])
            end
        end
        @test bad == 0
        # The rerun leaves the run's own scope state as it was.
        @test EarthSciIntegrator.scope_saved(run.leaves["chem"].scope).signal == run.checkpoints[end].units["chem"].signal
        # Without the signal the re-sharding steps compose other shards: the
        # signal restored above is what made them agree.
        k = 4
        cp = run.checkpoints[k + 1]
        sv = cp.units["chem"]
        zeroed = merge(sv, (signal = zero(sv.signal),))
        fresh.checkpoints[k + 1] = EarthSciIntegrator.Checkpoint(cp.index, cp.t, cp.u, cp.controllers, Dict{String, Any}("chem" => zeroed))
        u, _, _ = EarthSciIntegrator.rerun_macro(fresh, k)
        @test reinterpret(UInt64, u) != reinterpret(UInt64, run.checkpoints[k + 2].u)
    end
end

empty!(M3_BASES)

# A unit's nonnegative DOFs are those of its own cells, element by element.
@testset "M3: a unit's nonnegative DOFs" begin
    ul = (; nonnegative = Int[])
    mask = falses(2 * 5)              # two species over five cells
    mask[[2, 4, 5 + 4]] .= true       # species 1 at cells 2 and 4, species 2 at cell 4
    @test EarthSciIntegrator.unit_nonnegative!(ul, mask, [1, 4], 2, 5) == [2, 4]
    @test EarthSciIntegrator.unit_nonnegative!(ul, mask, [2, 3, 5], 2, 5) == [1]
    @test EarthSciIntegrator.unit_nonnegative!(ul, mask, [3], 2, 5) == Int[]
end
