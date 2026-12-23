# The kept observeds (spec/plan.md §6.12, spec/operator-interface.md §8.7,
# D250) on the plan fixture kept_observeds: the plan made with the pass and
# the plan made without it give the same bits, with the run's parameters and
# with others given to a later run, which the kept values follow. The
# observed that reads the map's parameter target is not kept. The Rust
# counterpart is rust/earthsci-integrator/tests/kept_observeds_runtime.rs.

using EarthSciIntegrator
import JSON
using Test
@isdefined(REPO) || include("paths.jl")

@testset "kept observeds (D250)" begin
    MP = EarthSciIntegrator
    fx = joinpath(PFIX, "kept_observeds")
    backend = MP.DiffBackend()
    function planned(case)
        out = mktempdir()
        MP.write_plan(MP.plan(joinpath(fx, "$case.run.json"); backend), out)
        return out
    end
    shared, unshared = planned("shared"), planned("unshared")
    ps = JSON.parsefile(joinpath(shared, "plan.json"))
    pu = JSON.parsefile(joinpath(unshared, "plan.json"))
    @test ps["kept"] == ["Params.k", "Params.m"]
    @test ps["derived"]["derived/kept.esm"]["kind"] == "kept"
    @test !haskey(pu, "kept") && !haskey(pu["derived"], "derived/kept.esm")
    dv = JSON.parsefile(joinpath(shared, "derived", "dv.rhs.esm"))
    @test haskey(dv["data_sources"], "esm_integrator_kept")
    @test dv["models"]["Params"]["variables"]["k"]["type"] == "parameter"
    @test dv["models"]["Params"]["variables"]["g"]["type"] == "unknown"
    du_jac = JSON.parsefile(joinpath(shared, "derived", "du.jacobian.esm"))
    @test du_jac["models"]["Params"]["variables"]["m"]["update"]["source"] == "esm_integrator_kept"

    # Every output of a run with parameters `set` changed by name, after a
    # run with the plan's own; a third run with those repeats the first.
    function outputs(dir, set)
        run, pp = MP.build_plan_run(dir; threads = 2)
        if dir == shared
            d = pp.kept.F.resid
            @test d.threads == (applicable(MP.EarthSciAST.rhs_workspace, d.prog, 2) ? min(2, Threads.nthreads()) : 1)
        end
        jac = getfield(pp.prob.operators["du"], :jac)
        p0 = copy(run.p)
        MP.forward!(run)
        @test run.retcode == "Success"
        first = deepcopy(run.outputs)
        p = copy(p0)
        for (name, v) in set
            p[findfirst(==(name), pp.prob.pnames)] = v
        end
        run.p = p
        MP.forward!(run)
        got = deepcopy(run.outputs)
        run.p = p0
        MP.forward!(run)
        @test run.outputs == first
        if dir == shared
            @test jac isa MP.DeferredBuild && jac.value === nothing
        end
        isempty(set) && @test got == first
        return got
    end
    base = outputs(shared, [])
    @test base == outputs(unshared, [])
    @test length(base) > 1
    set = ["Params.a" => 0.7, "Params.c" => 0.25]
    other = outputs(shared, set)
    @test other == outputs(unshared, set)
    @test other != base

    # A plan with no operators still needs a fresh backend for its documents.
    planned("shared")
    empty_plan = MP.plan(joinpath(PFIX, "no_operators", "auto.run.json"); backend)
    out = mktempdir()
    MP.write_plan(empty_plan, out)
    @test !haskey(MP.plan_problem(out).plan, "kept")
end

@testset "derivative documents read kept observeds (D267)" begin
    MP = EarthSciIntegrator
    fx = joinpath(PFIX, "kept_observeds")
    backend = MP.DiffBackend()
    # The pass's check: an intermediate of a parameter observed is refused.
    doc(name) = Dict(
        "models" => Dict(
            "Fit" => Dict(
                "variables" =>
                    Dict("k" => Dict("type" => "unknown"), name => Dict("type" => "unknown"))
            )
        )
    )
    params = Set(["Fit.k"])
    variables = Dict("Fit.k" => nothing, "Fit.h" => nothing)
    @test_throws ErrorException MP.kept_no_derivative(doc("_du_k_1"), variables, params)
    @test_throws ErrorException MP.kept_no_derivative(doc("_df_k_2"), variables, params)
    @test MP.kept_no_derivative(doc("_du_h_1"), variables, params) === nothing
    @test MP.kept_no_derivative(doc("h"), variables, params) === nothing
    variables["Fit._du_k_1"] = nothing
    @test MP.kept_no_derivative(doc("_du_k_1"), variables, params) === nothing

    # The differentiated RHS can generate a name used by an unrelated model operator.
    ref(n) = Dict("op" => "apply_operator", "args" => [], "name" => n, "bindings" => Dict())
    definition(body) = Dict{String, Any}("params" => [], "body" => body)
    registry = MP.OperatorRefs(
        Dict{String, Any}(
            "law.d_x" => definition(ref("unrelated")),
            "unrelated" => definition(42),
            "helper" => definition(2),
        )
    )
    own = Dict("law.d_x" => definition(ref("helper")))
    models = Dict("JacobianEval" => Dict{String, Any}("equations" => [Dict("lhs" => "J_1", "rhs" => ref("law.d_x"))]))
    MP.attach_operators!(models, registry, own)
    @test models["JacobianEval"]["operators"] == merge(own, Dict("helper" => definition(2)))

    # The names a document declares as fed from the kept document, and the
    # observeds it still defines.
    function kept_reads(path)
        d = JSON.parsefile(path)
        fed, defined = String[], String[]
        for (m, model) in d["models"]
            for (n, v) in model["variables"]
                u = get(v, "update", nothing)
                u isa AbstractDict && get(u, "source", nothing) == "esm_integrator_kept" &&
                    push!(fed, "$m.$n")
            end
            for e in get(model, "equations", [])
                e["lhs"] isa AbstractString && push!(defined, e["lhs"])
            end
        end
        return sort(fed), defined
    end

    # The fixture as written: Met.T is fed from data that change in time,
    # so Fit.h is not kept.
    out = mktempdir()
    MP.write_plan(MP.plan(joinpath(fx, "derivatives.run.json"); backend), out)
    @test JSON.parsefile(joinpath(out, "plan.json"))["kept"] == ["Fit.k"]
    for d in ("du.rhs.esm", "du.jacobian.esm", "du.time_derivative.esm")
        fed, defined = kept_reads(joinpath(out, "derived", d))
        @test fed == ["Fit.k"]
        @test !("Fit.k" in defined)
    end
    for d in ("du.rhs.esm", "du.jacobian.esm")
        @test "Fit.h" in kept_reads(joinpath(out, "derived", d))[2]
    end

    # With Met.T a constant parameter the run needs no data; the plans with
    # and without the pass give the same bits.
    model = JSON.parsefile(joinpath(fx, "derivatives.esm"))
    model["models"]["Met"]["variables"]["T"] = Dict("type" => "parameter", "default" => 280.0)
    delete!(model, "data_sources")
    config = JSON.parsefile(joinpath(fx, "derivatives.run.json"))
    config["step"] = Dict("dt" => 0.25)
    function run(on)
        dir = mktempdir()
        open(io -> JSON.print(io, model), joinpath(dir, "model.esm"), "w")
        c = copy(config)
        c["model"] = "model.esm"
        c["passes"] = Dict("kept_observeds" => on)
        open(io -> JSON.print(io, c), joinpath(dir, "case.run.json"), "w")
        plan = joinpath(dir, "plan")
        MP.write_plan(MP.plan(joinpath(dir, "case.run.json"); backend), plan)
        r, _ = MP.build_plan_run(plan)
        MP.forward!(r)
        @test r.retcode == "Success"
        return plan, r.outputs
    end
    (p_on, with), (_, without) = run(true), run(false)
    @test JSON.parsefile(joinpath(p_on, "plan.json"))["kept"] == ["Fit.h", "Fit.k"]
    for d in ("du.jacobian.esm", "du.time_derivative.esm")
        fed, defined = kept_reads(joinpath(p_on, "derived", d))
        @test "Fit.k" in fed
        @test !("Fit.k" in defined) && !("Fit.h" in defined)
    end
    @test length(with) > 1
    @test isequal(with, without)
end

struct KeptParameterReads <: AbstractVector{Float64}
    values::Vector{Float64}
    reads::Vector{Int}
end
Base.size(p::KeptParameterReads) = size(p.values)
function Base.getindex(p::KeptParameterReads, i::Int)
    p.reads[i] += 1
    return p.values[i]
end

@testset "kept array parameters" begin
    MP = EarthSciIntegrator
    mktempdir() do dir
        fixture = joinpath(PFIX, "array_product")
        model = JSON.parsefile(joinpath(fixture, "model.esm"))
        # A scalar initial value also covers the cell program's padded lanes.
        box = model["models"]["Box"]
        box["variables"]["x"]["default"] = 1.0
        # The kept expression reads both a stored array and a scalar in p.
        box["equations"][1]["rhs"] = Dict("op" => "*", "args" => ["e", "k"])
        write(joinpath(dir, "model.esm"), JSON.json(model))
        config = JSON.parsefile(joinpath(fixture, "named.run.json"))
        config["time"]["end"] = 1
        config["schedule"] = Dict(
            "group" => ["cell"], "limits" => [Dict("name" => "cap", "expr" => 0.25)],
            "subcycle" => Dict("leaf" => "decay", "alg" => "ForwardEuler", "dt" => "step")
        )
        rc = joinpath(dir, "run.json")
        function build(kept)
            config["passes"] = Dict("kept_observeds" => kept)
            write(rc, JSON.json(config))
            out = joinpath(dir, string(kept))
            MP.write_plan(MP.plan(rc), out)
            return MP.build_plan_run(out; array_parameters = true)
        end
        shared, pp = build(true)
        unshared, _ = build(false)
        rhs = pp.prob.operators["decay"].rhs
        inputs = rhs.array_inputs
        kv = inputs.kept
        @testset "first reader in a grouped subcycle" begin
            @test pp.plan["kept"] == ["Box.kr"]
            @test kv.generation == 0
            @test MP.EarthSciAST.cell_program(kv.F.resid.prog, ["cell"]) !== nothing
            MP.forward!(shared)
            MP.forward!(unshared)
            @test shared.retcode == unshared.retcode == "Success"
            @test isequal(shared.outputs, unshared.outputs)
        end
        @testset "one parameter scan per scope" begin
            # The cache is warm. Count the reads used to validate it while
            # lane submissions reuse a forcing set and then change epochs.
            kept_inputs = MP.ArrayInputs(inputs.kept_slots, kv, rhs.prog)
            p = KeptParameterReads(shared.p, zeros(Int, length(shared.p)))
            fs = MP.EarthSciAST.default_forcing_set(rhs.prog)
            slot, _ = first(inputs.kept_slots)
            next_fs = MP.EarthSciAST.replace_forcing(fs, slot, fs.bufs[slot])
            watched = kv.watch
            @test pp.prob.pnames[watched] == ["Box.e"]
            for visit in 1:2
                task_local_storage(:esi_scoped_array_inputs, MP.ScopedArrayInputs()) do
                    for set in (fs, fs, next_fs)
                        @test MP.with_array_inputs(kept_inputs, set, p).bufs[slot] == only(last(kv.cache).values)
                    end
                end
                @test p.reads[watched] == fill(visit, length(watched))
            end
        end
    end
end

@testset "kept observeds with a recovery (D250)" begin
    MP = EarthSciIntegrator
    src = joinpath(PFIX, "box_scaled")
    # Plans `model` with `cfg` with the pass on and off; each plan's `kept`
    # and its run.
    function both(model, cfg)
        return map((true, false)) do on
            dir = mktempdir()
            write(joinpath(dir, "model.esm"), JSON.json(model))
            c = deepcopy(cfg)
            c["model"] = "model.esm"
            c["passes"] = Dict("kept_observeds" => on)
            write(joinpath(dir, "case.run.json"), JSON.json(c))
            out = joinpath(dir, "plan")
            MP.write_plan(MP.plan(joinpath(dir, "case.run.json")), out)
            run, _ = MP.build_plan_run(out)
            MP.forward!(run; history = true)
            (get(JSON.parsefile(joinpath(out, "plan.json")), "kept", nothing), run)
        end
    end
    recover(run) = only(r for r in run.tape.records if r isa MP.SolveRecord).recover
    # The first method fails and the recovery fires; the observed bound
    # Box.zcap is kept.
    model = JSON.parsefile(joinpath(src, "model.esm"))
    (k1, r1), (k0, r0) = both(model, JSON.parsefile(joinpath(src, "recover_method.run.json")))
    @test k1 == ["Box.zcap"] && k0 === nothing
    @test recover(r1) == ["method"]
    @test r1.outputs == r0.outputs
    # A recovery that scales a parameter in place: the bound that reads it
    # is not kept; the scale observed Box.zscale is.
    bx = model["models"]["Box"]
    bx["variables"]["cap"] = Dict("type" => "parameter", "default" => 1.0)
    bx["equations"][2]["rhs"]["expr"]["args"][1] = Dict("op" => "*", "args" => Any[1.5, "cap"])
    cfg = JSON.parsefile(joinpath(src, "scaled_ptc.run.json"))
    cfg["schedule"]["method"] = Dict(
        "ptc" => Dict("dt0" => 1.0e-6), "scale" => Dict("Box.z" => "Box.zscale"),
        "converged" => Dict("residual" => 1.0e-12), "maxiter" => 2,
        "recover" => Any[
            Dict("scale_param" => "Box.cap", "by" => 1.5, "max" => 1),
            Dict("method" => Dict("newton" => Dict(), "linesearch" => "backtracking", "maxiter" => 50)),
        ]
    )
    (k1, r1), (k0, r0) = both(model, cfg)
    @test k1 == ["Box.zscale"]
    @test recover(r1) == ["scale_param", "method"]
    @test r1.outputs == r0.outputs
end

# The restricted Jacobian (spec/plan.md §6.2, D257) drops the `U.u` column
# but still needs `Params.m` for the `V.v` coefficient. With the pass it
# reads `Params.m` as data, as the right-hand side does (D267). The Rust
# counterpart is `a_restricted_jacobian_reads_a_kept_observed`.
@testset "a restricted Jacobian reads a kept observed (D250, D257)" begin
    MP = EarthSciIntegrator
    fx = joinpath(PFIX, "kept_observeds")
    model = JSON.parsefile(joinpath(fx, "model.esm"))
    model["models"]["V"]["equations"][1]["rhs"] = Dict(
        "op" => "-", "args" => Any[
            Dict("op" => "-", "args" => Any["Params.k", Dict("op" => "*", "args" => Any["Params.m", "v"])]),
            Dict("op" => "*", "args" => Any["Params.m", "U.u"]),
        ]
    )
    cfg = JSON.parsefile(joinpath(fx, "shared.run.json"))
    for node in cfg["schedule"]["sequence"]
        haskey(node, "leaf") || continue
        node["alg"] = "ROS2"
        node["linsolve"] = "dense_lu"
    end
    runs = map((true, false)) do on
        dir = mktempdir()
        write(joinpath(dir, "model.esm"), JSON.json(model))
        c = deepcopy(cfg)
        c["model"] = "model.esm"
        c["passes"] = Dict("kept_observeds" => on)
        write(joinpath(dir, "case.run.json"), JSON.json(c))
        out = joinpath(dir, "plan")
        MP.write_plan(MP.plan(joinpath(dir, "case.run.json")), out)
        derived = joinpath(out, "derived")
        @test isfile(joinpath(derived, "dv.split_jacobian.esm"))
        @test !isfile(joinpath(derived, "dv.jacobian.esm"))
        split = read(joinpath(derived, "dv.split_jacobian.esm"), String)
        # D267: the restricted Jacobian reads Params.m from the kept document too.
        @test occursin("esm_integrator_kept", split) == on
        @test JSON.parse(split)["models"]["Params"]["variables"]["m"]["type"] ==
            (on ? "parameter" : "unknown")
        @test occursin("esm_integrator_kept", read(joinpath(derived, "dv.rhs.esm"), String)) == on
        run, _ = MP.build_plan_run(out)
        MP.forward!(run; history = true)
        @test run.retcode == "Success"
        (get(JSON.parsefile(joinpath(out, "plan.json")), "kept", nothing), run)
    end
    @test runs[1][1] == ["Params.k", "Params.m"] && runs[2][1] === nothing
    @test runs[1][2].outputs == runs[2][2].outputs
end

@testset "serve mode evaluates the kept values once per change (D250)" begin
    MP = EarthSciIntegrator
    faq(expr) = Dict("op" => "faq", "output_idx" => ["i"], "args" => Any[], "ranges" => Dict("i" => Dict("from" => "k")), "expr" => expr)
    ix(x) = Dict("op" => "index", "args" => Any[x, "i"])
    model = Dict(
        "esm" => "2.1.0", "metadata" => Dict("name" => "kept_serve"),
        "index_sets" => Dict("k" => Dict("kind" => "interval", "size" => 3)),
        "models" => Dict(
            "Box" => Dict(
                "variables" => Dict(
                    "x" => Dict("type" => "unknown", "shape" => ["k"], "default" => 1.0),
                    "w" => Dict("type" => "parameter", "shape" => ["k"], "default" => [1.0, 2.0, 3.0]),
                    "a" => Dict("type" => "parameter", "default" => 0.5),
                    "q" => Dict("type" => "unknown", "shape" => ["k"])
                ),
                "equations" => Any[
                    Dict("lhs" => "q", "rhs" => faq(Dict("op" => "*", "args" => Any["a", ix("w")]))),
                    Dict(
                        "lhs" => faq(Dict("op" => "D", "args" => Any[ix("x")], "wrt" => "t")),
                        "rhs" => faq(Dict("op" => "-", "args" => Any[Dict("op" => "*", "args" => Any[ix("q"), ix("x")])]))
                    ),
                ]
            )
        ),
        "solver" => Dict("time_span" => Dict("start" => 0, "end" => 1))
    )
    cfg = Dict(
        "esm_integrator" => "0.1.0", "model" => "model.esm",
        "operators" => Dict("decay" => Dict("select" => Dict("components" => "Box"))),
        "step" => Dict("dt" => 0.25),
        "schedule" => Dict("leaf" => "decay", "alg" => "ForwardEuler", "dt" => "step")
    )
    dir = mktempdir()
    write(joinpath(dir, "model.esm"), JSON.json(model))
    write(joinpath(dir, "case.run.json"), JSON.json(cfg))
    out = joinpath(dir, "plan")
    MP.write_plan(MP.plan(joinpath(dir, "case.run.json")), out)
    @test JSON.parsefile(joinpath(out, "plan.json"))["kept"] == ["Box.q"]
    s = MP.PlanServer(out)
    kv = s.pp.kept
    request(values) = deepcopy(MP.serve_run!(s, values).outputs[end][2])
    first = request(Dict{String, Any}("Box.w" => [2.0, 3.0, 4.0]))
    n1 = kv.evaluations
    @test n1 >= 1
    @test request(Dict{String, Any}("Box.w" => [2.0, 3.0, 4.0])) == first
    @test kv.evaluations == n1
    other = request(Dict{String, Any}("Box.w" => [1.0, 3.0, 4.0]))
    @test other != first
    @test kv.evaluations == n1 + 1
    scalar = request(Dict{String, Any}("Box.w" => [1.0, 3.0, 4.0], "Box.a" => 0.25))
    @test scalar != other
    @test kv.evaluations == n1 + 2
end

@testset "parameter scopes and a run's array parameters (D261)" begin
    MP = EarthSciIntegrator
    checks = MP._PARAM_CHECKS[]
    MP.check_parameter_scopes!(true)
    try
        mktempdir() do dir
            fixture = joinpath(PFIX, "array_product")
            model = JSON.parsefile(joinpath(fixture, "model.esm"))
            model["models"]["Box"]["variables"]["x"]["default"] = 1.0
            write(joinpath(dir, "model.esm"), JSON.json(model))
            config = JSON.parsefile(joinpath(fixture, "named.run.json"))
            config["time"]["end"] = 1
            config["schedule"] = Dict(
                "group" => ["cell"], "limits" => [Dict("name" => "cap", "expr" => 0.25)],
                "subcycle" => Dict("leaf" => "decay", "alg" => "ForwardEuler", "dt" => "step")
            )
            rc = joinpath(dir, "run.json")
            config["passes"] = Dict("kept_observeds" => true)
            write(rc, JSON.json(config))
            MP.write_plan(MP.plan(rc), joinpath(dir, "plan"))
            run, pp = MP.build_plan_run(joinpath(dir, "plan"); array_parameters = true)
            rhs = pp.prob.operators["decay"].rhs
            stored = rhs.array_inputs
            slot_name(i) = MP.EarthSciAST.forcing_slots(rhs.prog)[i].name
            # A run holds in `p` the array parameters an increment feeds and the
            # gradient fields, after the scalars: the served plan's stored
            # arrays laid out so in a vector of their own.
            p0 = copy(run.p)
            inputs = MP.ArrayInputs(stored.kept_slots, stored.kept, rhs.prog, stored.store)
            for (i, a) in stored.stored
                push!(inputs.slots, (i, (length(p0) + 1):(length(p0) + length(a.values))))
                append!(p0, a.values)
            end
            @test !isempty(inputs.slots)
            slot, r = first(inputs.slots)
            fs = MP.EarthSciAST.default_forcing_set(rhs.prog)
            changed(q) = (q = copy(q); q[first(r)] = 2 * q[first(r)] + 1; q)
            @testset "a call at the scope's vector takes the set built first under the scope" begin
                p = copy(p0)
                prev = MP.enter_step_scope!(p)
                try
                    a = MP.with_array_inputs(inputs, fs, p)
                    # Evict the ordinary cache without touching the scoped entry.
                    q = changed(p)
                    @test MP.with_array_inputs(inputs, fs, q).bufs[slot] == q[r]
                    @test MP.with_array_inputs(inputs, fs, p) === a
                    # Another vector with the same values is not the scope's.
                    @test MP.with_array_inputs(inputs, fs, copy(p)).bufs[slot] == p[r]
                    p[first(r)] += 1
                    @test_throws ErrorException MP.with_array_inputs(inputs, fs, p)
                finally
                    MP.leave_step_scope!(prev)
                end
            end
            @testset "groups reuse filled sets across a forcing refresh" begin
                # Only the epoch clock matters here. The program supplies its
                # default buffers and with_array_inputs fills them from p.
                F = MP.ForcingRuntime(
                    String[], Dict(), Dict(), Set(), Dict(), [0.0, 1.0], Dict(),
                    Dict(), Int[], ReentrantLock(), Tuple{Float64, String}[]
                )
                cache = MP.EpochSetRef()
                p = copy(p0)
                MP.with_param_scope(p) do
                    MP.with_step_start(0.0) do
                        stage(t) = MP.with_array_inputs(inputs, MP.forcing_set_for(F, rhs.prog, t, cache), p)
                        start, stop = stage(0.0), stage(1.0)
                        @test start !== stop
                        @test start.bufs[slot] == stop.bufs[slot] == p[r]
                        @test stage(0.0) === start
                        @test stage(1.0) === stop
                    end
                end
            end
            @testset "outside a forward run, array parameters are compared" begin
                p = copy(p0)
                q = changed(p)
                @test MP.with_array_inputs(inputs, fs, p).bufs[slot] == p[r]
                @test MP.with_array_inputs(inputs, fs, q).bufs[slot] == q[r]
                @test MP.with_array_inputs(inputs, fs, p).bufs[slot] == p[r]
            end
            @testset "an unrelated increment leaves a cached array trusted" begin
                # An increment feeds a parameter after the document's arrays.
                last_changeable = zeros(Int, length(p0) + 1)
                last_changeable[end] = length(last_changeable)
                ra = MP.RunArrays(MP._next_param_id(), last_changeable)
                p = copy(p0)
                MP.with_run_arrays(ra) do
                    lookup_bytes() = @allocated MP.with_array_inputs(inputs, fs, p)
                    lookup_bytes()
                    # An unchanged run ID does not allocate a replacement tuple.
                    repeated = lookup_bytes()
                    other = MP.RunArrays(MP._next_param_id(), last_changeable)
                    @test repeated < MP.with_run_arrays(lookup_bytes, other)
                    a = MP.with_array_inputs(inputs, fs, p)
                    @test MP.with_array_inputs(inputs, fs, copy(p)) === a
                    # Writing an array parameter's values within a run breaks the
                    # convention, which the checking mode reports.
                    @test_throws ErrorException MP.with_array_inputs(inputs, fs, changed(p))
                end
            end
            @testset "array parameters an increment feeds are always compared" begin
                ra = MP.RunArrays(MP._next_param_id(), collect(eachindex(p0)))
                p = copy(p0)
                MP.with_run_arrays(ra) do
                    @test MP.with_array_inputs(inputs, fs, p).bufs[slot] == p[r]
                    q = changed(p)
                    @test MP.with_array_inputs(inputs, fs, q).bufs[slot] == q[r]
                end
            end
            @testset "the kept values follow the stored array parameters" begin
                kv = stored.kept
                @test !isempty(kv.stored)
                a = first(kv.stored)
                old = a.values
                g1, v1 = MP.kept_values!(kv, p0)
                @test first(MP.kept_values!(kv, copy(p0))) == g1
                try
                    MP.set_array!(a, 2 .* old .+ 1)
                    g2, _ = MP.kept_values!(kv, p0)
                    @test g2 != g1
                    # A set back is a change too, as in Rust; the values are the first's.
                    MP.set_array!(a, old)
                    g3, v3 = MP.kept_values!(kv, p0)
                    @test g3 != g2 && v3 == v1
                finally
                    MP.set_array!(a, old)
                end
            end
            @testset "a kept-only refresh shares the scheduled array buffers" begin
                kept_slot, _ = only(inputs.kept_slots)
                k = only(a for (i, a) in stored.stored if slot_name(i) == "Box.k")
                # The generated consumer still declares Box.k. Leave that
                # slot at its default so only Box.kr follows k in this lookup.
                consumer_inputs = MP.ArrayInputs(inputs.kept_slots, inputs.kept, rhs.prog)
                append!(consumer_inputs.slots, [(i, r) for (i, r) in inputs.slots if slot_name(i) != "Box.k"])
                @test !isempty(consumer_inputs.slots)
                p = copy(p0)
                original = MP.with_array_inputs(consumer_inputs, fs, p)
                old = k.values
                try
                    MP.set_array!(k, old .+ 1)
                    refreshed = MP.with_array_inputs(consumer_inputs, fs, copy(p))
                    @test refreshed.bufs[kept_slot] == k.values
                    @test original.bufs[kept_slot] == old
                    for (i, _) in consumer_inputs.slots
                        @test refreshed.bufs[i] === original.bufs[i]
                    end
                finally
                    MP.set_array!(k, old)
                end
            end
            @testset "one slot needs only one buffer-list copy" begin
                kept_slot, i = only(inputs.kept_slots)
                p = p0
                _, values = MP.kept_values!(inputs.kept, p)
                refresh() = MP.fill_array_inputs(inputs, fs, p, values; arrays = false)
                function batched_refresh()
                    bufs = Vector{Any}(fs.bufs)
                    bufs[kept_slot] = values[i]
                    return MP.EarthSciAST.forcing_set(inputs.prog, bufs)
                end
                refresh()
                batched_refresh()
                @test (@allocated refresh()) < (@allocated batched_refresh())
            end
            @testset "a run with the checks on gives the run's results" begin
                MP.forward!(run)
                @test run.retcode == "Success"
            end
        end
    finally
        MP.check_parameter_scopes!(checks)
    end
end

@testset "a served plan holds its array parameters apart, versioned (D218, D261)" begin
    MP = EarthSciIntegrator
    checks = MP._PARAM_CHECKS[]
    MP.check_parameter_scopes!(true)
    try
        mktempdir() do dir
            fixture = joinpath(PFIX, "array_product")
            model = JSON.parsefile(joinpath(fixture, "model.esm"))
            model["models"]["Box"]["variables"]["x"]["default"] = 1.0
            write(joinpath(dir, "model.esm"), JSON.json(model))
            config = JSON.parsefile(joinpath(fixture, "named.run.json"))
            config["time"]["end"] = 1
            config["schedule"] = Dict(
                "group" => ["cell"], "limits" => [Dict("name" => "cap", "expr" => 0.25)],
                "subcycle" => Dict("leaf" => "decay", "alg" => "ForwardEuler", "dt" => "step")
            )
            config["passes"] = Dict("kept_observeds" => true)
            rc = joinpath(dir, "run.json")
            write(rc, JSON.json(config))
            MP.write_plan(MP.plan(rc), joinpath(dir, "plan"))
            run, pp = MP.build_plan_run(joinpath(dir, "plan"); array_parameters = true)
            # The parameter vector holds the scalars only.
            @test !any(x -> occursin('[', x), pp.prob.pnames)
            @test length(run.p) == length(pp.prob.pnames)
            @test !isempty(pp.arrays)
            inputs = pp.prob.operators["decay"].rhs.array_inputs
            @test isempty(inputs.slots)
            @test !isempty(inputs.stored)
            slot, a = first(inputs.stored)
            fs = MP.EarthSciAST.default_forcing_set(pp.prob.operators["decay"].rhs.prog)
            set = MP.with_array_inputs(inputs, fs, run.p)
            # A set's slot holds the stored vector itself.
            @test set.bufs[slot] === a.values
            MP.with_run_arrays(MP.run_arrays(run)) do
                @test MP.with_array_inputs(inputs, fs, copy(run.p)) === set
                @test inputs.cache[][3] == 0
            end
            v, old = a.version, a.values
            @test !MP.set_array!(a, copy(a.values))
            @test a.version == v && a.values === old
            kv = pp.kept
            g = kv === nothing || isempty(kv.stored) ? nothing : first(MP.kept_values!(kv, run.p))
            changed = 2 .* old .+ 1
            @test MP.set_array!(a, changed)
            @test a.version != v && a.values == changed && a.values !== old
            # The values a set was built with are never written.
            @test old == MP.EarthSciAST.default_forcing_set(pp.prob.operators["decay"].rhs.prog).bufs[slot]
            moved = MP.with_array_inputs(inputs, fs, run.p)
            @test moved !== set && moved.bufs[slot] === a.values
            if g !== nothing && a in kv.stored
                @test first(MP.kept_values!(kv, run.p)) != g
            end
            MP.forward!(run)
            @test run.retcode == "Success"
        end
    finally
        MP.check_parameter_scopes!(checks)
    end
end

# D280: an observed of parameters that a document reads as build-time data (an
# overlap envelope factor through two operator references, a join key, a
# subscript under a join) keeps its definitions there, with what they read
# and, for a computed envelope factor, the observeds that read it. It is still
# kept for the document that reads it as a value. The Rust counterpart is
# `build_time_reads_keep_their_definitions`.
@testset "build-time reads keep their definitions (D280)" begin
    MP = EarthSciIntegrator
    fx = joinpath(PFIX, "kept_observeds")
    cfg = JSON.parsefile(joinpath(fx, "build_time.run.json"))
    runs = map((true, false)) do on
        dir = mktempdir()
        cp(joinpath(fx, "build_time.esm"), joinpath(dir, "build_time.esm"))
        cfg["passes"] = Dict("kept_observeds" => on)
        write(joinpath(dir, "case.run.json"), JSON.json(cfg))
        out = joinpath(dir, "plan")
        MP.write_plan(MP.plan(joinpath(dir, "case.run.json")), out)
        run, _ = MP.build_plan_run(out)
        MP.forward!(run)
        @test run.retcode == "Success"
        (get(JSON.parsefile(joinpath(out, "plan.json")), "kept", nothing), run, joinpath(out, "derived"))
    end
    @test runs[1][1] == ["Grid.rate", "Grid.raw"] && runs[2][1] === nothing
    kind(doc, n) = JSON.parsefile(joinpath(runs[1][3], doc))["models"]["Grid"]["variables"][n]["type"]
    for n in ("raw", "px", "py", "west", "south", "east", "north", "area")
        @test kind("du.rhs.esm", n) == "unknown"
    end
    @test kind("du.rhs.esm", "rate") == "parameter"
    for n in ("key_src", "key_tgt", "pos")
        @test kind("dv.rhs.esm", n) == "unknown"
    end
    @test kind("dv.rhs.esm", "raw") == "parameter"
    @test runs[1][2].outputs == runs[2][2].outputs
    @test length(runs[1][2].outputs) > 1
end
