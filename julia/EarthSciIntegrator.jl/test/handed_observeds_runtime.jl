# The handed-on observeds (spec/plan.md §6.14, D262) on the plan fixture
# handed_observeds: the plan made with the pass and the plan made without it
# give the same bits; a plan whose `handed` and documents disagree, or whose
# reader's derivative is built after the substitution, is refused at load.
# The Rust counterpart is
# rust/earthsci-integrator/tests/handed_observeds_runtime.rs.

using EarthSciIntegrator
import JSON
using Test
@isdefined(REPO) || include("paths.jl")

@testset "handed-on observeds (D262)" begin
    MP = EarthSciIntegrator
    fx = joinpath(PFIX, "handed_observeds")
    backend = MP.DiffBackend()
    function planned(rc; edit = identity)
        dir = mktempdir()
        write(joinpath(dir, "model.esm"), JSON.json(edit(JSON.parsefile(joinpath(fx, "model.esm")))))
        write(joinpath(dir, "case.run.json"), JSON.json(rc))
        out = joinpath(dir, "plan")
        MP.write_plan(MP.plan(joinpath(dir, "case.run.json"); backend), out)
        return out
    end
    run_config(case) = JSON.parsefile(joinpath(fx, "$case.run.json"))
    function outputs(dir)
        run, pp = MP.build_plan_run(dir; threads = 2)
        if dir == on
            d = only(pp.prob.handed[2]).resid
            @test d.threads == (applicable(MP.EarthSciAST.rhs_workspace, d.prog, 2) ? min(2, Threads.nthreads()) : 1)
        end
        MP.forward!(run)
        @test run.retcode == "Success"
        first = deepcopy(run.outputs)
        MP.forward!(run)
        @test run.outputs == first
        return first
    end
    function copied(dir)
        out = mktempdir()
        cp(dir, out; force = true)
        return out
    end
    load_error(dir) =
    try
        run, _ = MP.build_plan_run(dir)
        MP.forward!(run)
        "loaded"
    catch e
        sprint(showerror, e)
    end
    rewrite(f, path) = write(path, JSON.json(f(JSON.parsefile(path))))

    on, off = planned(run_config("handed")), planned(run_config("unhanded"))
    pon, poff = JSON.parsefile(joinpath(on, "plan.json")), JSON.parsefile(joinpath(off, "plan.json"))
    @test !haskey(poff, "handed")
    @test pon["handed"] == [
        Dict(
            "node" => "root", "from" => 1, "to" => 3, "document" => "derived/root.1.handed.esm",
            "observeds" => ["R.p"],
            "readers" => Dict(
                "derived/dy.rhs.esm" => Dict("R.q" => "R.p"),
                "derived/dz.rhs.esm" => Dict("R.p" => "R.p", "R.q" => "R.p"),
                "derived/hold.map.esm" => Dict("R.q" => "R.p"),
            ),
        ),
    ]
    @test pon["derived"]["derived/root.1.handed.esm"]["kind"] == "handed"
    dz = JSON.parsefile(joinpath(on, "derived", "dz.rhs.esm"))
    @test haskey(dz["models"]["R"]["variables"], "r")
    @test !haskey(dz["models"]["R"]["variables"], "q2")
    a, b = outputs(on), outputs(off)
    @test length(a) > 1
    @test a == b
    @test all(reinterpret(UInt64, x[2]) == reinterpret(UInt64, y[2]) for (x, y) in zip(a, b))

    @testset "a last_pass write closes the span (§6.14)" begin
        # Salt.twice reads Salt.W, which the solve's last_pass writes: the map
        # after the solve computes the value anew.
        model(_) = JSON.parsefile(joinpath(fx, "last_pass.esm"))
        rc = run_config("last_pass")
        rc["model"] = "model.esm"
        plan_on = planned(rc; edit = model)
        rc["passes"] = Dict("handed_observeds" => false)
        enabled = outputs(plan_on)
        @test enabled == outputs(planned(rc; edit = model))
        u = enabled[end][2]
        _, pp = MP.build_plan_run(plan_on)
        at_end(v) = u[MP.layout_dofs(pp, [v])]
        # Set before the solve, from W = 0; after it, from the W it left.
        @test at_end("Salt.A") == fill(1.0, 3)
        @test at_end("Salt.B") == fill(10.0, 3)
        @test all(>(0), at_end("Salt.W"))
        @test at_end("Salt.C") == 100 .+ 2 .* at_end("Salt.W")
    end

    @testset "served arrays feed handed observeds" begin
        function array_coefficient(m)
            # Only the maps read the observed. Their rewritten documents
            # leave the served array exclusively in the handed producer,
            # including when serve mode builds the RHS Jacobians eagerly.
            for (component, state) in [("Y", "y"), ("Z", "z")]
                only(m["models"][component]["equations"])["rhs"] = state
            end
            m["index_sets"] = Dict("cell" => Dict("kind" => "interval", "size" => 2))
            r = m["models"]["R"]
            r["variables"]["a"] = Dict("type" => "parameter", "shape" => ["cell"], "default" => [0.8, 1.0])
            r["variables"]["b"] = Dict("type" => "parameter", "shape" => ["cell"], "default" => [2.0, 3.0])
            c = only(e for e in r["equations"] if e["lhs"] == "c")
            at(name) = Dict("op" => "index", "args" => [name, 1])
            c["rhs"] = Dict("op" => "*", "args" => [at("a"), at("b")])
            return m
        end
        function served(case)
            rc = run_config(case)
            get!(rc, "passes", Dict{String, Any}())["kept_observeds"] = false
            rc["operators"]["hold_again"] = deepcopy(rc["operators"]["hold"])
            push!(rc["schedule"]["sequence"], Dict("map" => "hold_again"))
            selection = MP.NAMED_ARRAY_SLOTS ? ["R.a"] : nothing
            dir = planned(rc; edit = array_coefficient)
            if case == "handed"
                pj = JSON.parsefile(joinpath(dir, "plan.json"))
                span = only(pj["handed"])
                @test Set(keys(span["readers"])) == Set(["derived/hold.map.esm", "derived/hold_again.map.esm"])
                # Derived documents can retain unused parameter declarations.
                # Remove them so no build besides the producer can register R.a.
                for (path, entry) in pj["derived"]
                    path == span["document"] && continue
                    doc = JSON.parsefile(joinpath(dir, path))
                    variables = get(get(doc["models"], "R", Dict()), "variables", Dict())
                    haskey(variables, "a") || continue
                    @test all(e -> !("R.a" in e.reads), MP._kept_equations(doc))
                    delete!(variables, "a")
                    bytes = JSON.json(doc)
                    write(joinpath(dir, path), bytes)
                    entry["sha256"] = bytes2hex(MP.sha256(bytes))
                end
                write(joinpath(dir, "plan.json"), JSON.json(pj))
            end
            return MP.PlanServer(dir; array_parameters = selection)
        end
        handed, unhanded = served("handed"), served("unhanded")
        producer = only(handed.pp.prob.handed[2]).observeds
        @test handed.pp.arrays["R.a"] in (a for (_, a) in producer.array_inputs.stored)
        if MP.NAMED_ARRAY_SLOTS
            slots = MP.EarthSciAST.forcing_slots(producer.prog)
            @test [s.name for s in slots if s.kind === :array_parameter] == ["R.a"]
        end
        results = map((0.4, 1.6, 0.4)) do value
            overrides = Dict("R.a" => [value, 1.0])
            run = MP.serve_run!(handed, overrides)
            reference = MP.serve_run!(unhanded, overrides)
            @test run.retcode == reference.retcode == "Success"
            @test reinterpret(UInt64, run.u) == reinterpret(UInt64, reference.u)
            return copy(run.u)
        end
        @test results[1] != results[2]
        @test results[1] == results[3]
    end

    # An implicit leaf differentiates its right-hand side: it does not read.
    rc = run_config("handed")
    rc["schedule"]["sequence"][3]["alg"] = "Rosenbrock23"
    imp = planned(rc)
    readers = JSON.parsefile(joinpath(imp, "plan.json"))["handed"][1]["readers"]
    @test haskey(readers, "derived/dy.rhs.esm") && haskey(readers, "derived/hold.map.esm")
    @test !haskey(readers, "derived/dz.rhs.esm")
    rc["passes"] = Dict("handed_observeds" => false)
    @test outputs(imp) == outputs(planned(rc))

    # A derivative built after the substitution is refused at load. (The
    # document hashes are the plan's, so the edit is a stale plan unless
    # the hash is updated too.)
    bad = copied(on)
    # (The split Jacobian, D257, when the plan has one: the document the
    # runtime builds the operator's Jacobian from.)
    jname = first(filter(n -> isfile(joinpath(bad, "derived", n)), ["dy.split_jacobian.esm", "dy.jacobian.esm"]))
    jp = joinpath(bad, "derived", jname)
    rewrite(jp) do jd
        r = jd["models"]["R"]
        r["variables"]["q"] = Dict("type" => "unknown", "default" => 0.0)
        i = findfirst(e -> e["lhs"] == "R.q", r["equations"])
        r["equations"][i] = Dict("lhs" => Dict("op" => "D", "args" => ["R.q"], "wrt" => "t"), "rhs" => 0.0)
        jd
    end
    rewrite(joinpath(bad, "plan.json")) do pj
        pj["derived"]["derived/$jname"]["sha256"] = bytes2hex(MP.sha256(read(jp)))
        pj
    end
    e = load_error(bad)
    @test occursin(jname, e) && occursin("after the substitution", e)

    # An operator with no held inputs whose right-hand side has an `ifelse`:
    # a leaf with a `dt` locates no surface, so it is a reader; an adaptive
    # leaf locates them from the right-hand side as written, so its operator
    # is not, nor is one that a fixed-step leaf advances and an adaptive leaf
    # holds `frozen`.
    function switch_y!(eqs, y)
        e = eqs[findfirst(e -> e["lhs"] isa AbstractDict && e["lhs"]["op"] == "D" && e["lhs"]["args"][1] == y, eqs)]
        e["rhs"] = Dict("op" => "ifelse", "args" => Any[Dict("op" => ">", "args" => Any[y, 0.5]), e["rhs"], 0.0])
        return eqs
    end
    sw(m) = (switch_y!(m["models"]["Y"]["equations"], "y"); m)
    readers_of(dir) = JSON.parsefile(joinpath(dir, "plan.json"))["handed"][1]["readers"]
    adaptive_leaf(op) = Dict{String, Any}("leaf" => op, "alg" => "Tsit5", "control" => Dict("reltol" => 1.0e-8, "abstol" => 1.0e-10))

    @testset "frozen hold mode is not an adaptive operator" begin
        schedule = Dict(
            "sequence" => Any[
                Dict("leaf" => "tendency", "dt" => "step"),
                Dict("leaf" => "flow", "frozen" => [Dict("every" => "radiation", "period" => 600, "hold" => "tendency")]),
            ]
        )
        @test MP.adaptive_operators(schedule) == Set(["flow", "radiation"])
    end

    @testset "adaptive comparison sets the shared surface zero side" begin
        rc = run_config("unhanded")
        rc["schedule"]["sequence"][3] = adaptive_leaf("dz")
        function shared_surface(m)
            # At the initial z, fixed dy takes the negative side, adaptive dz
            # takes the positive side and advances z at unit speed (§16.1).
            for (component, op, z) in (("Y", ">", "Z.z"), ("Z", ">=", "z"))
                condition = Dict("op" => op, "args" => Any[z, 0.2])
                m["models"][component]["equations"][1]["rhs"] = Dict("op" => "ifelse", "args" => Any[condition, 1.0, 0.0])
            end
            return m
        end
        run, pp = MP.build_plan_run(planned(rc; edit = shared_surface))
        @test isempty(MP.switch_zero_sides(pp.prob.operators["dy"]))
        @test MP.switch_zero_sides(pp.prob.operators["dz"]) == [1 => 1]
        z = only(MP.state_dofs(pp.layout, ["Z.z"]))
        MP.forward!(run)
        @test run.retcode == "Success"
        @test length(run.outputs) > 1
        for (t, u) in run.outputs
            @test u[z] ≈ 0.2 + t atol = 1.0e-12
        end
    end

    fixed, fixed_frozen, adaptive, frozen = (run_config("handed") for _ in 1:4)
    fixed_frozen["schedule"]["sequence"][3]["frozen"] = ["dy"]
    adaptive["schedule"]["sequence"][2] = adaptive_leaf("dy")
    frozen["schedule"]["sequence"][3] = merge(adaptive_leaf("dz"), Dict("frozen" => ["dy"]))
    for (rc, reads) in ((fixed, true), (fixed_frozen, true), (adaptive, false), (frozen, false))
        swon = planned(rc; edit = sw)
        # Nothing is handed on for the one reader left when dz holds dy
        # frozen and dy is none.
        spans = get(JSON.parsefile(joinpath(swon, "plan.json")), "handed", [])
        @test isempty(spans) == (rc === frozen)
        readers = isempty(spans) ? nothing : readers_of(swon)
        if readers !== nothing
            @test haskey(readers, "derived/dy.rhs.esm") == reads
            # A leaf with frozen operators has no reader documents (§6.14).
            @test haskey(readers, "derived/dz.rhs.esm") == !haskey(rc["schedule"]["sequence"][3], "frozen")
            @test haskey(readers, "derived/hold.map.esm")
        end
        rcoff = merge(rc, Dict("passes" => Dict("handed_observeds" => false)))
        @test outputs(swon) == outputs(planned(rcoff; edit = sw))
    end
    # A plan whose reader has switching surfaces an adaptive leaf locates is
    # refused.
    bad = planned(adaptive)
    @test haskey(readers_of(bad), "derived/dy.rhs.esm")
    rp = joinpath(bad, "derived", "dy.rhs.esm")
    rewrite(rd -> (switch_y!(rd["models"]["Y"]["equations"], "Y.y"); rd), rp)
    rewrite(joinpath(bad, "plan.json")) do pj
        pj["derived"]["derived/dy.rhs.esm"]["sha256"] = bytes2hex(MP.sha256(read(rp)))
        pj
    end
    e = load_error(bad)
    @test occursin("dy.rhs.esm", e) && occursin("located switching surfaces", e)

    # A document evaluated outside a span does not read its values: the
    # map runs first and last, and at child 0 the span from child 2 is not
    # open.
    rc = run_config("handed")
    pushfirst!(rc["schedule"]["sequence"], deepcopy(rc["schedule"]["sequence"][4]))
    twice = planned(rc)
    h = JSON.parsefile(joinpath(twice, "plan.json"))["handed"]
    @test length(h) == 1 && h[1]["from"] == 2
    @test !haskey(h[1]["readers"], "derived/hold.map.esm")
    @test haskey(h[1]["readers"], "derived/dy.rhs.esm") && haskey(h[1]["readers"], "derived/dz.rhs.esm")
    rc["passes"] = Dict("handed_observeds" => false)
    @test outputs(twice) == outputs(planned(rc))

    @testset "limit shared with the macro controller" begin
        rc = run_config("handed")
        rc["step"] = Dict("limits" => ["R.q"])
        dy = rc["schedule"]["sequence"][2]
        rc["schedule"]["sequence"][2] = Dict("subcycle" => Dict("sequence" => [dy]), "limits" => ["R.q"])
        shared = planned(rc)
        spans = JSON.parsefile(joinpath(shared, "plan.json"))["handed"]
        @test all(h -> !haskey(h["readers"], "derived/R.q.limit.esm"), spans)
        rc["passes"] = Dict("handed_observeds" => false)
        @test outputs(shared) == outputs(planned(rc))
    end

    @testset "map used in split-explicit stages" begin
        rc = run_config("handed")
        seq = rc["schedule"]["sequence"]
        deleteat!(seq, [1, 3]) # dx and dz advance in the split node.
        push!(
            seq, Dict(
                "split_explicit" => Dict(
                    "slow" => "dx", "fast" => ["dz"], "alg" => "WRF_RK3", "substeps" => 2, "stage_map" => ["hold"],
                )
            )
        )
        stage = planned(rc)
        @test !haskey(JSON.parsefile(joinpath(stage, "plan.json")), "handed")
        rc["passes"] = Dict("handed_observeds" => false)
        @test outputs(stage) == outputs(planned(rc))
    end

    # A listed state the document does not declare.
    bad = copied(on)
    rewrite(joinpath(bad, "plan.json")) do pj
        pj["handed"][1]["readers"]["derived/dx.rhs.esm"] = Dict("R.q" => "R.p")
        pj
    end
    e = load_error(bad)
    @test occursin("dx.rhs.esm", e) && occursin("declares no state R.q", e)
    # A reader the plan does not list: it declares a state the model lacks.
    bad = copied(on)
    rewrite(joinpath(bad, "plan.json")) do pj
        delete!(pj["handed"][1]["readers"], "derived/dy.rhs.esm")
        pj
    end
    @test load_error(bad) != "loaded"
    # A span of a sequence the schedule does not have.
    bad = copied(on)
    rewrite(joinpath(bad, "plan.json")) do pj
        pj["handed"][1]["node"] = "nowhere"
        pj
    end
    @test occursin("nowhere", load_error(bad))

    # Identity is the definition, not the name (as the Rust planner's
    # handed::tests::identity_is_the_definition_not_the_name).
    m = MP.plan_model(MP.read_inputs(joinpath(fx, "handed.run.json")))
    doc(eqs) = Dict{String, Any}("models" => Dict{String, Any}("R" => Dict{String, Any}("variables" => Dict{String, Any}(), "equations" => eqs)))
    exp_x(k) = Dict("op" => "*", "args" => Any[k, Dict("op" => "exp", "args" => Any[Dict("op" => "-", "args" => Any["X.x"])])])
    twice(x) = Dict("op" => "*", "args" => Any[2.0, x])
    id(d, o) = MP._handed_parse(m, Set{String}(), d).observeds[o].id
    a = doc(Any[Dict("lhs" => "R.q", "rhs" => exp_x(1.0)), Dict("lhs" => "R.q2", "rhs" => twice("R.q"))])
    b = doc(Any[Dict("lhs" => "R.q", "rhs" => exp_x(3.0)), Dict("lhs" => "R.q2", "rhs" => twice("R.q"))])
    c = doc(Any[Dict("lhs" => "R.p", "rhs" => exp_x(1.0)), Dict("lhs" => "R.r", "rhs" => twice("R.p"))])
    d = doc(Any[Dict("lhs" => "R.q2", "rhs" => twice("R.q"))])
    @test id(a, "R.q") != id(b, "R.q")
    @test id(a, "R.q2") != id(b, "R.q2")
    @test id(a, "R.q") == id(c, "R.p")
    @test id(a, "R.q2") == id(c, "R.r")
    @test id(a, "R.q2") != id(d, "R.q2")
    e = doc(
        Any[
            Dict("lhs" => "R.c", "rhs" => Dict("op" => "*", "args" => Any[0.5, "R.a"])),
            Dict("lhs" => "R.q", "rhs" => Dict("op" => "*", "args" => Any["R.c", Dict("op" => "exp", "args" => Any["X.x"])])),
            Dict("lhs" => "R.q2", "rhs" => twice("t")),
            Dict("lhs" => "R.r", "rhs" => Dict("op" => "*", "args" => Any["R.q2", "X.x"])),
        ]
    )
    pe = MP._handed_parse(m, Set{String}(), e)
    @test !pe.observeds["R.c"].handable && pe.observeds["R.q"].handable && !pe.observeds["R.r"].handable
    pa = MP._handed_parse(m, Set{String}(), a)
    @test pa.observeds["R.q"].handable && pa.observeds["R.q"].states == Set(["X.x"])

    # Two leaves share q with a third leaf after the solve. The solve
    # evaluates its own q in the residual and snap predicate while that
    # span is open. Cell 3 stops early and cell 2 snaps at the cells still
    # taking passes (D190).
    @testset "a relaxation at cells never reads handed values" begin
        cell(e) = Dict("op" => "faq", "output_idx" => ["i"], "args" => Any[], "ranges" => Dict("i" => Dict("from" => "cell")), "expr" => e)
        ix(x) = Dict("op" => "index", "args" => Any[x, "i"])
        op(o, args...) = Dict("op" => o, "args" => Any[args...])
        rfx = joinpath(PFIX, "box_relax")
        rm_ = JSON.parsefile(joinpath(rfx, "model.esm"))
        salt = rm_["models"]["Salt"]
        salt["variables"]["E0"]["default"] = [0.0, 0.8, 0.0]
        for (x, d) in (("X", 1.0), ("Y", 2.0), ("C", 0.0))
            salt["variables"][x] = Dict("type" => "unknown", "shape" => ["cell"], "default" => d)
        end
        salt["variables"]["q"] = Dict("type" => "unknown", "shape" => ["cell"])
        eqs = salt["equations"]
        @test eqs[2]["lhs"] == "S"
        eqs[2]["rhs"]["expr"]["args"][2] = ix("q")
        denominator_args = eqs[7]["lhs"]["expr"]["args"][2]["args"]
        @test denominator_args[2] == ix("K")
        denominator_args[2] = ix("q")
        under = eqs[5]["rhs"]["expr"]["args"][1]["args"][3]["args"][2]
        @test under["args"][2] == ix("T")
        under["args"][2] = ix("q")
        push!(eqs, Dict("lhs" => "q", "rhs" => cell(op("*", ix("K"), op("+", 1.0, ix("C"))))))
        for (x, k) in (("X", -0.5), ("Y", -0.25))
            push!(eqs, Dict("lhs" => cell(Dict("op" => "D", "args" => Any[ix(x)], "wrt" => "t")), "rhs" => cell(op("*", k, ix("q"), ix(x)))))
        end
        push!(eqs, Dict("lhs" => cell(Dict("op" => "D", "args" => Any[ix("C")], "wrt" => "t")), "rhs" => cell(op("*", 0.1, ix("q")))))
        solve = JSON.parsefile(joinpath(rfx, "relax.run.json"))["schedule"]
        solve["method"]["relax"]["group"] = ["cell"]
        leaf(o) = Dict("leaf" => o, "alg" => "ForwardEuler", "dt" => "step", "control" => Dict("dt_scope" => "global"))
        # By default the solve's own `q` is in its operator's invariant document
        # (spec/plan.md §6.13), which the residual reads; without that pass the residual
        # defines it.
        by_default, without = map((true, false)) do invariants
            plans = map((true, false)) do on
                rc = Dict(
                    "esm_integrator" => "0.1.0", "model" => "model.esm",
                    "operators" => Dict(
                        "salt" => Dict("select" => Dict("variables" => ["Salt.E"])),
                        "dx" => Dict("select" => Dict("variables" => ["Salt.X"])),
                        "dy" => Dict("select" => Dict("variables" => ["Salt.Y"])),
                        "dc" => Dict("select" => Dict("variables" => ["Salt.C"], "terms" => ["Salt"])),
                    ),
                    "step" => Dict("dt" => 1),
                    "schedule" => Dict("sequence" => Any[leaf("dx"), leaf("dy"), solve, leaf("dc")]),
                    "passes" => invariants ? Dict("handed_observeds" => on) : Dict("handed_observeds" => on, "solve_invariants" => false),
                )
                dir = mktempdir()
                write(joinpath(dir, "model.esm"), JSON.json(rm_))
                write(joinpath(dir, "case.run.json"), JSON.json(rc))
                out = joinpath(dir, "plan")
                MP.write_plan(MP.plan(joinpath(dir, "case.run.json"); backend), out)
                out
            end
            p = JSON.parsefile(joinpath(plans[1], "plan.json"))
            @test p["operators"]["salt"]["frozen_gives_residual"] == true
            span = only(p["handed"])
            # The solve is child 2 (zero-based), between the first and last readers.
            @test (span["node"], span["from"], span["to"]) == ("root", 0, 3)
            @test span["readers"] == Dict("derived/$o.rhs.esm" => Dict("Salt.q" => "Salt.q") for o in ("dx", "dy", "dc"))
            equations(d) = JSON.parsefile(joinpath(plans[1], "derived", d))["models"]["Salt"]["equations"]
            defines(d) = any(e -> e["lhs"] == "Salt.q", equations(d))
            if invariants
                # The residual reads it as a state that its invariant document fills.
                @test "Salt.q" in p["operators"]["salt"]["invariant"]
                @test defines("salt.invariant.esm") && !defines("salt.residual.esm")
                @test any(e -> e["lhs"] == Dict("op" => "D", "args" => Any["Salt.q"], "wrt" => "t"), equations("salt.residual.esm"))
            else
                @test !haskey(p["operators"]["salt"], "invariant")
                @test defines("salt.residual.esm")
            end
            was_enabled = profile_enabled()
            profile_reset!()
            profile_enable!()
            a = try
                outputs(plans[1])
            finally
                profile_enable!(was_enabled)
            end
            @test any(profile_report()["documents"]) do d
                d["document"] == "salt.frozen_residual" && d["at"] == "cells" && d["evaluations"] > 0
            end
            b = outputs(plans[2])
            @test a == b
            @test all(reinterpret(UInt64, x[2]) == reinterpret(UInt64, y[2]) for (x, y) in zip(a, b))
            a
        end
        @test by_default == without
    end
end
