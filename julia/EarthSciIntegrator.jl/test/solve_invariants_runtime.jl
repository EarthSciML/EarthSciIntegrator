# The solve-invariant observeds (spec/plan.md §6.13, spec/operator-interface.md
# §8.8, D251): a plan whose solve reads observeds that read none of its
# unknowns gives the bits of the same plan without the pass, also when a
# recovery that scales a parameter fires, and evaluates the invariant document
# once per invocation. The Rust counterpart is
# rust/earthsci-integrator/tests/solve_invariants_runtime.rs.

using EarthSciIntegrator
import JSON
using Test
@isdefined(REPO) || include("paths.jl")

@testset "solve-invariant observeds (D251, D269)" begin
    MP = EarthSciIntegrator
    faq(expr) = Dict("op" => "faq", "output_idx" => ["i"], "args" => Any[], "ranges" => Dict("i" => Dict("from" => "k")), "expr" => expr)
    ix(x) = Dict("op" => "index", "args" => Any[x, "i"])
    op(o, args...) = Dict("op" => o, "args" => Any[args...])
    model = Dict(
        "esm" => "2.1.0", "metadata" => Dict("name" => "solve_invariants"),
        "index_sets" => Dict("k" => Dict("kind" => "interval", "size" => 4)),
        "models" => Dict(
            "Box" => Dict(
                "variables" => Dict(
                    "x" => Dict("type" => "unknown", "shape" => ["k"], "default" => 0.5),
                    "z" => Dict("type" => "unknown", "shape" => ["k"], "default" => 0.5),
                    "c" => Dict("type" => "parameter", "default" => 1.25),
                    "cap" => Dict("type" => "parameter", "default" => 1.0),
                    "b" => Dict("type" => "parameter", "shape" => ["k"], "default" => [1.0, 2.0, 3.0, 4.0]),
                    "q" => Dict("type" => "unknown", "shape" => ["k"]),
                    "s" => Dict("type" => "unknown", "shape" => ["k"])
                ),
                "equations" => Any[
                    Dict("lhs" => faq(Dict("op" => "D", "args" => Any[ix("x")], "wrt" => "t")), "rhs" => faq(op("*", -0.5, ix("x")))),
                    Dict("lhs" => "q", "rhs" => faq(op("*", op("exp", ix("x")), "c"))),
                    Dict("lhs" => "s", "rhs" => faq(op("*", "cap", op("+", 1.0, ix("x"))))),
                    Dict(
                        "lhs" => faq(op("-", op("+", op("*", ix("q"), ix("z")), op("^", ix("z"), 3)), op("*", ix("s"), ix("b")))),
                        "rhs" => 0.0
                    ),
                ]
            )
        ),
        "solver" => Dict("time_span" => Dict("start" => 0, "end" => 1))
    )
    config(method) = Dict(
        "esm_integrator" => "0.1.0", "model" => "model.esm",
        "operators" => Dict("eq" => Dict("select" => Dict("variables" => ["Box.z"]))),
        "step" => Dict("dt" => 0.25),
        "schedule" => Dict(
            "sequence" => Any[
                Dict("leaf" => "default_pointwise", "alg" => "ForwardEuler", "dt" => "step"),
                Dict("solve" => "eq", "unknowns" => ["Box.z"], "method" => method),
            ]
        )
    )
    function both(cfg, doc = model; switches = (true, false), operator = "eq")
        return map(switches) do on
            dir = mktempdir()
            write(joinpath(dir, "model.esm"), JSON.json(doc))
            c = deepcopy(cfg)
            on === nothing || (c["passes"] = merge(get(c, "passes", Dict()), Dict("solve_invariants" => on)))
            write(joinpath(dir, "case.run.json"), JSON.json(c))
            out = joinpath(dir, "plan")
            MP.write_plan(MP.plan(joinpath(dir, "case.run.json")), out)
            run, pp = MP.build_plan_run(out; model = joinpath(dir, "model.esm"), threads = 2)
            MP.forward!(run; history = true)
            invs = [inv for inv in values(something(pp.invariants, Dict()))]
            for inv in invs
                d = inv.F.resid
                @test d.threads == (applicable(MP.EarthSciAST.rhs_workspace, d.prog, 2) ? min(2, Threads.nthreads()) : 1)
            end
            (get(JSON.parsefile(joinpath(out, "plan.json"))["operators"][operator], "invariant", nothing), run, sum((i.evaluations for i in invs); init = 0))
        end
    end
    solves(run) = [r for r in run.tape.records if r isa MP.SolveRecord]
    recovers(run) = [r.recover for r in solves(run)]
    roots(run) = [r.z for r in solves(run)]
    # The pass is on when the run config leaves its switch out (spec/run-config.md §7.6).
    (k1, r1, n1), (k0, r0, n0), (kd, rd, nd) = both(
        config(Dict("newton" => Dict(), "converged" => Dict("residual" => 1.0e-13), "maxiter" => 50));
        switches = (true, false, nothing)
    )
    @test k1 == ["Box.q", "Box.s"] && k0 === nothing
    @test r1.outputs == r0.outputs
    @test length(recovers(r1)) == 4 && n1 == 4 && n0 == 0
    @test kd == k1 && rd.outputs == r1.outputs && nd == n1
    (k1, r1, _), (k0, r0, _) = both(
        config(
            Dict(
                "ptc" => Dict("dt0" => 1.0e-6), "converged" => Dict("residual" => 1.0e-13), "maxiter" => 2,
                "recover" => Any[
                    Dict("scale_param" => "Box.cap", "by" => 1.5, "max" => 1),
                    Dict("method" => Dict("newton" => Dict(), "linesearch" => "backtracking", "maxiter" => 50)),
                ]
            )
        )
    )
    @test k1 == ["Box.q"]
    @test any(r -> "method" in r, recovers(r1))
    @test recovers(r1) == recovers(r0)
    @test r1.outputs == r0.outputs

    # D280: with the pass of kept observeds off, an observed of parameters is
    # invariant, and one the residual reads as a join key or as a subscript
    # under a join keeps its definition there. `V.flux` reads `V.cap`, which a
    # recovery scales, so it is not itself invariant. The Rust counterpart is
    # `build_time_reads_are_not_invariant`.
    @testset "build-time reads are not invariant" begin
        doc = JSON.parsefile(joinpath(PFIX, "kept_observeds", "build_time.esm"))
        at(x) = Dict("op" => "index", "args" => Any[x, "j"])
        V = doc["models"]["V"]
        V["variables"]["cap"] = Dict("type" => "parameter", "default" => 1.0)
        source = V["equations"][1]["rhs"]
        source["expr"] = op("*", "cap", source["expr"])
        V["equations"][3] = Dict(
            "lhs" => Dict(
                "op" => "faq", "args" => Any[], "output_idx" => ["j"], "ranges" => Dict("j" => Dict("from" => "tgt")),
                "expr" => op("-", op("+", op("*", at("Grid.rate"), at("v")), op("^", at("v"), 3)), at("flux"))
            ),
            "rhs" => 0.0
        )
        cfg = Dict(
            "esm_integrator" => "0.1.0", "model" => "model.esm",
            "passes" => Dict("kept_observeds" => false),
            "operators" => Dict("du" => Dict("select" => Dict("components" => "U")), "eq" => Dict("select" => Dict("variables" => ["V.v"]))),
            "step" => Dict("dt" => 0.25),
            "schedule" => Dict(
                "sequence" => Any[
                    Dict("leaf" => "du", "alg" => "ForwardEuler", "dt" => "step", "control" => Dict("dt_scope" => "global")),
                    Dict(
                        "solve" => "eq", "unknowns" => ["V.v"],
                        "method" => Dict(
                            "newton" => Dict(), "converged" => Dict("residual" => 1.0e-12), "maxiter" => 50,
                            "recover" => Any[Dict("scale_param" => "V.cap", "by" => 0.5, "max" => 1)]
                        )
                    ),
                ]
            )
        )
        (i1, b1, _), (i0, b0, _) = both(cfg, doc)
        @test i1 == ["Grid.factor", "Grid.rate", "Grid.raw"] && i0 === nothing
        @test b1.outputs == b0.outputs
        @test length(b1.outputs) > 1
    end

    @testset "invariant reads served array overrides" begin
        served = deepcopy(model)
        equations = served["models"]["Box"]["equations"]
        equations[2]["rhs"] = faq(op("+", ix("x"), ix("b")))
        equations[4] = Dict("lhs" => faq(op("-", ix("z"), ix("q"))), "rhs" => 0.0)
        mktempdir() do dir
            write(joinpath(dir, "model.esm"), JSON.json(served))
            cfg = config(Dict("newton" => Dict()))
            cfg["passes"] = Dict("solve_invariants" => true)
            rc = joinpath(dir, "case.run.json")
            write(rc, JSON.json(cfg))
            out = joinpath(dir, "plan")
            MP.write_plan(MP.plan(rc), out)
            server = MP.PlanServer(out)
            @test haskey(server.pp.arrays, "Box.b")
            @test only(values(server.pp.invariants)).names == ["Box.q"]
            x = MP.layout_dofs(server.pp, ["Box.x"])
            z = MP.layout_dofs(server.pp, ["Box.z"])
            for b in ([1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0])
                run = MP.serve_run!(server, Dict("Box.b" => b))
                @test run.u[z] ≈ run.u[x] + b
            end
            @test only(values(server.pp.invariants)).evaluations == 8
        end
    end

    @testset "grouped invariants only produce at cells" begin
        cfg = config(Dict("newton" => Dict()))
        seq = cfg["schedule"]["sequence"]
        seq[2] = Dict("subcycle" => seq[2], "group" => ["k"], "limits" => [Dict("max" => 0.25)])
        # Two sizes check evaluation counts for the cell-local path. A single
        # multi-cell grid is enough to make q[1] nonlocal.
        for (n, local_read) in ((4, true), (8, true), (4, false))
            grouped = deepcopy(model)
            grouped["index_sets"]["k"]["size"] = n
            box = grouped["models"]["Box"]
            box["variables"]["b"]["default"] = ones(n)
            q = local_read ? ix("q") : op("index", "q", 1)
            box["equations"][4] = Dict("lhs" => faq(op("-", ix("z"), q)), "rhs" => 0.0)
            MP.profile_reset!()
            MP.profile_enable!()
            (k, run, _), (_, baseline, _) = try
                both(cfg, grouped)
            finally
                MP.profile_enable!(false)
            end
            cells = sum(
                (
                    d["at"] == "domain" ? n * d["evaluations"] : d["served"]
                        for d in MP.profile_report()["documents"] if d["document"] == "eq.invariant"
                ); init = 0
            )
            @test cells == (local_read ? 4 * n : 0)
            @test k == (local_read ? ["Box.q"] : nothing)
            @test !isempty(roots(run)) && roots(run) == roots(baseline)
            @test run.outputs == baseline.outputs
        end
    end

    @testset "cell relaxation reads invariant states" begin
        fixture = joinpath(CONF, "plans", "fixtures", "box_relax")
        doc = JSON.parsefile(joinpath(fixture, "model.esm"))
        cfg = JSON.parsefile(joinpath(fixture, "relax.run.json"))
        delete!(cfg, "description")
        cfg["schedule"]["method"]["relax"]["group"] = ["cell"]
        salt = doc["models"]["Salt"]
        salt["variables"]["Kt"] = Dict("type" => "unknown", "shape" => ["cell"])
        salt["variables"]["E0"]["default"] = [6.0, 0.011, 0.0]
        salt["equations"][2]["rhs"]["expr"]["args"][2] = ix("Kt")
        kt = Dict(
            "op" => "faq", "output_idx" => ["i"], "args" => Any[],
            "ranges" => Dict("i" => Dict("from" => "cell")), "expr" => op("*", ix("K"), op("+", 1.0, op("*", 0.001, "t")))
        )
        push!(salt["equations"], Dict("lhs" => "Kt", "rhs" => kt))
        MP.profile_reset!()
        MP.profile_enable!()
        (k, run, _), (_, baseline, _) = try
            both(cfg, doc; operator = "salt")
        finally
            MP.profile_enable!(false)
        end
        @test k == ["Salt.Kt"]
        @test any(d -> d["document"] == "salt.frozen_residual" && d["at"] == "cells", MP.profile_report()["documents"])
        @test roots(run) == roots(baseline)
        @test run.u == baseline.u
    end

    @testset "a definition reading another cell is not invariant in a group (D269)" begin
        other = deepcopy(model)
        other["models"]["Box"]["equations"][2] =
            Dict("lhs" => "q", "rhs" => faq(op("*", op("exp", op("index", "x", 1)), ix("x"), "c")))
        method = Dict("newton" => Dict(), "converged" => Dict("residual" => 1.0e-13), "maxiter" => 50)
        (k, run, _), (_, baseline, _) = both(config(method), other)
        @test k == ["Box.q", "Box.s"] && run.outputs == baseline.outputs
        cfg = config(method)
        seq = cfg["schedule"]["sequence"]
        seq[2] = Dict("subcycle" => seq[2], "group" => ["k"], "limits" => [Dict("max" => 0.25)])
        (k, run, _), (_, baseline, _) = both(cfg, other)
        @test k === nothing && run.outputs == baseline.outputs
    end

    # `s` reads another cell itself beside `p`, which reads its own; `q` reads
    # another cell through `r`. Only `p` passes the test, and nothing is held,
    # because a residual that reads another cell has no program at cells. Of a
    # model with many more observeds only those the residual document defines
    # are asked about.
    @testset "a definition reading another cell through a second is not invariant in a group" begin
        below = deepcopy(model)
        box = below["models"]["Box"]
        array = Dict("type" => "unknown", "shape" => ["k"])
        for name in ("p", "r")
            box["variables"][name] = array
        end
        first_x = op("index", "x", 1)
        box["equations"][2]["rhs"] = faq(op("+", "c", ix("r")))
        box["equations"][3]["rhs"] = faq(op("*", first_x, ix("p")))
        push!(box["equations"], Dict("lhs" => "p", "rhs" => faq(op("*", "c", ix("x")))))
        push!(box["equations"], Dict("lhs" => "r", "rhs" => faq(op("*", first_x, ix("x")))))
        method = Dict("newton" => Dict(), "converged" => Dict("residual" => 1.0e-13), "maxiter" => 50)
        (k, run, _), (_, baseline, _) = both(config(method), below)
        @test k == ["Box.q", "Box.s"] && run.outputs == baseline.outputs
        cfg = config(method)
        seq = cfg["schedule"]["sequence"]
        seq[2] = Dict("subcycle" => seq[2], "group" => ["k"], "limits" => [Dict("max" => 0.25)])
        (k, run, _), (_, baseline, _) = both(cfg, below)
        @test k === nothing && run.outputs == baseline.outputs
        unread = ["Air.o$(i)" for i in 1:50]
        below["models"]["Air"] = Dict(
            "variables" => Dict("a" => Dict("type" => "unknown", "shape" => ["k"], "default" => 1.0), ("o$(i)" => array for i in 1:50)...),
            "equations" => Any[
                Dict("lhs" => faq(Dict("op" => "D", "args" => Any[ix("a")], "wrt" => "t")), "rhs" => faq(op("*", -0.5, ix("a")))),
                (Dict("lhs" => "o$(i)", "rhs" => faq(op("exp", ix("a")))) for i in 1:50)...,
            ]
        )
        mktempdir() do dir
            write(joinpath(dir, "model.esm"), JSON.json(below))
            write(joinpath(dir, "case.run.json"), JSON.json(merge(cfg, Dict("passes" => Dict("solve_invariants" => false)))))
            MP.write_plan(MP.plan(joinpath(dir, "case.run.json")), joinpath(dir, "plan"))
            reader = JSON.parsefile(joinpath(dir, "plan", "derived", "eq.residual.esm"))
            own = ["Box.p", "Box.q", "Box.r", "Box.s"]
            asked = MP.invariant_defined([reader], Set{String}([own; unread]))
            @test asked == Set(own)
            m = MP.plan_context(MP.read_inputs(joinpath(dir, "case.run.json")), MP.DiffBackend()).model
            @test MP.invariant_local_to_groups(m, "eq", asked, Set(["k"])) == Set(["Box.p"])
        end
    end

    @testset "toy_subcycle_groups with invariant observeds (D269)" begin
        cell(e) = Dict("op" => "faq", "output_idx" => ["i"], "args" => Any[], "ranges" => Dict("i" => Dict("from" => "cell")), "expr" => e)
        toy = JSON.parsefile(joinpath(CONF, "toys", "subcycle_groups.esm"))
        box = toy["models"]["Box"]
        box["variables"]["r"] = Dict("type" => "unknown", "shape" => ["cell"])
        box["equations"][1]["lhs"]["expr"]["args"][2] = ix("r")
        push!(box["equations"], Dict("lhs" => "r", "rhs" => cell(op("*", ix("c"), op("+", 1.0, op("*", 0.01, "t"))))))
        for case in ("limits", "tolerance")
            cfg = JSON.parsefile(joinpath(CONF, "plans", "fixtures", "toy_subcycle_groups", "$case.run.json"))
            delete!(cfg, "description")
            cfg["model"] = "model.esm"
            (k, run, n), (_, baseline, _) = both(cfg, toy; operator = "alg")
            @test k == ["Box.r"]
            @test n > 0
            @test run.outputs == baseline.outputs
            @test run.u == baseline.u
        end
    end

    @testset "a snap at cells reads an invariant observed through the cut (D269)" begin
        cell(e) = Dict("op" => "faq", "output_idx" => ["i"], "args" => Any[], "ranges" => Dict("i" => Dict("from" => "cell")), "expr" => e)
        fx = joinpath(CONF, "plans", "fixtures", "box_relax")
        m = JSON.parsefile(joinpath(fx, "model.esm"))
        salt = m["models"]["Salt"]
        # Cell 1 starts at equilibrium. Cell 2 crosses the snap threshold
        # on the first pass and snaps on the next. Cell 3 is still iterating
        # and uses the capacity recomputed by the observeds-only cell kernel.
        salt["variables"]["E0"]["default"] = [6.0, 0.011, 0.0]
        salt["variables"]["Kt"] = Dict("type" => "unknown", "shape" => ["cell"])
        salt["variables"]["capacity"] = Dict("type" => "unknown", "shape" => ["cell"])
        under = salt["equations"][5]["rhs"]["expr"]["args"][1]["args"][3]["args"][2]
        @test under["args"][2] == Dict("op" => "index", "args" => Any["T", "i"])
        under["args"][2] = Dict("op" => "index", "args" => Any["Kt", "i"])
        push!(salt["equations"], Dict("lhs" => "Kt", "rhs" => cell(op("*", Dict("op" => "index", "args" => Any["T", "i"]), op("+", 1.0, op("*", 0.001, "t"))))))
        push!(salt["equations"], Dict("lhs" => "capacity", "rhs" => cell(op("*", ix("L"), op("-", 1.0, op("*", 0.01, ix("Kt")))))))
        cfg = JSON.parsefile(joinpath(fx, "relax.run.json"))
        delete!(cfg, "description")
        cfg["model"] = "model.esm"
        relax = cfg["schedule"]["method"]["relax"]
        relax["group"] = ["cell"]
        relax["capacity"]["Salt.E"] = "Salt.capacity"
        (k, run, n), (_, baseline, _) = both(cfg, m; operator = "salt")
        @test k == ["Salt.Kt"]
        @test n > 0
        @test run.root.cells !== nothing && run.root.cells.bcp !== nothing
        # Cell 2 snapped to its lower bound.
        @test run.u[2] == 0.0
        @test run.outputs == baseline.outputs
        @test run.u == baseline.u
    end

    @testset "regime_jump with a grouped tolerance solve (D269)" begin
        cell(e) = Dict("op" => "faq", "output_idx" => ["i"], "args" => Any[], "ranges" => Dict("i" => Dict("from" => "cell")), "expr" => e)
        toy = JSON.parsefile(joinpath(CONF, "toys", "regime_jump.esm"))
        box = toy["models"]["Box"]
        box["variables"]["y"] = Dict("type" => "unknown", "shape" => ["cell"], "default" => 0.5)
        box["variables"]["ky"] = Dict("type" => "unknown", "shape" => ["cell"])
        push!(box["equations"], Dict("lhs" => "ky", "rhs" => cell(op("*", ix("k"), op("+", 1.0, op("*", 0.01, "t"))))))
        push!(box["equations"], Dict("lhs" => cell(op("-", op("+", ix("y"), op("^", ix("y"), 3)), ix("ky"))), "rhs" => 0.0))
        cfg = Dict(
            "esm_integrator" => "0.1.0", "model" => "model.esm",
            "operators" => Dict(
                "dyn" => Dict("select" => Dict("variables" => ["Box.x", "Box.z"])),
                "alg" => Dict("select" => Dict("variables" => ["Box.y"])),
                "expel" => Dict("map" => Dict("Box.z" => "Box.z_kept")),
            ),
            "step" => Dict("dt" => 4),
            "schedule" => Dict(
                "sequence" => Any[
                    Dict(
                        "id" => "trials",
                        "subcycle" => Dict(
                            "sequence" => Any[
                                Dict(
                                    "id" => "y_solve", "solve" => "alg", "unknowns" => ["Box.y"],
                                    "method" => Dict("newton" => Dict(), "converged" => Dict("residual" => 1.0e-12), "maxiter" => 50)
                                ),
                                Dict("leaf" => "dyn", "alg" => "ROS2", "dt" => "step", "linsolve" => "dense_lu", "control" => Dict("dt_scope" => "global")),
                                Dict("map" => "expel"),
                            ]
                        ),
                        "group" => ["cell"], "after" => "y_solve", "limits" => [Dict("max" => 1.0)], "resolution" => "none",
                        "tolerance" => Dict("reltol" => 1.0e-4, "abstol" => 1.0e-8, "hold" => ["Box.poor"], "locate" => ["Box.poor"]),
                    ),
                ]
            )
        )
        (k, run, n), (_, baseline, _) = both(cfg, toy; operator = "alg")
        @test k == ["Box.ky"]
        @test n > 0
        @test run.outputs == baseline.outputs
        @test run.u == baseline.u
    end

    @testset "a plan with the former invariant source is refused (D269)" begin
        mktempdir() do dir
            write(joinpath(dir, "model.esm"), JSON.json(model))
            cfg = config(Dict("newton" => Dict(), "converged" => Dict("residual" => 1.0e-13), "maxiter" => 50))
            cfg["passes"] = Dict("solve_invariants" => true)
            write(joinpath(dir, "case.run.json"), JSON.json(cfg))
            out = joinpath(dir, "plan")
            MP.write_plan(MP.plan(joinpath(dir, "case.run.json")), out)
            MP.plan_problem(out; model = joinpath(dir, "model.esm"))
            # The residual as D251's planner wrote it, its hash the plan's.
            rel = "derived/eq.residual.esm"
            doc = JSON.parsefile(joinpath(out, rel))
            doc["data_sources"] = Dict(
                "esm_integrator_invariant" => Dict("kind" => "static", "source" => Dict("url_template" => "{esm_integrator_invariant}"))
            )
            bytes = JSON.json(doc)
            write(joinpath(out, rel), bytes)
            pj = JSON.parsefile(joinpath(out, "plan.json"))
            pj["derived"][rel]["sha256"] = bytes2hex(MP.sha256(bytes))
            write(joinpath(out, "plan.json"), JSON.json(pj))
            err = try
                MP.plan_problem(out; model = joinpath(dir, "model.esm"))
                nothing
            catch e
                e
            end
            @test err isa MP.ConfigError
            @test occursin("older planner", sprint(showerror, err)) && occursin("planned again", sprint(showerror, err))
        end
    end

    @testset "frozen replay of an invariant bound" begin
        fixture = joinpath(REPO, "tests", "conformance", "plans", "fixtures", "box_state_bound")
        bounded = JSON.parsefile(joinpath(fixture, "model.esm"))
        decay = only(e for e in bounded["models"]["Box"]["equations"] if e["lhs"] isa AbstractDict && get(e["lhs"], "op", nothing) == "D")
        decay["rhs"] = op("*", -0.5, "x")
        cfg = JSON.parsefile(joinpath(fixture, "state_bound.run.json"))
        (k, run, _), (_, baseline, _) = both(cfg, bounded; operator = "box")
        @test k == ["Box.zcap"]
        u = copy(run.u0)
        x = only(findall(==(1.0), u)) # Only x starts at one.
        u[x] = 2.0
        MP.with_tight_newton() do
            reference = first(MP.replay(baseline, u))
            @test 0.5 in reference
            @test first(MP.replay(run, u)) == reference
        end
    end

    @testset "invariant reads the current data epoch" begin
        toys = joinpath(REPO, "tests", "conformance", "toys")
        source = JSON.parsefile(joinpath(toys, "data_decay.esm"))
        fed = deepcopy(model)
        fed["domain"] = source["domain"]
        fed["data_sources"] = Dict("Rate" => source["data_sources"]["Rate"])
        rate = fed["data_sources"]["Rate"]["source"]
        rate["url_template"] = joinpath(toys, rate["url_template"])
        fed["index_sets"]["k"]["size"] = 3
        fed["solver"]["time_span"] = Dict("start" => 79200, "end" => 86400)
        box = fed["models"]["Box"]
        box["variables"] = Dict{String, Any}(box["variables"])
        for n in ("b", "c", "s", "cap")
            delete!(box["variables"], n)
        end
        field = source["models"]["Decay"]["variables"]["F_k"]
        field["shape"] = ["k"]
        box["variables"]["temperature"] = field
        box["equations"][1]["rhs"] = faq(op("*", -0.00005, ix("x")))
        box["equations"][2]["rhs"] = faq(op("+", ix("x"), op("*", 1000, ix("temperature"))))
        deleteat!(box["equations"], 3)
        box["equations"][3] = Dict("lhs" => faq(op("-", ix("z"), ix("q"))), "rhs" => 0.0)
        cfg = config(Dict("newton" => Dict()))
        cfg["step"] = Dict("dt" => 3600, "hit" => ["forcing_refresh"])
        (k, run, n), (_, baseline, _) = both(cfg, fed)
        @test k == ["Box.q"] && n == 2
        @test roots(run) == roots(baseline)
        @test length(unique(roots(run))) == 2
    end
end
