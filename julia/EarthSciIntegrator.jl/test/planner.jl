# The planner's passes (spec/plan.md): terms and selection, locality, the
# resolved settings, and the refusal fixtures. Most testsets give the passes
# hand-written bands and structures through a test backend, so that each
# checks one pass; planner_fixtures.jl plans every fixture with EarthSciASTDiff.

using EarthSciIntegrator: PlannerRefusal, PlannerStageError, BandEntry, jcs, Axes, PlanBackend, PendingBackend
import EarthSciAST

@isdefined(REPO) || include("paths.jl")

"""
    HandBackend(bands, structures, derived)

A test backend standing in for EarthSciASTDiff: term bands by
`(variable, contribution, summand)` (any other term falls back to
[`PendingBackend`](@ref)), operator structures by name, and the derived
documents and validation as given.
"""
struct HandBackend <: PlanBackend
    bands::Dict{Tuple{String, Int, Int}, Vector{BandEntry}}
    structures::Dict{String, Any}
    derived::Any
end
HandBackend(; bands = Dict{Tuple{String, Int, Int}, Vector{BandEntry}}(), structures = Dict{String, Any}(), derived = nothing) =
    HandBackend(bands, structures, derived)
EarthSciIntegrator.term_bands(b::HandBackend, ctx, t) =
    get(b.bands, (t.variable, t.contribution, t.summand), EarthSciIntegrator.term_bands(PendingBackend(), ctx, t))
EarthSciIntegrator.operator_structure(b::HandBackend, ctx, op) = get(b.structures, op.name, nothing)
EarthSciIntegrator.gershgorin_bound(::HandBackend, ctx, op) = nothing
EarthSciIntegrator.derived_and_validation(b::HandBackend, ctx, schedule = nothing) = b.derived

refusal(f) = try
    f(); nothing
catch e
    e isa PlannerRefusal ? (e.code, e.at) : rethrow()
end

@testset "planner passes" begin
    @testset "authored names of intermediates (run-config §2.1)" begin
        schedule(q, alone) = Dict{String, Any}(
            "sequence" => Any[
                Dict{String, Any}("split_explicit" => Dict{String, Any}("slow" => "A.q", (k => q for k in ("hold", "hold_first", "lag", "carry", "average", "step_start"))...)),
                Dict{String, Any}("every" => Dict{String, Any}("leaf" => Any["A.q"], "freeze" => q), "hold" => "tendency"),
                Dict{String, Any}("subcycle" => Dict{String, Any}("leaf" => "a"), "tolerance" => Dict{String, Any}("hold" => alone, "locate" => alone)),
            ]
        )
        config = Dict{String, Any}("schedule" => schedule(Any["B.w", "A.q", "A.C.y.q", "B.z"], Any["A.none", "A.q"]))
        instances = Dict("A.q" => ["A.C.x.q", "A.C.y.q"], "A.none" => String[])
        written = EarthSciIntegrator.name_instances!(config, instances)
        @test config["schedule"] == schedule(["B.w", "A.C.x.q", "A.C.y.q", "B.z"], ["A.none", "A.C.x.q", "A.C.y.q"])
        at(p) = refusal(() -> EarthSciIntegrator.at_written(() -> EarthSciIntegrator.refuse("freeze_invalid", p, ""), written))[2]
        list = "/schedule/sequence/0/split_explicit/step_start"
        @test at("$list/2") == "$list/1"
        @test at("$list/3") == "$list/3"
        @test at("/schedule/sequence/1") == "/schedule/sequence/1"
        @test at("/schedule/sequence/2/tolerance/hold/2") == "/schedule/sequence/2/tolerance/hold/1"
    end
    @testset "additive terms (§5.1.1)" begin
        E(x) = EarthSciAST.expression_from_json(x)
        S(e) = EarthSciAST.serialize_expression(e)
        a, b, c = "a", Dict("op" => "*", "args" => ["k", "b"]), "c"
        @test S.(EarthSciIntegrator.additive_terms(E(Dict("op" => "+", "args" => [a, b, c])))) == [a, b, c]
        @test S.(EarthSciIntegrator.additive_terms(E(Dict("op" => "-", "args" => [a, Dict("op" => "+", "args" => [b, c])])))) ==
            [a, Dict("op" => "-", "args" => [b]), Dict("op" => "-", "args" => [c])]
        @test S.(EarthSciIntegrator.additive_terms(E(Dict("op" => "-", "args" => [Dict("op" => "-", "args" => [a, b])])))) ==
            [Dict("op" => "-", "args" => [a]), Dict("op" => "-", "args" => [Dict("op" => "-", "args" => [b])])]
        @test S.(EarthSciIntegrator.additive_terms(E(Dict("op" => "*", "args" => [a, Dict("op" => "+", "args" => [b, c])])))) ==
            [Dict("op" => "*", "args" => [a, Dict("op" => "+", "args" => [b, c])])]
        # A three-argument `-` is "anything else".
        @test length(EarthSciIntegrator.additive_terms(E(Dict("op" => "-", "args" => [a, b, c])))) == 1
        # a - 0 keeps its second summand, -(0): an operation, not a literal (§5.1.1).
        @test S.(EarthSciIntegrator.additive_terms(E(Dict("op" => "-", "args" => [a, 0])))) == [a, Dict("op" => "-", "args" => [0])]
        @test !EarthSciIntegrator.is_zero_literal(EarthSciIntegrator.additive_terms(E(Dict("op" => "-", "args" => [a, 0])))[2])
        @test EarthSciIntegrator.is_zero_literal(E(0)) && EarthSciIntegrator.is_zero_literal(E(0.0)) && !EarthSciIntegrator.is_zero_literal(E(Dict("op" => "-", "args" => [0])))
    end

    @testset "operator class and radius (§5.2.4)" begin
        ax = Axes(["lon", "lat"], nothing)
        # Operators: the coarsest class; a stencil radius lists every horizontal axis.
        mk(loc, rad) = (
            t = EarthSciIntegrator.Term(
                "q", 0, 0, EarthSciAST.expression_from_json(0), EarthSciAST.TermOrigin[], "P", "P", false, 1,
                String[], loc, rad
            ); t
        )
        o = EarthSciIntegrator.PlanOperator(
            "o", [
                mk(:pointwise, nothing), mk(:stencil, Dict("lon" => (1, 0), "lat" => (0, 0))),
                mk(:stencil, Dict("lon" => (0, 2), "lat" => (0, 0))),
            ], nothing, "", nothing, nothing,
            String[], String[], nothing
        )
        EarthSciIntegrator.operator_locality!(o, ax)
        @test o.locality === :stencil && o.radius == Dict("lon" => (1, 2), "lat" => (0, 0))
        @test EarthSciIntegrator.locality_json(o) == Dict("class" => "stencil", "radius" => Dict("lon" => [1, 2], "lat" => [0, 0]))
        o2 = EarthSciIntegrator.PlanOperator("o2", [mk(:column, nothing), mk(:pointwise, nothing)], nothing, "", nothing, nothing, String[], String[], nothing)
        @test EarthSciIntegrator.operator_locality!(o2, ax).locality === :column && o2.radius === nothing
        o3 = EarthSciIntegrator.PlanOperator(
            "o3", [mk(:stencil, Dict("lon" => (1, 0), "lat" => (0, 0))), mk(:global, nothing)], nothing, "",
            nothing, nothing, String[], String[], nothing
        )
        @test EarthSciIntegrator.operator_locality!(o3, ax).locality === :global
        # Pending terms leave the operator pending.
        o4 = EarthSciIntegrator.PlanOperator("o4", [mk(nothing, nothing)], nothing, "", nothing, nothing, String[], String[], nothing)
        @test EarthSciIntegrator.operator_locality!(o4, ax).locality === nothing
        @test_throws PlannerStageError EarthSciIntegrator.need_locality(o4)
    end

    @testset "component selectors follow retained inline observeds" begin
        fixture = joinpath(CONF, "plans", "fixtures", "cross_component_term")
        run = JSON.parsefile(joinpath(fixture, "by-readers.run.json"))
        model = JSON.parsefile(joinpath(fixture, "model.esm"))
        # The denominator is retained as an observed, so Met is an indirect reader.
        run["inline"] = ["Join"]
        model["models"]["Join"] = Dict(
            "variables" => Dict("hcopy" => Dict("type" => "unknown")),
            "equations" => [Dict("lhs" => "hcopy", "rhs" => "Met.h")]
        )
        model["coupling"][1]["connector"]["equations"][1]["expression"]["args"][2] = "Join.hcopy"
        mktempdir() do dir
            write(joinpath(dir, "model.esm"), JSON.json(model))
            run_path = joinpath(dir, "by-readers.run.json")
            write(run_path, JSON.json(run))
            draft = EarthSciIntegrator.plan(run_path)
            @test draft.ctx.ops["deposition"].writes == ["Chem.NO"]
            @test draft.ctx.ops["scavenging"].writes == ["Chem.O3"]
        end
    end

    @testset "refusal fixtures" begin
        dir = joinpath(CONF, "plans", "refusals")
        expected = JSON.parsefile(joinpath(dir, "expected-codes.json"))
        listed = JSON.parsefile(joinpath(REPO, "spec", "planner-errors.json"))["codes"]
        codes = Set(c["code"] for c in listed)
        # `planners`, where present, lists the only planners that raise a
        # refusal; a fixture of a refusal Julia does not raise must plan.
        julias = Set(c["code"] for c in listed if "julia" in get(c, "planners", ["julia"]))
        @test "validation_time_band_model_failed" in julias && "axes_unresolved" in julias
        for name in sort!(collect(keys(expected)))
            want = expected[name]
            @test want["code"] in codes
            # With EarthSciASTDiff (the default backend): every refusal is decided.
            # `validate` (D188): a refusal of a check that runs only with
            # `validate = "full"` is planned without it.
            run = joinpath(dir, name, "run.json")
            validate = get(want, "validate", "structural")
            got = refusal(() -> EarthSciIntegrator.plan(run; validate))
            if validate != "structural"
                @test refusal(() -> EarthSciIntegrator.plan(run)) === nothing
            end
            if want["code"] in julias
                @test got == (want["code"], want["at"])
                got == (want["code"], want["at"]) || @info "refusal fixture $name" got want
            else
                @test got === nothing
            end
        end
        # Every code the planner raises is one spec/planner-errors.json lists.
        srcdir = joinpath(@__DIR__, "..", "src", "planner")
        src = join((read(joinpath(srcdir, f), String) for f in readdir(srcdir)), "\n")
        raised = Set(m.captures[1] for m in eachmatch(r"refuse\(\s*\"([a-z_]+)\"", src))
        @test !isempty(raised) && issubset(raised, codes)
    end

    @testset "validation override lasts one planning call" begin
        run = joinpath(CONF, "plans", "refusals", "validation-band-nonfinite", "run.json")
        failure = ("validation_band_model_failed", "/model")
        backend = EarthSciIntegrator.DiffBackend()
        @test refusal(() -> EarthSciIntegrator.plan(run; backend, validate = "full")) == failure
        @test refusal(() -> EarthSciIntegrator.plan(run; backend)) === nothing

        backend = EarthSciIntegrator.DiffBackend(; validate = "full")
        @test refusal(() -> EarthSciIntegrator.plan(run; backend, validate = "structural")) === nothing
        @test refusal(() -> EarthSciIntegrator.plan(run; backend)) == failure
    end

    @testset "cross_component_term by-label: the whole plan" begin
        # Structure, derived documents and validation are taken from the
        # hand-written plan, and every other byte must match it.
        dir = joinpath(PFIX, "cross_component_term")
        text = read(joinpath(dir, "by-label.expected-plan.json"), String)
        exp = JSON.parse(text)
        backend = HandBackend(
            structures = Dict{String, Any}(k => v["structure"] for (k, v) in exp["operators"]),
            derived = (exp["derived"], exp["validation"])
        )
        d = EarthSciIntegrator.plan(joinpath(dir, "by-label.run.json"); backend)
        @test EarthSciIntegrator.plan_json(d) == text
        # Without EarthSciASTDiff the plan stops where structure is needed (the
        # pointwise linsolve of the Rodas4 leaf reads structure.block).
        @test_throws PlannerStageError EarthSciIntegrator.plan(joinpath(dir, "by-label.run.json"); backend = PendingBackend())
    end

    @testset "cross_component_term by-owner" begin
        dir = joinpath(PFIX, "cross_component_term")
        blk(vars) = Dict{String, Any}("class" => "block_diagonal", "block" => Dict{String, Any}("vars" => vars))
        backend = HandBackend(
            structures = Dict{String, Any}(
                "chemistry" => blk(["Chem.NO", "Chem.O3"]),
                "deposition" => blk(["Chem.NO"]), "scavenging" => blk(["Chem.O3"])
            )
        )
        d = EarthSciIntegrator.plan(joinpath(dir, "by-owner.run.json"); backend)
        ops = d.ctx.ops
        @test sort(collect(keys(ops))) == ["chemistry", "deposition", "scavenging"]
        @test [(t.variable, t.contribution, t.summand, t.provenance) for t in ops["chemistry"].terms] ==
            [("Chem.O3", 0, 0, "Chem"), ("Chem.NO", 0, 0, "Chem"), ("Chem.NO", 0, 1, "Chem")]
        @test [t.owner for t in d.ctx.terms] == ["Chem", nothing, "Chem", "Chem", "Dep"]
        @test ops["deposition"].writes == ["Chem.NO"] && ops["deposition"].reads == ["Chem.NO", "Dep.kNO"]
        @test ops["scavenging"].writes == ["Chem.O3"] && ops["scavenging"].reads == ["Chem.O3", "Dep.vd", "Met.h"]
        @test ops["chemistry"].reads == ["Chem.NO", "Chem.O3", "Chem.k", "Chem.ratio"]
        @test all(==((:stiff, "run_config")), values(d.stiffness))
        # The run config writes a one-child sequence, which §7.1 keeps (expected.md).
        @test jcs(d.schedule) == jcs(JSON.parse("""{"id": "root", "sequence": [{"alg": "Rodas4", "control": {"abstol": 0.000001, "controller": "PI", "dt_scope": "global", "maxiters": 1000000, "reltol": 0.001}, "domain": {"check_stages": false, "on_violation": "reject"}, "id": "root.0", "jacobian": "symbolic", "leaf": ["chemistry", "deposition", "scavenging"], "linsolve": {"block_lu": {"pivot": true, "refine": 0}}}]}"""))
        @test d.partition == Dict("ranks" => [1, 1], "tiles" => [1, 1], "shards" => Dict("root.0" => 1))
        @test d.step == Dict("dt" => 60.0, "hit" => String[])
        @test d.ctx.time == (0.0, 600.0)
    end

    @testset "cross_component_term by-readers (D162)" begin
        dir = joinpath(PFIX, "cross_component_term")
        blk(vars) = Dict{String, Any}("class" => "block_diagonal", "block" => Dict{String, Any}("vars" => vars))
        backend = HandBackend(
            structures = Dict{String, Any}(
                "chemistry" => blk(["Chem.NO", "Chem.O3"]),
                "deposition" => blk(["Chem.NO"]), "scavenging" => blk(["Chem.O3"])
            )
        )
        d = EarthSciIntegrator.plan(joinpath(dir, "by-readers.run.json"); backend)
        ops = d.ctx.ops
        @test [t.owner for t in d.ctx.terms] == ["Chem", nothing, "Chem", "Chem", "Dep"]
        @test ops["deposition"].writes == ["Chem.NO"]
        @test ops["scavenging"].writes == ["Chem.O3"] && ops["scavenging"].reads == ["Chem.O3", "Dep.vd", "Met.h"]
    end

    @testset "toy_robertson rodas4" begin
        backend = HandBackend(structures = Dict{String, Any}("kinetics" => Dict{String, Any}("class" => "block_diagonal")))
        d = EarthSciIntegrator.plan(joinpath(PFIX, "toy_robertson", "rodas4.run.json"); backend)
        op = d.ctx.ops["kinetics"]
        @test [(t.variable, t.contribution, t.summand) for t in op.terms] ==
            [
            ("Kinetics.y1", 0, 0), ("Kinetics.y1", 0, 1), ("Kinetics.y2", 0, 0), ("Kinetics.y2", 0, 1),
            ("Kinetics.y2", 0, 2), ("Kinetics.y3", 0, 0),
        ]
        @test EarthSciAST.serialize_expression(op.terms[4].expr) ==
            Dict("op" => "-", "args" => [Dict("op" => "*", "args" => ["Kinetics.k3", "Kinetics.y2", "Kinetics.y3"])])
        @test op.reads == ["Kinetics.k1", "Kinetics.k2", "Kinetics.k3", "Kinetics.y1", "Kinetics.y2", "Kinetics.y3"]
        @test jcs(d.schedule) == jcs(JSON.parse("""{"alg": "Rodas4", "control": {"abstol": 1e-10, "controller": "PI", "dt_scope": "global", "maxiters": 1000000, "reltol": 0.000001}, "domain": {"check_stages": false, "on_violation": "reject"}, "id": "root", "jacobian": "symbolic", "leaf": ["kinetics"], "linsolve": {"dense_lu": {}}}"""))
        @test jcs(d.partition) == """{"ranks":[1,1],"shards":{"root":1},"tiles":[1,1]}"""
        @test jcs(d.step) == """{"dt":40,"hit":[]}"""
        @test jcs(d.precision) == """{"root":{"factors":"f64","jacobian":"f64","rhs":"f64","state":"f64","tables":"f64"}}"""
        @test d.ctx.time == (0.0, 40.0)
        @test EarthSciIntegrator.inputs_json(d.ctx.inputs)["model"]["path"] == "../../../toys/robertson.esm"
        @test EarthSciIntegrator.inputs_json(d.ctx.inputs)["run_config"]["path"] == "rodas4.run.json"
        # The caller's interval wins (§7.2).
        @test EarthSciIntegrator.plan(joinpath(PFIX, "toy_robertson", "rodas4.run.json"); backend, tspan = (5, 10)).ctx.time == (5.0, 10.0)
    end

    # Bands written from the fixtures' expected.md, standing in for EarthSciASTDiff.
    diag1(row, col; n) = BandEntry(row, col, [(1, n)], Union{String, Int}["i"], Any["i"])

    @testset "toy_advection_reaction strang" begin
        A = "Reaction.A"
        tbands = [
            BandEntry(A, A, [(2, 64)], Union{String, Int}["i"], Any["i"]),
            BandEntry(A, A, [(2, 64)], Union{String, Int}["i"], Any[Dict{String, Any}("op" => "-", "args" => Any["i", 1])]),
            BandEntry(A, A, [(1, 1)], Union{String, Int}[1], Any[1]),
            BandEntry(A, A, [(1, 1)], Union{String, Int}[1], Any[64]),
        ]
        pw = [diag1(A, A; n = 64), diag1(A, "Reaction.B"; n = 64)]
        backend = HandBackend(
            bands = Dict(
                ("Reaction.A", 0, 0) => pw, ("Reaction.A", 1, 0) => tbands,
                ("Reaction.B", 0, 0) => pw
            )
        )
        d = EarthSciIntegrator.plan(joinpath(PFIX, "toy_advection_reaction", "strang.run.json"); backend)
        ops = d.ctx.ops
        @test [(t.variable, t.contribution, t.summand, t.provenance, t.locality) for t in d.ctx.terms] ==
            [
            ("Reaction.A", 0, 0, "Reaction", :pointwise), ("Reaction.A", 1, 0, "Transport", :stencil),
            ("Reaction.B", 0, 0, "Reaction", :pointwise),
        ]
        @test EarthSciIntegrator.locality_json(ops["transport"]) == Dict("class" => "stencil", "radius" => Dict("cell" => [1, 0]))
        @test ops["transport"].reads == ["Reaction.A", "Transport.dx", "Transport.v"]
        @test ops["reaction"].reads == ["Reaction.A", "Reaction.B", "Reaction.k1", "Reaction.k2"]
        @test jcs(d.schedule) == jcs(
            JSON.parse(
                """{"id": "root", "strang": [
                {"alg": "SSPRK43", "control": {"abstol": 1e-12, "controller": "PI", "dt_scope": "global", "maxiters": 1000000, "reltol": 1e-10}, "domain": {"check_stages": false, "on_violation": "reject"}, "id": "root.0", "leaf": ["transport"]},
                {"alg": "Rodas4", "control": {"abstol": 1e-12, "controller": "PI", "dt_scope": "global", "maxiters": 1000000, "reltol": 1e-10}, "domain": {"check_stages": false, "on_violation": "reject"}, "id": "root.1", "jacobian": "symbolic", "leaf": ["reaction"], "linsolve": {"block_lu": {"pivot": false, "refine": 0}}}]}"""
            )
        )
        @test jcs(d.partition) == """{"halo":{"cell":1},"ranks":[1,1],"shards":{"root.1":1},"tiles":[1,1]}"""
        @test jcs(d.step) == """{"dt":0.05,"hit":[]}"""
        @test d.ctx.time == (0.0, 0.5)
        @test d.stiffness == Dict("transport" => (:nonstiff, "run_config"), "reaction" => (:stiff, "run_config"))
    end

    @testset "toy_photostationary_cells kvaerno4" begin
        sp = ["Photo.NO", "Photo.NO2", "Photo.O3"]
        bands = Dict((s, 0, 0) => [diag1(s, c; n = 16) for c in sp] for s in sp)
        blk = Dict{String, Any}("class" => "block_diagonal", "block" => Dict{String, Any}("vars" => sp))
        d = EarthSciIntegrator.plan(
            joinpath(PFIX, "toy_photostationary_cells", "kvaerno4.run.json");
            backend = HandBackend(bands = bands, structures = Dict{String, Any}("photochemistry" => blk))
        )
        @test jcs(d.schedule) == jcs(JSON.parse("""{"alg": "Kvaerno4", "control": {"abstol": 0.000001, "controller": "PI", "dt_scope": "global", "maxiters": 1000000, "reltol": 0.000001}, "domain": {"check_stages": false, "on_violation": "reject"}, "id": "root", "jacobian": "symbolic", "leaf": ["photochemistry"], "linsolve": {"block_lu": {"pivot": true, "refine": 0}}}"""))
        @test jcs(d.partition) == """{"halo":{"cell":0},"ranks":[1,1],"shards":{"root":1},"tiles":[1,1]}"""
        @test d.ctx.ops["photochemistry"].reads == ["Photo.NO", "Photo.NO2", "Photo.O3", "Photo.j0", "Photo.k", "Photo.omega"]
    end

    @testset "pointwise_chemistry" begin
        sp = ["Chem.NO", "Chem.NO2", "Chem.O3"]
        bands = Dict((s, c, k) => [diag1(s, x; n = 4) for x in sp] for s in sp, c in 0:1, k in 0:1)
        blk = Dict{String, Any}("class" => "block_diagonal", "block" => Dict{String, Any}("vars" => sp))
        for (case, opname, json) in [
                ("auto", "default_pointwise", """{"alg": "Rosenbrock23", "control": {"abstol": 0.000001, "controller": "PI", "dt_scope": "cell", "maxiters": 1000000, "reltol": 0.001}, "domain": {"check_stages": false, "on_violation": "reject"}, "id": "root", "jacobian": "symbolic", "leaf": ["default_pointwise"], "linsolve": {"block_lu": {"pivot": true, "refine": 0}}}"""),
                ("named", "chemistry", """{"alg": "Rodas4", "control": {"abstol": 1e-9, "controller": "PI", "dt_scope": "cell", "maxiters": 1000000, "reltol": 0.000001}, "domain": {"check_stages": false, "on_violation": "reject"}, "id": "root", "jacobian": "symbolic", "leaf": ["chemistry"], "linsolve": {"block_lu": {"pivot": true, "refine": 0}}}"""),
            ]
            d = EarthSciIntegrator.plan(
                joinpath(PFIX, "pointwise_chemistry", "$case.run.json");
                backend = HandBackend(bands = bands, structures = Dict{String, Any}(opname => blk))
            )
            @test collect(keys(d.ctx.ops)) == [opname]
            op = d.ctx.ops[opname]
            @test [(t.variable, t.contribution, t.summand, t.provenance) for t in op.terms] ==
                [(v, c, s, c == 0 ? "Chem" : "Dep") for v in ["Chem.NO2", "Chem.NO", "Chem.O3"] for (c, s) in ((0, 0), (0, 1), (1, 0))]
            @test op.writes == sp
            @test op.reads == ["Chem.NO", "Chem.NO2", "Chem.O3", "Chem.j", "Chem.k", "Dep.cellw", "Dep.kd"]
            @test d.ctx.model.shapes["Chem.NO"] == ["cell"]
            @test d.stiffness[opname] == (:stiff, "reaction_systems")
            @test jcs(d.schedule) == jcs(JSON.parse(json))
            @test jcs(d.step) == """{"hit":[]}"""
            @test d.partition["shards"] == Dict("root" => (case == "named" ? 2 : 1)) && d.partition["halo"] == Dict("cell" => 0)
            @test d.ctx.time == (0.0, 3600.0)
        end
    end

    @testset "periodic_stencil partitioned" begin
        jk = ("j", "k")
        bands = BandEntry[]
        for d in -3:2
            c = d == 0 ? "i" : Dict{String, Any}("op" => d < 0 ? "-" : "+", "args" => Any["i", abs(d)])
            push!(bands, BandEntry("Transport.q", "Transport.q", [(4, 6), (1, 2), (1, 2)], Union{String, Int}["i", jk...], Any[c, jk...]))
        end
        for r in (1, 2, 3, 7, 8), d in -3:2
            push!(
                bands, BandEntry(
                    "Transport.q", "Transport.q", [(r, r), (1, 2), (1, 2)], Union{String, Int}[r, jk...],
                    Any[mod1(r + d, 8), jk...]
                )
            )
        end
        d = EarthSciIntegrator.plan(
            joinpath(PFIX, "periodic_stencil", "partitioned.run.json");
            backend = HandBackend(bands = Dict(("Transport.q", 0, 0) => bands))
        )
        op = d.ctx.ops["transport"]
        @test EarthSciIntegrator.locality_json(op) == Dict("class" => "stencil", "radius" => Dict("lat" => [0, 0], "lon" => [3, 2]))
        @test op.reads == ["Transport.c", "Transport.dx", "Transport.q"]
        @test d.stiffness["transport"] == (:nonstiff, "run_config")
        @test jcs(d.schedule) == jcs(JSON.parse("""{"alg": "SSPRK33", "control": {"abstol": 0.000001, "dt_scope": "global", "reltol": 0.001}, "domain": {"check_stages": false, "on_violation": "reject"}, "dt": 0.01, "id": "root", "leaf": ["transport"]}"""))
        @test jcs(d.partition) == """{"halo":{"lat":0,"lon":3},"ranks":[2,1],"shards":{},"tiles":[2,1]}"""
        @test jcs(d.step) == """{"dt":0.1,"hit":[]}"""
        @test d.ctx.time == (0.0, 0.5)
        @test d.ctx.axes.horizontal == ["lon", "lat"] && d.ctx.axes.vertical == "lev"
    end

    @testset "refusals on hand-written run configs" begin
        tmp = mktempdir()
        rob = abspath(joinpath(CONF, "toys", "robertson.esm"))
        cross = abspath(joinpath(PFIX, "cross_component_term", "model.esm"))
        leaf(ops; kw...) = merge(Dict{String, Any}("leaf" => ops, "alg" => "Rodas4"), Dict{String, Any}(String(k) => v for (k, v) in kw))
        function try_plan(cfg; kw...)
            path = joinpath(tmp, "run.json")
            write(path, JSON.json(merge(Dict{String, Any}("esm_integrator" => "0.1.0", "model" => rob), cfg)))
            return refusal(
                () -> EarthSciIntegrator.plan(
                    path; backend = HandBackend(
                        structures = Dict{String, Any}(
                            "kinetics" => Dict{String, Any}("class" => "block_diagonal", "block" => Dict{String, Any}("vars" => ["Kinetics.y1"])),
                            "default_pointwise" => Dict{String, Any}("class" => "block_diagonal", "block" => Dict{String, Any}("vars" => ["Kinetics.y1"]))
                        )
                    ), kw...
                )
            )
        end
        kin = Dict("kinetics" => Dict("select" => Dict("components" => "Kinetics")))
        @test try_plan(Dict("schedule" => Dict("leaf" => 3))) == ("run_config_invalid", "")
        # An EarthSciAST pass in the run config's `passes` is refused where it
        # is written: it is switched at run time (D249).
        @test try_plan(Dict("schedule" => leaf("x"), "passes" => Dict("interning" => false))) == ("run_config_invalid", "/passes/interning")
        @test try_plan(Dict("esm_integrator" => "0.3.0", "schedule" => leaf("x"))) == ("version_unsupported", "/esm_integrator")
        @test try_plan(Dict("model" => "nowhere.esm", "schedule" => leaf("x"))) == ("model_load_failed", "/model")
        @test try_plan(Dict("schedule" => leaf("x"))) == ("operator_undefined", "/schedule/leaf")
        @test try_plan(Dict("schedule" => leaf(["default_pointwise", "x"]))) == ("operator_undefined", "/schedule/leaf/1")
        @test try_plan(Dict("operators" => Dict("a" => Dict("select" => Dict("variables" => "Kinetics.k1"))), "schedule" => leaf("a"))) ==
            ("name_wrong_kind", "/operators/a/select/variables")
        @test try_plan(Dict("operators" => Dict("a" => Dict("select" => Dict("variables" => ["Kinetics.y1", "Nope.x"]))), "schedule" => leaf("a"))) ==
            ("name_unresolved", "/operators/a/select/variables/1")
        @test try_plan(
            Dict(
                "operators" => Dict(
                    "b" => Dict("select" => Dict("components" => "Kinetics")),
                    "a" => Dict("select" => Dict("variables" => "Kinetics.y1"))
                ), "schedule" => leaf(["a", "b"])
            )
        ) ==
            ("term_selected_twice", "/operators/a")
        @test try_plan(Dict("operators" => Dict("a" => Dict("select" => Dict("components" => "Other"))), "schedule" => leaf("a"))) ==
            ("selector_matches_nothing", "/operators/a/select")
        @test try_plan(
            Dict(
                "operators" => Dict("a" => Dict("select" => Dict("terms" => ["Kinetics"]), "bind_dt" => Dict("Kinetics.k1" => "leaf"))),
                "schedule" => leaf("a")
            )
        ) == ("bind_dt_leaf_without_dt0", "/operators/a/bind_dt")
        @test try_plan(Dict("operators" => kin, "schedule" => Dict("sequence" => [leaf("kinetics"), leaf("kinetics")]), "step" => Dict("dt" => 1))) ==
            ("operator_advanced_twice", "/schedule/sequence/1/leaf")
        @test try_plan(
            Dict(
                "operators" => kin, "schedule" => Dict(
                    "leaf" => "kinetics", "alg" => "IMEXEuler", "dt" => 0.1,
                    "imex" => Dict("implicit" => "stencil")
                ), "step" => Dict("dt" => 1)
            )
        ) == ("imex_partition_invalid", "/schedule/imex")
        @test try_plan(
            Dict(
                "operators" => kin, "schedule" => Dict(
                    "leaf" => "kinetics", "alg" => "IMEXEuler", "dt" => 0.1,
                    "imex" => Dict("implicit" => "kinetics", "explicit" => "kinetics")
                ), "step" => Dict("dt" => 1)
            )
        ) == ("imex_partition_invalid", "/schedule/imex")
        @test try_plan(
            Dict(
                "operators" => kin, "schedule" => Dict(
                    "every" => Dict("sequence" => [leaf("kinetics")]), "period" => 1,
                    "hold" => "tendency"
                ), "step" => Dict("dt" => 1)
            )
        ) == ("hold_tendency_child_not_leaf", "/schedule/every")
        seqroot = Dict("sequence" => [leaf("kinetics")])
        @test try_plan(Dict("operators" => kin, "schedule" => seqroot)) == ("step_control_missing", "/step")
        @test try_plan(Dict("operators" => kin, "schedule" => seqroot, "step" => Dict("dt" => 10, "hit_multiples" => "3 s"))) ==
            ("tstop_off_fixed_step", "/step/hit_multiples")
        @test try_plan(Dict("operators" => kin, "schedule" => seqroot, "step" => Dict("dt" => 10, "hit_multiples" => "20 s"))) === nothing
        # A root leaf with a numeric or omitted dt lands on tstops inside the macro step.
        @test try_plan(Dict("operators" => kin, "schedule" => leaf("kinetics"), "step" => Dict("dt" => 10, "hit_multiples" => "3 s"))) === nothing
        @test try_plan(Dict("operators" => kin, "schedule" => leaf("kinetics"; dt = "step"), "step" => Dict("dt" => 10, "hit_multiples" => "3 s"))) ==
            ("tstop_off_fixed_step", "/step/hit_multiples")
        @test try_plan(Dict("operators" => kin, "schedule" => leaf("kinetics"), "partition" => Dict("ranks" => [2, 1]))) ==
            ("partition_axis_missing", "/partition")
        @test try_plan(Dict("operators" => kin, "schedule" => leaf("kinetics"), "precision" => Dict("default" => Dict("factors" => "bf16")))) ==
            ("precision_low_with_classical_rosenbrock", "/precision/default")
        @test try_plan(
            Dict(
                "operators" => kin, "schedule" => leaf("kinetics"; alg = "Rosenbrock23"),
                "precision" => Dict("root" => Dict("factors" => "f32"))
            )
        ) === nothing
        @test try_plan(
            Dict(
                "operators" => kin, "schedule" => leaf("kinetics"; alg = "auto"),
                "precision" => Dict("kinetics" => Dict("jacobian" => "f32"))
            )
        ) === nothing             # auto → Rosenbrock23
        @test try_plan(
            Dict(
                "operators" => kin, "schedule" => leaf("kinetics"; alg = "auto", control = Dict("reltol" => 1.0e-6)),
                "precision" => Dict("kinetics" => Dict("jacobian" => "f32"))
            )
        ) == ("precision_low_with_classical_rosenbrock", "/precision/kinetics")
        adj(w) = Dict(
            "operators" => Dict("kinetics" => Dict("select" => Dict("components" => "Kinetics"), "bind_dt" => Dict("Kinetics.k1" => "node"))),
            "schedule" => leaf("kinetics"), "adjoint" => Dict("functional" => Dict("sum" => "Kinetics.y3", "over" => "final"), "wrt" => w)
        )
        @test try_plan(adj(["params:Kinetics.k1"])) == ("wrt_bound_parameter", "/adjoint/wrt/0")
        @test try_plan(adj(["u0", "params:Kinetics.k1*"])) == ("wrt_matches_nothing", "/adjoint/wrt/1")
        @test try_plan(adj(["params:*", "params:numeric", "u0"])) === nothing
        @test try_plan(adj(["fields:*"])) == ("wrt_matches_nothing", "/adjoint/wrt/0")
        @test try_plan(
            Dict(
                "operators" => kin, "schedule" => leaf("kinetics"), "time" => Dict(
                    "start" => "2019-07-01T00:00:00Z",
                    "end" => "2019-07-01T01:00:00Z"
                )
            )
        ) === nothing
        # The caller's interval is not in the run config: its refusals are at "".
        @test try_plan(Dict("operators" => kin, "schedule" => leaf("kinetics")); tspan = (3, 3)) == ("time_interval_empty", "")
        @test try_plan(
            Dict("operators" => kin, "schedule" => leaf("kinetics"));
            tspan = ("2021-02-30T00:00:00Z", "2021-03-02T00:00:00Z")
        ) == ("time_invalid_date", "")
        # A malformed timestamp the schema does not check is time_invalid_date.
        @test try_plan(
            Dict("operators" => kin, "schedule" => leaf("kinetics"));
            tspan = ("2021-03-01", "2021-03-02T00:00:00Z")
        ) == ("time_invalid_date", "")
        # A model solver.time_span EarthSciAST rejects takes its cause's code, at /model.
        backwards = joinpath(tmp, "backwards.esm")
        doc = JSON.parsefile(rob)
        doc["solver"]["time_span"] = Dict("start" => 40, "end" => 0)
        write(backwards, JSON.json(doc))
        @test try_plan(Dict("model" => backwards, "operators" => kin, "schedule" => leaf("kinetics"))) == ("time_interval_empty", "/model")
        # So does a malformed timestamp, which EarthSciAST's schema rejects at load.
        malformed = joinpath(tmp, "malformed.esm")
        doc["solver"]["time_span"] = Dict("start" => "2021-03-01", "end" => "2021-03-02T00:00:00Z")
        write(malformed, JSON.json(doc))
        @test try_plan(Dict("model" => malformed, "operators" => kin, "schedule" => leaf("kinetics"))) == ("time_invalid_date", "/model")
        # The cross-component model: a schedule naming a default operator that does not exist.
        @test try_plan(Dict("model" => cross, "schedule" => leaf("default_column"), "step" => Dict("dt" => 60))) ==
            ("operator_undefined", "/schedule/leaf")
        @test try_plan(
            Dict(
                "model" => cross, "schedule" => Dict(
                    "sequence" => [
                        leaf("default_pointwise"),
                        Dict("map" => "x"),
                    ]
                ), "step" => Dict("dt" => 60)
            )
        ) == ("operator_undefined", "/schedule/sequence/1/map")

        # Rule 5 (D84): a frozen entry advances its operator, but does not count toward "twice".
        two = Dict("a" => Dict("select" => Dict("variables" => "Kinetics.y1")), "b" => Dict("select" => Dict("variables" => ["Kinetics.y2", "Kinetics.y3"])))
        @test try_plan(
            Dict(
                "operators" => two, "schedule" => Dict("sequence" => [leaf("a"; dt = 0.1, frozen = ["b"], linsolve = "dense_lu"), leaf("b"; dt = 0.1, linsolve = "dense_lu")]),
                "step" => Dict("dt" => 1)
            )
        ) === nothing
        @test try_plan(Dict("operators" => two, "schedule" => leaf("a"; dt = 0.1, frozen = ["b"], linsolve = "dense_lu"), "step" => Dict("dt" => 1))) === nothing
        @test try_plan(Dict("operators" => two, "schedule" => leaf("a"; dt = 0.1), "step" => Dict("dt" => 1))) ==
            ("operator_not_advanced", "/operators/b")
        # An IMEXEuler leaf without imex is refused at the leaf's pointer.
        @test try_plan(
            Dict(
                "operators" => kin, "schedule" => Dict("sequence" => [Dict("leaf" => "kinetics", "alg" => "IMEXEuler", "dt" => 0.1)]),
                "step" => Dict("dt" => 1)
            )
        ) == ("imex_partition_invalid", "/schedule/sequence/0")
        # Rule 6 runs in §7.1's rule order, for leaves whose written alg is IMEXEuler.
        imexleaf(imex; kw...) = merge(
            Dict{String, Any}("leaf" => "kinetics", "alg" => "IMEXEuler", "dt" => 0.1, "imex" => imex),
            Dict{String, Any}(String(k) => v for (k, v) in kw)
        )
        # Rule 3 reads imex names (explicit before implicit; after frozen), before rule 6.
        @test try_plan(Dict("operators" => kin, "schedule" => imexleaf(Dict("implicit" => "ghost")), "step" => Dict("dt" => 1))) ==
            ("operator_undefined", "/schedule/imex/implicit")
        @test try_plan(
            Dict(
                "operators" => kin, "schedule" => imexleaf(Dict("implicit" => ["kinetics", "ghost"], "explicit" => ["kinetics"])),
                "step" => Dict("dt" => 1)
            )
        ) == ("operator_undefined", "/schedule/imex/implicit/1")      # undefined name wins over a bad partition
        @test try_plan(
            Dict(
                "operators" => kin, "schedule" => imexleaf(Dict("implicit" => ["ghost1"], "explicit" => ["ghost2"])),
                "step" => Dict("dt" => 1)
            )
        ) == ("operator_undefined", "/schedule/imex/explicit/0")      # explicit before implicit
        @test try_plan(
            Dict(
                "operators" => kin, "schedule" => imexleaf(Dict("implicit" => "ghost1"); frozen = ["ghost2"]),
                "step" => Dict("dt" => 1)
            )
        ) == ("operator_undefined", "/schedule/frozen/0")             # frozen before imex
        @test try_plan(Dict("operators" => kin, "schedule" => imexleaf(Dict("implicit" => "column")), "step" => Dict("dt" => 1))) ==
            ("imex_partition_invalid", "/schedule/imex")            # a locality name is not an operator name
        @test try_plan(Dict("operators" => kin, "schedule" => leaf("kinetics"; imex = Dict("implicit" => "ghost")))) ==
            ("operator_undefined", "/schedule/imex/implicit")       # rule 3 checks every leaf
        @test try_plan(Dict("operators" => kin, "schedule" => leaf("kinetics"; imex = Dict("implicit" => "kinetics", "explicit" => "kinetics")))) ===
            nothing                                                 # rule 6 only on written IMEXEuler leaves
        # Earlier rules win: rule 5 (advanced twice) before rule 6, rule 3 before a missing imex.
        @test try_plan(
            Dict(
                "operators" => kin, "schedule" => Dict(
                    "sequence" => [
                        imexleaf(Dict("implicit" => "stencil")),
                        leaf("kinetics"),
                    ]
                ), "step" => Dict("dt" => 1)
            )
        ) == ("operator_advanced_twice", "/schedule/sequence/1/leaf")
        @test try_plan(
            Dict(
                "operators" => kin, "schedule" => Dict(
                    "sequence" => [
                        Dict("leaf" => "kinetics", "alg" => "IMEXEuler", "dt" => 0.1),
                        leaf("ghost"),
                    ]
                ), "step" => Dict("dt" => 1)
            )
        ) == ("operator_undefined", "/schedule/sequence/1/leaf")
        # ... and rule 6 before rule 7 (duplicate ids).
        @test try_plan(
            Dict(
                "operators" => two, "schedule" => Dict(
                    "sequence" => [
                        Dict("id" => "x", "leaf" => "a", "alg" => "IMEXEuler", "dt" => 0.1), Dict("id" => "x", "leaf" => "b", "alg" => "Rodas4", "linsolve" => "dense_lu"),
                    ]
                ),
                "step" => Dict("dt" => 1)
            )
        ) == ("imex_partition_invalid", "/schedule/sequence/0")
        # Rule 2 (§7.1), in its order.
        bound(k) = Dict("kinetics" => Dict("select" => Dict("components" => "Kinetics"), "bind_dt" => Dict(k => "node")))
        @test try_plan(Dict("operators" => bound("Nope.k"), "schedule" => leaf("kinetics"))) ==
            ("name_unresolved", "/operators/kinetics/bind_dt/Nope.k")
        @test try_plan(Dict("operators" => bound("Kinetics.y1"), "schedule" => leaf("kinetics"))) ==
            ("name_wrong_kind", "/operators/kinetics/bind_dt/Kinetics.y1")
        @test try_plan(Dict("operators" => kin, "schedule" => leaf("kinetics"; bind_dt = Dict("Kinetics.y2" => "node")))) ==
            ("name_wrong_kind", "/schedule/bind_dt/Kinetics.y2")
        @test try_plan(Dict("operators" => kin, "schedule" => leaf("kinetics"; control = Dict("abstol" => Dict("Kinetics.k1" => 1.0e-9))))) ==
            ("name_wrong_kind", "/schedule/control/abstol/Kinetics.k1")
        @test try_plan(Dict("operators" => kin, "schedule" => leaf("kinetics"; domain = Dict("nonnegative" => ["Kinetics.y1", "Nope.y"])))) ==
            ("name_unresolved", "/schedule/domain/nonnegative/1")
        @test try_plan(Dict("operators" => kin, "schedule" => leaf("kinetics"; dt = "Nope.dt"), "step" => Dict("dt" => 40))) ==
            ("name_unresolved", "/schedule/dt")
        # One node's durations: dt, control.dt0/dtmin/dtmax, ..., then frozen entries.
        @test try_plan(
            Dict(
                "operators" => two, "schedule" => leaf(
                    "a"; control = Dict("dtmax" => "Nope.c"), linsolve = "dense_lu",
                    frozen = [Dict("every" => "b", "period" => "Nope.b")]
                ), "step" => Dict("dt" => 40)
            )
        ) == ("name_unresolved", "/schedule/control/dtmax")
        @test try_plan(
            Dict(
                "operators" => two, "schedule" => leaf(
                    "a"; dt = "Nope.a", control = Dict("dt0" => "Nope.c"), linsolve = "dense_lu",
                    frozen = [Dict("every" => "b", "period" => "Nope.b")]
                ), "step" => Dict("dt" => 40)
            )
        ) == ("name_unresolved", "/schedule/dt")
        @test try_plan(
            Dict(
                "operators" => two, "schedule" => leaf(
                    "a"; linsolve = "dense_lu",
                    frozen = [Dict("every" => "b", "period" => "Nope.b")]
                ), "step" => Dict("dt" => 40)
            )
        ) == ("name_unresolved", "/schedule/frozen/0/period")
        sub = Dict(
            "every" => Dict("subcycle" => leaf("kinetics"; linsolve = "dense_lu"), "limits" => [Dict("max" => "Nope.m")]),
            "period" => 40, "phase" => "Nope.p"
        )
        @test try_plan(Dict("operators" => kin, "schedule" => sub, "step" => Dict("dt" => 40))) == ("name_unresolved", "/schedule/phase")
        sub["phase"] = 0
        @test try_plan(Dict("operators" => kin, "schedule" => sub, "step" => Dict("dt" => 40))) ==
            ("name_unresolved", "/schedule/every/limits/0/max")
        # step's durations come before the schedule's; output's too.
        @test try_plan(Dict("operators" => kin, "schedule" => leaf("kinetics"; dt = "Nope.dt"), "step" => Dict("dt" => "Kinetics.y1"))) ==
            ("name_wrong_kind", "/step/dt")
        @test try_plan(
            Dict(
                "operators" => kin, "schedule" => leaf("kinetics"; dt = "Nope.dt"), "step" => Dict("dt" => 40),
                "output" => Dict("saveat" => "Nope.s")
            )
        ) == ("name_unresolved", "/output/saveat")
        # A parameter-name duration must default to a positive number.
        zero = joinpath(tmp, "zero.esm")
        zdoc = JSON.parsefile(rob)
        zdoc["models"]["Kinetics"]["variables"]["dtz"] = Dict("type" => "parameter", "default" => 0)
        write(zero, JSON.json(zdoc))
        @test try_plan(Dict("model" => zero, "operators" => kin, "schedule" => leaf("kinetics"), "step" => Dict("dt" => "Kinetics.dtz"))) ==
            ("run_config_invalid", "/step/dt")
        # Precision keys: default, an operator (named or default) or a node id.
        @test try_plan(Dict("operators" => kin, "schedule" => leaf("kinetics"), "precision" => Dict("chem" => Dict("state" => "f64")))) ==
            ("name_unresolved", "/precision/chem")
        @test try_plan(
            Dict(
                "operators" => kin, "schedule" => leaf("kinetics"; id = "chem"), "precision" => Dict(
                    "chem" => Dict("state" => "f64"),
                    "kinetics" => Dict("rhs" => "f64"), "default" => Dict("tables" => "f64")
                )
            )
        ) === nothing
        # Observed step.limits are resolved after the schedule's unsupported
        # constructs and before the operator rules (D132).
        @test try_plan(
            Dict(
                "model" => cross, "schedule" => Dict(
                    "sequence" => [
                        Dict("map" => "default_pointwise"),
                    ]
                ), "step" => Dict("limits" => ["Chem.ratio"])
            )
        ) ==
            ("operator_kind_mismatch", "/schedule/sequence/0/map")
        @test try_plan(Dict("model" => cross, "schedule" => leaf("default_pointwise"), "step" => Dict("limits" => [Dict("max" => 60), "Chem.k"]))) ==
            ("name_wrong_kind", "/step/limits/1")
        # Rule 9 for the adjoint's observation times (D83): output.saveat multiples from time zero.
        sv(save; over = "saveat") = Dict(
            "operators" => kin, "schedule" => seqroot, "step" => Dict("dt" => 10),
            "output" => Dict("saveat" => save), "adjoint" => Dict("functional" => Dict("sum" => "Kinetics.y3", "over" => over), "wrt" => ["u0"])
        )
        @test try_plan(sv(20)) === nothing
        @test try_plan(sv(15)) == ("tstop_off_fixed_step", "/adjoint/functional/over")
        @test try_plan(sv(15; over = "time")) === nothing
        @test try_plan(sv(15; over = "final")) === nothing
        @test EarthSciIntegrator.multiples_in(15.0, 0.0, 40.0) == [15.0, 30.0]
        @test EarthSciIntegrator.multiples_in(15.0, 20.0, 40.0) == [30.0]
        # hit_multiples: plain products in (t₀, t_f].
        @test EarthSciIntegrator.multiples_in(0.1, 0.0, 0.3) == [0.1, 0.2]
        # Output times: a product within the landing tolerance of t_f is t_f; one near t₀ is excluded.
        @test EarthSciIntegrator.output_times(0.1, 0.0, 0.3) == [0.1, 0.2, 0.3]
        @test EarthSciIntegrator.output_times(15.0, 0.0, 40.0) == [15.0, 30.0]
        @test EarthSciIntegrator.output_times(0.1, 3 * 0.1, 0.5) == [0.4, 0.5]     # 0.30000000000000004 ≈ t₀, excluded
        @test EarthSciIntegrator.output_times(0.1, 0.0, 0.7) == [0.1, 0.2, 3 * 0.1, 0.4, 0.5, 0.6000000000000001, 0.7]
        # Mixed declared element types in one leaf.
        mixed = joinpath(tmp, "mixed.esm")
        decay(x) = Dict("lhs" => Dict("op" => "D", "args" => [x], "wrt" => "t"), "rhs" => Dict("op" => "*", "args" => [-0.5, x]))
        write(
            mixed, JSON.json(
                Dict(
                    "esm" => "1.3.0", "metadata" => Dict("name" => "mixed"),
                    "models" => Dict(
                        "Kinetics" => Dict(
                            "variables" => Dict(
                                "u" => Dict("type" => "unknown", "default" => 1.5, "element_type" => "Float32"),
                                "v" => Dict("type" => "unknown", "default" => 1.5, "element_type" => "Float64")
                            ),
                            "equations" => [decay("u"), decay("v")]
                        )
                    ),
                    "solver" => Dict("time_span" => Dict("start" => 0, "end" => 40))
                )
            )
        )
        @test try_plan(Dict("model" => mixed, "operators" => kin, "schedule" => Dict("sequence" => [leaf("kinetics")]), "step" => Dict("dt" => 40))) ==
            ("precision_contradicts_declaration", "/schedule/sequence/0")
        @test try_plan(
            Dict(
                "model" => mixed, "operators" => kin, "schedule" => leaf("kinetics"),
                "precision" => Dict("default" => Dict("state" => "f32"))
            )
        ) == ("precision_contradicts_declaration", "/precision/default")
        # precision_conflict: the first entry in the leaf's operator order that disagrees with the first.
        three = Dict(
            "a" => Dict("select" => Dict("variables" => "Kinetics.y1")), "b" => Dict("select" => Dict("variables" => "Kinetics.y2")),
            "c" => Dict("select" => Dict("variables" => "Kinetics.y3"))
        )
        @test try_plan(
            Dict(
                "operators" => three, "schedule" => leaf(["a", "b", "c"]; linsolve = "dense_lu"),
                "precision" => Dict("a" => Dict("factors" => "f64"), "b" => Dict("factors" => "f64"), "c" => Dict("factors" => "f32"))
            )
        ) ==
            ("precision_conflict", "/precision/c")
        @test try_plan(
            Dict(
                "operators" => three, "schedule" => leaf(["c", "a", "b"]; linsolve = "dense_lu"),
                "precision" => Dict("a" => Dict("factors" => "f64"), "b" => Dict("factors" => "f32"), "c" => Dict("rhs" => "f64"))
            )
        ) ==
            ("precision_conflict", "/precision/b")
        # Rule 9 with output times near t_f (D83): saveat 0.1 on [0, 0.3] with step.dt 0.1 is on the step.
        @test try_plan(
            Dict(
                "operators" => kin, "schedule" => seqroot, "step" => Dict("dt" => 0.1), "time" => Dict("start" => 0, "end" => 0.3),
                "output" => Dict("saveat" => 0.1), "adjoint" => Dict("functional" => Dict("sum" => "Kinetics.y3", "over" => "saveat"), "wrt" => ["u0"])
            )
        ) === nothing
        # Model-scope order (§4 step 6): events before parameter updates, crossing replacing the general code.
        evdoc = JSON.parsefile(joinpath(CONF, "plans", "refusals", "discrete-event", "model.esm"))
        evdoc["models"]["Box"]["variables"]["k"]["shape"] = []
        evdoc["models"]["Box"]["variables"]["k"]["update"] = Dict("kind" => "schedule", "times" => [0.5], "expression" => 0.25)
        evpath = joinpath(tmp, "event_update.esm")
        write(evpath, JSON.json(evdoc))
        @test try_plan(Dict("model" => evpath, "schedule" => leaf("default_pointwise"))) == ("unsupported_event", "/model")
        # Reserved component name at load, without bands.
        @test refusal(() -> EarthSciIntegrator.plan(joinpath(CONF, "plans", "refusals", "reserved-component-name", "run.json"))) ==
            ("reserved_component_name", "/model")
        # §0.1, §7.1, D97: dt_scope cell and shard plan on a pointwise leaf
        # with block_diagonal storage; rule 19 refuses them where cells cannot
        # step alone, after the unsupported constructs.
        for scope in ("cell", "shard", "global", "auto")
            @test try_plan(Dict("operators" => kin, "schedule" => leaf("kinetics"; control = Dict("dt_scope" => scope)))) === nothing
        end
        cellseq = Dict("sequence" => Any[leaf("kinetics"; control = Dict("dt_scope" => "cell"))])
        pushfirst!(cellseq["sequence"], Dict("map" => "m"))
        @test try_plan(Dict("operators" => kin, "schedule" => cellseq))[1] == "operator_undefined"
        # A reshard other than "none" needs dt_scope shard (rule 19).
        @test try_plan(Dict("operators" => kin, "schedule" => leaf("kinetics"; partition = Dict("reshard" => Dict("every" => 2))))) ==
            ("reshard_without_shard_scope", "/schedule/partition/reshard")
        @test try_plan(Dict("operators" => kin, "schedule" => leaf("kinetics"; partition = Dict("reshard" => "none")))) === nothing
        @test try_plan(
            Dict(
                "operators" => kin, "schedule" => leaf(
                    "kinetics"; control = Dict("dt_scope" => "shard"), partition = Dict("reshard" => Dict("every" => 2))
                )
            )
        ) === nothing
    end

    @testset "M3 settings (D97, D102, D104)" begin
        tmp = mktempdir()
        sp = ["Photo.NO", "Photo.NO2", "Photo.O3"]
        bands = Dict((s, 0, 0) => [diag1(s, c; n = 16) for c in sp] for s in sp)
        # pass 4's structure as the DiffBackend writes it: the photolysis rate
        # depends on t (backend.jl's depends_on_t, checked below).
        blk = Dict{String, Any}("class" => "block_diagonal", "block" => Dict{String, Any}("vars" => sp), "depends_on_t" => true)
        backend = HandBackend(bands = bands, structures = Dict{String, Any}("photochemistry" => blk))
        base = JSON.parsefile(joinpath(PFIX, "toy_photostationary_cells", "kvaerno4.run.json"))
        base["model"] = abspath(joinpath(CONF, "toys", "photostationary_cells.esm"))
        function plan_with(alg; wrap = false, control = nothing)
            cfg = deepcopy(base)
            cfg["schedule"]["alg"] = alg
            control === nothing || merge!(cfg["schedule"]["control"], control)
            wrap && (cfg["schedule"] = Dict("sequence" => Any[cfg["schedule"]]))
            path = joinpath(tmp, "run.json")
            write(path, JSON.json(cfg))
            return () -> EarthSciIntegrator.plan(path; backend)
        end
        # photochemistry's photolysis rate depends on t.
        d = plan_with("Kvaerno4")()
        @test EarthSciIntegrator.depends_on_t(d.ctx.model, d.ctx.ops["photochemistry"])
        # D102: a Rosenbrock method plans on it (its time-derivative document
        # is built by the DiffBackend, §6.7).
        for alg in ("Rosenbrock23", "Rodas4", "ROS2")
            @test refusal(plan_with(alg)) === nothing
        end
        @test refusal(plan_with("Rodas4"; wrap = true)) === nothing
        # "auto" on this stiff (solver.stiffness "high") pointwise leaf resolves to
        # the Rosenbrock row (reltol 1e-6: Rodas4), with the row's linsolve.
        a = plan_with("auto")()
        @test a.schedule["alg"] == "Rodas4"
        @test a.schedule["linsolve"] == Dict("block_lu" => Dict("pivot" => true, "refine" => 0))
        # D97: an omitted dt_scope resolves to cell on a pointwise leaf with
        # block_diagonal storage; a given one is kept (the fixture gives global).
        @test d.schedule["control"]["dt_scope"] == "global"
        @test plan_with("Kvaerno4"; control = Dict("dt_scope" => "auto"))().schedule["control"]["dt_scope"] == "cell"
        @test plan_with("Kvaerno4"; control = Dict("dt_scope" => "shard"))().schedule["control"]["dt_scope"] == "shard"
        # D97: with a bind_dt "leaf" parameter an omitted or "auto" dt_scope
        # resolves to global; a given cell or shard is refused (rule 19).
        base["schedule"]["bind_dt"] = Dict("Photo.k" => "leaf")
        given_scope = pop!(base["schedule"]["control"], "dt_scope")
        for c in (Dict{String, Any}(), Dict("dt_scope" => "auto"))
            @test plan_with("Kvaerno4"; control = merge(Dict{String, Any}("dt0" => 1.0e-4), c))().schedule["control"]["dt_scope"] == "global"
        end
        base["schedule"]["control"]["dt_scope"] = given_scope
        for scope in ("cell", "shard")
            @test refusal(plan_with("Kvaerno4"; control = Dict("dt0" => 1.0e-4, "dt_scope" => scope))) ==
                ("dt_scope_bind_dt", "/schedule/control/dt_scope")
        end
        delete!(base["schedule"], "bind_dt")
        # Without structure.block the storage is dense: global by default, and
        # cell refused (rule 19, dt_scope_not_local).
        delete!(blk, "block")
        base["schedule"]["linsolve"] = "dense_lu"
        @test plan_with("Kvaerno4"; control = Dict("dt_scope" => "auto"))().schedule["control"]["dt_scope"] == "global"
        @test refusal(plan_with("Kvaerno4"; control = Dict("dt_scope" => "cell"))) == ("dt_scope_not_local", "/schedule/control/dt_scope")
        delete!(base["schedule"], "linsolve")
        blk["block"] = Dict{String, Any}("vars" => sp)
        # D104: a leaf's partition lanes and reshard, by node id.
        cfg = deepcopy(base)
        cfg["schedule"]["control"]["dt_scope"] = "shard"
        cfg["schedule"]["partition"] = Dict("shards" => 2, "lanes" => 4, "reshard" => Dict("every" => 3))
        path = joinpath(tmp, "part.json")
        write(path, JSON.json(cfg))
        p = EarthSciIntegrator.plan(path; backend)
        @test p.partition["lanes"] == Dict("root" => 4)
        @test p.partition["reshard"] == Dict("root" => Dict("every" => 3))
        @test p.partition["shards"] == Dict("root" => 2)
        cfg["schedule"]["control"]["dt_scope"] = "cell"
        delete!(cfg["schedule"]["partition"], "reshard")
        write(path, JSON.json(cfg))
        p = EarthSciIntegrator.plan(path; backend)
        @test p.partition["lanes"] == Dict("root" => 4) && !haskey(p.partition, "reshard")
        cfg["schedule"]["control"]["dt_scope"] = "shard"
        write(path, JSON.json(cfg))
        @test EarthSciIntegrator.plan(path; backend).partition["reshard"] == Dict("root" => "none")
    end

    @testset "the auto schedule on a scalar model" begin
        tmp = mktempdir()
        path = joinpath(tmp, "run.json")
        write(
            path, JSON.json(
                Dict(
                    "esm_integrator" => "0.1.0", "model" => abspath(joinpath(PFIX, "cross_component_term", "model.esm")),
                    "schedule" => "auto"
                )
            )
        )
        blk = Dict{String, Any}("class" => "block_diagonal", "block" => Dict{String, Any}("vars" => ["Chem.NO", "Chem.O3"]))
        # cross_component_term has no reaction system and no stiffness hint: the
        # Gershgorin bound decides, which the test backend cannot compute.
        @test_throws PlannerStageError EarthSciIntegrator.plan(path; backend = HandBackend(structures = Dict{String, Any}("default_pointwise" => blk)))
        rob = joinpath(tmp, "rob.json")
        write(
            rob, JSON.json(
                Dict(
                    "esm_integrator" => "0.1.0", "model" => abspath(joinpath(CONF, "toys", "robertson.esm")),
                    "schedule" => "auto"
                )
            )
        )
        d = EarthSciIntegrator.plan(
            rob; backend = HandBackend(
                structures = Dict{String, Any}(
                    "default_pointwise" =>
                        Dict{String, Any}("class" => "block_diagonal", "block" => Dict{String, Any}("vars" => ["Kinetics.y1", "Kinetics.y2", "Kinetics.y3"]))
                )
            )
        )
        @test d.stiffness["default_pointwise"] == (:stiff, "solver_hint")
        # D147: Robertson's states are scalars, so the leaf has no cells and
        # its omitted dt_scope resolves to global.
        @test d.schedule["alg"] == "Rosenbrock23" && d.schedule["id"] == "root" && d.schedule["control"]["dt_scope"] == "global"
        @test d.step == Dict("hit" => String[])
        @test EarthSciIntegrator.reference_steps(d.ctx, EarthSciIntegrator.build_snode(Dict("leaf" => "default_pointwise"), "root", "/schedule", false)) ==
            Dict("root" => 40.0)
    end

    @testset "unshaped operator-reference arguments (§5.2.2)" begin
        # An observed declared with no `shape` key that a term passes to an
        # operator reference, directly or through an observed's definition,
        # is no argument variable and gets one `unshaped_argument` warning;
        # one declared with `"shape": []`, a parameter, a shaped observed and
        # an unshaped observed read but not passed get none. The shaped
        # observed is an argument variable. Rust's test checks the same model.
        idx(v) = Dict("op" => "index", "args" => [v, "i"])
        pick(f, a) = Dict(
            "op" => "faq", "args" => [], "output_idx" => ["i"], "ranges" => Dict("i" => [1, 3]),
            "expr" => Dict("op" => "apply_operator", "args" => [], "name" => "pick", "bindings" => Dict("F" => f, "a" => a))
        )
        model = Dict(
            "esm" => "2.4.0", "metadata" => Dict("name" => "main"),
            "index_sets" => Dict("cell" => Dict("kind" => "interval", "size" => 3)),
            "models" => Dict(
                "M" => Dict(
                    "operators" => Dict("pick" => Dict("params" => ["F", "a"], "body" => Dict("op" => "*", "args" => ["a", idx("F")]))),
                    "variables" => Dict(
                        "x" => Dict("type" => "unknown", "shape" => ["cell"], "default" => 1.0),
                        "w" => Dict("type" => "parameter", "shape" => ["cell"], "default" => [0.5, 1.5, 2.5]),
                        "q" => Dict("type" => "parameter", "default" => 2.0),
                        "g" => Dict("type" => "unknown"), "g2" => Dict("type" => "unknown"), "k" => Dict("type" => "unknown"),
                        "h" => Dict("type" => "unknown", "shape" => []),
                        "s" => Dict("type" => "unknown", "shape" => ["cell"]), "r" => Dict("type" => "unknown", "shape" => ["cell"]),
                    ),
                    "equations" => [
                        Dict(
                            "lhs" => Dict("op" => "D", "args" => ["x"], "wrt" => "t"),
                            "rhs" => Dict(
                                "op" => "+", "args" => [
                                    pick("g", "h"), pick("s", "q"),
                                    Dict(
                                        "op" => "faq", "args" => [], "output_idx" => ["i"], "ranges" => Dict("i" => [1, 3]),
                                        "expr" => Dict("op" => "*", "args" => [-1, "k", idx("r"), idx("x")])
                                    ),
                                ]
                            )
                        ),
                        Dict("lhs" => "g", "rhs" => Dict("op" => "*", "args" => [2, "w"])),
                        Dict("lhs" => "g2", "rhs" => Dict("op" => "*", "args" => [3, "w"])),
                        Dict("lhs" => "k", "rhs" => Dict("op" => "*", "args" => [4, "q"])),
                        Dict("lhs" => "h", "rhs" => Dict("op" => "*", "args" => [2, "q"])),
                        Dict("lhs" => "s", "rhs" => Dict("op" => "*", "args" => [2, "w"])),
                        Dict("lhs" => "r", "rhs" => pick("g2", 1)),
                    ],
                )
            ),
        )
        tmp = mktempdir()
        write(joinpath(tmp, "main.esm"), JSON.json(model))
        write(
            joinpath(tmp, "run.json"), JSON.json(
                Dict("esm_integrator" => "0.1.0", "model" => "main.esm", "time" => Dict("start" => 0, "duration" => 1), "schedule" => "auto")
            )
        )
        ctx = EarthSciIntegrator.plan_context(EarthSciIntegrator.read_inputs(joinpath(tmp, "run.json")), EarthSciIntegrator.DiffBackend())
        terms = EarthSciIntegrator.build_terms(ctx.model)
        @test length(terms) == 3
        @test [EarthSciIntegrator.argument_variables(ctx.model, ctx.axes, t) for t in terms] == [String[], ["M.s"], String[]]
        w = EarthSciIntegrator.unshaped_argument_warnings(ctx.model, terms)
        @test [x["variable"] for x in w] == ["M.g", "M.g2"]
        @test w[1]["code"] == "unshaped_argument"
        @test w[1]["message"] == "observed M.g is passed to an operator reference but declares no shape: if it is an array, declare its shape, or its term's locality does not count what the reference reads in it; declare \"shape\": [] if it is a scalar"
    end

    @testset "behind probes fall back to full reach (D227)" begin
        fixture = joinpath(PFIX, "argument_behind_observed")
        model = JSON.parsefile(joinpath(fixture, "model.esm"))
        model["models"]["Col"]["equations"][1]["rhs"] = Dict(
            "op" => "faq", "args" => [], "output_idx" => ["i", "k"],
            "ranges" => Dict("i" => [1, 3], "k" => [1, 4], "j" => [1, 3], "l" => [1, 5]),
            "reduce" => "max", "expr" => Dict("op" => "index", "args" => ["P", "j", "l"])
        )
        mktempdir() do dir
            write(joinpath(dir, "model.esm"), JSON.json(model))
            run = joinpath(dir, "reach.run.json")
            cp(joinpath(fixture, "reach.run.json"), run)
            p = JSON.parse(EarthSciIntegrator.plan_json(EarthSciIntegrator.plan(run)))
            @test p["operators"]["opc"]["locality"]["class"] == "global"
            @test p["operators"]["opd"]["locality"]["class"] == "column"
        end
    end

    @testset "an inlined term of an array state, cell by cell (D144)" begin
        # Inlining Col expands D(T) = dT into its summands; `k * T` reads the
        # array T elementwise, so its term is a `faq` over `_r1` ranging over
        # T's index set, written `{"from": "lev"}`, and its term document
        # loads. Rust's cell_form writes the same range.
        model = Dict(
            "esm" => "2.4.0", "metadata" => Dict("name" => "main"),
            "index_sets" => Dict("lev" => Dict("kind" => "interval", "size" => 3)),
            "models" => Dict(
                "Col" => Dict(
                    "variables" => Dict(
                        "T" => Dict("type" => "unknown", "shape" => ["lev"], "default" => 290.0),
                        "src" => Dict("type" => "parameter", "shape" => ["lev"], "default" => 0.1),
                        "k" => Dict("type" => "parameter", "default" => -1.0e-3),
                        "dT" => Dict("type" => "unknown", "shape" => ["lev"]),
                    ),
                    "equations" => [
                        Dict("lhs" => Dict("op" => "D", "args" => ["T"], "wrt" => "t"), "rhs" => "dT"),
                        Dict("lhs" => "dT", "rhs" => Dict("op" => "+", "args" => ["src", Dict("op" => "*", "args" => ["k", "T"])])),
                    ],
                )
            ),
        )
        tmp = mktempdir()
        write(joinpath(tmp, "main.esm"), JSON.json(model))
        write(
            joinpath(tmp, "run.json"), JSON.json(
                Dict("esm_integrator" => "0.1.0", "model" => "main.esm", "time" => Dict("start" => 0, "duration" => 1), "schedule" => "auto")
            )
        )
        ctx = EarthSciIntegrator.plan_context(EarthSciIntegrator.read_inputs(joinpath(tmp, "run.json")), EarthSciIntegrator.DiffBackend())
        terms = EarthSciIntegrator.build_terms(ctx.model; inline = ["Col"])
        S(e) = EarthSciAST.serialize_expression(e)
        cell = only(filter(t -> t.expr isa EarthSciAST.OpExpr && t.expr.op == "faq", terms))
        @test S(cell.expr)["ranges"] == Dict("_r1" => Dict("from" => "lev"))
        for t in terms
            @test EarthSciIntegrator.load_wire(EarthSciIntegrator.rhs_document(ctx.model, "term", [t])) isa EarthSciAST.EsmFile
        end
    end

    @testset "states of a component mounted with lift_over (esm-spec §4.7)" begin
        # A column component whose state already has a shape, mounted over
        # `x`: the mount writes its equation as a `faq` over
        # `D(index(Col.q, …))` and records no `lifted_shapes` entry, since the
        # state declares its lifted shape. The planner reads that spelling as
        # a state equation, as Rust's does, and writes `D(Col.q) = faq(…)`.
        col = Dict(
            "esm" => "2.4.0", "metadata" => Dict("name" => "col"),
            "index_sets" => Dict("lev" => Dict("kind" => "interval", "size" => 3)),
            "models" => Dict(
                "Col" => Dict(
                    "variables" => Dict(
                        "q" => Dict("type" => "unknown", "shape" => ["lev"], "default" => 2.0),
                        "k" => Dict("type" => "parameter", "default" => -0.5),
                    ),
                    "equations" => [
                        Dict(
                            "lhs" => Dict("op" => "D", "args" => ["q"], "wrt" => "t"),
                            "rhs" => Dict(
                                "op" => "faq", "args" => [], "output_idx" => ["i"], "ranges" => Dict("i" => Dict("from" => "lev")),
                                "expr" => Dict("op" => "*", "args" => ["k", Dict("op" => "index", "args" => ["q", "i"])])
                            ),
                        ),
                    ],
                )
            ),
        )
        host = Dict(
            "esm" => "2.4.0", "metadata" => Dict("name" => "host"),
            "index_sets" => Dict("x" => Dict("kind" => "interval", "size" => 2), "lev" => Dict("kind" => "interval", "size" => 3)),
            "models" => Dict("Col" => Dict("ref" => "col.esm", "lift_over" => ["x"])),
        )
        tmp = mktempdir()
        write(joinpath(tmp, "col.esm"), JSON.json(col))
        write(joinpath(tmp, "main.esm"), JSON.json(host))
        write(
            joinpath(tmp, "run.json"), JSON.json(
                Dict(
                    "esm_integrator" => "0.1.0", "model" => "main.esm", "time" => Dict("start" => 0, "duration" => 1),
                    "schedule" => "auto", "step" => Dict("dt" => 0.25)
                )
            )
        )
        inp = EarthSciIntegrator.read_inputs(joinpath(tmp, "run.json"))
        @test !haskey(inp.flat.lifted_shapes, "Col.q")
        m = EarthSciIntegrator.plan_model(inp)
        @test m.states == ["Col.q"]
        @test only(m.state_eqs)[2:3] == ("Col.q", false)
        @test m.shapes["Col.q"] == ["x", "lev"]
        plan = EarthSciIntegrator.plan(joinpath(tmp, "run.json"))
        dir = joinpath(tmp, "plan")
        EarthSciIntegrator.write_plan(plan, dir)
        p = JSON.parsefile(joinpath(dir, "plan.json"))
        ops = [o for (o, e) in p["operators"] if "Col.q" in e["writes"]]
        @test length(ops) == 1
        doc = JSON.parsefile(joinpath(dir, "derived", "$(only(ops)).rhs.esm"))
        eq = only(e for e in doc["models"]["Col"]["equations"] if e["lhs"]["op"] == "D")
        @test eq["lhs"] == Dict("op" => "D", "args" => ["Col.q"], "wrt" => "t")
        @test eq["rhs"]["op"] == "faq"
        run, _ = EarthSciIntegrator.build_plan_run(dir)
        EarthSciIntegrator.forward!(run)
        @test run.retcode == "Success"
        @test isapprox(run.u, fill(2.0 * exp(-0.5), 6); rtol = 1.0e-2)
    end

    @testset "an indexed derivative with reversed cell targets is refused" begin
        faq(body) = Dict(
            "op" => "faq", "args" => [], "output_idx" => ["i"],
            "ranges" => Dict("i" => [1, 3]), "expr" => body
        )
        reverse_i = Dict("op" => "-", "args" => [4, "i"])
        indexed_q = Dict("op" => "index", "args" => ["q", reverse_i])
        model = Dict(
            "esm" => "2.4.0", "metadata" => Dict("name" => "column"),
            "index_sets" => Dict("lev" => Dict("kind" => "interval", "size" => 3)),
            "models" => Dict(
                "Col" => Dict(
                    "variables" => Dict("q" => Dict("type" => "unknown", "shape" => ["lev"], "default" => 0.0)),
                    "equations" => [
                        Dict("lhs" => faq(Dict("op" => "D", "args" => [indexed_q], "wrt" => "t")), "rhs" => faq("i")),
                    ]
                )
            )
        )
        mktempdir() do dir
            path = joinpath(dir, "run.json")
            write(joinpath(dir, "model.esm"), JSON.json(model))
            write(
                path, JSON.json(
                    Dict(
                        "esm_integrator" => "0.1.0", "model" => "model.esm", "time" => Dict("start" => 0, "duration" => 1),
                        "schedule" => "auto", "step" => Dict("dt" => 0.25)
                    )
                )
            )
            @test refusal(() -> EarthSciIntegrator.plan(path)) == ("unsupported_indexed_derivative", "/model")
        end
    end

    @testset "an indexed derivative with transposed named axes is refused" begin
        faq(body) = Dict(
            "op" => "faq", "args" => [], "output_idx" => ["i", "j"],
            "ranges" => Dict("i" => Dict("from" => "y"), "j" => Dict("from" => "x")), "expr" => body
        )
        indexed_q = Dict("op" => "index", "args" => ["q", "i", "j"])
        lhs = faq(Dict("op" => "D", "args" => [indexed_q], "wrt" => "t"))
        # q[1,2] gets 12 by subscript, but 21 if the RHS is aligned by axis name.
        rhs = faq(Dict("op" => "+", "args" => [Dict("op" => "*", "args" => [10, "i"]), "j"]))
        model = Dict(
            "esm" => "2.4.0", "metadata" => Dict("name" => "square"),
            "index_sets" => Dict(a => Dict("kind" => "interval", "size" => 2) for a in ("x", "y")),
            "models" => Dict(
                "Grid" => Dict(
                    "variables" => Dict("q" => Dict("type" => "unknown", "shape" => ["x", "y"], "default" => 0.0)),
                    "equations" => [Dict("lhs" => lhs, "rhs" => rhs)]
                )
            )
        )
        mktempdir() do dir
            write(joinpath(dir, "model.esm"), JSON.json(model))
            path = joinpath(dir, "run.json")
            write(
                path, JSON.json(
                    Dict(
                        "esm_integrator" => "0.1.0", "model" => "model.esm", "time" => Dict("start" => 0, "duration" => 1),
                        "schedule" => "auto"
                    )
                )
            )
            inp = EarthSciIntegrator.read_inputs(path)
            @test refusal(() -> EarthSciIntegrator.plan_model(inp)) == ("unsupported_indexed_derivative", "/model")
        end
    end

    @testset "time (§7.2, D74)" begin
        m = EarthSciIntegrator.plan_model(EarthSciIntegrator.read_inputs(joinpath(PFIX, "toy_robertson", "rodas4.run.json")))
        @test EarthSciIntegrator.time_seconds(m, "1970-01-02T00:00:00Z", "/x") == 86400.0
        @test EarthSciIntegrator.time_seconds(m, "2019-07-01T00:00:00.25Z", "/x") == 1561939200.25
        @test refusal(() -> EarthSciIntegrator.time_seconds(m, "2019-02-29T00:00:00Z", "/time/end")) == ("time_invalid_date", "/time/end")
        @test refusal(() -> EarthSciIntegrator.time_seconds(m, "2019-07-01 00:00:00", "/time/end")) == ("time_invalid_date", "/time/end")
        @test EarthSciIntegrator.time_seconds(m, "2020-02-29T00:00:00Z", "/x") == 1582934400.0
        @test EarthSciIntegrator.resolve_time(m, Dict("time" => Dict("start" => 10, "duration" => "1.5 min"))) == (10.0, 100.0)
        @test EarthSciIntegrator.resolve_time(m, Dict("time" => Dict("start" => 0.1, "duration" => 0.2)))[2] === 0.1 + 0.2
        @test EarthSciIntegrator.resolve_time(m, Dict{String, Any}()) == (0.0, 40.0)
        @test EarthSciIntegrator.plan_duration(m, "2 day", "/x") == 172800.0
        @test EarthSciIntegrator.plan_duration(m, "1.1 h", "/x") === 3960.0000000000005      # §7.1: one rounding, 1.1 × 3600
        @test EarthSciIntegrator.plan_duration(m, "Kinetics.k2", "/x") == 3.0e7
        @test refusal(() -> EarthSciIntegrator.plan_duration(m, "Kinetics.y1", "/x")) == ("name_wrong_kind", "/x")
        @test refusal(() -> EarthSciIntegrator.plan_duration(m, "Nope.x", "/x")) == ("name_unresolved", "/x")
        # A duration parameter must default to a positive number of seconds.
        v = m.flat.parameters["Kinetics.k2"]
        kw = (f => getfield(v, f) for f in fieldnames(typeof(v)) if !(f in (:type, :default)))
        for d in (0.0, -1.0)
            m.flat.parameters["Kinetics.k2"] = EarthSciAST.ModelVariable(v.type; default = d, kw...)
            @test refusal(() -> EarthSciIntegrator.plan_duration(m, "Kinetics.k2", "/x")) == ("run_config_invalid", "/x")
        end
        m.flat.parameters["Kinetics.k2"] = v
    end

    @testset "the model's solver.time_span refusals (§7.2 rule 14)" begin
        code(doc) = (r = EarthSciIntegrator.model_span_refusal(doc); r === nothing ? nothing : (r.code, r.at))
        @test code(Dict("solver" => Dict("time_span" => Dict("start" => 100, "end" => 50)))) == ("time_interval_empty", "/model")
        @test code(Dict("solver" => Dict("time_span" => Dict("start" => "2021-02-30T00:00:00Z", "end" => "2021-03-02T00:00:00Z")))) ==
            ("time_invalid_date", "/model")
        @test code(
            Dict(
                "domain" => Dict("temporal" => Dict("reference_time" => "yesterday")),
                "solver" => Dict("time_span" => Dict("start" => "2021-03-01T00:00:00Z", "end" => "2021-03-02T00:00:00Z"))
            )
        ) ==
            ("time_origin_invalid", "/model")
        @test code(Dict("solver" => Dict("time_span" => Dict("start" => "noon", "end" => "2021-03-02T00:00:00Z")))) ==
            ("time_invalid_date", "/model")
        @test code(
            Dict(
                "domain" => "nowhere",
                "solver" => Dict("time_span" => Dict("start" => "2021-03-01T00:00:00Z", "end" => "2021-03-02T00:00:00Z"))
            )
        ) == ("time_origin_invalid", "/model")
        @test code(Dict("solver" => Dict("time_span" => Dict("start" => 0, "end" => 1)))) === nothing
        @test code(Dict("solver" => Dict())) === nothing
    end

    @testset "tstops on a fixed step.dt (rule 9)" begin
        @test EarthSciIntegrator.on_fixed_step(0.0, 1.0e7, 1.0e-3, 3600.0)
        @test !EarthSciIntegrator.on_fixed_step(0.0, 1.0e7, 7.0, 3600.0)
        @test EarthSciIntegrator.on_fixed_step(0.0, 1.0, 0.1, 0.3)              # 0.1 + 0.1 + 0.1 ≠ 0.3, within tolerance
        @test EarthSciIntegrator.on_fixed_step(0.0, 1.05, 0.1, 1.05)            # t_f always is one
        @test EarthSciIntegrator.on_fixed_step(0.0, 1.05, 0.1, 1.0)
        @test !EarthSciIntegrator.on_fixed_step(0.5, 2.0, 1.0, 0.75)
        for (t0, tf, dt, τ) in ((0.0, 1.0, 0.1, 0.3), (0.0, 1.05, 0.1, 1.0), (0.25, 3.0, 0.5, 1.75), (0.0, 1.0, 0.25, 0.6))
            bounds, _ = EarthSciIntegrator.macro_bounds(t0, tf, dt, [τ])
            @test EarthSciIntegrator.on_fixed_step(t0, tf, dt, τ) == (τ in bounds)
        end
    end

    @testset "shards (§7.4)" begin
        tmp = mktempdir()
        sp = ["Chem.NO", "Chem.NO2", "Chem.O3"]
        bands = Dict((s, c, k) => [BandEntry(s, x, [(1, 4)], Union{String, Int}["i"], Any["i"]) for x in sp] for s in sp, c in 0:1, k in 0:1)
        blk = Dict{String, Any}("class" => "block_diagonal", "block" => Dict{String, Any}("vars" => sp))
        model = abspath(joinpath(PFIX, "pointwise_chemistry", "model.esm"))
        function draft(sched; partition = Dict{String, Any}())
            path = joinpath(tmp, "run.json")
            write(
                path, JSON.json(
                    Dict(
                        "esm_integrator" => "0.1.0", "model" => model, "schedule" => sched, "partition" => partition,
                        "operators" => Dict("chem" => Dict("select" => Dict("components" => ["Chem", "Dep"])))
                    )
                )
            )
            return EarthSciIntegrator.plan(path; backend = HandBackend(bands = bands, structures = Dict{String, Any}("chem" => blk)))
        end
        # 4 cells, 3 per shard: 2 shards.
        d = draft(Dict("leaf" => "chem", "alg" => "Rodas4", "partition" => Dict("shard_size" => 3)))
        @test d.partition["shards"] == Dict("root" => 2)
        # A coupled node gets no shards entry; an entry naming it or its operator is refused.
        d = draft(Dict("coupled" => "chem", "alg" => "Rodas4"))
        @test d.partition["shards"] == Dict()
        @test refusal(() -> draft(Dict("coupled" => "chem", "alg" => "Rodas4", "id" => "c"); partition = Dict("shards" => Dict("chem" => 2, "c" => 3)))) ==
            ("run_config_invalid", "/partition/shards/c")
        # leaf_cells: horizontal dimensions, and the vertical one for a pointwise leaf only.
        ctx = (
            axes = Axes(["lon", "lat"], "lev"),
            model = (
                sizes = Dict("lon" => 8, "lat" => 3, "lev" => 4, "spc" => 5),
                shapes = Dict("A" => ["lon", "lat", "lev"], "B" => ["lon", "lat", "spc"]),
            ),
            ops = Dict("o" => (writes = ["A", "B"],)),
        )
        @test EarthSciIntegrator.leaf_cells(ctx, ["o"], :column) == 24
        @test EarthSciIntegrator.leaf_cells(ctx, ["o"], :pointwise) == 96
        # The lifted faq's ranges are built from the state's shape (§6.1.2).
        m = d.ctx.model
        ei, var, lifted = m.state_eqs[1]
        @test lifted && EarthSciIntegrator.lifted_ranges(m, ei, var) == (["i"], Dict("i" => Dict("from" => "cell")))
    end

    @testset "schedule helpers" begin
        # Every node of an "auto" schedule is reported at /schedule.
        auto = EarthSciIntegrator.build_snode(
            Dict("sequence" => Any[Dict("leaf" => ["a"], "alg" => "auto"), Dict("leaf" => ["b"], "alg" => "auto")]),
            "root", "/schedule", true
        )
        @test all(n -> EarthSciIntegrator.nptr(n) == "/schedule" && EarthSciIntegrator.nptr(n, "alg") == "/schedule", EarthSciIntegrator.allnodes(auto))
        mkop(name, loc) = (o = EarthSciIntegrator.PlanOperator(name, EarthSciIntegrator.Term[], nothing, "", loc, nothing, String[], String[], nothing); o)
        ops = Dict("a" => mkop("a", :pointwise), "b" => mkop("b", :stencil), "c" => mkop("c", :pointwise))
        @test EarthSciIntegrator.auto_schedule(ops, nothing) == Dict(
            "sequence" => Any[
                Dict("leaf" => ["b"], "alg" => "auto"), Dict("leaf" => ["a", "c"], "alg" => "auto"),
            ]
        )
        @test haskey(EarthSciIntegrator.auto_schedule(ops, "strang"), "strang")
        @test EarthSciIntegrator.auto_schedule(Dict("a" => ops["a"]), "strang") == Dict("leaf" => ["a"], "alg" => "auto")
        @test EarthSciIntegrator.linsolve_object("block_lu") == Dict("block_lu" => Dict("pivot" => true, "refine" => 0))
        @test EarthSciIntegrator.linsolve_object(Dict("sparse_block_lu" => Dict())) == Dict("sparse_block_lu" => Dict("refine" => 0))
        @test EarthSciIntegrator.linsolve_object("gmres") == Dict("gmres" => Dict())
        @test EarthSciIntegrator.glob_match("Chem.*", "Chem.a.b") && !EarthSciIntegrator.glob_match("Chem.*", "Dep.k") && EarthSciIntegrator.glob_match("k", "k")
        # Node paths and pointers.
        spec = Dict(
            "sequence" => Any[
                Dict(
                    "id" => "t", "strang" => Any[
                        Dict("subcycle" => Dict("leaf" => "x"), "n" => 2),
                        Dict("leaf" => "y"),
                    ]
                ),
                Dict("every" => Dict("leaf" => "z"), "period" => 5),
            ]
        )
        root = EarthSciIntegrator.build_snode(spec, "root", "/schedule", false)
        @test [(n.id, n.path, n.ptr) for n in EarthSciIntegrator.allnodes(root)] == [
            ("root", "root", "/schedule"), ("t", "root.0", "/schedule/sequence/0"),
            ("root.0.0", "root.0.0", "/schedule/sequence/0/strang/0"),
            ("root.0.0.subcycle", "root.0.0.subcycle", "/schedule/sequence/0/strang/0/subcycle"),
            ("root.0.1", "root.0.1", "/schedule/sequence/0/strang/1"), ("root.1", "root.1", "/schedule/sequence/1"),
            ("root.1.every", "root.1.every", "/schedule/sequence/1/every"),
        ]
    end
end

# D144, §5.1.2 rule 2: an inline observed that a term keeps as a reference (one
# summand, inside a product) counts as the names its definition reads, so
# `Asm.rho · Asm.th_phys` with `Asm.th_phys = Rad.heat` is owned by `Rad`, not
# by the inline assembly. The Rust counterpart is
# rules.rs inline_reference_owned_through_its_definition.
@testset "inline reference owned through its definition (D144)" begin
    par(d) = Dict("type" => "parameter", "default" => d)
    unk = Dict("type" => "unknown")
    heat(c) = Dict(
        "variables" => Dict("k" => par(1.0e-4), "T_in" => par(290.0), "heat" => unk),
        "equations" => [Dict("lhs" => "heat", "rhs" => Dict("op" => "*", "args" => [-1, "k", Dict("op" => "-", "args" => ["T_in", c])]))]
    )
    vm(a, b) = Dict("type" => "variable_map", "from" => a, "to" => b, "transform" => "param_to_var")
    model = Dict(
        "esm" => "1.3.0", "metadata" => Dict("name" => "inline_ref"),
        "models" => Dict(
            "Asm" => Dict(
                "variables" => Dict(
                    "T" => Dict("type" => "unknown", "default" => 290.0), "rho" => par(1.2),
                    "rad_heat" => par(0.0), "pbl_heat" => par(0.0), "dT" => unk, "th_phys" => unk
                ),
                "equations" => [
                    Dict("lhs" => Dict("op" => "D", "args" => ["T"], "wrt" => "t"), "rhs" => "dT"),
                    Dict("lhs" => "th_phys", "rhs" => "rad_heat"),
                    Dict("lhs" => "dT", "rhs" => Dict("op" => "+", "args" => [Dict("op" => "*", "args" => ["rho", "th_phys"]), "pbl_heat"])),
                ]
            ),
            "Rad" => heat(250), "Pbl" => heat(280)
        ),
        "coupling" => [vm("Asm.T", "Rad.T_in"), vm("Asm.T", "Pbl.T_in"), vm("Rad.heat", "Asm.rad_heat"), vm("Pbl.heat", "Asm.pbl_heat")],
        "solver" => Dict("time_span" => Dict("start" => 0, "end" => 1))
    )
    rc = Dict(
        "esm_integrator" => "0.1.0", "model" => "model.esm", "inline" => ["Asm"],
        "operators" => Dict("radiation" => Dict("select" => Dict("components" => "Rad")), "pbl" => Dict("select" => Dict("components" => "Pbl"))),
        "step" => Dict("dt" => 60),
        "schedule" => Dict("leaf" => ["radiation", "pbl"], "alg" => "ForwardEuler", "dt" => "step")
    )
    dir = mktempdir()
    write(joinpath(dir, "model.esm"), JSON.json(model))
    write(joinpath(dir, "run.json"), JSON.json(rc))
    d = EarthSciIntegrator.plan(joinpath(dir, "run.json"))
    @test [t.owner for t in d.ctx.terms] == ["Rad", "Pbl"]
end

# An unknown nothing gives a starting value (no `default`, initial condition
# or `ic` equation) is left to each run, as an inline test's
# `initial_conditions` does (D229): the planner samples it as a state that
# starts at zero, and the runtime starts it from NaN, which a run replaces.
# The same model as the Rust planner's and runtime's tests.
@testset "an unknown with no starting value (D229)" begin
    D(x) = Dict("op" => "D", "args" => [x], "wrt" => "t")
    model = Dict(
        "esm" => "1.3.0", "metadata" => Dict("name" => "unset_initial"),
        "models" => Dict(
            "M" => Dict(
                "variables" => Dict(
                    "x" => Dict("type" => "unknown", "default" => 2.0),
                    "y" => Dict("type" => "unknown"),
                    "z" => Dict("type" => "unknown"),
                    "k" => Dict("type" => "parameter", "default" => 0.5),
                ),
                "equations" => [
                    Dict("lhs" => D("x"), "rhs" => Dict("op" => "*", "args" => [-1, "k", "x"])),
                    Dict("lhs" => D("y"), "rhs" => Dict("op" => "-", "args" => ["x", "y"])),
                    Dict("lhs" => D("z"), "rhs" => 0.0),
                ]
            )
        ),
        "solver" => Dict("time_span" => Dict("start" => 0, "end" => 1))
    )
    # EarthSciAST itself refuses to build it.
    @test_throws r"E_TREEWALK_MISSING_INITIAL_VALUE|no starting value" EarthSciAST.esm_problem(model, (0.0, 1.0))
    names = ["M.x", "M.y", "M.z"]
    L = EarthSciIntegrator.DofLayout(Dict(n => i - 1 for (i, n) in enumerate(names)), Dict(n => Int[] for n in names), names)
    B = EarthSciIntegrator.build_document(EarthSciIntegrator.load_wire(model), L, (0.0, 1.0))
    @test B.u0[B.perm] == [2.0, 0.0, 0.0]
    dir = mktempdir()
    write(joinpath(dir, "model.esm"), JSON.json(model))
    rc = Dict(
        "esm_integrator" => "0.1.0", "model" => "model.esm",
        "operators" => Dict("box" => Dict("select" => Dict("variables" => ["M.x", "M.y"]))),
        "step" => Dict("dt" => 0.25),
        "schedule" => Dict("leaf" => ["box"], "alg" => "ForwardEuler", "dt" => "step")
    )
    write(joinpath(dir, "run.json"), JSON.json(rc))
    EarthSciIntegrator.write_plan(EarthSciIntegrator.plan(joinpath(dir, "run.json")), joinpath(dir, "plan"))
    run, pp = EarthSciIntegrator.build_plan_run(joinpath(dir, "plan"))
    x, y, z = (EarthSciIntegrator.variable_dofs(pp.prob, v) for v in names)
    @test pp.prob.u0[x] == [2.0]
    @test all(isnan, pp.prob.u0[y])
    # z has no selected term, but the run still needs its starting value.
    run.u0[y] .= 1.0
    @test_throws r"no starting value for M.z" EarthSciIntegrator.forward!(run)
    u0 = copy(pp.prob.u0)
    u0[y] .= 1.0
    u0[z] .= 3.0
    cfg = Dict{String, Any}("esm_integrator" => "0.1.0", "step" => pp.plan["step"], "schedule" => pp.plan["schedule"])
    r = EarthSciIntegrator.forward!(EarthSciIntegrator.build_run(cfg; tspan = pp.prob.tspan, prob = pp.prob, u0))
    @test r.retcode == "Success"
    @test all(isfinite, r.u)
    @test r.u[z] == [3.0]
end
