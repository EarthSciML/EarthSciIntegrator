# The planner on EarthSciASTDiff (spec/plan.md §5.2.2, §5.4, §5.5, §6, §8):
# every fixture case of tests/conformance/plans/fixtures/ planned with the
# production backend, checked against its expected.md (the contents it
# names) and, where there is one, its hand-written expected plan; against its
# golden `<case>.golden/` (§9: plan.json and derived/*.esm byte for byte, the
# band values as §8.2 compares them; a missing golden fails); the derived
# documents; the band-value files; and the parts the backend is built from.
# tools/plan-goldens.jl rewrites the goldens.

using EarthSciIntegrator: PlannerRefusal, DiffBackend, jcs, write_plan
import EarthSciAST, EarthSciASTDiff

@isdefined(REPO) || include("paths.jl")

function with_observed_shape_variant(f, edit, fixture, case)
    source = joinpath(PFIX, fixture)
    config = JSON.parsefile(joinpath(source, "$case.run.json"))
    model = JSON.parsefile(normpath(joinpath(source, config["model"])))
    edit(model, config)
    return mktempdir() do dir
        config["model"] = "model.esm"
        write(joinpath(dir, "model.esm"), JSON.json(model))
        path = joinpath(dir, "run.json")
        write(path, JSON.json(config))
        f(path, dir)
    end
end

@testset "Unicode band coefficient names preserve linearity" begin
    config = Dict(
        "esm_integrator" => "0.1.0", "model" => "model.esm", "time" => Dict("start" => 0, "end" => 1),
        "operators" => Dict("runoff" => Dict("select" => Dict("components" => "Runoff"))),
        "schedule" => Dict("leaf" => "runoff", "alg" => "auto"), "step" => Dict("dt" => 0.1),
    )
    # The first coefficient used to split a UTF-8 character. The last
    # two use a declared variable whose name looks like an intermediate.
    for (state, coefficient, linear) in (("h", "ηℓ_ω_s", true), ("_du_η_1", "_du_η_1", false), ("η", "_du_η_1", true))
        variables = Dict(state => Dict("type" => "unknown", "default" => 1.0))
        if state != coefficient
            variables[coefficient] = Dict("type" => "parameter", "default" => 0.5)
        end
        model = Dict(
            "esm" => "1.3.0", "metadata" => Dict("name" => "non-ascii"),
            "models" => Dict(
                "Runoff" => Dict(
                    "variables" => variables,
                    "equations" => [
                        Dict(
                            "lhs" => Dict("op" => "D", "args" => [state], "wrt" => "t"),
                            "rhs" => Dict("op" => "*", "args" => [Dict("op" => "-", "args" => [coefficient]), state]),
                        ),
                    ],
                ),
            ),
        )
        mktempdir() do dir
            write(joinpath(dir, "model.esm"), JSON.json(model))
            path = joinpath(dir, "runoff.run.json")
            write(path, JSON.json(config))
            @test EarthSciIntegrator.plan(path).ctx.ops["runoff"].structure["linear_in_u"] == linear
        end
    end
end

@testset "frozen-only bands retain nested contraction sites" begin
    # The table's bracket condition reads a[j], but its derivative is zero.
    # A frozen-only operator reports the structural site alongside the
    # ordinary and clamped table accesses, in the structure pass's order.
    model = raw"""
      {"esm":"2.4.0","metadata":{"name":"frozen_table","description":"Table contraction","license":"MIT"},
       "index_sets":{"bin":{"kind":"interval","size":3}},
       "models":{"M":{
         "variables":{"a":{"type":"unknown","shape":["bin"],"default":1.0},
                      "u":{"type":"unknown","shape":["bin"],"default":1.0},
                      "z":{"type":"unknown","shape":["bin"],"default":1.0},
                      "rate":{"type":"unknown","shape":["bin"]}},
         "equations":[
           {"lhs":{"op":"D","args":["a"],"wrt":"t"},"rhs":"a"},
           {"lhs":{"op":"D","args":["u"],"wrt":"t"},"rhs":"rate"},
           {"lhs":{"op":"D","args":["z"],"wrt":"t"},"rhs":"z"},
           {"lhs":"rate","rhs":{"op":"faq","output_idx":["i"],"args":[],
             "ranges":{"i":{"from":"bin"}},"expr":{"op":"faq","output_idx":[],"reduce":"+",
               "args":["a","z"],"ranges":{"j":{"from":"bin"}},"expr":{"op":"ifelse","args":[
                 {"op":"<=","args":[{"op":"index","args":["a","j"]},1]},
                 {"op":"index","args":["z","j"]},{"op":"index","args":["z",3]}
               ]}}}}
         ]}}}
    """
    config = JSON.parse(
        raw"""
          {"esm_integrator":"0.1.0","model":"model.esm","time":{"start":0,"end":2},
           "operators":{"table":{"select":{"variables":["M.u"]}},
                        "active":{"select":{"variables":["M.a","M.z"]}}},
           "step":{"dt":1},"schedule":{"leaf":"active","alg":"ForwardEuler","dt":"step","frozen":["table"]}}
        """
    )
    frozen_schedule = config["schedule"]
    mktempdir() do dir
        write(joinpath(dir, "model.esm"), model)
        path = joinpath(dir, "test.run.json")
        write(path, JSON.json(config))
        plan = EarthSciIntegrator.plan(path)
        structure = plan.ctx.ops["table"].structure
        @test structure["class"] == "general"
        @test !structure["linear_in_u"]
        @test [(b["col"], b["col_idx"], get(b, "contracted", [])) for b in structure["bands"]] ==
            [("M.a", ["j_j"], [["j_j", 1, 3]]), ("M.z", ["j_j"], [["j_j", 1, 3]]), ("M.z", [3], [])]
        @test !haskey(first(plan.derived), "derived/table.jacobian.esm")

        active = copy(frozen_schedule)
        delete!(active, "frozen")
        config["schedule"] = Dict("sequence" => [active, Dict("leaf" => "table", "alg" => "ForwardEuler", "dt" => "step")])
        write(path, JSON.json(config))
        plan = EarthSciIntegrator.plan(path)
        @test [b["col"] for b in plan.ctx.ops["table"].structure["bands"]] == ["M.z", "M.z"]
        # Its leaf advances it alone, so its document holds only the columns
        # of its writes (§6.2, D257).
        @test haskey(first(plan.derived), "derived/table.split_jacobian.esm")
    end

    @testset "frozen recurrence linearity" begin
        document = JSON.parse(model)
        component = document["models"]["M"]
        row = component["equations"][end]["rhs"]
        at_z = Dict("op" => "index", "args" => ["z", "i"])
        at_a = Dict("op" => "index", "args" => ["a", "i"])
        at_start = Dict("op" => "<=", "args" => ["i", 1])
        prev_i = Dict("op" => "-", "args" => ["i", 1])
        function recurrence(input, name, scale)
            lag = Dict("op" => "index", "args" => [name, prev_i])
            memory = Dict("op" => "*", "args" => [scale, lag])
            tail = Dict("op" => "+", "args" => [input, memory])
            return Dict("op" => "ifelse", "args" => [at_start, input, tail])
        end
        config["schedule"] = frozen_schedule
        mktempdir() do dir
            path = joinpath(dir, "test.run.json")
            write(path, JSON.json(config))
            for (scale, linear) in ((0.5, true), (at_a, false))
                row["expr"] = recurrence(at_z, "rate", scale)
                write(joinpath(dir, "model.esm"), JSON.json(document))
                plan = EarthSciIntegrator.plan(path)
                @test plan.ctx.ops["table"].structure["linear_in_u"] == linear
            end

            # A lag coefficient also matters when another recurrence reads its row.
            component["variables"]["upstream"] = Dict("type" => "unknown", "shape" => ["bin"])
            upstream = deepcopy(row)
            push!(component["equations"], Dict("lhs" => "upstream", "rhs" => upstream))
            at_upstream = Dict("op" => "index", "args" => ["upstream", "i"])
            row["expr"] = recurrence(at_upstream, "rate", 0.25)
            for (scale, linear) in ((0.5, true), (at_a, false))
                upstream["expr"] = recurrence(at_z, "upstream", scale)
                write(joinpath(dir, "model.esm"), JSON.json(document))
                plan = EarthSciIntegrator.plan(path)
                @test plan.ctx.ops["table"].structure["linear_in_u"] == linear
            end
        end
    end
end

@testset "observed shapes inferred from their definitions" begin
    function broadcast_coefficient(model, config)
        eq = only(e for e in model["models"]["Mtc"]["equations"] if e["lhs"] == "kg")
        eq["rhs"]["op"] = "broadcast"
        eq["rhs"]["fn"] = "*"
        config["operators"]["map_kg"] = Dict("map" => Dict("Host.a" => "Mtc.kg"))
        push!(config["schedule"]["sequence"], Dict("map" => "map_kg"))
        return nothing
    end
    with_observed_shape_variant(broadcast_coefficient, "held_lifted_observed", "split") do path, dir
        write_plan(EarthSciIntegrator.plan(path), dir)
        rhs = JSON.parsefile(joinpath(dir, "derived", "transfer.rhs.esm"))
        @test rhs["models"]["Mtc"]["variables"]["kg"]["shape"] == ["x", "y"]
        for name in ("transfer.held.esm", "map_kg.map.esm")
            doc = JSON.parsefile(joinpath(dir, "derived", name))
            @test doc["models"]["FrozenEval"]["variables"]["frozen_1"]["shape"] == ["x", "y"]
        end
    end

    remove_nu_shape(model, _) = delete!(model["models"]["Picard"]["variables"]["nu"], "shape")
    with_observed_shape_variant(remove_nu_shape, "toy_picard_roots", "l1_by_face") do path, dir
        write_plan(EarthSciIntegrator.plan(path), dir)
        p = JSON.parsefile(joinpath(dir, "plan.json"))
        @test p["schedule"]["method"]["converged"]["norm"] == Dict("l1_by" => "face", "stride" => 2, "count" => 2)
    end

    function use_cell_measure(model, config)
        salt = model["models"]["Salt"]
        salt["variables"]["cell_measure"] = Dict("type" => "unknown")
        push!(
            salt["equations"], Dict(
                "lhs" => "cell_measure", "rhs" => Dict(
                    "op" => "faq", "args" => [], "output_idx" => ["i"],
                    "ranges" => Dict("i" => Dict("from" => "cell")), "expr" => 1.0
                )
            )
        )
        config["schedule"]["method"]["relax"]["measure"]["Salt.E"] = "Salt.cell_measure"
        return nothing
    end
    with_observed_shape_variant(use_cell_measure, "box_relax_group", "grouped") do path, _
        err = try
            EarthSciIntegrator.plan(path)
            nothing
        catch e
            e
        end
        @test err isa PlannerRefusal && (err.code, err.at) == ("solve_relax_invalid", "/schedule/method/relax/measure/Salt.E")
    end
end

@testset "relax last_pass (D221)" begin
    # Its observed joins the frozen observeds after the relax parts; a target
    # that is not a state, one that is the node's unknown, and an observed of
    # another shape are refused.
    function planned_frozen(edit)
        return with_observed_shape_variant(edit, "box_relax_last", "last") do path, dir
            out = joinpath(dir, "plan")
            EarthSciIntegrator.write_plan(EarthSciIntegrator.plan(path), out)
            JSON.parsefile(joinpath(out, "plan.json"))["operators"]["salt"]["frozen"]
        end
    end
    @test planned_frozen((m, c) -> nothing) == ["Salt.L", "Salt.phi", "Salt.small", "Salt.full"]
    @test planned_frozen((m, c) -> (c["schedule"]["method"]["relax"]["last_pass"] = Dict("Salt.W" => "Salt.S"))) ==
        ["Salt.L", "Salt.phi", "Salt.small", "Salt.full", "Salt.S"]
    frozen = planned_frozen() do _, config
        first = deepcopy(config["schedule"])
        first["method"]["relax"]["last_pass"]["Salt.W"] = "Salt.S"
        second = deepcopy(first)
        second["method"]["relax"]["last_pass"]["Salt.W"] = "Salt.g"
        config["schedule"] = Dict("sequence" => [first, second])
    end
    @test frozen == ["Salt.L", "Salt.phi", "Salt.small", "Salt.full", "Salt.S", "Salt.g"]
    function refused(key, value, scalar_observed)
        edit = function (model, config)
            if scalar_observed
                salt = model["models"]["Salt"]
                salt["variables"]["one"] = Dict("type" => "unknown")
                push!(salt["equations"], Dict("lhs" => "one", "rhs" => 1.0))
            end
            config["schedule"]["method"]["relax"]["last_pass"] = Dict(key => value)
            return nothing
        end
        return with_observed_shape_variant(edit, "box_relax_last", "last") do path, _
            err = try
                EarthSciIntegrator.plan(path)
                nothing
            catch e
                e
            end
            err isa PlannerRefusal ? (err.code, err.at) : err
        end
    end
    @test refused("Salt.K", "Salt.L", false) == ("name_wrong_kind", "/schedule/method/relax/last_pass/Salt.K")
    @test refused("Salt.E", "Salt.L", false) == ("name_wrong_kind", "/schedule/method/relax/last_pass/Salt.E")
    @test refused("Salt.W", "Salt.T", false) == ("name_wrong_kind", "/schedule/method/relax/last_pass/Salt.W")
    @test refused("Salt.W", "Salt.one", true) == ("solve_relax_invalid", "/schedule/method/relax/last_pass/Salt.W")
end

"""
Whether plan files validate against spec/schemas/plan.schema.json, by
Python's jsonschema (which resolves its reference into the run-config
schema); `nothing` when python3 with jsonschema ≥ 4.18 is not available.
"""
function plans_validate(files)
    validator = """
    import json, pathlib, sys
    from jsonschema import Draft202012Validator
    from referencing import Registry, Resource
    schemas = [json.load(open(p)) for p in pathlib.Path(sys.argv[1]).glob("*.schema.json")]
    registry = Registry().with_resources((s["\$id"], Resource.from_contents(s)) for s in schemas)
    schema = json.load(open(pathlib.Path(sys.argv[1]) / "plan.schema.json"))
    bad = 0
    for path in sys.argv[2:]:
        errs = list(Draft202012Validator(schema, registry=registry).iter_errors(json.load(open(path))))
        if errs:
            bad += 1
            print(path, errs[0].message)
    sys.exit(1 if bad else 0)
    """
    python = Sys.which("python3")
    (python !== nothing && success(`$python -c "import jsonschema, referencing"`)) || return nothing
    return success(pipeline(`$python -c $validator $(joinpath(REPO, "spec", "schemas")) $files`; stdout, stderr))
end

"""
Why the golden's band-value file `want` for operator `o` of plan draft `d`
does not match the Julia planner's bands (spec/plan.md §8.2), or `nothing`
when it does. As the Rust harness does, the band Jacobian is evaluated at
each sample's own `t` and `u`, so this run need not reproduce the golden's
sampled states bit for bit; it must have the file's structural (row, column)
key set, and each value must be within ``10^{-10} M_r`` of the file's,
``M_r`` the largest magnitude in row ``r`` of either. The file itself must
have the form §8.2 gives it: one sample per quantile of §5.5.1 at that
quantile's `t`, a `u` naming every DOF and nothing else, and no (row,
column) listed twice.
"""
function golden_bandvalues_mismatch(d, o, want)
    b, ctx = d.ctx.backend, d.ctx
    L = EarthSciIntegrator.layout!(b, ctx)
    B = EarthSciIntegrator.jac_built!(b, ctx, ctx.ops[o])
    t0, tf = ctx.time
    quantiles = (0.25, 0.5, 0.75)
    samples = want["samples"]
    length(samples) == length(quantiles) || return "$(length(samples)) samples, §5.5.1 has $(length(quantiles))"
    for (k, (s, q)) in enumerate(zip(samples, quantiles))
        s["t"] == t0 + (tf - t0) * q || return "sample $k: t is $(s["t"]), quantile $q of the interval is $(t0 + (tf - t0) * q)"
        Set(keys(s["u"])) == Set(L.names) || return "sample $k: u does not name exactly the model's DOFs"
        u = Float64[s["u"][n] for n in L.names]
        # §8.2: a model with data-fed parameters carries each sample's forcing,
        # at every element of the used ones, and is evaluated there.
        m = ctx.model
        F = nothing
        if isempty(m.forcing)
            haskey(s, "forcing") && return "sample $k: forcing given for a model without data-fed parameters"
        else
            haskey(s, "forcing") || return "sample $k: no forcing"
            names = Dict{String, Tuple{String, Int}}()
            for n in EarthSciIntegrator.used_forcing(m)
                ext = Int[m.sizes[X] for X in m.forcing[n].shape]
                for (i, c) in enumerate(EarthSciIntegrator.cells(ext))
                    names[EarthSciIntegrator.element_name(n, c)] = (n, i)
                end
            end
            Set(keys(s["forcing"])) == Set(keys(names)) || return "sample $k: forcing does not name exactly the used data-fed parameters' elements"
            F = Dict{String, Vector{Float64}}(n => zeros(length(EarthSciIntegrator.cells(Int[m.sizes[X] for X in m.forcing[n].shape]))) for n in EarthSciIntegrator.used_forcing(m))
            for (e, (n, i)) in names
                F[n][i] = Float64(s["forcing"][e])
            end
        end
        # §5.4.1: a held operator's held states take their values at this
        # sample, as the planner set them when it wrote the golden.
        EarthSciIntegrator.hold!(b, ctx, ctx.ops[o], u, Float64(s["t"]), F)
        JB = EarthSciIntegrator.band_jacobian(B, b.ops[o].points, u, Float64(s["t"]), F)
        G = Dict((L.names[r], L.names[c]) => v for ((r, c), v) in JB)
        W = Dict{Tuple{String, String}, Float64}()
        for e in s["entries"]
            haskey(W, (e[1], e[2])) && return "sample $k: ($(e[1]), $(e[2])) is listed twice"
            W[(e[1], e[2])] = Float64(e[3])
        end
        extra = setdiff(keys(G), keys(W))
        isempty(extra) || return "sample $k: $(first(extra)) is in the band pattern, not in the golden"
        absent = setdiff(keys(W), keys(G))
        isempty(absent) || return "sample $k: $(first(absent)) is in the golden, not in the band pattern"
        M = Dict{String, Float64}()
        for ((r, _), v) in Iterators.flatten((G, W))
            M[r] = max(get(M, r, 0.0), abs(v))
        end
        for (key, v) in G
            abs(v - W[key]) <= 1.0e-10 * M[key[1]] || return "sample $k: $key is $v, $(W[key]) in the golden"
        end
    end
    return nothing
end

"""The numbers of `const` values in a parsed document `x` written as integral floats, which §2.2 writes as integers."""
function integral_float_consts(x, out = Float64[])
    if x isa AbstractDict
        get(x, "op", nothing) == "const" && _floats!(out, get(x, "value", nothing))
        foreach(v -> integral_float_consts(v, out), values(x))
    elseif x isa AbstractVector
        foreach(v -> integral_float_consts(v, out), x)
    end
    return out
end
_floats!(out, y::AbstractVector) = (foreach(z -> _floats!(out, z), y); out)
_floats!(out, y::AbstractFloat) = (isinteger(y) && push!(out, y); out)
_floats!(out, y) = out

"""Every fixture case, `(fixture, case)`, in code-point order."""
fixture_cases() = [
    (f, c[1:(end - length(".run.json"))]) for f in sort!(readdir(PFIX)) for c in sort!(readdir(joinpath(PFIX, f)))
        if endswith(c, ".run.json")
]

# What each case's expected.md says of its operators: (locality, stiffness,
# structure class, the structure key of its locality or nothing).
const FOOTPRINT_PPM = [[-3, 0], [-2, 0], [-1, 0], [0, 0], [1, 0], [2, 0]]
const FOOTPRINT_RESEACT = [[-3, 0], [-2, 0], [-1, 0], [0, -1], [0, 0], [1, 0], [2, 0]]
const FULL3 = [[i, j] for i in 1:3 for j in 1:3]
block(vars, pattern, lu = pattern; ordering = collect(1:length(vars))) =
    Dict("block" => Dict("vars" => vars, "ordering" => ordering, "pattern" => pattern, "lu_pattern" => lu))
const CHEM3 = ["Chem.NO", "Chem.NO2", "Chem.O3"]
const EXPECTED_OPERATORS = Dict(
    "forced_column/named" => Dict(
        "default_column" => ("column", ("stiff", "run_config"), "general", Dict("column" => Dict("axis" => "lev", "kl" => 3, "ku" => 3))),
        "default_pointwise" => ("pointwise", ("nonstiff", "gershgorin"), "block_diagonal", block(["Col.c"], [[1, 1]])),
    ),
    "column_contraction/auto" => Dict(
        "default_column" => ("column", ("stiff", "gershgorin"), "general", Dict("column" => Dict("axis" => "lev", "kl" => 4, "ku" => 4))),
    ),
    "emission_compose/named" => Dict(
        "chemistry" => (
            "pointwise", ("nonstiff", "run_config"), "block_diagonal",
            block(["Chem.A", "Chem.B", "Chem.C", "Chem.q"], [[1, 1], [2, 1], [2, 2], [3, 2], [3, 3], [4, 4]]),
        ),
    ),
    "interp_slope/named" => Dict(
        "chemistry" => ("pointwise", ("nonstiff", "run_config"), "block_diagonal", block(["Chem.z"], [[1, 1]])),
    ),
    "array_product/named" => Dict(
        "decay" => ("pointwise", ("stiff", "run_config"), "block_diagonal", block(["Box.x"], [[1, 1]])),
    ),
    "cross_component_term/by-owner" => Dict(
        "chemistry" => ("pointwise", ("stiff", "run_config"), "block_diagonal", block(["Chem.NO", "Chem.O3"], [[1, 1], [1, 2], [2, 1], [2, 2]])),
        "deposition" => ("pointwise", ("stiff", "run_config"), "block_diagonal", block(["Chem.NO"], [[1, 1]])),
        "scavenging" => ("pointwise", ("stiff", "run_config"), "block_diagonal", block(["Chem.O3"], [[1, 1]])),
    ),
    "cross_component_term/by-readers" => Dict(
        "chemistry" => ("pointwise", ("stiff", "run_config"), "block_diagonal", block(["Chem.NO", "Chem.O3"], [[1, 1], [1, 2], [2, 1], [2, 2]])),
        "deposition" => ("pointwise", ("stiff", "run_config"), "block_diagonal", block(["Chem.NO"], [[1, 1]])),
        "scavenging" => ("pointwise", ("stiff", "run_config"), "block_diagonal", block(["Chem.O3"], [[1, 1]])),
    ),
    "periodic_stencil/auto" => Dict(
        "default_stencil" => ("stencil", ("nonstiff", "gershgorin"), "general", Dict("stencil" => Dict("footprint" => FOOTPRINT_PPM))),
    ),
    "periodic_stencil/partitioned" => Dict(
        "transport" => ("stencil", ("nonstiff", "run_config"), "general", Dict("stencil" => Dict("footprint" => FOOTPRINT_PPM))),
    ),
    "pointwise_chemistry/auto" => Dict(
        "default_pointwise" => ("pointwise", ("stiff", "reaction_systems"), "block_diagonal", block(CHEM3, FULL3)),
    ),
    "pointwise_chemistry/named" => Dict(
        "chemistry" => ("pointwise", ("stiff", "reaction_systems"), "block_diagonal", block(CHEM3, FULL3)),
    ),
    "reseact_shaped/auto" => Dict(
        "default_stencil" => ("stencil", ("nonstiff", "gershgorin"), "general", Dict("stencil" => Dict("footprint" => FOOTPRINT_RESEACT))),
        "default_column" => ("column", ("nonstiff", "gershgorin"), "general", Dict("column" => Dict("axis" => "lev", "kl" => 3, "ku" => 3))),
        "default_pointwise" => ("pointwise", ("stiff", "reaction_systems"), "block_diagonal", block(CHEM3, FULL3)),
    ),
    "reseact_shaped/named" => Dict(
        "transport" => ("stencil", ("nonstiff", "run_config"), "general", Dict("stencil" => Dict("footprint" => FOOTPRINT_RESEACT))),
        "mixing" => ("column", ("nonstiff", "gershgorin"), "general", Dict("column" => Dict("axis" => "lev", "kl" => 3, "ku" => 3))),
        "chemistry" => ("pointwise", ("stiff", "run_config"), "block_diagonal", block(CHEM3, FULL3)),
    ),
    "toy_advection_reaction/strang" => Dict(
        "transport" => ("stencil", ("nonstiff", "run_config"), "general", Dict("stencil" => Dict("footprint" => [[-1], [0]]))),
        "reaction" => ("pointwise", ("stiff", "run_config"), "block_diagonal", block(["Reaction.A", "Reaction.B"], [[1, 1], [1, 2], [2, 1], [2, 2]])),
    ),
    "unnamed_lift/auto" => Dict(
        "default_pointwise" => ("pointwise", ("stiff", "reaction_systems"), "block_diagonal", block(CHEM3, FULL3)),
    ),
    "inverse_decay/auto" => Dict(
        "default_pointwise" => ("pointwise", ("nonstiff", "gershgorin"), "block_diagonal", block(["M.x"], [[1, 1]])),
    ),
    "toy_photostationary_cells/kvaerno4" => Dict(
        "photochemistry" => ("pointwise", ("stiff", "run_config"), "block_diagonal", block(["Photo.NO", "Photo.NO2", "Photo.O3"], FULL3)),
    ),
    "toy_robertson/rodas4" => Dict(
        "kinetics" => (
            "pointwise", ("stiff", "run_config"), "block_diagonal",
            block(["Kinetics.y1", "Kinetics.y2", "Kinetics.y3"], [[1, 1], [1, 2], [1, 3], [2, 1], [2, 2], [2, 3], [3, 2], [3, 3]]),
        ),
    ),
)
# `linear_in_u` and `depends_on_t` where expected.md names them.
const EXPECTED_FLAGS = Dict(
    "forced_column/named" => Dict("default_column" => (true, true), "default_pointwise" => (true, false)),
    "toy_photostationary_cells/kvaerno4" => Dict("photochemistry" => (false, true)),
    "toy_robertson/rodas4" => Dict("kinetics" => (false, false)),
    "toy_advection_reaction/strang" => Dict("transport" => (true, false), "reaction" => (true, false)),
    "periodic_stencil/auto" => Dict("default_stencil" => (true, false)),
    "column_contraction/auto" => Dict("default_column" => (true, false)),
    "emission_compose/named" => Dict("chemistry" => (true, false)),
    "interp_slope/named" => Dict("chemistry" => (false, false)),
    "pointwise_chemistry/auto" => Dict("default_pointwise" => (false, false)),
    "unnamed_lift/auto" => Dict("default_pointwise" => (false, false)),
    "inverse_decay/auto" => Dict("default_pointwise" => (false, false)),
    "reseact_shaped/named" => Dict("transport" => (true, false), "mixing" => (true, false), "chemistry" => (false, false)),
)

const PLAN_FILES = String[]

function round_trip_document!(cache, bytes)
    return get!(cache, bytes) do
        parsed = EarthSciAST.load_string(bytes)
        (parsed, EarthSciAST.serialize_esm_file(parsed))
    end
end

@testset "planner on EarthSciASTDiff" begin
    @testset "sampled states (§5.5.1)" begin
        r = EarthSciIntegrator.splitmix_unit
        @test r(1, 0) == 0.766301757339086
        @test r(1, 1) == 0.12603102042098713
        @test r(2, 0) == 0.905065227878185
        @test r(3, 2) == 0.03750424614895098
        # The forcing stream (§5.5.1): sample indices 4, 5, 6.
        @test r(4, 0) == 0.5689035232967019
        @test r(4, 1) == 0.4280676132950757
        @test r(5, 0) == 0.7116989708490432
        @test r(6, 2) == 0.7714896152704298
        F = EarthSciIntegrator.sampled_forcing(["b", "a"], Dict("a" => [2.0, 3.0], "b" => fill(-1.0)))
        @test length(F) == 3 && F[2]["a"] == [2.0 * (0.5 + r(5, 0)), 3.0 * (0.5 + r(5, 1))] && F[2]["b"] == [-(0.5 + r(5, 2))]
        S = EarthSciIntegrator.sampled_states([2.0, 0.0, -1.0], (10.0, 30.0))
        @test [t for (t, _) in S] == [15.0, 20.0, 25.0]
        @test S[1][2] == [2.0 * (0.5 + r(1, 0)), 1.0 * (0.5 + r(1, 1)), -1.0 * (0.5 + r(1, 2))]
    end

    @testset "band points and the Gershgorin bound" begin
        L = EarthSciIntegrator.DofLayout(Dict("a" => 0, "b" => 3), Dict("a" => [3], "b" => Int[]), ["a[1]", "a[2]", "a[3]", "b"])
        bands = [
            BandEntry("a", "a", [(1, 3)], Union{String, Int}["i"], Any[Dict{String, Any}("op" => "+", "args" => Any["i", 1])]),
            BandEntry("a", "a", [(1, 3)], Union{String, Int}["i"], Any["k"], [("k", 1, 3)]),
            BandEntry("b", "a", Tuple{Int, Int}[], Union{String, Int}[], Any[2]),
        ]
        pts = EarthSciIntegrator.band_points(L, bands)
        # Band 1's row 3 reads a[4], a ghost; band 2 has a point per (row, contracted) cell.
        @test pts[1:2] == [(1, 1, 1, 2), (1, 2, 2, 3)]
        @test length(pts) == 2 + 9 + 1 && pts[end] == (3, 1, 4, 2)
        @test (2, 4, 1, 2) in pts              # field cell (1, 2) of the 3 × 3 field: row a[1], column a[2]
        # A `where` guard drops the cells it excludes (EarthSciASTDiff's `_all_points`).
        g = BandEntry(
            "a", "a", [(1, 3)], Union{String, Int}["i"], Any["i"], Tuple{String, Int, Int}[],
            Dict{String, Any}("op" => ">", "args" => Any["i", 1])
        )
        @test EarthSciIntegrator.band_points(L, [g]) == [(1, 2, 2, 2), (1, 3, 3, 3)]
        @test BandEntry(Dict{String, Any}("row" => "a", "col" => "a", "rows" => [[1, 3]], "row_idx" => ["i"], "col_idx" => ["i"], "where" => g.guard)).guard == g.guard
        # A column index gathering from a constant table is folded first (`_fold_const_gathers`).
        nbr = Dict{String, Any}("op" => "index", "args" => Any[Dict{String, Any}("op" => "const", "args" => Any[], "value" => Any[3, 1, 2]), "i"])
        @test EarthSciIntegrator.band_points(L, [BandEntry("a", "a", [(1, 3)], Union{String, Int}["i"], Any[nbr])]) ==
            [(1, 1, 1, 3), (1, 2, 2, 1), (1, 3, 3, 2)]
        # A column index holding an operator reference (`a[clamp3(i + 1)]`,
        # esm-jacobian-spec §3.6) is evaluated as a call of the definition in
        # the band's registry, never expanded.
        ref = Dict{String, Any}(
            "op" => "apply_operator", "args" => Any[], "name" => "clamp3",
            "bindings" => Dict{String, Any}("j" => Dict{String, Any}("op" => "+", "args" => Any["i", 1]))
        )
        ops = Dict{String, Any}("clamp3" => Dict{String, Any}("params" => ["j"], "body" => Dict{String, Any}("op" => "min", "args" => Any["j", 3])))
        rb = [BandEntry("a", "a", [(1, 3)], Union{String, Int}["i"], Any[ref])]
        @test EarthSciIntegrator.band_points(L, rb; operators = ops) == [(1, 1, 1, 2), (1, 2, 2, 3), (1, 3, 3, 3)]
        @test_throws ErrorException EarthSciIntegrator.band_points(L, rb)
        # Pass a literal table through two operators. The guard excludes
        # the third row, where the lookup would otherwise be out of bounds.
        op(name, args...) = Dict{String, Any}("op" => name, "args" => Any[args...])
        call(name, bindings) = merge(op("apply_operator"), Dict("name" => name, "bindings" => bindings))
        table = merge(op("const"), Dict("value" => [2, 1]))
        ops["gather"] = Dict("params" => ["table", "k"], "body" => op("index", "table", "k"))
        ops["lookup"] = Dict("params" => ["k"], "body" => call("gather", Dict("table" => table, "k" => "k")))
        ops["in_table"] = Dict("params" => ["k"], "body" => op("<=", "k", 2))
        guarded = BandEntry(
            "a", "a", [(1, 3)], Union{String, Int}["i"], Any[call("lookup", Dict("k" => "i"))],
            Tuple{String, Int, Int}[], call("in_table", Dict("k" => "i"))
        )
        @test EarthSciIntegrator.band_points(L, [guarded]; operators = ops) == [(1, 1, 1, 2), (1, 2, 2, 1)]
        # A column index or guard is evaluated once per value of the names it
        # reads; every point still gets what evaluating it there gives.
        function one_by_one(b, ops)
            out = Tuple{Vector{Int}, Vector{Int}, Vector{Int}}[]
            ccells = EarthSciIntegrator.box_cells([(lo, hi) for (_, lo, hi) in b.contracted])
            for cell in EarthSciIntegrator.box_cells(b.rows), cc in ccells
                bind = Dict{String, Float64}(r => cell[d] for (d, r) in enumerate(b.row_idx) if r isa String)
                for (j, (n, _, _)) in enumerate(b.contracted)
                    bind[n] = cc[j]
                end
                ev(x) = EarthSciIntegrator.eval_value(EarthSciIntegrator.index_expr(x), bind, ops)
                b.guard === nothing || ev(b.guard) != 0 || continue
                push!(out, (cell, cc, Int[Int(round(ev(x))) for x in b.col_idx]))
            end
            return out
        end
        ops["shift"] = Dict("params" => ["k"], "body" => op("+", "k", 1))
        memo_bands = [
            # A fixed row index, an offset and a column index that reads two
            # names, under a guard that reads one.
            BandEntry(
                "a", "a", [(1, 5), (2, 2), (1, 3)], Union{String, Int}["k", 2, "c"],
                Any[op("+", op("*", op("-", "k", 1), 3), "c"), op("+", "k", -1), 4], Tuple{String, Int, Int}[], op(">=", "k", 2)
            ),
            # A contracted name, and a name bound by two row dimensions (the
            # last binding wins).
            BandEntry("a", "a", [(1, 3), (2, 4)], Union{String, Int}["i", "i"], Any["j", op("+", "i", 0)], [("j", 1, 2)]),
            # A reference, read as reading every name.
            BandEntry("a", "a", [(1, 4), (1, 2)], Union{String, Int}["i", "m"], Any[call("shift", Dict("k" => "i")), "m"]),
        ]
        for b in memo_bands
            walked = Tuple{Vector{Int}, Vector{Int}, Vector{Int}}[]
            EarthSciIntegrator.walk_band_points(b, ops) do cell, cc, col
                push!(walked, (collect(cell), collect(cc), col))
                return true
            end
            @test !isempty(walked) && walked == one_by_one(b, ops)
        end
        large = BandEntry(
            "a", "b", [(1, 512)], Union{String, Int}["i"],
            Any[op("+", "i", "j"), call("lookup", Dict("k" => op("-", "j", 1)))],
            [("j", 1, 512), ("k", 1, 2)], op(">=", "j", 2)
        )
        binding = EarthSciIntegrator.BandBinding(large)
        budget = EarthSciIntegrator.BAND_CACHE_SLOTS
        @test isempty(EarthSciIntegrator.BandIndexValues(large.col_idx[1], binding, budget).values)
        @test length(EarthSciIntegrator.BandIndexValues(large.guard, binding, budget).values) == 512
        # The lookup would fail at j = 1 if the guard were applied late,
        # and at j = 4 if the walk continued after the visitor stopped.
        walked = Tuple{Vector{Int}, Vector{Int}, Vector{Int}}[]
        complete = EarthSciIntegrator.walk_band_points(large, ops) do cell, cc, col
            push!(walked, (cell, cc, col))
            return length(walked) < 2
        end
        @test !complete
        @test walked == [([1], [2, 1], [3, 2]), ([1], [3, 1], [4, 1])]
        # A state over an empty index set has no DOF.
        L0 = EarthSciIntegrator.DofLayout(Dict("a" => 0, "e" => 3, "z" => 3), Dict("a" => [3], "e" => [0], "z" => Int[]), ["a[1]", "a[2]", "a[3]", "z"])
        @test EarthSciIntegrator.state_dofs(L0, ["e"]) == Int[]
        @test EarthSciIntegrator.state_dofs(L0, ["e", "z"]) == [4]
        J = Dict((1, 2) => -2.0, (1, 1) => 1.5, (2, 1) => 0.5, (4, 2) => 3.0)
        @test EarthSciIntegrator.gershgorin(J, [1, 2, 3]) == 3.5
        @test EarthSciIntegrator.gershgorin(J, [3]) == 0.0
    end

    cases = fixture_cases()
    frozen_cases = ("frozen", "frozen_auto")
    @test all(case -> ("assembly_inline", case) in cases, frozen_cases)
    # Keep only the drafts inspected by the focused checks below. The tests
    # that mutate a planner backend still construct their own drafts.
    reused_cases = (
        "assembly_inline/together", "assembly_inline/together_scaled", "cell_block_wide/rodas4",
        "column_contraction/auto", "forced_column/named", "periodic_stencil/auto",
        "pointwise_chemistry/auto", "reseact_shaped/named", "toy_advection_reaction/strang", "toy_robertson/rodas4",
    )
    fixture_drafts = Dict{String, EarthSciIntegrator.PlanDraft}()
    round_trip_documents = Dict{String, Tuple{EarthSciAST.EsmFile, Dict{String, Any}}}()
    round_trip_builds = Dict{Any, EarthSciIntegrator.BuiltDocument}()
    previous_fixture = ""
    @testset "fixture $fixture/$case" for (fixture, case) in cases
        if fixture != previous_fixture
            empty!(round_trip_documents)
            empty!(round_trip_builds)
            previous_fixture = fixture
        end
        key = "$fixture/$case"
        # `validate = "full"` (D188): the band-value files need ForwardDiff's
        # values, which only the numerical checks compute.
        d = EarthSciIntegrator.plan(joinpath(PFIX, fixture, "$case.run.json"); validate = "full")
        key in reused_cases && (fixture_drafts[key] = d)
        dir = mktempdir()
        write_plan(d, dir; bandvalues = true)
        text = read(joinpath(dir, "plan.json"), String)
        p = JSON.parse(text)
        @test jcs(p) == text
        push!(PLAN_FILES, joinpath(dir, "plan.json"))
        # The report's `warnings` (§5.2.1), the same in every planner: those
        # of `<case>.expected-warnings.json`, or none without one.
        wfile = joinpath(PFIX, fixture, "$case.expected-warnings.json")
        @test JSON.parsefile(joinpath(dir, "plan.report.json"))["warnings"] ==
            (isfile(wfile) ? JSON.parsefile(wfile) : Any[])
        exp = joinpath(PFIX, fixture, "$case.expected-plan.json")
        if isfile(exp)
            e = JSON.parse(read(exp, String))
            for (path, x) in e["derived"]
                x["sha256"] = p["derived"][path]["sha256"]
            end
            @test text == jcs(e)
        end
        # Map operators (D132) have no structure; their documents are checked below.
        maps = sort!([o for (o, e) in p["operators"] if e["kind"] == "map"])
        # Mapped algebraic operators (D200) have neither structure nor documents.
        mapped = [o for (o, e) in p["operators"] if e["kind"] == "mapped"]
        limits = sort!([String(x["operator"]) for (_, x) in p["derived"] if x["kind"] == "limit"])
        abstols = EarthSciIntegrator.abstol_names(EarthSciIntegrator.allnodes(EarthSciIntegrator.build_snode(p["schedule"], "root", "/schedule", false)))
        ops = sort!([o for o in keys(p["operators"]) if !(o in maps) && !(o in mapped)])
        # A stencil operator's footprint reads the pattern its radius reads
        # (§5.2.2, §5.4): on each horizontal axis its offsets reach exactly
        # the radius, -l to u.
        if any(o -> haskey(p["operators"][o]["structure"], "stencil"), ops)
            for o in ops
                st = p["operators"][o]["structure"]
                haskey(st, "stencil") || continue
                rad = p["operators"][o]["locality"]["radius"]
                for (i, X) in enumerate(d.ctx.axes.horizontal)
                    offs = [v[i] for v in st["stencil"]["footprint"]]
                    @test (-minimum(offs), maximum(offs)) == Tuple(rad[X])
                end
            end
        end
        # Derived documents (§6, §7.7): one rhs and one jacobian per operator, hashed as written.
        # An algebraic operator's first document is its residual document (§6.4).
        first_kind(o) = p["operators"][o]["kind"] == "algebraic" ? "residual" : "rhs"
        # A solving node that names observeds adds the frozen documents (§6.5):
        # a frozen residual document, and with `frozen_bands` (picard) a frozen
        # Jacobian document.
        frozen_kinds(o) = haskey(p["operators"][o], "frozen_bands") ? ("frozen_residual", "frozen_jacobian") :
            haskey(p["derived"], "derived/$o.frozen_residual.esm") ? ("frozen_residual",) : ()
        # With `adjoint`, an algebraic operator's parameter products (§6.6,
        # D127), each named by its plan-entry io.
        # §6.6: parameter products, and the second-order products of an
        # operator a Rosenbrock leaf advances (M4, D130).
        product_kinds(o) = Tuple(
            k for k in ("vjp", "frozen_vjp", "vjp_u", "hess_u", "hess_p", "ft_vjp_u", "ft_vjp_p", "vjp_forcing", "hess_forcing", "ft_vjp_forcing") if haskey(p["operators"][o], k)
        )
        # A time-derivative document (§6.7, D102) for each operator with structure.time_bands.
        time_kinds(o) = haskey(p["operators"][o]["structure"], "time_bands") ? ("time_derivative",) : ()
        # An operator the schedule runs only frozen has no Jacobian document,
        # no `band_model` check and no band values (D151).
        fonly = EarthSciIntegrator.frozen_only(EarthSciIntegrator.build_snode(p["schedule"], "root", "/schedule", false))
        # §6.2 (D257): without an adjoint, an operator whose every use reads
        # only its own columns, some band of which reads another column, has
        # the restricted `split_jacobian` document.
        function jac_kinds(o)
            o in fonly && return ()
            e = p["operators"][o]
            w = String.(e["writes"])
            own = !haskey(p, "checkpoint_schedule") && EarthSciIntegrator.own_columns_only(p["schedule"], o, w) &&
                any(b -> !(b["col"] in w), e["structure"]["bands"])
            return (own || haskey(p["derived"], "derived/$o.split_jacobian.esm") ? "split_jacobian" : "jacobian",)
        end
        # An operator with held observeds has a held-values document (§6.9, D165).
        held_kinds(o) = haskey(p["operators"][o], "held") ? ("held",) : ()
        # §6.13 (D251): a solved operator with invariant observeds has an invariant document.
        invariant_kinds(o) = haskey(p["operators"][o], "invariant") ? ("invariant",) : ()
        @test sort!(collect(keys(p["derived"]))) ==
            sort!(
            vcat(
                ["derived/$o.$k.esm" for o in ops for k in (first_kind(o), jac_kinds(o)..., time_kinds(o)..., held_kinds(o)..., frozen_kinds(o)..., invariant_kinds(o)..., product_kinds(o)...)],
                ["derived/$o.map.esm" for o in maps], ["derived/$o.limit.esm" for o in limits],
                ["derived/$v.abstol.esm" for v in abstols],
                # §6.10 (D212): each subcycle with `tolerance.locate` has a
                # switching document.
                [
                    "derived/$(n.id).switching.esm" for n in EarthSciIntegrator.allnodes(EarthSciIntegrator.build_snode(p["schedule"], "root", "/schedule", false))
                        if haskey(get(n.spec, "tolerance", Dict()), "locate")
                ],
                # §6.11 (D226): with no right-hand-side or residual document,
                # the state document.
                isempty(ops) ? ["derived/state.esm"] : String[],
                # §6.12 (D250): the kept document, exactly when the plan keeps observeds.
                haskey(p, "kept") ? ["derived/kept.esm"] : String[],
                # §6.14 (D262): a handed document per span.
                String[h["document"] for h in get(p, "handed", Any[])],
                # §6.15 (D287): the initial-condition documents.
                haskey(p, "initial_condition") ?
                    vcat(
                        ["derived/initial-condition.rhs.esm"],
                        ["derived/initial-condition.$k.esm" for k in ("vjp", "vjp_forcing") if haskey(p["initial_condition"], k)]
                    ) : String[],
                # §6.16: the initial-state document, exactly for the models
                # whose `ic` equations read data or that have an
                # initialization system.
                fixture in ("forced_column", "initial_condition", "initial_data", "initial_state") ?
                    ["derived/initial-state.esm"] : String[]
            )
        )
        # Products exist only with `adjoint`; a frozen residual's only for an
        # algebraic operator, a right-hand-side operator's `vjp` only when
        # `adjoint.wrt` names a parameter (M4).
        for o in ops, k in product_kinds(o)
            @test haskey(p, "checkpoint_schedule")
            algebraic = p["operators"][o]["kind"] == "algebraic"
            k == "frozen_vjp" && @test algebraic
            k == "vjp" && !algebraic && @test EarthSciIntegrator.wrt_names_parameters(JSON.parsefile(joinpath(PFIX, fixture, "$case.run.json")))
            k in ("vjp_u", "hess_u", "hess_p", "ft_vjp_u", "ft_vjp_p", "vjp_forcing", "hess_forcing", "ft_vjp_forcing") && @test !algebraic
        end
        # §6.6: with `adjoint`, an operator has a state product exactly when
        # its one node's method is explicit for it.
        for n in EarthSciIntegrator.allnodes(EarthSciIntegrator.build_snode(p["schedule"], "root", "/schedule", false))
            alg = get(n.spec, "alg", nothing)
            alg === nothing && continue
            family = EarthSciIntegrator.TABLEAUS[alg].family
            for o in vcat([haskey(n.spec, k) ? n.spec[k] : String[] for k in ("leaf", "coupled")]...)
                explicit = family === :explicit_rk || get(n.spec, "theta", nothing) == 0 ||
                    (family === :imex && o in n.spec["imex"]["explicit"])
                @test haskey(p["operators"][o], "vjp_u") == (haskey(p, "checkpoint_schedule") && explicit)
            end
        end
        for (path, x) in p["derived"]
            bytes = read(joinpath(dir, path))
            @test x["sha256"] == bytes2hex(EarthSciIntegrator.sha256(bytes))
            doc = JSON.parse(String(copy(bytes)))
            @test EarthSciASTDiff.stable_json(doc) == String(copy(bytes))
            # §2.2: no `const` value written as an integral float.
            @test isempty(integral_float_consts(doc))
            if x["kind"] in ("state", "kept")
                @test !haskey(x, "operator")
                @test doc["esm"] == "2.6.0" && doc["metadata"] == Dict("name" => x["kind"])
                # §6.12: a kept observed is a parameter of the kept document's
                # readers, never of the kept document itself.
                x["kind"] == "kept" && @test !occursin("esm_integrator_kept", String(copy(bytes)))
            elseif x["kind"] == "handed"
                # §6.14: a map document of the span's handed observeds, named for it.
                @test !haskey(x, "operator")
                @test doc["esm"] == "2.6.0" && doc["metadata"] == Dict("name" => basename(path)[1:(end - 4)])
                @test any(h -> h["document"] == path, p["handed"])
            elseif x["kind"] in ("rhs", "residual", "frozen_residual", "map", "limit", "abstol", "held", "switching", "invariant")
                @test doc["esm"] == "2.6.0" && doc["metadata"] == Dict("name" => x["operator"])
                # §6.13 (D269): the invariant document defines the observeds
                # its operator's entry lists, which its readers declare as states.
                x["kind"] == "invariant" && @test !isempty(p["operators"][x["operator"]]["invariant"])
            elseif x["kind"] == "initial_state"
                # §6.16: the `ic` equations, belonging to no operator.
                @test !haskey(x, "operator")
                @test doc["esm"] == "2.6.0" && doc["metadata"] == Dict("name" => "initial-state")
                @test occursin("\"op\":\"ic\"", String(copy(bytes)))
            elseif x["kind"] == "initial"
                # §6.15 (D287): a right-hand-side document whose state
                # equations are the ic expressions, belonging to no operator.
                @test !haskey(x, "operator")
                @test doc["esm"] == "2.6.0"
                @test !occursin("\"op\":\"ic\"", String(copy(bytes)))
            elseif x["kind"] in ("vjp", "frozen_vjp", "vjp_u", "vjp_forcing", "initial_vjp", "initial_vjp_forcing")
                # EarthSciASTDiff's product document (§6.6): its inputs and
                # outputs are the plan entry's, declared in `VjpEval`.
                @test doc["esm"] == "1.1.0" && doc["metadata"] == Dict("name" => "VjpEval")
                @test !occursin("\"op\":\"ic\"", String(copy(bytes)))
                io = startswith(x["kind"], "initial_") ? p["initial_condition"][x["kind"][(length("initial_") + 1):end]] :
                    p["operators"][x["operator"]][x["kind"]]
                startswith(x["kind"], "initial_") && @test !haskey(x, "operator")
                vvars = keys(doc["models"]["VjpEval"]["variables"])
                @test all(v -> v in vvars, values(io["lam"])) && all(v -> v in vvars, values(io["vjp"]))
            elseif x["kind"] in ("hess_u", "hess_p", "ft_vjp_u", "ft_vjp_p", "hess_forcing", "ft_vjp_forcing")
                # EarthSciASTDiff's second-order product document (§6.6, D130):
                # its stage inputs and outputs are the plan entry's, in `HvpEval`.
                @test doc["esm"] == "1.1.0" && doc["metadata"] == Dict("name" => "HvpEval")
                @test !occursin("\"op\":\"ic\"", String(copy(bytes)))
                io = p["operators"][x["operator"]][x["kind"]]
                hvars = keys(doc["models"]["HvpEval"]["variables"])
                @test all(m -> all(in(hvars), values(m)), io["mu"]) && all(w -> all(in(hvars), values(w)), io["w"]) &&
                    all(in(hvars), values(io["hvp"]))
            else
                # EarthSciASTDiff's evaluation document, as it writes it (§6.2).
                @test doc["esm"] == "1.1.0" && doc["metadata"] == Dict("name" => "JacobianEval")
                @test !occursin("\"op\":\"ic\"", String(copy(bytes)))
                entry = p["operators"][x["operator"]]
                nb = length(
                    x["kind"] == "time_derivative" ? entry["structure"]["time_bands"] :
                        x["kind"] == "frozen_jacobian" ? entry["frozen_bands"] :
                        # A split document (§6.2): the bands whose column the operator writes.
                        x["kind"] == "split_jacobian" ?
                        filter(b -> b["col"] in entry["writes"], entry["structure"]["bands"]) :
                        entry["structure"]["bands"]
                )
                # The band fields, plus the observeds subtree sharing hoists
                # (`Jcse<n>`, esm-jacobian-spec §8.1; D90).
                jvars = collect(keys(doc["models"]["JacobianEval"]["variables"]))
                @test sort(filter(startswith("J_"), jvars)) == sort(["J_$k" for k in 1:nb])
                @test all(v -> startswith(v, "J_") || startswith(v, "Jcse"), jvars)
            end
        end
        # The planner loads each derived document from its wire form in memory
        # (`DerivedDocument`), not from its bytes: what it loads and builds is
        # what the bytes load and build to.
        let b = d.ctx.backend, ctx = d.ctx, L = EarthSciIntegrator.layout!(b, ctx)
            for o in ops
                a = b.ops[o]
                # A split document's fields are its own-column bands (§6.2).
                jfields = EarthSciIntegrator.band_fields(L, last(EarthSciIntegrator.jacobian_bands(a)))
                rb = EarthSciIntegrator.rhs_built!(b, ctx, ctx.ops[o])
                docs = Any[(a.rhs, rb, Vector{Int}[])]
                o in fonly || push!(docs, (a.jac, EarthSciIntegrator.jac_built!(b, ctx, ctx.ops[o]), jfields))
                for (dd, built, fields) in docs
                    parsed, serialized = round_trip_document!(round_trip_documents, dd.bytes)
                    @test serialized == EarthSciAST.serialize_esm_file(dd.file)
                    # §6.14: the pass of handed-on observeds rewrites a
                    # reader's right-hand side after the planner's last build
                    # of it (its handed observeds become states).
                    dd === a.rhs && any(h -> haskey(h["readers"], "derived/$o.rhs.esm"), get(p, "handed", Any[])) && continue
                    # A held operator's builds keep its held states' slots and
                    # take the values held at the last sampled state (§5.4.1).
                    probes = EarthSciIntegrator.held_probes(ctx, ctx.ops[o])
                    # Solver variants can produce the same wire document with
                    # the same build inputs. Share the text-loaded build and
                    # compare it with each variant's own planner build.
                    B = get!(round_trip_builds, (dd.bytes, L.names, ctx.time, fields, probes)) do
                        EarthSciIntegrator.build_document(parsed, L, ctx.time; fields, probes)
                    end
                    B.held[] = built.held[]
                    @test B.perm == built.perm && B.fields == built.fields && B.nslots == built.nslots
                    @test B.u0 == built.u0 && B.pvec == built.pvec
                    # §6.12: the pass of kept observeds rewrites a document
                    # after the planner's last build of it, which still
                    # computes the kept observeds itself.
                    occursin("esm_integrator_kept", dd.bytes) && continue
                    # §6.13: likewise the pass of solve-invariant observeds
                    # (its invariant observeds become states).
                    dd === a.rhs && haskey(p["operators"][o], "invariant") && continue
                    for (s, (t, u)) in enumerate(EarthSciIntegrator.samples!(b, ctx))
                        F = EarthSciIntegrator.sample_forcing(b, ctx, s)
                        @test EarthSciIntegrator.eval_slots(B, u, t, F) == EarthSciIntegrator.eval_slots(built, u, t, F)
                    end
                end
            end
        end
        # §8: the validation entries, the structural checks only whatever
        # `validate` is (D188), and the band-value files (§8.2).
        @test p["validation"] == vcat(
            Any[Dict("check" => "rhs_sum", "passed" => true)],
            Any[Dict("check" => "non_empty", "operator" => o, "passed" => true) for o in ops]
        )
        for o in ops
            o in fonly && (@test !isfile(joinpath(dir, "validation", "$o.bandvalues.json")); continue)
            bv = JSON.parsefile(joinpath(dir, "validation", "$o.bandvalues.json"))
            @test length(bv["samples"]) == 3
            s = bv["samples"][1]
            @test issorted(s["entries"]; by = e -> (e[1], e[2]))
            @test s["t"] == p["time"]["start"] + (p["time"]["end"] - p["time"]["start"]) * 0.25
        end
        if fixture == "assembly_inline" && case in frozen_cases
            # D151: a frozen-only operator has no Jacobian or numerical
            # checks, and supplies a fallback stiffness classification.
            @testset "frozen-only pbl (D151)" begin
                @test !haskey(p["derived"], "derived/pbl.jacobian.esm")
                @test !isfile(joinpath(dir, "derived", "pbl.jacobian.esm"))
                @test !isfile(joinpath(dir, "validation", "pbl.bandvalues.json"))
                for o in ("radiation", "microphysics")
                    @test haskey(p["derived"], "derived/$o.jacobian.esm")
                    @test isfile(joinpath(dir, "validation", "$o.bandvalues.json"))
                end
                @test [v["check"] for v in p["validation"] if get(v, "operator", nothing) == "pbl"] == ["non_empty"]
                @test p["operators"]["pbl"]["stiffness"] ==
                    Dict("class" => "nonstiff", "source" => case == "frozen" ? "run_config" : "frozen")
            end
        end
        # The golden (§9): a missing one is a failure, not a skip.
        golden = joinpath(PFIX, fixture, "$case.golden")
        @test isfile(joinpath(golden, "plan.json"))
        if isfile(joinpath(golden, "plan.json"))
            @test text == read(joinpath(golden, "plan.json"), String)
            gd = isdir(joinpath(golden, "derived")) ? sort!(readdir(joinpath(golden, "derived"))) : String[]
            @test gd == sort!(readdir(joinpath(dir, "derived")))
            for f in gd
                @test read(joinpath(dir, "derived", f)) == read(joinpath(golden, "derived", f))
            end
            for o in ops
                path = joinpath(golden, "validation", "$o.bandvalues.json")
                o in fonly && (@test !isfile(path); continue)
                @test isfile(path)
                isfile(path) || continue
                @test golden_bandvalues_mismatch(d, o, JSON.parsefile(path)) === nothing
            end
            # The comparison itself, on one case: a state one ulp off still
            # passes; a changed value, a missing or doubled entry, a dropped
            # sample, a shifted t and a u without every DOF fail.
            if key == "pointwise_chemistry/auto"
                o = only(ops)
                want = JSON.parsefile(joinpath(golden, "validation", "$o.bandvalues.json"))
                bad(f) = (w = deepcopy(want); f(w); golden_bandvalues_mismatch(d, o, w) !== nothing)
                function nudge!(w)
                    u = w["samples"][1]["u"]
                    for n in keys(u)
                        u[n] = nextfloat(Float64(u[n]))
                    end
                    return
                end
                @test !bad(nudge!)
                @test bad(w -> (e = w["samples"][2]["entries"][1]; e[3] = Float64(e[3]) * (1 + 1.0e-6) + 1.0e-12))
                @test bad(w -> pop!(w["samples"][1]["entries"]))
                @test bad(w -> push!(w["samples"][1]["entries"], w["samples"][1]["entries"][1]))
                @test bad(w -> pop!(w["samples"]))
                @test bad(w -> empty!(w["samples"]))
                @test bad(w -> (w["samples"][1]["t"] += 1.0))
                @test bad(w -> delete!(w["samples"][3]["u"], first(keys(w["samples"][3]["u"]))))
            end
        end
        # expected.md's contents.
        for (o, (loc, stiff, cls, extra)) in get(EXPECTED_OPERATORS, key, Dict())
            op = p["operators"][o]
            @test op["locality"]["class"] == loc
            @test (op["stiffness"]["class"], op["stiffness"]["source"]) == stiff
            @test op["structure"]["class"] == cls
            for (k, v) in extra
                @test op["structure"][k] == v
            end
            @test count(k -> haskey(op["structure"], k), ("block", "column", "stencil")) == 1
        end
        for (o, (lin, dt)) in get(EXPECTED_FLAGS, key, Dict())
            @test p["operators"][o]["structure"]["linear_in_u"] == lin
            @test p["operators"][o]["structure"]["depends_on_t"] == dt
        end
        haskey(EXPECTED_OPERATORS, key) && @test Set(ops) == Set(keys(EXPECTED_OPERATORS[key]))
        if key == "forced_column/named"
            # Data-fed parameters (spec/plan.md §3, §5.3, §6.3, §8.2).
            @test sort!(collect(keys(p["forcing"]))) == ["Col.c0", "Col.g", "Met.T"]
            @test p["forcing"]["Met.T"] == Dict(
                "shape" => ["rec", "x", "lev"], "source" => "MetFields", "file_variable" => "T",
                "cadence" => "discrete", "records_per_sample" => 2
            )
            @test p["forcing"]["Col.g"]["shape"] == [] && p["forcing"]["Col.g"]["cadence"] == "const"
            @test p["operators"]["default_column"]["forcing"] == ["Met.T"]
            @test p["operators"]["default_pointwise"]["forcing"] == ["Col.g"]
            for f in readdir(joinpath(dir, "derived"))
                text = read(joinpath(dir, "derived", f), String)
                @test !occursin("QV", text) && !occursin("met_", text) && !occursin("surface.nc", text)
                @test occursin("{esm_integrator_forcing}", text)
            end
            o = "default_column"
            want = JSON.parsefile(joinpath(golden, "validation", "$o.bandvalues.json"))
            @test all(s -> length(s["forcing"]) == 25 && haskey(s["forcing"], "Col.g"), want["samples"])
            bad2(f) = (w = deepcopy(want); f(w); golden_bandvalues_mismatch(d, o, w) !== nothing)
            @test bad2(w -> delete!(w["samples"][1], "forcing"))
            # (At the second sample, t = 10800 s, the blend weight is 0, so Met.T[2,…] is not read.)
            @test bad2(w -> (w["samples"][2]["forcing"]["Met.T[1,1,3]"] *= 1.5))
            @test bad2(w -> (w["samples"][2]["forcing"]["Met.QV[1,1]"] = 1.0))
        end
        if key == "unnamed_lift/auto"
            # No index set is declared, so `flatten` names the lift's
            # dimension `_liftdim1_4` (§6.1.3): it is the default axis and in
            # both derived documents' `index_sets`, and the states and band
            # fields are shaped on it.
            @test p["partition"]["halo"] == Dict("_liftdim1_4" => 0)
            want = Dict("_liftdim1_4" => Dict("kind" => "interval", "size" => 4))
            for k in ("rhs", "jacobian")
                doc = JSON.parsefile(joinpath(dir, "derived", "default_pointwise.$k.esm"))
                @test doc["index_sets"] == want
                @test all(x -> x == ["_liftdim1_4"], (doc["models"]["Chem"]["variables"][v]["shape"] for v in ("NO", "NO2", "O3")))
                k == "jacobian" && @test all(v -> v["shape"] == ["_liftdim1_4"], values(doc["models"]["JacobianEval"]["variables"]))
            end
        end
    end

    @testset "the plans validate against plan.schema.json" begin
        ok = plans_validate(PLAN_FILES)
        ok === nothing ? (@test_skip "python3 with jsonschema not available" == "") : (@test ok)
    end

    @testset "derived documents load, flatten and keep their names" begin
        d = fixture_drafts["reseact_shaped/named"]
        m = d.ctx.model
        for (o, a) in d.ctx.backend.ops
            # Flattening a derived document gives back the flattened model's names (D68).
            flat = a.rhs.flat
            @test sort!(collect(keys(flat.state_variables))) == sort(m.states)
            @test Set(keys(flat.parameters)) == Set(m.params)
            # The lifted equations keep the indices the model wrote, though a
            # reaction rate shares the name `j` (EarthSciAST#610).
            @test !occursin("_c1_", a.rhs.bytes) && !occursin("\"Chem.j\",\"Chem.k\"", a.rhs.bytes)
        end
        # An independent build with structural validation gives the same plan
        # and derived bytes as the one that ran the numerical checks.
        d2 = EarthSciIntegrator.plan(joinpath(PFIX, "reseact_shaped", "named.run.json"))
        @test EarthSciIntegrator.plan_json(d2) == EarthSciIntegrator.plan_json(d)
        @test EarthSciIntegrator.derived_files(d2.ctx.backend) == EarthSciIntegrator.derived_files(d.ctx.backend)
    end

    @testset "a derived document loads from memory whatever JSON values it holds" begin
        # Each value is its JSON text as EarthSciAST parses it (JSON3): an
        # integer beyond Int64 is a Float64.
        wf = EarthSciIntegrator.wire_form
        @test wf(Int128(2)^100) === 1.2676506002282294e30
        @test wf(big(2)^200) === Float64(big(2)^200)
        @test wf(Int128(5)) === 5 && wf(Int32(3)) === 3 && wf(UInt8(7)) === 7
        @test wf(Float32(0.5)) === 0.5 && wf(big"0.25") === 0.25 && wf(1 // 2) === 0.5
        @test wf(:a) == "a" && wf((1, "b")) == Any[1, "b"]
        d = fixture_drafts["reseact_shaped/named"]
        a = first(values(d.ctx.backend.ops))
        doc = deepcopy(a.rhs.doc)
        set = 0
        for m in values(doc["models"]), v in values(m["variables"])
            v["type"] == "parameter" && haskey(v, "default") || continue
            v["default"] = Int128(2)^100
            set += 1
        end
        @test set > 0
        dd = EarthSciIntegrator.DerivedDocument(doc)
        @test occursin("1267650600228229401496703205376", dd.bytes)
        cache = Dict{String, Tuple{EarthSciAST.EsmFile, Dict{String, Any}}}()
        round_trip = round_trip_document!(cache, dd.bytes)
        @test round_trip[2] == EarthSciAST.serialize_esm_file(dd.file)
        @test round_trip_document!(cache, dd.bytes) === round_trip
    end

    # The 18 scalar unknowns per cell block exceed the automatic threshold.
    @testset "a wide cell_block leaf takes sparse_block_lu" begin
        d = fixture_drafts["cell_block_wide/rodas4"]
        p = JSON.parse(EarthSciIntegrator.plan_json(d))
        block = p["operators"]["cond"]["structure"]["block"]
        @test length(block["vars"]) == 17
        @test length(block["elements"]) == 18
        @test p["schedule"]["linsolve"] == Dict("sparse_block_lu" => Dict("refine" => 0))
        @test p["schedule"]["control"]["dt_scope"] == "global"
    end

    # D152: a state the run config's `sampling_scale` names is sampled around
    # its scale; every other state keeps the default rule.
    @testset "sampling_scale" begin
        d = fixture_drafts["assembly_inline/together_scaled"]
        b, ctx = d.ctx.backend, d.ctx
        L = EarthSciIntegrator.layout!(b, ctx)
        q, T = L.offset["Asm.q"] + 1, L.offset["Asm.T"] + 1
        for (_, u) in EarthSciIntegrator.samples!(b, ctx)
            @test 0.001 <= u[q] < 0.003
            @test 150 <= u[T] < 450
        end
        d0 = fixture_drafts["assembly_inline/together"]
        without_rc(x) = (p = Dict{String, Any}(JSON.parse(EarthSciIntegrator.plan_json(x))); p["inputs"] = filter(kv -> kv[1] != "run_config", p["inputs"]); p)
        @test without_rc(d) == without_rc(d0)
    end

    # D188: production planning runs the structural checks only. The
    # numerical checks of the bands run with `validate = "full"`, which
    # changes the report and not the plan.
    @testset "validate" begin
        cfg = joinpath(PFIX, "toy_robertson", "rodas4.run.json")
        d = EarthSciIntegrator.plan(cfg)
        @test d.ctx.backend.validate == "structural"
        @test !haskey(d.ctx.backend.report, "band_model") && isempty(d.ctx.backend.bandvalues)
        full = fixture_drafts["toy_robertson/rodas4"]
        @test haskey(full.ctx.backend.report["band_model"], "kinetics")
        @test haskey(full.ctx.backend.bandvalues, "kinetics")
        @test EarthSciIntegrator.plan_json(full) == EarthSciIntegrator.plan_json(d)
        @test EarthSciIntegrator.plan(cfg; backend = DiffBackend(validate = "full")).ctx.backend.validate == "full"
        @test_throws ArgumentError EarthSciIntegrator.plan(cfg; validate = "partial")
        dir = mktempdir()
        write_plan(d, dir; bandvalues = true)
        @test isempty(readdir(joinpath(dir, "validation")))
    end

    @testset "validation refuses" begin
        d = EarthSciIntegrator.plan(joinpath(PFIX, "toy_robertson", "rodas4.run.json"); validate = "full")
        b, ctx = d.ctx.backend, d.ctx
        op = ctx.ops["kinetics"]
        # A band list missing a dependence fails band_model (§8.1): drop band 3 (y1 on y3).
        a = b.ops["kinetics"]
        a.points = filter(p -> p[1] != 3, a.points)
        err = try
            EarthSciIntegrator.band_model_check!(b, ctx, op); nothing
        catch e
            e
        end
        @test err isa PlannerRefusal && err.code == "validation_band_model_failed" && err.at == "/model"
        # An operator that reads a state but has no band is `non_empty`'s
        # refusal, although `band_model` would fail on it too: `non_empty`
        # runs first (§8.1).
        a.entries = EarthSciASTDiff.JacEntry[]
        a.points = NTuple{4, Int}[]
        err = try
            EarthSciIntegrator.derived_and_validation(b, ctx; validate = "full"); nothing
        catch e
            e
        end
        @test err isa PlannerRefusal && err.code == "validation_empty_operator" && err.at == "/model"
    end

    @testset "the colouring of §8.2" begin
        E = EarthSciIntegrator
        pat(n, pairs) = E.BandPattern(NTuple{4, Int}[(1, 1, r, c) for (r, c) in pairs], n)
        # The cases of the Rust planner's `greedy_colouring` test, 1-based
        # here: a tridiagonal pattern on 5 columns needs three colours, two
        # 2 × 2 blocks two, and a column no row reads takes colour 0.
        @test E.colour_columns(pat(5, [(r, c) for r in 1:5 for c in max(1, r - 1):min(5, r + 1)])) == [0, 1, 2, 0, 1]
        @test E.colour_columns(pat(4, [(1, 1), (1, 2), (2, 1), (2, 2), (3, 3), (3, 4), (4, 3), (4, 4)])) == [0, 1, 0, 1]
        @test E.colour_columns(pat(2, [(1, 1)])) == [0, 0]
        # Duplicate points are one pattern entry, and the points' order does
        # not matter.
        P = E.BandPattern(NTuple{4, Int}[(2, 1, 3, 1), (1, 1, 1, 2), (1, 2, 1, 2), (3, 1, 2, 3)], 3)
        @test P.cols == [2, 3, 1] && P.rowptr == [1, 2, 3, 4] && P.pos == [3, 1, 1, 2]
        # The fixtures' colourings: the number of colours and Σ (c − 1)·colour(c),
        # the same numbers the Rust planner's tests fix, and no row with two
        # pattern columns of one colour.
        want = Dict(
            ("pointwise_chemistry/auto", "default_pointwise") => (3, 98),
            ("periodic_stencil/auto", "default_stencil") => (8, 1904),
            ("column_contraction/auto", "default_column") => (5, 1230),
            ("reseact_shaped/named", "chemistry") => (3, 59760),
            ("reseact_shaped/named", "mixing") => (4, 70632),
            ("reseact_shaped/named", "transport") => (9, 147168),
            ("toy_robertson/rodas4", "kinetics") => (3, 5),
        )
        for key in unique(first.(collect(keys(want))))
            d = fixture_drafts[key]
            b, ctx = d.ctx.backend, d.ctx
            L = E.layout!(b, ctx)
            for o in sort!(collect(keys(b.ops)))
                P = E.BandPattern(b.ops[o].points, E.ndofs(L))
                col = E.colour_columns(P)
                @test col == E.colour_columns(P)
                @test (maximum(col) + 1, sum((c - 1) * col[c] for c in eachindex(col))) == want[(key, o)]
                @test all(r -> allunique(col[P.cols[i]] for i in E.entry_range(P, r)), 1:P.n)
            end
        end
    end

    @testset "band_model on the colouring (§8.2)" begin
        E = EarthSciIntegrator
        d = EarthSciIntegrator.plan(joinpath(PFIX, "toy_robertson", "rodas4.run.json"); validate = "full")
        b, ctx = d.ctx.backend, d.ctx
        op = ctx.ops["kinetics"]
        a = b.ops["kinetics"]
        L = E.layout!(b, ctx)
        full = copy(a.points)
        y1, y2, y3 = 1, 2, 3
        refusal(f) = try
            f(); nothing
        catch e
            e
        end
        # The pattern without (y1, y3): y3 still meets row y2, so it keeps its
        # own colour, which no pattern column of row y1 has, and y1's nonzero
        # partial in that colour's direction is caught exactly.
        a.points = filter(p -> (p[3], p[4]) != (y1, y3), full)
        P = E.BandPattern(a.points, E.ndofs(L))
        @test E.colour_columns(P) == [0, 1, 2]
        err = refusal(() -> E.band_model_check!(b, ctx, op))
        @test err isa PlannerRefusal && err.code == "validation_band_model_failed" && occursin("colour 2", err.msg)
        # Without (y1, y3) and (y2, y3), y3 meets no pattern row and takes
        # colour 0, y1's: rows y1 and y2 then hold y3's dependence inside y1's
        # entry, and it is caught only by the entry's tolerance, as in Rust.
        a.points = filter(p -> !((p[3], p[4]) in ((y1, y3), (y2, y3))), full)
        P = E.BandPattern(a.points, E.ndofs(L))
        @test E.colour_columns(P) == [0, 1, 0]
        err = refusal(() -> E.band_model_check!(b, ctx, op))
        @test err isa PlannerRefusal && err.code == "validation_band_model_failed" && occursin("band Jacobian entry", err.msg)
        # ForwardDiff's value there is the sum over the colour: ∂f/∂y1 + ∂f/∂y3.
        R = E.rhs_built!(b, ctx, op)
        t, u = E.samples!(b, ctx)[1]
        JI, off = E.forwarddiff_colours(R, u, t, P, E.colour_columns(P), 1:3)
        @test off === nothing
        J = ForwardDiff.jacobian(x -> E.eval_rhs(R, x, t), u)
        i11 = only(i for i in E.entry_range(P, y1) if P.cols[i] == y1)
        @test JI[i11] ≈ J[y1, y1] + J[y1, y3] rtol = 1.0e-12
        # The whole pattern passes, and the chunk width changes no value.
        a.points = full
        P = E.BandPattern(full, E.ndofs(L))
        col = E.colour_columns(P)
        @test refusal(() -> E.band_model_check!(b, ctx, op)) === nothing
        @test E.forwarddiff_colours(R, u, t, P, col, 1:3; chunk = 1)[1] == E.forwarddiff_colours(R, u, t, P, col, 1:3)[1]
        @test E.forwarddiff_colours(R, u, t, P, col, 1:3)[1] == [J[r, P.cols[i]] for r in 1:3 for i in E.entry_range(P, r)]
    end

    @testset "rhs_sum (§8.1) catches a broken split" begin
        E = EarthSciIntegrator
        refusal(f) = try
            f(); nothing
        catch e
            e
        end
        failed(e) = e isa PlannerRefusal && e.code == "validation_rhs_sum_failed" && e.at == "/model"
        for (fixture, case) in (("reseact_shaped", "named"), ("forced_column", "named"), ("toy_advection_reaction", "strang"))
            d = fixture_drafts["$fixture/$case"]
            b, ctx = d.ctx.backend, d.ctx
            m = ctx.model
            names = sort!(collect(keys(b.ops)))
            docs() = Any[(o, b.ops[o].rhs.flat) for o in names]
            @test E.rhs_sum_check(m, docs()) > 0
            # Each break edits one operator's document and loads it again.
            function broken(edit!)
                for o in names
                    doc = deepcopy(b.ops[o].rhs.doc)
                    edit!(doc) || continue
                    ds = Any[(x == o ? (x, E.DerivedDocument(doc).flat) : (x, b.ops[x].rhs.flat)) for x in names]
                    return refusal(() -> E.rhs_sum_check(m, ds))
                end
                return :no_edit
            end
            # The state equations, wherever they are in the component tree.
            function state_eqs(doc)
                out = Any[]
                walk(c) = (append!(out, [e for e in c["equations"] if e["lhs"] isa AbstractDict && e["lhs"]["op"] == "D"]); foreach(walk, values(get(c, "subsystems", Dict()))))
                foreach(walk, values(doc["models"]))
                return out
            end
            nonzero(eq) = !(eq["rhs"] isa Real) && !(eq["rhs"]["op"] == "makearray" && eq["rhs"]["values"] == Any[0.0])
            # A term dropped: a fold's last summand removed (forced_column's
            # operators hold one term per equation).
            r = broken() do doc
                for eq in state_eqs(doc)
                    r = eq["rhs"]
                    body = r["op"] == "faq" ? r["expr"] : r
                    body["op"] == "+" || continue
                    r["op"] == "faq" ? (r["expr"] = body["args"][1]) : (eq["rhs"] = body["args"][1])
                    return true
                end
                return false
            end
            @test fixture == "forced_column" ? r === :no_edit : failed(r)
            # A sign flipped, and a term doubled: the operator's equation
            # holding its own right-hand side negated, or twice.
            for f in (r -> Dict{String, Any}("op" => "-", "args" => Any[r]), r -> Dict{String, Any}("op" => "+", "args" => Any[r, r]))
                @test failed(
                    broken() do doc
                        for eq in state_eqs(doc)
                            nonzero(eq) || continue
                            r = eq["rhs"]
                            r["op"] == "faq" ? (r["expr"] = f(r["expr"])) : (eq["rhs"] = f(r))
                            return true
                        end
                        return false
                    end
                )
            end
            # A parameter's default changed.
            @test failed(
                broken() do doc
                    for c in values(doc["models"]), v in values(c["variables"])
                        (v["type"] == "parameter" && get(v, "default", nothing) isa Real) || continue
                        v["default"] = 2 * v["default"] + 1
                        return true
                    end
                    return false
                end
            )
        end
        # An observed defined otherwise than in the model, and an initial
        # condition changed (forced_column has both).
        d = fixture_drafts["forced_column/named"]
        b, ctx = d.ctx.backend, d.ctx
        names = sort!(collect(keys(b.ops)))
        function edited(f)
            for o in names
                doc = deepcopy(b.ops[o].rhs.doc)
                for c in values(doc["models"]), eq in c["equations"]
                    f(eq) || continue
                    ds = Any[(x == o ? (x, E.DerivedDocument(doc).flat) : (x, b.ops[x].rhs.flat)) for x in names]
                    return refusal(() -> E.rhs_sum_check(ctx.model, ds))
                end
            end
            return :no_edit
        end
        @test failed(edited(eq -> eq["lhs"] isa AbstractString && (eq["rhs"] = Dict{String, Any}("op" => "*", "args" => Any[2, eq["rhs"]]); true)))
        @test failed(edited(eq -> eq["lhs"] isa AbstractDict && eq["lhs"]["op"] == "ic" && (eq["rhs"] = Dict{String, Any}("op" => "*", "args" => Any[2, eq["rhs"]]); true)))
        # An observed the document declares with its definition dropped.
        # EarthSciAST's flatten refuses a document whose observed has no
        # equation (esm-spec §4.9.4), so the definition is dropped from the
        # flattened system, which is what the sum reads (as in Rust).
        r = :no_edit
        for o in names
            flat = E.DerivedDocument(deepcopy(b.ops[o].rhs.doc)).flat
            i = findfirst(eq -> E.defined_name(eq.lhs) !== nothing, flat.equations)
            i === nothing && continue
            deleteat!(flat.equations, i)
            ds = Any[(x == o ? (x, flat) : (x, b.ops[x].rhs.flat)) for x in names]
            r = refusal(() -> E.rhs_sum_check(ctx.model, ds))
            break
        end
        @test failed(r) && occursin("without defining it", r.msg)
        # A boolean default is not a number (as in Rust).
        @test E.default_form(true) != E.default_form(1)
        @test E.default_form(Any[1, 2]) == E.default_form(Any[1.0, 2.0])
        # Every spelling of a state equation's left-hand side, as Rust's.
        ex(j) = E.EarthSciAST.expression_from_json(j)
        ixj = Dict{String, Any}("op" => "index", "args" => Any["x", "i"])
        @test E.differentiated_variable(ex(Dict{String, Any}("op" => "D", "args" => Any["x"], "wrt" => "t"))) == "x"
        @test E.differentiated_variable(ex(Dict{String, Any}("op" => "D", "args" => Any[ixj], "wrt" => "t"))) == "x"
        @test E.defined_name(ex("x")) == "x"
        @test E.defined_name(ex(ixj)) == "x"
    end

    @testset "the derived documents' domain" begin
        # No fixture has a domain: robertson with one. Both documents carry
        # `temporal`'s start, end and reference_time and `element_type` as
        # given, and not `independent_variable`.
        dir = mktempdir()
        doc = JSON.parsefile(joinpath(REPO, "tests", "conformance", "toys", "robertson.esm"))
        doc["domain"] = Dict(
            "independent_variable" => "t", "element_type" => "Float64",
            "temporal" => Dict("start" => "2020-01-01T00:00:00Z", "reference_time" => "2020-01-01T00:00:00Z")
        )
        write(joinpath(dir, "model.esm"), JSON.json(doc))
        cfg = JSON.parsefile(joinpath(PFIX, "toy_robertson", "rodas4.run.json"))
        cfg["model"] = "model.esm"
        write(joinpath(dir, "run.json"), JSON.json(cfg))
        d = EarthSciIntegrator.plan(joinpath(dir, "run.json"))
        a = d.ctx.backend.ops["kinetics"]
        want = Dict(
            "element_type" => "Float64",
            "temporal" => Dict("start" => "2020-01-01T00:00:00Z", "reference_time" => "2020-01-01T00:00:00Z")
        )
        @test JSON.parse(a.rhs.bytes)["domain"] == want
        @test JSON.parse(a.jac.bytes)["domain"] == want
    end

    @testset "the Jacobian document's band fields are the operator's bands" begin
        d = fixture_drafts["toy_robertson/rodas4"]
        a = d.ctx.backend.ops["kinetics"]
        # The bands are passed to EarthSciASTDiff as given: one field `J_k`
        # per band passed, in their order.
        nfields(doc) = count(startswith("J_"), keys(doc["models"]["JacobianEval"]["variables"]))
        @test nfields(EarthSciIntegrator.jacobian_document(a.rhs.flat, a.entries)) == length(a.entries)
        @test nfields(EarthSciIntegrator.jacobian_document(a.rhs.flat, a.entries[1:(end - 1)])) == length(a.entries) - 1
        # `drop_ic!` passes over a node with no `equations`.
        models = Dict{String, Any}(
            "A" => Dict{String, Any}(
                "variables" => Dict{String, Any}(), "subsystems" => Dict{String, Any}(
                    "B" => Dict{String, Any}(
                        "equations" => Any[
                            Dict{String, Any}("lhs" => Dict{String, Any}("op" => "ic", "args" => Any["A.B.x"]), "rhs" => 1.0),
                            Dict{String, Any}("lhs" => Dict{String, Any}("op" => "D", "args" => Any["A.B.x"], "wrt" => "t"), "rhs" => 0.0),
                        ]
                    )
                )
            )
        )
        EarthSciIntegrator.drop_ic!(models)
        @test length(models["A"]["subsystems"]["B"]["equations"]) == 1
        @test !haskey(models["A"], "equations")
    end

    @testset "a backend planned again starts afresh" begin
        cfg = joinpath(PFIX, "toy_robertson", "rodas4.run.json")
        b = DiffBackend()
        d1 = EarthSciIntegrator.plan(cfg; backend = b)
        a1 = b.ops["kinetics"]
        d2 = EarthSciIntegrator.plan(cfg; backend = b)
        @test b.ctx === d2.ctx && b.ops["kinetics"] !== a1
        @test EarthSciIntegrator.plan_json(d2) == EarthSciIntegrator.plan_json(d1)
    end

    # These probe checks use the model's terms without run-config inlining.
    # Schedule and solver variants of that model give the same probe inputs.
    probe_cases = unique(cases) do (fixture, case)
        dir = joinpath(PFIX, fixture)
        normpath(joinpath(dir, JSON.parsefile(joinpath(dir, "$case.run.json"))["model"]))
    end
    @testset "the probe document gives each term's own bands (§5.2.2): $fixture/$case" for (fixture, case) in probe_cases
        inp = EarthSciIntegrator.read_inputs(joinpath(PFIX, fixture, "$case.run.json"))
        b = DiffBackend()
        ctx = EarthSciIntegrator.plan_context(inp, b)
        m = ctx.model
        terms = EarthSciIntegrator.build_terms(m)
        # As in `plan()` (§4.1), mark used forcing before building documents.
        # Only marked data-fed parameters are declared.
        EarthSciIntegrator.mark_used_forcing!(m, terms)
        probe = EarthSciIntegrator.probe_band_dicts(b, ctx, terms)
        # The probe itself succeeds, so planning does not split it.
        @test probe !== nothing
        # Band for band, in order, every field `serialize_band` writes (but
        # `coef`) equals each term's bands from its own document. Reuse the
        # isolated differentiation for the direct and serialized comparisons.
        individual_entries = [EarthSciIntegrator.term_entries(b, ctx, t) for t in terms]
        individual_dicts = [map(EarthSciIntegrator.band_json, entries) for entries in individual_entries]
        @test probe == individual_dicts
        # all_term_bands gives the same, every field of every BandEntry.
        fields(x) = ntuple(i -> getfield(x, i), fieldcount(typeof(x)))
        individual_fields = [map(en -> fields(BandEntry(en)), entries) for entries in individual_entries]
        @test [map(fields, x) for x in EarthSciIntegrator.all_term_bands(b, ctx, terms)] == individual_fields
        # A BandEntry read from EarthSciASTDiff's entry equals one read from
        # `serialize_band`'s dictionary.
        @test individual_fields == [map(d -> fields(EarthSciIntegrator.BandEntry(d)), x) for x in individual_dicts]
        # So do smaller batches (§5.2.2): with a lower bound, each batch is a
        # consecutive run within the bound in all, or a single term, and it
        # ends only where the next term would take it over the bound.
        sizes = [EarthSciIntegrator.operator_nodes(t.expr, 10^9) for t in terms]
        median = isempty(sizes) ? 0 : sort(sizes)[cld(length(sizes), 2)]
        # Distinct bounds often give exactly the same batches. Check the
        # partition at every bound and differentiate each partition once.
        differentiated = Set([EarthSciIntegrator.probe_batches(terms)])
        for large in unique!([0, 1, median, sum(sizes; init = 0)])
            batches = EarthSciIntegrator.probe_batches(terms; large)
            @test reduce(vcat, collect.(batches); init = Int[]) == collect(eachindex(terms))
            @test all(r -> length(r) == 1 || sum(sizes[r]) <= large, batches)
            @test all(i -> sum(sizes[batches[i]]) + sizes[first(batches[i + 1])] > large, 1:(length(batches) - 1))
            if !(batches in differentiated)
                push!(differentiated, batches)
                @test [map(fields, x) for x in EarthSciIntegrator.all_term_bands(b, ctx, terms; large)] == individual_fields
            end
        end
        # The probe states are declared with their equation state's index sets.
        doc = EarthSciIntegrator.probe_document(m, terms)
        vars = doc["models"]["JacobianEval"]["variables"]
        @test length(vars) == length(terms)
        for (k, t) in enumerate(terms)
            @test get(vars["term_$k"], "shape", nothing) == (haskey(m.shapes, t.variable) ? m.shapes[t.variable] : nothing)
        end
        # Each has its term's state's `ic` equation, when the state has one.
        ics = Set(only(e["lhs"]["args"]) for e in doc["models"]["JacobianEval"]["equations"] if e["lhs"]["op"] == "ic")
        @test ics == Set(EarthSciIntegrator.probe_state(k) for (k, t) in enumerate(terms) if any(p -> first(p) == t.variable, m.flat.field_ics))
    end

    @testset "derived documents keep operator references and carry their definitions (§4 step 5, §6.1.5)" begin
        # No EarthSciASTDiff here: these documents are only written, loaded
        # and flattened, so nothing expands a reference.
        nrefs(x) = x isa AbstractDict ? (get(x, "op", nothing) == "apply_operator") + sum(nrefs, values(x); init = 0) :
            x isa AbstractVector ? sum(nrefs, x; init = 0) : 0
        for (fixture, case) in (("interp_slope", "named"), ("emission_compose", "named"))
            inp = EarthSciIntegrator.read_inputs(joinpath(PFIX, fixture, "$case.run.json"))
            m = EarthSciIntegrator.plan_model(inp)
            @test collect(keys(m.flat.template_registry)) == ["linear"]
            terms = EarthSciIntegrator.build_terms(m)
            want = sum(t -> nrefs(EarthSciAST.serialize_expression(t.expr)), terms)
            @test want > 0
            for doc in (EarthSciIntegrator.rhs_document(m, "all", terms), EarthSciIntegrator.probe_document(m, terms))
                # Every reference is written as a reference, in the component
                # that holds it, which carries the one definition it reaches.
                @test nrefs(doc["models"]) == want
                @test [k for (k, c) in doc["models"] if haskey(c, "operators")] == ["Chem"] ||
                    [k for (k, c) in doc["models"] if haskey(c, "operators")] == ["JacobianEval"]
                for (_, c) in doc["models"]
                    haskey(c, "operators") || continue
                    @test collect(keys(c["operators"])) == ["linear"]
                    @test c["operators"]["linear"] == m.flat.template_registry["linear"]
                end
                # The document loads and flattens with its references kept,
                # against the same registry.
                f = EarthSciAST.flatten(EarthSciAST.load_document(EarthSciIntegrator.wire_form(doc)))
                @test collect(keys(f.template_registry)) == ["linear"]
                @test sum(eq -> nrefs(EarthSciAST.serialize_expression(eq.rhs)), f.equations) == want
            end
        end
    end

    @testset "the operator layer: definitions reached through bodies, a match rule materialized (§6.1.5)" begin
        ref(n; b = Dict{String, Any}()) = Dict{String, Any}("op" => "apply_operator", "args" => Any[], "name" => n, "bindings" => b)
        reg = Dict{String, Any}(
            "a" => Dict{String, Any}("params" => Any["x"], "body" => Dict{String, Any}("op" => "+", "args" => Any["x", ref("b")])),
            "b" => Dict{String, Any}("params" => Any[], "body" => Dict{String, Any}("op" => "*", "args" => Any[2, ref("c")])),
            "c" => Dict{String, Any}("params" => Any[], "body" => 1.0, "match" => Dict{String, Any}("op" => "foo", "args" => Any[]), "priority" => 2),
            "unused" => Dict{String, Any}("params" => Any[], "body" => 0.0),
        )
        r = EarthSciIntegrator.OperatorRefs(reg)
        models = Dict{String, Any}(
            "M" => Dict{String, Any}("variables" => Dict{String, Any}(), "equations" => Any[Dict{String, Any}("lhs" => "y", "rhs" => ref("a"; b = Dict{String, Any}("x" => "M.y")))]),
            "N" => Dict{String, Any}("variables" => Dict{String, Any}(), "equations" => Any[]),
        )
        EarthSciIntegrator.attach_operators!(models, r)
        @test !haskey(models["N"], "operators")
        ops = models["M"]["operators"]
        @test sort(collect(keys(ops))) == ["a", "b", "c"]
        @test ops["a"] === reg["a"]
        @test ops["c"] == Dict{String, Any}("params" => Any[], "body" => 1.0, "reference_only" => true)
        # Each definition's body was read once.
        @test sort(collect(keys(r.callees))) == ["a", "b", "c"]
        @test_throws ErrorException EarthSciIntegrator.callees(r, "missing")
    end

    @testset "band_model_failed names the term whose derivative fails" begin
        cfg = joinpath(CONF, "plans", "refusals", "band-model-failed", "run.json")
        err = try
            EarthSciIntegrator.plan(cfg); nothing
        catch e
            e
        end
        @test err isa PlannerRefusal && err.code == "band_model_failed" && err.at == "/model"
        # The refusal names the third term, gamma(x), with that term's own
        # document's message.
        @test occursin("term (K.y, 0, 1): ", err.msg) && occursin("gamma", err.msg)
        # EarthSciASTDiff knows gamma's sparsity. Its coefficient
        # search must identify the same term in batches of any size.
        b = DiffBackend()
        ctx = EarthSciIntegrator.plan_context(EarthSciIntegrator.read_inputs(cfg), b)
        terms = EarthSciIntegrator.build_terms(ctx.model)
        @test EarthSciIntegrator.probe_band_dicts(b, ctx, terms) !== nothing
        @test EarthSciIntegrator.probe_band_dicts(b, ctx, terms; coefficients = true) === nothing
        e1 = try
            EarthSciIntegrator.term_band_dicts(b, ctx, terms[3]; coefficients = true); nothing
        catch e
            e
        end
        @test e1 isa PlannerRefusal && e1.msg == err.msg
        for large in (0, 1, 3)
            e2 = try
                EarthSciIntegrator.all_term_bands(b, ctx, terms; large, coefficients = true); nothing
            catch e
                e
            end
            @test e2 isa PlannerRefusal && e2.code == err.code && e2.msg == err.msg
        end
        # Pass 4's search, alone, refuses the same way.
        e3 = try
            EarthSciIntegrator.refuse_failing_term(b, ctx, terms); nothing
        catch e
            e
        end
        @test e3 isa PlannerRefusal && e3.msg == err.msg
        # Without the failing term, the search refuses nothing.
        @test EarthSciIntegrator.refuse_failing_term(b, ctx, terms[1:2]) === nothing
    end

    @testset "pass 4 refuses the operator's first term, in term order, whose derivative fails (§5.2.2)" begin
        # Several underivable terms, among derivable ones, in one operator:
        # the halving search names the first, (K.y, 0, 3), wherever the
        # halves fall.
        src = joinpath(CONF, "plans", "refusals", "band-model-failed")
        doc = JSON.parsefile(joinpath(src, "model.esm"))
        x, y = "x", "y"
        doc["models"]["K"]["equations"][2]["rhs"] = Dict(
            "op" => "+", "args" => Any[
                Dict("op" => "*", "args" => Any[-1, "k", y]), Dict("op" => "*", "args" => Any[2, y]),
                Dict("op" => "*", "args" => Any[3, "k", x]), Dict("op" => "gamma", "args" => Any[y]),
                Dict("op" => "*", "args" => Any[5, x]), Dict("op" => "gamma", "args" => Any[x]),
                Dict("op" => "*", "args" => Any[7, y]),
            ]
        )
        dir = mktempdir()
        write(joinpath(dir, "model.esm"), JSON.json(doc))
        cp(joinpath(src, "run.json"), joinpath(dir, "run.json"))
        err = try
            EarthSciIntegrator.plan(joinpath(dir, "run.json")); nothing
        catch e
            e
        end
        @test err isa PlannerRefusal && err.code == "band_model_failed" && err.at == "/model"
        @test occursin("term (K.y, 0, 3): ", err.msg) && occursin("gamma", err.msg)
        b = DiffBackend()
        ctx = EarthSciIntegrator.plan_context(EarthSciIntegrator.read_inputs(joinpath(dir, "run.json")), b)
        terms = EarthSciIntegrator.build_terms(ctx.model)
        for r in (1:length(terms), 2:length(terms), 4:length(terms))
            e2 = try
                EarthSciIntegrator.refuse_failing_term(b, ctx, terms[r]); nothing
            catch e
                e
            end
            @test e2 isa PlannerRefusal && e2.msg == err.msg
        end
        e4 = try
            EarthSciIntegrator.refuse_failing_term(b, ctx, terms[6:end]); nothing
        catch e
            e
        end
        @test e4 isa PlannerRefusal && occursin("term (K.y, 0, 5): ", e4.msg)
    end

    @testset "the probe document fails exactly when a term's own document fails (§5.2.2)" begin
        dir = joinpath(CONF, "plans", "refusals")
        checked = failed = 0
        for name in sort(collect(keys(JSON.parsefile(joinpath(dir, "expected-codes.json")))))
            b = DiffBackend()
            ctx, terms = try
                inp = EarthSciIntegrator.read_inputs(joinpath(dir, name, "run.json"))
                EarthSciIntegrator.check_scope(inp.flat, inp.file)
                EarthSciIntegrator.check_reserved_names(inp.file)
                c = EarthSciIntegrator.plan_context(inp, b)
                ts = EarthSciIntegrator.build_terms(c.model)
                # Match the forcing setup in `plan()` (§4.1).
                EarthSciIntegrator.mark_used_forcing!(c.model, ts)
                c, ts
            catch e
                e isa PlannerRefusal || rethrow()
                continue        # refused before pass 2
            end
            isempty(terms) && continue
            # Probe both structure and coefficients. The gamma fixture
            # fails only with coefficients.
            for coefficients in (false, true)
                probe = EarthSciIntegrator.probe_band_dicts(b, ctx, terms; coefficients)
                each = try
                    [EarthSciIntegrator.term_band_dicts(b, ctx, t; coefficients) for t in terms]
                catch e
                    (e isa PlannerRefusal && e.code == "band_model_failed") || rethrow()
                    nothing
                end
                # A probe that succeeds hides no term's failure, and gives its bands.
                @test (probe === nothing) == (each === nothing)
                probe === nothing || @test probe == each
                failed += probe === nothing
                checked += 1
            end
        end
        @test checked > 0 && failed > 0
    end

    @testset "a used data-fed parameter's default must be nonzero everywhere (§4.1)" begin
        # A default with a zero element (refusal fixture forcing-without-scale
        # has the missing default); the paths of the data are never opened.
        dir = mktempdir()
        src = joinpath(PFIX, "forced_column")
        doc = JSON.parsefile(joinpath(src, "model.esm"))
        doc["models"]["Col"]["variables"]["c0"]["default"] = [[1.0, 2.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]]
        write(joinpath(dir, "model.esm"), JSON.json(doc))
        cp(joinpath(src, "named.run.json"), joinpath(dir, "run.json"))
        e = try
            EarthSciIntegrator.plan(joinpath(dir, "run.json")); nothing
        catch err
            err
        end
        @test e isa PlannerRefusal && (e.code, e.at) == ("forcing_without_scale", "/model") && occursin("Col.c0", e.msg)
        # Unused, it needs none: Met.QV has no default and is planned.
        doc["models"]["Col"]["variables"]["c0"]["default"] = 1.5
        doc["models"]["Met"]["variables"]["QV"]["default"] = 0.0
        write(joinpath(dir, "model.esm"), JSON.json(doc))
        r = try
            EarthSciIntegrator.plan(joinpath(dir, "run.json")); nothing
        catch err
            err
        end
        @test r === nothing
    end

    @testset "write_plan removes an earlier plan's files" begin
        d = fixture_drafts["toy_robertson/rodas4"]
        dir = mktempdir()
        mkpath(joinpath(dir, "derived")); mkpath(joinpath(dir, "validation"))
        write(joinpath(dir, "derived", "old.rhs.esm"), "{}")
        write(joinpath(dir, "validation", "old.bandvalues.json"), "{}")
        write(joinpath(dir, "notes.txt"), "kept")
        write_plan(d, dir; bandvalues = true)
        @test !isfile(joinpath(dir, "derived", "old.rhs.esm"))
        @test !isfile(joinpath(dir, "validation", "old.bandvalues.json"))
        @test read(joinpath(dir, "notes.txt"), String) == "kept"
        @test sort!(readdir(joinpath(dir, "derived"))) == ["kinetics.jacobian.esm", "kinetics.rhs.esm"]
    end

    # §6.2 item 4: a Jacobian document has no `ic` equations, so the planner
    # gives every state without a `default` the `default` 1.0; otherwise
    # EarthSciAST refuses to build the document.
    @testset "a state with an ic equation and no default" begin
        src = joinpath(PFIX, "column_contraction")
        dir = mktempdir()
        cp(joinpath(src, "auto.run.json"), joinpath(dir, "auto.run.json"))
        doc = JSON.parsefile(joinpath(src, "model.esm"))
        delete!(doc["models"]["Mix"]["variables"]["q"], "default")
        write(joinpath(dir, "model.esm"), JSON.json(doc))
        d = EarthSciIntegrator.plan(joinpath(dir, "auto.run.json"))
        write_plan(d, joinpath(dir, "plan"))
        jacpath = joinpath(dir, "plan", "derived", "default_column.jacobian.esm")
        jac = JSON.parsefile(jacpath)
        @test jac["models"]["Mix"]["variables"]["q"]["default"] === 1.0
        @test jac["models"]["JacobianEval"]["variables"]["J_1"]["default"] === 0.0
        # The right-hand-side document keeps the `ic` equation and no default.
        rhs = JSON.parsefile(joinpath(dir, "plan", "derived", "default_column.rhs.esm"))
        @test !haskey(rhs["models"]["Mix"]["variables"]["q"], "default")
        # The Jacobian document builds on its own, with no caller `u0`.
        @test EarthSciAST.esm_problem(jacpath, (0.0, 1.0); compiler = :native) isa Any
        # The initial state is the `ic` equation's, as with the default, both
        # built afresh and through a cache: once filling it, once reusing it.
        golden = EarthSciIntegrator.plan_problem(joinpath(src, "auto.golden")).prob
        cache = Dict{Any, Any}()
        for pp in (
                EarthSciIntegrator.plan_problem(joinpath(dir, "plan")).prob,
                EarthSciIntegrator.plan_problem(joinpath(dir, "plan"); cache).prob,
                EarthSciIntegrator.plan_problem(joinpath(dir, "plan"); cache).prob,
            )
            @test pp.u0 == golden.u0
            op, gop = pp.operators["default_column"], golden.operators["default_column"]
            # The Jacobian document's own initial state: q at its `default`
            # 1.0 (§6.2 item 4), the band fields at zero.
            @test op.jac.u0[op.jac.perm] == ones(length(op.jac.perm))
            fields = setdiff(eachindex(op.jac.u0), op.jac.perm)
            @test length(fields) == op.jac.nslots - length(op.jac.perm) > 0
            @test all(iszero, op.jac.u0[fields])
            @test EarthSciIntegrator.evaluate(copy, op.jac, pp.u0, pp.p, pp.tspan[1]) ==
                EarthSciIntegrator.evaluate(copy, gop.jac, golden.u0, golden.p, golden.tspan[1])
        end
        @test length(cache) == 2
    end

    # §6.2 item 4, D89: a coefficient that divides by a state with no
    # `default`, the fixture `inverse_decay` (D(x) = -k/x, x started only by
    # its `ic` equation). At the `default` 1.0 the Jacobian document's
    # right-hand side at its own initial state is finite; at the former zero,
    # -k/x's coefficient k/x^2 was infinite. The document is evaluated as a
    # runtime evaluates it (spec/operator-interface.md §8.1): EarthSciAST's
    # native right-hand-side program.
    @testset "a band coefficient dividing by a state with no default" begin
        dir = mktempdir()
        write_plan(EarthSciIntegrator.plan(joinpath(PFIX, "inverse_decay", "auto.run.json")), joinpath(dir, "plan"))
        jacpath = only(filter(endswith(".jacobian.esm"), readdir(joinpath(dir, "plan", "derived"); join = true)))
        @test JSON.parsefile(jacpath)["models"]["M"]["variables"]["x"]["default"] === 1.0
        prob = EarthSciAST.esm_problem(jacpath, (0.0, 1.0); compiler = :native)
        prog = EarthSciAST.rhs_program(prob)
        @test EarthSciAST.n_states(prog) == length(prob.u0)
        du = fill(NaN, length(prob.u0))
        EarthSciAST.rhs!(
            du, prog, EarthSciAST.rhs_workspace(prog), prob.u0, zeros(EarthSciAST.tile_layout(prog).n_aux),
            EarthSciAST.parameter_vector(prog), 0.0, EarthSciAST.default_forcing_set(prog)
        )
        @test all(isfinite, du)
        b = only(filter(b -> b.name == "JacobianEval.J_1", EarthSciAST.state_layout(prog)))
        @test du[b.offset] == 0.5
    end

    # §6.2 item 4: a state with no `default`, or with `"default": null`, gets
    # 1.0; a state's own `default`, 0.0 included, is kept; a variable no `D`
    # equation defines is left alone. A model document with a null `default`
    # fails EarthSciAST's schema at load, so the null case is checked here, on
    # the documents' models directly.
    @testset "default_states! writes 1.0 where a state has none" begin
        D(x) = Dict{String, Any}("lhs" => Dict{String, Any}("op" => "D", "args" => ["M.$x"], "wrt" => "t"), "rhs" => 0.0)
        models = Dict{String, Any}(
            "M" => Dict{String, Any}(
                "variables" => Dict{String, Any}(
                    "a" => Dict{String, Any}("type" => "unknown"),
                    "b" => Dict{String, Any}("type" => "unknown", "default" => nothing),
                    "c" => Dict{String, Any}("type" => "unknown", "default" => 0.0),
                    "k" => Dict{String, Any}("type" => "parameter", "default" => nothing),
                ),
                "equations" => Any[D("a"), D("b"), D("c")],
            ),
        )
        EarthSciIntegrator.default_states!(models)
        v = models["M"]["variables"]
        @test v["a"]["default"] === 1.0
        @test v["b"]["default"] === 1.0
        @test v["c"]["default"] === 0.0
        @test v["k"]["default"] === nothing
    end

    # §5.9.4: a residual's probe state takes the shape of its first
    # candidate (Box.x over `a`), and the bands' row and column indices are
    # the residual's cell names (`_r1`), not index-set names, so a second
    # candidate of the same extents over another set (Box.y over `b`) is a
    # diagonal partner too. Kuhn's search then gives residual 1 Box.y
    # (residual 2 takes Box.x, which it can pair with only through it).
    @testset "diagonal pairs with candidates on differently named index sets (§5.9.4)" begin
        dir = mktempdir()
        idx(v) = Dict("op" => "index", "args" => [v, "c"])
        cell(e) = Dict(
            "lhs" => Dict("op" => "faq", "output_idx" => ["c"], "args" => [], "ranges" => Dict("c" => Dict("from" => "a")), "expr" => e),
            "rhs" => 0.0
        )
        model = Dict(
            "esm" => "2.1.0", "metadata" => Dict("name" => "two_sets"),
            "index_sets" => Dict("a" => Dict("kind" => "interval", "size" => 2), "b" => Dict("kind" => "interval", "size" => 2)),
            "models" => Dict(
                "Box" => Dict(
                    "variables" => Dict(
                        "x" => Dict("type" => "unknown", "shape" => ["a"], "default" => 0.0),
                        "y" => Dict("type" => "unknown", "shape" => ["b"], "default" => 0.0)
                    ),
                    "equations" => [
                        cell(Dict("op" => "-", "args" => [Dict("op" => "+", "args" => [idx("x"), idx("y")]), 1])),
                        cell(Dict("op" => "-", "args" => [idx("x"), Dict("op" => "*", "args" => [2, idx("y")])])),
                    ]
                )
            ),
            "solver" => Dict("time_span" => Dict("start" => 0, "end" => 1))
        )
        write(joinpath(dir, "model.esm"), JSON.json(model))
        write(
            joinpath(dir, "run.json"), JSON.json(
                Dict(
                    "esm_integrator" => "0.1.0", "model" => "model.esm", "step" => Dict("dt" => 1),
                    "operators" => Dict("box" => Dict("select" => Dict("components" => "Box"))),
                    "schedule" => Dict("solve" => "box", "unknowns" => ["Box.x", "Box.y"], "method" => Dict("newton" => Dict()))
                )
            )
        )
        d = EarthSciIntegrator.plan(joinpath(dir, "run.json"))
        res = JSON.parse(EarthSciIntegrator.plan_json(d))["operators"]["box"]["residuals"]
        @test [r["unknown"] for r in res] == ["Box.y", "Box.x"]
    end

    # spec/plan.md §7.1: the consistent initialization of a coupled node with
    # two algebraic operators (the refusal fixture dae-initialize-two-operators
    # with other `initialize` methods): picard, converged.rel_change and a
    # scale naming a variable are refused at their keys, and an omitted
    # linsolve resolves to dense_lu.
    @testset "the initialize of a DAE with two algebraic operators (§7.1)" begin
        src = joinpath(CONF, "plans", "refusals", "dae-initialize-two-operators")
        dir = mktempdir()
        cp(joinpath(src, "model.esm"), joinpath(dir, "model.esm"))
        base = JSON.parsefile(joinpath(src, "run.json"))
        function plan_with(ini)
            rc = deepcopy(base)
            rc["schedule"]["initialize"] = ini
            write(joinpath(dir, "run.json"), JSON.json(rc))
            return EarthSciIntegrator.plan(joinpath(dir, "run.json"))
        end
        refused(ini) = try
            plan_with(ini)
            nothing
        catch e
            e isa PlannerRefusal || rethrow()
            (e.code, e.at)
        end
        @test refused(Dict("picard" => Dict("freeze" => ["Box.y"]))) == ("unsupported_dae_initialize", "/schedule/initialize/picard")
        @test refused(Dict("newton" => Dict(), "converged" => Dict("rel_change" => "Box.y", "tol" => 1.0e-6))) ==
            ("unsupported_dae_initialize", "/schedule/initialize/converged/rel_change")
        @test refused(Dict("newton" => Dict(), "scale" => Dict("Box.w" => 2.0, "Box.y" => "Box.k"))) ==
            ("unsupported_dae_initialize", "/schedule/initialize/scale/Box.y")
        @test refused(Dict("newton" => Dict(), "linsolve" => Dict("sparse_block_lu" => Dict()))) ==
            ("unsupported_dae_initialize", "/schedule/initialize/linsolve")
        d = plan_with(Dict("newton" => Dict(), "scale" => Dict("Box.w" => 2.0)))
        @test JSON.parse(EarthSciIntegrator.plan_json(d))["schedule"]["initialize"]["linsolve"] == Dict("dense_lu" => Dict())
    end
end
