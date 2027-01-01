using EarthSciIntegrator
using JSON
using Test
@isdefined(REPO) || include("paths.jl")

struct UnvisitedICDependency <: EarthSciIntegrator.EarthSciAST.ASTExpr end
EarthSciIntegrator.EarthSciAST.free_variables(::UnvisitedICDependency) = error("unneeded IC dependency was visited")

@testset "IC dependency checks stop at the first match" begin
    ESI = EarthSciIntegrator
    AST = ESI.EarthSciAST
    flat = AST.FlattenedSystem(
        ; equations = [AST.Equation(AST.VarExpr("M.observed"), UnvisitedICDependency())],
        field_ics = ["M.x" => AST.VarExpr("M.observed"), "M.y" => AST.VarExpr("M.fed")]
    )
    @test ESI.ic_reads(flat, Set(["M.fed"]))
end

@testset "Gathering rebuilt gridded initial conditions" begin
    ESI = EarthSciIntegrator
    layout = ESI.DofLayout(Dict("M.x" => [64, 64], "M.y" => Int[]))
    # EarthSciAST puts the scalar first, while canonical order puts the field first.
    vm = ESI.EarthSciAST.StateLayout(["M.y"], ["M.x" => ([1, 1], [64, 64])])
    u0 = collect(Float64, 1:length(vm))
    gather(vm, layout) = ESI.initial_state_in_layout(n -> throw(ESI.ConfigError("missing $n")), u0, vm, layout)
    @test gather(vm, layout) == [u0[2:end]; u0[1]]
    # The permutation and result each need one entry per cell. Formatting
    # element names or building a string-keyed dictionary exceeds this budget.
    @test (@allocated gather(vm, layout)) < 32 * length(u0)

    subset = ESI.DofLayout(Dict("M.x" => [2, 2], "M.y" => Int[]))
    @test gather(vm, subset) == u0[[2, 3, 66, 67, 1]]
    @test_throws "missing M.x[65,1]" gather(vm, ESI.DofLayout(Dict("M.x" => [65, 1])))
end

@testset "A request's value is flattened in one pass" begin
    ESI = EarthSciIntegrator
    number(i, j, k) = 100.0i + 10j + k
    nested(element) = Any[Any[Any[element(i, j, k) for k in 1:4] for j in 1:3] for i in 1:2]
    flat = [number(i, j, k) for k in 1:4 for j in 1:3 for i in 1:2]
    @test ESI.flatten_default(nested(number)) == ([2, 3, 4], flat)
    # Integers among the numbers, as JSON writes them, and typed inner arrays.
    @test ESI.flatten_default(nested((i, j, k) -> k == 2 ? Int(number(i, j, k)) : number(i, j, k))) == ([2, 3, 4], flat)
    @test ESI.flatten_default([[1, 2], [3, 4], [5, 6]]) == ([3, 2], [1.0, 3.0, 5.0, 2.0, 4.0, 6.0])
    @test ESI.flatten_default(2) == (Int[], [2.0])
    @test ESI.flatten_default(Any[]) == ([0], Float64[])
    @test ESI.flatten_default(Any[Any[], Any[1.0]]) == ([2, 0], Float64[])
    ragged, other = "a ragged array", "an array of other than numbers"
    @test_throws ragged ESI.flatten_default(Any[Any[1.0, 2.0], Any[3.0]])
    @test_throws ragged ESI.flatten_default(Any[Any[1.0], 2.0])
    @test_throws other ESI.flatten_default(Any[Any[1.0], Any[Any[2.0]]])
    @test_throws other ESI.flatten_default(Any[1.0, true])
    @test_throws other ESI.flatten_default(Any[1.0, "2"])
    # With both faults the first element in column-major order decides.
    @test_throws ragged ESI.flatten_default(Any[Any[1.0, "x"], Any[1.0]])
    @test_throws other ESI.flatten_default(Any[Any["x", 1.0], Any[1.0]])
    # The numbers are written once, without a box for each.
    for row in (
            Any[float(i) for i in 1:10_000],
            Any[i for i in 1:10_000],
            Any[isodd(i) ? i : float(i) for i in 1:10_000],
        )
        ESI.flatten_default(Any[row])
        @test (@allocated ESI.flatten_default(Any[row])) < 2 * sizeof(Float64) * length(row)
    end
end

# D218: a plan loaded once and run once per request, each with its own
# defaults, as the Rust runtime's `run_plan --serve`.
@testset "Runs of a loaded plan with other defaults" begin
    ESI = EarthSciIntegrator
    model(a) = Dict(
        "esm" => "2.6.0", "metadata" => Dict("name" => "served"),
        "index_sets" => Dict("cell" => Dict("kind" => "interval", "size" => 2)),
        "models" => Dict(
            "M" => Dict(
                "variables" => Dict(
                    "x" => Dict("type" => "unknown", "shape" => ["cell"]),
                    "y" => Dict("type" => "unknown", "default" => 1.0),
                    "a" => Dict("type" => "parameter", "shape" => ["cell"], "default" => a),
                    "tab" => Dict("type" => "parameter", "shape" => ["cell"], "default" => [10.0, 20.0]),
                    "k" => Dict("type" => "parameter", "default" => 2.0),
                ),
                "equations" => [
                    Dict("lhs" => Dict("op" => "D", "args" => ["M.x"], "wrt" => "t"), "rhs" => "M.a"),
                    Dict("lhs" => Dict("op" => "ic", "args" => ["M.x"]), "rhs" => "M.a"),
                    # Use constant subscripts for live array reads and let
                    # the served scalar select the entry.
                    Dict(
                        "lhs" => Dict("op" => "D", "args" => ["M.y"], "wrt" => "t"),
                        "rhs" => Dict(
                            "op" => "ifelse", "args" => [
                                Dict("op" => "==", "args" => ["M.k", 1]),
                                Dict("op" => "index", "args" => ["M.tab", 1]),
                                Dict("op" => "index", "args" => ["M.tab", 2]),
                            ],
                        ),
                    ),
                ],
            ),
        ),
        "solver" => Dict("time_span" => Dict("start" => 0, "end" => 1)),
    )
    @testset "pass tally releases the rebuilt initial-state buffer" begin
        builds = ESI.PassBuilds()
        @noinline function build_and_drop(builds)
            file = ESI.EarthSciAST.load_string(JSON.json(model([3.0, 5.0])))
            prob = ESI.build_problem(
                builds, ESI.EarthSciAST.flatten(file), (0.0, 1.0); fill = NaN, compiler = :native,
                program_build = true, runtime_array_parameters = true
            )
            return WeakRef(prob.u0)
        end
        initial = build_and_drop(builds)
        GC.gc()
        @test initial.value === nothing
        recorded = only(pass_builds(builds))
        @test !recorded.program && recorded.label == "initial state" && !isempty(recorded.records)
    end
    config = Dict(
        "esm_integrator" => string(ESI.SPEC_VERSION), "model" => "model.esm",
        "operators" => Dict("main" => Dict("select" => Dict("components" => "M"))),
        "step" => Dict("dt" => 1), "schedule" => Dict("leaf" => "main", "alg" => "ForwardEuler", "dt" => "step"),
    )
    planned(dir, a) = begin
        mkpath(dir)
        write(joinpath(dir, "model.esm"), JSON.json(model(a)))
        write(joinpath(dir, "run.json"), JSON.json(config))
        ESI.write_plan(ESI.plan(joinpath(dir, "run.json")), joinpath(dir, "plan"))
        joinpath(dir, "plan")
    end
    mktempdir() do dir
        plan = planned(joinpath(dir, "base"), [1.0, 2.0])
        first, second, third = (joinpath(dir, "$k.json") for k in ("first", "second", "third"))
        input = IOBuffer(
            join(
                [
                    JSON.json(Dict("values" => Dict("M.a" => [3, 5]), "json" => first)),
                    # The array parameter holds; the scalar one is the plan's again.
                    JSON.json(Dict("json" => second)),
                    JSON.json(Dict("values" => Dict("M.x" => [7, 9], "M.y" => 0.5, "M.k" => 1), "json" => third)),
                    JSON.json(Dict("values" => Dict("M.nope" => 1))),
                    JSON.json(Dict("values" => Dict("M.a" => [1, 2, 3]))),
                    "not json",
                ], "\n"
            ) * "\n"
        )
        output, diagnostics = IOBuffer(), IOBuffer()
        serve_plan(plan; input, output, diagnostics)
        replies = [JSON.parse(l) for l in split(String(take!(output)), '\n'; keepempty = false)]
        @test length(replies) == 6
        @test all(r -> r["ok"], replies[1:3])
        @test !any(r -> r["ok"], replies[4:6])
        @test occursin("M.nope is no state, scalar parameter or array parameter", replies[4]["error"])
        @test occursin("M.a: 3 values for an array parameter of another size", replies[5]["error"])
        @test occursin("load", String(take!(diagnostics)))
        for path in (first, second)
            r = JSON.parsefile(path)
            @test r["t"] == [0.0, 1.0]
            # x starts at a (its `ic` equation, with the run's a) and grows by a.
            @test r["states"]["M.x"] == [[3.0, 5.0], [6.0, 10.0]]
            @test r["states"]["M.y"] == [[1.0], [21.0]]
        end
        r = JSON.parsefile(third)
        @test r["states"]["M.x"] == [[7.0, 9.0], [10.0, 14.0]]
        @test r["states"]["M.y"] == [[0.5], [10.5]]
        # The run is the run of the plan with its defaults edited.
        edited = planned(joinpath(dir, "edited"), [3.0, 5.0])
        run, _ = build_plan_run(edited)
        forward!(run)
        s = ESI.PlanServer(plan)
        served = ESI.serve_run!(s, Dict{String, Any}("M.a" => [3, 5]))
        @test served.outputs == run.outputs
        # The `ic` equation reads only the parameter M.a, so a run's initial
        # state is built from the document loaded once, with the run's values
        # as parameter overrides: the same state, bit for bit, as from the
        # document edited and loaded again.
        @test "M.a" in s.ic_names
        defaults = Dict{String, Any}("M.a" => [3, 5], "M.k" => 1)
        edited_prob = ESI.build_served_initial_problem(s, ESI.edited_initial_file(s, defaults))
        from_edit = ESI.initial_state_in_layout(n -> error(n), edited_prob.u0, edited_prob.var_map, s.pp.layout)
        @test reinterpret(UInt64, ESI.initial_with_defaults(s, defaults, Dict())) == reinterpret(UInt64, from_edit)
        # A projection pushdown miss still uses the prepared initial document.
        selection = ESI.NAMED_ARRAY_SLOTS ? ["M.a"] : nothing
        pd = ESI.PlanServer(plan; array_parameters = selection, passes = "projection_pushdown=on")
        @test ESI.serve_run!(pd, Dict{String, Any}("M.a" => [3, 5])).outputs == run.outputs

        if ESI.NAMED_ARRAY_SLOTS
            # D265: loaded with the names of the array parameters the runs set,
            # every other one is baked into the documents, with the same results.
            named = ESI.PlanServer(plan; array_parameters = ["M.a"])
            @test collect(keys(named.pp.arrays)) == ["M.a"]
            rhs = named.pp.prob.operators["main"].rhs
            @test [x.name for x in ESI.EarthSciAST.forcing_slots(rhs.prog) if x.kind === :array_parameter] == ["M.a"]
            file = ESI.EarthSciAST.load_string(JSON.json(model([3.0, 5.0])))
            initial = ESI.build_served_initial_problem(named, file)
            initial_rhs = ESI.EarthSciAST.rhs_program(initial)
            @test [x.name for x in ESI.EarthSciAST.forcing_slots(initial_rhs) if x.kind === :array_parameter] == ["M.a"]
            @test ESI.serve_run!(named, Dict{String, Any}("M.a" => [3, 5])).outputs == run.outputs
            @test_throws r"M\.tab is an array parameter the plan was not loaded to set" ESI.serve_run!(named, Dict{String, Any}("M.tab" => [1, 2]))
            # A name no document declares so is refused when the plan is loaded.
            @test_throws r"array parameters M\.k, M\.nope: no derived document" ESI.PlanServer(plan; array_parameters = ["M.a", "M.nope", "M.k"])
            # The command line's form.
            output = IOBuffer()
            serve_plan(
                plan; input = IOBuffer(JSON.json(Dict("values" => Dict("M.tab" => [1, 2]))) * "\n"), output,
                diagnostics = IOBuffer(), array_parameters = ["M.a"]
            )
            reply = JSON.parse(String(take!(output)))
            @test !reply["ok"] && occursin("name it when loading the plan", reply["error"])
        else
            @test_throws r"named array_parameters requires EarthSciAST.*#1103" ESI.PlanServer(plan; array_parameters = ["M.a"])
        end
    end
end

"""
Right-hand sides that give only some of a state's three cells: a label, the
expression, the definitions it uses, the starts with `k` = 5 and with `a` =
[4, 5, 6] (else 2 and [1, 2, 3]; the state's default is -1), and whether the
run's program gives them. A partial `faq` leaves the other cells at the
default, a `makearray` holds 0 there (esm-spec §4.3.2).
"""
function partial_starts()
    cells(name) = Dict(
        "op" => "faq", "args" => Any[], "output_idx" => ["i"], "ranges" => Dict("i" => [1, 2]),
        "expr" => Dict("op" => "index", "args" => [name, "i"])
    )
    array(value) = Dict("op" => "makearray", "args" => Any[], "regions" => [[[2, 3]]], "values" => Any[value])
    call(name, arg) = Dict("op" => name, "args" => [arg])
    part = Dict("params" => ["src"], "body" => cells("src"))
    outer = Dict("params" => ["s"], "body" => call("part", "s"))
    first_two = ([1, 2, -1], [4, 5, -1])
    last_two = ([0, 5, 5], [0, 2, 2])
    return (
        ("a faq", cells("M.a"), Dict(), first_two..., false),
        ("a definition with a faq", call("part", "M.a"), Dict("part" => part), first_two..., false),
        ("a definition that calls one", call("outer", "M.a"), Dict("part" => part, "outer" => outer), first_two..., false),
        ("a makearray", array("M.k"), Dict(), last_two..., true),
        ("a definition with a makearray", call("some", "M.k"), Dict("some" => Dict("params" => ["v"], "body" => array("v"))), last_two..., true),
    )
end

# A run's initial state is built from the document loaded once, with the
# run's scalar and array parameters as overrides: the run of the plan with its
# defaults edited.
@testset "Served initial states take the run's parameters as overrides" begin
    ESI = EarthSciIntegrator
    model(k, a) = Dict(
        "esm" => "2.6.0", "metadata" => Dict("name" => "served_ic_parameters"),
        "index_sets" => Dict("cell" => Dict("kind" => "interval", "size" => 2)),
        "models" => Dict(
            "M" => Dict(
                "variables" => Dict(
                    "x" => Dict("type" => "unknown", "shape" => ["cell"]),
                    "y" => Dict("type" => "unknown", "default" => 1.0),
                    "a" => Dict("type" => "parameter", "shape" => ["cell"], "default" => a),
                    "k" => Dict("type" => "parameter", "default" => k),
                ),
                "equations" => [
                    Dict("lhs" => Dict("op" => "D", "args" => ["M.x"], "wrt" => "t"), "rhs" => "M.a"),
                    Dict("lhs" => Dict("op" => "ic", "args" => ["M.x"]), "rhs" => "M.a"),
                    Dict("lhs" => Dict("op" => "ic", "args" => ["M.y"]), "rhs" => Dict("op" => "*", "args" => [2, "M.k"])),
                    Dict("lhs" => Dict("op" => "D", "args" => ["M.y"], "wrt" => "t"), "rhs" => "M.k"),
                ],
            ),
        ),
        "solver" => Dict("time_span" => Dict("start" => 0, "end" => 1)),
    )
    config = Dict(
        "esm_integrator" => string(ESI.SPEC_VERSION), "model" => "model.esm",
        "operators" => Dict("main" => Dict("select" => Dict("components" => "M"))),
        "step" => Dict("dt" => 1), "schedule" => Dict("leaf" => "main", "alg" => "ForwardEuler", "dt" => "step"),
    )
    planned(dir, k, a; doc = model(k, a)) = begin
        mkpath(dir)
        write(joinpath(dir, "model.esm"), JSON.json(doc))
        write(joinpath(dir, "run.json"), JSON.json(config))
        ESI.write_plan(ESI.plan(joinpath(dir, "run.json")), joinpath(dir, "plan"))
        joinpath(dir, "plan")
    end
    mktempdir() do dir
        plan = planned(joinpath(dir, "base"), 2.0, [1.0, 2.0])
        s = ESI.PlanServer(plan)
        @test issubset(["M.k", "M.a"], s.ic_names)
        for (n, (values, k, a)) in enumerate(
                (
                    (Dict{String, Any}("M.k" => 3.0), 3.0, [1.0, 2.0]),
                    (Dict{String, Any}("M.a" => [3, 5]), 2.0, [3.0, 5.0]),
                    (Dict{String, Any}("M.k" => 3.0, "M.a" => [3, 5]), 3.0, [3.0, 5.0]),
                )
            )
            run, _ = build_plan_run(planned(joinpath(dir, "edited-$n"), k, a))
            forward!(run)
            # x starts at a and y at 2k (their `ic` equations).
            @test ESI.serve_run!(s, values).outputs == run.outputs
        end
        @testset "the initial equations are built once and follow each run's values" begin
            I = s.ic_program
            @test I isa ESI.InitialProgram
            builds() = count(b -> b.label == "initial state", pass_builds(s.pp))
            before = builds()
            for values in (
                    Dict{String, Any}("M.k" => 3.0), Dict{String, Any}("M.k" => -0.0),
                    Dict{String, Any}("M.a" => [-0.0, 1.0e-310]), Dict{String, Any}("M.k" => 0.1, "M.a" => [0.3, -7]),
                )
                u = ESI.initial_with_defaults(s, values, Dict())
                @test s.ic_program === I && builds() == before
                @test reinterpret(UInt64, u) == reinterpret(UInt64, ESI.rebuild_initial(s, values, Dict()))
                before = builds()
            end
            # The validated buffer persists with its document value across runs.
            ESI.serve_run!(s, Dict("M.a" => [7, 9]))
            buf = s.flat_array_defaults["M.a"]
            @test buf === s.pp.arrays["M.a"].values
            @test ESI.serve_run!(s, Dict("M.k" => 4.0)).u0[s.dofs["M.x"]] == [7, 9]
            @test s.flat_array_defaults["M.a"] === buf
            # A program that fails gives no run, though a build succeeds.
            s.ic_program = ESI.InitialProgram(I.prog, nothing, I.aux, I.names, I.p, I.fixed, I.from, I.at)
            @test_throws r"program of the `ic` equations failed \(.*MethodError.*gave a state; the run does not take it"s ESI.serve_run!(
                s, Dict{String, Any}("M.k" => 3.0)
            )
            s.ic_program = I
        end
        @testset "initial rebuild uses the loaded document" begin
            fresh = ESI.PlanServer(plan)
            mv(fresh.initial_path, joinpath(dir, "initial.esm"))
            run = ESI.serve_run!(fresh, Dict("M.k" => 4.0))
            @test run.u0[fresh.dofs["M.y"]] == [8.0]
        end
    end
    @testset "partial initial equations start as a build does: $label" for (label, rhs, operators, k, a, program) in partial_starts()
        mktempdir() do dir
            doc = model(2.0, [1.0, 2.0, 3.0])
            doc["index_sets"]["cell"]["size"] = 3
            m = doc["models"]["M"]
            m["variables"]["x"] = Dict("type" => "unknown", "shape" => ["cell"], "default" => -1.0)
            m["equations"][2]["rhs"] = rhs
            isempty(operators) || (m["operators"] = operators)
            s = ESI.PlanServer(planned(dir, 2.0, [1.0, 2.0, 3.0]; doc))
            for (values, want) in ((Dict{String, Any}("M.k" => 5.0), k), (Dict{String, Any}("M.a" => [4, 5, 6]), a))
                u = ESI.serve_run!(s, values).u0
                @test reinterpret(UInt64, u) == reinterpret(UInt64, ESI.rebuild_initial(s, values, Dict()))
                @test u[s.dofs["M.x"]] == want
            end
            @test (s.ic_program isa ESI.InitialProgram) == program
        end
    end
    @testset "states without initial values are seeded before rebuilding" begin
        mktempdir() do dir
            doc = model(2.0, [1.0, 2.0])
            m = doc["models"]["M"]
            for n in ("z", "w")
                m["variables"][n] = Dict("type" => "unknown", "shape" => ["cell"])
                push!(m["equations"], Dict("lhs" => Dict("op" => "D", "args" => ["M.$n"], "wrt" => "t"), "rhs" => "M.a"))
            end
            s = ESI.PlanServer(planned(dir, 2.0, [1.0, 2.0]; doc))
            @test Set(keys(s.unset_initial)) == Set(["M.z", "M.w"])
            values = Dict{String, Any}("M.k" => 4.0, "M.z" => [5.0, 6.0])
            u = ESI.initial_with_defaults(s, values, Dict("M.z" => values["M.z"]))
            @test all(x -> x === NaN, u[s.dofs["M.w"]])
            @test_throws "no starting value for M.w" ESI.serve_run!(s, values)
            values["M.w"] = [7.0, 8.0]
            run = ESI.serve_run!(s, values)
            @test run.u0[s.dofs["M.z"]] == [5.0, 6.0]
            @test run.u0[s.dofs["M.w"]] == [7.0, 8.0]
            @test run.u0[s.dofs["M.y"]] == [8.0]
        end
    end
    @testset "initial builds reuse a matching projection rewrite" begin
        mktempdir() do dir
            doc = model(2.0, [1.0, 2.0])
            m = doc["models"]["M"]
            for n in ("source", "record", "receiver")
                doc["index_sets"][n] = Dict("kind" => "interval", "size" => 1)
            end
            for (n, axis, value) in (
                    ("west", "source", 0.0), ("south", "source", 0.0), ("east", "source", 2.0),
                    ("north", "source", 2.0), ("lon", "record", 1.0), ("lat", "record", 1.0),
                )
                m["variables"][n] = Dict("type" => "unknown", "shape" => [axis])
                push!(m["equations"], Dict("lhs" => n, "rhs" => Dict("op" => "const", "args" => [], "value" => [value])))
            end
            m["variables"]["transfer"] = Dict("type" => "parameter", "shape" => ["source", "receiver"], "default" => 3.0)
            m["variables"]["emissions"] = Dict("type" => "unknown", "shape" => ["source"])
            m["variables"]["concentration"] = Dict("type" => "unknown", "shape" => ["receiver"])
            op(name, args...) = Dict("op" => name, "args" => collect(args))
            at(name, inds...) = op("index", name, inds...)
            aggregate(i, ranges, args, expr) = Dict(
                "op" => "faq", "output_idx" => [i], "ranges" => Dict(k => Dict("from" => v) for (k, v) in ranges),
                "args" => args, "expr" => expr, "reduce" => "+"
            )
            contains = op(
                "and", op("<=", at("west", "c"), at("lon", "r")), op("<", at("lon", "r"), at("east", "c")),
                op("<=", at("south", "c"), at("lat", "r")), op("<", at("lat", "r"), at("north", "c"))
            )
            push!(
                m["equations"],
                Dict(
                    "lhs" => "emissions", "rhs" => aggregate(
                        "c", ("c" => "source", "r" => "record"), ["west", "south", "east", "north", "lon", "lat"],
                        op("ifelse", contains, 1.0, 0.0)
                    )
                ),
                Dict(
                    "lhs" => "concentration", "rhs" => aggregate(
                        "j", ("c" => "source", "j" => "receiver"), ["transfer", "emissions"],
                        op("*", at("transfer", "c", "j"), at("emissions", "c"))
                    )
                )
            )
            m["equations"][4]["rhs"] = op("+", at("M.concentration", 1), "M.k")
            plan = planned(dir, 2.0, [1.0, 2.0]; doc)
            # The rewrite matches model-local references. Keep the authored
            # spelling of the same RHS in this runtime fixture.
            rel = "derived/main.rhs.esm"
            rhs = JSON.json(doc)
            write(joinpath(plan, rel), rhs)
            manifest_path = joinpath(plan, "plan.json")
            manifest = JSON.parsefile(manifest_path)
            manifest["derived"][rel]["sha256"] = bytes2hex(ESI.sha256(rhs))
            write(manifest_path, JSON.json(manifest))
            selection = ESI.NAMED_ARRAY_SLOTS ? ["M.a"] : nothing
            s = ESI.PlanServer(plan; passes = "projection_pushdown=on", array_parameters = selection)
            @test s.projection_fired === true
            defaults = Dict("M.k" => 4.0)
            prob = ESI.build_served_initial_problem(s, s.initial_input; p = defaults)
            projection(records) = only(r for r in records if r.name == "projection_pushdown")
            @test !projection(ESI.problem_records(prob)).ran
            run = ESI.serve_run!(s, defaults)
            @test run.u0[s.dofs["M.y"]] == [8.0]
            @test run.u[s.dofs["M.y"]] == [15.0]
            record = projection(last(pass_builds(s.pp)).records)
            @test record.ran && record.fired == 1
        end
    end
end

@testset "Served array changes refresh a bound Rosenbrock leaf's Jacobian" begin
    ESI = EarthSciIntegrator
    fixture = joinpath(PFIX, "array_product")
    mktempdir() do dir
        cp(joinpath(fixture, "model.esm"), joinpath(dir, "model.esm"))
        config = JSON.parsefile(joinpath(fixture, "named.run.json"))
        config["time"]["end"] = 1
        config["schedule"]["dt"] = "step"
        config["schedule"]["bind_dt"] = Dict("Box.e" => "leaf")
        config["schedule"]["linsolve"] = "dense_lu"
        rc = joinpath(dir, "run.json")
        write(rc, JSON.json(config))
        plan = joinpath(dir, "plan")
        ESI.write_plan(ESI.plan(rc), plan)
        server = ESI.PlanServer(plan)
        ESI.serve_run!(server, Dict("Box.k" => [0.1, 0.2, 0.3]))
        changed = Dict("Box.k" => [0.6, 0.7, 0.8])
        reused = ESI.serve_run!(server, changed)
        fresh = ESI.serve_run!(ESI.PlanServer(plan), changed)
        @test reused.u == fresh.u
    end
end

@testset "An increment slot does not authorize a named serve override" begin
    ESI = EarthSciIntegrator
    plan = joinpath(PFIX, "step_increment", "leaf.golden")
    values = Dict("Box.growth" => fill(0.5, 4))
    @test ESI.serve_run!(ESI.PlanServer(plan), values).retcode == "Success"
    if ESI.NAMED_ARRAY_SLOTS
        server = ESI.PlanServer(plan; array_parameters = String[])
        @test haskey(server.pp.array_extents, "Box.growth")
        @test ESI.increment_range(server.pp.prob.pnames, "Box.growth", 4) !== nothing
        @test_throws r"Box\.growth is an array parameter the plan was not loaded to set" ESI.serve_run!(server, values)
        @test_throws ESI.ConfigError ESI.serve_run!(server, Dict("Box.growth[1]" => 0.5))
        @test isempty(server.array_defaults)
        @test ESI.serve_run!(server, Dict()).retcode == "Success"
    end
end

@testset "Served named arrays feed solve-invariant observeds" begin
    ESI = EarthSciIntegrator
    plan = joinpath(PFIX, "box_state_bound", "state_bound.golden")
    selection = ESI.NAMED_ARRAY_SLOTS ? ["Box.zmax"] : nothing
    server = ESI.PlanServer(plan; array_parameters = selection)
    invariant = server.pp.invariants["box"]
    # Boolean mode keeps both declared arrays. Named slots keep only the selection.
    expected = selection === nothing ? ["Box.b", "Box.zmax"] : selection
    stored = [a for (_, a) in invariant.F.resid.array_inputs.stored]
    names = sort([n for a in stored for (n, b) in server.pp.arrays if a === b])
    @test length(names) == length(stored)
    @test names == expected
    z = ESI.layout_dofs(server.pp, ["Box.z"])
    for cap in (0.125, 0.25)
        run = ESI.serve_run!(server, Dict("Box.zmax" => [cap, 10.0]))
        @test run.u[z] == [cap, 0.0]
    end
    @test invariant.evaluations == 2
end

@testset "Served solves read updated array bounds and scales" begin
    ESI = EarthSciIntegrator
    fixture = joinpath(PFIX, "box_scaled")
    mktempdir() do dir
        model = JSON.parsefile(joinpath(fixture, "model.esm"))
        box = model["models"]["Box"]
        box["variables"]["z"]["ub"] = "b"
        box["variables"]["b"]["default"] = [0.125, 0.25]
        # The residual stays negative at both upper bounds in both requests.
        box["equations"][1]["rhs"] = 1.0
        write(joinpath(dir, "model.esm"), JSON.json(model))
        config = JSON.parsefile(joinpath(fixture, "recover_method.run.json"))
        config["schedule"]["method"] = Dict("newton" => Dict(), "scale" => Dict("Box.z" => "Box.b"))
        rc = joinpath(dir, "run.json")
        write(rc, JSON.json(config))
        plan = joinpath(dir, "plan")
        ESI.write_plan(ESI.plan(rc), plan)
        server = ESI.PlanServer(plan)
        @test haskey(server.pp.arrays, "Box.b")
        z = ESI.layout_dofs(server.pp, ["Box.z"])
        for bounds in ([0.125, 0.25], [0.25, 0.125])
            run = ESI.serve_run!(server, Dict("Box.b" => bounds))
            @test run.u[z] == bounds
        end
        # A zero upper bound is valid, but a zero scale fails the solve.
        @test_throws "not positive and finite" ESI.serve_run!(server, Dict("Box.b" => [0.0, 0.125]))
    end
end

@testset "Array overrides are validated before they are retained" begin
    ESI = EarthSciIntegrator
    mktempdir() do dir
        doc = Dict(
            "esm" => "2.6.0", "metadata" => Dict("name" => "served_array"),
            "index_sets" => Dict("cell" => Dict("kind" => "interval", "size" => 2), "level" => Dict("kind" => "interval", "size" => 3)),
            "models" => Dict(
                "M" => Dict(
                    "variables" => Dict(
                        "x" => Dict("type" => "unknown", "default" => 1.0),
                        "scale" => Dict("type" => "parameter", "default" => 1.0),
                        "tab" => Dict("type" => "parameter", "shape" => ["cell", "level"], "default" => [[9, 10, 11], [19, 20, 21]]),
                    ),
                    "equations" => [
                        Dict(
                            "lhs" => Dict("op" => "ic", "args" => ["x"]),
                            # At scale = -1, asin(-2) throws in Julia.
                            # At scale = -0.25, asin is defined and sqrt returns NaN.
                            "rhs" => Dict(
                                "op" => "*", "args" => [
                                    Dict("op" => "sqrt", "args" => ["scale"]),
                                    Dict("op" => "+", "args" => [1, Dict("op" => "asin", "args" => [Dict("op" => "-", "args" => ["scale", Dict("op" => "abs", "args" => ["scale"])])])]),
                                    Dict("op" => "index", "args" => ["tab", 1, 1]),
                                ],
                            ),
                        ),
                        Dict(
                            "lhs" => Dict("op" => "D", "args" => ["x"], "wrt" => "t"),
                            "rhs" => Dict("op" => "*", "args" => ["scale", Dict("op" => "index", "args" => ["tab", 2, 2])]),
                        ),
                    ],
                ),
            ),
            "solver" => Dict("time_span" => Dict("start" => 0, "end" => 1)),
        )
        config = Dict(
            "esm_integrator" => string(ESI.SPEC_VERSION), "model" => "model.esm",
            "operators" => Dict("main" => Dict("select" => Dict("components" => "M"))),
            "step" => Dict("dt" => 1), "schedule" => Dict("leaf" => "main", "alg" => "ForwardEuler", "dt" => "step"),
        )
        write(joinpath(dir, "model.esm"), JSON.json(doc))
        rc = joinpath(dir, "run.json")
        write(rc, JSON.json(config))
        plan_dir = joinpath(dir, "plan")
        ESI.write_plan(ESI.plan(rc), plan_dir)
        s = ESI.PlanServer(plan_dir; passes = "interning=off")
        pending = copy(s.pp.pending_baked_defaults)
        @test any("M.scale" in candidates for (_, candidates) in pending)
        tab = [[1, 2, 3], [4, 5, 6]]
        @test ESI.serve_run!(s, Dict("M.tab" => tab)).u == [6.0]
        @test ESI.serve_run!(s, Dict("M.scale" => 1.0)).u == [6.0]
        @test s.pp.pending_baked_defaults == pending
        for bad in ([[1, 4], [2, 5], [3, 6]], [1, 4, 2, 5, 3, 6], [[1, 2, 3], [4, 5]])
            @test_throws ESI.ConfigError ESI.serve_run!(s, Dict("M.tab" => bad))
        end
        @test_throws ESI.ConfigError ESI.serve_run!(s, Dict("M.scale" => [1]))
        @test_throws ESI.ConfigError ESI.serve_run!(s, Dict("M.x" => [[7]]))
        # The shape is valid, but evaluating the IC fails with this scale.
        builds = ESI.pass_summary(s.pp).builds
        @test_throws "RHS must const-fold to a scalar" ESI.serve_run!(
            s, Dict{String, Any}("M.scale" => -1, "M.tab" => 2 .* tab)
        )
        @test isempty(s.pp.pending_baked_defaults)
        summary = ESI.pass_summary(s.pp)
        @test summary.builds == builds + length(pending)
        @test only(r for r in summary.passes if r.name == "interning" && r.backend === :native).builds == 0
        @test_throws "non-finite initial value for M.x" ESI.serve_run!(s, Dict{String, Any}("M.scale" => -0.25, "M.tab" => 2 .* tab))
        @test ESI.serve_run!(s, Dict("M.scale" => 4.0)).u == [22.0]
        @test isempty(s.pp.pending_baked_defaults)
        @test s.array_defaults["M.tab"] == tab
        @test ESI.serve_run!(s, Dict("M.scale" => -0.25, "M.x" => 7.0)).u == [5.75]
        # Reusing the caller's nested buffers must not change the retained
        # array, which both initialization and the RHS read on the next run.
        tab[1][1] = 99
        tab[2][2] = 77
        run = ESI.serve_run!(s, Dict())
        @test run.u0 == [1.0]
        @test run.u == [6.0]

        # A state with no starting value still gets the D229 diagnostic.
        m = doc["models"]["M"]
        delete!(m["variables"]["x"], "default")
        popfirst!(m["equations"])
        write(joinpath(dir, "model.esm"), JSON.json(doc))
        unset_plan = joinpath(dir, "unset_plan")
        ESI.write_plan(ESI.plan(rc), unset_plan)
        unset = ESI.PlanServer(unset_plan)
        @test_throws "no starting value for M.x (D229)" ESI.serve_run!(unset, Dict("M.tab" => [[1, 2, 3], [4, 5, 6]]))
        @test ESI.serve_run!(unset, Dict("M.x" => 7.0)).u0 == [7.0]
    end
end

@testset "Served scalars used in compiled join keys cannot change" begin
    ESI = EarthSciIntegrator
    doc = JSON.parse(
        """
        {
          "esm": "2.6.0",
          "metadata": {"name": "served_join"},
          "index_sets": {"rows": {"kind": "interval", "size": 4}, "keys": {"kind": "interval", "size": 2}},
          "models": {"M": {
            "variables": {
              "offset": {"type": "parameter", "default": 0.0},
              "rate": {"type": "parameter", "default": 1.0},
              "row_key": {"type": "unknown", "shape": ["rows"]},
              "want": {"type": "unknown", "shape": ["keys"]},
              "total": {"type": "unknown", "shape": ["keys"]},
              "acc": {"type": "unknown", "shape": ["keys"], "default": 0.0}
            },
            "equations": [
              {"lhs": "row_key", "rhs": {"op": "makearray", "args": [],
                "regions": [[[1,1]], [[2,2]], [[3,3]], [[4,4]]], "values": [1,2,1,2]}},
              {"lhs": "want", "rhs": {"op": "faq", "args": [], "output_idx": ["k"],
                "ranges": {"k": {"from": "keys"}}, "expr": {"op": "+", "args": ["k", "offset"]}}},
              {"lhs": "total", "rhs": {"op": "faq", "args": [], "semiring": "sum_product",
                "output_idx": ["k"], "ranges": {"k": {"from": "keys"}, "r": {"from": "rows"}},
                "join": [{"on": [["want", "row_key"]]}],
                "expr": {"op": "*", "args": ["rate",
                  {"op": "index", "args": ["want", "k"]}, {"op": "index", "args": ["row_key", "r"]}]}}},
              {"lhs": {"op": "D", "args": ["acc"], "wrt": "t"}, "rhs": "total"}
            ]
          }},
          "solver": {"time_span": {"start": 0, "end": 1}}
        }
        """
    )
    mktempdir() do dir
        write(joinpath(dir, "model.esm"), JSON.json(doc))
        rc = joinpath(dir, "run.json")
        write(
            rc, JSON.json(
                Dict(
                    "esm_integrator" => string(ESI.SPEC_VERSION), "model" => "model.esm",
                    "operators" => Dict("main" => Dict("select" => Dict("components" => "M"))),
                    "step" => Dict("dt" => 1), "schedule" => Dict("leaf" => "main", "alg" => "ForwardEuler", "dt" => "step"),
                )
            )
        )
        plan_dir = joinpath(dir, "plan")
        ESI.write_plan(ESI.plan(rc), plan_dir)
        s = ESI.PlanServer(plan_dir)
        @test_throws r"M\.offset is baked" ESI.serve_run!(s, Dict("M.offset" => 1.0))
        run = ESI.serve_run!(s, Dict("M.offset" => 0.0, "M.rate" => 2.0))
        @test run.u[s.dofs["M.acc"]] == [4.0, 16.0]

        # The initial program also folds the join key. Exercise initialization
        # directly because the operator itself rejects changes to the offset.
        # State the equality in the summand too, since the IC evaluator
        # iterates all rows while the compiled join visits matching rows.
        equations = doc["models"]["M"]["equations"]
        total = equations[3]["rhs"]
        product = total["expr"]
        match_key = Dict("op" => "==", "args" => product["args"][2:3])
        total["expr"] = Dict("op" => "ifelse", "args" => Any[match_key, product, 0])
        push!(equations, Dict("lhs" => Dict("op" => "ic", "args" => ["acc"]), "rhs" => "total"))
        write(joinpath(dir, "model.esm"), JSON.json(doc))
        ic_dir = joinpath(dir, "ic-plan")
        ESI.write_plan(ESI.plan(rc), ic_dir)
        server = ESI.PlanServer(ic_dir)
        initial(offset) = ESI.initial_with_defaults(server, Dict("M.offset" => offset), Dict())
        @test initial(0.0) == server.u0
        @test server.ic_program.fixed["M.offset"] == 0.0
        builds() = count(b -> b.label == "initial state", pass_builds(server.pp))
        before = builds()
        @test initial(1.0)[server.dofs["M.acc"]] == [8.0, 0.0]
        @test builds() == before + 1
    end
end

@testset "A failed solve publishes no trajectory" begin
    ESI = EarthSciIntegrator
    mktempdir() do dir
        fixture = joinpath(PFIX, "box_state_scale")
        plan_dir = joinpath(dir, "plan")
        ESI.write_plan(ESI.plan(joinpath(fixture, "late_scale.run.json")), plan_dir)
        json = joinpath(dir, "failed.json")
        input = IOBuffer(JSON.json(Dict("json" => json)) * "\n")
        output = IOBuffer()
        serve_plan(plan_dir; input, output, diagnostics = IOBuffer())
        reply = JSON.parse(String(take!(output)))
        @test reply["ok"] == false
        @test occursin("SolveFailure", reply["error"])
        @test occursin("not positive", reply["error"])
        @test !ispath(json)
    end
end

@testset "Served ICs use the plan's data providers" begin
    ESI = EarthSciIntegrator
    mktempdir() do dir
        model = joinpath(dir, "model.esm")
        toys = joinpath(CONF, "toys")
        cp(joinpath(toys, "data"), joinpath(dir, "data"))
        doc = JSON.parsefile(joinpath(toys, "data_decay_ic.esm"))
        decay = doc["models"]["Decay"]
        decay["variables"]["bias"] = Dict("type" => "parameter", "default" => 1.0)
        decay["variables"]["v"] = Dict("type" => "unknown")
        push!(
            decay["equations"],
            Dict("lhs" => Dict("op" => "ic", "args" => ["v"]), "rhs" => "bias"),
            Dict("lhs" => Dict("op" => "D", "args" => ["v"], "wrt" => "t"), "rhs" => "bias"),
        )
        write(model, JSON.json(doc))
        config = Dict(
            "esm_integrator" => string(ESI.SPEC_VERSION), "model" => "model.esm",
            "operators" => Dict("decay" => Dict("select" => Dict("components" => "Decay"))),
            "step" => Dict("dt" => 3600, "hit" => ["forcing_refresh"]),
            "schedule" => Dict("leaf" => "decay", "alg" => "ForwardEuler", "dt" => "step"),
        )
        rc = joinpath(dir, "run.json")
        write(rc, JSON.json(config))
        plan_dir = joinpath(dir, "plan")
        ESI.write_plan(ESI.plan(rc; tspan = [79200, 82800]), plan_dir)
        s = ESI.PlanServer(plan_dir; model)
        @test s.u0 == [1.0, 1.25, 1.5, 1.0]
        @test ESI.serve_run!(s, Dict("Decay.bias" => 2.0)).u0 == [1.0, 1.25, 1.5, 2.0]
        @test ESI.serve_run!(s, Dict()).u0 == s.u0

        # The default s[2] is 1.0, but the provider supplies 1.25.
        decay["variables"]["tab"] = Dict("type" => "parameter", "shape" => ["x"], "default" => [1, 2, 3])
        decay["equations"][end - 1]["rhs"] = Dict(
            "op" => "sqrt", "args" => [Dict("op" => "-", "args" => [1.125, Dict("op" => "index", "args" => ["Decay.s", 2])])]
        )
        decay["equations"][end]["rhs"] = Dict("op" => "index", "args" => ["Decay.tab", 1])
        write(model, JSON.json(doc))
        plan_dir = joinpath(dir, "nan_plan")
        ESI.write_plan(ESI.plan(rc; tspan = [79200, 82800]), plan_dir)
        selection = ESI.NAMED_ARRAY_SLOTS ? ["Decay.tab"] : nothing
        s = ESI.PlanServer(plan_dir; model, array_parameters = selection)
        @test_throws "non-finite initial value for Decay.v" ESI.serve_run!(s, Dict("Decay.tab" => [4, 5, 6]))
        run = ESI.serve_run!(s, Dict("Decay.v" => 2.0))
        @test run.u[only(s.dofs["Decay.v"])] == 3602.0
    end
end
