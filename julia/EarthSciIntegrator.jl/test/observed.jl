# `ObservedDocument` and `observed_values` (issue #91): observed values read
# from a compiled program without making them states. The same documents and
# values as rust/earthsci-integrator-planner/tests/observed.rs.

using EarthSciIntegrator: ObservedDocument, observed_values, observed_names, observed_document, observed_state,
    OBSERVED_COMPONENT, DofLayout, build_document, eval_rhs, load_wire

_D(x) = Dict{String, Any}("op" => "D", "args" => Any[x], "wrt" => "t")
_op(op, args...) = Dict{String, Any}("op" => op, "args" => Any[args...])

# One state `M.x` (`D(x) = -k x`) with the observeds `a = 3 x`, `b = a + k t`
# (an observed reading another) and the array `f[i] = c[i] b`.
observed_stateful() = Dict{String, Any}(
    "esm" => "2.6.0",
    "metadata" => Dict{String, Any}("name" => "observed_stateful"),
    "index_sets" => Dict{String, Any}("cell" => Dict{String, Any}("kind" => "interval", "size" => 3)),
    "models" => Dict{String, Any}(
        "M" => Dict{String, Any}(
            "variables" => Dict{String, Any}(
                "x" => Dict{String, Any}("type" => "unknown", "default" => 2.0),
                "k" => Dict{String, Any}("type" => "parameter", "default" => 0.5),
                "c" => Dict{String, Any}("type" => "parameter", "shape" => Any["cell"], "default" => Any[1.0, 2.0, 3.0]),
                "a" => Dict{String, Any}("type" => "unknown"),
                "b" => Dict{String, Any}("type" => "unknown"),
                "f" => Dict{String, Any}("type" => "unknown", "shape" => Any["cell"]),
            ),
            "equations" => Any[
                Dict{String, Any}("lhs" => _D("x"), "rhs" => _op("*", -1, "k", "x")),
                Dict{String, Any}("lhs" => "a", "rhs" => _op("*", 3, "x")),
                Dict{String, Any}("lhs" => "b", "rhs" => _op("+", "a", _op("*", "k", "t"))),
                Dict{String, Any}(
                    "lhs" => "f", "rhs" => Dict{String, Any}(
                        "op" => "faq", "args" => Any[], "output_idx" => Any["i"],
                        "ranges" => Dict{String, Any}("i" => Dict{String, Any}("from" => "cell")),
                        "expr" => _op("*", _op("index", "c", "i"), "b"),
                    )
                ),
            ],
        ),
    ),
)

# No states at all: the parameter `g` and the observeds `y = 2 g`, `z = y + t`.
observed_stateless() = Dict{String, Any}(
    "esm" => "2.6.0",
    "metadata" => Dict{String, Any}("name" => "observed_stateless"),
    "models" => Dict{String, Any}(
        "S" => Dict{String, Any}(
            "variables" => Dict{String, Any}(
                "g" => Dict{String, Any}("type" => "parameter", "default" => 4.0),
                "y" => Dict{String, Any}("type" => "unknown"),
                "z" => Dict{String, Any}("type" => "unknown"),
            ),
            "equations" => Any[
                Dict{String, Any}("lhs" => "y", "rhs" => _op("*", 2, "g")),
                Dict{String, Any}("lhs" => "z", "rhs" => _op("+", "y", "t")),
            ],
        ),
    ),
)

# `M.x` with no observeds at all (`D(x) = -k x`).
observed_none() = Dict{String, Any}(
    "esm" => "2.6.0",
    "metadata" => Dict{String, Any}("name" => "observed_none"),
    "models" => Dict{String, Any}(
        "M" => Dict{String, Any}(
            "variables" => Dict{String, Any}(
                "x" => Dict{String, Any}("type" => "unknown", "default" => 2.0),
                "k" => Dict{String, Any}("type" => "parameter", "default" => 0.5),
            ),
            "equations" => Any[Dict{String, Any}("lhs" => _D("x"), "rhs" => _op("*", -1, "k", "x"))],
        ),
    ),
)

# `M.x` (`D(x) = -s x`) with the data-fed parameter `s` (`default` 2) and the
# observed `y = s x`.
observed_fed() = Dict{String, Any}(
    "esm" => "2.6.0",
    "metadata" => Dict{String, Any}("name" => "observed_fed"),
    "data_sources" => Dict{String, Any}(
        "Scale" => Dict{String, Any}(
            "kind" => "static",
            "source" => Dict{String, Any}("url_template" => "data/observed_fed/scale.nc"),
            "metadata" => Dict{String, Any}("esio_format" => "netcdf"),
        ),
    ),
    "models" => Dict{String, Any}(
        "M" => Dict{String, Any}(
            "variables" => Dict{String, Any}(
                "x" => Dict{String, Any}("type" => "unknown", "default" => 1.0),
                "s" => Dict{String, Any}(
                    "type" => "parameter", "default" => 2.0,
                    "update" => Dict{String, Any}("kind" => "data", "source" => "Scale", "from" => Dict{String, Any}("file_variable" => "S")),
                ),
                "y" => Dict{String, Any}("type" => "unknown"),
            ),
            "equations" => Any[
                Dict{String, Any}("lhs" => _D("x"), "rhs" => _op("*", -1, "s", "x")),
                Dict{String, Any}("lhs" => "y", "rhs" => _op("*", "s", "x")),
            ],
        ),
    ),
)

_param(O, name) = findfirst(s -> s.name == name, EarthSciIntegrator.EarthSciAST.parameters(O.built.prog))

@testset "observed values (issue #91)" begin
    @testset "observed_document adds one probe state per observed" begin
        doc, pairs = observed_document(observed_stateful())
        @test pairs == ["M.a" => observed_state(1), "M.b" => observed_state(2), "M.f" => observed_state(3)]
        @test doc["models"]["M"] == observed_stateful()["models"]["M"]
        probe = doc["models"][OBSERVED_COMPONENT]
        @test probe["variables"]["o_3"]["shape"] == ["cell"]
        @test probe["equations"][2]["rhs"] == "M.b"
        clash = observed_stateful()
        clash["models"][OBSERVED_COMPONENT] = Dict{String, Any}("variables" => Dict{String, Any}(), "equations" => Any[])
        @test_throws ErrorException observed_document(clash)
        # So is a component of any other kind with that name.
        clash = observed_fed()
        clash["data_sources"][OBSERVED_COMPONENT] = clash["data_sources"]["Scale"]
        @test_throws ErrorException observed_document(clash)
        # A document whose top-level keys are Symbols keeps its models.
        sym = Dict{Symbol, Any}(Symbol(k) => v for (k, v) in observed_stateful())
        sdoc, spairs = observed_document(sym)
        @test spairs == pairs
        @test sdoc["models"]["M"] == observed_stateful()["models"]["M"]
        @test !haskey(sdoc, :models)
    end

    @testset "a document with no observeds" begin
        L = DofLayout(Dict("M.x" => 0), Dict("M.x" => Int[]), ["M.x"])
        O = ObservedDocument(observed_none(), L, (0.0, 10.0))
        @test isempty(observed_names(O))
        @test isempty(observed_values(O, [2.0], copy(O.built.pvec), 1.0))
        plain = build_document(load_wire(observed_none()), L, (0.0, 10.0))
        @test eval_rhs(O.built, [2.0], 1.0) == eval_rhs(plain, [2.0], 1.0)
    end

    @testset "a data-fed parameter at its default" begin
        L = DofLayout(Dict("M.x" => 0), Dict("M.x" => Int[]), ["M.x"])
        O = ObservedDocument(observed_fed(), L, (0.0, 10.0))
        @test observed_values(O, [3.0], copy(O.built.pvec), 0.0) == Dict("M.y" => [6.0])
    end

    @testset "a stateful document" begin
        L = DofLayout(Dict("M.x" => 0), Dict("M.x" => Int[]), ["M.x"])
        O = ObservedDocument(observed_stateful(), L, (0.0, 10.0))
        @test observed_names(O) == ["M.a", "M.b", "M.f"]
        p = copy(O.built.pvec)
        obs = observed_values(O, [2.0], p, 1.0)
        # `b` reads `a`'s value, not zero; `f` reads `b`'s.
        @test obs == Dict("M.a" => [6.0], "M.b" => [6.5], "M.f" => [6.5, 13.0, 19.5])
        p2 = copy(p)
        p2[_param(O, "M.k")] = 2.0
        obs = observed_values(O, [-1.0], p2, 3.0)
        @test obs == Dict("M.a" => [-3.0], "M.b" => [3.0], "M.f" => [3.0, 6.0, 9.0])
        # The document's own right-hand side is unchanged.
        plain = build_document(load_wire(observed_stateful()), L, (0.0, 10.0))
        for u in (2.0, -1.0, 0.25)
            @test eval_rhs(O.built, [u], 1.0) == eval_rhs(plain, [u], 1.0)
        end
        @test_throws ErrorException observed_values(O, [1.0, 2.0], p, 0.0)
        @test_throws ErrorException observed_values(O, [1.0], Float64[], 0.0)
    end

    @testset "a stateless document" begin
        L = DofLayout(Dict{String, Int}(), Dict{String, Vector{Int}}(), String[])
        O = ObservedDocument(observed_stateless(), L, (0.0, 10.0))
        @test observed_names(O) == ["S.y", "S.z"]
        p = copy(O.built.pvec)
        @test observed_values(O, Float64[], p, 3.0) == Dict("S.y" => [8.0], "S.z" => [11.0])
        p[_param(O, "S.g")] = -1.0
        @test observed_values(O, Float64[], p, 0.5) == Dict("S.y" => [-2.0], "S.z" => [-1.5])
    end
end

# A document read from memory whose subsystem `ref` is relative to the file it
# came from (D226): `base_path` resolves it, as loading the file would. The
# same document as rust/earthsci-integrator-planner/tests/observed.rs.
@testset "a document with a file-relative subsystem ref" begin
    dir = mktempdir()
    write(
        joinpath(dir, "sub.esm"), JSON.json(
            Dict{String, Any}(
                "esm" => "2.6.0", "metadata" => Dict{String, Any}("name" => "observed_sub"),
                "models" => Dict{String, Any}(
                    "Sub" => Dict{String, Any}(
                        "variables" => Dict{String, Any}(
                            "g" => Dict{String, Any}("type" => "parameter", "default" => 4.0),
                            "z" => Dict{String, Any}("type" => "unknown"),
                        ),
                        "equations" => Any[Dict{String, Any}("lhs" => "z", "rhs" => _op("*", 2, "g"))],
                    ),
                ),
            )
        )
    )
    doc = observed_none()
    doc["metadata"]["name"] = "observed_ref"
    doc["models"]["M"]["subsystems"] = Dict{String, Any}("Sub" => Dict{String, Any}("ref" => "./sub.esm"))
    L = DofLayout(Dict("M.x" => 0), Dict("M.x" => Int[]), ["M.x"])
    O = ObservedDocument(doc, L, (0.0, 10.0); base_path = dir)
    @test observed_names(O) == ["M.Sub.z"]
    @test observed_values(O, [2.0], copy(O.built.pvec), 1.0) == Dict("M.Sub.z" => [8.0])
    @test first(observed_document(doc; base_path = dir)[2]) == ("M.Sub.z" => observed_state(1))
    # Without it the reference resolves against the working directory, which
    # has no sub.esm.
    @test_throws Exception cd(() -> ObservedDocument(doc, L, (0.0, 10.0)), mktempdir())
end
