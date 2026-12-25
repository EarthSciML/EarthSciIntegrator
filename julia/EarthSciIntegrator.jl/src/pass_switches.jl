# EarthSciAST's optimization-pass switches for every document of a plan
# (spec/operator-interface.md §8.1, D249).
#
# EarthSciAST names the passes a build applies and lets a caller switch each
# one per build (the `passes` keyword of `esm_problem`; EarthSciAST's
# esm-libraries-spec §2.5.14). A run takes the switches as a run-time option
# (the keyword `passes` of `plan_problem`, `build_plan_run` and `serve_plan`,
# `tools/run_plan.jl --passes`), never a key of the plan or the run config,
# and every EarthSciAST Problem the runtime builds from the plan is built by
# `build_problem`, which sets them. No other runtime code calls `esm_problem`
# (the test `pass_switches.jl` checks), so a new place that builds a document
# cannot leave the switches out.
#
# These are not the planner's passes (`kept_observeds`, ...), which the run
# config's `passes` switches (spec/run-config.md §7.6) and which have already
# run when a plan is loaded: `pass_switches` refuses a planner pass's name,
# saying where it is switched, and the planner refuses one of these in the run
# config.
#
# `PassBuilds` keeps what every build of the plan did: each program built from
# a derived document (and each lane program cut from one), and each Problem
# built for no program (an initial state, the model's data). Their pass records
# (`EarthSciAST.pass_records`) are read when asked: `pass_builds` lists them and
# `pass_summary` adds them up.

"""
    PassBuilds(passes = nothing)

How the runtime builds every EarthSciAST Problem of one plan: the run's
optimization-pass switches (`passes`, any form [`pass_switches`](@ref) takes;
`nothing`, every pass at its default) and the builds made with them, whose pass
records [`pass_builds`](@ref) and [`pass_summary`](@ref) read.
"""
struct PassBuilds
    switches::Dict{String, Bool}
    lock::ReentrantLock
    # Each build, in the order built: its label and the program, or the pass
    # records of a Problem built for no program (the records only, so that a
    # long-lived server keeps no Problem of a run's initial state).
    built::Vector{Pair{String, Any}}
    # The objects in `built`, so that a build noted twice (a cached document
    # credited again) counts once.
    seen::IdDict{Any, Nothing}
end

PassBuilds(passes = nothing) = PassBuilds(pass_switches(passes), ReentrantLock(), Pair{String, Any}[], IdDict{Any, Nothing}())

"""The backends whose passes run for the programs this runtime builds: every plan document is built `:native`."""
const PLAN_BACKENDS = (:native,)

"""
    pass_switches(passes) -> Dict{String, Bool}

The switches `passes` (a dictionary or named tuple of `name => Bool`, a vector
of pairs, or the text `"cadence_tiers=off,interning=off"`; `nothing`, none),
checked before anything is built (D249). Refused, as a [`ConfigError`](@ref)
that says why: a pass of the planner (switched in the run config's `passes`,
spec/run-config.md §7.6), a name EarthSciAST does not know or a switch that is
not on or off (`EarthSciAST.pass_switches`), and a backend pass of a backend
the plan's programs are not built by.
"""
pass_switches(::Nothing) = Dict{String, Bool}()
pass_switches(nt::NamedTuple) = pass_switches(collect(pairs(nt)))
pass_switches(d::AbstractDict) = pass_switches(collect(d))
function pass_switches(passes::Union{AbstractString, AbstractVector})
    names = passes isa AbstractString ?
        [String(strip(first(split(p, '='; limit = 2)))) for p in split(passes, ',')] :
        [String(string(first(p))) for p in passes]
    planner = planner_passes()
    for n in names
        n in planner && throw(
            ConfigError(
                "passes: `$n` is a pass of the planner, not of EarthSciAST: switch it in the run config's " *
                    "`passes` (spec/run-config.md §7.6) and plan again; a plan holds its result. The run-time " *
                    "switches are EarthSciAST's passes: " * join((p.name for p in EarthSciAST.optimization_passes()), ", ")
            )
        )
    end
    switches = try
        EarthSciAST.pass_switches(passes)
    catch e
        e isa EarthSciAST.SimulateError || rethrow()
        throw(ConfigError("passes: " * replace(e.msg, r"^esm_problem: passes: " => "")))
    end
    for (name, _) in switches
        info = only(p for p in EarthSciAST.optimization_passes() if p.name == name)
        info.level === :backend && isempty(intersect(info.backends, PLAN_BACKENDS)) && throw(
            ConfigError(
                "passes: `$name` is a pass of the $(join(info.backends, " and ")) backend, and this runtime " *
                    "builds a plan's programs with the $(join(PLAN_BACKENDS, " and ")) compiler, which does not run it"
            )
        )
    end
    return switches
end

"""
    planner_passes() -> Vector{String}

The planner's optimization passes, which the run config's `passes` switches
(spec/run-config.md §7.6), in the run-config schema's order. They are not
EarthSciAST's optimization passes, which a runtime switches at run time.
"""
function planner_passes()
    passes = get(run_config_schema()["properties"], "passes", Dict())
    return collect(String, keys(get(passes, "properties", Dict())))
end

"""
    pass_switch_text(switches) -> String

The switches as text, `name=on|off` in name order: the form a report and a
cache key carry.
"""
pass_switch_text(s::AbstractDict) = join(("$k=$(v ? "on" : "off")" for (k, v) in sort!(collect(s); by = first)), ",")

"""
    build_problem(b::PassBuilds, input, tspan; fill = nothing, label = "initial state", note = true, kwargs...) -> EsmProblem

EarthSciAST's Problem of `input` (`esm_problem(input, tspan; kwargs...)`, or
with `fill` the planner's `esm_problem_unset_initial(input, tspan, fill;
kwargs...)`, D229) with the run's pass switches. The one place the runtime
builds a Problem (D249). With `note`, it is one of the plan's builds, named
`label`; a caller that builds a program of it notes the program instead
([`note_build!`](@ref)).
"""
function build_problem(
        b::PassBuilds, input, tspan; fill = nothing, label::AbstractString = "initial state",
        note::Bool = true, projection_prepared::Bool = false, kwargs...
    )
    if input isa SelectedSource
        return build_problem(b, input.doc, tspan; fill, label, note, select_flat = input.select, kwargs...)
    end
    switches = b.switches
    if projection_prepared
        # This input was selected after the document pass already ran.
        switches = copy(switches)
        switches["projection_pushdown"] = false
    end
    prob = fill === nothing ?
        EarthSciAST.esm_problem(input, tspan; passes = switches, kwargs...) :
        esm_problem_unset_initial(input, tspan, fill; passes = switches, kwargs...)
    note && note_build!(b, label, problem_records(prob))
    return prob
end

"""
    SelectedSource(doc, select)

The unflattened source `doc` of a document whose equations are selected after
flattening by `select` (a function of the flattened system): built with
EarthSciAST's `select_flat`, so the document passes that run before
flattening (`projection_pushdown`) reach it.
"""
struct SelectedSource
    doc::Any
    select::Any
end

"""Whether this EarthSciAST's `esm_problem` takes `select_flat` (after 0.21.1)."""
const SELECT_FLAT = any(m -> :select_flat in Base.kwarg_decl(m), methods(EarthSciAST.esm_problem))

"""The pass records of the Problem `prob`, standing for it among a plan's builds (a Problem is not kept)."""
problem_records(prob) = collect(EarthSciAST.pass_records(prob))

# A frozen-observeds program is lowered from a selection of the already
# rewritten document. Keep the document pass record alongside the program.
function with_projection_record(records, fired::Bool)
    return EarthSciAST.PassRecord[
        r.name == "projection_pushdown" ? EarthSciAST.PassRecord(r.name, r.level, r.backend, true, Int(fired)) : r
            for r in records
    ]
end

build_records(x::AbstractVector) = copy(x)
build_records(x) = collect(EarthSciAST.pass_records(x))

# A program lowered from a selection whose source ran the document pass
# apart, and whether that pass fired. The program's field is untyped: as a
# type parameter, a program's type makes what is built of it compile again
# for each document.
struct ProjectedProgram
    prog::Any
    fired::Bool
end
build_records(x::ProjectedProgram) = with_projection_record(EarthSciAST.pass_records(x.prog), x.fired)

"""
    note_build!(b::PassBuilds, label, x)

Count the program `x`, or the pass records `x` of a Problem
([`problem_records`](@ref)), among the plan's builds, named `label` (a
document's path in the plan); a build noted before counts once.
"""
function note_build!(b::PassBuilds, label::AbstractString, @nospecialize(x))
    # Not compiled for the program's type, which spells out the document's
    # expressions: hence no closure over `x` and no `Pair` of its type.
    @lock b.lock begin
        if !haskey(b.seen, x)
            b.seen[x] = nothing
            push!(b.built, Pair{String, Any}(String(label), x))
        end
    end
    return nothing
end

"""
    pass_builds(b::PassBuilds) -> Vector
    pass_builds(pp::PlanProblem) -> Vector

Every build of the plan so far, in the order built, as named tuples `(label,
program, records)`: `label` the document's path in the plan (or what the build
was for), `program` whether it is a program (rather than a Problem evaluated
without one), and `records` its `EarthSciAST.PassRecord`s
(`EarthSciAST.pass_records`: the document passes, then the backend passes of
the build that made it), read now.
"""
function pass_builds(b::PassBuilds)
    built = lock(() -> copy(b.built), b.lock)
    return [
        (; label, program = !(x isa AbstractVector), records = build_records(x))
            for (label, x) in built
    ]
end

"""
    PassSummary

The optimization passes over the programs and Problems built for one plan
(D249): `switches` (the run's, as text), `builds` (each derived document's
program once, each lane program cut from one, and each Problem built for no
program: initial states, the model's data), `programs` (how many of those are
programs), `measuring` (the passes that may change the last bits and are
switched from their defaults: a run with any is a measuring run, whose results
may differ from the plan's in the last bits) and `passes`, one named tuple per
pass of EarthSciAST's registry, in its order, and per backend the builds
reported it for: `name`, `level`, `backend` (`:native` or `:xla`; `nothing`
for a document pass, or a pass no build reported), `on`, `default_on`,
`may_change`, `builds` (the builds that ran it) and `fired` (its `fired`
counts summed over them: how often it changed something, in the pass's own
unit).
"""
struct PassSummary
    switches::String
    builds::Int
    programs::Int
    measuring::Vector{String}
    passes::Vector{Any}
end

"""
    pass_summary(b::PassBuilds) -> PassSummary
    pass_summary(pp::PlanProblem) -> PassSummary

What EarthSciAST's optimization passes did in the programs and Problems built
for a plan, under the run's switches (D249).
"""
function pass_summary(b::PassBuilds)
    builds = pass_builds(b)
    totals = Dict{Tuple{String, Any}, Tuple{Int, Int}}()
    for bd in builds, r in bd.records
        n, f = get(totals, (r.name, r.backend), (0, 0))
        totals[(r.name, r.backend)] = (n + r.ran, f + r.fired)
    end
    rows = Any[]
    for info in EarthSciAST.optimization_passes()
        on = get(b.switches, info.name, info.default_on)
        backends = sort!(Any[k[2] for k in keys(totals) if k[1] == info.name]; by = string)
        for backend in (isempty(backends) ? Any[nothing] : backends)
            n, f = get(totals, (info.name, backend), (0, 0))
            push!(
                rows, (;
                    name = info.name, level = info.level, backend, on, default_on = info.default_on,
                    may_change = info.may_change, builds = n, fired = f,
                )
            )
        end
    end
    measuring = unique(String[r.name for r in rows if r.may_change === :last_bits && r.on != r.default_on])
    return PassSummary(pass_switch_text(b.switches), length(builds), count(bd -> bd.program, builds), measuring, rows)
end

"""The summary as a dictionary, the form a run's report carries (the Rust runtime's `PassSummary::to_json`)."""
function pass_summary_dict(s::PassSummary)
    return OrderedDict(
        "switches" => s.switches, "builds" => s.builds, "programs" => s.programs, "measuring" => s.measuring,
        "passes" => [
            OrderedDict(
                "name" => r.name, "level" => String(r.level),
                "backend" => r.backend === nothing ? nothing : String(r.backend),
                "on" => r.on, "default_on" => r.default_on, "may_change" => String(r.may_change),
                "builds" => r.builds, "fired" => r.fired
            ) for r in s.passes
        ],
    )
end

function Base.show(io::IO, ::MIME"text/plain", s::PassSummary)
    println(
        io, "optimization passes over $(s.builds) builds, $(s.programs) of them programs " *
            "(switches: $(isempty(s.switches) ? "none" : s.switches))"
    )
    fmt(a, b, c, d, e, f) = println(io, "  ", rpad(a, 22), " ", rpad(b, 9), " ", rpad(c, 8), " ", rpad(d, 4), " ", lpad(e, 10), " ", lpad(f, 12))
    fmt("pass", "level", "backend", "on", "builds", "changes")
    for r in s.passes
        fmt(r.name, String(r.level), r.backend === nothing ? "-" : String(r.backend), r.on ? "on" : "off", string(r.builds), string(r.fired))
    end
    isempty(s.measuring) || println(
        io, "  a measuring run: $(join(s.measuring, ", ")) switched from the default, " *
            "so results may differ from the plan's in the last bits"
    )
    return nothing
end

"""
    report_passes(io, pp::PlanProblem; summary = false)

Say on `io` which pass switches the plan was loaded with, and that the run is
a measuring run when a pass that may change the last bits is off its default
(D249); with `summary`, the summary of the passes over the plan's builds so
far ([`pass_summary`](@ref)).
"""
function report_passes(io::IO, pp; summary::Bool = false)
    s = pass_summary(pp)
    isempty(s.switches) || println(io, "passes ", s.switches)
    if summary
        show(io, MIME"text/plain"(), s)
    elseif !isempty(s.measuring)
        println(
            io, "a measuring run: $(join(s.measuring, ", ")) switched from EarthSciAST's default, " *
                "so results may differ from the plan's in the last bits"
        )
    end
    return nothing
end
