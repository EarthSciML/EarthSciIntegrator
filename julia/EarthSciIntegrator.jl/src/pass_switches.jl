# EarthSciAST's optimization-pass switches for every document of a plan
# (spec/operator-interface.md §8.1, D249).
#
# EarthSciAST names the passes a build applies and lets a caller switch each
# one per build (the `passes` keyword of `esm_problem`; EarthSciAST's
# esm-libraries-spec §2.5.14). A run takes the switches as a run-time option
# (the keyword `passes` of `plan_problem`, `build_plan_run` and `serve_plan`,
# `tools/run_plan.jl --passes`), never a key of the plan or the run config,
# and every EarthSciAST Problem the runtime builds from the plan is built by
# `build_problem`, which sets them and tallies the passes each Problem's
# compiler report says ran. No other runtime code calls `esm_problem` (the
# test `pass_switches.jl` checks), so a new place that builds a document
# cannot leave the switches out.

"""
    PassBuilds(passes = nothing)

How the runtime builds every EarthSciAST Problem of one plan: the run's
optimization-pass switches (`passes`: a dictionary or named tuple of
`name => Bool`, a vector of pairs, or the text `"cadence_tiers=off,interning=off"`;
`nothing`, every pass at its default) and the tally of what the builds' passes
did, which [`pass_summary`](@ref) reads. The names are this binding's
(`EarthSciAST.optimization_passes()`); EarthSciAST refuses one it does not
know when the first document is built, and the load fails with its reason.
"""
mutable struct PassBuilds
    const switches::Dict{String, Bool}
    const lock::ReentrantLock
    # The Problems built, and per pass and backend the documents it ran for
    # and its fired counts, in the order first reported.
    documents::Int
    const rows::Vector{Any}
end

PassBuilds(passes = nothing) = PassBuilds(pass_switches(passes), ReentrantLock(), 0, Any[])

"""
    pass_switches(passes) -> Dict{String, Bool}

The switches `passes` as a dictionary, in any form EarthSciAST's `passes`
keyword takes. Only the form is checked here; the names are EarthSciAST's to
refuse.
"""
pass_switches(::Nothing) = Dict{String, Bool}()
pass_switches(d::AbstractDict) = Dict{String, Bool}(String(string(k)) => _switch_value(k, v) for (k, v) in d)
pass_switches(nt::NamedTuple) = pass_switches(Dict(pairs(nt)))
pass_switches(v::AbstractVector) = pass_switches(Dict(v))
function pass_switches(text::AbstractString)
    out = Dict{String, Bool}()
    for part in split(text, ',')
        part = strip(part)
        isempty(part) && continue
        kv = split(part, '='; limit = 2)
        v = length(kv) == 2 ? strip(kv[2]) : ""
        on = v in ("on", "true", "1") ? true : v in ("off", "false", "0") ? false :
            throw(ConfigError("passes: `$part` is not a pass switch; write `name=on` or `name=off`"))
        out[String(strip(kv[1]))] = on
    end
    return out
end
_switch_value(k, v::Bool) = v
_switch_value(k, v) = throw(ConfigError("passes: the switch of pass `$k` is $(repr(v)), not a Bool"))

"""
    pass_switch_text(switches) -> String

The switches as text, `name=on|off` in name order: the form a report and a
cache key carry.
"""
pass_switch_text(s::AbstractDict) = join(("$k=$(v ? "on" : "off")" for (k, v) in sort!(collect(s); by = first)), ",")

"""
    build_problem(b::PassBuilds, input, tspan; fill = nothing, kwargs...) -> EsmProblem

EarthSciAST's Problem of `input` (`esm_problem(input, tspan; kwargs...)`, or
with `fill` the planner's `esm_problem_unset_initial(input, tspan, fill;
kwargs...)`, D229) with the run's pass switches, its pass records added to
the tally of `b`. The one place the runtime builds a Problem (D249).
"""
function build_problem(b::PassBuilds, input, tspan; fill = nothing, kwargs...)
    prob = fill === nothing ?
        EarthSciAST.esm_problem(input, tspan; passes = b.switches, kwargs...) :
        esm_problem_unset_initial(input, tspan, fill; passes = b.switches, kwargs...)
    _tally!(b, EarthSciAST.compiler_report(prob).passes)
    return prob
end

function _tally!(b::PassBuilds, records)
    lock(b.lock) do
        b.documents += 1
        for r in records
            k = findfirst(x -> x.name == r.name && x.backend === r.backend, b.rows)
            if k === nothing
                push!(b.rows, (; r.name, r.level, r.backend, documents = Ref(0), fired = Ref(0)))
                k = length(b.rows)
            end
            row = b.rows[k]
            r.ran && (row.documents[] += 1)
            row.fired[] += r.fired
        end
    end
    return nothing
end

"""
    PassSummary

The optimization passes over the Problems built for one plan (D249):
`switches` (the run's, as text), `documents` (the Problems built: each derived
document once, and each initial state built since), `measuring` (the passes
that may change the last bits and are switched from their defaults: a run with
any is a measuring run, whose results may differ from the plan's in the last
bits) and `passes`, one named tuple per pass of EarthSciAST's registry, in its
order, and per backend the builds reported it for: `name`, `level`, `backend`
(`:native` or `:xla`; `nothing` for a document pass, or a pass no build
reported), `on`, `default_on`, `may_change`, `documents` (the documents whose
build ran it) and `fired` (its `fired` counts summed over them: how often it
changed something, in the pass's own unit).
"""
struct PassSummary
    switches::String
    documents::Int
    measuring::Vector{String}
    passes::Vector{Any}
end

"""
    pass_summary(b::PassBuilds) -> PassSummary
    pass_summary(pp::PlanProblem) -> PassSummary

What EarthSciAST's optimization passes did in the Problems built for a plan,
under the run's switches (D249).
"""
function pass_summary(b::PassBuilds)
    return lock(b.lock) do
        rows = Any[]
        for info in EarthSciAST.optimization_passes()
            on = get(b.switches, info.name, info.default_on)
            mine = [r for r in b.rows if r.name == info.name]
            for r in (isempty(mine) ? [nothing] : mine)
                push!(
                    rows, (;
                        name = info.name, level = info.level, backend = r === nothing ? nothing : r.backend,
                        on, default_on = info.default_on, may_change = info.may_change,
                        documents = r === nothing ? 0 : r.documents[], fired = r === nothing ? 0 : r.fired[],
                    )
                )
            end
        end
        measuring = unique(String[r.name for r in rows if r.may_change === :last_bits && r.on != r.default_on])
        PassSummary(pass_switch_text(b.switches), b.documents, measuring, rows)
    end
end

"""The summary as a dictionary, the form a run's report carries (the Rust runtime's `PassSummary::to_json`)."""
function pass_summary_dict(s::PassSummary)
    return OrderedDict(
        "switches" => s.switches, "documents" => s.documents, "measuring" => s.measuring,
        "passes" => [
            OrderedDict(
                "name" => r.name, "level" => String(r.level),
                "backend" => r.backend === nothing ? nothing : String(r.backend),
                "on" => r.on, "default_on" => r.default_on, "may_change" => String(r.may_change),
                "documents" => r.documents, "fired" => r.fired
            ) for r in s.passes
        ],
    )
end

function Base.show(io::IO, ::MIME"text/plain", s::PassSummary)
    println(io, "optimization passes over $(s.documents) documents (switches: $(isempty(s.switches) ? "none" : s.switches))")
    fmt(a, b, c, d, e, f) = println(io, "  ", rpad(a, 22), " ", rpad(b, 9), " ", rpad(c, 8), " ", rpad(d, 4), " ", lpad(e, 10), " ", lpad(f, 12))
    fmt("pass", "level", "backend", "on", "documents", "changes")
    for r in s.passes
        fmt(r.name, String(r.level), r.backend === nothing ? "-" : String(r.backend), r.on ? "on" : "off", string(r.documents), string(r.fired))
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
(D249); with `summary`, the summary of the passes over the plan's documents
([`pass_summary`](@ref)).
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
