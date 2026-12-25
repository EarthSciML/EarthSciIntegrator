# Forward sensitivities (spec/adjoint.md §2.3, spec/operator-interface.md §9):
# the tangents of a run's states and functional along a few directions, by
# replaying the frozen tape with dual numbers.

struct SensitivityTag end

"""
    Sensitivities

What [`sensitivities`](@ref) returns: `names`, one per tangent; `times`, the
run's start and output times; `states`, at each of those times the tangents
of the model state, a column per name; `functional`, the functional's
derivative along each tangent, or `nothing` for a run without a functional.
"""
struct Sensitivities
    names::Vector{String}
    times::Vector{Float64}
    states::Vector{Matrix{Float64}}
    functional::Union{Nothing, Vector{Float64}}
end

"""One tangent's direction in every input of a run."""
struct InputDirection
    name::String
    u0::Vector{Float64}
    p::Vector{Float64}
    forcing::Dict{String, Dict{Float64, Vector{Float64}}}
end
InputDirection(run::Run, name) =
    InputDirection(name, zeros(length(run.u0)), zeros(length(run.p)), Dict{String, Dict{Float64, Vector{Float64}}}())

"""
    sensitivities(run; wrt = String[], directions = [], chunk = 8, dt_tangents = false) -> Sensitivities

The derivatives of the run's states and functional with respect to a few
inputs, with every step size, mask and branch held as the run recorded it
(spec/adjoint.md §2.2): the exact linearization of the map
[`gradient`](@ref) differentiates. `run` needs [`forward!`](@ref) with its
history kept.

- `wrt`: `params:` entries as in `adjoint.wrt` (spec/run-config.md §7.2). Each
  scalar parameter matched is one tangent, named after it.
- `directions`: one tangent each, `name => direction`. A direction is a named
  tuple or `Dict` with any of `u0` (a vector over the model state), `params`
  (parameter name => number), `fields` (field name => array) and `forcing`
  (data-fed parameter => record time => array over its shape without the
  record axis; the times are those of `gradient`'s forcing records, `NaN` for
  a constant source's). What it leaves out does not move.
- `chunk`: how many tangents one replay carries. The cost of a replay grows
  with it, the number of replays falls.

A run that starts from its plan's `ic` equations moves its initial state with
what they read (spec/adjoint.md §6.2). A parameter bound by `bind_dt` cannot
be asked for. `dt_tangents = true`, where step sizes depend on the inputs too,
is not implemented.
"""
function sensitivities(run::Run; wrt = String[], directions = [], chunk::Integer = 8, dt_tangents::Bool = false)
    dt_tangents && throw(UnsupportedError("sensitivities with dt_tangents = true (step sizes that depend on the inputs, spec/adjoint.md §2.3) are not implemented"))
    chunk >= 1 || throw(ArgumentError("chunk must be at least 1, got $chunk"))
    run.retcode == "Success" || error("sensitivities need a successful forward run (retcode $(run.retcode))")
    dirs = InputDirection[]
    for i in sensitivity_parameters(run, wrt)
        d = InputDirection(run, run.prob.pnames[i])
        d.p[i] = 1.0
        push!(dirs, d)
    end
    for (name, d) in pairs_of(directions)
        push!(dirs, input_direction(run, String(name), d))
    end
    isempty(dirs) && throw(ConfigError("sensitivities: neither wrt nor directions names an input"))
    names = [d.name for d in dirs]
    allunique(names) || throw(ConfigError("sensitivities: two tangents have the same name, $(first(n for n in names if count(==(n), names) > 1))"))
    # Every replay carries the same number of tangents, zero ones filling the
    # last, so the dual evaluations compile once.
    width = min(Int(chunk), length(dirs))
    times = Float64[]
    states = Matrix{Float64}[]
    dJ = run.functional === nothing ? nothing : zeros(length(dirs))
    for from in 1:width:length(dirs)
        part = view(dirs, from:min(from + width - 1, length(dirs)))
        u0, outputs, J = tangent_replay(run, part, Val(width))
        if isempty(times)
            append!(times, [run.tspan[1]; first.(outputs)])
            append!(states, [zeros(length(run.u0), length(dirs)) for _ in times])
        end
        for (S, u) in zip(states, [[u0]; last.(outputs)]), q in eachindex(part), i in eachindex(u)
            S[i, from + q - 1] = tangent_of(u[i], q)
        end
        dJ === nothing || for q in eachindex(part)
            dJ[from + q - 1] = tangent_of(J, q)
        end
    end
    return Sensitivities(names, times, states, dJ)
end

tangent_of(x::ForwardDiff.Dual, q) = Float64(ForwardDiff.partials(x)[q])
tangent_of(::Real, q) = 0.0

# Directions may be a `Dict`, or a vector of pairs when their order matters.
pairs_of(d) = d isa AbstractDict || d isa NamedTuple ? pairs(d) : d

"""
Replay `run` along `dirs`, at most `W` of them: the initial state, the
outputs and the functional (`nothing` without one), in dual numbers.
"""
function tangent_replay(run::Run, dirs, ::Val{W}) where {W}
    dual(x, along) = [
        ForwardDiff.Dual{SensitivityTag}(x[i], ntuple(q -> q <= length(dirs) ? along(dirs[q])[i] : 0.0, Val(W))) for i in eachindex(x)
    ]
    u0, p = dual(run.u0, d -> d.u0), dual(run.p, d -> d.p)
    go() = (start = initial_tangent(run, u0, p); (start, replay(run, u0, p)...))
    F = problem_forcing(run.prob)
    start, u, outputs, q = all(d -> isempty(d.forcing), dirs) ? go() :
        with_forcing_tangent(go, F, [d.forcing for d in dirs])
    J = run.functional === nothing ? nothing : functional_value(run, u, outputs, q)
    return start, outputs, J
end

"""The indices of the scalar parameters the `params:` entries of `wrt` match, in the problem's order."""
function sensitivity_parameters(run::Run, wrt)
    sel = Int[]
    for w in wrt
        w isa AbstractString || throw(ConfigError("sensitivities: wrt takes strings, got $(repr(w))"))
        kind, hits = match_wrt(run.prob, run.bound_params, w)
        kind === :params || throw(
            ConfigError(
                "sensitivities: wrt '$w' is " *
                    (kind === :u0 ? "the initial state, $(length(run.u0)) values" : kind === :fields ? "$(length(hits)) field elements" : "forcing data ($(join(hits, ", ")))") *
                    "; give the directions to take in it with `directions`"
            )
        )
        append!(sel, hits)
    end
    return sort!(unique!(sel))
end

function input_direction(run::Run, name::String, d)
    out = InputDirection(run, name)
    bad(msg) = throw(ConfigError("sensitivities: direction '$name': $msg"))
    pnames = run.prob.pnames
    for (key, value) in pairs_of(d)
        key = String(key)
        if key == "u0"
            length(value) == length(out.u0) || bad("u0 has $(length(value)) values, not the state's $(length(out.u0))")
            out.u0 .= vec(value)
        elseif key == "params"
            for (n, v) in pairs_of(value)
                i = findfirst(==(String(n)), pnames)
                (i === nothing || occursin('[', pnames[i])) && bad("no scalar parameter $n")
                i in run.bound_params && bad("$n is bound by bind_dt, a constant of the frozen tape (spec/adjoint.md §5.8)")
                out.p[i] = v
            end
        elseif key == "fields"
            for (n, v) in pairs_of(value)
                at = findall(m -> startswith(m, "$n["), pnames)
                isempty(at) && bad("no gridded field $n in the run (a planned problem holds a field when built with it)")
                length(v) == length(at) || bad("field $n has $(length(v)) values, not $(length(at))")
                out.p[at] .= vec(v)
            end
        elseif key == "forcing"
            for (n, records) in pairs_of(value)
                out.forcing[String(n)] = record_directions(run, String(n), records, bad)
            end
        else
            bad("unknown entry '$key' (u0, params, fields or forcing)")
        end
    end
    return out
end

"""A direction in the records of data-fed parameter `n`, checked against the records the run reads."""
function record_directions(run::Run, n::String, records, bad)
    F = problem_forcing(run.prob)
    (F === nothing || !(n in F.names)) && bad("no data-fed parameter $n that the run reads")
    read = Set(a for k in eachindex(F.epochs) for a in epoch_record_times(F, n, k))
    len = record_length(F, n)
    out = Dict{Float64, Vector{Float64}}()
    for (t, v) in pairs_of(records)
        a = isnan(t) ? CONST_RECORD : Float64(t)
        a in read || bad("the run reads no record of $n at $t s; it reads $(join(sort!(collect(read)), ", "))")
        length(v) == len || bad("the record of $n at $t s has $(length(v)) values, not $len")
        out[a] = vec(collect(Float64, v))
    end
    return out
end
