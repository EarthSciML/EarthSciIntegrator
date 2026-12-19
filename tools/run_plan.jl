# Runs a plan directory with the Julia runtime, as the Rust runtime's
# `run_plan` example does (rust/earthsci-integrator/examples/run_plan.rs):
#
#     julia --project=julia/EarthSciIntegrator.jl -t <n> tools/run_plan.jl [options] <plan dir> <variable>...
#
# Without `--serve` the plan is run once; each named variable's values at the
# end are printed, and `--json <file>` writes every state at every output
# time, `{"t": [...], "states": {name: [[...], ...]}}`.
#
# `--serve` loads the plan once and runs it once per line of standard input
# (D218, EarthSciIntegrator.serve_plan): each line a JSON object
# `{"values": {name: value, ...}, "json": <file>}`, each name a state (its
# initial value), a scalar parameter or an array parameter, a value a number
# or arrays nested with the first index outermost, as a document's `default`.
# One JSON line `{"ok": true, "seconds": s}` or `{"ok": false, "error":
# "..."}` answers each request on standard output; the load and run times go
# to standard error. The protocol is `run_plan --serve`'s.
# Plans with Zarr output sinks must run without `--serve`.
#
# With the environment variable `ESI_PROFILE` set, the run profile
# (spec/profile.md) is on and its table is printed to standard error at the
# end; with `ESI_PROFILE_JSON=<file>` its report is also written there.
#
# `--threads <n>` bounds the threads a run uses (start Julia with at least
# that many, `-t <n>`); `--model <path>`, `--cache-dir <dir>` and
# `--url <source>=<template>` (repeatable) locate a plan's data (its
# `forcing`, spec/operator-interface.md §8.4). With `--serve`,
# `--array-parameters <name>,...` names the array parameters the requests set
# (D265): every other one is baked into the documents, and a request that sets
# one is refused.
#
# `--passes <name>=on|off,...` switches EarthSciAST's optimization passes for
# every document of the plan (the keyword `passes` of `plan_problem`, D249), by
# this binding's names (`EarthSciAST.optimization_passes()`): a backend pass
# (`cadence_tiers`, say) changes no result; a document pass that may change the
# last bits, switched from its default, makes the run a measuring run, which
# standard error says. Refused before the load builds anything: a name
# EarthSciAST does not know, and a pass of the planner (`kept_observeds`), which
# the run config switches before the plan is made.
# `--pass-summary` prints, after the load, per pass whether it is on, the
# number of builds (programs, and Problems built for no program) it ran in and
# its total count of changes (`pass_summary`), to standard error.

using EarthSciIntegrator
using JSON

function main(args)
    usage = "usage: run_plan.jl [--model <path>] [--cache-dir <dir>] [--url <source>=<template>]... [--json <file>] [--threads <n>] [--passes <name>=on|off,...] [--pass-summary] [--serve [--array-parameters <name>,...]] <plan dir> <variable>..."
    json, model, cache_root, threads, serve, names = nothing, nothing, nothing, 1, false, nothing
    passes, summary = nothing, false
    urls = Dict{String, String}()
    rest = String[]
    it = Iterators.Stateful(args)
    next() = isempty(it) ? error(usage) : popfirst!(it)
    for a in it
        if a == "--json"
            json = next()
        elseif a == "--model"
            model = next()
        elseif a == "--cache-dir"
            cache_root = next()
        elseif a == "--url"
            k, v = split(next(), '='; limit = 2)
            urls[k] = v
        elseif a == "--threads"
            threads = parse(Int, next())
        elseif a == "--serve"
            serve = true
        elseif a == "--array-parameters"
            names = String[strip(x) for x in split(next(), ',') if !isempty(strip(x))]
        elseif a == "--passes"
            passes = next()
        elseif a == "--pass-summary"
            summary = true
        else
            push!(rest, a)
        end
    end
    isempty(rest) && error(usage)
    dir, vars = rest[1], rest[2:end]
    threads > Threads.nthreads() &&
        @warn "--threads $threads with Julia started on $(Threads.nthreads()) threads: start it with -t $threads"
    names === nothing || serve || error("--array-parameters needs --serve")
    if serve
        serve_plan(dir; threads, model, cache_root, url_overrides = urls, array_parameters = names, passes, pass_summary = summary)
        return
    end
    t0 = time()
    run, pp = build_plan_run(dir; threads, model, cache_root, url_overrides = urls, passes)
    tl = time() - t0
    EarthSciIntegrator.report_passes(stderr, pp; summary)
    EarthSciIntegrator.require_run_success(forward!(run))
    u = run.outputs[end][2]
    dofs = Dict(run.prob.variables)
    for v in vars
        println(v, " = ", u[dofs[v]])
    end
    json === nothing || EarthSciIntegrator.write_states_json(json, run)
    println("load $(round(tl; digits = 2)) s, total $(round(time() - t0; digits = 2)) s")
    return
end

if haskey(ENV, "ESI_PROFILE")
    profile_enable!()
    atexit() do
        profile_table(stderr)
        haskey(ENV, "ESI_PROFILE_JSON") && profile_write_json(ENV["ESI_PROFILE_JSON"])
    end
end
main(ARGS)
