---
title: "plan_problem"
description: "Stable function · Other"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** function · **Topic:** [Other](/generated/api/topics/other)

| Julia | Rust |
|---|---|
| `plan_problem` | not exported |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

```julia
plan_problem(dir::AbstractString; kwargs...)
plan_problem(dir::AbstractString, plan::AbstractDict, kv::Union{Nothing, EarthSciIntegrator.KeptValues}; cache, model, cache_root, url_overrides, threads, eager_jacobians, fields, adjoint, array_parameters, passes, initial_fill)
```

```julia
plan_problem(dir; cache = nothing, threads = 1, eager_jacobians = false, fields = String[], adjoint = nothing, array_parameters = false, passes = nothing) -> PlanProblem
```

Build every operator the resolved schedule of the plan in `dir` names, from
its entry `operators.<name>` and its documents `derived/<name>.rhs.esm` and
`derived/<name>.jacobian.esm` (spec/operator-interface.md §8). A derived
document whose bytes do not hash to the plan's `derived` entry is refused:
the plan is stale. For eligible global explicit Runge–Kutta operators,
Jacobian source is checked at setup and native compilation is deferred until
first use. Set `eager_jacobians = true` to validate native Jacobian builds
during setup. `cache`, a dictionary, reuses eagerly built documents across
plans with the same effective worker budget. `threads` bounds the workers of
every whole-domain document workspace (the right-hand side, Jacobian,
time-derivative, switching and adjoint-product documents) when EarthSciAST
supports threaded workspaces. Otherwise the effective budget is one.

A plan with `forcing` reads data (§8.4): its model, at `model` (default: its
`inputs.model.path` relative to `dir`) and checked against the plan's hash,
gives the providers, through EarthSciAST's `providers_from_document` with
EarthSciIO's cache under `cache_root` (default `dir/data-cache`) and the
source-name-to-URL-template map `url_overrides`. These three are run-time
options, in neither the run config nor the plan. Array inputs are selected by
`fields` and by the `fields:` patterns in `adjoint.wrt`, using the plan's
`output.adjoint` when the caller supplies no adjoint. `array_parameters =
true` selects every array parameter a derived document reads that is not
data-fed: a run of the loaded plan may then set any of them (D218,
`serve_plan`). A collection of names selects those only (D265): every
other array parameter is baked into the documents, and a name no document
declares as a shaped parameter with a value and no `update` is refused.
The names form requires an EarthSciAST build that includes EarthSciAST#1103.

`passes` switches EarthSciAST's optimization passes for every Problem and
program built from the plan (spec/operator-interface.md §8.1, D249): a
dictionary or named tuple of `name => Bool`, a vector of pairs, or the text
`"cadence_tiers=off"`, by this binding's names
(`EarthSciAST.optimization_passes()`). Like the three above it is a run-time
option. A backend pass changes no result; a document pass that may change the
last bits, switched from its default, makes the run a measuring run
([`pass_summary`](/generated/api/ref/pass_summary-function) says so). Before anything is built, the load refuses
a name EarthSciAST does not know, a pass of a backend the plan's programs are
not built by, and a pass of the planner (`kept_observeds`), which the run
config switches ([`pass_switches`](/generated/api/ref/pass_switches)). [`pass_builds`](/generated/api/ref/pass_builds-function) gives each
build's pass records.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/45a83a448eca64b1681c54209e35a548c088509c/julia/EarthSciIntegrator.jl/src/plan_runtime.jl#L2683)

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

<p class="api-absent">Rust does not export this function.</p>

</div>

</div>
