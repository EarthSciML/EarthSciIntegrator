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
plan_problem(dir::AbstractString, plan::AbstractDict, kv::Union{Nothing, EarthSciIntegrator.KeptValues}; cache, model, cache_root, url_overrides, threads, eager_jacobians, fields, adjoint, array_parameters)
```

```julia
plan_problem(dir; cache = nothing, threads = 1, eager_jacobians = false, fields = String[], adjoint = nothing, array_parameters = false) -> PlanProblem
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
full-domain RHS workspaces when EarthSciAST supports threaded workspaces.
Otherwise the effective budget is one.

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
`serve_plan`).

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/a0db8987a8bbee5d626b2e0b0428a022ecdc452a/julia/EarthSciIntegrator.jl/src/plan_runtime.jl#L1906)

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

<p class="api-absent">Rust does not export this function.</p>

</div>

</div>
