---
title: "build_plan_run"
description: "Stable function · Other"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** function · **Topic:** [Other](/generated/api/topics/other)

| Julia | Rust |
|---|---|
| `build_plan_run` | not exported |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

```julia
build_plan_run(dir::AbstractString; saveat, tspan, cache, model, cache_root, url_overrides, threads, whole_state, eager_jacobians, adjoint, array_parameters, passes, initial_fill)
```

```julia
build_plan_run(dir; saveat = nothing, tspan = nothing, cache = nothing, eager_jacobians = false, adjoint = nothing, array_parameters = false, passes = nothing) -> (Run, PlanProblem)
```

A run of the plan in `dir` (spec/operator-interface.md §8, spec/toy-problems.md
§4): its operators built by [`plan_problem`](/generated/api/ref/plan_problem), its resolved schedule and
step, over the plan's `time`. A caller's `tspan` other than the plan's is
refused (the plan is stale, spec/plan.md §3). Run it with [`forward!`](/generated/api/ref/forward).
Set `eager_jacobians = true` to validate every native Jacobian build during setup.
The plan's `output.adjoint` supplies the adjoint. For a plan without sinks,
pass the run config's `adjoint` to run its adjoint.
`threads` bounds parallelism within a full-domain RHS via [`plan_problem`](/generated/api/ref/plan_problem)
and across the units of a leaf with `dt_scope` `cell` or `shard`
(spec/partitioning.md §4, D99). `array_parameters` and `passes` (the
optimization-pass switches, D249) are [`plan_problem`](/generated/api/ref/plan_problem)'s. `whole_state` is for tests only: scoped leaves
evaluate their operators over the whole state instead of their lane programs
(the oracle of spec/partitioning.md §9.3).

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/3170d7f7f0d12fb066dcc73907c6b006b0e327d8/julia/EarthSciIntegrator.jl/src/plan_runtime.jl#L4412)

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

<p class="api-absent">Rust does not export this function.</p>

</div>

</div>
