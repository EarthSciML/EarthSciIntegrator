---
title: "plan_into"
description: "Stable function · Other"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** function · **Topic:** [Other](/generated/api/topics/other)

| Julia | Rust |
|---|---|
| `plan_into` | `earthsci_integrator_planner::plan_into` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

```julia
plan_into(config_path::AbstractString, dir::AbstractString; tspan, validate, bandvalues, cache)
```

```julia
plan_into(config_path, dir; tspan=nothing, validate=nothing, bandvalues=false, cache=plan_cache_dir()) -> Symbol
```

Plan the run config at `config_path` and write its plan directory `dir`, as
[`plan`](/generated/api/ref/plan) then [`write_plan`](/generated/api/ref/write_plan) do, through the plan cache in the
directory `cache` (spec/plan.md §11, D195; `nothing` for none): when the
cache holds an entry for these inputs, its files are written instead of
planning; otherwise the plan is planned, written and stored. The files
written are the same either way. Returns `:off` (no cache), `:hit`, `:miss`
or `:uncacheable` (the inputs cannot be keyed; planned, not stored).

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/d3de6503b9af878c286021c8552b444771e3a734/julia/EarthSciIntegrator.jl/src/planner/cache.jl#L371)

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

<p class="api-absent">Rust documentation was not extracted in this build.</p>

`earthsci_integrator_planner::plan_into`

</div>

</div>
