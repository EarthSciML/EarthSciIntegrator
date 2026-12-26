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

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/e285fb134532a9542b581019718c730d17f48ddb/julia/EarthSciIntegrator.jl/src/planner/cache.jl#L371)

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

```rust
pub fn plan_into(path: &Path, out: &Path, options: &Options, cache_dir: Option<&Path>) -> Result<CacheUse>
```

Plans the run config at `path` and writes its plan directory `out`, as
`plan` with `astdiff::AstDiffBands` then `Planned::write` do.
Uses the cache in `cache_dir`, or `ESI_PLAN_CACHE` when none is given.
An empty path disables the cache (spec/plan.md §11, D195).

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/e285fb134532a9542b581019718c730d17f48ddb/rust/earthsci-integrator-planner/src/plan.rs#L471) · [Rust docs](https://docs.rs/earthsci-integrator-planner/latest/earthsci_integrator_planner/plan/fn.plan_into.html)

</div>

</div>
