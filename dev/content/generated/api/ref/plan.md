---
title: "plan"
description: "Stable function · The planner"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** function · **Topic:** [The planner](/generated/api/topics/planner)

| Julia | Rust |
|---|---|
| `plan` | `earthsci_integrator_planner::plan` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

```julia
plan(config_path::AbstractString; tspan, validate, backend)
```

```julia
plan(config_path; tspan=nothing, validate=nothing, backend=DiffBackend()) -> draft
```

Plan the run config at `config_path` (spec/plan.md): read and flatten its
model, run passes 1–4, check and resolve the schedule and the settings, and
resolve strategies, then derive the documents and validate them.
`tspan` is the caller's run interval (§7.2), a pair of numbers or of RFC
3339 UTC timestamps. `validate = "full"` adds the numerical checks of the
bands against ForwardDiff, `band_model` and `time_band_model`, to the
structural ones (§8.1, D188); their outcome goes to `plan.report.json`.
`validate = "structural"` is the default ([`DiffBackend`](/generated/api/ref/diff_backend)'s own
`validate` when not given). A refusal is a [`PlannerRefusal`](/generated/api/ref/planner_refusal); a part of the
plan that needs EarthSciASTDiff, with a backend that cannot give it (a test
backend), is a [`PlannerStageError`](/generated/api/ref/planner_stage_error). Write the result with
[`write_plan`](/generated/api/ref/write_plan).

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/04ecbc931d0c28cccc3d10c16f0427905508ff42/julia/EarthSciIntegrator.jl/src/planner/planner.jl#L76)

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

```rust
pub fn plan(path: &Path, options: &Options, bands: &dyn BandSource) -> Result<Planned>
```

Plans the run config at `path`. `bands` gives each term's band list
(§5.2.2); `astdiff::AstDiffBands` is EarthSciASTDiff's.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/04ecbc931d0c28cccc3d10c16f0427905508ff42/rust/earthsci-integrator-planner/src/plan.rs#L458) · [Rust docs](https://docs.rs/earthsci-integrator-planner/latest/earthsci_integrator_planner/plan/fn.plan.html)

</div>

</div>
