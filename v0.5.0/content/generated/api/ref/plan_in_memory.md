---
title: "plan_in_memory"
description: "Stable function · Other"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** function · **Topic:** [Other](/generated/api/topics/other)

| Julia | Rust |
|---|---|
| not exported | `earthsci_integrator_planner::plan_in_memory` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

<p class="api-absent">Julia does not export this function.</p>

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

```rust
pub fn plan_in_memory(run_config_name: &str, run_config: &[u8], model: &[u8], options: &Options, bands: &dyn BandSource) -> Result<Planned>
```

`plan` of a run config and its model held in memory: needs no
filesystem, so it serves wasm32. The run config is read as if it were
the file `run_config_name` (say `decay.run.json`) in the directory `/`,
so its `model` is placed beside it, the plan's `inputs` name it, and a
model's `solver.external` naming it matches. A model that refers to
other files cannot be planned this way. Write the result with
`Planned::files`.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/88a3129a2a19f0ca266cda3fc30ce042d1d3f535/rust/earthsci-integrator-planner/src/plan.rs#L446) · [Rust docs](https://docs.rs/earthsci-integrator-planner/latest/earthsci_integrator_planner/plan/fn.plan_in_memory.html)

</div>

</div>
