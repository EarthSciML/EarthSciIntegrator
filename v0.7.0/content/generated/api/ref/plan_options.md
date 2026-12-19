---
title: "plan_options"
description: "Stable type · The planner"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** type · **Topic:** [The planner](/generated/api/topics/planner)

| Julia | Rust |
|---|---|
| not exported | `earthsci_integrator_planner::Options` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

<p class="api-absent">Julia does not export this type.</p>

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

```rust
pub struct Options {
    pub time: Option<Value>,
    pub validate: Validate,
}
```

What the caller may give besides the run config.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/5bfebe603e84980547850ab11915f2d6a58f2403/rust/earthsci-integrator-planner/src/plan.rs#L35) · [Rust docs](https://docs.rs/earthsci-integrator-planner/latest/earthsci_integrator_planner/plan/struct.Options.html)

</div>

</div>
