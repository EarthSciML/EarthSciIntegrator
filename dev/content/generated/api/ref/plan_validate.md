---
title: "plan_validate"
description: "Stable type · Other"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** type · **Topic:** [Other](/generated/api/topics/other)

| Julia | Rust |
|---|---|
| not exported | `earthsci_integrator_planner::Validate` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

<p class="api-absent">Julia does not export this type.</p>

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

```rust
pub enum Validate {
    Structural,
    Full,
}

impl Validate { pub fn parse(s: &str) -> Option<Validate> }
```

Which of pass 8's checks the planner runs (spec/plan.md §8.1, D188).

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/04ecbc931d0c28cccc3d10c16f0427905508ff42/rust/earthsci-integrator-planner/src/plan.rs#L45) · [Rust docs](https://docs.rs/earthsci-integrator-planner/latest/earthsci_integrator_planner/plan/enum.Validate.html)

</div>

</div>
