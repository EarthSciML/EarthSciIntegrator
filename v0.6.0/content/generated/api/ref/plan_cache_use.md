---
title: "plan_cache_use"
description: "Stable type · Other"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** type · **Topic:** [Other](/generated/api/topics/other)

| Julia | Rust |
|---|---|
| not exported | `earthsci_integrator_planner::CacheUse` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

<p class="api-absent">Julia does not export this type.</p>

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

```rust
pub enum CacheUse {
    Off,
    Hit { key: String },
    Miss { key: String, store_error: Option<String> },
    Uncacheable { reason: String },
}
```

What `crate::plan_into` did with the cache.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/e285fb134532a9542b581019718c730d17f48ddb/rust/earthsci-integrator-planner/src/cache.rs#L35) · [Rust docs](https://docs.rs/earthsci-integrator-planner/latest/earthsci_integrator_planner/enum.CacheUse.html)

</div>

</div>
