---
title: "load_plan_files_with"
description: "Stable function · Other"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** function · **Topic:** [Other](/generated/api/topics/other)

| Julia | Rust |
|---|---|
| not exported | `planned::load_plan_files_with` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

<p class="api-absent">Julia does not export this function.</p>

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

```rust
pub fn load_plan_files_with<T: Scalar>(files: &BTreeMap<String, Vec<u8>>, data: &DataOptions) -> Result<LoadedPlan<T>, Error>
```

`load_plan_files` with the run-time options of `data`: its compiler
and pass switches (D237, D249). A plan held in memory reads no data, so
`data`'s model and data locations are not used.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/45a83a448eca64b1681c54209e35a548c088509c/rust/earthsci-integrator/src/planned.rs#L5597) · [Rust docs](https://docs.rs/earthsci-integrator/latest/earthsci_integrator/planned/fn.load_plan_files_with.html)

</div>

</div>
