---
title: "load_plan_with"
description: "Stable function · Other"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** function · **Topic:** [Other](/generated/api/topics/other)

| Julia | Rust |
|---|---|
| not exported | `planned::load_plan_with` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

<p class="api-absent">Julia does not export this function.</p>

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

```rust
pub fn load_plan_with<T: Scalar>(dir: &Path, data: &DataOptions) -> Result<LoadedPlan<T>, Error>
```

`load_plan`, fetching the data of a plan with `forcing` as `data`
says (operator-interface.md §8.4). The documents have every array
parameter baked in at its value but those the integrator binds itself
(increment parameters, gradient fields, held arrays), and setting one is
refused (D309): see `load_plan_with_array_inputs`.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/3170d7f7f0d12fb066dcc73907c6b006b0e327d8/rust/earthsci-integrator/src/planned.rs#L5766) · [Rust docs](https://docs.rs/earthsci-integrator/latest/earthsci_integrator/planned/fn.load_plan_with.html)

</div>

</div>
