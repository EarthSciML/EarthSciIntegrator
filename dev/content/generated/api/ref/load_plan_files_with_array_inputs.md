---
title: "load_plan_files_with_array_inputs"
description: "Stable function · Other"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** function · **Topic:** [Other](/generated/api/topics/other)

| Julia | Rust |
|---|---|
| not exported | `planned::load_plan_files_with_array_inputs` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

<p class="api-absent">Julia does not export this function.</p>

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

```rust
pub fn load_plan_files_with_array_inputs<T: Scalar>(files: &BTreeMap<String, Vec<u8>>) -> Result<LoadedPlan<T>, Error>
```

`load_plan_files` with every document reading its array parameters
from run-time slots, as `load_plan_with_array_inputs` (D218).

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/05ea963ceac3714a12f5f0d2f9534deed330e809/rust/earthsci-integrator/src/planned.rs#L3573) · [Rust docs](https://docs.rs/earthsci-integrator/latest/earthsci_integrator/planned/fn.load_plan_files_with_array_inputs.html)

</div>

</div>
