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
pub fn load_plan_files_with_array_inputs<T: Scalar, S: AsRef<str>>(files: &BTreeMap<String, Vec<u8>>, names: impl IntoIterator<Item = S>) -> Result<LoadedPlan<T>, Error>
```

`load_plan_files` with the documents reading the array parameters
`names` from run-time slots, as `load_plan_with_array_inputs` (D218,
D265).

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/45a83a448eca64b1681c54209e35a548c088509c/rust/earthsci-integrator/src/planned.rs#L5607) · [Rust docs](https://docs.rs/earthsci-integrator/latest/earthsci_integrator/planned/fn.load_plan_files_with_array_inputs.html)

</div>

</div>
