---
title: "load_plan_files_with_array_inputs_and_options"
description: "Stable function · Other"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** function · **Topic:** [Other](/generated/api/topics/other)

| Julia | Rust |
|---|---|
| not exported | `planned::load_plan_files_with_array_inputs_and_options` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

<p class="api-absent">Julia does not export this function.</p>

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

```rust
pub fn load_plan_files_with_array_inputs_and_options<T: Scalar, S: AsRef<str>>(files: &BTreeMap<String, Vec<u8>>, data: &DataOptions, names: impl IntoIterator<Item = S>) -> Result<LoadedPlan<T>, Error>
```

`load_plan_files_with_array_inputs` with the compiler and pass
switches of `data`, as in `load_plan_files_with`.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/45a83a448eca64b1681c54209e35a548c088509c/rust/earthsci-integrator/src/planned.rs#L5616) · [Rust docs](https://docs.rs/earthsci-integrator/latest/earthsci_integrator/planned/fn.load_plan_files_with_array_inputs_and_options.html)

</div>

</div>
