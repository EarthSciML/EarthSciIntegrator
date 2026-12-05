---
title: "load_plan_files"
description: "Stable function · Other"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** function · **Topic:** [Other](/generated/api/topics/other)

| Julia | Rust |
|---|---|
| not exported | `planned::load_plan_files` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

<p class="api-absent">Julia does not export this function.</p>

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

```rust
pub fn load_plan_files<T: Scalar>(files: &BTreeMap<String, Vec<u8>>) -> Result<LoadedPlan<T>, Error>
```

`load_plan` of a plan held in memory: its files by their paths
relative to the plan directory, as
`Planned::files` gives
them. Needs no filesystem, so it serves wasm32. A plan with `forcing` is
refused: its data is read from files.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/76aacc83418aa4275d9ca4f45d60cc6331feb382/rust/earthsci-integrator/src/planned.rs#L1579) · [Rust docs](https://docs.rs/earthsci-integrator/latest/earthsci_integrator/planned/fn.load_plan_files.html)

</div>

</div>
