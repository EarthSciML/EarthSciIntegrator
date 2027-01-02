---
title: "pass_tally"
description: "Stable type · Other"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** type · **Topic:** [Other](/generated/api/topics/other)

| Julia | Rust |
|---|---|
| not exported | `passes::PassTally` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

<p class="api-absent">Julia does not export this type.</p>

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

```rust
pub struct PassTally {
    /* private fields */
}

impl PassTally { pub fn whole_in_groups(&self) -> Vec<WholeInGroup> }

impl PassTally { pub fn builds(&self) -> Vec<BuildPasses> }

impl PassTally { pub fn summary(&self) -> PassSummary }
```

What the passes did over the Problems and programs a loaded plan built:
a handle that later builds (an initial state with other defaults, D218;
a shifted product on first use) keep adding to. `Self::builds` lists
them and `Self::summary` adds them up.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/461d4ab433d4642daa6a857791703143748e40b3/rust/earthsci-integrator/src/passes.rs#L264) · [Rust docs](https://docs.rs/earthsci-integrator/latest/earthsci_integrator/passes/struct.PassTally.html)

</div>

</div>
