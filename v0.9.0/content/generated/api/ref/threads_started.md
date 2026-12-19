---
title: "threads_started"
description: "Stable function · Other"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** function · **Topic:** [Other](/generated/api/topics/other)

| Julia | Rust |
|---|---|
| not exported | `threads_started` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

<p class="api-absent">Julia does not export this function.</p>

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

```rust
pub fn threads_started() -> usize
```

The number of threads this crate's runtime has started in this process,
including `dt_scope` executors, grouped subcycles, pooled lanes and
solves (spec/partitioning.md §4).

With one executor and grouped-subcycle pooling off, groups and lock-step
batches run on the calling thread (D248). Native `dt_scope: cell` lane
pools and opt-in grouped-subcycle pools can start one thread per lane
even with one executor.
On `wasm32`, the runtime uses one executor and disables both pools.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/a0db8987a8bbee5d626b2e0b0428a022ecdc452a/rust/earthsci-integrator/src/lib.rs#L56) · [Rust docs](https://docs.rs/earthsci-integrator/latest/earthsci_integrator/fn.threads_started.html)

</div>

</div>
