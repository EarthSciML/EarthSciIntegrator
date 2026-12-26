---
title: "profile_set_clock"
description: "Stable function · Other"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** function · **Topic:** [Other](/generated/api/topics/other)

| Julia | Rust |
|---|---|
| not exported | `profile::set_clock` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

<p class="api-absent">Julia does not export this function.</p>

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

```rust
pub fn set_clock(clock: fn() -> f64)
```

Gives the profile a clock, in seconds from any fixed origin: the host's
on `wasm32`, which has none of its own. Elsewhere the profile uses the
monotonic clock and this replaces it. Only the first call counts.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/a0db8987a8bbee5d626b2e0b0428a022ecdc452a/rust/earthsci-integrator/src/profile.rs#L110) · [Rust docs](https://docs.rs/earthsci-integrator/latest/earthsci_integrator/profile/fn.set_clock.html)

</div>

</div>
