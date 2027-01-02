---
title: "profile_reset"
description: "Stable function · Other"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** function · **Topic:** [Other](/generated/api/topics/other)

| Julia | Rust |
|---|---|
| `profile_reset!` | `profile::reset` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

```julia
profile_reset!()
```

Forget everything the run profile counted so far.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/a0db8987a8bbee5d626b2e0b0428a022ecdc452a/julia/EarthSciIntegrator.jl/src/profile.jl#L79)

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

```rust
pub fn reset()
```

Forgets everything counted so far.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/a0db8987a8bbee5d626b2e0b0428a022ecdc452a/rust/earthsci-integrator/src/profile.rs#L101) · [Rust docs](https://docs.rs/earthsci-integrator/latest/earthsci_integrator/profile/fn.reset.html)

</div>

</div>
