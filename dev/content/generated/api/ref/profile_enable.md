---
title: "profile_enable"
description: "Stable function · Other"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** function · **Topic:** [Other](/generated/api/topics/other)

| Julia | Rust |
|---|---|
| `profile_enable!` | `profile::set_enabled` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

```julia
profile_enable!()
profile_enable!(on::Bool)
```

```julia
profile_enable!(on = true)
```

Switch the run profile (spec/profile.md) on or off. What was counted is kept;
see [`profile_reset!`](/generated/api/ref/profile_reset). With the profile on, every run counts and times
its schedule nodes, document evaluations, solves, leaves and grouped
subcycles; [`profile_report`](/generated/api/ref/profile_report) returns what was counted.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/3170d7f7f0d12fb066dcc73907c6b006b0e327d8/julia/EarthSciIntegrator.jl/src/profile.jl#L68)

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

```rust
pub fn set_enabled(on: bool)
```

Switches the profile on or off. What was counted is kept; see `reset`.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/3170d7f7f0d12fb066dcc73907c6b006b0e327d8/rust/earthsci-integrator/src/profile.rs#L96) · [Rust docs](https://docs.rs/earthsci-integrator/latest/earthsci_integrator/profile/fn.set_enabled.html)

</div>

</div>
