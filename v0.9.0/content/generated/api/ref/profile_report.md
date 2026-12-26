---
title: "profile_report"
description: "Stable function · Other"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** function · **Topic:** [Other](/generated/api/topics/other)

| Julia | Rust |
|---|---|
| `profile_report` | `profile::report` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

```julia
profile_report()
```

```julia
profile_report() -> OrderedDict
```

The run profile's report (spec/profile.md §2) of what was counted, in the
form its JSON file takes; [`profile_write_json`](/generated/api/ref/profile_write_json) writes it and
[`profile_table`](/generated/api/ref/profile_table) prints it.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/a0db8987a8bbee5d626b2e0b0428a022ecdc452a/julia/EarthSciIntegrator.jl/src/profile.jl#L244)

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

```rust
pub fn report() -> Value
```

The report of what was counted (spec/profile.md §2), as JSON.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/a0db8987a8bbee5d626b2e0b0428a022ecdc452a/rust/earthsci-integrator/src/profile.rs#L548) · [Rust docs](https://docs.rs/earthsci-integrator/latest/earthsci_integrator/profile/fn.report.html)

</div>

</div>
