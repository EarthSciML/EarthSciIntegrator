---
title: "profile_table"
description: "Stable function · Other"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** function · **Topic:** [Other](/generated/api/topics/other)

| Julia | Rust |
|---|---|
| `profile_table` | `profile::table_text` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

```julia
profile_table()
profile_table(io::IO)
profile_table(io::IO, r)
```

```julia
profile_table(io = stderr, report = profile_report())
```

Print the run profile's report as the table of spec/profile.md §4, the same
table the Rust runtime prints.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/193df38ada66c31334f10cb759bd75931f0a4189/julia/EarthSciIntegrator.jl/src/profile.jl#L359)

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

```rust
pub fn table_text() -> String
```

The report as the printed table (spec/profile.md §4).

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/193df38ada66c31334f10cb759bd75931f0a4189/rust/earthsci-integrator/src/profile.rs#L711) · [Rust docs](https://docs.rs/earthsci-integrator/latest/earthsci_integrator/profile/fn.table_text.html)

</div>

</div>
