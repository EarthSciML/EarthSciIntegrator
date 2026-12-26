---
title: "profile_write_json"
description: "Stable function · Other"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** function · **Topic:** [Other](/generated/api/topics/other)

| Julia | Rust |
|---|---|
| `profile_write_json` | `profile::write_json` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

```julia
profile_write_json(path::AbstractString)
profile_write_json(path::AbstractString, r)
```

```julia
profile_write_json(path, report = profile_report())
```

Write the run profile's report as JSON to `path` (spec/profile.md §2).

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/3170d7f7f0d12fb066dcc73907c6b006b0e327d8/julia/EarthSciIntegrator.jl/src/profile.jl#L358)

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

```rust
pub fn write_json(path: &Path) -> Result<()>
```

Writes the report as JSON to `path`.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/3170d7f7f0d12fb066dcc73907c6b006b0e327d8/rust/earthsci-integrator/src/profile.rs#L1008) · [Rust docs](https://docs.rs/earthsci-integrator/latest/earthsci_integrator/profile/fn.write_json.html)

</div>

</div>
