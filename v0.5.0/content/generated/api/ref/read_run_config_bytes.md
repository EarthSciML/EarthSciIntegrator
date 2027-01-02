---
title: "read_run_config_bytes"
description: "Stable function · Other"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** function · **Topic:** [Other](/generated/api/topics/other)

| Julia | Rust |
|---|---|
| not exported | `earthsci_integrator_planner::runconfig::from_bytes` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

<p class="api-absent">Julia does not export this function.</p>

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

```rust
pub fn from_bytes(path: &Path, bytes: Vec<u8>) -> Result<RunConfig>
```

`read` of a run config's `bytes` already in hand, as if read from
`path` (which places its `model` and names it in the plan's `inputs`).

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/88a3129a2a19f0ca266cda3fc30ce042d1d3f535/rust/earthsci-integrator-planner/src/runconfig.rs#L81) · [Rust docs](https://docs.rs/earthsci-integrator-planner/latest/earthsci_integrator_planner/runconfig/fn.from_bytes.html)

</div>

</div>
