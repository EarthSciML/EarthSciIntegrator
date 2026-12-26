---
title: "pass_builds (type)"
description: "Stable type · Other"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** type · **Topic:** [Other](/generated/api/topics/other)

| Julia | Rust |
|---|---|
| not exported | `passes::BuildPasses` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

<p class="api-absent">Julia does not export this type.</p>

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

```rust
pub struct BuildPasses {
    pub label: String,
    pub program: bool,
    pub records: Vec<PassRecord>,
}
```

What the passes did in one build of a plan (`PassTally::builds`).

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/3170d7f7f0d12fb066dcc73907c6b006b0e327d8/rust/earthsci-integrator/src/passes.rs#L236) · [Rust docs](https://docs.rs/earthsci-integrator/latest/earthsci_integrator/passes/struct.BuildPasses.html)

</div>

</div>
