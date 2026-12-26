---
title: "apply"
description: "Stable function · The operator interface"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** function · **Topic:** [The operator interface](/generated/api/topics/operators)

| Julia | Rust |
|---|---|
| `apply!` | not exported |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

```julia
apply!(g::EarthSciIntegrator.GroupMap, out, mask, u, p, t, Δ)
apply!(op::EarthSciIntegrator.PlannedMap, out, mask, u, p, t, Δ)
apply!(::EarthSciIntegrator.DecayMap, out, mask, u, p, t, Δ)
```

```julia
apply!(op, out, mask, u, p, t, Δ)
```

Apply the map operator: `out = M(u, p, t, Δ)`, recording in `mask` (one byte per decision) the discrete decisions taken; the adjoint holds them fixed (operator-interface.md §7).

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/3170d7f7f0d12fb066dcc73907c6b006b0e327d8/julia/EarthSciIntegrator.jl/src/operators.jl#L454)

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

<p class="api-absent">Rust does not export this function.</p>

</div>

</div>
