---
title: "jvp_u"
description: "Stable function · The operator interface"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** function · **Topic:** [The operator interface](/generated/api/topics/operators)

| Julia | Rust |
|---|---|
| `jvp_u!` | not exported |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

```julia
jvp_u!(s::EarthSciIntegrator.OperatorSum, out, u, p, t, x)
jvp_u!(op::PlannedOperator, out, u, p, t, v)
jvp_u!(o::EarthSciIntegrator.LeafOperator, out, x, p, t, v)
jvp_u!(o::EarthSciIntegrator.PartOperator, out, x, p, t, v)
jvp_u!(f::EarthSciIntegrator.FrozenTendency, out, u, p, t, v)
jvp_u!(::EarthSciIntegrator.ForcedDecay, out, u, p, t, v)
jvp_u!(::EarthSciIntegrator.Oscillator, out, u, p, t, v)
jvp_u!(::EarthSciIntegrator.Kinetics, out, u, p, t, v)
jvp_u!(op::EarthSciIntegrator.Photochemistry, out, u, p, t, v)
jvp_u!(op::EarthSciIntegrator.Transport, out, u, p, t, w)
jvp_u!(op::EarthSciIntegrator.Reaction, out, u, p, t, v)
jvp_u!(::EarthSciIntegrator.Source, out, u, p, t, v)
```

```julia
jvp_u!(op, out, u, p, t, v)
```

`out += J_k(u) v`: the Jacobian-vector product.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/3cf5fa53dd9dd28bba8c0f640ece5bf0dd88c1f0/julia/EarthSciIntegrator.jl/src/operators.jl#L119)

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

<p class="api-absent">Rust does not export this function.</p>

</div>

</div>
