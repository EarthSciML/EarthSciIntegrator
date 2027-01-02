---
title: "ft_vjp_u"
description: "Stable function · The operator interface"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** function · **Topic:** [The operator interface](/generated/api/topics/operators)

| Julia | Rust |
|---|---|
| `ft_vjp_u!` | not exported |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

```julia
ft_vjp_u!(s::EarthSciIntegrator.OperatorSum, out, u, p, t, x)
ft_vjp_u!(op::PlannedOperator, out, u, p, t, ν)
ft_vjp_u!(o::EarthSciIntegrator.LeafOperator, out, x, p, t, μ)
ft_vjp_u!(o::EarthSciIntegrator.PartOperator, out, x, p, t, v)
ft_vjp_u!(::EarthSciIntegrator.ForcedDecay, out, u, p, t, ν)
ft_vjp_u!(::EarthSciIntegrator.Oscillator, out, u, p, t, ν)
ft_vjp_u!(::EarthSciIntegrator.Kinetics, out, u, p, t, ν)
ft_vjp_u!(op::EarthSciIntegrator.Photochemistry, out, u, p, t, ν)
ft_vjp_u!(::EarthSciIntegrator.Transport, out, u, p, t, ν)
ft_vjp_u!(::EarthSciIntegrator.Reaction, out, u, p, t, ν)
ft_vjp_u!(::EarthSciIntegrator.Source, out, u, p, t, ν)
```

```julia
ft_vjp_u!(op, out, u, p, t, ν)
```

`out += ∇_u (νᵀ ∂f_k/∂t)`.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/a0db8987a8bbee5d626b2e0b0428a022ecdc452a/julia/EarthSciIntegrator.jl/src/operators.jl#L415)

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

<p class="api-absent">Rust does not export this function.</p>

</div>

</div>
