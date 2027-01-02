---
title: "ft_vjp_p"
description: "Stable function · The operator interface"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** function · **Topic:** [The operator interface](/generated/api/topics/operators)

| Julia | Rust |
|---|---|
| `ft_vjp_p!` | not exported |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

```julia
ft_vjp_p!(s::EarthSciIntegrator.OperatorSum, out, u, p, t, x)
ft_vjp_p!(op::PlannedOperator, out, u, p, t, ν)
ft_vjp_p!(o::EarthSciIntegrator.LeafOperator, out, x, p, t, μ)
ft_vjp_p!(o::EarthSciIntegrator.PartOperator, out, x, p, t, w)
ft_vjp_p!(o::EarthSciIntegrator.UnitOperator, out, x, p, t, μ)
ft_vjp_p!(::EarthSciIntegrator.ForcedDecay, out, u, p, t, ν)
ft_vjp_p!(::EarthSciIntegrator.Oscillator, out, u, p, t, ν)
ft_vjp_p!(::EarthSciIntegrator.Kinetics, out, u, p, t, ν)
ft_vjp_p!(op::EarthSciIntegrator.Photochemistry, out, u, p, t, ν)
ft_vjp_p!(::EarthSciIntegrator.Transport, out, u, p, t, ν)
ft_vjp_p!(::EarthSciIntegrator.Reaction, out, u, p, t, ν)
ft_vjp_p!(::EarthSciIntegrator.Source, out, u, p, t, ν)
```

```julia
ft_vjp_p!(op, out, u, p, t, ν)
```

`out += ∇_p (νᵀ ∂f_k/∂t)`.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/461d4ab433d4642daa6a857791703143748e40b3/julia/EarthSciIntegrator.jl/src/operators.jl#L456)

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

<p class="api-absent">Rust does not export this function.</p>

</div>

</div>
