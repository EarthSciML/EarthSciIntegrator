---
title: "vjp_p"
description: "Stable function · The operator interface"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** function · **Topic:** [The operator interface](/generated/api/topics/operators)

| Julia | Rust |
|---|---|
| `vjp_p!` | not exported |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

```julia
vjp_p!(s::EarthSciIntegrator.OperatorSum, out, u, p, t, x)
vjp_p!(op::PlannedOperator, out, u, p, t, w)
vjp_p!(o::EarthSciIntegrator.LeafOperator, out, x, p, t, w)
vjp_p!(o::EarthSciIntegrator.PartOperator, out, x, p, t, w)
vjp_p!(o::EarthSciIntegrator.UnitOperator, out, x, p, t, μ)
vjp_p!(::EarthSciIntegrator.ForcedDecay, out, u, p, t, w)
vjp_p!(::EarthSciIntegrator.Oscillator, out, u, p, t, w)
vjp_p!(::EarthSciIntegrator.Kinetics, out, u, p, t, w)
vjp_p!(op::EarthSciIntegrator.Photochemistry, out, u, p, t, w)
vjp_p!(op::EarthSciIntegrator.Transport, out, u, p, t, w)
vjp_p!(op::EarthSciIntegrator.Reaction, out, u, p, t, w)
vjp_p!(::EarthSciIntegrator.Source, out, u, p, t, w)
```

```julia
vjp_p!(op, out, u, p, t, w)
```

`out += f_{k,p}(u)ᵀ w`: the vector-Jacobian product with respect to the parameters.

---

`vjp_p` (spec/operator-interface.md §8.3, M4): the operator's parameter
product `<op>.vjp.esm` (spec/plan.md §6.6) evaluated at the model state `u`
with its cotangent inputs set to `w` (model-sized), its outputs added into
`out` at the parameters' indices. Parameters the operator does not read add
nothing.

---

`vjp_p` of a leaf's operator: the leaf's cotangent `w` is spread to the model state, zero at the states the leaf does not advance.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/461d4ab433d4642daa6a857791703143748e40b3/julia/EarthSciIntegrator.jl/src/operators.jl#L420)

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

<p class="api-absent">Rust does not export this function.</p>

</div>

</div>
