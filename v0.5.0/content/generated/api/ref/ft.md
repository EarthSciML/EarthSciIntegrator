---
title: "ft"
description: "Stable function · The operator interface"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** function · **Topic:** [The operator interface](/generated/api/topics/operators)

| Julia | Rust |
|---|---|
| `ft!` | not exported |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

```julia
ft!(s::EarthSciIntegrator.OperatorSum, out, u, p, t)
ft!(op::PlannedOperator, out, u, p, t)
ft!(o::EarthSciIntegrator.LeafOperator, out, x, p, t)
ft!(o::EarthSciIntegrator.PartOperator, out, x, p, t)
ft!(f::EarthSciIntegrator.FrozenTendency, out, u, p, t)
ft!(o::EarthSciIntegrator.UnitOperator, out, x, p, t)
ft!(w::EarthSciIntegrator.Switched, out, u, p, t)
ft!(::EarthSciIntegrator.ForcedDecay, out, u, p, t)
ft!(::EarthSciIntegrator.Oscillator, out, u, p, t)
ft!(::EarthSciIntegrator.Kinetics, out, u, p, t)
ft!(op::EarthSciIntegrator.Photochemistry, out, u, p, t)
ft!(::EarthSciIntegrator.Transport, out, u, p, t)
ft!(::EarthSciIntegrator.Reaction, out, u, p, t)
ft!(::EarthSciIntegrator.Source, out, u, p, t)
```

```julia
ft!(op, out, u, p, t)
```

`out += ∂f_k/∂t`: the explicit time derivative. Zero when `depends_on_t` is false.

---

`∂f/∂t` in the leaf's mode, for a Rosenbrock leaf, which never slides (§16.5).

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/88a3129a2a19f0ca266cda3fc30ce042d1d3f535/julia/EarthSciIntegrator.jl/src/operators.jl#L278)

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

<p class="api-absent">Rust does not export this function.</p>

</div>

</div>
