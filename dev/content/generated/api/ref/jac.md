---
title: "jac"
description: "Stable function · The operator interface"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** function · **Topic:** [The operator interface](/generated/api/topics/operators)

| Julia | Rust |
|---|---|
| `jac!` | not exported |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

```julia
jac!(op::PlannedOperator, out::EarthSciIntegrator.EntryJacobian, u, p, t)
jac!(s::EarthSciIntegrator.OperatorSum, out, u, p, t)
jac!(op::PlannedOperator, out, u, p, t)
jac!(o::EarthSciIntegrator.LeafOperator, out, x, p, t)
jac!(o::EarthSciIntegrator.PartOperator, out::EarthSciIntegrator.JacobianStorage, x, p, t)
jac!(f::EarthSciIntegrator.FrozenTendency, out, u, p, t)
jac!(o::EarthSciIntegrator.UnitOperator, out, x, p, t)
jac!(w::EarthSciIntegrator.Switched, out, u, p, t)
jac!(::EarthSciIntegrator.ForcedDecay, out, u, p, t)
jac!(::EarthSciIntegrator.Oscillator, out, u, p, t)
jac!(::EarthSciIntegrator.Kinetics, out, u, p, t)
jac!(op::EarthSciIntegrator.Photochemistry, out, u, p, t)
jac!(op::EarthSciIntegrator.Transport, out, u, p, t)
jac!(op::EarthSciIntegrator.Reaction, out, u, p, t)
jac!(::EarthSciIntegrator.Source, out, u, p, t)
```

```julia
jac!(op, out::JacobianStorage, u, p, t)
```

`J_k(u)` accumulated into the leaf's matrix storage (operator-interface.md §4).

---

The Jacobian in the leaf's mode (§16.5): of the held sides; each sliding surface held on the side with the larger weight.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/3170d7f7f0d12fb066dcc73907c6b006b0e327d8/julia/EarthSciIntegrator.jl/src/operators.jl#L418)

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

<p class="api-absent">Rust does not export this function.</p>

</div>

</div>
