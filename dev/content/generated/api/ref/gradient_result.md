---
title: "gradient_result"
description: "Stable type · Replay and adjoint"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** type · **Topic:** [Replay and adjoint](/generated/api/topics/adjoint)

| Julia | Rust |
|---|---|
| not exported | `adjoint::Gradient` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

<p class="api-absent">Julia does not export this type.</p>

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

<p class="api-absent">Rust documentation was not extracted in this build.</p>

`adjoint::Gradient`

**Example** (`gradient`)

```rust
let g = spec.gradient(&fwd, &p).unwrap();
// The functional is u(2), so ∂J/∂u0 is d u(2) / d u(0) = exp(-k t).
assert!((g.u0[0] - (-k * 2.0).exp()).abs() < 1e-4 * (-k * 2.0).exp());
assert_eq!(g.p.len(), p.len());
```

<p class="api-src">From <a href="https://github.com/EarthSciML/EarthSciIntegrator/blob/d3de6503b9af878c286021c8552b444771e3a734/docs/api/examples/rust/forward_and_gradient.rs#L42-L45">docs/api/examples/rust/forward_and_gradient.rs</a></p>

</div>

</div>
