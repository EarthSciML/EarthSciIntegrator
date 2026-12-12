---
title: "toy_problem (type)"
description: "Stable type · Building and running"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** type · **Topic:** [Building and running](/generated/api/topics/runs)

| Julia | Rust |
|---|---|
| not exported | `toy::ToyProblem` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

<p class="api-absent">Julia does not export this type.</p>

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

<p class="api-absent">Rust documentation was not extracted in this build.</p>

`toy::ToyProblem`

**Example** (`toy`)

```rust
let prob = toy_problem::<f64>("toy:forced_decay").unwrap();
assert_eq!(prob.p, vec![2.0, 3.0]);
assert_eq!(prob.u0, vec![1.0]);
```

<p class="api-src">From <a href="https://github.com/EarthSciML/EarthSciIntegrator/blob/d3de6503b9af878c286021c8552b444771e3a734/docs/api/examples/rust/forward_and_gradient.rs#L23-L25">docs/api/examples/rust/forward_and_gradient.rs</a></p>

</div>

</div>
