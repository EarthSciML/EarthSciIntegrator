---
title: "plan_server"
description: "Stable type · Other"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** type · **Topic:** [Other](/generated/api/topics/other)

| Julia | Rust |
|---|---|
| not exported | `serve::Server` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

<p class="api-absent">Julia does not export this type.</p>

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

```rust
pub struct Server {
    pub spec: RunSpec<f64>,
    pub dofs: BTreeMap<String, Vec<usize>>,
    /* private fields */
}

impl Server { pub fn new(lp: LoadedPlan<f64>) -> Result<Self, Error> }

impl Server { pub fn initial(&self, values: &Map<String, Value>) -> Result<(Vec<f64>, Vec<f64>), String> }

impl Server { pub fn apply(&mut self, values: &Map<String, Value>, u: &mut [f64], p: &mut [f64]) -> Result<(), String> }

impl Server { pub fn run(&self, u: &[f64], p: &[f64]) -> Result<ForwardRun<f64>, String> }

impl Server { pub fn states_json(&self, outputs: &[(f64, Vec<f64>)]) -> Value }
```

A loaded plan, ready for runs with other values.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/05ea963ceac3714a12f5f0d2f9534deed330e809/rust/earthsci-integrator/src/serve.rs#L23) · [Rust docs](https://docs.rs/earthsci-integrator/latest/earthsci_integrator/serve/struct.Server.html)

</div>

</div>
