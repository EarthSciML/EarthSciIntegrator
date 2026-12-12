---
title: "tape"
description: "Stable type · Replay and adjoint"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** type · **Topic:** [Replay and adjoint](/generated/api/topics/adjoint)

| Julia | Rust |
|---|---|
| not exported | `tape::Tape` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

<p class="api-absent">Julia does not export this type.</p>

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

<p class="api-absent">Rust documentation was not extracted in this build.</p>

`tape::Tape`

**Example** (`replay`)

```rust
let again = spec.replay(&u0, &p, &fwd.tape).unwrap();
assert_eq!(again.final_state(), fwd.final_state());
```

<p class="api-src">From <a href="https://github.com/EarthSciML/EarthSciIntegrator/blob/d3de6503b9af878c286021c8552b444771e3a734/docs/api/examples/rust/forward_and_gradient.rs#L49-L50">docs/api/examples/rust/forward_and_gradient.rs</a></p>

</div>

</div>
