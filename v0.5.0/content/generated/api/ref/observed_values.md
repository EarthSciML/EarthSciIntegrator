---
title: "observed_values"
description: "Stable function · Other"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** function · **Topic:** [Other](/generated/api/topics/other)

| Julia | Rust |
|---|---|
| `observed_values` | not exported |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

```julia
observed_values(info::EarthSciIntegrator.AlgebraicInfo, x, p, t)
observed_values(O::ObservedDocument, u::AbstractVector{Float64}, p::AbstractVector{Float64}, t)
observed_values(O::ObservedDocument, u::AbstractVector{Float64}, p::AbstractVector{Float64}, t, F)
```

```julia
observed_values(O, u, p, t, F = nothing) -> Dict{String, Vector{Float64}}
```

Every observed of `O` at `(u, p, t)` with the forcing `F` (as
`eval_slots` takes it), where `u` is the state in canonical order
(empty for a document with no states) and `p` the program's parameters in its
order (`O.built.pvec` for the defaults): each observed's value over its
declared shape, column-major (first index fastest), one element for a scalar.
The observeds are evaluated by the compiled program. The Rust planner's
`numeric::Program::observed`.

---

The values of the frozen observeds of `info` at the model state `x` (D125), by
name: what a referenced bound or scale reads, once per invocation.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/88a3129a2a19f0ca266cda3fc30ce042d1d3f535/julia/EarthSciIntegrator.jl/src/planner/evaluate.jl#L469)

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

<p class="api-absent">Rust does not export this function.</p>

</div>

</div>
