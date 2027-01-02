---
title: "sensitivities_result"
description: "Stable type · Replay and adjoint"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** type · **Topic:** [Replay and adjoint](/generated/api/topics/adjoint)

| Julia | Rust |
|---|---|
| `Sensitivities` | not exported |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

```julia
struct Sensitivities
Sensitivities(names::Vector{String}, times::Vector{Float64}, states::Vector{Matrix{Float64}}, functional::Union{Nothing, Vector{Float64}})
Sensitivities(names, times, states, functional)
```

```julia
Sensitivities
```

What [`sensitivities`](/generated/api/ref/sensitivities) returns: `names`, one per tangent; `times`, the
run's start and output times; `states`, at each of those times the tangents
of the model state, a column per name; `functional`, the functional's
derivative along each tangent, or `nothing` for a run without a functional.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/461d4ab433d4642daa6a857791703143748e40b3/julia/EarthSciIntegrator.jl/src/sensitivities.jl#L7)

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

<p class="api-absent">Rust does not export this type.</p>

</div>

</div>
