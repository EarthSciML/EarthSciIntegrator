---
title: "planner_refusal"
description: "Stable error · Errors"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** error · **Topic:** [Errors](/generated/api/topics/errors)

| Julia | Rust |
|---|---|
| `PlannerRefusal` | `earthsci_integrator_planner::Refusal` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

```julia
struct PlannerRefusal <: Exception
PlannerRefusal(code::String, at::String, msg::String)
PlannerRefusal(code, at, msg)
```

```julia
PlannerRefusal(code, at, msg)
```

The planner refuses its inputs: `code` is one of spec/planner-errors.json's
codes, `at` the JSON pointer into the run config of the offending key
(`/model` for a refusal about the model), and `msg` a message for people.
Conformance fixtures compare `code` and `at` only.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/d3de6503b9af878c286021c8552b444771e3a734/julia/EarthSciIntegrator.jl/src/planner/refusal.jl#L3)

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

<p class="api-absent">Rust documentation was not extracted in this build.</p>

`earthsci_integrator_planner::Refusal`

</div>

</div>
