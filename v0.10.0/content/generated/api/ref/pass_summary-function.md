---
title: "pass_summary (function)"
description: "Stable function · Other"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** function · **Topic:** [Other](/generated/api/topics/other)

| Julia | Rust |
|---|---|
| `pass_summary` | `passes::PassTally::summary` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

```julia
pass_summary(b::EarthSciIntegrator.PassBuilds)
pass_summary(pp::EarthSciIntegrator.PlanProblem)
```

```julia
pass_summary(b::PassBuilds) -> PassSummary
pass_summary(pp::PlanProblem) -> PassSummary
```

What EarthSciAST's optimization passes did in the programs and Problems built
for a plan, under the run's switches (D249).

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/193df38ada66c31334f10cb759bd75931f0a4189/julia/EarthSciIntegrator.jl/src/pass_switches.jl#L240)

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

`passes::PassTally::summary`

<p class="api-absent">Not found by the documentation extractor.</p>

</div>

</div>
