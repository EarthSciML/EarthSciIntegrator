---
title: "jcs"
description: "Stable function · The planner"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** function · **Topic:** [The planner](/generated/api/topics/planner)

| Julia | Rust |
|---|---|
| `jcs` | `earthsci_integrator_planner::jcs::to_string` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

```julia
jcs(x)
```

```julia
jcs(x) -> String
```

`x` (dictionaries, vectors, strings, numbers, booleans, `nothing`) serialized
as RFC 8785 canonical JSON (spec/plan.md §2.1).

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/d3de6503b9af878c286021c8552b444771e3a734/julia/EarthSciIntegrator.jl/src/planner/jcs.jl#L136)

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

<p class="api-absent">Rust documentation was not extracted in this build.</p>

`earthsci_integrator_planner::jcs::to_string`

</div>

</div>
