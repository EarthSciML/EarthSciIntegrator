---
title: "observed_program"
description: "Stable type · Other"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** type · **Topic:** [Other](/generated/api/topics/other)

| Julia | Rust |
|---|---|
| `ObservedDocument` | `earthsci_integrator_planner::numeric::Program` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

```julia
struct ObservedDocument
ObservedDocument(built::EarthSciIntegrator.BuiltDocument, names::Vector{String})
ObservedDocument(built, names)
ObservedDocument(doc::AbstractDict, L::EarthSciIntegrator.DofLayout, time)
```

```julia
ObservedDocument(doc, L, time)
```

The document `doc` (a JSON object) built (`build_document`) from
[`observed_document`](/generated/api/ref/observed_document)`(doc)` for the DOF layout `L`, so that
[`observed_values`](/generated/api/ref/observed_values) reads every observed of its flattened model
without making the observed a state; `L` is empty for a document with no
states (an algebraic assembly). Its right-hand side over `L` is the
document's own. `names[k]` is the `k`-th observed's flattened name, in
code-point order. The Rust planner's `numeric::Program::with_observed`.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/d3de6503b9af878c286021c8552b444771e3a734/julia/EarthSciIntegrator.jl/src/planner/evaluate.jl#L442)

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

<p class="api-absent">Rust documentation was not extracted in this build.</p>

`earthsci_integrator_planner::numeric::Program`

</div>

</div>
