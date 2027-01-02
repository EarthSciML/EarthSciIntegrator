---
title: "pass_builds (function)"
description: "Stable function · Other"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** function · **Topic:** [Other](/generated/api/topics/other)

| Julia | Rust |
|---|---|
| `pass_builds` | `passes::PassTally::builds` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

```julia
pass_builds(b::EarthSciIntegrator.PassBuilds)
pass_builds(pp::EarthSciIntegrator.PlanProblem)
```

```julia
pass_builds(b::PassBuilds) -> Vector
pass_builds(pp::PlanProblem) -> Vector
```

Every build of the plan so far, in the order built, as named tuples `(label,
program, records)`: `label` the document's path in the plan (or what the build
was for), `program` whether it is a program (rather than a Problem evaluated
without one), and `records` its `EarthSciAST.PassRecord`s
(`EarthSciAST.pass_records`: the document passes, then the backend passes of
the build that made it), read now.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/193df38ada66c31334f10cb759bd75931f0a4189/julia/EarthSciIntegrator.jl/src/pass_switches.jl#L196)

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

`passes::PassTally::builds`

<p class="api-absent">Not found by the documentation extractor.</p>

</div>

</div>
