---
title: "pass_summary (type)"
description: "Stable type · Other"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** type · **Topic:** [Other](/generated/api/topics/other)

| Julia | Rust |
|---|---|
| `PassSummary` | `passes::PassSummary` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

```julia
struct PassSummary
PassSummary(switches::String, builds::Int64, programs::Int64, measuring::Vector{String}, passes::Vector{Any})
PassSummary(switches, builds, programs, measuring, passes)
```

```julia
PassSummary
```

The optimization passes over the programs and Problems built for one plan
(D249): `switches` (the run's, as text), `builds` (each derived document's
program once, each lane program cut from one, and each Problem built for no
program: initial states, the model's data), `programs` (how many of those are
programs), `measuring` (the passes that may change the last bits and are
switched from their defaults: a run with any is a measuring run, whose results
may differ from the plan's in the last bits) and `passes`, one named tuple per
pass of EarthSciAST's registry, in its order, and per backend the builds
reported it for: `name`, `level`, `backend` (`:native` or `:xla`; `nothing`
for a document pass, or a pass no build reported), `on`, `default_on`,
`may_change`, `builds` (the builds that ran it) and `fired` (its `fired`
counts summed over them: how often it changed something, in the pass's own
unit).

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/461d4ab433d4642daa6a857791703143748e40b3/julia/EarthSciIntegrator.jl/src/pass_switches.jl#L226)

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

```rust
pub struct PassSummary {
    pub switches: PassSwitches,
    pub builds: usize,
    pub programs: usize,
    pub passes: Vec<PassTotal>,
    pub whole_in_groups: Vec<WholeInGroup>,
}

impl PassSummary { pub fn measuring(&self) -> Vec<&'static str> }

impl PassSummary { pub fn to_json(&self) -> Value }
```

The optimization passes over the programs and Problems built for one plan
(D249).

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/461d4ab433d4642daa6a857791703143748e40b3/rust/earthsci-integrator/src/passes.rs#L433) · [Rust docs](https://docs.rs/earthsci-integrator/latest/earthsci_integrator/passes/struct.PassSummary.html)

</div>

</div>
