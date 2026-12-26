---
title: "pass_switches"
description: "Stable function · Other"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** function · **Topic:** [Other](/generated/api/topics/other)

| Julia | Rust |
|---|---|
| `pass_switches` | `passes::parse_switches` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

```julia
pass_switches(::Nothing)
pass_switches(nt::NamedTuple)
pass_switches(d::AbstractDict)
pass_switches(passes::Union{AbstractString, AbstractVector})
```

```julia
pass_switches(passes) -> Dict{String, Bool}
```

The switches `passes` (a dictionary or named tuple of `name => Bool`, a vector
of pairs, or the text `"cadence_tiers=off,interning=off"`; `nothing`, none),
checked before anything is built (D249). Refused, as a [`ConfigError`](/generated/api/ref/config_error)
that says why: a pass of the planner (switched in the run config's `passes`,
spec/run-config.md §7.6), a name EarthSciAST does not know or a switch that is
not on or off (`EarthSciAST.pass_switches`), and a backend pass of a backend
the plan's programs are not built by.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/193df38ada66c31334f10cb759bd75931f0a4189/julia/EarthSciIntegrator.jl/src/pass_switches.jl#L51)

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

```rust
pub fn parse_switches(text: &str, compiler: Compiler) -> Result<PassSwitches, String>
```

The switches of the text `text` (EarthSciAST's form, `fuse=off,narrow=off`)
for a run whose programs `compiler` builds, refused where they would not
do what they say (D249): a name of the planner's passes (switched in the
run config, spec/run-config.md §7.6), a name EarthSciAST does not know,
a part that is not `name=on|off`, or a backend pass of a backend this
run does not use (`check`).

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/193df38ada66c31334f10cb759bd75931f0a4189/rust/earthsci-integrator/src/passes.rs#L52) · [Rust docs](https://docs.rs/earthsci-integrator/latest/earthsci_integrator/passes/fn.parse_switches.html)

</div>

</div>
