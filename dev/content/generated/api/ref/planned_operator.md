---
title: "planned_operator"
description: "Stable type · Other"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** type · **Topic:** [Other](/generated/api/topics/other)

| Julia | Rust |
|---|---|
| `PlannedOperator` | `planned::PlannedOperator` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

```julia
struct PlannedOperator <: EarthSciIntegrator.AbstractOperator
PlannedOperator(name::String, writes::Vector{Int64}, structure::EarthSciIntegrator.Structure, depends_on_t::Bool, linear_in_u::Bool, rhs::R, jac::J, points::Union{EarthSciIntegrator.DeferredPoints{3}, Vector{Tuple{Int64, Int64, Int64}}}, cache::EarthSciIntegrator.BandCache, layout::EarthSciIntegrator.DofLayout, blockable::Bool, forcing::Union{Nothing, EarthSciIntegrator.ForcingRuntime}, rhs_fs::Base.RefValue{Union{Nothing, EarthSciIntegrator.EpochSet}}, jac_fs::Base.RefValue{Union{Nothing, EarthSciIntegrator.EpochSet}}, bandpts::Union{EarthSciIntegrator.DeferredPoints{4}, Vector{NTuple{4, Int64}}}, time::Union{Nothing, EarthSciIntegrator.PlanDocument}, time_points::Vector{Tuple{Int64, Int64, Int64}}, time_rows::Vector{String}, time_fs::Base.RefValue{Union{Nothing, EarthSciIntegrator.EpochSet}}, class::String, column::Union{Nothing, Tuple{String, Dict{String, Tuple{Vector{Tuple{Int64, Symbol}}, Vector{Tuple{String, Int64}}}}}}, sw, nparams::Int64, held::Union{Nothing, EarthSciIntegrator.HeldInputs}, unlocated::Bool, cellblock::Union{Nothing, Tuple{Vector{String}, EarthSciIntegrator.StateShapes}}, vjp::Union{Nothing, EarthSciIntegrator.ParamProduct}, vjp_fs::Base.RefValue{Union{Nothing, EarthSciIntegrator.EpochSet}}, hvp::Dict{String, EarthSciIntegrator.HvpProduct}, unscattered_reads::Vector{Int64}, restricted_jacobian::Bool, block_order::Vector{String}, by_row::EarthSciIntegrator.DeferredBuild{Tuple{Vector{Int64}, Vector{Int64}}}, fprod::Dict{String, Any}) where {R<:EarthSciIntegrator.PlanDocument, J<:Union{Nothing, EarthSciIntegrator.DeferredBuild{EarthSciIntegrator.PlanDocument}, EarthSciIntegrator.PlanDocument}}
```

```julia
PlannedOperator
```

An operator a plan supplies (spec/operator-interface.md §8): the right-hand
side and Jacobian documents built by EarthSciAST, the canonical DOFs it
writes, its structure, and every point of its bands as `(slot, row, col)`,
the slot of the band field `J_k` cell in the Jacobian document and the
canonical row and column DOFs it adds into. It provides `rhs`, `jvp_u`,
`vjp_u` and `jac` (§8.3), and `ft` when it does not depend on t (zero) or
the plan gives it a time-derivative document (`derived/<op>.time_derivative.esm`,
spec/plan.md §6.7, D102): `time` is that document and `time_points` each
`(k, slot, row)`, the slot of band field `J_k`'s cell in it and the canonical
DOF of its row variable's cell that it adds into. `bandpts` are the band
points as `(k, f, row, col)` (band, field cell, canonical row and column), in
the order of `points`.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/3170d7f7f0d12fb066dcc73907c6b006b0e327d8/julia/EarthSciIntegrator.jl/src/plan_runtime.jl#L1658)

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

```rust
pub struct PlannedOperator {
    /* private fields */
}
```

An operator built from a plan (§8).

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/3170d7f7f0d12fb066dcc73907c6b006b0e327d8/rust/earthsci-integrator/src/planned.rs#L3733) · [Rust docs](https://docs.rs/earthsci-integrator/latest/earthsci_integrator/planned/struct.PlannedOperator.html)

</div>

</div>
