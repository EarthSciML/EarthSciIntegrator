---
title: "sensitivities"
description: "Stable function · Replay and adjoint"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** function · **Topic:** [Replay and adjoint](/generated/api/topics/adjoint)

| Julia | Rust |
|---|---|
| `sensitivities` | not exported |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

```julia
sensitivities(run::EarthSciIntegrator.Run; wrt, directions, chunk, dt_tangents)
```

```julia
sensitivities(run; wrt = String[], directions = [], chunk = 8, dt_tangents = false) -> Sensitivities
```

The derivatives of the run's states and functional with respect to a few
inputs. By default every step size, mask and branch is held as the run
recorded it (spec/adjoint.md §2.2): the exact linearization of the map
[`gradient`](/generated/api/ref/gradient) differentiates. `run` needs [`forward!`](/generated/api/ref/forward) with its
history kept.

- `wrt`: `params:` entries as in `adjoint.wrt` (spec/run-config.md §7.2). Each
  scalar parameter matched is one tangent, named after it.
- `directions`: one tangent each, `name => direction`. A direction is a named
  tuple or `Dict` with any of `u0` (a vector over the model state), `params`
  (parameter name => number), `fields` (field name => array) and `forcing`
  (data-fed parameter => record time => array over its shape without the
  record axis; the times are those of `gradient`'s forcing records, `NaN` for
  a constant source's). What it leaves out does not move.
- `chunk`: how many tangents one replay carries. The cost of a replay grows
  with it, the number of replays falls.

A run that starts from its plan's `ic` equations moves its initial state with
what they read (spec/adjoint.md §6.2). A parameter bound by `bind_dt` cannot
be asked for.

With `dt_tangents = true` the adaptive leaves' step sizes depend on the inputs
too (spec/adjoint.md §2.3): the derivative of what a run with its own
controller gives, for the same accept and reject decisions. It is not the
derivative `gradient` takes. The leaves' rejected steps are taken again. It
needs explicit or Rosenbrock methods on the adaptive leaves, none of them
sliding on a switching surface, and no other step size that depends on the
state; any other run is refused. The times at which a leaf crosses its
switching surfaces move with the inputs too.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/461d4ab433d4642daa6a857791703143748e40b3/julia/EarthSciIntegrator.jl/src/sensitivities.jl#L32)

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

<p class="api-absent">Rust does not export this function.</p>

</div>

</div>
