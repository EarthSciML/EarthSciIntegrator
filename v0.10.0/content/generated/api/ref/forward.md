---
title: "forward"
description: "Stable function · Building and running"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** function · **Topic:** [Building and running](/generated/api/topics/runs)

| Julia | Rust |
|---|---|
| `forward!` | not exported |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

```julia
forward!(run::EarthSciIntegrator.Run; history, checkpoint_dir)
```

```julia
forward!(run; history=false, checkpoint_dir=nothing) -> run
```

Run the schedule forward over the case's interval with every leaf's
controller on, recording the outputs and step counts. Adjoint runs, or runs
with `history=true`, keep the tape and a checkpoint at every macro-step
boundary. Other runs keep just the initial and final checkpoints.
A non-success return code from any leaf ends the run with that code
(spec/methods.md §12), stored in `run.retcode` and `run.failure`.

Pass `checkpoint_dir` to enable history and store its checkpoints in a unique
temporary file in that directory. Indexed reads load one checkpoint at a time.
The directory must exist and remain available while using the run. Julia
removes the temporary file on normal process exit. Each solve uses a new file.
An error writing the file throws and marks the run unsuccessful.

[Source](https://github.com/EarthSciML/EarthSciIntegrator/blob/193df38ada66c31334f10cb759bd75931f0a4189/julia/EarthSciIntegrator.jl/src/interpreter.jl#L1006)

**Example** (`forward`)

```julia
run = build_run(config; tspan = (0.0, 2.0))
forward!(run)
u_final = run.outputs[end][2]
# Exact solution of u' = -k u + sin(ωt), u(0) = 1.
k, ω = prob.p
A(t) = (k * sin(ω * t) - ω * cos(ω * t)) / (k^2 + ω^2)
u_exact = (1 - A(0)) * exp(-k * 2) + A(2)
@test isapprox(only(u_final), u_exact; rtol = 1.0e-4)
```

<p class="api-src">From <a href="https://github.com/EarthSciML/EarthSciIntegrator/blob/193df38ada66c31334f10cb759bd75931f0a4189/docs/api/examples/julia/forward_and_gradient.jl#L24-L32">docs/api/examples/julia/forward_and_gradient.jl</a></p>

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

<p class="api-absent">Rust does not export this function.</p>

</div>

</div>
