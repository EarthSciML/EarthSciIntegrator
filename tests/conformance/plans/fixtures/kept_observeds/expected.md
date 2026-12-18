# kept_observeds: expected plan contents (D250)

Model components `Params`, `U` and `V`. `Params` has parameters `a` 0.3, `b` 2.0, `c` 0.1, `s` 1.0 and observeds `k = exp(a)·b`, `m = k + c`, `g = s·c`, `w = 0.5·U.u`; `U` has the state `u` (1.0) with `D(u) = −m·u`; `V` the state `v` (1.0) with `D(v) = k − g·v`.

## shared

Operators `du` (components U), `dv` (components V) and `lag`, a map `{"Params.s": "Params.w"}` onto a scalar parameter; `step.dt` 0.25 over [0, 2]; `sequence[leaf du ForwardEuler dt "step", leaf dv ForwardEuler dt "step", map lag]`.

`Params.s` is a map target, so it is changeable and `g` is not a parameter observed; `w` reads a state. `k` and `m` are parameter observeds. The frontier of `du.rhs.esm` is `{m}` and of `dv.rhs.esm` `{k}` (spec/plan.md §6.12), so the plan has `"kept": ["Params.k", "Params.m"]` and `derived/kept.esm`, kind `kept` with no operator: a map document of the list `[Params.k, Params.m]` (`FrozenEval.frozen_1`, `FrozenEval.frozen_2`). In `du.rhs.esm`, `Params.m` is a parameter fed from `esm_integrator_kept` and its definition and the now unreached definition of `k` are gone; in `dv.rhs.esm`, `Params.k` is such a parameter and `g`'s definition stays. Both have the stub data source `esm_integrator_kept`. The Jacobian documents and the map document `lag.map.esm` (which reads only `w`) are as without the pass. At runtime the two plans give the same bits, with the run's parameters and with others given to a later run (rust tests/kept_observeds_runtime.rs, julia test/kept_observeds_runtime.jl).

## unshared

The same run config with `"passes": {"kept_observeds": false}`: no `kept`, no kept document, and every document as without the pass.
