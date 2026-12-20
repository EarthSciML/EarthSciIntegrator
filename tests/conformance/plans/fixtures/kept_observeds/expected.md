# kept_observeds: expected plan contents (D250, D267)

Model components `Params`, `U` and `V`. `Params` has parameters `a` 0.3, `b` 2.0, `c` 0.1, `s` 1.0 and observeds `k = exp(a)·b`, `m = k + c`, `g = s·c`, `w = 0.5·U.u`; `U` has the state `u` (1.0) with `D(u) = −m·u`; `V` the state `v` (1.0) with `D(v) = k − g·v`.

## shared

Operators `du` (components U), `dv` (components V) and `lag`, a map `{"Params.s": "Params.w"}` onto a scalar parameter; `step.dt` 0.25 over [0, 2]; `sequence[leaf du ForwardEuler dt "step", leaf dv ForwardEuler dt "step", map lag]`.

`Params.s` is a map target, so it is changeable and `g` is not a parameter observed; `w` reads a state. `k` and `m` are parameter observeds. The frontier of `du.rhs.esm` is `{m}` and of `dv.rhs.esm` `{k}` (spec/plan.md §6.12), so the plan has `"kept": ["Params.k", "Params.m"]` and `derived/kept.esm`, kind `kept` with no operator: a map document of the list `[Params.k, Params.m]` (`FrozenEval.frozen_1`, `FrozenEval.frozen_2`). In `du.rhs.esm`, `Params.m` is a parameter fed from `esm_integrator_kept` and its definition and the now unreached definition of `k` are gone; in `dv.rhs.esm`, `Params.k` is such a parameter and `g`'s definition stays. Both have the stub data source `esm_integrator_kept`. The Jacobian documents read the same values (D267): `du.jacobian.esm` declares `Params.m` fed from `esm_integrator_kept` and drops the definitions of `m` and `k`; `dv.jacobian.esm` is unchanged, since `D(v)`'s derivative with respect to `v` is `−g` and reads no kept observed. The map document `lag.map.esm` (which reads only `w`) is as without the pass. At runtime the two plans give the same bits, with the run's parameters and with others given to a later run (rust tests/kept_observeds_runtime.rs, julia test/kept_observeds_runtime.jl).

## unshared

The same run config with `"passes": {"kept_observeds": false}`: no `kept`, no kept document, and every document as without the pass.

## derivatives

A separate model, `derivatives.esm` (D267). `Met.T` (280 K) is a parameter fed from the grid source `MetFields`, three-hourly, so it changes in time. `Fit` has parameters `a` 0.3 and `b` 2.0 and observeds `k = exp(a)·b` and `h = 0.01·Met.T`. `U` has the states `u` (1.0) and `v` (0.5) with `D(u) = h·v − k·u·u + 0.01·k·t` and `D(v) = k·u·u − h·v`. One operator `du` (components U), a `Rosenbrock23` leaf with a symbolic Jacobian; `step.dt` 0.25 over [0, 2], `step.hit` `["forcing_refresh"]`.

`k` reads parameters only and is kept: `"kept": ["Fit.k"]` and `derived/kept.esm` defines it. `h` reads a parameter fed from data that change in time, so it is not a parameter observed and is not kept: `du.rhs.esm` and `du.jacobian.esm` keep its definition. Every step ends at a forcing epoch (spec/plan.md §7.3), so within a step `Met.T` is constant and the time-derivative document's `∂f/∂t` is `0.01·k` only: `du.time_derivative.esm` holds no definition of `h`. The right-hand-side, Jacobian and time-derivative documents `du.rhs.esm`, `du.jacobian.esm` and `du.time_derivative.esm` all declare `Fit.k` as a parameter fed from `esm_integrator_kept` and hold no definition of it; none holds a `_du_` or `_df_` intermediate of `k`, which the pass checks.
