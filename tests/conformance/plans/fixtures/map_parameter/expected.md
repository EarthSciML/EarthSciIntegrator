# map_parameter: expected plan contents (D146, D147)

Model `Box`: scalar state `u` (1.0), parameters `a` 0.5, `c` 2.0, `k_prev` 1.0, observed `k_now = c·u`; `D(u) = a − k_prev·u`.

Case `lagged`: operators `decay` (components Box) and `lag`, a map `{"Box.k_prev": "Box.k_now"}` whose target is a scalar parameter (D146); `step.dt` 0.25 over [0, 2]; `sequence[leaf decay ForwardEuler dt "step", map lag]`. The plan entry of `lag` is `{"kind": "map", "map": {"Box.k_prev": "Box.k_now"}, "writes": ["Box.k_prev"]}`, with its map document. The decay leaf's `dt_scope` is omitted and resolves to `global`: its state is a scalar, so it has no cells (D147). At runtime u follows u ← u + 0.25(a − k u), then k ← c u, per macro step (rust tests/map_parameter_runtime.rs, julia test/map_parameter_runtime.jl).
